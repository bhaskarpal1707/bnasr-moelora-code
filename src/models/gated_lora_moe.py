"""
Gated LoRA Mixture-of-Experts layer -- Section 4.4 of the paper.

Two pieces, deliberately separated because the paper's design (default:
"a single shared gate $W_g$ across all layers in a chosen subset, one
routing decision per utterance") requires the gate to be computed ONCE per
utterance and then reused, unchanged, by every gated layer in the model --
not recomputed per layer:

  1. SharedGate: computes g(x) = softmax(W_g * phi(x) / tau) ONCE per batch.
  2. GatedLoRALinear: wraps a frozen nn.Linear; given the SAME g(x) tensor
     (passed in, not recomputed), applies the soft-mixed LoRA-expert delta:
        LoRA-MoE(u; x) = W_0 u + sum_k g_k(x) * (alpha/r) * B_k A_k u

Hard/top-m routing and the straight-through estimator (Section 4.4's second
half) land in Step 18, as a function that transforms SharedGate's soft
output into a sparse gate tensor -- GatedLoRALinear's forward is unchanged
either way, since it only ever consumes a (B, K) gate-weight tensor and
doesn't care whether it's dense (soft) or sparse (hard/top-m). This
unification is deliberate, not an oversight -- see Step 18 for why.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedGate(nn.Module):
    """g(x) = softmax(W_g * phi(x) / tau). Computed once per utterance,
    shared across every gated layer that consumes it (Section 4.4 default).
    tau is a plain mutable float attribute (NOT a learned nn.Parameter) --
    it's annealed by an external schedule during training (Step 18), not
    optimized by gradient descent.
    """

    def __init__(self, phi_dim: int, K: int, tau_init: float = 1.0):
        super().__init__()
        self.W_g = nn.Linear(phi_dim, K, bias=False)
        self.K = K
        self.tau = tau_init

    def forward(self, phi_x: torch.Tensor) -> torch.Tensor:
        """phi_x: (B, phi_dim) -> (B, K) soft gate probabilities, rows sum to 1."""
        logits = self.W_g(phi_x) / self.tau
        return F.softmax(logits, dim=-1)


class GatedLoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with K LoRA experts, soft-mixed by
    externally-provided gate weights (from SharedGate, possibly post-
    processed by Step 18's hard/top-m routing).

    Standard LoRA initialization: A ~ Kaiming-uniform (as in the original
    LoRA paper), B = 0, so every expert's initial contribution is exactly
    zero regardless of gate weights -- training starts equivalent to the
    frozen base model alone, and experts differentiate only as training
    proceeds.
    """

    def __init__(self, base_linear: nn.Linear, *, K: int, r: int, alpha: float = 1.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False

        self.K = K
        self.r = r
        self.alpha = alpha
        d_out, d_in = base_linear.out_features, base_linear.in_features

        self.A = nn.Parameter(torch.empty(K, r, d_in))
        self.B = nn.Parameter(torch.zeros(K, d_out, r))  # zero-init: delta starts at exactly 0
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        # NOT a forward() argument -- see set_gate_weights() docstring for why.
        self._gate_weights: Optional[torch.Tensor] = None

    def set_gate_weights(self, gate_weights: torch.Tensor) -> None:
        """Sets the (B, K) gate tensor this layer will use on its NEXT
        forward() call.

        WHY THIS EXISTS RATHER THAN forward(u, gate_weights): this layer is
        meant to be injected in place of an existing nn.Linear deep inside a
        pretrained model's internals (e.g. HF Whisper's
        WhisperAttention.forward calls `self.q_proj(hidden_states)` with
        exactly one positional argument -- confirmed directly against the
        installed transformers source, not assumed). A two-argument
        forward() cannot be a drop-in replacement there; the call site is
        library code this project doesn't control. The settable-attribute
        pattern used here is the standard way real PEFT/LoRA-adapter
        libraries solve exactly this problem. Use `inject_gated_lora` +
        `set_all_gates` below rather than calling this directly in normal
        use; it's exposed directly mainly for unit testing this layer in
        isolation.
        """
        self._gate_weights = gate_weights

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: (B, T, d_in) or (B, d_in) -- exactly nn.Linear's signature, so
        this is a true drop-in replacement once injected. Requires
        set_gate_weights() to have been called first (raises a clear error
        otherwise, rather than silently defaulting to e.g. uniform gating,
        which would be a much harder bug to notice).
        """
        if self._gate_weights is None:
            raise RuntimeError(
                "GatedLoRALinear.forward() called before set_gate_weights() -- "
                "call set_all_gates(gated_layers, gate_weights) once per batch "
                "before running the backbone's forward pass."
            )
        gate_weights = self._gate_weights

        squeeze_output = False
        if u.dim() == 2:
            u = u.unsqueeze(1)  # (B, d_in) -> (B, 1, d_in)
            squeeze_output = True

        base_out = self.base(u)  # (B, T, d_out)

        # per-expert LoRA projection: u @ A_k^T for every expert k at once
        mid = torch.einsum("btd,krd->btkr", u, self.A)     # (B, T, K, r)
        delta = torch.einsum("btkr,kdr->btkd", mid, self.B)  # (B, T, K, d_out)

        gate = gate_weights.unsqueeze(1).unsqueeze(-1)      # (B, 1, K, 1)
        weighted_delta = (delta * gate).sum(dim=2)           # (B, T, d_out)

        scale = self.alpha / self.r
        out = base_out + scale * weighted_delta

        return out.squeeze(1) if squeeze_output else out

    def count_parameters(self) -> dict:
        base_params = sum(p.numel() for p in self.base.parameters())
        lora_params = self.A.numel() + self.B.numel()
        return {"base": base_params, "lora": lora_params, "total": base_params + lora_params}


# ============================================================================
# Injection utilities: turn a list of dotted nn.Linear module names (e.g.
# from WhisperBackbone.lora_target_linear_names / CTCBackbone.lora_target_linear_names)
# into actual module-tree surgery, and broadcast one gate tensor to all of
# them before each forward pass.
# ============================================================================

def inject_gated_lora(
    model: nn.Module,
    target_names: list[str],
    *,
    K: int,
    r: int,
    alpha: float = 1.0,
) -> list[GatedLoRALinear]:
    """Replaces each named nn.Linear submodule in-place with a
    GatedLoRALinear wrapping it. Returns the list of newly-created
    GatedLoRALinear modules, in the same order as target_names, so the
    caller can call set_all_gates(...) on exactly this list before every
    forward pass.
    """
    gated_layers = []
    for name in target_names:
        if "." in name:
            parent_name, attr_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent, attr_name = model, name
        original = getattr(parent, attr_name)
        if not isinstance(original, nn.Linear):
            raise TypeError(f"Expected {name!r} to be an nn.Linear, got {type(original)}")
        gated = GatedLoRALinear(original, K=K, r=r, alpha=alpha)
        setattr(parent, attr_name, gated)
        gated_layers.append(gated)
    return gated_layers


def set_all_gates(gated_layers: list[GatedLoRALinear], gate_weights: torch.Tensor) -> None:
    """Broadcasts the SAME (B, K) gate tensor to every layer in
    gated_layers -- implements Section 4.4's "single shared gate across all
    gated layers, one routing decision per utterance" default. Call this
    once per batch, before running the backbone's forward pass.
    """
    for layer in gated_layers:
        layer.set_gate_weights(gate_weights)


# ============================================================================
# Hard / top-m routing with straight-through estimator (Section 4.4, second half)
# ============================================================================

def top_m_gate(soft_probs: torch.Tensor, m: int) -> torch.Tensor:
    """Sparsify SharedGate's dense (B, K) output to top-m via a
    straight-through estimator: FORWARD value is the hard, renormalized
    top-m selection (zero elsewhere); BACKWARD gradient flows as if the
    output were soft_probs directly (identity), meaning ALL K entries
    receive a gradient signal every step -- not just the m selected ones.

    This is what prevents "dead expert" collapse under hard routing: an
    expert that's currently losing the top-m competition can still receive
    gradient pressure to become more competitive for future batches,
    because the backward pass doesn't actually zero out at the unselected
    positions the way the forward *values* do.

    GatedLoRALinear.forward is UNCHANGED by this -- it only ever consumes a
    dense (B, K) gate-weight tensor and has no idea whether it's soft or
    top-m-sparsified. This unification (same consumer, different producer)
    is why SharedGate/top_m_gate and GatedLoRALinear were kept separate
    modules rather than fused into one.
    """
    B, K = soft_probs.shape
    if not (1 <= m <= K):
        raise ValueError(f"m must be in [1, K]={[1, K]}, got m={m}")

    topk_vals, topk_idx = soft_probs.topk(m, dim=-1)  # (B, m)
    renorm = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    hard = torch.zeros_like(soft_probs)
    hard.scatter_(1, topk_idx, renorm)

    # straight-through: forward = hard, backward gradient = d(soft_probs)/d(soft_probs) = identity
    return soft_probs + (hard - soft_probs).detach()


# ============================================================================
# Temperature annealing schedule (Section 4.4: anneal tau_g(t) rather than
# starting hard, to avoid early expert collapse)
# ============================================================================

def temperature_schedule(
    step: int,
    *,
    tau0: float = 1.0,
    tau_min: float = 0.05,
    T_anneal: int,
    mode: str = "exp",
) -> float:
    """Returns tau at the given training step. Three schedules, all
    monotonically non-increasing from tau0 toward tau_min:
      - "exp":    tau0 * exp(-step / T_anneal)          (paper's default, Section 4.4)
      - "linear": linear interpolation from tau0 to tau_min over T_anneal steps
      - "cosine": cosine interpolation (slow-fast-slow) from tau0 to tau_min
    All three are clamped to never go below tau_min, regardless of step.
    """
    if T_anneal <= 0:
        raise ValueError(f"T_anneal must be positive, got {T_anneal}")

    if mode == "exp":
        tau = tau0 * math.exp(-step / T_anneal)
    elif mode == "linear":
        frac = min(step / T_anneal, 1.0)
        tau = tau0 + frac * (tau_min - tau0)
    elif mode == "cosine":
        frac = min(step / T_anneal, 1.0)
        tau = tau_min + 0.5 * (tau0 - tau_min) * (1 + math.cos(math.pi * frac))
    else:
        raise ValueError(f"Unknown mode: {mode!r} (expected 'exp', 'linear', or 'cosine')")

    return max(tau, tau_min)


# ============================================================================
# Load-balancing auxiliary loss (Section 4.5)
# ============================================================================

def load_balancing_loss(
    gate_probs_soft: torch.Tensor,               # (B, K) SharedGate's dense soft output, ALWAYS the soft one here (P_k needs the soft mass)
    hard_selection_mask: Optional[torch.Tensor] = None,  # (B, K) 0/1 (or bool), which experts were selected per sample (from top_m_gate); None => fully-soft special case
) -> torch.Tensor:
    """L_balance = K * sum_k f_k * P_k (Section 4.5).

    P_k = mean soft gate probability mass for expert k across the batch.
    f_k = fraction of the batch that SELECTED expert k.
      - If hard_selection_mask is given (top-m routing active, Step 18):
        f_k is the true hard-selection fraction.
      - If hard_selection_mask is None (fully-soft routing, no top-m
        applied at all): there is no discrete "selection" to count, so
        f_k := P_k by definition -- this is the documented special case
        (Section 4.5 / the paper's design notes) where the loss reduces
        exactly to K * sum_k P_k^2, a pure balance-encouraging penalty on
        the soft distribution itself.
    """
    B, K = gate_probs_soft.shape
    P = gate_probs_soft.mean(dim=0)  # (K,)

    if hard_selection_mask is None:
        f = P
    else:
        if hard_selection_mask.shape != gate_probs_soft.shape:
            raise ValueError(
                f"hard_selection_mask shape {tuple(hard_selection_mask.shape)} must match "
                f"gate_probs_soft shape {tuple(gate_probs_soft.shape)}"
            )
        f = hard_selection_mask.float().mean(dim=0)  # (K,)

    return K * (f * P).sum()
