"""
Staged training loop -- Section 4.6.

Stage 0 (only for gating_condition='phi_ctr'): contrastively pretrain
psi_gamma via src/training/pretrain_condition_encoder.py (Step 16),
before Stage 1 begins.

Stage 1: joint fine-tuning of the gated-LoRA-injected backbone. The gate
computation dispatches on gating_condition:
  - static:   trivial ones-vector (K=1), see gate_conditions.static_gate
  - oracle:   fixed one-hot on frequency-bucketed channel ID, see
              gate_conditions.oracle_gate
  - phi_pool: SharedGate applied to statistics pooled from a FROZEN,
              UN-INJECTED probe copy of the encoder
  - phi_ctr:  SharedGate applied to the (Stage-0-pretrained) ConditionEncoder

DESIGN NOTE on the phi_pool/phi_ctr probe encoder: phi^pool is specified
(Section 4.3) as "computed once as fixed features from the frozen
pretrained base encoder before any LoRA experts are attached... not trained
further". Taking that literally rather than approximating it: this module
keeps a SEPARATE, never-injected copy of the backbone's encoder purely for
computing phi(x), alongside the main LoRA-injected training backbone. The
alternative (computing phi from the live gated model's own hidden states,
using some placeholder gate for that one "probe" forward pass) was
considered and rejected -- it would contaminate the "acoustic condition"
signal with whatever LoRA delta the placeholder gate happened to inject
once those weights stop being exactly zero, defeating the purpose of using
an unconditioned signal. The cost is an extra frozen encoder copy in
memory; documented as a real cost, not hidden, in the compute-budget notes
this module's docstring points back to.
"""
from __future__ import annotations

import copy
import dataclasses
from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn as nn

from src.models.acoustic_condition import phi_pool_from_layer
from src.models.gate_conditions import build_oracle_bucket_map, oracle_gate, static_gate
from src.models.gated_lora_moe import (
    SharedGate,
    inject_gated_lora,
    load_balancing_loss,
    set_all_gates,
    temperature_schedule,
    top_m_gate,
)
from src.models.contrastive_embedding import ConditionEncoder
from src.training.config import ExperimentConfig
from src.training.pretrain_condition_encoder import train_condition_encoder
from src.training.reproducibility import set_all_seeds


_AUTOCAST_DTYPES = {"no": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def get_autocast_context(mixed_precision: str, device: str = "cpu"):
    """Returns a torch.autocast context for the requested precision, or a
    no-op context for "no". Centralized here so training and any future
    evaluation code use identically-configured autocast, rather than each
    reimplementing this dispatch and risking silent divergence.

    NOTE on fp16 specifically: fp16 autocast on CPU has much more limited
    operator coverage than bf16 (confirmed empirically in this sandbox, not
    assumed) and is generally not recommended off-GPU; bf16 is this
    project's default (see ExperimentConfig.mixed_precision) for exactly
    this reason, independent of the well-known GPU-side fp16 loss-scaling
    complexity this project's short training runs don't need to manage.
    """
    if mixed_precision not in _AUTOCAST_DTYPES:
        raise ValueError(f"Unknown mixed_precision: {mixed_precision!r} (expected one of {list(_AUTOCAST_DTYPES)})")
    dtype = _AUTOCAST_DTYPES[mixed_precision]
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device, dtype=dtype)


def enable_gradient_checkpointing(backbone) -> None:
    """Thin wrapper around HF's built-in gradient_checkpointing_enable(),
    called AFTER LoRA injection (Section 4.4) so the checkpointed forward
    graph already includes the injected GatedLoRALinear layers.

    Explicitly requests use_reentrant=False (PyTorch's modern
    checkpoint implementation) rather than the legacy reentrant default.
    This is not a stylistic preference: the legacy reentrant implementation
    was found, empirically, to raise "Trying to backward through the graph
    a second time" specifically when a separate no_grad()-wrapped forward
    pass (phi_pool's frozen probe-encoder call, see StagedTrainer.
    compute_gate_weights) precedes the checkpointed forward pass in the
    same step -- reproduced reliably in this project's test suite,
    root-caused to the reentrant implementation's internal recursive
    autograd-engine re-entry, and fixed by switching implementations,
    not by working around the symptom. use_reentrant=False is also
    PyTorch's own recommended default going forward.
    """
    backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


@dataclasses.dataclass
class StepResult:
    loss: float
    asr_loss: float
    balance_loss: float
    tau: Optional[float]
    global_step: int
    gate_weights: torch.Tensor  # (B, K) -- exposed so callers (e.g. the logger) can
                                  # compute per-expert utilization without a redundant
                                  # recomputation of the gate


def _get_hidden_dim(backbone) -> int:
    """Backbone-agnostic hidden-dimension lookup. Whisper's config uses
    `d_model`; Wav2Vec2Conformer's (the CTC backbone's) config uses
    `hidden_size` -- found by actually trying to construct a CTC-backbone
    StagedTrainer with gating_condition='phi_pool' and hitting an
    AttributeError, not by reading both configs' docs in advance. Fixing
    this class of "assumed the Whisper attribute name generalizes" bug here
    rather than special-casing it inline at every call site.
    """
    config = backbone.model.config
    if hasattr(config, "d_model"):
        return config.d_model
    if hasattr(config, "hidden_size"):
        return config.hidden_size
    raise AttributeError(f"Don't know how to get the hidden dimension from config type {type(config)}")


def _probe_forward_hidden_states(backbone, batch: dict, backbone_kind: str):
    """Backbone-agnostic probe forward pass for phi_pool: returns
    (hidden_states_tuple, attention_mask) using whichever of the two very
    different backbone call signatures backbone_kind requires. An earlier
    version of compute_gate_weights hardcoded the Whisper
    (input_features, labels) call and a torch.ones(...) mask that ignores
    real per-sample downsampled lengths -- both wrong for the CTC backbone,
    caught when Step 28's full-grid smoke run actually exercised the CTC +
    phi_pool combination for the first time.
    """
    if backbone_kind == "whisper":
        out = backbone(batch["input_features"], batch["labels"])
        #----------------------------------------------------------------------------
        # mask = torch.ones(out.encoder_hidden_states[1].shape[:2], dtype=torch.bool)
        mask = torch.ones(out.encoder_hidden_states[1].shape[:2], dtype=torch.bool, device=out.encoder_hidden_states[1].device)
        return out.encoder_hidden_states, mask
    elif backbone_kind == "ctc":
        out = backbone(batch["input_values"], batch["targets"], batch["input_lengths"], batch["target_lengths"])
        t_max = out.hidden_states[1].shape[1]
        #----------------------------------------------------------------------------
        #mask = torch.arange(t_max).unsqueeze(0) < out.output_lengths.unsqueeze(1)  # per-sample real length, not a blanket torch.ones
        mask = torch.arange(t_max, device=out.output_lengths.device).unsqueeze(0) < out.output_lengths.unsqueeze(1)  # per-sample real length, not a blanket torch.ones
        return out.hidden_states, mask
    else:
        raise ValueError(f"Unknown backbone: {backbone_kind!r}")


class StagedTrainer:
    """Owns one ExperimentConfig's full model state: the LoRA-injected
    backbone, the frozen probe encoder (phi_pool/phi_ctr only), the
    SharedGate (phi_pool/phi_ctr only) or oracle bucket map (oracle only),
    and the optimizer. One instance = one cell of the experimental grid.
    """

    def __init__(self, config: ExperimentConfig, backbone_factory, oracle_train_channel_ids: Optional[list[str]] = None,
                 device: str = "cpu"):
        """backbone_factory: a zero-arg callable returning a fresh backbone
        wrapper (WhisperBackbone or CTCBackbone) -- injected as a factory
        rather than a built instance so this class can build BOTH the
        training backbone and (for phi_pool) an independent frozen probe
        copy from the same recipe, without the caller having to know that
        detail.

        device: "cpu" (default) or "cuda". IMPORTANT ordering detail, not
        arbitrary: every .to(device) call below happens AFTER the relevant
        module is fully constructed (in particular, AFTER inject_gated_lora
        creates the new LoRA A/B parameters). nn.Module.to() moves an
        entire module tree's parameters together, in place -- calling it
        after injection means the base weights and the newly-injected LoRA
        deltas move to the same device in one shot. Moving BEFORE injection
        would leave freshly-created LoRA parameters on the default device
        (CPU) regardless of where the base model was moved, silently
        splitting one model's weights across two devices -- this doesn't
        even fail loudly until forward() reaches a mismatched layer, so
        getting the order right here matters more than it might look like it does.
        """
        self.config = config
        self.device = torch.device(device)
        set_all_seeds(config.seed)  # MUST come before any model construction below --
                                     # found via direct testing that config.seed was
                                     # previously an unconnected field (Step 30 fix)
        self.backbone = backbone_factory()
        self.gated_layers = inject_gated_lora(
            self.backbone.model,
            self.backbone.lora_target_linear_names(layer_indices=config.target_layer_indices),
            K=config.K, r=config.lora_rank, alpha=config.lora_alpha,
        )
        if config.gradient_checkpointing:
            enable_gradient_checkpointing(self.backbone)  # AFTER injection -- see that function's docstring
        self.backbone.model.to(self.device)  # AFTER injection -- see __init__ docstring above

        self.probe_backbone = None
        self.gate_module: Optional[SharedGate] = None
        self.condition_encoder: Optional[ConditionEncoder] = None
        self.oracle_bucket_map = None

        if config.gating_condition == "phi_pool":
            self.probe_backbone = backbone_factory()  # separate, never injected
            self.probe_backbone.freeze_base()
            self.probe_backbone.model.eval()
            self.probe_backbone.model.to(self.device)
            phi_dim = 2 * _get_hidden_dim(self.probe_backbone)  # mean+std pooling doubles the width
            self.gate_module = SharedGate(phi_dim=phi_dim, K=config.K, tau_init=config.tau0).to(self.device)

        elif config.gating_condition == "phi_ctr":
            self.condition_encoder = ConditionEncoder(
                in_channels=80, embedding_dim=config.phi_ctr_embedding_dim,
            )
            if config.phi_ctr_checkpoint_path:
                state = torch.load(config.phi_ctr_checkpoint_path, weights_only=True, map_location=self.device)
                self.condition_encoder.load_state_dict(state)
            self.condition_encoder.eval()
            for p in self.condition_encoder.parameters():
                p.requires_grad = False  # Stage 0 already trained it; Stage 1 keeps it frozen
            self.condition_encoder.to(self.device)
            self.gate_module = SharedGate(phi_dim=config.phi_ctr_embedding_dim, K=config.K, tau_init=config.tau0).to(self.device)

        elif config.gating_condition == "oracle":
            if oracle_train_channel_ids is None:
                raise ValueError("gating_condition='oracle' requires oracle_train_channel_ids to fit the frequency bucketing")
            self.oracle_bucket_map = build_oracle_bucket_map(oracle_train_channel_ids, K=config.K)
            # no .to(device) here -- oracle_bucket_map is a plain
            # {channel_id_str: int} lookup dict, not a tensor/module

        trainable_params = [p for p in self.backbone.parameters() if p.requires_grad]
        if self.gate_module is not None:
            trainable_params += list(self.gate_module.parameters())
        self.optimizer = torch.optim.Adam(trainable_params, lr=config.learning_rate)
        self.global_step = 0

    def compute_gate_weights(self, batch: dict) -> torch.Tensor:
        cond = self.config.gating_condition
        batch_size = batch["input_features"].shape[0] if "input_features" in batch else batch["input_values"].shape[0]

        if cond == "static":
            return static_gate(batch_size).to(self.device)

        if cond == "oracle":
            return oracle_gate(batch["channel_ids"], self.oracle_bucket_map, K=self.config.K).to(self.device)

        if cond == "phi_pool":
            with torch.no_grad():
                hidden_states, mask = _probe_forward_hidden_states(self.probe_backbone, batch, self.config.backbone)
                phi_x = phi_pool_from_layer(hidden_states, mask, layer_index=1)
            self.gate_module.tau = temperature_schedule(
                self.global_step, tau0=self.config.tau0, tau_min=self.config.tau_min,
                T_anneal=self.config.T_anneal, mode=self.config.anneal_mode,
            )
            soft = self.gate_module(phi_x)
            return top_m_gate(soft, self.config.top_m) if self.config.top_m else soft

        if cond == "phi_ctr":
            with torch.no_grad():
                phi_x = self.condition_encoder(batch["condition_crop"])
            self.gate_module.tau = temperature_schedule(
                self.global_step, tau0=self.config.tau0, tau_min=self.config.tau_min,
                T_anneal=self.config.T_anneal, mode=self.config.anneal_mode,
            )
            soft = self.gate_module(phi_x)
            return top_m_gate(soft, self.config.top_m) if self.config.top_m else soft

        raise ValueError(f"Unknown gating_condition: {cond!r}")

    def _move_batch_to_device(self, batch: dict) -> dict:
        """Moves every torch.Tensor value in the batch dict to self.device,
        leaving non-tensor entries (e.g. channel_ids, a list of strings)
        untouched. .to(device) is a no-op if a tensor is already on the
        target device, so this is safe to call unconditionally on every
        batch regardless of where the DataLoader produced it -- CPU is the
        DataLoader's default, so this is required whenever self.device is
        cuda, and harmless otherwise.
        """
        return {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    def forward_and_backward(self, batch: dict, *, loss_scale: float = 1.0) -> StepResult:
        """Forward pass + backward() only -- does NOT call optimizer.step()
        or zero_grad(). Exists so gradient accumulation can be built on top:
        the caller is responsible for calling zero_grad() once before a
        cycle of N forward_and_backward() calls (each with
        loss_scale=1/N, so the accumulated gradient matches what a single
        true batch of size N*micro_batch would produce) and optimizer_step()
        once after. training_step() below is the accumulation_steps=1
        convenience wrapper around exactly this pair.
        """
        batch = self._move_batch_to_device(batch)
        gate_weights = self.compute_gate_weights(batch)
        set_all_gates(self.gated_layers, gate_weights)

        if self.config.backbone == "whisper":
            with get_autocast_context(self.config.mixed_precision):
                result = self.backbone(batch["input_features"], batch["labels"])
        elif self.config.backbone == "ctc":
            with get_autocast_context(self.config.mixed_precision):
                result = self.backbone(batch["input_values"], batch["targets"], batch["input_lengths"], batch["target_lengths"])
        else:
            raise ValueError(f"Unknown backbone: {self.config.backbone!r}")

        asr_loss = result.loss
        balance_loss = torch.tensor(0.0)
        if self.config.gating_condition in ("phi_pool", "phi_ctr"):
            hard_mask = None
            if self.config.top_m:
                hard_mask = (gate_weights > 0).float()
            balance_loss = load_balancing_loss(gate_weights, hard_selection_mask=hard_mask)

        total_loss = asr_loss + self.config.lambda_balance * balance_loss
        (total_loss * loss_scale).backward()

        return StepResult(
            loss=total_loss.item(), asr_loss=asr_loss.item(), balance_loss=float(balance_loss),
            tau=(self.gate_module.tau if self.gate_module is not None else None),
            global_step=self.global_step, gate_weights=gate_weights.detach(),
        )

    def evaluate_batch(self, batch: dict) -> StepResult:
        """Forward pass only, under torch.no_grad(), with the backbone
        temporarily in eval mode -- for computing validation/dev-set loss
        without affecting training state. No gradients are computed or
        accumulated; the model is restored to train mode before returning
        so the caller's next training step is unaffected. Does NOT touch
        self.global_step (unlike optimizer_step) since evaluation isn't a
        training step.
        """
        was_training = self.backbone.model.training
        self.backbone.model.eval()
        try:
            with torch.no_grad():
                batch = self._move_batch_to_device(batch)
                gate_weights = self.compute_gate_weights(batch)
                set_all_gates(self.gated_layers, gate_weights)

                if self.config.backbone == "whisper":
                    with get_autocast_context(self.config.mixed_precision):
                        result = self.backbone(batch["input_features"], batch["labels"])
                elif self.config.backbone == "ctc":
                    with get_autocast_context(self.config.mixed_precision):
                        result = self.backbone(batch["input_values"], batch["targets"], batch["input_lengths"], batch["target_lengths"])
                else:
                    raise ValueError(f"Unknown backbone: {self.config.backbone!r}")

                asr_loss = result.loss
                balance_loss = torch.tensor(0.0)
                if self.config.gating_condition in ("phi_pool", "phi_ctr"):
                    hard_mask = None
                    if self.config.top_m:
                        hard_mask = (gate_weights > 0).float()
                    balance_loss = load_balancing_loss(gate_weights, hard_selection_mask=hard_mask)

                total_loss = asr_loss + self.config.lambda_balance * balance_loss

                return StepResult(
                    loss=total_loss.item(), asr_loss=asr_loss.item(), balance_loss=float(balance_loss),
                    tau=(self.gate_module.tau if self.gate_module is not None else None),
                    global_step=self.global_step, gate_weights=gate_weights.detach(),
                )
        finally:
            if was_training:
                self.backbone.model.train()

    def optimizer_step(self) -> None:
        """Applies the accumulated gradients and advances global_step by
        exactly 1 -- call once per accumulation CYCLE, not once per
        micro-batch.
        """
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.global_step += 1

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()

    def training_step(self, batch: dict) -> StepResult:
        """Convenience wrapper: one full step on one batch, no gradient
        accumulation (accumulation_steps=1 equivalent). All of this
        project's earlier tests (Steps 22-30) call this method and rely on
        its exact current behavior (one call = one optimizer update,
        global_step += 1) -- preserved unchanged by construction, since
        this is now just zero_grad() + forward_and_backward() +
        optimizer_step() in sequence, not a separately-maintained code path.
        """
        self.zero_grad()
        result = self.forward_and_backward(batch)
        self.optimizer_step()
        result.global_step = self.global_step
        return result


def run_stage0_if_needed(config: ExperimentConfig, log_fn=print) -> Optional[str]:
    """Runs Stage 0 contrastive pretraining (Step 16) if and only if
    gating_condition='phi_ctr' and no checkpoint was already supplied.
    Returns the checkpoint path used (existing or newly-trained), or None
    for any other gating condition.
    """
    if config.gating_condition != "phi_ctr":
        return None
    if config.phi_ctr_checkpoint_path:
        log_fn(f"Stage 0: using existing checkpoint {config.phi_ctr_checkpoint_path}")
        return config.phi_ctr_checkpoint_path

    ckpt_path = f"{config.checkpoint_dir}/{config.experiment_name}_condition_encoder.pt"
    log_fn(f"Stage 0: pretraining condition encoder -> {ckpt_path}")
    train_condition_encoder(
        config.manifest_path, crop_len=config.phi_ctr_crop_len,
        embedding_dim=config.phi_ctr_embedding_dim, epochs=config.phi_ctr_pretrain_epochs,
        checkpoint_path=ckpt_path, seed=config.seed, log_fn=log_fn,
    )
    config.phi_ctr_checkpoint_path = ckpt_path
    return ckpt_path
