"""
GPU memory planning tool for the 20GB VRAM target (docs/compute_budget.md).

Two independent code paths, deliberately kept separable:

  1. estimate_memory_theoretical(...) -- pure-Python arithmetic, no torch
     or GPU required. Safe to run anywhere, including CI.
  2. measure_memory_empirical(...)    -- real torch forward+backward pass
     wrapped in torch.cuda.max_memory_allocated(). Requires CUDA for a
     meaningful number; falls back to a CPU RSS-based approximation
     (clearly labeled as such) when no GPU is present, purely so the
     plumbing itself can be exercised without a GPU on hand.

Run `python scripts/profile_memory.py --selftest` FIRST on any new machine,
before trusting either path's numbers on that machine.
"""
from __future__ import annotations

import argparse
import dataclasses
import resource
import sys
from typing import Callable, Optional


# ============================================================================
# Path 1: theoretical estimate (no GPU / no torch needed)
# ============================================================================

BYTES_PER_GB = 1024**3


@dataclasses.dataclass
class MemoryEstimate:
    weights_gb: float
    trainable_params_gb: float  # LoRA + gate params, stored + grad + optimizer state
    activations_gb: float
    overhead_gb: float

    @property
    def total_gb(self) -> float:
        return self.weights_gb + self.trainable_params_gb + self.activations_gb + self.overhead_gb


def estimate_memory_theoretical(
    *,
    n_base_params: int,
    base_dtype_bytes: int = 2,          # bf16/fp16 frozen base
    batch_size: int,
    seq_len: int,                        # encoder positions after downsampling, NOT raw audio samples
    d_model: int,
    n_layers: int,
    n_heads: Optional[int] = None,       # defaults to d_model // 64 (Whisper's usual head_dim)
    activation_bytes_per_elem: int = 2,  # bf16 activations
    gradient_checkpointing: bool = True,
    K: int = 1,                          # number of LoRA experts (soft-routing worst case)
    lora_rank: int = 8,
    n_gated_layers: Optional[int] = None,  # defaults to n_layers if None
    lora_dtype_bytes: int = 4,           # fp32 master copy + Adam states for trainable params
    overhead_gb: float = 1.0,            # CUDA/cuDNN workspace + fragmentation, rule-of-thumb constant
) -> MemoryEstimate:
    """Rough planning estimate -- see docs/compute_budget.md Section 2-3 for
    the reasoning behind each term. Deliberately simple (no separate
    encoder/decoder split, no KV-cache accounting for the decoder) -- good
    enough to compare configurations relative to each other and to a 20GB
    ceiling, NOT good enough to be the final word. Use
    measure_memory_empirical for that.

    IMPORTANT (added after the Step-6 sweep first flagged this): earlier
    versions of this function omitted the attention SCORE MATRIX's memory,
    which scales as batch x n_heads x seq_len^2 and is NOT covered by the
    generic "4x blowup factor" applied to linear-layer activations. Omitting
    it made every config in the first sweep look comfortably under budget,
    which was a red flag, not a reassurance -- fixed below. This term is
    what makes long sequence lengths expensive, not linear-layer activations.
    """
    weights_gb = n_base_params * base_dtype_bytes / BYTES_PER_GB

    n_gated_layers = n_layers if n_gated_layers is None else n_gated_layers
    n_heads = max(1, d_model // 64) if n_heads is None else n_heads

    # ~4 projections (Q,K,V,O) per attention block get a LoRA pair; FFN LoRA
    # omitted here as a conservative (i.e. slight under-count) simplification
    lora_params_per_expert_per_layer = 4 * lora_rank * (d_model + d_model)
    n_trainable_params = K * n_gated_layers * lora_params_per_expert_per_layer
    trainable_params_gb = n_trainable_params * lora_dtype_bytes * 4 / BYTES_PER_GB

    # (a) linear-layer/FFN activations: batch x seq_len x d_model x n_layers,
    # x a small constant blowup factor for intermediate FFN width etc.
    blowup_factor = 4
    linear_activation_elems = batch_size * seq_len * d_model * n_layers * blowup_factor

    # (b) attention score matrices: batch x n_heads x seq_len^2 x n_layers.
    # This is the quadratic term that linear-activation accounting alone
    # completely misses, and it dominates at long seq_len / large batch.
    attn_score_elems = batch_size * n_heads * (seq_len ** 2) * n_layers

    raw_activation_elems = linear_activation_elems + attn_score_elems
    if gradient_checkpointing:
        # only checkpoint-boundary activations are kept; recompute the rest
        # during backward. sqrt(n_layers) is the classic Chen et al. (2016)
        # gradient-checkpointing memory scaling result. Applied to both
        # terms uniformly here as a simplification -- in practice attention
        # scores benefit similarly from checkpointing in most implementations.
        raw_activation_elems = int(raw_activation_elems / (n_layers ** 0.5))
    activations_gb = raw_activation_elems * activation_bytes_per_elem / BYTES_PER_GB

    return MemoryEstimate(
        weights_gb=weights_gb,
        trainable_params_gb=trainable_params_gb,
        activations_gb=activations_gb,
        overhead_gb=overhead_gb,
    )


def sweep_configs(
    *,
    n_base_params: int,
    d_model: int,
    n_layers: int,
    seq_lengths: list[int],
    batch_sizes: list[int],
    vram_budget_gb: float,
    K: int = 4,
    lora_rank: int = 8,
) -> list[dict]:
    """Grid-sweep (seq_len, batch_size) and report which combinations fit
    under vram_budget_gb, per docs/compute_budget.md Section 5. Pure
    arithmetic -- runs anywhere.
    """
    rows = []
    for seq_len in seq_lengths:
        for bs in batch_sizes:
            est = estimate_memory_theoretical(
                n_base_params=n_base_params,
                batch_size=bs,
                seq_len=seq_len,
                d_model=d_model,
                n_layers=n_layers,
                K=K,
                lora_rank=lora_rank,
            )
            rows.append({
                "seq_len": seq_len,
                "batch_size": bs,
                "total_gb": round(est.total_gb, 2),
                "fits": est.total_gb <= vram_budget_gb,
            })
    return rows


# ============================================================================
# Path 2: empirical measurement (torch required; CUDA required for a real number)
# ============================================================================

def measure_memory_empirical(
    model_fn: Callable[[], "object"],
    input_fn: Callable[[], "object"],
    *,
    device: str = "cuda",
) -> dict:
    """Build a model via model_fn(), a batch via input_fn(), run one
    forward+backward pass, and report peak memory.

    model_fn/input_fn are callables (not a pre-built model/tensor) so this
    function can freshly reset peak-memory counters *before* model
    construction, capturing the model's own weight allocation too, not just
    the forward/backward activations.
    """
    import torch

    result = {"device": device}

    if device == "cuda" and not torch.cuda.is_available():
        result["warning"] = "CUDA requested but not available on this machine -- falling back to CPU RSS approximation, NOT a substitute for a real CUDA measurement."
        device = "cpu"
        result["device"] = "cpu (fallback)"

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        model = model_fn().to("cuda")
        batch = input_fn()
        batch = batch.to("cuda") if hasattr(batch, "to") else batch
        output = model(batch) if not isinstance(batch, (tuple, list)) else model(*batch)
        loss = output.sum() if hasattr(output, "sum") else output[0].sum()
        loss.backward()
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated()
        result["peak_memory_gb"] = round(peak_bytes / BYTES_PER_GB, 4)
        result["method"] = "torch.cuda.max_memory_allocated"
    else:
        # CPU fallback: coarse approximation via peak resident set size.
        # This measures the WHOLE PROCESS's peak RSS, not just this
        # function's allocations, so it is only useful as a smoke test that
        # the model/forward/backward plumbing runs without crashing --
        # NOT as a GPU memory estimate.
        before_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        model = model_fn()
        batch = input_fn()
        output = model(batch) if not isinstance(batch, (tuple, list)) else model(*batch)
        loss = output.sum() if hasattr(output, "sum") else output[0].sum()
        loss.backward()
        after_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["process_peak_rss_delta_gb"] = round(max(after_kb - before_kb, 0) / (1024**2), 4)
        result["method"] = "resource.getrusage (CPU RSS delta, coarse smoke-test only)"

    return result


def _selftest() -> None:
    """Runs entirely on whatever hardware is available (CPU-only is fine).
    Verifies: (a) the theoretical estimator produces sane, monotonic
    numbers, (b) the empirical measurement plumbing runs end-to-end without
    crashing on a tiny dummy model, on whatever device is available.
    """
    print("=== Path 1: theoretical estimator sanity checks ===")
    small = estimate_memory_theoretical(
        n_base_params=244_000_000, batch_size=4, seq_len=400, d_model=768, n_layers=12, K=4,
    )
    large = estimate_memory_theoretical(
        n_base_params=1_550_000_000, batch_size=4, seq_len=400, d_model=1280, n_layers=32, K=4,
    )
    print(f"  Whisper-small-ish estimate:  {small.total_gb:.2f} GB total "
          f"(weights={small.weights_gb:.2f}, trainable={small.trainable_params_gb:.3f}, "
          f"activations={small.activations_gb:.2f}, overhead={small.overhead_gb:.2f})")
    print(f"  Whisper-large-v3-ish estimate: {large.total_gb:.2f} GB total")
    assert large.total_gb > small.total_gb, "larger backbone must estimate higher memory -- estimator is broken"
    assert small.weights_gb > 0 and small.activations_gb > 0
    print("  PASS: estimates are positive and ordered correctly by model size.")

    print("\n=== Path 1b: gradient checkpointing should reduce the activation estimate ===")
    no_ckpt = estimate_memory_theoretical(
        n_base_params=244_000_000, batch_size=4, seq_len=400, d_model=768, n_layers=12,
        K=4, gradient_checkpointing=False,
    )
    with_ckpt = estimate_memory_theoretical(
        n_base_params=244_000_000, batch_size=4, seq_len=400, d_model=768, n_layers=12,
        K=4, gradient_checkpointing=True,
    )
    assert with_ckpt.activations_gb < no_ckpt.activations_gb, "gradient checkpointing must reduce activation memory in the estimate"
    print(f"  PASS: {no_ckpt.activations_gb:.2f} GB (no ckpt) -> {with_ckpt.activations_gb:.2f} GB (with ckpt)")

    print("\n=== Path 1c: attention score term should scale super-linearly with seq_len ===")
    short_seq = estimate_memory_theoretical(
        n_base_params=769_000_000, batch_size=8, seq_len=400, d_model=1024, n_layers=24, K=4, gradient_checkpointing=False,
    )
    long_seq = estimate_memory_theoretical(
        n_base_params=769_000_000, batch_size=8, seq_len=1500, d_model=1024, n_layers=24, K=4, gradient_checkpointing=False,
    )
    ratio_seq = 1500 / 400
    ratio_mem = long_seq.activations_gb / short_seq.activations_gb
    assert ratio_mem > ratio_seq, (
        f"activation memory should scale FASTER than seq_len (quadratic attention term), "
        f"got {ratio_mem:.2f}x memory for {ratio_seq:.2f}x sequence length -- attention term may be missing/broken"
    )
    print(f"  PASS: {ratio_seq:.2f}x longer sequence -> {ratio_mem:.2f}x more activation memory (super-linear, as expected)")
    print(f"    (seq_len=400: {short_seq.activations_gb:.2f} GB, seq_len=1500: {long_seq.activations_gb:.2f} GB, both no-checkpointing)")

    print("\n=== Path 2: empirical measurement plumbing (dummy model) ===")
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("  SKIPPED: torch not installed in this environment.")
        return

    class TinyDummyModel(nn.Module):
        """Stands in for the real Whisper+LoRA-MoE model, which doesn't
        exist yet (lands in Steps 12-19). Just needs to exercise the same
        forward/backward/memory-measurement code path.
        """
        def __init__(self):
            super().__init__()
            self.proj_in = nn.Linear(64, 256)
            self.blocks = nn.ModuleList([nn.Linear(256, 256) for _ in range(4)])
            self.proj_out = nn.Linear(256, 64)

        def forward(self, x):
            x = self.proj_in(x)
            for b in self.blocks:
                x = torch.relu(b(x))
            return self.proj_out(x)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = measure_memory_empirical(
        model_fn=TinyDummyModel,
        input_fn=lambda: torch.randn(8, 16, 64),
        device=device,
    )
    print(f"  Result: {result}")
    if device == "cpu":
        print("  NOTE: this machine has no CUDA device (expected in the project "
              "sandbox). This confirms the measurement plumbing runs without "
              "crashing, but gives NO signal about real GPU memory use. "
              "Re-run this exact command on your 20GB GPU machine before "
              "trusting any VRAM number for the real model.")
    else:
        print(f"  PASS: real CUDA peak memory measured = {result.get('peak_memory_gb')} GB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="Run the built-in self-test (works without a GPU)")
    sub = parser.add_subparsers(dest="command")

    sweep_p = sub.add_parser("sweep", help="Theoretical sweep over (seq_len, batch_size) configs")
    sweep_p.add_argument("--n-base-params", type=int, default=769_000_000, help="default: Whisper-medium")
    sweep_p.add_argument("--d-model", type=int, default=1024)
    sweep_p.add_argument("--n-layers", type=int, default=24)
    sweep_p.add_argument("--seq-lengths", type=str, default="400,600,850")
    sweep_p.add_argument("--batch-sizes", type=str, default="2,4,8,16")
    sweep_p.add_argument("--vram-budget-gb", type=float, default=20.0)
    sweep_p.add_argument("--K", type=int, default=4)
    sweep_p.add_argument("--lora-rank", type=int, default=8)

    args = parser.parse_args()

    if args.selftest:
        _selftest()
        return

    if args.command == "sweep":
        rows = sweep_configs(
            n_base_params=args.n_base_params,
            d_model=args.d_model,
            n_layers=args.n_layers,
            seq_lengths=[int(x) for x in args.seq_lengths.split(",")],
            batch_sizes=[int(x) for x in args.batch_sizes.split(",")],
            vram_budget_gb=args.vram_budget_gb,
            K=args.K,
            lora_rank=args.lora_rank,
        )
        header = f"{'seq_len':>8} {'batch_size':>10} {'total_gb':>10} {'fits':>6}"
        print(header)
        print("-" * len(header))
        for r in rows:
            print(f"{r['seq_len']:>8} {r['batch_size']:>10} {r['total_gb']:>10.2f} {'YES' if r['fits'] else 'no':>6}")
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
