# Compute Budget: Fitting the Project on a Single 20 GB GPU

These are pen-and-paper estimates using published parameter counts and
standard mixed-precision/LoRA memory formulas. **Treat every number here as
a planning estimate, not a guarantee** — `scripts/profile_memory.py` gives
you the actual measurement on your own machine, and its output should
override this document's numbers, not the other way around.

## 1. Backbone parameter counts (published, high confidence)

| Backbone | Params | fp32 weight mem | bf16/fp16 weight mem |
|---|---|---|---|
| Whisper tiny | 39M | 156 MB | 78 MB |
| Whisper base | 74M | 296 MB | 148 MB |
| Whisper small | 244M | 976 MB | 488 MB |
| Whisper medium | 769M | 3.08 GB | 1.54 GB |
| Whisper large-v2/v3 | 1550M | 6.20 GB | 3.10 GB |
| IndicConformer (CTC head, approx.) | ~120M† | ~480 MB | ~240 MB |

† Approximate — AI4Bharat's published IndicConformer checkpoints are
typically in the 100–130M range for the CTC-only variant; **confirm the
exact figure against the specific checkpoint you load** (Step 13) rather
than trusting this table for that row.

With the base model **frozen** (LoRA fine-tuning only touches the adapters
and gate), weight memory is fixed at the bf16 column above regardless of
how many LoRA experts $K$ you add — LoRA/gate parameters are a few million
at most (see §3), negligible next to the frozen base.

## 2. Where memory actually goes during training

For frozen-base + LoRA fine-tuning, peak VRAM is dominated by, in
descending order of typical impact:

1. **Activations** (forward-pass intermediate tensors kept for backward) —
   scales with `batch_size × sequence_length × d_model × n_layers`, by far
   the largest and most controllable term.
2. **Frozen base weights** (fixed, from §1).
3. **Gradients + optimizer states for the trainable (LoRA+gate) parameters
   only** — small, since the base is frozen (see §3).
4. **CUDA/cuDNN workspace + fragmentation overhead** — a few hundred MB to
   ~1 GB depending on kernel choices; budget for it, don't try to compute
   it precisely.

### 2.1 The sequence-length decision (matters more than backbone choice)

Whisper was pretrained on a fixed 30-second context (3000 log-mel frames →
1500 encoder positions after 2x downsampling). Two options for our ~8.5s
clips:

- **(a) Pad every clip to the full 30s window.** Simplest, guarantees
  positional-embedding compatibility, but wastes ~3.5x the compute/memory
  on silence for every single clip. Do not do this by default.
- **(b) Pad only to the longest clip in each batch** (dynamic padding),
  truncating the positional embedding table to the needed length. Standard
  practice for Whisper fine-tuning on short clips; roughly 3x cheaper in
  activation memory than (a) for our ~8.5s average duration. **This is the
  default for this project.**

  **Correction (Step 12):** the stock HF `transformers` Whisper encoder does
  **not** support this out of the box — it hard-asserts
  `input_features.shape[-1] == max_source_positions × total_conv_stride` and
  unconditionally broadcasts the *full* positional-embedding table onto the
  input, so anything shorter simply raises `ValueError`. That was implied to
  be free in the first version of this document; it isn't. The fix
  (implemented and regression-tested in
  `src/models/whisper_backbone.py::enable_variable_length_encoder`) is a
  small, standard monkeypatch that slices the positional-embedding table to
  the actual sequence length instead of assuming the full table — verified
  to reproduce the stock model's output exactly at full length, and to
  correctly handle shorter input where the stock version would crash. Use
  `WhisperBackbone.from_pretrained(...)` (default `variable_length=True`)
  rather than the raw `transformers` model directly, or this fix is silently
  lost and you either pay the full 30s cost or hit the `ValueError`.

This decision alone is roughly as important as backbone size for whether
the 8-variant grid fits comfortably in 20GB — flagging it here so it isn't
accidentally decided by whatever the first tutorial-copied training script
happens to do.

### 2.2 Gradient checkpointing

Trades recompute for memory: instead of storing every layer's activations
for the backward pass, only a subset of "checkpoint" activations are kept,
and the rest are recomputed on the fly during backward. Typically cuts
activation memory substantially at the cost of roughly one extra forward
pass worth of compute. **Recommended on by default** for medium/large-v3
runs on a 20GB card; optional for small/base.

## 3. LoRA-MoE-specific memory overhead (Section 4.4 of the paper)

For $K$ experts of rank $r$ on a linear layer of shape
$d_{\text{out}} \times d_{\text{in}}$, each expert adds
$r(d_{\text{in}} + d_{\text{out}})$ parameters. Example: Whisper-medium
($d_{\text{model}}=1024$), $r=8$, applied to Q/K/V/O projections of, say, 12
of 24 encoder+decoder layers: roughly
$4 \times 12 \times 8 \times (1024+1024) \times K \approx 1.6M \times K$
parameters. Even at $K=6$ that's under 10M trainable parameters — Adam
optimizer state (2 extra fp32 copies) for that is well under 100MB. **LoRA
expert count is not a meaningful memory constraint on its own.**

**The real MoE-specific cost is compute, not memory, and only under soft
routing:** the soft-mixing formula (Section 4.4) computes $B_k A_k u$ for
*every* expert $k$ before weighting and summing, so a forward pass under
fully soft routing costs roughly $K\times$ the LoRA compute of a single
adapter (still small relative to the frozen base's forward cost, since LoRA
matrices are low-rank). Once training anneals toward hard top-$m$ routing
(Section 4.4), only $m$ experts are actually computed per utterance, and
this cost drops back down. Net effect: early-training (soft) steps are
somewhat slower/more memory-hungry than late-training (hard) steps — budget
for the soft-routing phase's cost, not the hard-routing phase's, when
sizing batch size.

## 4. Recommended defaults for this project

| Grid scope | Backbone(s) | Rationale |
|---|---|---|
| **Full 8-variant × $K$-sweep grid** (Phase 4, Steps 33–39) | **Whisper-small** or **Whisper-medium** | Fits comfortably in 20GB with dynamic-length batching + LoRA-MoE; medium is the safer default given SAML's precedent also used Whisper/Conformer at comparable scale. |
| **Single best-config confirmation run** | Whisper-large-v3 (optional) | Only worth the memory/time cost once the small/medium grid has identified the best gating condition — run large-v3 once on that condition, not across the full grid. |
| IndicConformer cross-check | IndicConformer (whatever size the chosen checkpoint is) | Second backbone in the $2\times4$ grid (Section 4.7); confirm its exact size before committing batch-size configs. |

**Do not run the full $8 \times \{2,3,4,6\}$-variant $K$-sweep (32 runs) at
Whisper-large-v3 scale as a default plan on one 20GB card** — wall-clock
alone makes this impractical before the INTERSPEECH 2027 deadline, separate
from whether it technically fits in VRAM. Use small/medium for the full grid
and reserve large-v3 for the single confirmation run in the table above.

## 5. Batch size / gradient accumulation

Start small and let `scripts/profile_memory.py` (§6) find your ceiling
empirically rather than guessing:

```bash
python scripts/profile_memory.py --selftest        # sanity-check the tool itself first
python scripts/profile_memory.py sweep \
    --model-name openai/whisper-medium \
    --seq-lengths 400,600,850 \
    --batch-sizes 2,4,8,16 \
    --vram-budget-gb 20
```

Use gradient accumulation to reach a target *effective* batch size once the
per-step micro-batch ceiling is known, rather than trying to fit the whole
effective batch in one forward/backward pass.

## 6. The profiling script

`scripts/profile_memory.py` implements two independent paths:

- `estimate_memory_theoretical(...)` — pure-Python arithmetic from this
  document's formulas, no GPU or even `torch` required. **Verified working
  in the project sandbox (no GPU available there) as of this step.**
- `measure_memory_empirical(...)` — actual `torch.cuda.max_memory_allocated`
  measurement around a real forward+backward pass. **Requires CUDA and has
  only been syntax/logic-checked in the project sandbox (no GPU there) — run
  `--selftest` on your own 20GB machine before trusting its numbers.**

Re-run `--selftest` after any environment change (new torch version, driver
update) — memory behavior is not guaranteed stable across versions.

## 7. Correction log (kept so estimator changes are never silent)

- **Step 6, first pass:** the initial `estimate_memory_theoretical` omitted
  the attention score matrix's memory (scales as
  `batch × n_heads × seq_len²`), which made every config in the first sweep
  look comfortably under 20GB regardless of sequence length — a red flag,
  not a reassurance, since it's exactly the term that makes long sequences
  expensive. Fixed the same step; the self-test now explicitly asserts
  activation memory scales *super-linearly* with `seq_len` (would fail loudly
  if this term were ever accidentally removed again). Post-fix sweep at
  Whisper-medium scale: full 30s context (`seq_len≈1500`) reaches ~15GB by
  batch 32 — uncomfortably close to the ceiling — while dynamic padding to
  our actual ~8.5s clips (`seq_len≈400`) stays under 4GB at the same batch
  size. This is the empirical justification for the §2.1 recommendation to
  use dynamic padding, not a fixed 30s window, as the default.

