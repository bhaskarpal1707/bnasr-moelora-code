# Release Notes — v0.1.0 (Phase 5 complete)

## What this release is

The complete codebase, paper, and documentation for "Acoustic-Condition-
Gated Mixture of LoRA Experts for Noise-Robust Bengali Speech Recognition",
built incrementally across all 50 planned steps. **This is a
pre-real-results release**: every piece of infrastructure is built and
verified (354/354 tests passing, full 8-variant grid runs end-to-end via
the real launch script), the paper is substantively complete prose with
every remaining `\todo{}` marking exactly one thing — a real number that
only exists once Phase 4 training runs on real hardware.

## What's verified vs. what's reviewed-but-unrun

**Verified in this project's development sandbox** (no GPU, no real
corpus, no internet access to model hubs): the entire data pipeline
(ingestion, splitting, bucketing, quality scoring, annotation tooling), all
model code (Whisper backbone with a real bug found and fixed in stock
`transformers`, CTC backbone, both acoustic-condition embeddings, the
gated LoRA-MoE layer with hand-computed correctness checks, load-balancing
loss with an exact Cauchy-Schwarz proof matching the tests), the full
training loop including gradient accumulation (proven mathematically
identical to an equivalent single large batch) and mixed precision +
gradient checkpointing (a real PyTorch reentrant-checkpoint bug found and
fixed), the evaluation pipeline, and both LaTeX documents.

**Reviewed but not executed anywhere**: `WhisperBackbone.from_pretrained(...)`
and the real training launch on an actual 20GB GPU — these require
resources this development sandbox never had. `docs/experiments_guide.md`
Step 5 flags this explicitly as the one genuinely unverified code path.

## Bug count, honestly

This project found and fixed real bugs in essentially every phase, by
actually running things rather than trusting code by inspection — not a
weakness to hide, but the entire point of building this incrementally with
verification at each step. Notable ones, in case you hit a variant of any
of them yourself: a stock `transformers` Whisper limitation (rejects
variable-length input), a PyTorch reentrant-checkpoint interaction bug, a
naive-string-parsing bug that silently truncated `"phi_pool"` to `"phi"`,
several LaTeX underscore-escaping issues (both in prose and in BibTeX
`note` fields), and multiple `experiment_name` collision bugs in the
ablation config generators. Full history in `docs/roadmap.md` and the
per-step commentary in this project's build log.

## Next steps for whoever picks this up

1. `docs/experiments_guide.md` — start here.
2. Run the real data pipeline (`docs/phase4_data_pipeline.md`).
3. Launch the 8-config grid on your GPU.
4. Evaluate, build the real result tables, swap every `\todo{}`.
5. Re-run `docs/submission_checklist.md` before submitting anywhere.
