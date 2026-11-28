# Reproducibility

## Seed control

`src/training/reproducibility.py::set_all_seeds(seed)` seeds Python's
`random`, `numpy`, and `torch` (+ CUDA if available) together.
`StagedTrainer.__init__` calls this automatically from
`ExperimentConfig.seed` as its very first action — **verified**, not just
implemented: two `StagedTrainer` instances built from the identical config
produce bit-identical initial LoRA weights, gate weights, and (given a
seeded batch too) an identical first training-step loss.

This fixes a real bug found in this project's own code: `seed` was a config
field from Step 21 onward that looked load-bearing but wasn't connected to
anything until Step 30 — nothing prevented two "identical" runs from
silently diverging from step 0.

## Config hashing

`ExperimentConfig.config_hash` (12-char hex, via
`src/training/reproducibility.py::config_hash`) hashes every field, not
just the subset encoded in `experiment_name`. Use it for checkpoint/log
directory disambiguation when two configs might share a name but differ in
a field the name doesn't surface (e.g. `lambda_balance`) — verified this
exact scenario in `tests/test_reproducibility.py`.

## What is and isn't guaranteed

See `src/training/reproducibility.py::DETERMINISM_NOTES` — kept in the
code itself (not just here) so it travels with the module. Summary:

**Guaranteed:** same-seed weight initialization and first-step behavior
(`StagedTrainer`); deterministic dataset splitting given `(seed, ratios)`
(`split_dataset.py`); deterministic crop sampling when an explicit
`torch.Generator` is threaded through (as the Stage 0 pretraining loop
does internally).

**Not guaranteed:** bit-exact reproduction across different hardware (CPU
vs. GPU, different GPU models); full `torch.use_deterministic_algorithms`
compliance (not enabled by default — this project's evaluation
methodology relies on distributional claims across the $K$-sweep and
multiple seeds, not bit-exact single-run reproduction, so the training
slowdown wasn't judged worth it); determinism under `num_workers > 0`
without per-worker seeding (default is `num_workers=0` for this reason).

## Before trusting a "reproducibility" claim in this project

Re-run the specific test that claims it
(`tests/test_reproducibility.py`), on your own machine, rather than taking
this document's word for it — this is exactly the category of claim that's
cheap to silently break with an unrelated refactor and expensive to
discover late.
