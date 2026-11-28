# Experiments Guide: From Zero to Real Results

Single entry point for running this project for real, on your own 20GB-GPU
machine. Every command below has either been run for real in this
project's development sandbox (data-pipeline tools, all 354 tests, both
LaTeX documents, the full 8-variant grid via `--smoke-test`) or is written
and reviewed but genuinely unverified because it needs a GPU/real corpus/
internet access this sandbox didn't have — each such step says so
explicitly. Don't skip those warnings; they're there so you know exactly
which commands to double-check yourself before trusting their output.

---

## Step 0 — Prerequisites

- A machine with a **20GB-class GPU** (RTX 4000 Ada / A10 / RTX 3090-class)
  and a working CUDA + driver install.
- Your raw ~50h / ~34,000-clip Bengali corpus export (audio files + subtitle
  text + video/channel metadata, in whatever format you already have it).
- `pdflatex` + `bibtex` on `PATH` (for rebuilding the paper).
- Internet access to PyPI, GitHub, and the Hugging Face Hub (for real model
  checkpoints — none of these were reachable from this project's
  development sandbox, so the `from_pretrained(...)` code paths are
  reviewed but not executed anywhere yet).

```bash
git clone <this-repo-url> bnasr-moelora
cd bnasr-moelora
conda env create -f environment.yml && conda activate bnasr-moelora
# OR: pip install -r requirements.txt --break-system-packages
```

**Immediately verify your environment, don't assume it's fine:**

```bash
make check-env
```

This prints your torch version + `torch.cuda.is_available()` and runs the
memory-profiler self-test. If `cuda available` prints `False` on a machine
with a GPU, fix that before doing anything else — see the CUDA install
command at the bottom of `environment.yml`.

---

## Step 1 — Confirm the repo itself is healthy

```bash
make reproduce-all
```

Runs the full test suite (354 tests — all synthetic-data/tiny-model,
verified in this sandbox with no GPU), the memory-profiler self-test, and
rebuilds both LaTeX documents (`paper/main.pdf`, `docs/lit_review/lit_review.pdf`).
This should complete cleanly on any machine, GPU or not, before you invest
time in the real-data steps below. If it doesn't, something about your
environment differs from the one this project was verified against —
diagnose that first.

---

## Step 2 — Data pipeline (real corpus, real duration — plan for hours, not minutes)

Full detail in `docs/phase4_data_pipeline.md`; summary here:

```bash
# 2a. Ingest your raw export into the standard manifest schema
python src/data/ingest_raw_corpus.py from-csv \
    --input-csv /path/to/your/raw_export.csv \
    --output data/manifest_raw.csv \
    --column-mapping '{"audio_path": "...", "subtitle_text": "...", "video_id": "...", "channel_id": "..."}'
# (or `from-directory` if you have no existing manifest -- see that doc)

# 2b. Score audio quality (NISQA weights need a one-time separate download --
#     see docs/environment_setup.md's "NISQA setup" section)
python src/data/audio_quality.py nisqa \
    --manifest data/manifest_raw.csv \
    --pretrained-model models/nisqa/nisqa.tar \
    --output-dir results/nisqa_raw \
    --output data/manifest_scored.csv

# 2c. Video-disjoint split, stratified by quality -- THIS SPLIT IS THEN FROZEN
python src/data/split_dataset.py \
    --manifest data/manifest_scored.csv \
    --output data/manifest_with_splits.csv \
    --seed 42 --train-ratio 0.90 --dev-ratio 0.05 --test-ratio 0.05 \
    --stratify-col nisqa_score

# 2d. Manual gold verification (see docs/gold_test_set_protocol.md -- this
#     is a genuine multi-hour human annotation task, not a script you run
#     and walk away from)
python src/data/annotate_gold.py \
    --manifest data/manifest_with_splits.csv \
    --mode gold --target-hours 3.0 --strategy nisqa_stratified \
    --progress-file results/gold_annotation_progress.json
python src/data/annotate_gold.py \
    --manifest data/manifest_with_splits.csv \
    --mode gold --target-hours 3.0 --strategy nisqa_stratified \
    --progress-file results/gold_annotation_progress.json \
    --merge-output data/manifest_final.csv

# 2e. Regenerate the paper's dataset table + histogram from REAL numbers
#     (currently placeholder, built from synthetic test fixtures)
python src/data/corpus_stats.py \
    --manifest data/manifest_final.csv \
    --output-json results/corpus_summary.json \
    --output-latex paper/figures/dataset_table.tex \
    --output-histogram-png paper/figures/duration_histogram.png
```

**Verify before continuing:**
```bash
python -c "
from src.data.schema import load_manifest, validate_manifest
df = load_manifest('data/manifest_final.csv')
validate_manifest(df, require_filled_for_training=True)
print(f'{len(df)} clips, {df[\"duration_sec\"].sum()/3600:.1f}h -- OK')
"
```

---

## Step 3 — Size your training config to your actual GPU

```bash
python scripts/profile_memory.py sweep \
    --model-name openai/whisper-medium \
    --seq-lengths 400,600,850 --batch-sizes 2,4,8,16 --vram-budget-gb 20
```

Read `docs/compute_budget.md` first — it explains why sequence length
(dynamic-padding vs. fixed 30s) matters roughly as much as backbone size
for what fits, and documents a real bug this project found and fixed in
stock Whisper's variable-length support (`WhisperBackbone`'s
`variable_length=True` default already applies the fix; don't bypass it).

---

## Step 4 — Generate the experiment configs

Already generated once against a placeholder path; regenerate pointing at
your real manifest:

```bash
python configs/generate_grid_configs.py --manifest-path data/manifest_final.csv --seed 42
```

Produces:
- `configs/grid/*.yaml` — the 8 default-K variants (2 backbones x 4 gating conditions).
- `configs/k_sweep/*.yaml` — 24 configs, the K in {2,3,4,6} ablation.
- `configs/ablations/*.yaml` — layer-placement / soft-vs-hard-routing / lambda-balance ablations.

**Before launching anything expensive**, smoke-test the orchestration logic
itself (synthetic data, runs anywhere, takes seconds):
```bash
make smoke-test
```

---

## Step 5 — Launch training (real backbones, real data — NOT executed anywhere in this project's sandbox)

```bash
python scripts/launch_training.py \
    --config configs/grid/whisper_static_K1_r8_seed42.yaml \
    --micro-batch-size 8 \
    --max-steps 10000
```

Repeat for every config in `configs/grid/` (8 runs), then `configs/k_sweep/`
(24 runs) and `configs/ablations/` (13 runs) as time/compute allows —
prioritize the 8-config grid first, since H_a/H_b/H_c/H_d all
depend on it and the sweep/ablations are secondary.

**This is the one genuinely unverified code path in the whole project**:
`build_backbone_factory` in `scripts/launch_training.py` calls
`WhisperBackbone.from_pretrained("openai/whisper-small")`, which needs Hub
access this sandbox never had. Run a **single** config first, watch the
first few steps' loss values (should be finite, roughly stable, not NaN),
before queuing the full grid.

Each run writes:
- `results/logs/<experiment_name>/` — TensorBoard logs (loss, tau, per-expert utilization).
- `results/checkpoints/<experiment_name>_final.pt` — final model checkpoint.

---

## Step 6 — Evaluate every trained variant on the real gold test set

`src/evaluation/metrics.py` gives you `compute_wer`/`compute_cer`,
`evaluate_predictions`, `stratified_evaluation` (per-NISQA-tertile), and
`plot_wer_by_tier`. `assign_nisqa_tertiles` must be computed **once, on
D_test only** — do not recompute tertile cutpoints per model variant, or
WER numbers across variants stop being comparable. Run inference for each
trained checkpoint over D_test to get (hypothesis, gold_transcript) pairs,
then:

```python
from src.evaluation.metrics import stratified_evaluation, assign_nisqa_tertiles

df["nisqa_tertile"] = assign_nisqa_tertiles(df)  # df = D_test with hypothesis + gold_transcript + nisqa_score
result = stratified_evaluation(df)
```

---

## Step 7 — Router diagnostic (H_c) and tier-significance test (H_d)

```python
from src.evaluation.router_diagnostics import compute_nmi, permutation_test_nmi

# hat_c(x): argmax of the trained gate's output per test clip
# c(x): true channel_id ; q(x): NISQA tertile
result = permutation_test_nmi(hat_c, c, n_permutations=1000, seed=42)
print(result)  # observed_nmi, p_value, null_mean, null_std
```

```python
from src.evaluation.hd_significance import bootstrap_test_tier_reduction_difference
# df: one row per D_test clip with hyp_static, hyp_gated, gold_transcript, nisqa_tertile
result = bootstrap_test_tier_reduction_difference(df, n_bootstrap=1000, seed=42)
```

---

## Step 8 — Build the real results tables and regenerate the paper

```python
from src.evaluation.results_ingestion import (
    aggregate_grid_results, build_ha_table, build_hb_table,
    to_latex_ha_table, to_latex_hb_table,
)

run_dirs = {name: f"results/logs/{name}" for name in [...]}  # your 8 experiment_names
results_df = aggregate_grid_results(run_dirs)
results_df["wer"] = [...]  # merge in real WER from Step 6

open("paper/figures/ha_table.tex", "w").write(to_latex_ha_table(build_ha_table(results_df)))
open("paper/figures/hb_table.tex", "w").write(to_latex_hb_table(build_hb_table(results_df)))
```

Then, in the paper's LaTeX source, replace every remaining `\todo{...}` in
`paper/sections/06_results.tex`, `00_abstract.tex`, and `07_conclusion.tex`
with the actual finding — search for every remaining placeholder:

```bash
grep -rn '\todo{' paper/sections/
```

Rebuild:
```bash
make paper
```

---

## Troubleshooting

- **`make reproduce-all` fails on your machine but passed in this
  project's sandbox**: suspect a package version difference first — compare
  against `requirements-lock.txt` (exact versions verified here).
- **Whisper `ValueError` about `max_source_positions`**: you bypassed
  `enable_variable_length_encoder` (default-on in `WhisperBackbone`, see
  Step 3's link to `docs/compute_budget.md`) — don't call
  `WhisperForConditionalGeneration` directly.
- **Gradient checkpointing crash ("backward through the graph a second
  time")**: only reproduced with `phi_pool` + legacy reentrant
  checkpointing — `enable_gradient_checkpointing` already forces
  `use_reentrant=False`; if you see this, something is calling
  `.gradient_checkpointing_enable()` directly instead of going through that
  function.
- **Any `experiment_name` collision** (two configs writing to the same
  checkpoint/log directory): compare `config_hash`, not just
  `experiment_name` — see `docs/reproducibility.md`.
