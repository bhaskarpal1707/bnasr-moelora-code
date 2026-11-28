# Phase 4 Data Pipeline Runbook

Exact command sequence to go from your raw 34k-clip export to a
training-ready manifest, on your own machine (this sandbox has no real
corpus and no GPU — every tool below has been tested against synthetic
data only; treat this as a verified-correct recipe, not a verified-on-your-
data one, until you've actually run it).

## 0. Environment check

```bash
python scripts/profile_memory.py --selftest   # confirms torch/CUDA on YOUR machine
```

## 1. Ingest your raw export into the standard manifest

Pick whichever matches your actual data layout:

```bash
# (a) You already have a CSV with clip-level rows, whatever the column names:
python src/data/ingest_raw_corpus.py from-csv \
    --input-csv /path/to/your/raw_export.csv \
    --output data/manifest_raw.csv \
    --column-mapping '{"audio_path": "your_path_col", "subtitle_text": "your_text_col", "video_id": "your_video_col", "channel_id": "your_channel_col"}'
# omit --column-mapping to let it guess (guess_column_mapping) -- it will
# error out clearly listing your actual columns if it can't guess confidently.

# (b) No manifest at all, just <channel_id>/<video_id>/<clip>.wav (+ .txt) on disk:
python src/data/ingest_raw_corpus.py from-directory \
    --root-dir /path/to/your/audio_root \
    --output data/manifest_raw.csv
```

**Read the printed `IngestionReport` before continuing** — specifically
`n_missing_audio` and `n_duration_read_failures`. A nonzero count here on
real data means some clips are broken (bad path, corrupt file) and were
dropped, not silently included; decide whether that's acceptable before
moving on, don't just proceed past it.

## 2. Score audio quality (NISQA, with the SNR fallback if NISQA isn't set up yet)

```bash
# preferred: NISQA (see docs/environment_setup.md, "NISQA setup" -- weights
# aren't on PyPI, fetch them from the official repo first)
python src/data/audio_quality.py nisqa \
    --manifest data/manifest_raw.csv \
    --pretrained-model models/nisqa/nisqa.tar \
    --output-dir results/nisqa_raw \
    --output data/manifest_scored.csv

# fallback (no external weights needed) if NISQA setup is still in progress:
python src/data/audio_quality.py snr \
    --manifest data/manifest_raw.csv \
    --output data/manifest_scored.csv
```

## 3. Video-disjoint train/dev/test split, stratified by quality

```bash
python src/data/split_dataset.py \
    --manifest data/manifest_scored.csv \
    --output data/manifest_with_splits.csv \
    --seed 42 --train-ratio 0.90 --dev-ratio 0.05 --test-ratio 0.05 \
    --stratify-col nisqa_score
```

**This split is now frozen.** Do not re-run this command with a different
seed after Step 4 (gold annotation) begins — see
`docs/gold_test_set_protocol.md` for why re-splitting after annotation has
started silently invalidates whatever gold labels already exist.

## 4. Manual gold verification (see `docs/gold_test_set_protocol.md` for the full protocol)

```bash
python src/data/annotate_gold.py \
    --manifest data/manifest_with_splits.csv \
    --mode gold --target-hours 3.0 --strategy nisqa_stratified \
    --progress-file results/gold_annotation_progress.json

# once done, merge the verified transcripts back into the manifest:
python src/data/annotate_gold.py \
    --manifest data/manifest_with_splits.csv \
    --mode gold --target-hours 3.0 --strategy nisqa_stratified \
    --progress-file results/gold_annotation_progress.json \
    --merge-output data/manifest_final.csv
```

## 5. Corpus statistics (for the paper's dataset table, Section 4.1)

```bash
python src/data/corpus_stats.py \
    --manifest data/manifest_final.csv \
    --output-json results/corpus_summary.json \
    --output-latex paper/figures/dataset_table.tex \
    --output-histogram-png paper/figures/duration_histogram.png
```

This **overwrites** the current placeholder `paper/figures/dataset_table.tex`
(built from the synthetic test fixture) with real numbers — recompile the
paper (`make paper`) afterward to confirm it still compiles with real data
plugged in, since real numbers can be wider/narrower than the placeholder's
and occasionally need table-formatting adjustment.

## 6. Verify everything downstream still validates

```bash
python -c "
from src.data.schema import load_manifest, validate_manifest
df = load_manifest('data/manifest_final.csv')
validate_manifest(df, require_filled_for_training=True)
print(f'{len(df)} clips, {df[\"duration_sec\"].sum()/3600:.1f} hours -- validated OK')
"
```

If this raises, fix the reported issue before generating training configs —
every tool downstream of this point (Step 33's config generation, Step 34's
training launch) assumes a manifest that already passes this check.

## What's next

Steps 33–35: $K$-sweep config generation (already implemented, just needs
`--manifest-path data/manifest_final.csv` instead of the placeholder),
training launch scripts, and results ingestion.
