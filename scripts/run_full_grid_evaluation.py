"""
Runs inference for every model in the grid + the zero-shot baseline in one
process, on the gold-verified test set, writing one predictions CSV/XLSX per
model into a folder you specify, plus one combined summary CSV/XLSX in that
same folder (one row per model: WER/CER overall + by NISQA tertile).

Checkpoint and config paths are DERIVED, not typed in by hand, from your
"structured_checkpoints" layout:
    {checkpoint_root}/{experiment_name}/bs8_mbs1/{experiment_name}_final.pt
    {config_dir}/{experiment_name}.yaml

Usage:
    python3 scripts/run_full_grid_evaluation.py \
        --checkpoint-root results/structured_checkpoints \
        --config-dir configs/grid \
        --output-dir results/eval/full_grid \
        --data-manifest data/manifest_final.csv \
        --model-name openai/whisper-medium \
        --batch-size 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
SCRIPTS_DIR = Path(__file__).parent
for p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd

from scripts.evaluate_checkpoint_ctc import run as evaluate_checkpoint_run  # scripts/evaluate_checkpoint.py (Whisper)
from scripts.evaluate_checkpoint_ctc import run as evaluate_checkpoint_ctc_run  # scripts/evaluate_checkpoint_ctc.py (CTC)
from evaluate_zeroshot_baseline import run as evaluate_zeroshot_run  # scripts/evaluate_zeroshot_baseline.py

from src.evaluation.metrics import stratified_evaluation

# The 9 trained experiments, exactly as named in configs/grid/<name>.yaml
# and results/structured_checkpoints/<name>/bs8_mbs1/<name>_final.pt.
EXPERIMENT_NAMES = [
    "ctc_oracle_K4_r8_seed42",
    "ctc_phi_ctr_K4_r8_seed42",
    "ctc_phi_pool_K4_r8_seed42",
    "ctc_static_K1_r8_seed42",
    "whisper_oracle_K4_r8_seed42",
    "whisper_phi_ctr_K4_r8_seed42",
    "whisper_phi_pool_K3_r8_seed42",
    "whisper_phi_pool_K4_r8_seed42",
    "whisper_static_K1_r8_seed42",
]

ZERO_SHOT_LABEL = "whisper_medium_zeroshot"


def run(
    checkpoint_root: str,
    config_dir: str,
    output_dir: str,
    *,
    data_manifest_path: str,
    model_name: str = "openai/whisper-medium",
    batch_size: int = 8,
    max_new_tokens: int = 128,
    include_zeroshot: bool = True,
    experiment_names: list[str] = EXPERIMENT_NAMES,
    skip_existing: bool = True,
) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str, str | None, str | None]] = []  # (label, kind, config, checkpoint)
    if include_zeroshot:
        jobs.append((ZERO_SHOT_LABEL, "zeroshot", None, None))
    for name in experiment_names:
        config_path = str(Path(config_dir) / f"{name}.yaml")
        checkpoint_path = str(Path(checkpoint_root) / name / "bs8_mbs1" / f"{name}_final.pt")
        jobs.append((name, "finetuned", config_path, checkpoint_path))

    print(f"Planned {len(jobs)} evaluation(s):")
    for label, kind, config_path, checkpoint_path in jobs:
        if kind == "zeroshot":
            print(f"  - {label}  [zero-shot, no checkpoint]")
        else:
            print(f"  - {label}\n      config:     {config_path}\n      checkpoint: {checkpoint_path}")

    summary_rows = []

    for i, (label, kind, config_path, checkpoint_path) in enumerate(jobs, 1):
        print(f"\n{'=' * 70}\n[{i}/{len(jobs)}] {label} ({kind})\n{'=' * 70}")

        if kind == "finetuned" and not Path(checkpoint_path).exists():
            print(f"  SKIPPING {label}: checkpoint not found at {checkpoint_path}")
            continue
        if kind == "finetuned" and not Path(config_path).exists():
            print(f"  SKIPPING {label}: config not found at {config_path}")
            continue

        output_csv = str(out_dir / f"{label}_final_predictions.csv")

        if skip_existing and Path(output_csv).exists():
            print(f"  {output_csv} already exists -- reusing it instead of re-running inference.")
            try:
                existing_df = pd.read_csv(output_csv)
                result = stratified_evaluation(
                    existing_df, hyp_col="hypothesis", ref_col="gold_transcript", strata_col="nisqa_tertile"
                )
            except Exception as e:
                print(f"  Could not reuse {output_csv} ({e!r}) -- re-running from scratch instead.")
                result = None
        else:
            result = None

        if result is None:
            is_ctc = label.startswith("ctc_")
            try:
                if kind == "zeroshot":
                    result = evaluate_zeroshot_run(
                        data_manifest_path, output_csv,
                        model_name=model_name, batch_size=batch_size, max_new_tokens=max_new_tokens,
                    )
                elif is_ctc:
                    vocab_path = str(Path(checkpoint_root) / label / "bs8_mbs1" / f"{label}_vocab.json")
                    if not Path(vocab_path).exists():
                        print(f"  SKIPPING {label}: vocab file not found at {vocab_path}")
                        continue
                    result = evaluate_checkpoint_ctc_run(
                        config_path, checkpoint_path, vocab_path, data_manifest_path, output_csv,
                        batch_size=batch_size,
                    )
                else:
                    result = evaluate_checkpoint_run(
                        config_path, checkpoint_path, data_manifest_path, output_csv,
                        model_name=model_name, batch_size=batch_size, max_new_tokens=max_new_tokens,
                    )
            except Exception as e:
                print(f"  FAILED {label}: {e!r} -- continuing with the remaining models.")
                continue

        by_stratum = {r["stratum"]: r for _, r in result.iterrows()}
        summary_rows.append({
            "label": label,
            "type": kind,
            "n_clips": by_stratum["overall"]["n_clips"],
            "wer_overall": by_stratum["overall"]["wer"],
            "cer_overall": by_stratum["overall"]["cer"],
            "wer_low": by_stratum.get("low", {}).get("wer"),
            "cer_low": by_stratum.get("low", {}).get("cer"),
            "wer_med": by_stratum.get("med", {}).get("wer"),
            "cer_med": by_stratum.get("med", {}).get("cer"),
            "wer_high": by_stratum.get("high", {}).get("wer"),
            "cer_high": by_stratum.get("high", {}).get("cer"),
        })

        # rewrite the summary after EVERY model, not just at the end -- a
        # crash partway through still leaves real results for what finished.
        summary_df = pd.DataFrame(summary_rows)
        summary_csv = out_dir / "all_models_wer_cer_summary.csv"
        summary_df.to_csv(summary_csv, index=False)
        with pd.ExcelWriter(out_dir / "all_models_wer_cer_summary.xlsx", engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="summary", index=False)

        print(f"\n--- Running summary so far ({summary_csv}) ---")
        print(summary_df.to_string(index=False))

    print(f"\n{'=' * 70}\nDONE. Summary at: {out_dir / 'all_models_wer_cer_summary.csv'}\n{'=' * 70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", default="results/structured_checkpoints")
    parser.add_argument("--config-dir", default="configs/grid")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-manifest", required=True)
    parser.add_argument("--model-name", default="openai/whisper-medium")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--skip-zeroshot", action="store_true")
    parser.add_argument("--force-rerun-all", action="store_true",
                         help="Re-run inference even for models whose output CSV already exists (default: reuse existing CSVs).")
    args = parser.parse_args()

    run(
        args.checkpoint_root, args.config_dir, args.output_dir,
        data_manifest_path=args.data_manifest,
        model_name=args.model_name, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
        include_zeroshot=not args.skip_zeroshot,
        skip_existing=not args.force_rerun_all,
    )
