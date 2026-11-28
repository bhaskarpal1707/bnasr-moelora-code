"""
Runs inference for ONE new checkpoint (e.g. whisper_phi_pool_K4_r8_seed42_v2)
and adds its row into the EXISTING all_models_wer_cer_summary.csv/.xlsx --
without re-running or touching any of the other models already in there.

If a row with the same label already exists in the summary (e.g. you're
re-running this after a second training attempt), it's replaced rather than
duplicated.

Usage:
    python3 scripts/add_v2_result_to_summary.py \
        --label whisper_phi_pool_K3_r8_seed42_v2 \
        --config configs/grid/whisper_phi_pool_K3_r8_seed42_v2.yaml \
        --checkpoint results/structured_checkpoints/whisper_phi_pool_K3_r8_seed42_v2/bs8_mbs1/whisper_phi_pool_K3_r8_lam0.1_seed42_final.pt \
        --manifest data/manifest_final.csv \
        --summary-dir results/eval/full_grid \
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

from evaluate_checkpoint import run as evaluate_checkpoint_run  # scripts/evaluate_checkpoint.py (Whisper)


def run(
    label: str,
    config_path: str,
    checkpoint_path: str,
    manifest_path: str,
    summary_dir: str,
    *,
    model_name: str = "openai/whisper-medium",
    batch_size: int = 8,
    max_new_tokens: int = 128,
) -> None:
    out_dir = Path(summary_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    output_csv = str(out_dir / f"{label}_final_predictions.csv")

    print(f"Running inference for {label}")
    print(f"  config:     {config_path}")
    print(f"  checkpoint: {checkpoint_path}")
    result = evaluate_checkpoint_run(
        config_path, checkpoint_path, manifest_path, output_csv,
        model_name=model_name, batch_size=batch_size, max_new_tokens=max_new_tokens,
    )

    by_stratum = {r["stratum"]: r for _, r in result.iterrows()}
    new_row = {
        "label": label,
        "type": "finetuned",
        "n_clips": by_stratum["overall"]["n_clips"],
        "wer_overall": by_stratum["overall"]["wer"],
        "cer_overall": by_stratum["overall"]["cer"],
        "wer_low": by_stratum.get("low", {}).get("wer"),
        "cer_low": by_stratum.get("low", {}).get("cer"),
        "wer_med": by_stratum.get("med", {}).get("wer"),
        "cer_med": by_stratum.get("med", {}).get("cer"),
        "wer_high": by_stratum.get("high", {}).get("wer"),
        "cer_high": by_stratum.get("high", {}).get("cer"),
    }

    summary_csv = out_dir / "all_models_wer_cer_summary.csv"
    summary_xlsx = out_dir / "all_models_wer_cer_summary.xlsx"

    if summary_csv.exists():
        summary_df = pd.read_csv(summary_csv)
        before = len(summary_df)
        summary_df = summary_df[summary_df["label"] != label]  # drop any existing row for this label
        replaced = before != len(summary_df)
        summary_df = pd.concat([summary_df, pd.DataFrame([new_row])], ignore_index=True)
        print(f"\n{'Replaced existing' if replaced else 'Added new'} row for '{label}' in {summary_csv}")
    else:
        summary_df = pd.DataFrame([new_row])
        print(f"\n{summary_csv} did not exist yet -- creating it with just this one row.")

    summary_df.to_csv(summary_csv, index=False)
    with pd.ExcelWriter(summary_xlsx, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)

    print(f"Saved: {summary_csv}")
    print(f"Saved: {summary_xlsx}")
    print("\n--- Updated summary ---")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Row label, e.g. whisper_phi_pool_K4_r8_seed42_v2")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--summary-dir", required=True, help="Folder holding all_models_wer_cer_summary.csv (same one run_full_grid_evaluation.py wrote to)")
    parser.add_argument("--model-name", default="openai/whisper-medium")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    run(
        args.label, args.config, args.checkpoint, args.manifest, args.summary_dir,
        model_name=args.model_name, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
    )
