"""
Grouped bar chart comparing WER/CER between two evaluation runs (typically a
zero-shot baseline vs. a fine-tuned checkpoint), broken out by NISQA quality
tertile, styled per the project's data-viz conventions (validated categorical
palette, single y-axis, direct value labels, no dual-axis, legend always
present for 2+ series).

Reads directly from the per-clip prediction CSVs produced by
evaluate_checkpoint.py / evaluate_zeroshot_baseline.py (columns: hypothesis,
gold_transcript, nisqa_tertile) and recomputes stratified WER/CER itself,
rather than trusting numbers pasted in by hand -- so this is safe to rerun
for every future grid config (oracle / phi_pool / phi_ctr) without editing
the script.

Usage:
    python3 scripts/plot_wer_cer_comparison.py \
        --baseline-csv results/eval/whisper_medium_zeroshot_predictions.csv \
        --baseline-label "Zero-shot Whisper-medium (baseline)" \
        --finetuned-csv results/eval/whisper_static_K1_r8_seed42_final_predictions.csv \
        --finetuned-label "Gated-LoRA fine-tuned (ours)" \
        --output results/eval/wer_cer_baseline_vs_finetuned
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.metrics import stratified_evaluation

COLOR_BASELINE = "#2a78d6"   # validated categorical slot 1 (blue)
COLOR_FINETUNED = "#eb6834"  # validated categorical slot 2 (orange)

STRATA_ORDER = ["low", "med", "high", "overall"]
STRATA_DISPLAY = ["Low", "Med", "High", "Overall"]


def _stratified_wer_cer(csv_path: str) -> dict:
    """Recompute WER/CER by tertile (+ overall) directly from a predictions CSV."""
    df = pd.read_csv(csv_path)
    result = stratified_evaluation(
        df, hyp_col="hypothesis", ref_col="gold_transcript", strata_col="nisqa_tertile"
    )
    by_stratum = {row["stratum"]: row for _, row in result.iterrows()}
    missing = [s for s in STRATA_ORDER if s not in by_stratum]
    if missing:
        raise ValueError(
            f"{csv_path}: stratified_evaluation is missing expected strata {missing}. "
            f"Found: {list(by_stratum.keys())}"
        )
    return {
        "wer": [by_stratum[s]["wer"] for s in STRATA_ORDER],
        "cer": [by_stratum[s]["cer"] for s in STRATA_ORDER],
    }


def plot(
    baseline_csv: str,
    finetuned_csv: str,
    output_path: str,
    *,
    baseline_label: str = "Baseline",
    finetuned_label: str = "Fine-tuned (ours)",
    subtitle: str | None = None,
) -> None:
    baseline = _stratified_wer_cer(baseline_csv)
    finetuned = _stratified_wer_cer(finetuned_csv)

    n_clips = len(pd.read_csv(finetuned_csv))
    if subtitle is None:
        subtitle = f"Gold-verified test set (n={n_clips} clips) — {baseline_label} vs. {finetuned_label}"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#c9c8c0",
        "axes.labelcolor": "#0b0b0b",
        "text.color": "#0b0b0b",
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
    })

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    x = np.arange(len(STRATA_ORDER))
    width = 0.34

    y_max = max(max(baseline["wer"]), max(baseline["cer"]),
                max(finetuned["wer"]), max(finetuned["cer"])) * 1.18

    for ax, metric, title in zip(
        axes, ["wer", "cer"], ["Word Error Rate (WER)", "Character Error Rate (CER)"]
    ):
        b = ax.bar(x - width / 2, baseline[metric], width, color=COLOR_BASELINE,
                    label=baseline_label, edgecolor="white", linewidth=0.5)
        f = ax.bar(x + width / 2, finetuned[metric], width, color=COLOR_FINETUNED,
                    label=finetuned_label, edgecolor="white", linewidth=0.5)

        for bars in (b, f):
            for rect in bars:
                h = rect.get_height()
                ax.annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9, color="#0b0b0b")

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(STRATA_DISPLAY, fontsize=10)
        ax.set_xlabel("NISQA quality tertile", fontsize=10, color="#52514e")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.yaxis.grid(True, color="#e7e6e0", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(left=False, bottom=False)
        ax.axhline(1.0, color="#c9c8c0", linewidth=0.8, linestyle="--", zorder=1)

    axes[0].set_ylabel("Error rate", fontsize=10, color="#52514e")
    axes[0].set_ylim(0, y_max)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=2, frameon=False, fontsize=10)
    fig.text(0.5, 0.93, subtitle, ha="center", fontsize=10, color="#52514e")

    plt.tight_layout(rect=[0, 0, 1, 0.88])

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        save_path = out.with_suffix(f".{ext}")
        plt.savefig(save_path, dpi=300, facecolor="white", bbox_inches="tight")
        print(f"Saved {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-csv", required=True)
    parser.add_argument("--finetuned-csv", required=True)
    parser.add_argument("--baseline-label", default="Baseline")
    parser.add_argument("--finetuned-label", default="Fine-tuned (ours)")
    parser.add_argument("--output", required=True, help="Output path without extension (saves .png and .pdf)")
    args = parser.parse_args()

    plot(
        args.baseline_csv,
        args.finetuned_csv,
        args.output,
        baseline_label=args.baseline_label,
        finetuned_label=args.finetuned_label,
    )
