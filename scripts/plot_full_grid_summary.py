"""
Bar charts of OVERALL WER and CER across the whole grid (zero-shot baseline +
all 9 trained configs), reading directly from the summary CSV that
run_full_grid_evaluation.py produces -- no numbers typed in by hand.

Usage:
    python3 scripts/plot_full_grid_summary.py \
        --summary-csv results/eval/full_grid/all_models_wer_cer_summary.csv \
        --output results/eval/full_grid/wer_cer_full_grid

Bars are colored by backbone family (zero-shot / Whisper / CTC), using the
project's validated 3-color categorical set (these three slots are the ones
proven safe to show together, per the data-viz skill's all-pairs check).
Works fine even if the grid run hasn't finished yet -- it just plots
whichever rows are in the summary CSV so far, so you can rerun this as the
nohup job progresses.
"""
from __future__ import annotations

import argparse
from pathlib import Path
c 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLOR_ZEROSHOT = "#2a78d6"  # categorical slot 1 (blue)
COLOR_WHISPER = "#eb6834"   # categorical slot 2 (orange)
COLOR_CTC = "#1baf7a"       # categorical slot 3 (aqua)

# Fixed display order so the chart looks the same regardless of the order
# rows happened to finish in (the summary CSV is written incrementally).
DISPLAY_ORDER = [
    "whisper_medium_zeroshot",
    "whisper_static_K1_r8_seed42",
    "whisper_oracle_K4_r8_seed42",
    "whisper_phi_pool_K3_r8_seed42",
    "whisper_phi_pool_K4_r8_seed42",
    "whisper_phi_ctr_K4_r8_seed42",
    "ctc_static_K1_r8_seed42",
    "ctc_oracle_K4_r8_seed42",
    "ctc_phi_pool_K4_r8_seed42",
    "ctc_phi_ctr_K4_r8_seed42",
]


def _color_for(label: str) -> str:
    if "zeroshot" in label:
        return COLOR_ZEROSHOT
    if label.startswith("whisper"):
        return COLOR_WHISPER
    if label.startswith("ctc"):
        return COLOR_CTC
    return "#9085e9"  # fallback (violet, categorical slot 7) for anything unrecognized


def plot(summary_csv: str, output_path: str) -> None:
    df = pd.read_csv(summary_csv)
    if df.empty:
        raise ValueError(f"{summary_csv} has no rows yet -- run the grid evaluation first.")

    order = [l for l in DISPLAY_ORDER if l in set(df["label"])]
    order += [l for l in df["label"] if l not in order]  # keep any unexpected extra rows too
    df = df.set_index("label").loc[order].reset_index()

    colors = [_color_for(l) for l in df["label"]]
    short_labels = [l.replace("_r8_seed42", "").replace("whisper_medium_zeroshot", "zero-shot") for l in df["label"]]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#c9c8c0",
        "axes.labelcolor": "#0b0b0b",
        "text.color": "#0b0b0b",
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
    })

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    x = np.arange(len(df))

    for ax, col, title in zip(axes, ["wer_overall", "cer_overall"], ["Overall WER", "Overall CER"]):
        bars = ax.bar(x, df[col], width=0.6, color=colors, edgecolor="white", linewidth=0.5)
        for rect, val in zip(bars, df[col]):
            ax.annotate(f"{val:.3f}", (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, rotation=30, ha="right", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.yaxis.grid(True, color="#e7e6e0", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(left=False, bottom=False)
        ax.set_ylim(0, max(df[col]) * 1.18)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLOR_ZEROSHOT, label="Zero-shot (no fine-tuning)"),
        plt.Rectangle((0, 0), 1, 1, color=COLOR_WHISPER, label="Whisper backbone"),
        plt.Rectangle((0, 0), 1, 1, color=COLOR_CTC, label="CTC backbone"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=3, frameon=False, fontsize=10)
    fig.text(0.5, 0.955, f"Gold-verified test set -- {len(df)} of {len(DISPLAY_ORDER)} models evaluated so far",
              ha="center", fontsize=10, color="#52514e")

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        save_path = out.with_suffix(f".{ext}")
        plt.savefig(save_path, dpi=300, facecolor="white", bbox_inches="tight")
        print(f"Saved {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--output", required=True, help="Output path without extension (saves .png and .pdf)")
    args = parser.parse_args()
    plot(args.summary_csv, args.output)
