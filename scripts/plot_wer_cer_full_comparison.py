"""
Produces three publication-quality figures comparing WER/CER between two
evaluation runs (typically a zero-shot baseline vs. a fine-tuned checkpoint),
broken out by NISQA quality tertile:

    1. Grouped bar chart   -- stratified mean WER/CER, baseline vs. fine-tuned
    2. Violin plot          -- per-clip WER/CER distribution, baseline vs. fine-tuned
    3. Dumbbell plot        -- baseline -> fine-tuned shift per tertile, with
                                delta annotations (the "improvement story")

Styled per the project's data-viz conventions (validated categorical palette,
single y-axis, direct value labels, no dual-axis, legend always present for
2+ series).

Reads directly from the per-clip prediction CSVs produced by
evaluate_checkpoint.py / evaluate_zeroshot_baseline.py (columns:
hypothesis, gold_transcript, nisqa_tertile). Stratified aggregate WER/CER
(used in the bar chart and dumbbell plot) is computed via the repo's own
stratified_evaluation() so the numbers always match the official metric
definition. Per-clip WER/CER (used only for the violin plot's distribution)
is computed locally with a standard word/character edit-distance ratio, so
this script has no extra dependencies beyond pandas / numpy / matplotlib.

Usage:
    python3 scripts/plot_wer_cer_full_comparison.py \
        --baseline-csv results/eval/whisper_medium_zeroshot_predictions.csv \
        --baseline-label "Zero-shot Whisper-medium (baseline)" \
        --finetuned-csv results/eval/whisper_static_K1_r8_seed42_final_predictions.csv \
        --finetuned-label "Gated-LoRA fine-tuned (ours)" \
        --output-dir results/eval/figures \
        --prefix wer_cer_baseline_vs_finetuned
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
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.evaluation.metrics import stratified_evaluation

# --------------------------------------------------------------------------- #
# Validated categorical palette (kept identical to the rest of the project)
# --------------------------------------------------------------------------- #
COLOR_BASELINE = "#2a78d6"    # slot 1 -- blue
COLOR_FINETUNED = "#eb6834"   # slot 2 -- orange
COLOR_GRID = "#e7e6e0"
COLOR_AXIS = "#c9c8c0"
COLOR_TEXT = "#0b0b0b"
COLOR_SUBTEXT = "#52514e"
COLOR_DELTA_GOOD = "#1f9d55"  # improvement (error rate went down)
COLOR_DELTA_BAD = "#d1373f"   # regression (error rate went up)

STRATA_ORDER = ["low", "med", "high", "overall"]
STRATA_DISPLAY = ["Low", "Med", "High", "Overall"]

BASE_RC = {
    "font.family": "DejaVu Sans",
    "axes.edgecolor": COLOR_AXIS,
    "axes.labelcolor": COLOR_TEXT,
    "text.color": COLOR_TEXT,
    "xtick.color": COLOR_SUBTEXT,
    "ytick.color": COLOR_SUBTEXT,
}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _edit_distance(a: list, b: list) -> int:
    """Standard Wagner-Fischer Levenshtein distance between two token lists."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = np.arange(m + 1)
    curr = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return int(prev[m])


def _clip_wer(hyp: str, ref: str) -> float:
    ref_tokens = str(ref).split()
    hyp_tokens = str(hyp).split()
    denom = max(len(ref_tokens), 1)
    return _edit_distance(hyp_tokens, ref_tokens) / denom


def _clip_cer(hyp: str, ref: str) -> float:
    ref_chars = list(str(ref))
    hyp_chars = list(str(hyp))
    denom = max(len(ref_chars), 1)
    return _edit_distance(hyp_chars, ref_chars) / denom


def _load_stratified_aggregate(csv_path: str) -> dict:
    """Official per-stratum WER/CER via the repo's stratified_evaluation()."""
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
        "wer": [float(by_stratum[s]["wer"]) for s in STRATA_ORDER],
        "cer": [float(by_stratum[s]["cer"]) for s in STRATA_ORDER],
    }


def _load_per_clip(csv_path: str, run_label: str) -> pd.DataFrame:
    """Per-clip WER/CER, long-format, for the violin plot."""
    df = pd.read_csv(csv_path).copy()
    df["nisqa_tertile"] = df["nisqa_tertile"].str.lower()
    df["wer"] = df.apply(lambda r: _clip_wer(r["hypothesis"], r["gold_transcript"]), axis=1)
    df["cer"] = df.apply(lambda r: _clip_cer(r["hypothesis"], r["gold_transcript"]), axis=1)
    df["run"] = run_label

    overall = df.copy()
    overall["nisqa_tertile"] = "overall"
    df = pd.concat([df, overall], ignore_index=True)
    df["nisqa_tertile"] = pd.Categorical(df["nisqa_tertile"], categories=STRATA_ORDER, ordered=True)
    return df[["nisqa_tertile", "run", "wer", "cer"]]


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(left=False, bottom=False)


def _save(fig, out_stub: Path) -> None:
    out_stub.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = out_stub.with_suffix(f".{ext}")
        fig.savefig(p, dpi=300, facecolor="white", bbox_inches="tight")
        print(f"Saved {p}")


# --------------------------------------------------------------------------- #
# 1. Grouped bar chart
# --------------------------------------------------------------------------- #
def plot_grouped_bar(baseline_agg, finetuned_agg, subtitle, baseline_label,
                      finetuned_label, out_stub: Path) -> None:
    plt.rcParams.update(BASE_RC)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    x = np.arange(len(STRATA_ORDER))
    width = 0.34

    y_max = max(max(baseline_agg["wer"]), max(baseline_agg["cer"]),
                max(finetuned_agg["wer"]), max(finetuned_agg["cer"])) * 1.18

    for ax, metric, title in zip(
        axes, ["wer", "cer"], ["Word Error Rate (WER)", "Character Error Rate (CER)"]
    ):
        b = ax.bar(x - width / 2, baseline_agg[metric], width, color=COLOR_BASELINE,
                    label=baseline_label, edgecolor="white", linewidth=0.5)
        f = ax.bar(x + width / 2, finetuned_agg[metric], width, color=COLOR_FINETUNED,
                    label=finetuned_label, edgecolor="white", linewidth=0.5)

        for bars in (b, f):
            for rect in bars:
                h = rect.get_height()
                ax.annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9, color=COLOR_TEXT)

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(STRATA_DISPLAY, fontsize=10)
        ax.set_xlabel("NISQA quality tertile", fontsize=10, color=COLOR_SUBTEXT)
        _style_axis(ax)
        ax.axhline(1.0, color=COLOR_AXIS, linewidth=0.8, linestyle="--", zorder=1)

    axes[0].set_ylabel("Error rate", fontsize=10, color=COLOR_SUBTEXT)
    axes[0].set_ylim(0, y_max)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Baseline vs. Fine-tuned: Error Rate by Quality Tertile",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.text(0.5, 0.93, subtitle, ha="center", fontsize=10, color=COLOR_SUBTEXT)

    plt.tight_layout(rect=[0, 0, 1, 0.86])
    _save(fig, out_stub)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 2. Violin plot
# --------------------------------------------------------------------------- #
def _draw_violin_pair(ax, per_clip_df, metric, baseline_label, finetuned_label):
    positions_b, positions_f, data_b, data_f = [], [], [], []
    for i, stratum in enumerate(STRATA_ORDER):
        vb = per_clip_df[(per_clip_df["nisqa_tertile"] == stratum) &
                          (per_clip_df["run"] == baseline_label)][metric].values
        vf = per_clip_df[(per_clip_df["nisqa_tertile"] == stratum) &
                          (per_clip_df["run"] == finetuned_label)][metric].values
        if len(vb) > 1:
            positions_b.append(i - 0.19)
            data_b.append(vb)
        if len(vf) > 1:
            positions_f.append(i + 0.19)
            data_f.append(vf)

    def _style_violin(parts, color):
        for pc in parts["bodies"]:
            pc.set_facecolor(color)
            pc.set_edgecolor(color)
            pc.set_alpha(0.55)
            pc.set_linewidth(1.2)
        for key in ("cmedians", "cmins", "cmaxes", "cbars"):
            if key in parts:
                parts[key].set_edgecolor(color)
                parts[key].set_linewidth(1.1 if key == "cmedians" else 0.8)

    if data_b:
        vp_b = ax.violinplot(data_b, positions=positions_b, widths=0.32,
                              showmedians=True, showextrema=True)
        _style_violin(vp_b, COLOR_BASELINE)
    if data_f:
        vp_f = ax.violinplot(data_f, positions=positions_f, widths=0.32,
                              showmedians=True, showextrema=True)
        _style_violin(vp_f, COLOR_FINETUNED)


def plot_violin(per_clip_df, subtitle, baseline_label, finetuned_label,
                 out_stub: Path) -> None:
    plt.rcParams.update(BASE_RC)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=False)

    for ax, metric, title in zip(
        axes, ["wer", "cer"], ["Word Error Rate (WER)", "Character Error Rate (CER)"]
    ):
        _draw_violin_pair(ax, per_clip_df, metric, baseline_label, finetuned_label)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_xticks(range(len(STRATA_ORDER)))
        ax.set_xticklabels(STRATA_DISPLAY, fontsize=10)
        ax.set_xlabel("NISQA quality tertile", fontsize=10, color=COLOR_SUBTEXT)
        ax.set_xlim(-0.6, len(STRATA_ORDER) - 0.4)
        _style_axis(ax)
        ax.set_ylim(bottom=0)

    axes[0].set_ylabel("Per-clip error rate", fontsize=10, color=COLOR_SUBTEXT)

    legend_handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COLOR_BASELINE,
               markersize=11, alpha=0.75, label=baseline_label),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COLOR_FINETUNED,
               markersize=11, alpha=0.75, label=finetuned_label),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Per-Clip Error Rate Distribution by Quality Tertile",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.text(0.5, 0.93, subtitle, ha="center", fontsize=10, color=COLOR_SUBTEXT)

    plt.tight_layout(rect=[0, 0, 1, 0.86])
    _save(fig, out_stub)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 3. Dumbbell plot
# --------------------------------------------------------------------------- #
def plot_dumbbell(baseline_agg, finetuned_agg, subtitle, baseline_label,
                   finetuned_label, out_stub: Path) -> None:
    plt.rcParams.update(BASE_RC)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True)
    y = np.arange(len(STRATA_ORDER))

    for ax, metric, title in zip(
        axes, ["wer", "cer"], ["Word Error Rate (WER)", "Character Error Rate (CER)"]
    ):
        b_vals = baseline_agg[metric]
        f_vals = finetuned_agg[metric]

        for i in range(len(STRATA_ORDER)):
            improved = f_vals[i] <= b_vals[i]
            line_color = COLOR_DELTA_GOOD if improved else COLOR_DELTA_BAD
            ax.plot([b_vals[i], f_vals[i]], [y[i], y[i]],
                     color=line_color, linewidth=2.4, zorder=2, alpha=0.85)

        ax.scatter(b_vals, y, s=110, color=COLOR_BASELINE, zorder=3,
                    edgecolor="white", linewidth=1.2, label=baseline_label)
        ax.scatter(f_vals, y, s=110, color=COLOR_FINETUNED, zorder=3,
                    edgecolor="white", linewidth=1.2, label=finetuned_label)

        for i in range(len(STRATA_ORDER)):
            delta = f_vals[i] - b_vals[i]
            rel = (delta / b_vals[i] * 100) if b_vals[i] else 0.0
            sign = "\u2212" if delta < 0 else "+"
            label = f"{sign}{abs(rel):.0f}%"
            x_right = max(b_vals[i], f_vals[i])
            ax.annotate(label, (x_right, y[i]), xytext=(10, 0),
                        textcoords="offset points", ha="left", va="center",
                        fontsize=9.5, fontweight="bold",
                        color=COLOR_DELTA_GOOD if delta <= 0 else COLOR_DELTA_BAD)

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.set_yticks(y)
        ax.set_yticklabels(STRATA_DISPLAY, fontsize=10.5)
        ax.set_xlabel("Error rate", fontsize=10, color=COLOR_SUBTEXT)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(left=False, bottom=False)
        ax.set_xlim(left=0)
        x_max = max(max(b_vals), max(f_vals))
        ax.set_xlim(0, x_max * 1.32)

    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Baseline \u2192 Fine-tuned: Error Rate Shift by Quality Tertile",
                 fontsize=13, fontweight="bold", y=1.03)
    fig.text(0.5, 0.93, subtitle, ha="center", fontsize=10, color=COLOR_SUBTEXT)
    fig.text(0.5, 0.02, "Labels show relative change; green = improvement, red = regression.",
              ha="center", fontsize=8.5, color=COLOR_SUBTEXT, style="italic")

    plt.tight_layout(rect=[0, 0.03, 1, 0.86])
    _save(fig, out_stub)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def make_all_plots(
    baseline_csv: str,
    finetuned_csv: str,
    output_dir: str,
    prefix: str,
    *,
    baseline_label: str = "Baseline",
    finetuned_label: str = "Fine-tuned (ours)",
) -> None:
    baseline_agg = _load_stratified_aggregate(baseline_csv)
    finetuned_agg = _load_stratified_aggregate(finetuned_csv)

    n_clips = len(pd.read_csv(finetuned_csv))
    subtitle = f"Gold-verified test set (n={n_clips} clips) \u2014 {baseline_label} vs. {finetuned_label}"

    out_dir = Path(output_dir)
    plot_grouped_bar(baseline_agg, finetuned_agg, subtitle, baseline_label,
                      finetuned_label, out_dir / f"{prefix}_grouped_bar")

    plot_dumbbell(baseline_agg, finetuned_agg, subtitle, baseline_label,
                  finetuned_label, out_dir / f"{prefix}_dumbbell")

    per_clip_baseline = _load_per_clip(baseline_csv, baseline_label)
    per_clip_finetuned = _load_per_clip(finetuned_csv, finetuned_label)
    per_clip_df = pd.concat([per_clip_baseline, per_clip_finetuned], ignore_index=True)
    plot_violin(per_clip_df, subtitle, baseline_label, finetuned_label,
                out_dir / f"{prefix}_violin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-csv", required=True)
    parser.add_argument("--finetuned-csv", required=True)
    parser.add_argument("--baseline-label", default="Baseline")
    parser.add_argument("--finetuned-label", default="Fine-tuned (ours)")
    parser.add_argument("--output-dir", required=True, help="Directory to save figures in")
    parser.add_argument("--prefix", default="wer_cer_comparison",
                         help="Filename prefix for the three output figures")
    args = parser.parse_args()

    make_all_plots(
        args.baseline_csv,
        args.finetuned_csv,
        args.output_dir,
        args.prefix,
        baseline_label=args.baseline_label,
        finetuned_label=args.finetuned_label,
    )
