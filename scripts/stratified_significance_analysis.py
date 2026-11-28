"""
Two analyses on top of the already-evaluated Whisper grid, using only the
per-clip predictions CSVs already on disk (no GPU, no retraining needed):

1. NISQA-TERTILE BREAKDOWN across the 5 final clean models (static, oracle,
   phi_pool K3_v2, phi_pool K4_v2, phi_ctr K4_v2). This is the paper's
   actual thesis test: does the gating mechanism's advantage (if any)
   concentrate on noisy (low-NISQA) audio specifically, rather than being
   a uniform, condition-blind improvement? An overall WER number can't
   answer that -- the per-tertile breakdown can.

2. PAIRED BOOTSTRAP SIGNIFICANCE TEST, static vs phi_pool_K3_v2 by default
   (your current headline comparison: 0.415 vs 0.398 WER). On 967 test
   clips a ~1.7-point WER gap could plausibly be sampling noise -- this
   resamples clips with replacement many times, recomputes both systems'
   corpus-level WER on the *same* resampled clips each time (paired, so
   per-clip difficulty variance cancels out), and reports a 95% CI and
   p-value on the WER difference.

Both reuse the project's own stratified_evaluation() for every WER/CER
number, so results are guaranteed consistent with every number already in
your summary table -- nothing here is a different metric definition.

Usage:
    python3 scripts/stratified_significance_analysis.py \
        --predictions-dir results/eval/full_grid \
        --output-dir results/eval/full_grid/analysis \
        --compare whisper_static_K1_r8_seed42 whisper_phi_pool_K3_r8_seed42_v2 \
        --n-bootstrap 2000  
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.metrics import stratified_evaluation

# ---- validated categorical palette ----
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"
)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"

# The 5 final, clean Whisper-backbone models -- same set as the headline
# comparison chart. (label, display name, color)
FINAL_MODELS = [
    ("whisper_static_K1_r8_seed42", "static (K=1)", ORANGE),
    ("whisper_oracle_K4_r8_seed42", "oracle (K=4)", VIOLET),
    ("whisper_phi_pool_K3_r8_seed42_v2", "phi_pool (K=3)", AQUA),
    ("whisper_phi_pool_K4_r8_seed42_v2", "phi_pool (K=4)", YELLOW),
    ("whisper_phi_ctr_K4_r8_seed42_v2", "phi_ctr (K=4)", MAGENTA),
]


def load_predictions(predictions_dir: str, label: str) -> pd.DataFrame:
    path = Path(predictions_dir) / f"{label}_final_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path} -- make sure inference has been run for '{label}' "
            f"and its predictions CSV is in {predictions_dir}."
        )
    df = pd.read_csv(path)
    missing = {"hypothesis", "gold_transcript"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s) {missing}")
    return df


# =========================================================================
# 1. NISQA-tertile breakdown
# =========================================================================
def tertile_breakdown(predictions_dir: str, output_dir: Path) -> pd.DataFrame:
    rows = []
    for label, name, color in FINAL_MODELS:
        df = load_predictions(predictions_dir, label)
        if "nisqa_tertile" not in df.columns:
            raise ValueError(
                f"{label}'s predictions CSV has no 'nisqa_tertile' column -- "
                f"was it produced by the current evaluate_checkpoint.py?"
            )
        result = stratified_evaluation(
            df, hyp_col="hypothesis", ref_col="gold_transcript", strata_col="nisqa_tertile"
        )
        for _, r in result.iterrows():
            rows.append({
                "label": label, "name": name, "color": color,
                "stratum": r["stratum"], "wer": r["wer"], "cer": r["cer"],
                "n_clips": r["n_clips"],
            })

    out = pd.DataFrame(rows)
    out_csv = output_dir / "nisqa_tertile_breakdown.csv"
    out.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}\n")

    print("--- WER by tertile ---")
    print(out.pivot(index="name", columns="stratum", values="wer").round(3).to_string())
    print("\n--- CER by tertile ---")
    print(out.pivot(index="name", columns="stratum", values="cer").round(3).to_string())
    return out


def plot_tertile(out: pd.DataFrame, output_path: Path) -> None:
    strata_order = ["low", "med", "high"]
    strata_present = [s for s in strata_order if s in set(out["stratum"])]
    if not strata_present:
        print("No low/med/high strata found (only 'overall') -- skipping tertile plot.")
        return

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    })

    fig, ax = plt.subplots(figsize=(11, 6.6))
    n_models = len(FINAL_MODELS)
    width = 0.8 / n_models
    x_base = np.arange(len(strata_present))

    for i, (label, name, color) in enumerate(FINAL_MODELS):
        sub = out[out["label"] == label].set_index("stratum")
        vals = [sub.loc[s, "wer"] if s in sub.index else np.nan for s in strata_present]
        xs = x_base + (i - n_models / 2 + 0.5) * width
        ax.bar(xs, vals, width=width * 0.92, color=color, label=name)
        for xi, v in zip(xs, vals):
            if not np.isnan(v):
                ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 2), textcoords="offset points",
                            ha="center", fontsize=7.5)

    ax.set_xticks(x_base)
    ax.set_xticklabels([s.upper() for s in strata_present], fontsize=12, fontweight="bold")
    ax.set_ylabel("WER")
    ax.set_title("WER by NISQA quality tertile  (LOW = noisiest audio)",
                  fontsize=13, fontweight="bold", loc="left", pad=55)
    ax.legend(frameon=False, fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(left=False, bottom=False)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        p = output_path.with_suffix(f".{ext}")
        plt.savefig(p, dpi=300, bbox_inches="tight", facecolor=SURFACE)
        print(f"Saved {p}")


# =========================================================================
# 2. Paired bootstrap significance test
# =========================================================================
def bootstrap_significance(
    predictions_dir: str, label_a: str, label_b: str,
    n_boot: int = 2000, seed: int = 0,
) -> np.ndarray:
    df_a = load_predictions(predictions_dir, label_a)
    df_b = load_predictions(predictions_dir, label_b)

    if len(df_a) != len(df_b):
        raise ValueError(
            f"{label_a} has {len(df_a)} clips, {label_b} has {len(df_b)} -- "
            f"not the same test set, can't do a paired test."
        )

    key_col = next((c for c in ("clip_id", "audio_path", "path") if c in df_a.columns and c in df_b.columns), None)
    if key_col is not None:
        df_a = df_a.sort_values(key_col).reset_index(drop=True)
        df_b = df_b.sort_values(key_col).reset_index(drop=True)
        if not (df_a[key_col].astype(str).values == df_b[key_col].astype(str).values).all():
            raise ValueError(
                f"Clip identifiers in column '{key_col}' don't match between {label_a} and {label_b} "
                f"after sorting -- these don't look like the same evaluation set in the same clips."
            )
    else:
        print(f"WARNING: no shared id column (clip_id/audio_path/path) found -- "
              f"assuming row order already corresponds to the same clips. Verify this is true.")

    n = len(df_a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)

    print(f"\nRunning paired bootstrap: {label_a} vs {label_b}  (n_clips={n}, n_bootstrap={n_boot})")
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub_a, sub_b = df_a.iloc[idx], df_b.iloc[idx]
        wer_a = stratified_evaluation(sub_a, hyp_col="hypothesis", ref_col="gold_transcript",
                                       strata_col="nisqa_tertile")
        wer_b = stratified_evaluation(sub_b, hyp_col="hypothesis", ref_col="gold_transcript",
                                       strata_col="nisqa_tertile")
        wa = wer_a.loc[wer_a["stratum"] == "overall", "wer"].iloc[0]
        wb = wer_b.loc[wer_b["stratum"] == "overall", "wer"].iloc[0]
        diffs[i] = wa - wb
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n_boot}")

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # two-sided p-value: how often the bootstrap difference crosses 0 relative to the observed sign
    p_value = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))

    print(f"\n--- Result: {label_a}  vs  {label_b} ---")
    print(f"Mean WER difference ({label_a} - {label_b}): {diffs.mean():+.4f}")
    print(f"95% CI on the difference: [{ci_low:+.4f}, {ci_high:+.4f}]")
    print(f"Approx. two-sided p-value: {p_value:.4f}")
    if ci_low > 0:
        print(f"-> {label_b} is SIGNIFICANTLY better (lower WER) than {label_a} at the 95% level.")
    elif ci_high < 0:
        print(f"-> {label_a} is SIGNIFICANTLY better (lower WER) than {label_b} at the 95% level.")
    else:
        print(f"-> NOT statistically significant at the 95% level (CI includes 0) -- "
              f"treat the point-estimate gap as inconclusive on its own.")
    return diffs


# =========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions-dir", required=True,
                         help="Folder with {label}_final_predictions.csv for each model (e.g. results/eval/full_grid)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--compare", nargs=2, metavar=("LABEL_A", "LABEL_B"),
                         default=["whisper_static_K1_r8_seed42", "whisper_phi_pool_K3_r8_seed42_v2"],
                         help="Two labels to run the paired bootstrap significance test on (default: static vs phi_pool K3_v2)")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--skip-tertile", action="store_true")
    parser.add_argument("--skip-significance", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_tertile:
        tertile_df = tertile_breakdown(args.predictions_dir, out_dir)
        plot_tertile(tertile_df, out_dir / "nisqa_tertile_breakdown")

    if not args.skip_significance:
        diffs = bootstrap_significance(
            args.predictions_dir, args.compare[0], args.compare[1],
            n_boot=args.n_bootstrap,
        )
        np.save(out_dir / f"bootstrap_diffs_{args.compare[0]}_vs_{args.compare[1]}.npy", diffs)
