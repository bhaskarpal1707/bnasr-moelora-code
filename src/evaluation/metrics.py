"""
Evaluation metrics -- Section 4.8 of the paper.

    WER(D') = sum_{(x,y*) in D'} EditDist_word(hat_y(x), y*)
              -----------------------------------------------
              sum_{(x,y*) in D'} |y*|_word

jiwer.wer computes exactly this pooled/corpus-level quantity (verified
directly: a two-sentence example was constructed with known per-sentence
WERs of 0.5 and 0.25, and jiwer.wer returned 0.3333... = 2/6, the POOLED
value, not 0.375, the naive per-utterance average -- confirming jiwer.wer
is the right primitive to build on, not merely assumed to be from its
name). CER is computed analogously via jiwer.cer.

CER is reported alongside WER throughout, not as an afterthought -- worth
emphasizing for Bengali specifically, where conjunct-consonant clusters and
matra (vowel sign) placement make word-boundary errors and character-level
errors tell meaningfully different stories about what actually went wrong.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import jiwer
import pandas as pd


def compute_wer(hypotheses: list[str], references: list[str]) -> float:
    if len(hypotheses) != len(references):
        raise ValueError(f"hypotheses ({len(hypotheses)}) and references ({len(references)}) must be the same length")
    if len(hypotheses) == 0:
        raise ValueError("Cannot compute WER over an empty set")
    return jiwer.wer(references, hypotheses)


def compute_cer(hypotheses: list[str], references: list[str]) -> float:
    if len(hypotheses) != len(references):
        raise ValueError(f"hypotheses ({len(hypotheses)}) and references ({len(references)}) must be the same length")
    if len(hypotheses) == 0:
        raise ValueError("Cannot compute CER over an empty set")
    return jiwer.cer(references, hypotheses)


def evaluate_predictions(
    df: pd.DataFrame, *, hyp_col: str = "hypothesis", ref_col: str = "gold_transcript",
) -> dict:
    """Overall WER/CER + basic counts for a set of predictions, e.g. one
    model variant's output over the full gold test set D_test.
    """
    hyps = df[hyp_col].tolist()
    refs = df[ref_col].tolist()
    return {
        "n_clips": len(df),
        "wer": compute_wer(hyps, refs),
        "cer": compute_cer(hyps, refs),
    }


def stratified_evaluation(
    df: pd.DataFrame,
    *,
    hyp_col: str = "hypothesis",
    ref_col: str = "gold_transcript",
    strata_col: str = "nisqa_tertile",
) -> pd.DataFrame:
    """Section 4.8: report WER(D_test) overall AND WER(D_test^(q)) per
    NISQA stratum q in {low, med, high}. Returns a DataFrame with one row
    per stratum plus an "overall" row, so this can be dropped straight into
    a results table (or a LaTeX-table generator, mirroring
    src/data/corpus_stats.py::to_latex_dataset_table's pattern).
    """
    rows = []
    for stratum, group in df.groupby(strata_col):
        result = evaluate_predictions(group, hyp_col=hyp_col, ref_col=ref_col)
        result["stratum"] = stratum
        rows.append(result)

    overall = evaluate_predictions(df, hyp_col=hyp_col, ref_col=ref_col)
    overall["stratum"] = "overall"
    rows.append(overall)

    return pd.DataFrame(rows)[["stratum", "n_clips", "wer", "cer"]]


def assign_nisqa_tertiles(df: pd.DataFrame, *, nisqa_col: str = "nisqa_score") -> pd.Series:
    """Section 4.1's quality-stratification quantile cutpoints, computed
    over whatever set df represents (must be called on D_test specifically,
    per the paper's definition -- computing cutpoints on a different set
    would silently change what "low/med/high" means).
    """
    q1, q2 = df[nisqa_col].quantile([1 / 3, 2 / 3])
    def bucket(score):
        if score <= q1:
            return "low"
        elif score <= q2:
            return "med"
        return "high"
    return df[nisqa_col].apply(bucket)


def plot_wer_by_tier(
    stratified_dfs: dict[str, pd.DataFrame],
    *,
    output_path: str,
    metric: str = "wer",
) -> None:
    """Grouped bar chart: one group per NISQA tertile (low/med/high), one
    bar per model variant within each group -- the H_d visualization
    (Section 4.9): does the gap between static and gated widen specifically
    on low-quality audio? stratified_dfs: {model_label: stratified_evaluation
    output}, e.g. {"static": ..., "phi_pool": ...}. Kept separate from
    src/data/corpus_stats.py::plot_duration_histogram's import-only-when-
    called pattern for the same reason (matplotlib stays an optional
    dependency for anything not actually plotting).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    tiers = ["low", "med", "high"]
    model_labels = list(stratified_dfs.keys())
    x = np.arange(len(tiers))
    width = 0.8 / max(len(model_labels), 1)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for i, label in enumerate(model_labels):
        df = stratified_dfs[label]
        values = [df[df["stratum"] == t][metric].iloc[0] * 100 if t in df["stratum"].values else 0 for t in tiers]
        ax.bar(x + i * width - 0.4 + width / 2, values, width, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([t.capitalize() for t in tiers])
    ax.set_ylabel(f"{metric.upper()} (%)")
    ax.set_xlabel("Audio quality tertile")
    ax.set_title(f"{metric.upper()} by audio quality tier and model variant")
    ax.legend()
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def to_latex_results_table(stratified_df: pd.DataFrame, *, model_name: str, caption: Optional[str] = None) -> str:
    r"""LaTeX booktabs table for one model variant's stratified results --
    same pattern as src/data/corpus_stats.py::to_latex_dataset_table, kept
    deliberately consistent so results tables across the paper share one
    visual style.
    """
    # model_name is very likely an ExperimentConfig.experiment_name (e.g.
    # "whisper_oracle_K4_r8_seed42"), which contains literal underscores --
    # invalid outside math mode if inserted unescaped into the (rendered)
    # caption text. Found via the same class of bug as
    # results_ingestion.py::_latex_escape; \label{} itself is NOT rendered
    # text so it's unaffected and left as-is.
    display_name = model_name.replace("_", r"\_")
    caption = caption or f"WER/CER for {display_name}, stratified by audio quality tertile."
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption} \todo{{Auto-generated by "
        r"src/evaluation/metrics.py -- regenerate from real model output "
        r"before submission, do not hand-edit these numbers.}}}",
        rf"\label{{tab:results-{model_name}}}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Stratum & Clips & WER (\%) & CER (\%) \\",
        r"\midrule",
    ]
    order = {"low": 0, "med": 1, "high": 2, "overall": 3}
    for _, row in stratified_df.sort_values("stratum", key=lambda s: s.map(order)).iterrows():
        sep = r"\midrule" if row["stratum"] == "overall" else None
        if sep:
            lines.append(sep)
        lines.append(f"{row['stratum']} & {int(row['n_clips'])} & {row['wer']*100:.2f} & {row['cer']*100:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)
