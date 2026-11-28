"""
Results ingestion (roadmap Step 35): parses TensorBoard logs (written by
src/training/logger.py::TrainingLogger during real training runs) into
aggregated tables, and builds the H_a-H_d comparison tables from Section
4.9 once real WER numbers exist (from src/evaluation/metrics.py, run
against real trained-model output on D_test).

Two halves, deliberately: parsing training logs (fully testable now, using
this project's OWN TrainingLogger to generate real synthetic logs) and
building hypothesis tables from a results DataFrame (structure is testable
now with synthetic WER numbers merged in; the real numbers only exist once
Phase 4 training actually runs on your GPU).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def parse_tensorboard_scalars(log_dir: str, *, tags: Optional[list[str]] = None) -> dict[str, list[tuple[int, float]]]:
    """Reads every (or the specified) scalar tag from a TensorBoard log
    directory. Returns {tag: [(step, value), ...]}, sorted by step.
    """
    ea = EventAccumulator(str(log_dir))
    ea.Reload()
    available_tags = ea.Tags().get("scalars", [])
    tags_to_read = tags if tags is not None else available_tags

    result = {}
    for tag in tags_to_read:
        if tag not in available_tags:
            continue
        events = ea.Scalars(tag)
        result[tag] = [(e.step, e.value) for e in events]
    return result


def summarize_run(log_dir: str) -> dict:
    """One run's summary: final value of every scalar tag (loss/total,
    loss/asr, loss/balance, gate/tau, expert_utilization/*), plus the
    number of logged steps. "Final" here means the last logged value, which
    is what you want for a completed run; for an in-progress run this is
    simply the most recent checkpoint of that metric, which is also usually
    the right thing to report.
    """
    all_scalars = parse_tensorboard_scalars(log_dir)
    summary = {}
    n_steps = 0
    for tag, series in all_scalars.items():
        if not series:
            continue
        summary[tag] = series[-1][1]
        n_steps = max(n_steps, series[-1][0])
    summary["n_logged_steps"] = n_steps
    return summary


def aggregate_grid_results(run_log_dirs: dict[str, str]) -> pd.DataFrame:
    """run_log_dirs: {experiment_name: log_dir path}, typically
    {config.experiment_name: f"results/logs/{config.experiment_name}"} for
    every config in the grid. Returns one row per experiment.
    """
    rows = []
    for experiment_name, log_dir in run_log_dirs.items():
        if not Path(log_dir).exists():
            continue
        row = {"experiment_name": experiment_name}
        row.update(summarize_run(log_dir))
        rows.append(row)
    return pd.DataFrame(rows)


_KNOWN_BACKBONES = ("whisper", "ctc")
_KNOWN_GATING_CONDITIONS = ("static", "oracle", "phi_pool", "phi_ctr")  # checked longest-pattern-first implicitly by construction order below


def parse_experiment_name(experiment_name: str) -> dict:
    """Inverse-ish of ExperimentConfig.experiment_name: extracts backbone,
    gating_condition, K, r, seed (and top_m if present) back out of the
    name string, so aggregate_grid_results' output can be grouped/filtered
    by these fields without re-loading every individual config YAML.

    NOTE: does NOT use naive split("_")[i] positional indexing. An earlier
    version did, and silently truncated "phi_pool"/"phi_ctr" to just "phi"
    (both contain an underscore themselves), which made every downstream
    isin(["phi_pool", "phi_ctr"]) filter in build_hb_table match zero rows
    -- caught by that function returning an empty DataFrame instead of
    raising, in a test that expected real rows. Fixed by matching against
    the known fixed vocabulary of backbone/gating_condition strings
    (small and stable, per ExperimentConfig's Literal types) instead of
    assuming a fixed token position.
    """
    backbone = next((b for b in _KNOWN_BACKBONES if experiment_name.startswith(b + "_")), None)
    if backbone is None:
        raise ValueError(f"Could not determine backbone from experiment_name: {experiment_name!r}")
    remainder = experiment_name[len(backbone) + 1:]

    gating_condition = next((g for g in _KNOWN_GATING_CONDITIONS if remainder.startswith(g + "_")), None)
    if gating_condition is None:
        raise ValueError(f"Could not determine gating_condition from experiment_name: {experiment_name!r}")
    remainder = remainder[len(gating_condition) + 1:]

    parsed = {"backbone": backbone, "gating_condition": gating_condition}
    for part in remainder.split("_"):
        if part.startswith("K") and part[1:].isdigit():
            parsed["K"] = int(part[1:])
        elif part.startswith("r") and part[1:].isdigit():
            parsed["lora_rank"] = int(part[1:])
        elif part.startswith("top") and part[3:].isdigit():
            parsed["top_m"] = int(part[3:])
        elif part.startswith("seed") and part[4:].isdigit():
            parsed["seed"] = int(part[4:])
    return parsed


def build_ha_table(results_df: pd.DataFrame, *, wer_col: str = "wer") -> pd.DataFrame:
    """H_a: WER(gated) < WER(static), per backbone. Requires results_df to
    already have `wer_col` populated (from real evaluation, Section 4.8) --
    raises a clear error rather than silently computing garbage if it's
    still all-NaN (i.e. only training-log metrics have landed so far, no
    real WER yet).
    """
    if wer_col not in results_df.columns or results_df[wer_col].isna().all():
        raise ValueError(
            f"'{wer_col}' column is missing or entirely NaN -- run real evaluation "
            "(src/evaluation/metrics.py) against trained-model output before building H_a."
        )

    parsed = results_df["experiment_name"].apply(parse_experiment_name).apply(pd.Series)
    df = pd.concat([results_df, parsed], axis=1)

    rows = []
    for backbone, group in df.groupby("backbone"):
        static_row = group[group["gating_condition"] == "static"]
        if static_row.empty:
            continue
        static_wer = static_row[wer_col].iloc[0]
        for _, row in group[group["gating_condition"] != "static"].iterrows():
            rows.append({
                "backbone": backbone,
                "gating_condition": row["gating_condition"],
                "wer_static": static_wer,
                "wer_gated": row[wer_col],
                "improvement": static_wer - row[wer_col],
                "h_a_supported": row[wer_col] < static_wer,
            })
    return pd.DataFrame(rows)


def build_hb_table(results_df: pd.DataFrame, *, wer_col: str = "wer") -> pd.DataFrame:
    """H_b: the oracle gap Delta_{b,phi} = WER(phi) - WER(oracle) is small
    relative to WER(static) - WER(oracle).
    """
    if wer_col not in results_df.columns or results_df[wer_col].isna().all():
        raise ValueError(f"'{wer_col}' column is missing or entirely NaN -- run real evaluation first.")

    parsed = results_df["experiment_name"].apply(parse_experiment_name).apply(pd.Series)
    df = pd.concat([results_df, parsed], axis=1)

    rows = []
    for backbone, group in df.groupby("backbone"):
        oracle_row = group[group["gating_condition"] == "oracle"]
        static_row = group[group["gating_condition"] == "static"]
        if oracle_row.empty or static_row.empty:
            continue
        wer_oracle = oracle_row[wer_col].iloc[0]
        wer_static = static_row[wer_col].iloc[0]
        ceiling_gap = wer_static - wer_oracle
        for _, row in group[group["gating_condition"].isin(["phi_pool", "phi_ctr"])].iterrows():
            delta = row[wer_col] - wer_oracle
            rows.append({
                "backbone": backbone,
                "gating_condition": row["gating_condition"],
                "wer_oracle": wer_oracle,
                "wer_phi": row[wer_col],
                "delta": delta,
                "ceiling_gap": ceiling_gap,
                "fraction_of_gap_closed": 1 - (delta / ceiling_gap) if ceiling_gap != 0 else float("nan"),
            })
    return pd.DataFrame(rows)


# ============================================================================
# LaTeX table generators -- same booktabs pattern as
# src/data/corpus_stats.py::to_latex_dataset_table and
# src/evaluation/metrics.py::to_latex_results_table, kept visually
# consistent across the whole paper deliberately.
# ============================================================================

def _latex_escape(s: str) -> str:
    """Escapes LaTeX special characters in arbitrary string data before
    it's inserted into a generated table -- found necessary the hard way:
    gating_condition values "phi_pool"/"phi_ctr" contain a literal
    underscore, which is invalid outside math mode and produced a cascade
    of "Missing $ inserted" errors when inserted unescaped into a table
    cell. Applied to every string field below that isn't already a fixed,
    known-safe literal (e.g. the column headers themselves).
    """
    replacements = {
        "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#",
        "$": r"\$", "{": r"\{", "}": r"\}",
    }
    for char, escaped in replacements.items():
        s = s.replace(char, escaped)
    return s


def to_latex_ha_table(ha_df: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{H$_a$: does gating improve over the static (non-gated) "
        r"baseline? WER$_s$/WER$_g$: static/gated WER (\%). "
        r"\todo{Auto-generated by "
        r"src/evaluation/results\_ingestion.py::to\_latex\_ha\_table -- "
        r"regenerate from real WER once Phase 4 training completes.}}",
        r"\label{tab:h_a}",
        r"\begin{tabular}{@{}llrrrc@{}}",
        r"\toprule",
        r"Backbone & Condition & WER$_s$ & WER$_g$ & $\Delta$ & H$_a$ \\",
        r"\midrule",
    ]
    for _, row in ha_df.iterrows():
        supported = r"\checkmark" if row["h_a_supported"] else r"$\times$"
        lines.append(
            f"{_latex_escape(row['backbone'])} & {_latex_escape(row['gating_condition'])} & {row['wer_static']*100:.2f} & "
            f"{row['wer_gated']*100:.2f} & {row['improvement']*100:+.2f} & {supported} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def to_latex_hb_table(hb_df: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{H$_b$: how close does unsupervised gating get to the "
        r"capacity-matched oracle ceiling? WER$_o$/WER$_\phi$: oracle/"
        r"unsupervised-gated WER (\%). \todo{Auto-generated -- "
        r"regenerate from real WER once Phase 4 training completes.}}",
        r"\label{tab:h_b}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Backbone & Condition & WER$_o$ & WER$_\phi$ & Gap & Closed \\",
        r"\midrule",
    ]
    for _, row in hb_df.iterrows():
        gap_closed = row["fraction_of_gap_closed"]
        gap_closed_str = f"{gap_closed*100:.1f}\\%" if pd.notna(gap_closed) else "--"
        lines.append(
            f"{_latex_escape(row['backbone'])} & {_latex_escape(row['gating_condition'])} & {row['wer_oracle']*100:.2f} & "
            f"{row['wer_phi']*100:.2f} & {row['ceiling_gap']*100:.2f} & {gap_closed_str} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def plot_training_curves(
    log_dir: str,
    output_path: str,
    *,
    train_tag: str = "loss/total",
    val_tag: str = "loss/validation",
) -> None:
    """Reads a run's TensorBoard log (via parse_tensorboard_scalars above,
    not new/separate log-reading logic) and saves a static PNG of training
    loss and (if present) validation loss vs. step -- for saving a plot
    after a run finishes, complementing (not replacing) TensorBoard's own
    live browser view. Works on a run that's still in progress too, since
    it just reads whatever has been logged so far.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scalars = parse_tensorboard_scalars(log_dir, tags=[train_tag, val_tag])

    fig, ax = plt.subplots(figsize=(8, 5))
    if train_tag in scalars and scalars[train_tag]:
        steps, values = zip(*scalars[train_tag])
        ax.plot(steps, values, label="train loss", color="tab:blue")
    if val_tag in scalars and scalars[val_tag]:
        steps, values = zip(*scalars[val_tag])
        ax.plot(steps, values, label="validation loss", color="tab:orange", marker="o", markersize=4)

    if not ax.lines:
        raise ValueError(
            f"No data found for tags {train_tag!r}/{val_tag!r} in {log_dir} -- "
            "confirm the log directory path and that training has logged at least one step."
        )

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title(f"Training curves: {Path(log_dir).name}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Save a training-curves PNG from a TensorBoard log directory.")
    parser.add_argument("--log-dir", required=True, help="e.g. results/logs/whisper_static_K1_r8_seed42")
    parser.add_argument("--output", required=True, help="e.g. results/plots/whisper_static_K1_r8_seed42.png")
    args = parser.parse_args()
    plot_training_curves(args.log_dir, args.output)
    print(f"Saved {args.output}")
