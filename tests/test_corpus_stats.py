from pathlib import Path

import pandas as pd
import pytest

from src.data.corpus_stats import (
    duration_histogram,
    per_channel_summary,
    per_split_summary,
    to_latex_dataset_table,
)
from src.data.schema_1 import load_manifest
from src.data.split_dataset import assign_splits

FIXTURE = Path(__file__).parent / "fixtures" / "dummy_manifest.csv"


@pytest.fixture
def split_df():
    df = load_manifest(FIXTURE)
    df["split"] = assign_splits(df, ratios=(0.7, 0.15, 0.15), seed=42)
    return df


def test_duration_histogram_counts_sum_to_total_clips():
    df = load_manifest(FIXTURE)
    hist = duration_histogram(df, bin_width_sec=2.0)
    assert hist["count"].sum() == len(df)


def test_per_channel_summary_matches_manual_groupby():
    df = load_manifest(FIXTURE)
    summary = per_channel_summary(df)
    assert summary["n_clips"].sum() == len(df)
    assert len(summary) == df["channel_id"].nunique()
    # most-frequent channel from the fixture generator should be chan_news_A
    assert summary.index[0] == "chan_news_A"


def test_per_split_summary_requires_split_column():
    df = load_manifest(FIXTURE)  # split column present but empty
    with pytest.raises(ValueError, match="no populated 'split' column"):
        per_split_summary(df)


def test_per_split_summary_hours_sum_to_total(split_df):
    summary = per_split_summary(split_df)
    total_hours = round(split_df["duration_sec"].sum() / 3600, 3)
    assert abs(summary["n_hours"].sum() - total_hours) < 0.01


def test_latex_table_has_correct_row_count(split_df):
    tex = to_latex_dataset_table(split_df)
    # one row per non-empty split + a Total row
    n_splits = split_df["split"].nunique()
    assert tex.count(r"\\") >= n_splits + 1  # +1 for the Total row
    assert r"\begin{table}" in tex and r"\end{table}" in tex
    assert "Total" in tex
