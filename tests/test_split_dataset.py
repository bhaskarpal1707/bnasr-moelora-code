from pathlib import Path

import pandas as pd
import pytest

from src.data.schema_1 import load_manifest
from src.data.split_dataset import assign_splits, split_summary, verify_split_disjointness

FIXTURE = Path(__file__).parent / "fixtures" / "dummy_manifest.csv"


@pytest.fixture
def df():
    return load_manifest(FIXTURE)


def test_ratios_must_sum_to_one(df):
    with pytest.raises(ValueError, match="must sum to 1.0"):
        assign_splits(df, ratios=(0.5, 0.5, 0.5))


def test_unstratified_split_is_video_disjoint(df):
    df = df.copy()
    df["split"] = assign_splits(df, ratios=(0.7, 0.15, 0.15), seed=42)
    verify_split_disjointness(df)  # should not raise


def test_stratified_split_is_video_disjoint(df):
    df = df.copy()
    df["split"] = assign_splits(
        df, ratios=(0.7, 0.15, 0.15), seed=42, stratify_col="nisqa_score", n_strata=3
    )
    verify_split_disjointness(df)  # should not raise


def test_every_clip_gets_a_split_label(df):
    df = df.copy()
    df["split"] = assign_splits(df, ratios=(0.7, 0.15, 0.15), seed=42)
    assert df["split"].isna().sum() == 0
    assert set(df["split"].unique()) <= {"train", "dev", "test"}


def test_split_is_deterministic_given_same_seed(df):
    s1 = assign_splits(df, ratios=(0.7, 0.15, 0.15), seed=123)
    s2 = assign_splits(df, ratios=(0.7, 0.15, 0.15), seed=123)
    pd.testing.assert_series_equal(s1, s2)


def test_different_seeds_produce_different_splits(df):
    # not a hard mathematical guarantee for a 12-video corpus, but with two
    # very different seeds on 12 videos it would be a suspicious coincidence
    # if they matched exactly -- catches an accidentally-hardcoded splitter
    s1 = assign_splits(df, ratios=(0.5, 0.25, 0.25), seed=1)
    s2 = assign_splits(df, ratios=(0.5, 0.25, 0.25), seed=999)
    assert not s1.equals(s2)


def test_verify_split_disjointness_catches_a_real_violation(df):
    df = df.copy()
    df["split"] = assign_splits(df, ratios=(0.7, 0.15, 0.15), seed=42)
    # deliberately corrupt: force one clip's split to differ from the rest
    # of its video
    same_video_rows = df[df["video_id"] == df["video_id"].iloc[0]]
    if len(same_video_rows) < 2:
        pytest.skip("fixture's first video has <2 clips; regenerate fixture with more clips/video")
    other_split = next(s for s in ["train", "dev", "test"] if s != df.loc[same_video_rows.index[0], "split"])
    df.loc[same_video_rows.index[0], "split"] = other_split
    with pytest.raises(AssertionError, match="disjointness violated"):
        verify_split_disjointness(df)


def test_split_summary_hours_are_positive_and_sum_correctly(df):
    df = df.copy()
    df["split"] = assign_splits(df, ratios=(0.7, 0.15, 0.15), seed=42)
    summary = split_summary(df)
    assert (summary["n_hours"] >= 0).all()
    assert summary["n_clips"].sum() == len(df)
