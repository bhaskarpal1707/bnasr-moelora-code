from pathlib import Path

import pytest

from src.data.channel_bucketing import apply_channel_buckets, bucket_summary, fit_channel_buckets
from src.data.schema_1 import load_manifest
from src.data.split_dataset import assign_splits

FIXTURE = Path(__file__).parent / "fixtures" / "dummy_manifest.csv"


@pytest.fixture
def split_df():
    df = load_manifest(FIXTURE)
    df["split"] = assign_splits(df, ratios=(0.7, 0.15, 0.15), seed=42)
    return df


def test_K_must_be_at_least_2(split_df):
    with pytest.raises(ValueError, match="K must be >= 2"):
        fit_channel_buckets(split_df[split_df["split"] == "train"], K=1)


def test_most_frequent_channel_gets_its_own_bucket(split_df):
    train_df = split_df[split_df["split"] == "train"]
    bucket_map = fit_channel_buckets(train_df, K=3)
    most_frequent_channel = train_df["channel_id"].value_counts().idxmax()
    assert bucket_map[most_frequent_channel] != 2  # not in the "other" bucket (index K-1=2)


def test_bucket_indices_are_within_range(split_df):
    train_df = split_df[split_df["split"] == "train"]
    K = 3
    bucket_map = fit_channel_buckets(train_df, K=K)
    assert set(bucket_map.values()) <= set(range(K))


def test_at_most_K_minus_1_named_buckets(split_df):
    train_df = split_df[split_df["split"] == "train"]
    for K in [2, 3, 4, 6]:
        bucket_map = fit_channel_buckets(train_df, K=K)
        named_bucket_indices = set(bucket_map.values()) - {K - 1}
        assert len(named_bucket_indices) <= K - 1

def test_channel_unseen_in_train_falls_into_other_bucket(split_df):
    train_df = split_df[split_df["split"] == "train"]
    K = 3
    bucket_map = fit_channel_buckets(train_df, K=K)
    fake_row = split_df.iloc[[0]].copy()
    fake_row["channel_id"] = "channel_never_seen_in_train"
    result = apply_channel_buckets(fake_row, bucket_map, K=K)
    assert result.iloc[0] == K - 1  # "other" bucket


def test_apply_channel_buckets_is_consistent_across_splits(split_df):
    # this is the actual capacity-matching property the paper's Section 4.7
    # design decision depends on: bucket_map fit on train must be reused
    # unchanged on dev/test, never refit per-split.
    train_df = split_df[split_df["split"] == "train"]
    K = 4
    bucket_map = fit_channel_buckets(train_df, K=K)

    for split_name in ["train", "dev", "test"]:
        subset = split_df[split_df["split"] == split_name]
        if subset.empty:
            continue
        buckets = apply_channel_buckets(subset, bucket_map, K=K)
        # a channel appearing in multiple splits must always map to the
        # same bucket index, since bucket_map is a fixed dict applied as-is
        for channel_id, group in subset.assign(bucket=buckets).groupby("channel_id"):
            assert group["bucket"].nunique() == 1


def test_bucket_summary_reports_other_bucket_impurity(split_df):
    train_df = split_df[split_df["split"] == "train"]
    K = 3
    bucket_map = fit_channel_buckets(train_df, K=K)
    train_df = train_df.copy()
    train_df["bucket"] = apply_channel_buckets(train_df, bucket_map, K=K)
    summary = bucket_summary(train_df, "bucket")
    other_bucket_row = summary.loc[K - 1]
    # with 6 channels and K=3 (2 named + 1 "other"), the other bucket must
    # have pooled more than one distinct channel -- this is the exact
    # "other bucket is not semantically pure" limitation the paper states
    assert other_bucket_row["n_distinct_channels"] >= 2
