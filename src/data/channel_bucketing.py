"""
Frequency-ranked channel bucketing -- implements c^K(x) from
paper/sections/03_problem_formulation.tex, Section 4.7:

    c^K(x) = rank(c(x))   if c(x) is among the top-(K-1) most frequent
                          channels in D_train
             K            otherwise (pooled "other" bucket)

Used to build the capacity-matched oracle gating condition (Part 3 / Section
4.7 design decision): the oracle gate is g(x) = e_{c^K(x)}, using the SAME
K as the unsupervised gating conditions, so any WER gap between oracle and
unsupervised gating is attributable to routing quality, not expert count.

Design decisions baked into this module (see the paper section + project
notes for the reasoning, not repeated here):
  - Bucket assignment is fit on D_train channel frequencies ONLY, then
    applied unchanged to dev/test. A channel that's rare/absent in train but
    appears in dev/test falls into the "other" bucket -- this is correct
    behavior, not a bug: the oracle should not get information about
    dev/test-only channels it never saw during training.
  - Ties in frequency are broken deterministically (alphabetically by
    channel_id) so bucket assignment is reproducible across runs.
"""
from __future__ import annotations

from typing import Dict

import pandas as pd


def fit_channel_buckets(
    train_df: pd.DataFrame,
    *,
    K: int,
    channel_col: str = "channel_id",
) -> Dict[str, int]:
    """Return a mapping {channel_id -> bucket_index in [0, K-1]}.

    Buckets 0..K-2 are the (K-1) most frequent channels in train_df, ranked
    by descending clip count (ties broken alphabetically for determinism).
    Bucket K-1 is the pooled "other" bucket, covering every channel not in
    the top-(K-1) -- this includes channels present in train_df but outside
    the top-(K-1), AND (via `apply_channel_buckets`) any channel never seen
    in train_df at all.
    """
    if K < 2:
        raise ValueError(f"K must be >= 2 (need at least one named channel bucket plus 'other'), got {K}")
    if channel_col not in train_df.columns:
        raise ValueError(f"'{channel_col}' not found in dataframe columns")

    counts = train_df[channel_col].value_counts()
    # deterministic tie-break: sort by (-count, channel_id) rather than
    # relying on value_counts()'s internal tie order, which is not
    # guaranteed stable across pandas versions
    ordered_channels = sorted(counts.index, key=lambda c: (-counts[c], str(c)))

    n_named_buckets = K - 1
    top_channels = ordered_channels[:n_named_buckets]

    bucket_map: Dict[str, int] = {ch: i for i, ch in enumerate(top_channels)}
    other_bucket_index = K - 1
    for ch in ordered_channels[n_named_buckets:]:
        bucket_map[ch] = other_bucket_index

    return bucket_map


def apply_channel_buckets(
    df: pd.DataFrame,
    bucket_map: Dict[str, int],
    *,
    K: int,
    channel_col: str = "channel_id",
) -> pd.Series:
    """Apply a bucket_map (from fit_channel_buckets, fit on train only) to
    any dataframe (train, dev, or test). Channels absent from bucket_map
    (i.e. never seen in the training split the map was fit on) are sent to
    the "other" bucket (index K-1), matching the c^K(x) definition.
    """
    other_bucket_index = K - 1
    return df[channel_col].map(lambda c: bucket_map.get(c, other_bucket_index))


def bucket_summary(df: pd.DataFrame, bucket_col: str, channel_col: str = "channel_id") -> pd.DataFrame:
    """Human-readable check: which channels landed in which bucket, and how
    impure the "other" bucket is (how many distinct channels it absorbed) --
    the honesty-preserving diagnostic called for in the paper's Section 4.7
    limitation note.
    """
    g = df.groupby(bucket_col)
    return pd.DataFrame({
        "n_clips": g.size(),
        "n_distinct_channels": g[channel_col].nunique(),
        "channels": g[channel_col].unique().apply(lambda arr: sorted(arr.tolist())),
    })


if __name__ == "__main__":
    import argparse

    from src.data.schema_1 import load_manifest, save_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Manifest CSV with a 'split' column already filled")
    parser.add_argument("--output", required=True)
    parser.add_argument("--K", type=int, required=True, help="Number of experts / buckets (matches the unsupervised gating condition's K)")
    args = parser.parse_args()

    df = load_manifest(args.manifest)
    if "split" not in df.columns or df["split"].isna().any():
        raise SystemExit("Manifest must have a fully-populated 'split' column -- run split_dataset.py first")

    train_df = df[df["split"] == "train"]
    bucket_map = fit_channel_buckets(train_df, K=args.K)
    df[f"oracle_bucket_K{args.K}"] = apply_channel_buckets(df, bucket_map, K=args.K)

    save_manifest(df, args.output)
    print(bucket_summary(df, f"oracle_bucket_K{args.K}"))
