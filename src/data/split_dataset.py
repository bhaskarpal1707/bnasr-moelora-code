"""
Video-disjoint train/dev/test splitting.

Implements the split-disjointness constraint from
paper/sections/03_problem_formulation.tex, Section 4.1:

    D = D_train . D_dev . D_test   (disjoint union)
    for all i in D_test, j in D_train: v_i != v_j

i.e. splitting happens at the *video* level, never the clip level -- two
clips from the same source video must never land on opposite sides of a
split, or the test set silently leaks information the model could have
memorized during training.

Assignment is deterministic given (seed, ratios) via a stable hash of each
video_id, so re-running this script never reshuffles an existing split
(important: once NISQA-tertile-stratified gold verification, Step 8, has
been done on a specific test set, that test set must not move under you).
"""
from __future__ import annotations

import hashlib
from typing import Optional, Sequence

import numpy as np
import pandas as pd


def _stable_unit_interval_hash(key: str, seed: int) -> float:
    """Deterministically map a string to a float in [0, 1), stable across
    Python processes/runs (unlike Python's built-in hash(), which is
    salted per-process by default) and dependent on `seed` so different
    seeds give genuinely different splits, not just a relabeling.
    """
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    # take the first 15 hex digits (60 bits) -- plenty of resolution, avoids
    # any float-precision edge cases from using the full 256-bit digest
    return int(h[:15], 16) / float(16**15)


def assign_splits(
    df: pd.DataFrame,
    *,
    video_col: str = "video_id",
    ratios: tuple[float, float, float] = (0.90, 0.05, 0.05),
    seed: int = 42,
    stratify_col: Optional[str] = None,
    n_strata: int = 3,
) -> pd.Series:
    """Return a pd.Series of {"train","dev","test"} aligned to df.index.

    Guarantees: every row sharing the same `video_col` value gets the same
    split label.

    If `stratify_col` is given (e.g. a per-clip NISQA score, once Step 9 has
    populated it), videos are first grouped into `n_strata` quantile bins by
    their *mean* stratify_col value, and the train/dev/test ratios are
    applied independently within each stratum -- this is what lets the dev
    and test sets end up roughly balanced across audio-quality tiers even
    though assignment still happens at the video level. Without
    stratify_col, splitting is a single unstratified pass over all videos.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"ratios must sum to 1.0, got {ratios} (sum={sum(ratios)})")
    if video_col not in df.columns:
        raise ValueError(f"'{video_col}' not found in dataframe columns")

    video_ids = df[video_col].unique()

    if stratify_col is not None:
        if stratify_col not in df.columns:
            raise ValueError(f"stratify_col='{stratify_col}' not found in dataframe columns")
        video_mean_strat = df.groupby(video_col)[stratify_col].mean()
        # rank-based quantile binning avoids assuming the stratify column is
        # normally distributed / avoids ties-at-the-edges issues that
        # pd.qcut can raise on small synthetic test data
        strata = pd.qcut(video_mean_strat.rank(method="first"), n_strata, labels=False)
        video_to_stratum = strata.to_dict()
    else:
        video_to_stratum = {v: 0 for v in video_ids}

    split_of_video: dict[str, str] = {}
    for stratum_id in sorted(set(video_to_stratum.values())):
        stratum_videos = [v for v in video_ids if video_to_stratum[v] == stratum_id]
        # deterministic pseudo-random ordering within the stratum
        ordered = sorted(stratum_videos, key=lambda v: _stable_unit_interval_hash(v, seed))
        n = len(ordered)
        n_train = round(n * ratios[0])
        n_dev = round(n * ratios[1])
        # whatever's left goes to test, so rounding never drops a video
        for i, v in enumerate(ordered):
            if i < n_train:
                split_of_video[v] = "train"
            elif i < n_train + n_dev:
                split_of_video[v] = "dev"
            else:
                split_of_video[v] = "test"

    return df[video_col].map(split_of_video)


def verify_split_disjointness(df: pd.DataFrame, *, video_col: str = "video_id", split_col: str = "split") -> None:
    """Raise AssertionError if any video_id appears under more than one
    split label. Call this after assign_splits (or after loading any
    manifest with an existing 'split' column) before trusting it.
    """
    counts = df.groupby(video_col)[split_col].nunique()
    offenders = counts[counts > 1]
    if len(offenders) > 0:
        raise AssertionError(
            f"{len(offenders)} video_id(s) span more than one split -- "
            f"disjointness violated. Examples: {offenders.index.tolist()[:5]}"
        )


def split_summary(df: pd.DataFrame, *, split_col: str = "split", duration_col: str = "duration_sec") -> pd.DataFrame:
    """Small human-readable summary table: clips / hours / videos per split."""
    g = df.groupby(split_col)
    return pd.DataFrame({
        "n_clips": g.size(),
        "n_hours": (g[duration_col].sum() / 3600).round(2),
        "n_videos": g["video_id"].nunique() if "video_id" in df.columns else np.nan,
    })


if __name__ == "__main__":
    import argparse

    from src.data.schema_1 import load_manifest, save_manifest  # local import, see tests/ for the packaged-import version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Input manifest CSV")
    parser.add_argument("--output", required=True, help="Output manifest CSV (with 'split' column filled)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.90)
    parser.add_argument("--dev-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--stratify-col", default=None, help="e.g. nisqa_score, once populated")
    args = parser.parse_args()

    df = load_manifest(args.manifest)
    df["split"] = assign_splits(
        df,
        ratios=(args.train_ratio, args.dev_ratio, args.test_ratio),
        seed=args.seed,
        stratify_col=args.stratify_col,
    )
    verify_split_disjointness(df)
    save_manifest(df, args.output)
    print(split_summary(df))
