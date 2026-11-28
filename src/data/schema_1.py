"""
Dataset manifest schema.

Every downstream script in this project (splitting, bucketing, NISQA scoring,
training, evaluation) reads/writes a single flat manifest (CSV or Parquet)
with the columns defined here. Keeping one shared schema module means a
column rename never has to be hunted down across five different scripts.

Corresponds to the notation in paper/sections/03_problem_formulation.tex,
Section 4.1: each row is one clip x_i, with subtitle_text = tilde-y_i
(unverified), video_id = v_i, channel_id = c_i.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd

# --- required columns and their dtypes -------------------------------------
# gold_transcript / nisqa_score / split are populated by later pipeline
# stages (Steps 8, 9, 5-splitting respectively) and may legitimately be
# empty/NaN before those stages run -- they are still required *columns*,
# just not required to be *filled* at every stage. See `REQUIRED_FILLED`
# below for the stricter check used right before training.
REQUIRED_COLUMNS = {
    "clip_id": "object",       # unique string id, e.g. "vid001_clip0042"
    "audio_path": "object",    # path to the audio file, NEVER committed to git
    "subtitle_text": "object", # unverified, subtitle-derived reference (tilde-y_i)
    "video_id": "object",      # source YouTube video id (v_i) -- for split disjointness
    "channel_id": "object",    # source YouTube channel id (c_i) -- for oracle bucketing
    "duration_sec": "float64",
    "nisqa_score": "float64",   # filled by Step 9; NaN until then
    "gold_transcript": "object",  # filled only for verified dev/test clips (y*_i); else NaN
    "split": "object",          # "train" / "dev" / "test"; filled by split_dataset.py
}

# Columns that MUST be non-null before a training run is launched. Kept
# separate from REQUIRED_COLUMNS because early-pipeline manifests
# legitimately have NaN nisqa_score / gold_transcript / split.
REQUIRED_FILLED_FOR_TRAINING = [
    "clip_id", "audio_path", "subtitle_text", "video_id", "channel_id",
    "duration_sec", "split",
]


class ManifestValidationError(ValueError):
    pass


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load a manifest CSV and validate its columns/dtypes.

    Deliberately does NOT check file existence at audio_path -- that would
    make this function unusable on a machine that doesn't have the audio
    (e.g. this repo, or a CI runner). Use `verify_audio_paths` separately
    on a machine that actually has the corpus.
    """
    path = Path(path)
    # Force object-dtype columns to stay as strings (not inferred as float64
    # when a column happens to be all-empty/all-NaN in the CSV, e.g. an
    # unpopulated gold_transcript column pre-Step-8 annotation) -- caught by
    # a real FutureWarning when annotate_gold.py tried to write text into a
    # float64-inferred gold_transcript column. See annotate_gold.py tests.
    object_cols = [c for c, dtype in REQUIRED_COLUMNS.items() if dtype == "object"]
    df = pd.read_csv(path, dtype={c: "object" for c in object_cols})
    validate_manifest(df)
    return df


def validate_manifest(df: pd.DataFrame, *, require_filled_for_training: bool = False) -> None:
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ManifestValidationError(f"Manifest is missing required columns: {sorted(missing)}")

    if df["clip_id"].duplicated().any():
        dupes = df.loc[df["clip_id"].duplicated(), "clip_id"].tolist()[:5]
        raise ManifestValidationError(f"Duplicate clip_id values found (first 5): {dupes}")

    if (df["duration_sec"] <= 0).any():
        raise ManifestValidationError("duration_sec must be strictly positive for every clip")

    if require_filled_for_training:
        for col in REQUIRED_FILLED_FOR_TRAINING:
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                raise ManifestValidationError(
                    f"Column '{col}' has {n_missing} missing values but is required before training"
                )
        valid_splits = {"train", "dev", "test"}
        bad_splits = set(df["split"].dropna().unique()) - valid_splits
        if bad_splits:
            raise ManifestValidationError(f"Unexpected split labels: {bad_splits} (expected {valid_splits})")


def save_manifest(df: pd.DataFrame, path: str | Path) -> None:
    validate_manifest(df)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


@dataclasses.dataclass(frozen=True)
class CorpusStats:
    """Lightweight summary used by docs/compute_budget.md and the eventual
    dataset section of the paper (Section 4.1). Computed, never hand-typed,
    so the numbers in the paper can always be regenerated from the manifest.
    """
    n_clips: int
    n_hours: float
    n_videos: int
    n_channels: int

    @classmethod
    def from_manifest(cls, df: pd.DataFrame) -> "CorpusStats":
        return cls(
            n_clips=len(df),
            n_hours=round(df["duration_sec"].sum() / 3600, 2),
            n_videos=df["video_id"].nunique(),
            n_channels=df["channel_id"].nunique(),
        )
