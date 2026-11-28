from pathlib import Path

import pandas as pd
import pytest

from src.data.schema_1 import (
    CorpusStats,
    ManifestValidationError,
    load_manifest,
    validate_manifest,
)

FIXTURE = Path(__file__).parent / "fixtures" / "dummy_manifest.csv"


def test_load_manifest_succeeds_on_fixture():
    df = load_manifest(FIXTURE)
    assert len(df) == 40
    assert df["video_id"].nunique() == 12
    assert df["channel_id"].nunique() == 6


def test_validate_manifest_rejects_missing_column():
    df = load_manifest(FIXTURE).drop(columns=["channel_id"])
    with pytest.raises(ManifestValidationError, match="missing required columns"):
        validate_manifest(df)


def test_validate_manifest_rejects_duplicate_clip_id():
    df = load_manifest(FIXTURE)
    dupe_row = df.iloc[[0]]
    df = pd.concat([df, dupe_row], ignore_index=True)
    with pytest.raises(ManifestValidationError, match="Duplicate clip_id"):
        validate_manifest(df)


def test_validate_manifest_rejects_nonpositive_duration():
    df = load_manifest(FIXTURE)
    df.loc[0, "duration_sec"] = 0.0
    with pytest.raises(ManifestValidationError, match="duration_sec must be strictly positive"):
        validate_manifest(df)


def test_require_filled_for_training_catches_empty_split():
    df = load_manifest(FIXTURE)
    # fixture intentionally ships with an empty 'split' column pre-Step-5-split
    df["split"] = df["split"].replace("", pd.NA)
    with pytest.raises(ManifestValidationError, match="split.*missing values"):
        validate_manifest(df, require_filled_for_training=True)


def test_corpus_stats_from_manifest():
    df = load_manifest(FIXTURE)
    stats = CorpusStats.from_manifest(df)
    assert stats.n_clips == 40
    assert stats.n_videos == 12
    assert stats.n_channels == 6
    assert stats.n_hours == round(df["duration_sec"].sum() / 3600, 2)
