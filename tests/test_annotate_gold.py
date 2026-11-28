from pathlib import Path

import pytest

from src.data.annotate_gold import (
    annotated_hours,
    load_progress,
    merge_gold_into_manifest,
    run_annotation_loop,
    select_candidates,
    stopping_criterion_met,
)
from src.data.schema_1 import load_manifest
from src.data.split_dataset import assign_splits

FIXTURE = Path(__file__).parent / "fixtures" / "dummy_manifest.csv"


@pytest.fixture
def split_df():
    df = load_manifest(FIXTURE)
    df["split"] = assign_splits(df, ratios=(0.6, 0.2, 0.2), seed=42, stratify_col="nisqa_score", n_strata=3)
    return df


def test_select_candidates_random_excludes_train_split(split_df):
    candidates = select_candidates(split_df, strategy="random")
    candidate_df = split_df[split_df["clip_id"].isin(candidates)]
    assert set(candidate_df["split"].unique()) <= {"dev", "test"}


def test_select_candidates_excludes_already_done(split_df):
    all_candidates = select_candidates(split_df, strategy="random")
    already_done = set(all_candidates[:3])
    remaining = select_candidates(split_df, strategy="random", exclude_clip_ids=already_done)
    assert already_done.isdisjoint(set(remaining))


def test_select_candidates_nisqa_stratified_requires_scores(split_df):
    df = split_df.copy()
    df["nisqa_score"] = float("nan")
    with pytest.raises(ValueError, match="requires a populated nisqa_score"):
        select_candidates(df, strategy="nisqa_stratified")


def test_select_candidates_nisqa_stratified_runs(split_df):
    # should not raise, and should return every dev/test candidate exactly once
    candidates = select_candidates(split_df, strategy="nisqa_stratified")
    expected = set(split_df[split_df["split"].isin(["dev", "test"])]["clip_id"])
    assert set(candidates) == expected
    assert len(candidates) == len(expected)  # no duplicates


def test_full_gold_annotation_session_with_fake_input(split_df, tmp_path):
    progress_file = tmp_path / "gold_progress.json"

    # scripted fake annotator: always provides a corrected transcript
    fake_responses = iter(["ekটা bengali gold transcript"] * 100)
    session = run_annotation_loop(
        split_df,
        mode="gold",
        strategy="random",
        progress_file=progress_file,
        target_hours=0.01,  # tiny target so the fake session actually stops
        input_fn=lambda prompt: next(fake_responses),
        play_fn=lambda path: None,  # no real audio playback in tests
        print_fn=lambda msg: None,  # silence output during tests
    )
    assert session.n_annotated >= 1
    progress = load_progress(progress_file)
    assert len(progress) >= 1
    assert all(a["status"] == "done" for a in progress.values())


def test_annotation_session_is_resumable(split_df, tmp_path):
    progress_file = tmp_path / "resume_progress.json"

    # first session: annotate exactly 2 clips then simulate stopping (small target)
    responses_1 = iter(["transcript one", "transcript two"])
    run_annotation_loop(
        split_df, mode="gold", strategy="random", progress_file=progress_file,
        target_hours=999,  # unreachable, so the loop only stops when input runs out... 
        input_fn=lambda prompt: next(responses_1, "s"),
        play_fn=lambda path: None, print_fn=lambda msg: None,
    )
    progress_after_session_1 = load_progress(progress_file)
    n_done_after_1 = sum(1 for a in progress_after_session_1.values() if a.get("status") == "done")

    # second session, same progress file: previously-done clips must not reappear
    seen_clip_ids = []
    def recording_input(prompt):
        return "transcript again"
    session_2 = run_annotation_loop(
        split_df, mode="gold", strategy="random", progress_file=progress_file,
        target_hours=0.001,
        input_fn=recording_input, play_fn=lambda path: None, print_fn=lambda msg: None,
    )
    progress_after_session_2 = load_progress(progress_file)
    # everything from session 1 must still be present, untouched, in session 2's progress
    for clip_id, ann in progress_after_session_1.items():
        assert progress_after_session_2[clip_id] == ann


def test_reliability_mode_records_judgments(split_df, tmp_path):
    progress_file = tmp_path / "reliability_progress.json"
    responses = iter(["v", "d", "v", "s", "d"])
    session = run_annotation_loop(
        split_df, mode="reliability", strategy="random", progress_file=progress_file,
        target_clips=4,
        input_fn=lambda prompt: next(responses),
        play_fn=lambda path: None, print_fn=lambda msg: None,
    )
    progress = load_progress(progress_file)
    judgments = [a["judgment"] for a in progress.values() if a.get("status") == "done"]
    assert set(judgments) <= {"verbatim", "diverges"}
    assert session.n_annotated == 4  # stops exactly at target_clips


def test_unrecognized_reliability_input_is_treated_as_skip(split_df, tmp_path):
    progress_file = tmp_path / "reliability_bad_input.json"
    responses = iter(["x", "v"])
    run_annotation_loop(
        split_df, mode="reliability", strategy="random", progress_file=progress_file,
        target_clips=1,
        input_fn=lambda prompt: next(responses),
        play_fn=lambda path: None, print_fn=lambda msg: None,
    )
    progress = load_progress(progress_file)
    statuses = [a["status"] for a in progress.values()]
    assert "skipped" in statuses


def test_merge_gold_into_manifest(split_df, tmp_path):
    progress_file = tmp_path / "merge_progress.json"
    responses = iter(["corrected text A", "corrected text B"])
    run_annotation_loop(
        split_df, mode="gold", strategy="random", progress_file=progress_file,
        target_hours=999,
        input_fn=lambda prompt: next(responses, "s"),
        play_fn=lambda path: None, print_fn=lambda msg: None,
    )
    merged = merge_gold_into_manifest(split_df, progress_file)
    progress = load_progress(progress_file)
    done_ids = [cid for cid, a in progress.items() if a.get("status") == "done"]
    for cid in done_ids:
        expected_text = progress[cid]["gold_transcript"]
        actual_text = merged.loc[merged["clip_id"] == cid, "gold_transcript"].iloc[0]
        assert actual_text == expected_text


def test_stopping_criterion_requires_matching_target_arg(split_df, tmp_path):
    with pytest.raises(ValueError, match="requires --target-hours"):
        stopping_criterion_met("gold", {}, split_df, target_hours=None)
    with pytest.raises(ValueError, match="requires --target-clips"):
        stopping_criterion_met("reliability", {}, split_df, target_clips=None)


def test_annotated_hours_excludes_skipped(split_df):
    progress = {}
    candidates = split_df[split_df["split"] == "dev"]["clip_id"].tolist()[:2]
    progress[candidates[0]] = {"status": "done", "gold_transcript": "x"}
    progress[candidates[1]] = {"status": "skipped"}
    hours = annotated_hours(progress, split_df)
    expected = split_df[split_df["clip_id"] == candidates[0]]["duration_sec"].iloc[0] / 3600
    assert abs(hours - expected) < 1e-9
