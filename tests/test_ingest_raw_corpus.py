import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.ingest_raw_corpus_1 import (
    finalize_manifest,
    guess_column_mapping,
    ingest_from_csv,
    ingest_from_directory,
)
from src.data.schema_1 import load_manifest


def _write_wav(path: str, duration_s: float = 1.0, sr: int = 16000) -> None:
    samples = (0.1 * np.sin(2 * np.pi * 220 * np.arange(int(duration_s * sr)) / sr)).astype(np.float32)
    int16 = (samples * 32767).astype(np.int16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(int16.tobytes())


class TestGuessColumnMapping:
    def test_guesses_common_column_names(self):
        df = pd.DataFrame(columns=["clip_path", "text", "video", "channel"])
        mapping = guess_column_mapping(df)
        assert mapping == {
            "audio_path": "clip_path", "subtitle_text": "text",
            "video_id": "video", "channel_id": "channel",
        }

    def test_does_not_guess_nisqa_or_split_columns(self):
        df = pd.DataFrame(columns=["nisqa_score", "split", "gold_transcript"])
        mapping = guess_column_mapping(df)
        assert "nisqa_score" not in mapping
        assert "split" not in mapping
        assert "gold_transcript" not in mapping

    def test_prefers_first_matching_candidate(self):
        df = pd.DataFrame(columns=["audio_path", "clip_path"])  # both plausible; audio_path should win (listed first)
        mapping = guess_column_mapping(df)
        assert mapping["audio_path"] == "audio_path"


class TestIngestFromCsv:
    def test_explicit_mapping_works(self, tmp_path):
        raw = pd.DataFrame({
            "my_path": ["a.wav", "b.wav"],
            "my_text": ["হ্যালো ওয়ার্ল্ড", "আরেকটা লাইন"],
            "vid": ["v1", "v1"],
            "chan": ["c1", "c1"],
        })
        csv_path = tmp_path / "raw.csv"
        raw.to_csv(csv_path, index=False)

        out, mapping = ingest_from_csv(
            str(csv_path),
            column_mapping={"audio_path": "my_path", "subtitle_text": "my_text", "video_id": "vid", "channel_id": "chan"},
        )
        assert list(out.columns) == ["audio_path", "subtitle_text", "video_id", "channel_id"]
        assert out["subtitle_text"].iloc[0] == "হ্যালো ওয়ার্ল্ড"

    def test_audio_root_is_joined_onto_relative_paths(self, tmp_path):
        raw = pd.DataFrame({"p": ["clip1.wav"], "t": ["x"], "v": ["v1"], "c": ["c1"]})
        csv_path = tmp_path / "raw.csv"
        raw.to_csv(csv_path, index=False)

        out, _ = ingest_from_csv(
            str(csv_path), audio_root=str(tmp_path / "audio"),
            column_mapping={"audio_path": "p", "subtitle_text": "t", "video_id": "v", "channel_id": "c"},
        )
        assert out["audio_path"].iloc[0] == str(tmp_path / "audio" / "clip1.wav")

    def test_missing_required_columns_raises_clear_error(self, tmp_path):
        raw = pd.DataFrame({"totally_unrecognizable_column": ["x"]})
        csv_path = tmp_path / "raw.csv"
        raw.to_csv(csv_path, index=False)
        with pytest.raises(ValueError, match="Could not determine source columns"):
            ingest_from_csv(str(csv_path))


class TestIngestFromDirectory:
    def test_scans_channel_video_clip_nesting(self, tmp_path):
        root = tmp_path / "corpus"
        _write_wav(str(root / "chanA" / "vid001" / "clip0001.wav"))
        _write_wav(str(root / "chanA" / "vid001" / "clip0002.wav"))
        _write_wav(str(root / "chanB" / "vid002" / "clip0001.wav"))

        df = ingest_from_directory(str(root))
        assert len(df) == 3
        assert set(df["channel_id"]) == {"chanA", "chanB"}
        assert set(df["video_id"]) == {"vid001", "vid002"}

    def test_reads_matching_transcript_file(self, tmp_path):
        root = tmp_path / "corpus"
        wav_path = root / "chanA" / "vid001" / "clip0001.wav"
        _write_wav(str(wav_path))
        wav_path.with_suffix(".txt").write_text("আমার সোনার বাংলা", encoding="utf-8")

        df = ingest_from_directory(str(root))
        assert df["subtitle_text"].iloc[0] == "আমার সোনার বাংলা"

    def test_missing_transcript_gives_empty_string_not_dropped(self, tmp_path):
        root = tmp_path / "corpus"
        _write_wav(str(root / "chanA" / "vid001" / "clip0001.wav"))  # no .txt file

        df = ingest_from_directory(str(root))
        assert len(df) == 1
        assert df["subtitle_text"].iloc[0] == ""

    def test_ignores_files_not_matching_the_expected_nesting(self, tmp_path):
        root = tmp_path / "corpus"
        _write_wav(str(root / "stray_clip.wav"))  # not nested under channel/video
        _write_wav(str(root / "chanA" / "vid001" / "clip0001.wav"))

        df = ingest_from_directory(str(root))
        assert len(df) == 1  # only the properly-nested clip


class TestFinalizeManifest:
    def test_computes_real_durations_from_audio_headers(self, tmp_path):
        path = tmp_path / "clip.wav"
        _write_wav(str(path), duration_s=2.5)
        df = pd.DataFrame({
            "clip_id": ["c1"], "audio_path": [str(path)], "subtitle_text": ["x"],
            "video_id": ["v1"], "channel_id": ["ch1"],
        })
        final, report = finalize_manifest(df)
        assert abs(final["duration_sec"].iloc[0] - 2.5) < 0.01
        assert report.n_output_rows == 1

    def test_generates_clip_id_when_missing(self, tmp_path):
        path = tmp_path / "clip.wav"
        _write_wav(str(path))
        df = pd.DataFrame({
            "audio_path": [str(path)], "subtitle_text": ["x"], "video_id": ["v1"], "channel_id": ["ch1"],
        })
        final, _ = finalize_manifest(df)
        assert final["clip_id"].iloc[0] == "clip_0000000"

    def test_missing_audio_files_are_dropped_and_reported_not_silently_lost(self, tmp_path):
        real_path = tmp_path / "real.wav"
        _write_wav(str(real_path))
        df = pd.DataFrame({
            "clip_id": ["c1", "c2"],
            "audio_path": [str(real_path), str(tmp_path / "does_not_exist.wav")],
            "subtitle_text": ["x", "y"], "video_id": ["v1", "v1"], "channel_id": ["ch1", "ch1"],
        })
        final, report = finalize_manifest(df)
        assert len(final) == 1
        assert report.n_missing_audio == 1
        assert report.n_input_rows == 2
        assert report.n_output_rows == 1
        assert str(tmp_path / "does_not_exist.wav") in report.missing_audio_paths_sample

    def test_adds_empty_downstream_columns(self, tmp_path):
        path = tmp_path / "clip.wav"
        _write_wav(str(path))
        df = pd.DataFrame({
            "clip_id": ["c1"], "audio_path": [str(path)], "subtitle_text": ["x"],
            "video_id": ["v1"], "channel_id": ["ch1"],
        })
        final, _ = finalize_manifest(df)
        assert final["nisqa_score"].isna().all()
        assert final["gold_transcript"].isna().all()
        assert final["split"].isna().all()

    def test_output_validates_against_schema(self, tmp_path):
        path = tmp_path / "clip.wav"
        _write_wav(str(path))
        df = pd.DataFrame({
            "clip_id": ["c1"], "audio_path": [str(path)], "subtitle_text": ["x"],
            "video_id": ["v1"], "channel_id": ["ch1"],
        })
        final, _ = finalize_manifest(df)
        # save + reload through the real schema loader, exercising the exact
        # path every other tool in this project uses
        out_path = tmp_path / "final_manifest.csv"
        from src.data.schema_1 import save_manifest
        save_manifest(final, out_path)
        reloaded = load_manifest(out_path)
        assert len(reloaded) == 1


class TestFullPipelineIntegration:
    def test_directory_scan_to_final_manifest_end_to_end(self, tmp_path):
        root = tmp_path / "corpus"
        for ch, vid, clip in [("chanA", "v1", "c1"), ("chanA", "v1", "c2"), ("chanB", "v2", "c1")]:
            wav_path = root / ch / vid / f"{clip}.wav"
            _write_wav(str(wav_path), duration_s=1.5)
            wav_path.with_suffix(".txt").write_text(f"subtitle for {clip}", encoding="utf-8")

        raw = ingest_from_directory(str(root))
        final, report = finalize_manifest(raw)

        assert len(final) == 3
        assert report.n_missing_audio == 0
        assert all(abs(d - 1.5) < 0.01 for d in final["duration_sec"])
        assert set(final["channel_id"]) == {"chanA", "chanB"}
