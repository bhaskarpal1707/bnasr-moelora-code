"""
Data ingestion adapter (roadmap Step 31) -- turns whatever raw export
format the real 34k-clip corpus exists in into the manifest schema
src/data/schema.py defines, so every downstream tool (splitting, bucketing,
NISQA scoring, training) can consume it uniformly.

Two supported input shapes, since the actual raw export format wasn't
known when this was written:

  1. ingest_from_csv: you already have SOME csv/dataframe with clip-level
     rows (from your scraping/chunking pipeline) but the column names don't
     match our schema. Provide a column_mapping dict; a best-effort default
     mapping is attempted first and reported so you can see what it guessed.

  2. ingest_from_directory: no existing manifest at all -- audio files
     (optionally with matching .txt transcript files) discovered by
     scanning a directory tree, with channel_id/video_id inferred from the
     directory nesting: <root>/<channel_id>/<video_id>/<clip_id>.wav

Both paths converge on finalize_manifest(), which computes duration_sec
from actual audio file headers (fast -- soundfile.info(), no full decode),
generates clip_id where missing, adds the empty nisqa_score/gold_transcript/
split columns downstream tools expect, and validates against schema.py.

Tested against synthetic WAV files + synthetic directory trees (no real
corpus available in this sandbox) -- the logic is verified, but run
`ingest --report` on a real small sample of your actual data FIRST and
inspect the report before pointing this at the full 34k clips.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional

import pandas as pd
import soundfile as sf

try:
    from .schema_1 import REQUIRED_COLUMNS, save_manifest, validate_manifest
except ImportError:
    from src.data.schema_1 import REQUIRED_COLUMNS, save_manifest, validate_manifest


# Best-effort guesses at common column names a scraping/chunking pipeline
# might have used -- tried in order, first match wins, per target column.
DEFAULT_COLUMN_GUESSES = {
    "audio_path": ["audio_path", "clip_path", "wav_path", "path", "file", "filepath"],
    "subtitle_text": ["subtitle_text", "text", "transcript", "subtitle", "caption"],
    "video_id": ["video_id", "video", "yt_video_id", "source_video"],
    "channel_id": ["channel_id", "channel", "yt_channel_id", "source_channel"],
    "clip_id": ["clip_id", "id", "clip_name", "utterance_id"],
}


@dataclasses.dataclass
class IngestionReport:
    n_input_rows: int
    n_output_rows: int
    n_missing_audio: int
    n_duration_read_failures: int
    column_mapping_used: dict
    missing_audio_paths_sample: list[str]

    def summary(self) -> str:
        lines = [
            f"Input rows:              {self.n_input_rows}",
            f"Output rows (kept):      {self.n_output_rows}",
            f"Missing audio files:     {self.n_missing_audio}",
            f"Duration read failures:  {self.n_duration_read_failures}",
            f"Column mapping used:     {self.column_mapping_used}",
        ]
        if self.missing_audio_paths_sample:
            lines.append(f"Sample missing paths:    {self.missing_audio_paths_sample[:5]}")
        return "\n".join(lines)


def guess_column_mapping(df: pd.DataFrame) -> dict:
    """Returns {our_schema_column: their_column} for every schema column it
    could confidently guess. Never guesses at nisqa_score/gold_transcript/
    split -- those are always freshly created empty, never inherited from
    an arbitrary raw export (a stray column named e.g. "split" in someone's
    export is far more likely to mean something else than to already match
    our train/dev/test convention).
    """
    mapping = {}
    lower_cols = {c.lower(): c for c in df.columns}
    for target, candidates in DEFAULT_COLUMN_GUESSES.items():
        for candidate in candidates:
            if candidate in lower_cols:
                mapping[target] = lower_cols[candidate]
                break
    return mapping


def ingest_from_csv(
    csv_path: str,
    *,
    column_mapping: Optional[dict] = None,
    audio_root: Optional[str] = None,
) -> tuple[pd.DataFrame, dict]:
    """Load an existing raw CSV, remap its columns to our schema. Returns
    (dataframe with schema column names, mapping actually used) -- the
    mapping is returned so callers/reports can show exactly what was
    guessed, rather than silently trusting an automatic guess.

    audio_root: if the raw CSV's audio paths are relative, join them onto
    this root before anything downstream tries to open the files.
    """
    raw = pd.read_csv(csv_path)
    mapping = column_mapping or guess_column_mapping(raw)

    missing_required = {"audio_path", "subtitle_text", "video_id", "channel_id"} - set(mapping.keys())
    if missing_required:
        raise ValueError(
            f"Could not determine source columns for: {sorted(missing_required)}. "
            f"Raw CSV columns available: {list(raw.columns)}. "
            f"Pass an explicit column_mapping, e.g. "
            f"{{'audio_path': 'your_column_name', ...}}."
        )

    out = pd.DataFrame()
    for target, source in mapping.items():
        out[target] = raw[source]

    if audio_root:
        out["audio_path"] = out["audio_path"].apply(lambda p: str(Path(audio_root) / p))

    return out, mapping


def ingest_from_directory(
    root_dir: str,
    *,
    audio_ext: str = ".wav",
    transcript_ext: str = ".txt",
) -> pd.DataFrame:
    """Scan <root_dir>/<channel_id>/<video_id>/<clip_id>.wav (+ matching
    .txt transcript, same basename) -- the fallback path when no existing
    manifest CSV exists at all. Clips with no matching transcript file are
    still included with subtitle_text="" rather than silently dropped
    (empty text is a visible, filterable problem; a silently-shrunk corpus
    is not).
    """
    root = Path(root_dir)
    rows = []
    for audio_path in sorted(root.rglob(f"*{audio_ext}")):
        rel = audio_path.relative_to(root)
        parts = rel.parts
        if len(parts) < 3:
            continue  # doesn't match <channel>/<video>/<clip> nesting -- skip, don't guess
        channel_id, video_id = parts[0], parts[1]
        # clip_id must be globally unique across the whole corpus, not just
        # within one video -- a bare filename stem (e.g. "c1") collides the
        # moment two different videos' chunking scripts both produce a clip
        # named the same generic thing, which is a realistic, not
        # hypothetical, naming pattern for per-video chunking output.
        # Caught by test_directory_scan_to_final_manifest_end_to_end using
        # exactly that scenario (two videos each with a "c1.wav").
        clip_id = f"{video_id}_{audio_path.stem}"

        transcript_path = audio_path.with_suffix(transcript_ext)
        subtitle_text = transcript_path.read_text(encoding="utf-8").strip() if transcript_path.exists() else ""

        rows.append({
            "clip_id": clip_id,
            "audio_path": str(audio_path),
            "subtitle_text": subtitle_text,
            "video_id": video_id,
            "channel_id": channel_id,
        })

    return pd.DataFrame(rows)


def finalize_manifest(
    df: pd.DataFrame,
    *,
    verify_audio: bool = True,
) -> tuple[pd.DataFrame, IngestionReport]:
    """Common finishing path for both ingestion routes: generate clip_id
    where missing, compute duration_sec from real audio headers, add the
    empty downstream-tool columns, drop rows with unreadable audio (with a
    full report, not a silent drop), validate against schema.py.
    """
    df = df.copy()
    n_input = len(df)

    if "clip_id" not in df.columns or df["clip_id"].isna().any():
        df["clip_id"] = [f"clip_{i:07d}" for i in range(len(df))]

    durations = []
    missing_audio = []
    duration_failures = 0
    keep_mask = []
    for path in df["audio_path"]:
        if verify_audio and not Path(path).exists():
            missing_audio.append(path)
            durations.append(None)
            keep_mask.append(False)
            continue
        try:
            info = sf.info(path)
            durations.append(info.frames / info.samplerate)
            keep_mask.append(True)
        except Exception:
            duration_failures += 1
            durations.append(None)
            keep_mask.append(False)

    df["duration_sec"] = durations
    df = df[pd.Series(keep_mask, index=df.index)].copy()

    for col in ("nisqa_score", "gold_transcript", "split"):
        if col not in df.columns:
            df[col] = None

    df = df[list(REQUIRED_COLUMNS.keys())]
    validate_manifest(df)

    report = IngestionReport(
        n_input_rows=n_input,
        n_output_rows=len(df),
        n_missing_audio=len(missing_audio),
        n_duration_read_failures=duration_failures,
        column_mapping_used={},  # filled in by the CLI wrapper when relevant
        missing_audio_paths_sample=missing_audio[:20],
    )
    return df, report


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    csv_p = sub.add_parser("from-csv")
    csv_p.add_argument("--input-csv", required=True)
    csv_p.add_argument("--output", required=True)
    csv_p.add_argument("--column-mapping", default=None, help="JSON string, e.g. '{\"audio_path\": \"clip_path\"}'")
    csv_p.add_argument("--audio-root", default=None)
    csv_p.add_argument("--no-verify-audio", action="store_true")

    dir_p = sub.add_parser("from-directory")
    dir_p.add_argument("--root-dir", required=True)
    dir_p.add_argument("--output", required=True)
    dir_p.add_argument("--audio-ext", default=".wav")
    dir_p.add_argument("--transcript-ext", default=".txt")
    dir_p.add_argument("--no-verify-audio", action="store_true")

    args = parser.parse_args()

    if args.command == "from-csv":
        mapping = json.loads(args.column_mapping) if args.column_mapping else None
        raw_mapped, used_mapping = ingest_from_csv(args.input_csv, column_mapping=mapping, audio_root=args.audio_root)
        final_df, report = finalize_manifest(raw_mapped, verify_audio=not args.no_verify_audio)
        report.column_mapping_used = used_mapping
    else:
        raw = ingest_from_directory(args.root_dir, audio_ext=args.audio_ext, transcript_ext=args.transcript_ext)
        final_df, report = finalize_manifest(raw, verify_audio=not args.no_verify_audio)

    save_manifest(final_df, args.output)
    print(report.summary())
    print(f"\nWrote {args.output}")
