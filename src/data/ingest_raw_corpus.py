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
import re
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
    csv_path_obj = Path(csv_path)
    if csv_path_obj.suffix.lower() in (".xlsx", ".xls"):
        raw = pd.read_excel(csv_path_obj)  # despite the function name, xlsx works too -- see ingest_from_presplit_directories for the dedicated xlsx-shaped path
    else:
        raw = pd.read_csv(csv_path_obj)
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


def ingest_from_presplit_directories(
    ground_truth_path: str,
    split_dirs: dict[str, str],
    *,
    filename_col: str = "file_name",
    text_col: str = "normalized_gt",
    split_name_mapping: Optional[dict[str, str]] = None,
    video_id_pattern: str = r"^audio_(\d+)_",
) -> tuple[pd.DataFrame, dict]:
    """A THIRD ingestion shape, added once a real user's actual export
    turned out to match neither ingest_from_csv nor ingest_from_directory:
    a single ground-truth spreadsheet (xlsx or csv) with (filename,
    transcript) rows covering every clip, while the audio itself already
    lives in separate pre-split directories (train/test/validation) with
    NO split column in the spreadsheet at all.

    The split assignment used here is authoritative, not guessed: each
    filename is looked up against what's ACTUALLY present in each
    split_dirs directory, and the clip is assigned whichever split
    directory it was physically found in. This deliberately does not
    re-split the data -- an existing train/test/validation boundary the
    corpus owner already curated is respected, not discarded and rebuilt
    randomly by split_dataset.py.

    video_id is parsed from the filename via video_id_pattern (default
    matches "audio_<N>_<start>_<end>.wav" -> video_id "audio_<N>").

    IMPORTANT, stated plainly rather than silently defaulted: channel_id is
    set EQUAL to video_id here, because no real channel/broadcast-source
    metadata exists anywhere in this input shape. This means the oracle
    gating condition's channel-frequency bucketing (Section 4.7 of the
    paper) will bucket by individual source recording, not by broadcast
    channel, until real channel metadata is supplied -- pass a
    channel_mapping (clip_id or video_id -> real channel_id) once that
    metadata exists, rather than treating this stopgap as final.
    """
    gt_path = Path(ground_truth_path)
    if gt_path.suffix.lower() in (".xlsx", ".xls"):
        gt = pd.read_excel(gt_path)
    else:
        gt = pd.read_csv(gt_path)

    if filename_col not in gt.columns:
        raise ValueError(f"filename_col={filename_col!r} not found in {ground_truth_path}. Available columns: {list(gt.columns)}")
    if text_col not in gt.columns:
        raise ValueError(f"text_col={text_col!r} not found in {ground_truth_path}. Available columns: {list(gt.columns)}")

    # Scan every split directory ONCE, building filename -> (split, full_path).
    # This is what makes split assignment authoritative rather than guessed:
    # we trust the filesystem, not an assumption about naming conventions.
    default_split_mapping = {"validation": "dev", "valid": "dev", "val": "dev"}
    split_name_mapping = {**default_split_mapping, **(split_name_mapping or {})}

    filename_to_location: dict[str, tuple[str, str]] = {}
    duplicate_filenames = []
    for raw_split_name, dir_path in split_dirs.items():
        mapped_split = split_name_mapping.get(raw_split_name, raw_split_name)
        for audio_file in sorted(Path(dir_path).iterdir()):
            if not audio_file.is_file():
                continue
            fname = audio_file.name
            if fname in filename_to_location:
                duplicate_filenames.append(fname)
                continue  # first location wins; duplicates are reported, not silently overwritten
            filename_to_location[fname] = (mapped_split, str(audio_file))

    video_id_re = re.compile(video_id_pattern)
    rows = []
    unmatched_no_audio_file = []
    for _, row in gt.iterrows():
        fname = str(row[filename_col])
        if fname not in filename_to_location:
            unmatched_no_audio_file.append(fname)
            continue
        split_name, audio_path = filename_to_location[fname]

        m = video_id_re.match(fname)
        video_id = f"audio_{m.group(1)}" if m else "unknown_video"

        rows.append({
            "clip_id": Path(fname).stem,
            "audio_path": audio_path,
            "subtitle_text": row[text_col],
            "video_id": video_id,
            "channel_id": video_id,  # stopgap -- see docstring
            "split": split_name,
        })

    audio_files_with_no_ground_truth = set(filename_to_location.keys()) - set(gt[filename_col].astype(str))

    report = {
        "n_ground_truth_rows": len(gt),
        "n_audio_files_found_on_disk": len(filename_to_location),
        "n_matched": len(rows),
        "n_ground_truth_rows_with_no_audio_file": len(unmatched_no_audio_file),
        "unmatched_ground_truth_sample": unmatched_no_audio_file[:10],
        "n_audio_files_with_no_ground_truth_row": len(audio_files_with_no_ground_truth),
        "audio_files_with_no_ground_truth_sample": sorted(audio_files_with_no_ground_truth)[:10],
        "n_duplicate_filenames_across_or_within_splits": len(duplicate_filenames),
        "duplicate_filenames_sample": duplicate_filenames[:10],
        "split_counts": pd.Series([r["split"] for r in rows]).value_counts().to_dict() if rows else {},
    }
    return pd.DataFrame(rows), report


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

    presplit_p = sub.add_parser(
        "from-presplit-dirs",
        help="Ground-truth spreadsheet (xlsx/csv, filename+text columns) + audio already split into separate train/test/validation directories, no split column in the spreadsheet.",
    )
    presplit_p.add_argument("--ground-truth", required=True, help="Path to the xlsx or csv file with filename+text columns")
    presplit_p.add_argument("--split-dirs", required=True, help='JSON string, e.g. \'{"train": "/path/train", "test": "/path/test", "validation": "/path/validation"}\'')
    presplit_p.add_argument("--filename-col", default="file_name")
    presplit_p.add_argument("--text-col", default="normalized_gt")
    presplit_p.add_argument("--output", required=True)
    presplit_p.add_argument("--no-verify-audio", action="store_true")

    args = parser.parse_args()

    if args.command == "from-csv":
        mapping = json.loads(args.column_mapping) if args.column_mapping else None
        raw_mapped, used_mapping = ingest_from_csv(args.input_csv, column_mapping=mapping, audio_root=args.audio_root)
        final_df, report = finalize_manifest(raw_mapped, verify_audio=not args.no_verify_audio)
        report.column_mapping_used = used_mapping
    elif args.command == "from-presplit-dirs":
        split_dirs = json.loads(args.split_dirs)
        raw, presplit_report = ingest_from_presplit_directories(
            args.ground_truth, split_dirs, filename_col=args.filename_col, text_col=args.text_col,
        )
        print("=== Ground-truth <-> audio-file matching report ===")
        for k, v in presplit_report.items():
            print(f"  {k}: {v}")
        print()
        final_df, report = finalize_manifest(raw, verify_audio=not args.no_verify_audio)
    else:
        raw = ingest_from_directory(args.root_dir, audio_ext=args.audio_ext, transcript_ext=args.transcript_ext)
        final_df, report = finalize_manifest(raw, verify_audio=not args.no_verify_audio)

    save_manifest(final_df, args.output)
    print("=== finalize_manifest report ===")
    print(report.summary())
    print(f"\nWrote {args.output}")
