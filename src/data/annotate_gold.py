"""
Terminal-based, resumable annotation tool for the gold test set and the
reliability-validation batch. See docs/gold_test_set_protocol.md for the
full protocol this implements.

Design note: the interactive loop takes input_fn/play_fn as injectable
parameters (defaulting to real `input()` / real audio playback) specifically
so the selection/progress/stopping-criterion logic can be unit-tested with a
scripted fake annotator, without needing a live human or real audio hardware
-- see tests/test_annotate_gold.py.
"""
from __future__ import annotations

import dataclasses
import json
import platform
import subprocess
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

try:
    from .schema_1 import load_manifest
except ImportError:
    from src.data.schema_1 import load_manifest


# ============================================================================
# Candidate selection
# ============================================================================

def select_candidates(
    df: pd.DataFrame,
    *,
    candidate_splits: tuple[str, ...] = ("dev", "test"),
    strategy: str = "random",
    exclude_clip_ids: Optional[set[str]] = None,
    seed: int = 42,
) -> list[str]:
    """Return an ordered list of clip_ids to offer the annotator, already
    filtered to the candidate splits and excluding anything already done.

    strategy="random": uniform shuffle.
    strategy="nisqa_stratified": round-robins across NISQA tertiles so the
      annotator sees a roughly balanced mix rather than exhausting one
      tertile before starting the next (requires a populated nisqa_score
      column -- raises if it's not there rather than silently falling back,
      since silently ignoring the requested strategy is worse than an error).
    """
    exclude_clip_ids = exclude_clip_ids or set()
    pool = df[df["split"].isin(candidate_splits) & ~df["clip_id"].isin(exclude_clip_ids)].copy()

    if strategy == "random":
        return pool.sample(frac=1.0, random_state=seed)["clip_id"].tolist()

    if strategy == "nisqa_stratified":
        if "nisqa_score" not in pool.columns or pool["nisqa_score"].isna().all():
            raise ValueError(
                "strategy='nisqa_stratified' requires a populated nisqa_score column "
                "(run Step 9's NISQA scoring first, or use strategy='random' for now)"
            )
            
        pool = pool.dropna(subset=["nisqa_score"])
        pool["tertile"] = pd.qcut(pool["nisqa_score"].rank(method="first"), 3, labels=False)
        shuffled_by_tertile = {
            t: g.sample(frac=1.0, random_state=seed)["clip_id"].tolist()
            for t, g in pool.groupby("tertile")
        }
        ordered: list[str] = []
        while any(shuffled_by_tertile.values()):
            for t in sorted(shuffled_by_tertile):
                if shuffled_by_tertile[t]:
                    ordered.append(shuffled_by_tertile[t].pop())
        return ordered

    raise ValueError(f"Unknown strategy: {strategy!r} (expected 'random' or 'nisqa_stratified')")


# ============================================================================
# Progress tracking (resumable: append-after-every-clip, never batch-saved)
# ============================================================================

def load_progress(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def save_progress_incremental(path: str | Path, clip_id: str, annotation: dict) -> None:
    """Re-reads, updates, re-writes the whole progress file on every call.
    Deliberately simple (not append-only-log-structured) -- at gold-test-set
    scale (thousands of clips at most) this is fast enough, and a single
    JSON dict is trivially resumable and human-inspectable, unlike a
    line-oriented log that would need replaying.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    progress = load_progress(path)
    progress[clip_id] = annotation
    path.write_text(json.dumps(progress, indent=2, ensure_ascii=False))


# ============================================================================
# Stopping criteria
# ============================================================================

def annotated_hours(progress: dict, df: pd.DataFrame) -> float:
    if not progress:
        return 0.0
    annotated_ids = [cid for cid, a in progress.items() if a.get("status") != "skipped"]
    return df[df["clip_id"].isin(annotated_ids)]["duration_sec"].sum() / 3600


def stopping_criterion_met(
    mode: str, progress: dict, df: pd.DataFrame, *, target_hours: Optional[float] = None, target_clips: Optional[int] = None,
) -> bool:
    n_done = sum(1 for a in progress.values() if a.get("status") != "skipped")
    if mode == "gold":
        if target_hours is None:
            raise ValueError("mode='gold' requires --target-hours")
        return annotated_hours(progress, df) >= target_hours
    elif mode == "reliability":
        if target_clips is None:
            raise ValueError("mode='reliability' requires --target-clips")
        return n_done >= target_clips
    raise ValueError(f"Unknown mode: {mode!r}")


# ============================================================================
# Audio playback (best-effort, cross-platform, never fatal if it fails)
# ============================================================================

def play_audio(path: str) -> None:
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["afplay", path])
        elif system == "Linux":
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif system == "Windows":
            subprocess.Popen(["start", "", path], shell=True)
        else:
            raise RuntimeError(f"Unrecognized platform: {system}")
    except Exception as e:
        print(f"  [could not auto-play audio ({e}) -- open this file manually: {path}]")


# ============================================================================
# Interactive loop (input_fn / play_fn injectable for testing)
# ============================================================================

@dataclasses.dataclass
class AnnotationSession:
    n_annotated: int = 0
    n_skipped: int = 0


def run_annotation_loop(
    df: pd.DataFrame,
    *,
    mode: str,
    strategy: str,
    progress_file: str | Path,
    target_hours: Optional[float] = None,
    target_clips: Optional[int] = None,
    seed: int = 42,
    input_fn: Callable[[str], str] = input,
    play_fn: Callable[[str], None] = play_audio,
    print_fn: Callable[[str], None] = print,
) -> AnnotationSession:
    progress = load_progress(progress_file)
    candidates = select_candidates(df, strategy=strategy, exclude_clip_ids=set(progress.keys()), seed=seed)
    session = AnnotationSession()

    if not candidates:
        print_fn("No un-annotated candidates remain in the pool.")
        return session

    for clip_id in candidates:
        if stopping_criterion_met(mode, progress, df, target_hours=target_hours, target_clips=target_clips):
            print_fn(f"Target reached: {annotated_hours(progress, df):.2f}h annotated "
                      f"/ {sum(1 for a in progress.values() if a.get('status') != 'skipped')} clips done.")
            break

        row = df[df["clip_id"] == clip_id].iloc[0]
        print_fn(f"\n--- {clip_id}  ({row['duration_sec']:.1f}s, channel={row['channel_id']}) ---")
        print_fn(f"Existing subtitle: {row['subtitle_text']}")
        play_fn(row["audio_path"])

        if mode == "gold":
            response = input_fn("Corrected transcript (blank = subtitle was already correct, 's' = skip): ").strip()
            if response.lower() == "s":
                annotation = {"status": "skipped"}
                save_progress_incremental(progress_file, clip_id, annotation)
                progress[clip_id] = annotation  # keep in-memory state in sync -- see note below
                session.n_skipped += 1
                continue
            gold_text = response if response else row["subtitle_text"]
            annotation = {"status": "done", "gold_transcript": gold_text}
            save_progress_incremental(progress_file, clip_id, annotation)
            progress[clip_id] = annotation
            session.n_annotated += 1

        elif mode == "reliability":
            response = input_fn("Judgment ([v]erbatim / [d]iverges / [s]kip): ").strip().lower()
            if response == "s":
                annotation = {"status": "skipped"}
                save_progress_incremental(progress_file, clip_id, annotation)
                progress[clip_id] = annotation
                session.n_skipped += 1
                continue
            if response not in ("v", "d"):
                print_fn("  Unrecognized input, treating as skip.")
                annotation = {"status": "skipped"}
                save_progress_incremental(progress_file, clip_id, annotation)
                progress[clip_id] = annotation
                session.n_skipped += 1
                continue
            judgment = "verbatim" if response == "v" else "diverges"
            annotation = {"status": "done", "judgment": judgment}
            save_progress_incremental(progress_file, clip_id, annotation)
            progress[clip_id] = annotation
            session.n_annotated += 1
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

    return session


def merge_gold_into_manifest(df: pd.DataFrame, progress_file: str | Path) -> pd.DataFrame:
    """Write annotated gold transcripts back into a copy of the manifest's
    gold_transcript column. Only meaningful for mode='gold' progress files.
    """
    progress = load_progress(progress_file)
    df = df.copy()
    for clip_id, annotation in progress.items():
        if annotation.get("status") == "done" and "gold_transcript" in annotation:
            df.loc[df["clip_id"] == clip_id, "gold_transcript"] = annotation["gold_transcript"]
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--mode", choices=["gold", "reliability"], required=True)
    parser.add_argument("--strategy", choices=["random", "nisqa_stratified"], default="random")
    parser.add_argument("--progress-file", required=True)
    parser.add_argument("--target-hours", type=float, default=None, help="required for --mode gold")
    parser.add_argument("--target-clips", type=int, default=None, help="required for --mode reliability")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merge-output", default=None, help="if set, also write a manifest copy with gold_transcript merged in (mode=gold only)")
    args = parser.parse_args()

    df = load_manifest(args.manifest)
    session = run_annotation_loop(
        df, mode=args.mode, strategy=args.strategy, progress_file=args.progress_file,
        target_hours=args.target_hours, target_clips=args.target_clips, seed=args.seed,
    )
    print(f"\nSession complete: {session.n_annotated} annotated, {session.n_skipped} skipped.")

    if args.merge_output and args.mode == "gold":
        from src.data.schema_1 import save_manifest
        merged = merge_gold_into_manifest(df, args.progress_file)
        save_manifest(merged, args.merge_output)
        print(f"Wrote merged manifest to {args.merge_output}")
