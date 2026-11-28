"""
Audio quality scoring for evaluation-time stratification (paper Section 4.1,
"quality stratification"; never used as a training signal -- see
docs/gold_test_set_protocol.md and the project's design notes on why NISQA
is deliberately kept out of the training loss).

Two independent paths:

  1. compute_nisqa_scores(...) -- wraps the real `nisqa` PyPI package
     (verified installed and importable in this project's sandbox, Step 9).
     Requires pretrained NISQA weights, which are NOT on PyPI and must be
     downloaded separately -- see docs/environment_setup.md. NOT executed
     end-to-end in this sandbox (no weights available here); the wrapper's
     argument-construction logic IS unit-tested via a mocked nisqaModel, so
     at least that part is verified correct against the real API, which was
     inspected directly (github.com/gabrielmittag/NISQA/blob/master/
     run_predict.py) rather than guessed at.

  2. estimate_snr_fallback(...) -- a lightweight, dependency-free (stdlib
     `wave` + numpy only) percentile-based SNR estimator. Fully implemented
     AND fully tested in this sandbox against synthetic WAV files (see
     tests/test_audio_quality.py) -- use this when NISQA weights aren't
     available yet, or as a fast pre-filter before running the heavier
     NISQA model over the full corpus.
"""
from __future__ import annotations

import dataclasses
import re
import tempfile
import time
import wave
from pathlib import Path
from typing import Optional, Protocol

import numpy as np
import pandas as pd


# ============================================================================
# Path 1: NISQA wrapper (verified args-dict shape; not executed end-to-end
# in this sandbox -- no pretrained weights available here)
# ============================================================================

class _NisqaModelProtocol(Protocol):
    """Structural type for nisqaModel, so tests can inject a mock without
    importing the real (heavy, torch-dependent) nisqa package.
    """
    def __init__(self, args: dict): ...
    def predict(self) -> None: ...


def build_nisqa_predict_csv_args(
    *,
    csv_path: str,
    pretrained_model_path: str,
    output_dir: str,
    csv_deg_column: str = "audio_path",
    num_workers: int = 0,
    batch_size: int = 8,
) -> dict:
    """Build the exact args dict nisqaModel expects for mode='predict_csv',
    matching run_predict.py's argument construction exactly (verified
    against the real source, not guessed):
        args['tr_bs_val'] = args['bs']
        args['tr_num_workers'] = args['num_workers']
    and data_dir defaults to '' for predict_csv mode.
    """
    args = {
        "mode": "predict_csv",
        "pretrained_model": pretrained_model_path,
        "deg": None,
        "data_dir": "",
        "output_dir": output_dir,
        "csv_file": csv_path,
        "csv_deg": csv_deg_column,
        "num_workers": num_workers,
        "bs": batch_size,
        "ms_channel": None,
    }
    args["tr_bs_val"] = args["bs"]
    args["tr_num_workers"] = args["num_workers"]
    return args


def compute_nisqa_scores_chunked(
    df: pd.DataFrame,
    *,
    pretrained_model_path: str,
    output_dir: str,
    chunk_size: int = 500,
    csv_deg_column: str = "audio_path",
    model_class: Optional[type] = None,
    log_fn=print,
) -> pd.DataFrame:
    """Same result as compute_nisqa_scores, but processes df in chunks of
    chunk_size clips, writing each chunk's result to its own file as soon
    as that chunk finishes -- built specifically to fix two real problems
    with running compute_nisqa_scores directly on a large (e.g. 30k-clip)
    manifest, found via an actual user run:

      1. NO PROGRESS VISIBILITY: NISQA's own predict() collects every
         prediction in memory across the whole DataLoader pass and writes
         its output file only once, at the very end -- so a 30k-clip run
         gives no signal at all that anything is happening until it's
         either done or crashed. Chunking means real progress is printed
         after every chunk, with an ETA based on the actual measured
         per-chunk time on this specific machine, not a guess.

      2. NOT RESUMABLE: killing a whole-manifest NISQA run loses all
         progress, since nothing is written until the very end. Chunking
         means each finished chunk's result file acts as a durable
         checkpoint: re-running this function after an interruption skips
         every chunk whose result file already exists and only computes
         the remaining ones.

    Chunk result files live at {output_dir}/chunk_{i:05d}.csv. The final
    merged DataFrame (all chunks concatenated, in original row order) is
    both returned and NOT written anywhere by this function itself -- the
    caller (CLI below) is responsible for calling save_manifest on it,
    consistent with every other ingestion/scoring function in this module.
    """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    n_chunks = (len(df) + chunk_size - 1) // chunk_size
    chunk_results = []
    chunk_times = []

    for i in range(n_chunks):
        chunk_path = output_dir_path / f"chunk_{i:05d}.csv"
        chunk_df = df.iloc[i * chunk_size : (i + 1) * chunk_size]

        if chunk_path.exists():
            log_fn(f"[chunk {i+1}/{n_chunks}] already done, skipping ({chunk_path})")
            chunk_results.append(pd.read_csv(chunk_path))
            continue

        start = time.time()
        chunk_output_dir = output_dir_path / f"_nisqa_raw_chunk_{i:05d}"
        chunk_output_dir.mkdir(parents=True, exist_ok=True)  # created explicitly here -- do not
                                                                # assume the underlying NISQA library
                                                                # (or a mocked stand-in) creates its
                                                                # own output_dir; verified false in
                                                                # this project's own tests.
        scored_chunk = compute_nisqa_scores(
            chunk_df, pretrained_model_path=pretrained_model_path,
            output_dir=str(chunk_output_dir),
            csv_deg_column=csv_deg_column,
            model_class=model_class,
            log_fn=log_fn,
        )
        elapsed = time.time() - start
        chunk_times.append(elapsed)

        scored_chunk.to_csv(chunk_path, index=False)  # durable checkpoint -- written BEFORE moving to the next chunk
        chunk_results.append(scored_chunk)

        avg_time = sum(chunk_times) / len(chunk_times)
        remaining = n_chunks - (i + 1)
        eta_min = avg_time * remaining / 60
        log_fn(
            f"[chunk {i+1}/{n_chunks}] done in {elapsed:.1f}s "
            f"({len(chunk_df)} clips) -- ETA for remaining {remaining} chunks: {eta_min:.1f} min"
        )

    return pd.concat(chunk_results, ignore_index=True)


# NISQA's dimensional model (NISQA_DIM) processes audio as a fixed grid of
# overlapping windows and has a hard cap on how many it can handle in one
# pass. A real run hit this on a genuine outlier clip (55 seconds, versus
# this corpus's ~4-8s norm): NISQA raises a ValueError naming the exact
# offending file rather than skipping it, which -- since NISQA processes an
# entire chunk through one DataLoader pass -- kills the WHOLE chunk, not
# just that one file. Parsed here so the offending file can be excluded and
# the rest of the chunk retried, rather than losing an entire ~500-clip
# chunk (and, without chunking's checkpointing, potentially the whole run)
# to one anomalous clip. Exact message format confirmed against a real
# error, not guessed:
#   "n_wins 1372 > max_length 1300 --- /path/to/file.wav. Increase max window length ms_max_segments!"
_NISQA_TOO_LONG_RE = re.compile(r"n_wins \d+ > max_length \d+ --- (.+?)\. Increase max window length")


def compute_nisqa_scores(
    df: pd.DataFrame,
    *,
    pretrained_model_path: str,
    output_dir: str,
    csv_deg_column: str = "audio_path",
    model_class: Optional[type] = None,
    log_fn=print,
) -> pd.DataFrame:
    """Run NISQA over every audio_path in df, return df with a populated
    nisqa_score column.

    model_class defaults to the real nisqa.NISQA_model.nisqaModel (imported
    lazily so this module has no hard torch/nisqa dependency at import time
    -- only when this specific function is actually called). Tests inject a
    fake model_class to verify the args-construction logic without needing
    real weights.

    ROBUSTNESS PROPERTY 1, added after a real failure: if
    {output_dir}/NISQA_results.csv ALREADY exists, the (slow, GPU-bound)
    model.predict() call is skipped entirely and the existing raw results
    are reused directly. This matters because a real run hit exactly this
    sequence: NISQA's own prediction succeeded and wrote its raw output,
    but THIS function's own post-processing (the merge step below) then
    crashed on a wrong assumption about column names -- and because the
    merge crash happened after inference finished, the caller's own
    chunk-level checkpoint (compute_nisqa_scores_chunked's chunk_NNNNN.csv)
    was never written, even though the expensive GPU work had already
    completed. Without this check, re-running after fixing the
    post-processing bug would have silently redone that already-finished
    inference. With it, any future post-processing-only bug is similarly
    cheap to recover from -- delete nothing, just fix the code and re-run.

    ROBUSTNESS PROPERTY 2, added after a second real failure: any clip that
    triggers NISQA's "n_wins > max_length" error (audio far longer than
    NISQA's dimensional model can process in one window grid -- see
    _NISQA_TOO_LONG_RE's comment) is automatically EXCLUDED and retried
    without it, rather than letting one anomalous clip crash the entire
    chunk. Excluded clips get nisqa_score=NaN in the returned DataFrame
    (inspectable afterward -- e.g. `df[df.nisqa_score.isna()]` -- rather
    than silently vanishing) and are logged clearly. Only THIS specific,
    identified error is caught; any other exception still propagates
    normally, so this does not risk silently masking a genuinely new bug.
    """
    if model_class is None:
        from nisqa.NISQA_model import nisqaModel as model_class  # lazy import

    results_path = Path(output_dir) / "NISQA_results.csv"

    if results_path.exists():
        log_fn(f"  [reusing existing raw NISQA output at {results_path}, skipping model.predict()]")
    else:
        working_df = df.copy()
        excluded_too_long: list[str] = []

        while True:
            if len(working_df) == 0:
                log_fn("  [every clip in this batch was excluded as too long for NISQA -- nothing left to score]")
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                pd.DataFrame(columns=[csv_deg_column, "mos_pred"]).to_csv(results_path, index=False)
                break

            with tempfile.TemporaryDirectory() as tmpdir:
                csv_path = str(Path(tmpdir) / "nisqa_input.csv")
                working_df[[csv_deg_column]].to_csv(csv_path, index=False)

                attempt_output_dir = Path(tmpdir) / "attempt_out"
                attempt_output_dir.mkdir()
                args = build_nisqa_predict_csv_args(
                    csv_path=csv_path,
                    pretrained_model_path=pretrained_model_path,
                    output_dir=str(attempt_output_dir),
                    csv_deg_column=csv_deg_column,
                )
                model = model_class(args)

                try:
                    model.predict()
                except ValueError as e:
                    m = _NISQA_TOO_LONG_RE.search(str(e))
                    if m is None:
                        raise  # a different error -- do not swallow it, something else is wrong
                    bad_file = m.group(1)
                    log_fn(f"  [excluding {bad_file}: too long for NISQA's max window count -- retrying without it]")
                    excluded_too_long.append(bad_file)
                    working_df = working_df[working_df[csv_deg_column] != bad_file]
                    continue  # retry with the smaller working_df

                # success: this attempt's results become the durable checkpoint
                attempt_results_path = attempt_output_dir / "NISQA_results.csv"
                if not attempt_results_path.exists():
                    raise FileNotFoundError(
                        f"Expected NISQA output at {attempt_results_path} but it wasn't created. "
                        "Confirm the output filename against your installed NISQA version."
                    )
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                pd.read_csv(attempt_results_path).to_csv(results_path, index=False)
                break

        if excluded_too_long:
            log_fn(f"  [{len(excluded_too_long)} clip(s) excluded as too-long-for-NISQA in this batch: {excluded_too_long}]")

    # CONFIRMED against a real run (not guessed): NISQA's predict_csv
    # mode writes NISQA_results.csv with columns
    #   audio_path,mos_pred,noi_pred,dis_pred,col_pred,loud_pred,model
    # -- the file-identifying column is named EXACTLY whatever csv_deg
    # was set to (here: "audio_path", matching our own manifest column,
    # not a fixed "deg" as an earlier version of this code assumed
    # before ever being run against real weights). Since both df and
    # results now share the identical column name, a plain `on=` merge
    # is correct and avoids ending up with `_x`/`_y` suffixed duplicates.
    # Excluded (too-long) clips simply have no matching row in `results`,
    # so the left merge below gives them nisqa_score=NaN naturally, rather
    # than requiring special-case handling here.
    if not results_path.exists():
        raise FileNotFoundError(
            f"Expected NISQA output at {results_path} but it wasn't created. "
            "Confirm the output filename against your installed NISQA version."
        )
    results = pd.read_csv(results_path)
    merged = df.merge(results, on=csv_deg_column, how="left")
    merged["nisqa_score"] = merged["mos_pred"]
    return merged


# ============================================================================
# Path 2: lightweight SNR fallback estimator (no external weights needed)
# ============================================================================

@dataclasses.dataclass
class SNREstimate:
    snr_db: float
    noise_floor_db: float
    signal_level_db: float


def _read_wav_as_float(path: str) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file (16-bit, mono or multi-channel) using only the
    stdlib `wave` module -- no librosa/soundfile dependency needed for this
    fallback path, keeping it usable even in a minimal environment.
    """
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frame_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_width != 2:
        raise ValueError(f"Only 16-bit PCM WAV is supported by this fallback estimator, got sample_width={sample_width} bytes")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)  # downmix to mono
    return audio, frame_rate


def estimate_snr_fallback(
    audio_path: str,
    *,
    frame_ms: float = 20.0,
    noise_percentile: float = 10.0,
    signal_percentile: float = 95.0,
    eps: float = 1e-10,
) -> SNREstimate:
    """Percentile-based SNR estimate: split audio into short frames, compute
    per-frame RMS energy, treat the low-percentile frames as "noise floor"
    and the high-percentile frames as "signal-active", report the dB gap.

    This is a coarse, standard heuristic (NOT a substitute for NISQA's
    learned perceptual model) -- appropriate as a fast pre-filter or as a
    fallback when NISQA weights aren't available yet, not as the final
    quality signal for the paper's stratification.
    """
    audio, sr = _read_wav_as_float(audio_path)
    frame_len = max(1, int(sr * frame_ms / 1000))
    n_frames = len(audio) // frame_len
    if n_frames < 2:
        raise ValueError(f"Audio too short ({len(audio)} samples at {sr}Hz) to compute frame-level SNR with frame_ms={frame_ms}")

    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + eps)
    frame_db = 20 * np.log10(frame_rms + eps)

    noise_floor_db = float(np.percentile(frame_db, noise_percentile))
    signal_level_db = float(np.percentile(frame_db, signal_percentile))

    return SNREstimate(
        snr_db=signal_level_db - noise_floor_db,
        noise_floor_db=noise_floor_db,
        signal_level_db=signal_level_db,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    snr_p = sub.add_parser("snr", help="Run the lightweight SNR fallback estimator over a manifest")
    snr_p.add_argument("--manifest", required=True)
    snr_p.add_argument("--output", required=True)

    nisqa_p = sub.add_parser("nisqa", help="Run real NISQA scoring (requires pretrained weights)")
    nisqa_p.add_argument("--manifest", required=True)
    nisqa_p.add_argument("--pretrained-model", required=True)
    nisqa_p.add_argument("--output-dir", required=True)
    nisqa_p.add_argument("--output", required=True)
    nisqa_p.add_argument("--chunk-size", type=int, default=500,
                          help="Process this many clips at a time, printing progress+ETA after each "
                               "chunk and checkpointing to {output-dir}/chunk_NNNNN.csv -- re-running "
                               "the same command after an interruption skips already-finished chunks. "
                               "Set very large (e.g. larger than your manifest) to disable chunking.")

    args = parser.parse_args()

    try:
        from .schema_1 import load_manifest, save_manifest
    except ImportError:
        from src.data.schema_1 import load_manifest, save_manifest

    if args.command == "snr":
        df = load_manifest(args.manifest)
        scores = []
        for path in df["audio_path"]:
            try:
                scores.append(estimate_snr_fallback(path).snr_db)
            except (FileNotFoundError, ValueError, wave.Error) as e:
                print(f"  [skipping {path}: {e}]")
                scores.append(float("nan"))
        df["snr_fallback_db"] = scores
        save_manifest(df, args.output)
        print(f"Wrote {args.output} ({df['snr_fallback_db'].notna().sum()}/{len(df)} clips scored)")

    elif args.command == "nisqa":
        df = load_manifest(args.manifest)
        result = compute_nisqa_scores_chunked(
            df, pretrained_model_path=args.pretrained_model, output_dir=args.output_dir,
            chunk_size=args.chunk_size,
        )
        save_manifest(result, args.output)
        print(f"Wrote {args.output}")
