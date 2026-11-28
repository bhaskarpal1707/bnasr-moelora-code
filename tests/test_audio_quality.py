import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.audio_quality_1 import (
    build_nisqa_predict_csv_args,
    compute_nisqa_scores,
    estimate_snr_fallback,
)


def _write_wav(path: str, samples: np.ndarray, sr: int = 16000) -> None:
    """samples: float32 array in [-1, 1]."""
    int16 = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16.tobytes())


def _make_tone_plus_noise(duration_s: float, sr: int, tone_amp: float, noise_amp: float, seed: int) -> np.ndarray:
    """Synthetic 'speech-ish' signal: a tone bursts on/off (mimicking
    speech-active vs. silent regions) with additive Gaussian noise at a
    controllable level -- exactly the structure the percentile-based
    estimator is designed to detect.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_s * sr)) / sr
    tone = tone_amp * np.sin(2 * np.pi * 220 * t)
    # amplitude envelope: on for the first half of every 0.5s block, off for the second half
    envelope = ((t % 0.5) < 0.25).astype(np.float32)
    signal = tone * envelope
    noise = rng.normal(0, noise_amp, size=signal.shape).astype(np.float32)
    return (signal + noise).astype(np.float32)


class TestSNRFallbackEstimator:
    def test_higher_noise_gives_lower_estimated_snr(self, tmp_path):
        sr = 16000
        snrs = []
        for noise_amp in [0.01, 0.05, 0.15, 0.4]:
            samples = _make_tone_plus_noise(duration_s=2.0, sr=sr, tone_amp=0.8, noise_amp=noise_amp, seed=0)
            path = str(tmp_path / f"noise_{noise_amp}.wav")
            _write_wav(path, samples, sr)
            snrs.append(estimate_snr_fallback(path).snr_db)

        # the core claim: monotonically non-increasing as noise increases
        assert all(snrs[i] >= snrs[i + 1] for i in range(len(snrs) - 1)), (
            f"expected SNR estimate to decrease as injected noise increases, got {snrs}"
        )

    def test_pure_silence_plus_noise_has_low_snr(self, tmp_path):
        sr = 16000
        rng = np.random.default_rng(1)
        samples = rng.normal(0, 0.1, size=int(2.0 * sr)).astype(np.float32)  # no tone at all
        path = str(tmp_path / "pure_noise.wav")
        _write_wav(path, samples, sr)
        est = estimate_snr_fallback(path)
        # with no signal bursts at all, the 95th and 10th percentile of a
        # stationary noise process should be close together -> low SNR estimate
        assert est.snr_db < 15.0

    def test_clean_bursty_tone_has_high_snr(self, tmp_path):
        sr = 16000
        samples = _make_tone_plus_noise(duration_s=2.0, sr=sr, tone_amp=0.9, noise_amp=0.001, seed=2)
        path = str(tmp_path / "clean.wav")
        _write_wav(path, samples, sr)
        est = estimate_snr_fallback(path)
        assert est.snr_db > 20.0

    def test_rejects_too_short_audio(self, tmp_path):
        sr = 16000
        samples = np.zeros(5, dtype=np.float32)  # far shorter than one frame
        path = str(tmp_path / "tiny.wav")
        _write_wav(path, samples, sr)
        with pytest.raises(ValueError, match="too short"):
            estimate_snr_fallback(path)

    def test_rejects_non_16bit_wav(self, tmp_path):
        path = str(tmp_path / "weird.wav")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(1)  # 8-bit, unsupported by this estimator
            wf.setframerate(16000)
            wf.writeframes(bytes([128] * 16000))
        with pytest.raises(ValueError, match="16-bit PCM"):
            estimate_snr_fallback(path)

    def test_stereo_wav_is_downmixed_without_crashing(self, tmp_path):
        sr = 16000
        mono = _make_tone_plus_noise(duration_s=1.0, sr=sr, tone_amp=0.5, noise_amp=0.02, seed=3)
        stereo = np.stack([mono, mono * 0.9], axis=1).flatten()
        path = str(tmp_path / "stereo.wav")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((np.clip(stereo, -1, 1) * 32767).astype(np.int16).tobytes())
        est = estimate_snr_fallback(path)  # should not raise
        assert est.snr_db > 0


class TestNisqaWrapper:
    def test_build_args_predict_csv_shape(self, tmp_path):
        args = build_nisqa_predict_csv_args(
            csv_path="input.csv", pretrained_model_path="weights/nisqa.tar",
            output_dir="out/", csv_deg_column="audio_path", num_workers=2, batch_size=16,
        )
        # exact keys required by the real nisqaModel.__init__ / run_predict.py,
        # verified against github.com/gabrielmittag/NISQA/blob/master/run_predict.py
        assert args["mode"] == "predict_csv"
        assert args["csv_file"] == "input.csv"
        assert args["csv_deg"] == "audio_path"
        assert args["data_dir"] == ""  # predict_csv mode defaults data_dir to ''
        assert args["tr_bs_val"] == args["bs"] == 16
        assert args["tr_num_workers"] == args["num_workers"] == 2

    def test_compute_nisqa_scores_with_mocked_model(self, tmp_path):
        """Verifies the wrapper's plumbing (temp CSV creation, args
        construction, results merge) without needing real NISQA weights, by
        injecting a fake model_class that writes a plausible results.csv.
        """
        df = pd.DataFrame({
            "clip_id": ["c1", "c2"],
            "audio_path": ["/fake/c1.wav", "/fake/c2.wav"],
        })
        output_dir = tmp_path / "nisqa_out"
        output_dir.mkdir()

        class FakeNisqaModel:
            def __init__(self, args):
                self.args = args

            def predict(self):
                # simulate NISQA writing its results file
                fake_results = pd.DataFrame({
                    "deg": ["/fake/c1.wav", "/fake/c2.wav"],
                    "mos_pred": [3.2, 1.8],
                })
                fake_results.to_csv(Path(self.args["output_dir"]) / "NISQA_results.csv", index=False)

        result = compute_nisqa_scores(
            df, pretrained_model_path="fake_weights.tar", output_dir=str(output_dir), model_class=FakeNisqaModel,
        )
        assert list(result["nisqa_score"]) == [3.2, 1.8]

    def test_compute_nisqa_scores_raises_clear_error_if_results_missing(self, tmp_path):
        df = pd.DataFrame({"clip_id": ["c1"], "audio_path": ["/fake/c1.wav"]})
        output_dir = tmp_path / "empty_out"
        output_dir.mkdir()

        class SilentFakeModel:
            def __init__(self, args):
                pass

            def predict(self):
                pass  # doesn't write anything -- simulates a broken/misconfigured run

        with pytest.raises(FileNotFoundError, match="Expected NISQA output"):
            compute_nisqa_scores(df, pretrained_model_path="x", output_dir=str(output_dir), model_class=SilentFakeModel)
