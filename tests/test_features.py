import wave

import numpy as np
import pytest
import torch

from src.models.features import (
    Batch,
    WHISPER_N_MELS,
    dynamic_pad_collate,
    extract_log_mel_whisper,
    load_and_resample,
)


def _write_wav(path: str, samples: np.ndarray, sr: int) -> None:
    int16 = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16.tobytes())


class TestLoadAndResample:
    def test_resamples_to_target_rate(self, tmp_path):
        sr_original = 22050
        t = np.arange(int(1.0 * sr_original)) / sr_original
        samples = 0.5 * np.sin(2 * np.pi * 440 * t)
        path = str(tmp_path / "tone.wav")
        _write_wav(path, samples, sr_original)

        waveform = load_and_resample(path, target_sr=16000)
        assert waveform.ndim == 1
        # ~1 second of audio at 16kHz -> ~16000 samples, allow resampling slack
        assert 15500 < waveform.shape[0] < 16500

    def test_downmixes_stereo(self, tmp_path):
        sr = 16000
        t = np.arange(sr) / sr
        left = 0.5 * np.sin(2 * np.pi * 440 * t)
        right = 0.5 * np.sin(2 * np.pi * 880 * t)
        stereo = np.stack([left, right], axis=1).flatten()
        path = str(tmp_path / "stereo.wav")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((np.clip(stereo, -1, 1) * 32767).astype(np.int16).tobytes())

        waveform = load_and_resample(path, target_sr=sr)
        assert waveform.ndim == 1  # confirms downmix to mono happened


class TestLogMelExtraction:
    def test_output_shape_has_correct_n_mels(self):
        waveform = torch.randn(16000 * 2)  # 2 seconds at 16kHz
        log_mel = extract_log_mel_whisper(waveform)
        assert log_mel.shape[0] == WHISPER_N_MELS

    def test_clamp_floor_invariant_holds_for_high_dynamic_range_audio(self):
        # The max-8/+4//4 normalization guarantees an exact invariant IF the
        # clamp floor actually engages: once some value falls below
        # (log_max - 8) in log10-power space, it gets floored there, so
        # (post-normalization max - min) becomes exactly 8/4 = 2.0. This
        # only engages for audio with real dynamic range (loud vs.
        # near-silent regions, like real speech) -- NOT for stationary
        # white noise, which doesn't span 8 log10-power units. The first
        # version of this test asserted an absolute bound on white-noise
        # input and failed, because that bound was never actually
        # guaranteed by the transform for that input -- fixed here to test
        # the real invariant, on input where it's actually expected to hold.
        sr = 16000
        t = torch.arange(sr * 2).float() / sr
        loud_tone = 0.9 * torch.sin(2 * torch.pi * 440 * t)
        near_silence = 1e-5 * torch.randn(sr * 2)
        envelope = ((t % 1.0) < 0.5).float()  # loud for first half-second of every second, silent otherwise
        waveform = loud_tone * envelope + near_silence

        log_mel = extract_log_mel_whisper(waveform)
        assert torch.isfinite(log_mel).all()
        observed_range = (log_mel.max() - log_mel.min()).item()
        assert abs(observed_range - 2.0) < 1e-4, (
            f"expected exactly 2.0 (8 log10-power units / 4) once the clamp floor engages "
            f"on high-dynamic-range audio, got {observed_range}"
        )

    def test_longer_audio_gives_more_frames(self):
        short = extract_log_mel_whisper(torch.randn(16000 * 1))
        long = extract_log_mel_whisper(torch.randn(16000 * 3))
        assert long.shape[1] > short.shape[1]


class TestDynamicPadCollate:
    def test_rejects_empty_batch(self):
        with pytest.raises(ValueError, match="empty batch"):
            dynamic_pad_collate([])

    def test_log_mel_mode_pads_to_longest_item(self):
        items = [torch.randn(80, 100), torch.randn(80, 150), torch.randn(80, 80)]
        batch = dynamic_pad_collate(items, mode="log_mel")
        assert batch.features.shape == (3, 80, 150)  # padded to the longest (150), NOT a fixed 3000
        assert torch.equal(batch.lengths, torch.tensor([100, 150, 80]))

    def test_log_mel_mode_preserves_original_content_before_pad_boundary(self):
        items = [torch.randn(80, 100), torch.randn(80, 150)]
        batch = dynamic_pad_collate(items, mode="log_mel")
        assert torch.allclose(batch.features[0, :, :100], items[0])
        assert torch.allclose(batch.features[1, :, :150], items[1])

    def test_log_mel_mode_pad_region_is_pad_value(self):
        items = [torch.randn(80, 100), torch.randn(80, 150)]
        batch = dynamic_pad_collate(items, mode="log_mel", pad_value=-99.0)
        assert torch.all(batch.features[0, :, 100:] == -99.0)

    def test_raw_waveform_mode_pads_correctly(self):
        items = [torch.randn(8000), torch.randn(12000), torch.randn(4000)]
        batch = dynamic_pad_collate(items, mode="raw_waveform")
        assert batch.features.shape == (3, 12000)
        assert torch.equal(batch.lengths, torch.tensor([8000, 12000, 4000]))

    def test_attention_mask_matches_true_lengths(self):
        items = [torch.randn(80, 100), torch.randn(80, 150)]
        batch = dynamic_pad_collate(items, mode="log_mel")
        assert batch.attention_mask.shape == (2, 150)
        assert batch.attention_mask[0, :100].all() and not batch.attention_mask[0, 100:].any()
        assert batch.attention_mask[1, :150].all()

    def test_rejects_inconsistent_n_mels(self):
        items = [torch.randn(80, 100), torch.randn(64, 100)]
        with pytest.raises(ValueError, match="Inconsistent n_mels"):
            dynamic_pad_collate(items, mode="log_mel")

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            dynamic_pad_collate([torch.randn(80, 10)], mode="bogus")
