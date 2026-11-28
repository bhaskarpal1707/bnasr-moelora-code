import wave

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.contrastive_embedding import sample_crops
from src.models.features import extract_log_mel_whisper, load_and_resample
from src.training.pretrain_condition_encoder import (
    ConditionPretrainDataset,
    train_condition_encoder,
)


def _write_wav(path: str, samples: np.ndarray, sr: int) -> None:
    int16 = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16.tobytes())


def _make_synthetic_corpus(tmp_path, n_clips_per_condition=6, duration_s=3.0, sr=16000):
    """Three distinct synthetic 'acoustic conditions' (different tone
    frequency + noise level, standing in for different real-world
    background/channel characteristics), several clips each. This is
    exactly the structure the contrastive objective is supposed to exploit:
    within-clip crops should end up more similar than across-clip crops.
    """
    conditions = [
        {"freq": 220, "noise": 0.02},
        {"freq": 600, "noise": 0.10},
        {"freq": 150, "noise": 0.30},
    ]
    rows = []
    clip_idx = 0
    for cond in conditions:
        for _ in range(n_clips_per_condition):
            rng = np.random.default_rng(clip_idx)
            t = np.arange(int(duration_s * sr)) / sr
            phase = rng.uniform(0, 2 * np.pi)
            tone = 0.4 * np.sin(2 * np.pi * cond["freq"] * t + phase)
            noise = rng.normal(0, cond["noise"], size=t.shape)
            samples = (tone + noise).astype(np.float32)
            path = str(tmp_path / f"clip{clip_idx:03d}.wav")
            _write_wav(path, samples, sr)
            rows.append({"clip_id": f"clip{clip_idx:03d}", "audio_path": path, "condition": cond["freq"]})
            clip_idx += 1

    manifest_path = str(tmp_path / "manifest.csv")
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path, rows


class TestConditionPretrainDataset:
    def test_excludes_clips_shorter_than_min_len(self, tmp_path):
        # one normal clip, one deliberately too-short clip
        sr = 16000
        _write_wav(str(tmp_path / "normal.wav"), np.random.randn(sr * 3).astype(np.float32) * 0.1, sr)
        _write_wav(str(tmp_path / "tiny.wav"), np.random.randn(int(sr * 0.05)).astype(np.float32) * 0.1, sr)  # 50ms
        manifest = pd.DataFrame({
            "audio_path": [str(tmp_path / "normal.wav"), str(tmp_path / "tiny.wav")],
        })
        dataset = ConditionPretrainDataset(manifest, min_len_frames=100)
        assert len(dataset) == 1  # only the normal clip survives


class TestTrainConditionEncoderConvergence:
    def test_loss_decreases_over_epochs(self, tmp_path):
        manifest_path, _ = _make_synthetic_corpus(tmp_path)
        result = train_condition_encoder(
            manifest_path, crop_len=60, embedding_dim=16, hidden_channels=16,
            epochs=8, batch_size=6, lr=5e-3, temperature=0.2, seed=0,
            log_fn=lambda msg: None,
        )
        first_loss = result.loss_history[0]
        last_loss = result.loss_history[-1]
        assert last_loss < first_loss, (
            f"expected InfoNCE loss to decrease over training, got {result.loss_history}"
        )

    def test_raises_clearly_when_too_few_clips_survive_filtering(self, tmp_path):
        sr = 16000
        _write_wav(str(tmp_path / "only_one.wav"), np.random.randn(sr * 3).astype(np.float32) * 0.1, sr)
        manifest_path = str(tmp_path / "manifest.csv")
        pd.DataFrame({"audio_path": [str(tmp_path / "only_one.wav")]}).to_csv(manifest_path, index=False)
        with pytest.raises(ValueError, match="at least 2 items"):
            train_condition_encoder(manifest_path, crop_len=60, epochs=1, log_fn=lambda msg: None)

    def test_checkpoint_is_saved_and_loadable(self, tmp_path):
        manifest_path, _ = _make_synthetic_corpus(tmp_path, n_clips_per_condition=4)
        ckpt_path = str(tmp_path / "encoder.pt")
        result = train_condition_encoder(
            manifest_path, crop_len=50, embedding_dim=16, hidden_channels=16,
            epochs=2, batch_size=6, checkpoint_path=ckpt_path, seed=1,
            log_fn=lambda msg: None,
        )
        state_dict = torch.load(ckpt_path, weights_only=True)
        # loadable into a freshly-constructed encoder of the same shape
        from src.models.contrastive_embedding import ConditionEncoder
        fresh = ConditionEncoder(in_channels=80, embedding_dim=16, hidden_channels=16)
        fresh.load_state_dict(state_dict)  # should not raise

    def test_trained_encoder_ranks_same_clip_crop_above_random_negative_more_often_than_chance(self, tmp_path):
        """Real end-to-end validation, made robust: an earlier version of
        this test compared raw MEAN cosine similarity of same-clip vs.
        different-clip pairs, and was flaky -- at this toy scale (16-dim
        embeddings, ~15 epochs), representations end up bunched close to
        the unit sphere (all pairwise similarities ~0.999+), so the mean
        comparison was being decided by 4th-decimal-place floating-point
        noise, not a real learned distinction. Fixed by switching to a
        RANKING metric: for each held-out clip, is its true positive crop
        ranked ABOVE a random negative crop's similarity? This only depends
        on relative order per comparison, not absolute scale, so it's far
        less sensitive to the embedding space being globally bunched near
        the unit sphere -- and it's evaluated over many pairs so a single
        noisy comparison can't flip the result.
        """
        manifest_path, rows = _make_synthetic_corpus(tmp_path, n_clips_per_condition=10)
        full_manifest = pd.read_csv(manifest_path)
        # keep conditions separable in the split: interleave train/held-out
        # within each condition rather than taking a contiguous slice, so
        # held-out isn't accidentally missing a whole condition
        train_manifest = full_manifest.iloc[full_manifest.index % 5 != 0]
        held_out_manifest = full_manifest.iloc[full_manifest.index % 5 == 0]
        train_manifest_path = str(tmp_path / "train_manifest.csv")
        train_manifest.to_csv(train_manifest_path, index=False)
        assert len(held_out_manifest) >= 6, "need enough held-out clips for a meaningful ranking evaluation"

        result = train_condition_encoder(
            train_manifest_path, crop_len=60, embedding_dim=32, hidden_channels=32,
            epochs=30, batch_size=8, lr=5e-3, temperature=0.15, seed=7,
            log_fn=lambda msg: None,
        )
        encoder = result.encoder
        encoder.eval()

        held_out_paths = held_out_manifest["audio_path"].tolist()
        log_mels = [extract_log_mel_whisper(load_and_resample(p)) for p in held_out_paths]

        # multiple independent crop draws per clip -> multiple independent
        # ranking trials, for a statistically meaningful win rate rather
        # than one comparison per clip
        n_trials_per_clip = 4
        wins, total = 0, 0
        gen = torch.Generator().manual_seed(123)
        with torch.no_grad():
            for i, lm in enumerate(log_mels):
                other_idx = (i + 1) % len(log_mels)
                for _ in range(n_trials_per_clip):
                    c1, c2 = sample_crops(lm, crop_len=60, generator=gen)
                    c_neg, _ = sample_crops(log_mels[other_idx], crop_len=60, generator=gen)

                    z1 = encoder(c1.unsqueeze(0))
                    z_pos = encoder(c2.unsqueeze(0))
                    z_neg = encoder(c_neg.unsqueeze(0))

                    sim_pos = torch.cosine_similarity(z1, z_pos).item()
                    sim_neg = torch.cosine_similarity(z1, z_neg).item()
                    wins += int(sim_pos > sim_neg)
                    total += 1

        win_rate = wins / total
        assert win_rate > 0.6, (
            f"expected the true positive crop to rank above a random negative "
            f"more than 60% of the time after training, got {win_rate:.2f} ({wins}/{total})"
        )
