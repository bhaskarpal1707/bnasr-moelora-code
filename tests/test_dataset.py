import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.text_vocab import build_char_vocab, encode_text
from src.training.dataset import ASRDataset, ctc_collate, get_collate_fn, whisper_collate
from src.training.config import ExperimentConfig
from src.training.train_loop_1 import StagedTrainer
from src.models.whisper_backbone import WhisperBackbone, tiny_whisper_config_for_testing
from src.models.ctc_backbone import CTCBackbone, tiny_conformer_config_for_testing


def _write_wav(path, duration_s=1.5, sr=16000, seed=0):
    rng = np.random.default_rng(seed)
    samples = (0.3 * np.sin(2 * np.pi * 220 * np.arange(int(duration_s * sr)) / sr) + rng.normal(0, 0.02, int(duration_s * sr))).astype(np.float32)
    int16 = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(int16.tobytes())


def _make_manifest(tmp_path, n=5):
    texts = ["আমি ভাত খাই", "সে বাড়ি যায়", "তুমি কেমন আছ", "আজকে বৃষ্টি হচ্ছে", "বাংলাদেশ সুন্দর দেশ"]
    rows = []
    for i in range(n):
        path = tmp_path / f"clip{i}.wav"
        # NOTE: kept short (well under ~1.28s) so the resulting log-mel
        # frame count stays within tiny_whisper_config_for_testing()'s
        # max_source_positions=64 capacity (64*2=128 encoder-input frames
        # max) -- an earlier version used 1.5-1.8s clips and hit a
        # legitimate ValueError from enable_variable_length_encoder's
        # capacity check, not a bug in the data pipeline itself.
        _write_wav(path, duration_s=0.6 + 0.05 * i, seed=i)
        rows.append({
            "clip_id": f"c{i}", "audio_path": str(path), "subtitle_text": texts[i % len(texts)],
            "video_id": f"v{i // 2}", "channel_id": f"ch{i % 2}", "split": "train",
        })
    return pd.DataFrame(rows)


def _dummy_tokenizer(text: str) -> list[int]:
    # trivial stand-in: ord() of each char, mod a small vocab size, +3 to
    # avoid colliding with special ids -- good enough to test collate/batch
    # SHAPE and dtype correctness without needing a real tokenizer.
    return [((ord(c) % 50) + 3) for c in text] or [3]


class TestASRDatasetWhisper:
    def test_item_has_expected_keys(self, tmp_path):
        manifest = _make_manifest(tmp_path)
        ds = ASRDataset(manifest, backbone_kind="whisper", tokenizer=_dummy_tokenizer)
        item = ds[0]
        assert set(item.keys()) >= {"features", "label_ids", "channel_id", "condition_crop"}

    def test_features_have_80_mel_bins(self, tmp_path):
        manifest = _make_manifest(tmp_path)
        ds = ASRDataset(manifest, backbone_kind="whisper", tokenizer=_dummy_tokenizer)
        assert ds[0]["features"].shape[0] == 80

    def test_empty_transcript_does_not_crash(self, tmp_path):
        manifest = _make_manifest(tmp_path, n=1)
        manifest.loc[0, "subtitle_text"] = None
        ds = ASRDataset(manifest, backbone_kind="whisper", tokenizer=_dummy_tokenizer)
        item = ds[0]  # should not raise
        assert len(item["label_ids"]) >= 1

    def test_split_filtering(self, tmp_path):
        manifest = _make_manifest(tmp_path, n=4)
        manifest.loc[0:1, "split"] = "test"
        ds_train = ASRDataset(manifest, backbone_kind="whisper", tokenizer=_dummy_tokenizer, split="train")
        ds_test = ASRDataset(manifest, backbone_kind="whisper", tokenizer=_dummy_tokenizer, split="test")
        assert len(ds_train) == 2
        assert len(ds_test) == 2


class TestWhisperCollate:
    def test_batch_shapes_and_padding(self, tmp_path):
        manifest = _make_manifest(tmp_path, n=3)
        ds = ASRDataset(manifest, backbone_kind="whisper", tokenizer=_dummy_tokenizer)
        loader = DataLoader(ds, batch_size=3, collate_fn=whisper_collate)
        batch = next(iter(loader))

        assert batch["input_features"].shape[0] == 3
        assert batch["input_features"].shape[1] == 80
        assert batch["labels"].shape[0] == 3
        assert len(batch["channel_ids"]) == 3
        assert batch["condition_crop"].shape == (3, 80, 100)

    def test_label_padding_uses_ignore_index(self, tmp_path):
        manifest = _make_manifest(tmp_path, n=2)
        manifest.loc[0, "subtitle_text"] = "a"       # short -> 1 token
        manifest.loc[1, "subtitle_text"] = "abcdefgh"  # long -> 8 tokens
        ds = ASRDataset(manifest, backbone_kind="whisper", tokenizer=_dummy_tokenizer)
        loader = DataLoader(ds, batch_size=2, collate_fn=whisper_collate)
        batch = next(iter(loader))
        # the short label's row must be padded with -100 past its real length
        assert (batch["labels"][0, 1:] == -100).all()


class TestASRDatasetAndCollateCTC:
    def test_ctc_collate_batch_shapes(self, tmp_path):
        manifest = _make_manifest(tmp_path, n=3)
        vocab = build_char_vocab(manifest["subtitle_text"].tolist())
        tokenizer = lambda text: encode_text(text, vocab)
        ds = ASRDataset(manifest, backbone_kind="ctc", tokenizer=tokenizer)
        loader = DataLoader(ds, batch_size=3, collate_fn=ctc_collate)
        batch = next(iter(loader))

        assert batch["input_values"].ndim == 2  # (B, T_raw)
        assert batch["input_values"].shape[0] == 3
        assert batch["input_lengths"].shape == (3,)
        assert batch["targets"].shape[0] == 3
        assert batch["target_lengths"].shape == (3,)
        assert batch["condition_crop"].shape == (3, 80, 100)

    def test_input_lengths_reflect_true_unpadded_length(self, tmp_path):
        manifest = _make_manifest(tmp_path, n=3)  # deliberately different durations (via the 0.6+0.05*i formula)
        vocab = build_char_vocab(manifest["subtitle_text"].tolist())
        ds = ASRDataset(manifest, backbone_kind="ctc", tokenizer=lambda t: encode_text(t, vocab))
        loader = DataLoader(ds, batch_size=3, collate_fn=ctc_collate)
        batch = next(iter(loader))
        # lengths must differ (not all padded-to-max, which would silently
        # discard the whole point of tracking true lengths for CTC)
        assert len(set(batch["input_lengths"].tolist())) > 1


class TestGetCollateFn:
    def test_returns_correct_function_per_backbone(self):
        assert get_collate_fn("whisper") is whisper_collate
        assert get_collate_fn("ctc") is ctc_collate


class TestFullDataLoaderToStagedTrainerIntegration:
    """The real point of Step 34: a batch produced by the REAL DataLoader
    (real audio files, real collate function) must be directly usable by
    StagedTrainer.training_step with zero glue code -- proving the two
    halves of this pipeline (Steps 21-25's trainer, Step 34's data loading)
    actually fit together, not just that each independently "looks right".
    """

    def test_whisper_dataloader_feeds_staged_trainer_directly(self, tmp_path):
        manifest = _make_manifest(tmp_path, n=4)
        config = tiny_whisper_config_for_testing()
        ds = ASRDataset(manifest, backbone_kind="whisper", tokenizer=lambda t: _dummy_tokenizer(t)[:6], condition_crop_len=30)
        loader = DataLoader(ds, batch_size=4, collate_fn=whisper_collate)
        batch = next(iter(loader))
        # clip label ids into the tiny test vocab's range so this doesn't
        # crash on an out-of-range embedding lookup -- a real tokenizer
        # would already respect the real model's vocab_size
        batch["labels"] = batch["labels"].clamp(max=config.vocab_size - 1)
        batch["labels"][batch["labels"] == -100] = -100  # keep ignore-index intact after clamping

        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, learning_rate=1e-2)
        trainer = StagedTrainer(exp_config, lambda: WhisperBackbone.from_config(config))
        result = trainer.training_step(batch)
        assert torch.isfinite(torch.tensor(result.loss))

    def test_ctc_dataloader_feeds_staged_trainer_directly(self, tmp_path):
        manifest = _make_manifest(tmp_path, n=4)
        config = tiny_conformer_config_for_testing()
        vocab = build_char_vocab(manifest["subtitle_text"].tolist())
        ds = ASRDataset(manifest, backbone_kind="ctc", tokenizer=lambda t: encode_text(t, vocab), condition_crop_len=30)
        loader = DataLoader(ds, batch_size=4, collate_fn=ctc_collate)
        batch = next(iter(loader))

        exp_config = ExperimentConfig(backbone="ctc", gating_condition="static", K=1, learning_rate=1e-2)
        trainer = StagedTrainer(exp_config, lambda: CTCBackbone.from_config(config))
        result = trainer.training_step(batch)
        assert torch.isfinite(torch.tensor(result.loss))

    def test_whisper_oracle_condition_through_real_dataloader(self, tmp_path):
        manifest = _make_manifest(tmp_path, n=4)
        config = tiny_whisper_config_for_testing()
        ds = ASRDataset(manifest, backbone_kind="whisper", tokenizer=lambda t: _dummy_tokenizer(t)[:6], condition_crop_len=30)
        loader = DataLoader(ds, batch_size=4, collate_fn=whisper_collate)
        batch = next(iter(loader))
        batch["labels"] = batch["labels"].clamp(min=-100, max=config.vocab_size - 1)

        exp_config = ExperimentConfig(backbone="whisper", gating_condition="oracle", K=3, learning_rate=1e-2)
        trainer = StagedTrainer(
            exp_config, lambda: WhisperBackbone.from_config(config),
            oracle_train_channel_ids=manifest["channel_id"].tolist(),
        )
        result = trainer.training_step(batch)  # batch["channel_ids"] came straight from the real manifest's channel_id column
        assert torch.isfinite(torch.tensor(result.loss))
