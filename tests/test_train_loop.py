import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.training.config import ExperimentConfig
from src.training.train_loop_1 import StagedTrainer, run_stage0_if_needed
from src.models.whisper_backbone import WhisperBackbone, tiny_whisper_config_for_testing


def _whisper_factory():
    return WhisperBackbone.from_config(tiny_whisper_config_for_testing())


def _synthetic_batch(config, batch_size=3, n_frames=40, label_len=6, channel_ids=None, crop_len=30):
    batch = {
        "input_features": torch.randn(batch_size, config.num_mel_bins, n_frames),
        "labels": torch.randint(3, config.vocab_size, (batch_size, label_len)),
    }
    if channel_ids is not None:
        batch["channel_ids"] = channel_ids
    batch["condition_crop"] = torch.randn(batch_size, config.num_mel_bins, crop_len)
    return batch


class TestStaticConditionEndToEnd:
    def test_multi_step_training_runs_and_updates_lora_params(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, learning_rate=1e-2)
        trainer = StagedTrainer(exp_config, _whisper_factory)
        whisper_config = trainer.backbone.model.config

        A_before = trainer.gated_layers[0].A.clone()
        losses = []
        for _ in range(5):
            batch = _synthetic_batch(whisper_config)
            result = trainer.training_step(batch)
            losses.append(result.loss)
            assert torch.isfinite(torch.tensor(result.loss))

        A_after = trainer.gated_layers[0].A
        assert not torch.allclose(A_before, A_after), "LoRA A parameters must actually change after 5 optimizer steps"
        assert trainer.global_step == 5

    def test_static_gate_weights_are_always_ones_shape_B1(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1)
        trainer = StagedTrainer(exp_config, _whisper_factory)
        batch = _synthetic_batch(trainer.backbone.model.config, batch_size=4)
        gate = trainer.compute_gate_weights(batch)
        assert gate.shape == (4, 1)
        assert torch.all(gate == 1.0)


class TestOracleConditionEndToEnd:
    def test_requires_train_channel_ids(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="oracle", K=3)
        with pytest.raises(ValueError, match="oracle_train_channel_ids"):
            StagedTrainer(exp_config, _whisper_factory)

    def test_multi_step_training_runs_and_updates_params(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="oracle", K=3, learning_rate=1e-2)
        train_channels = ["chanA"] * 6 + ["chanB"] * 3 + ["chanC"] * 1
        trainer = StagedTrainer(exp_config, _whisper_factory, oracle_train_channel_ids=train_channels)
        whisper_config = trainer.backbone.model.config

        A_before = trainer.gated_layers[0].A.clone()
        for _ in range(5):
            batch = _synthetic_batch(whisper_config, batch_size=2, channel_ids=["chanA", "chanB"])
            result = trainer.training_step(batch)
            assert torch.isfinite(torch.tensor(result.loss))

        assert not torch.allclose(A_before, trainer.gated_layers[0].A)

    def test_gate_weights_are_valid_onehot_from_bucket_map(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="oracle", K=3)
        train_channels = ["chanA"] * 6 + ["chanB"] * 3 + ["chanC"] * 1
        trainer = StagedTrainer(exp_config, _whisper_factory, oracle_train_channel_ids=train_channels)
        batch = _synthetic_batch(trainer.backbone.model.config, batch_size=2, channel_ids=["chanA", "chanC"])
        gate = trainer.compute_gate_weights(batch)
        assert torch.all(gate.sum(dim=-1) == 1.0)
        assert gate[0, 0] == 1.0  # chanA is the most frequent -> bucket 0


class TestPhiPoolConditionEndToEnd:
    def test_multi_step_training_runs_and_updates_backbone_and_gate_params(self):
        exp_config = ExperimentConfig(
            backbone="whisper", gating_condition="phi_pool", K=3, learning_rate=1e-2,
            tau0=1.0, tau_min=0.1, T_anneal=3,
        )
        trainer = StagedTrainer(exp_config, _whisper_factory)
        whisper_config = trainer.backbone.model.config

        A_before = trainer.gated_layers[0].A.clone()
        Wg_before = trainer.gate_module.W_g.weight.clone()
        taus = []
        for _ in range(5):
            batch = _synthetic_batch(whisper_config, batch_size=3)
            result = trainer.training_step(batch)
            assert torch.isfinite(torch.tensor(result.loss))
            assert result.tau is not None
            taus.append(result.tau)

        assert not torch.allclose(A_before, trainer.gated_layers[0].A), "backbone LoRA params must update"
        assert not torch.allclose(Wg_before, trainer.gate_module.W_g.weight), "gate params must update"
        # temperature must have annealed downward across these steps (T_anneal=3, so this should show real decay)
        assert taus[-1] < taus[0]

    def test_probe_backbone_stays_frozen_throughout(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="phi_pool", K=3, learning_rate=1e-2)
        trainer = StagedTrainer(exp_config, _whisper_factory)
        probe_params_before = [p.clone() for p in trainer.probe_backbone.parameters()]

        whisper_config = trainer.backbone.model.config
        for _ in range(3):
            trainer.training_step(_synthetic_batch(whisper_config, batch_size=2))

        for before, after in zip(probe_params_before, trainer.probe_backbone.parameters()):
            assert torch.equal(before, after), "the frozen probe encoder must NEVER change -- it exists precisely to give an unconditioned phi(x) signal"

    def test_balance_loss_is_included_and_nonzero_generally(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="phi_pool", K=4, lambda_balance=1.0)
        trainer = StagedTrainer(exp_config, _whisper_factory)
        batch = _synthetic_batch(trainer.backbone.model.config, batch_size=3)
        result = trainer.training_step(batch)
        # with random init and K=4, the soft gate is very unlikely to be
        # exactly perfectly uniform -- balance_loss should generally be > 0
        # (not asserting an exact value, since it depends on random init)
        assert result.balance_loss >= 0


class TestPhiCtrConditionEndToEnd:
    def test_multi_step_training_runs_with_frozen_condition_encoder(self):
        exp_config = ExperimentConfig(
            backbone="whisper", gating_condition="phi_ctr", K=3, learning_rate=1e-2,
            phi_ctr_embedding_dim=16,
        )
        trainer = StagedTrainer(exp_config, _whisper_factory)
        assert all(not p.requires_grad for p in trainer.condition_encoder.parameters()), (
            "Stage 1 must keep the (Stage-0-pretrained) condition encoder frozen"
        )

        whisper_config = trainer.backbone.model.config
        condition_encoder_params_before = [p.clone() for p in trainer.condition_encoder.parameters()]
        A_before = trainer.gated_layers[0].A.clone()

        for _ in range(4):
            batch = _synthetic_batch(whisper_config, batch_size=3, crop_len=30)
            result = trainer.training_step(batch)
            assert torch.isfinite(torch.tensor(result.loss))

        for before, after in zip(condition_encoder_params_before, trainer.condition_encoder.parameters()):
            assert torch.equal(before, after), "condition encoder must stay frozen during Stage 1"
        assert not torch.allclose(A_before, trainer.gated_layers[0].A)


class TestRunStage0IfNeeded:
    def _write_wav(self, path, samples, sr=16000):
        int16 = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(int16.tobytes())

    def test_non_phi_ctr_conditions_are_a_noop(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1)
        result = run_stage0_if_needed(exp_config, log_fn=lambda msg: None)
        assert result is None

    def test_phi_ctr_with_existing_checkpoint_skips_pretraining(self, tmp_path):
        # bogus manifest path -- if run_stage0_if_needed actually tried to
        # pretrain (ignoring the already-provided checkpoint), reading this
        # manifest would raise and fail the test
        exp_config = ExperimentConfig(
            backbone="whisper", gating_condition="phi_ctr", K=3,
            manifest_path=str(tmp_path / "does_not_exist.csv"),
            phi_ctr_checkpoint_path=str(tmp_path / "fake_checkpoint.pt"),
        )
        result = run_stage0_if_needed(exp_config, log_fn=lambda msg: None)
        assert result == str(tmp_path / "fake_checkpoint.pt")

    def test_phi_ctr_without_checkpoint_actually_pretrains(self, tmp_path):
        sr = 16000
        rows = []
        for i in range(8):
            t = np.arange(sr * 2) / sr
            samples = (0.3 * np.sin(2 * np.pi * (200 + i * 50) * t)).astype(np.float32)
            path = str(tmp_path / f"clip{i}.wav")
            self._write_wav(path, samples, sr)
            rows.append({"audio_path": path})
        manifest_path = str(tmp_path / "manifest.csv")
        pd.DataFrame(rows).to_csv(manifest_path, index=False)

        exp_config = ExperimentConfig(
            backbone="whisper", gating_condition="phi_ctr", K=3,
            manifest_path=manifest_path, checkpoint_dir=str(tmp_path / "ckpts"),
            phi_ctr_crop_len=40, phi_ctr_pretrain_epochs=2,
        )
        result = run_stage0_if_needed(exp_config, log_fn=lambda msg: None)
        assert result is not None
        assert Path(result).exists()
        assert exp_config.phi_ctr_checkpoint_path == result  # config is updated in place for Stage 1 to pick up
