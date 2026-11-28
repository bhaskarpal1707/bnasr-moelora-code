import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import launch_training

from src.training.config import ExperimentConfig


class TestSmokeTestRun:
    @pytest.mark.parametrize("backbone,condition,K", [
        ("whisper", "static", 1),
        ("whisper", "oracle", 3),
        ("whisper", "phi_pool", 3),
        ("whisper", "phi_ctr", 3),
        ("ctc", "static", 1),
        ("ctc", "oracle", 3),
        ("ctc", "phi_pool", 3),
        ("ctc", "phi_ctr", 3),
    ])
    def test_smoke_test_runs_end_to_end_for_every_grid_condition(self, backbone, condition, K):
        # the actual point of Step 34: every one of the 8 grid conditions
        # must run through the REAL launch script entry point (not just
        # StagedTrainer called directly, as Step 28's test does), including
        # gradient accumulation and checkpoint saving.
        config = ExperimentConfig(backbone=backbone, gating_condition=condition, K=K, batch_size=4)
        trainer = launch_training.run(config, smoke_test=True, micro_batch_size=2, max_steps_override=2)
        assert trainer.global_step == 2

    def test_checkpoint_file_is_actually_written(self, tmp_path, monkeypatch):
        config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, batch_size=4)
        trainer = launch_training.run(config, smoke_test=True, micro_batch_size=2, max_steps_override=1)
        final_ckpt = Path(config.checkpoint_dir) / f"{config.experiment_name}_final.pt"
        assert final_ckpt.exists()

    def test_gradient_accumulation_math_matches_cli_reported_values(self, capsys):
        config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, batch_size=8)
        launch_training.run(config, smoke_test=True, micro_batch_size=2, max_steps_override=1)
        captured = capsys.readouterr()
        assert "Effective batch size 8 = 2 micro-batch x 4 accumulation steps" in captured.out


class TestCheckpointContents:
    def test_checkpoint_contains_expected_keys(self):
        config = ExperimentConfig(backbone="whisper", gating_condition="phi_pool", K=3, batch_size=4)
        trainer = launch_training.run(config, smoke_test=True, micro_batch_size=2, max_steps_override=1)
        final_ckpt = Path(config.checkpoint_dir) / f"{config.experiment_name}_final.pt"

        import torch
        ckpt = torch.load(final_ckpt, weights_only=False)
        assert "backbone_state_dict" in ckpt
        assert "gate_module_state_dict" in ckpt
        assert ckpt["gate_module_state_dict"] is not None  # phi_pool has a real gate module
        assert ckpt["global_step"] == 1

    def test_static_condition_has_no_gate_module_in_checkpoint(self):
        config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, batch_size=4)
        trainer = launch_training.run(config, smoke_test=True, micro_batch_size=2, max_steps_override=1)
        final_ckpt = Path(config.checkpoint_dir) / f"{config.experiment_name}_final.pt"

        import torch
        ckpt = torch.load(final_ckpt, weights_only=False)
        assert ckpt["gate_module_state_dict"] is None
