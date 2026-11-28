import torch
import torch.nn as nn
import pytest

from src.training.config import ExperimentConfig
from src.training.train_loop_1 import StagedTrainer, enable_gradient_checkpointing, get_autocast_context
from src.models.whisper_backbone import WhisperBackbone, tiny_whisper_config_for_testing


def _whisper_factory():
    return WhisperBackbone.from_config(tiny_whisper_config_for_testing())


class TestGetAutocastContext:
    def test_no_precision_leaves_dtype_unchanged(self):
        with get_autocast_context("no"):
            out = nn.Linear(4, 4)(torch.randn(2, 4))
        assert out.dtype == torch.float32

    def test_bf16_actually_casts_computation(self):
        with get_autocast_context("bf16", device="cpu"):
            out = nn.Linear(4, 4)(torch.randn(2, 4))
        assert out.dtype == torch.bfloat16

    def test_unknown_precision_raises(self):
        with pytest.raises(ValueError, match="Unknown mixed_precision"):
            get_autocast_context("int8")


class TestEnableGradientCheckpointing:
    def test_sets_checkpointing_flag_on_model(self):
        backbone = _whisper_factory()
        assert backbone.model.is_gradient_checkpointing is False
        enable_gradient_checkpointing(backbone)
        assert backbone.model.is_gradient_checkpointing is True


class TestGradientCheckpointingWithInjectedLora:
    def test_forward_output_is_numerically_identical_with_and_without_checkpointing(self):
        # gradient checkpointing is a MEMORY optimization via recomputation,
        # not an approximation -- it must not change the forward result at
        # all. Build two backbones with identical weights, enable
        # checkpointing on only one, confirm identical loss.
        torch.manual_seed(0)
        config = tiny_whisper_config_for_testing()
        backbone_a = WhisperBackbone.from_config(config)
        backbone_b = WhisperBackbone.from_config(config)
        backbone_b.model.load_state_dict(backbone_a.model.state_dict())

        enable_gradient_checkpointing(backbone_b)
        backbone_b.model.train()  # gradient checkpointing only activates in train mode
        backbone_a.model.train()

        input_features = torch.randn(2, config.num_mel_bins, 40)
        labels = torch.randint(3, config.vocab_size, (2, 6))

        loss_a = backbone_a(input_features, labels).loss
        loss_b = backbone_b(input_features, labels).loss
        assert torch.allclose(loss_a, loss_b, atol=1e-5), (
            "gradient checkpointing must not change the forward computation's result"
        )

    def test_gradients_still_flow_to_lora_params_through_checkpointing(self):
        # the known gotcha this test guards against: a checkpointed segment
        # where NO tensor requires grad can silently fail to backpropagate.
        #
        # NOTE: checks B's gradient, not A's, and B specifically (not A) --
        # B is zero-initialized (standard LoRA init), so dL/dA is
        # MATHEMATICALLY exactly zero on the very first step regardless of
        # checkpointing (A's gradient is scaled through B, which is all
        # zeros) -- an earlier version of this test checked A after a
        # single step and failed for that reason, not because of a real
        # checkpointing bug. B's gradient depends on A (nonzero, randomly
        # initialized) and u, so it's the correct thing to check after one
        # step; confirmed A also updates once B becomes nonzero (2 steps).
        exp_config = ExperimentConfig(
            backbone="whisper", gating_condition="static", K=1,
            gradient_checkpointing=True, mixed_precision="no", learning_rate=1e-2,
        )
        trainer = StagedTrainer(exp_config, _whisper_factory)
        assert trainer.backbone.model.is_gradient_checkpointing is True

        whisper_config = trainer.backbone.model.config

        def make_batch():
            return {
                "input_features": torch.randn(2, whisper_config.num_mel_bins, 40),
                "labels": torch.randint(3, whisper_config.vocab_size, (2, 6)),
            }

        B_before = trainer.gated_layers[0].B.clone()
        result = trainer.training_step(make_batch())
        assert torch.isfinite(torch.tensor(result.loss))
        assert not torch.allclose(B_before, trainer.gated_layers[0].B), (
            "B must update after step 1 (its gradient is nonzero even though B starts at zero)"
        )

        A_after_step1 = trainer.gated_layers[0].A.clone()
        trainer.training_step(make_batch())
        assert not torch.allclose(A_after_step1, trainer.gated_layers[0].A), (
            "A must update by step 2, once B is no longer exactly zero"
        )

    def test_combined_checkpointing_and_bf16_autocast_end_to_end(self):
        exp_config = ExperimentConfig(
            backbone="whisper", gating_condition="phi_pool", K=3,
            gradient_checkpointing=True, mixed_precision="bf16", learning_rate=1e-2,
        )
        trainer = StagedTrainer(exp_config, _whisper_factory)
        whisper_config = trainer.backbone.model.config

        for _ in range(3):
            batch = {
                "input_features": torch.randn(2, whisper_config.num_mel_bins, 40),
                "labels": torch.randint(3, whisper_config.vocab_size, (2, 6)),
            }
            result = trainer.training_step(batch)
            assert torch.isfinite(torch.tensor(result.loss)), (
                "gradient checkpointing + bf16 autocast combined must still produce a finite loss"
            )
