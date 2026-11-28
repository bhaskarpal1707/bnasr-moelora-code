import torch
import pytest

from src.training.config import ExperimentConfig
from src.training.train_loop_1 import StagedTrainer
from src.models.whisper_backbone import WhisperBackbone, tiny_whisper_config_for_testing


def _whisper_factory():
    return WhisperBackbone.from_config(tiny_whisper_config_for_testing())


def _batch(config, batch_size=2, n_frames=40, label_len=6):
    return {
        "input_features": torch.randn(batch_size, config.num_mel_bins, n_frames),
        "labels": torch.randint(3, config.vocab_size, (batch_size, label_len)),
    }


class TestForwardAndBackwardDoesNotStepOptimizer:
    def test_global_step_unchanged_by_forward_and_backward_alone(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, learning_rate=1e-2)
        trainer = StagedTrainer(exp_config, _whisper_factory)
        wc = trainer.backbone.model.config

        trainer.zero_grad()
        trainer.forward_and_backward(_batch(wc))
        assert trainer.global_step == 0  # optimizer_step() never called

    def test_weights_unchanged_until_optimizer_step_is_called(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, learning_rate=1e-1)
        trainer = StagedTrainer(exp_config, _whisper_factory)
        wc = trainer.backbone.model.config

        B_before = trainer.gated_layers[0].B.clone()
        trainer.zero_grad()
        trainer.forward_and_backward(_batch(wc))
        # gradients exist now, but weights must NOT have moved yet
        assert torch.equal(B_before, trainer.gated_layers[0].B)

        trainer.optimizer_step()
        assert not torch.equal(B_before, trainer.gated_layers[0].B)
        assert trainer.global_step == 1


class TestGradientsAccumulateAcrossMicroBatches:
    def test_gradient_magnitude_grows_across_accumulation_steps(self):
        # each forward_and_backward call ADDS to .grad (standard autograd
        # accumulation semantics) rather than replacing it -- confirm by
        # checking gradient norm after 1 vs after 3 accumulation calls
        # (with loss_scale=1.0 for both, deliberately, to see raw
        # accumulation rather than the scaled-for-averaging version).
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1)
        trainer = StagedTrainer(exp_config, _whisper_factory)
        wc = trainer.backbone.model.config

        # force B nonzero so A's gradient isn't trivially zero (same
        # reasoning as the Step 24 checkpointing test -- B is zero-init by
        # design, so dL/dA is exactly 0 on a fresh B)
        with torch.no_grad():
            trainer.gated_layers[0].B.copy_(torch.randn_like(trainer.gated_layers[0].B) * 0.1)

        torch.manual_seed(0)
        batch = _batch(wc)

        trainer.zero_grad()
        trainer.forward_and_backward(batch, loss_scale=1.0)
        grad_after_one = trainer.gated_layers[0].A.grad.clone().abs().sum()

        trainer.forward_and_backward(batch, loss_scale=1.0)
        trainer.forward_and_backward(batch, loss_scale=1.0)
        grad_after_three = trainer.gated_layers[0].A.grad.abs().sum()

        # same batch fed 3 times with scale=1.0 should give ~3x the raw
        # accumulated gradient magnitude of feeding it once
        assert grad_after_three > grad_after_one * 2.5  # allow some slack, not exactly 3x due to float accumulation order

    def test_accumulation_cycle_matches_training_step_semantics(self):
        # THE actual claim gradient accumulation exists to support: N
        # forward_and_backward(loss_scale=1/N) calls on IDENTICAL batches,
        # followed by one optimizer_step(), should produce the same
        # parameter update as a single training_step() call on that same
        # batch (since with an identical batch repeated N times, the
        # scaled-and-averaged accumulated gradient equals the single-batch
        # gradient exactly).
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, learning_rate=1e-1)

        trainer_single = StagedTrainer(exp_config, _whisper_factory)
        trainer_accum = StagedTrainer(exp_config, _whisper_factory)
        trainer_accum.backbone.model.load_state_dict(trainer_single.backbone.model.state_dict())
        for la, lb in zip(trainer_single.gated_layers, trainer_accum.gated_layers):
            with torch.no_grad():
                lb.A.copy_(la.A)
                lb.B.copy_(torch.randn_like(la.B) * 0.1)
                la.B.copy_(lb.B)

        wc = trainer_single.backbone.model.config
        batch = _batch(wc)

        trainer_single.training_step(batch)

        N = 4
        trainer_accum.zero_grad()
        for _ in range(N):
            trainer_accum.forward_and_backward(batch, loss_scale=1.0 / N)
        trainer_accum.optimizer_step()

        assert torch.allclose(trainer_single.gated_layers[0].A, trainer_accum.gated_layers[0].A, atol=1e-5)
        assert trainer_accum.global_step == 1  # ONE step per accumulation cycle, not N

    def test_global_step_increments_once_per_cycle_not_once_per_microbatch(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1)
        trainer = StagedTrainer(exp_config, _whisper_factory)
        wc = trainer.backbone.model.config

        for _ in range(2):  # 2 accumulation cycles
            trainer.zero_grad()
            for _ in range(3):  # 3 micro-batches per cycle
                trainer.forward_and_backward(_batch(wc), loss_scale=1 / 3)
            trainer.optimizer_step()

        assert trainer.global_step == 2  # not 6
