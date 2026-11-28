import random

import numpy as np
import torch
import pytest

from src.training.config import ExperimentConfig
from src.training.reproducibility import config_hash, set_all_seeds
from src.training.train_loop_1 import StagedTrainer
from src.models.whisper_backbone import WhisperBackbone, tiny_whisper_config_for_testing


def _whisper_factory():
    return WhisperBackbone.from_config(tiny_whisper_config_for_testing())


class TestSetAllSeeds:
    def test_seeds_python_random(self):
        set_all_seeds(123)
        a = random.random()
        set_all_seeds(123)
        b = random.random()
        assert a == b

    def test_seeds_numpy(self):
        set_all_seeds(123)
        a = np.random.rand()
        set_all_seeds(123)
        b = np.random.rand()
        assert a == b

    def test_seeds_torch(self):
        set_all_seeds(123)
        a = torch.rand(3)
        set_all_seeds(123)
        b = torch.rand(3)
        assert torch.equal(a, b)

    def test_different_seeds_give_different_values(self):
        set_all_seeds(1)
        a = torch.rand(5)
        set_all_seeds(2)
        b = torch.rand(5)
        assert not torch.equal(a, b)


class TestStagedTrainerReproducibility:
    """The actual bug this step found and fixed: config.seed existed as a
    field but was never connected to anything, so two trainers built from
    the identical config produced different initial weights.
    """

    def test_same_seed_gives_identical_initial_weights(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, seed=42)
        t1 = StagedTrainer(exp_config, _whisper_factory)
        t2 = StagedTrainer(exp_config, _whisper_factory)
        assert torch.equal(t1.gated_layers[0].A, t2.gated_layers[0].A)
        assert torch.equal(t1.gated_layers[0].B, t2.gated_layers[0].B)

    def test_different_seeds_give_different_initial_weights(self):
        cfg_a = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, seed=1)
        cfg_b = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, seed=2)
        t1 = StagedTrainer(cfg_a, _whisper_factory)
        t2 = StagedTrainer(cfg_b, _whisper_factory)
        assert not torch.equal(t1.gated_layers[0].A, t2.gated_layers[0].A)

    def test_same_seed_gives_identical_gate_module_weights(self):
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="phi_pool", K=3, seed=7)
        t1 = StagedTrainer(exp_config, _whisper_factory)
        t2 = StagedTrainer(exp_config, _whisper_factory)
        assert torch.equal(t1.gate_module.W_g.weight, t2.gate_module.W_g.weight)

    def test_same_seed_gives_identical_first_training_step_loss(self):
        # the strongest end-to-end version of this guarantee: not just
        # matching initial weights, but matching behavior through an
        # actual training step, given the same (seeded) random batch too.
        exp_config = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, seed=11, learning_rate=1e-2)

        def run_one_step():
            set_all_seeds(exp_config.seed)  # also seeds the batch construction below
            trainer = StagedTrainer(exp_config, _whisper_factory)
            wc = trainer.backbone.model.config
            batch = {
                "input_features": torch.randn(2, wc.num_mel_bins, 40),
                "labels": torch.randint(3, wc.vocab_size, (2, 6)),
            }
            return trainer.training_step(batch).loss

        loss_a = run_one_step()
        loss_b = run_one_step()
        assert loss_a == loss_b


class TestConfigHash:
    def test_identical_configs_give_identical_hash(self):
        cfg_a = ExperimentConfig(backbone="whisper", gating_condition="oracle", K=4, seed=1)
        cfg_b = ExperimentConfig(backbone="whisper", gating_condition="oracle", K=4, seed=1)
        assert config_hash(cfg_a) == config_hash(cfg_b)

    def test_different_configs_give_different_hash(self):
        cfg_a = ExperimentConfig(backbone="whisper", gating_condition="oracle", K=4, seed=1)
        cfg_b = ExperimentConfig(backbone="whisper", gating_condition="oracle", K=4, seed=2)
        assert config_hash(cfg_a) != config_hash(cfg_b)

    def test_hash_changes_for_fields_not_reflected_in_experiment_name(self):
        # experiment_name doesn't encode learning_rate -- config_hash must
        # still catch a change there, or two genuinely different configs
        # could silently share a checkpoint directory name.
        # NOTE: this test originally used lambda_balance as the example
        # field, but lambda_balance was deliberately ADDED to
        # experiment_name later in this same project (Step 39, to fix a
        # real ablation-config collision bug -- see
        # generate_lambda_balance_ablation's docstring/tests). Switched to
        # learning_rate, which genuinely remains unreflected in the name.
        cfg_a = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, learning_rate=1e-4)
        cfg_b = ExperimentConfig(backbone="whisper", gating_condition="static", K=1, learning_rate=5e-3)
        assert cfg_a.experiment_name == cfg_b.experiment_name  # name alone would miss this
        assert cfg_a.config_hash != cfg_b.config_hash  # hash catches it

    def test_hash_is_a_short_stable_string(self):
        cfg = ExperimentConfig(backbone="ctc", gating_condition="phi_ctr", K=6)
        h = cfg.config_hash
        assert isinstance(h, str)
        assert len(h) == 12
        assert h == cfg.config_hash  # calling the property twice gives the same value
