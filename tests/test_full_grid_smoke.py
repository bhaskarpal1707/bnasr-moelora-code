"""
Full-grid smoke test (roadmap Step 28): every one of the 8 backbone x
gating-condition variants (Section 4.7) must run forward+backward+optimizer
step without error on synthetic data. This is a CORRECTNESS check, not a
results run -- tiny configs, random data, a handful of steps. Its entire
job is to catch wiring bugs that only manifest when a specific
backbone/condition COMBINATION is actually exercised, which is exactly how
the CTC + phi_pool bugs (config.d_model vs. hidden_size; the hardcoded
Whisper-signature probe forward call) were found -- neither bug was visible
from the Whisper-only tests in Steps 22-25.
"""
import pandas as pd
import pytest
import torch

from src.training.config import ExperimentConfig, generate_grid
from src.training.train_loop_1 import StagedTrainer
from src.models.whisper_backbone import WhisperBackbone, tiny_whisper_config_for_testing
from src.models.ctc_backbone import CTCBackbone, tiny_conformer_config_for_testing


def _whisper_factory():
    return WhisperBackbone.from_config(tiny_whisper_config_for_testing())


def _ctc_factory():
    return CTCBackbone.from_config(tiny_conformer_config_for_testing())


FACTORIES = {"whisper": _whisper_factory, "ctc": _ctc_factory}


def _make_batch(backbone_kind: str, config, batch_size=2, channel_ids=None):
    batch = {}
    if backbone_kind == "whisper":
        batch["input_features"] = torch.randn(batch_size, config.num_mel_bins, 40)
        batch["labels"] = torch.randint(3, config.vocab_size, (batch_size, 6))
    elif backbone_kind == "ctc":
        raw_len = 2000
        batch["input_values"] = torch.randn(batch_size, raw_len)
        batch["input_lengths"] = torch.full((batch_size,), raw_len, dtype=torch.int64)
        batch["targets"] = torch.randint(1, config.vocab_size, (batch_size, 4))
        batch["target_lengths"] = torch.full((batch_size,), 4, dtype=torch.int64)
    else:
        raise ValueError(backbone_kind)

    if channel_ids is not None:
        batch["channel_ids"] = channel_ids
    batch["condition_crop"] = torch.randn(batch_size, 80, 30)  # phi_ctr always uses 80-mel crops regardless of backbone
    return batch


GRID = generate_grid(K=3)  # small K for CPU speed; see docs/compute_budget.md for the real K default


@pytest.mark.parametrize("config", GRID, ids=[c.experiment_name for c in GRID])
def test_full_grid_variant_runs_end_to_end(config: ExperimentConfig):
    factory = FACTORIES[config.backbone]
    backbone_config = tiny_whisper_config_for_testing() if config.backbone == "whisper" else tiny_conformer_config_for_testing()

    oracle_channels = None
    if config.gating_condition == "oracle":
        oracle_channels = ["chanA"] * 6 + ["chanB"] * 3 + ["chanC"] * 1

    trainer = StagedTrainer(config, factory, oracle_train_channel_ids=oracle_channels)

    channel_ids_for_batch = ["chanA", "chanB"] if config.gating_condition == "oracle" else None

    for _ in range(2):
        batch = _make_batch(config.backbone, backbone_config, batch_size=2, channel_ids=channel_ids_for_batch)
        result = trainer.training_step(batch)
        assert torch.isfinite(torch.tensor(result.loss)), f"{config.experiment_name}: non-finite loss"
        assert result.gate_weights.shape == (2, config.K), f"{config.experiment_name}: unexpected gate_weights shape"


def test_grid_has_exactly_8_variants():
    assert len(GRID) == 8


def test_grid_covers_both_backbones_and_all_four_conditions():
    backbones = {c.backbone for c in GRID}
    conditions = {c.gating_condition for c in GRID}
    assert backbones == {"whisper", "ctc"}
    assert conditions == {"static", "oracle", "phi_pool", "phi_ctr"}
