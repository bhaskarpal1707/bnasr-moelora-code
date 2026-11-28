import torch
import pandas as pd
import pytest

from src.training.logger import TrainingLogger
from src.training.train_loop_1 import StepResult
from src.evaluation.results_ingestion_1 import (
    aggregate_grid_results,
    build_ha_table,
    build_hb_table,
    parse_experiment_name,
    parse_tensorboard_scalars,
    summarize_run,
)


def _write_fake_run(log_dir, n_steps=5, final_loss=2.0):
    """Writes a REAL TensorBoard log via this project's own TrainingLogger
    -- not a hand-crafted fake event file -- so these tests exercise the
    actual writer/reader round trip.
    """
    with TrainingLogger(log_dir) as logger:
        for step in range(1, n_steps + 1):
            loss = final_loss + (n_steps - step) * 0.5  # decreasing toward final_loss
            result = StepResult(
                loss=loss, asr_loss=loss * 0.9, balance_loss=loss * 0.1, tau=max(0.05, 1.0 - step * 0.1),
                global_step=step, gate_weights=torch.tensor([[0.5, 0.3, 0.2]]),
            )
            logger.log_step(result)


class TestParseTensorboardScalars:
    def test_reads_back_real_logged_values(self, tmp_path):
        log_dir = tmp_path / "run1"
        _write_fake_run(log_dir, n_steps=3, final_loss=1.5)
        scalars = parse_tensorboard_scalars(str(log_dir), tags=["loss/total"])
        assert "loss/total" in scalars
        assert len(scalars["loss/total"]) == 3
        assert scalars["loss/total"][-1][1] == pytest.approx(1.5, abs=1e-4)

    def test_defaults_to_all_available_tags(self, tmp_path):
        log_dir = tmp_path / "run2"
        _write_fake_run(log_dir, n_steps=2)
        scalars = parse_tensorboard_scalars(str(log_dir))
        assert "loss/total" in scalars
        assert "gate/tau" in scalars
        assert "expert_utilization/entropy" in scalars


class TestSummarizeRun:
    def test_summary_contains_final_values(self, tmp_path):
        log_dir = tmp_path / "run3"
        _write_fake_run(log_dir, n_steps=4, final_loss=3.0)
        summary = summarize_run(str(log_dir))
        assert summary["loss/total"] == pytest.approx(3.0, abs=1e-4)
        assert summary["n_logged_steps"] == 4


class TestAggregateGridResults:
    def test_aggregates_multiple_runs_into_one_dataframe(self, tmp_path):
        for name, final_loss in [("whisper_static_K1", 3.0), ("whisper_oracle_K4", 2.0)]:
            _write_fake_run(tmp_path / name, n_steps=3, final_loss=final_loss)

        run_dirs = {
            "whisper_static_K1": str(tmp_path / "whisper_static_K1"),
            "whisper_oracle_K4": str(tmp_path / "whisper_oracle_K4"),
        }
        df = aggregate_grid_results(run_dirs)
        assert len(df) == 2
        assert set(df["experiment_name"]) == {"whisper_static_K1", "whisper_oracle_K4"}

    def test_skips_nonexistent_log_dirs_without_crashing(self, tmp_path):
        _write_fake_run(tmp_path / "real_run", n_steps=2)
        run_dirs = {"real_run": str(tmp_path / "real_run"), "missing_run": str(tmp_path / "does_not_exist")}
        df = aggregate_grid_results(run_dirs)
        assert len(df) == 1
        assert df["experiment_name"].iloc[0] == "real_run"


class TestParseExperimentName:
    def test_extracts_all_fields(self):
        parsed = parse_experiment_name("whisper_oracle_K4_r8_seed42")
        assert parsed == {"backbone": "whisper", "gating_condition": "oracle", "K": 4, "lora_rank": 8, "seed": 42}

    def test_extracts_top_m_when_present(self):
        parsed = parse_experiment_name("ctc_phi_pool_K6_r16_top2_seed7")
        assert parsed["top_m"] == 2
        assert parsed["K"] == 6


class TestBuildHaTable:
    def test_requires_wer_column(self):
        df = pd.DataFrame({"experiment_name": ["whisper_static_K1_r8_seed42"]})
        with pytest.raises(ValueError, match="wer.*missing or entirely NaN"):
            build_ha_table(df)

    def test_computes_improvement_correctly_with_synthetic_wer(self):
        # synthetic WER numbers standing in for real evaluation output --
        # tests the TABLE-BUILDING logic, not real model quality
        df = pd.DataFrame({
            "experiment_na