import torch
import pytest

from src.training.logger import TrainingLogger
from src.training.train_loop_1 import StepResult


def _read_scalar_events(log_dir, tag):
    """Reads back actual logged scalar values from the TensorBoard event
    file, so these tests verify real content, not just "a file exists".
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(log_dir))
    ea.Reload()
    return [(e.step, e.value) for e in ea.Scalars(tag)]


class TestTrainingLoggerBasics:
    def test_log_step_writes_readable_scalars(self, tmp_path):
        logger = TrainingLogger(tmp_path / "run1")
        result = StepResult(
            loss=1.5, asr_loss=1.4, balance_loss=0.1, tau=0.8, global_step=1,
            gate_weights=torch.tensor([[0.5, 0.3, 0.2]]),
        )
        logger.log_step(result)
        logger.close()

        total = _read_scalar_events(tmp_path / "run1", "loss/total")
        assert len(total) == 1
        assert abs(total[0][1] - 1.5) < 1e-5
        assert total[0][0] == 1

        asr = _read_scalar_events(tmp_path / "run1", "loss/asr")
        assert abs(asr[0][1] - 1.4) < 1e-5

        tau = _read_scalar_events(tmp_path / "run1", "gate/tau")
        assert abs(tau[0][1] - 0.8) < 1e-5

    def test_tau_not_logged_when_none(self, tmp_path):
        logger = TrainingLogger(tmp_path / "run2")
        result = StepResult(
            loss=1.0, asr_loss=1.0, balance_loss=0.0, tau=None, global_step=1,
            gate_weights=torch.ones(1, 1),
        )
        logger.log_step(result)
        logger.close()
        with pytest.raises(KeyError):
            _read_scalar_events(tmp_path / "run2", "gate/tau")

    def test_context_manager_closes_writer(self, tmp_path):
        with TrainingLogger(tmp_path / "run3") as logger:
            result = StepResult(
                loss=1.0, asr_loss=1.0, balance_loss=0.0, tau=None, global_step=1,
                gate_weights=torch.ones(2, 2) * 0.5,
            )
            logger.log_step(result)
        # if close() worked, the event file should be readable and complete
        events = _read_scalar_events(tmp_path / "run3", "loss/total")
        assert len(events) == 1


class TestExpertUtilizationLogging:
    def test_logs_one_scalar_series_per_expert(self, tmp_path):
        logger = TrainingLogger(tmp_path / "run4")
        gate_weights = torch.tensor([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1]])  # K=3
        logger.log_expert_utilization(gate_weights, step=5)
        logger.close()

        p0 = _read_scalar_events(tmp_path / "run4", "expert_utilization/P_0")
        p1 = _read_scalar_events(tmp_path / "run4", "expert_utilization/P_1")
        p2 = _read_scalar_events(tmp_path / "run4", "expert_utilization/P_2")

        expected_mean = gate_weights.mean(dim=0)
        assert abs(p0[0][1] - expected_mean[0].item()) < 1e-5
        assert abs(p1[0][1] - expected_mean[1].item()) < 1e-5
        assert abs(p2[0][1] - expected_mean[2].item()) < 1e-5

    def test_collapsed_routing_gives_low_entropy(self, tmp_path):
        logger = TrainingLogger(tmp_path / "run5")
        collapsed = torch.zeros(4, 4)
        collapsed[:, 0] = 1.0  # every sample routes entirely to expert 0
        logger.log_expert_utilization(collapsed, step=1)
        logger.close()

        entropy = _read_scalar_events(tmp_path / "run5", "expert_utilization/entropy")
        assert abs(entropy[0][1]) < 1e-4  # entropy of a one-hot distribution is exactly 0

    def test_uniform_routing_gives_max_normalized_entropy(self, tmp_path):
        logger = TrainingLogger(tmp_path / "run6")
        K = 4
        uniform = torch.full((5, K), 1.0 / K)
        logger.log_expert_utilization(uniform, step=1)
        logger.close()

        entropy_norm = _read_scalar_events(tmp_path / "run6", "expert_utilization/entropy_normalized")
        assert abs(entropy_norm[0][1] - 1.0) < 1e-4  # uniform distribution has maximum possible entropy, normalized to 1.0

    def test_entropy_correctly_orders_partial_collapse_between_uniform_and_full_collapse(self, tmp_path):
        logger = TrainingLogger(tmp_path / "run7")
        K = 4
        uniform = torch.full((5, K), 1.0 / K)
        collapsed = torch.zeros(5, K)
        collapsed[:, 0] = 1.0
        partial = torch.tensor([[0.7, 0.1, 0.1, 0.1]] * 5)

        logger.log_expert_utilization(uniform, step=1)
        logger.log_expert_utilization(partial, step=2)
        logger.log_expert_utilization(collapsed, step=3)
        logger.close()

        entropies = _read_scalar_events(tmp_path / "run7", "expert_utilization/entropy_normalized")
        by_step = {s: v for s, v in entropies}
        assert by_step[3] < by_step[2] < by_step[1]  # collapsed < partial < uniform
