"""
Training logger -- wraps TensorBoard, adds per-expert utilization tracking
specifically because Section 4.5's load-balancing loss is a soft pressure,
not a guarantee: an expert can still collapse in practice, and the whole
point of logging P_k (mean gate probability per expert) over training is to
catch that happening DURING a run, not discover it only after the fact from
the final router-diagnostic NMI check (Section 4.9's H_c).

Kept as a separate utility rather than built into StagedTrainer, so the
trainer has no tensorboard dependency and can be used/tested (as it already
is, extensively) without ever touching a filesystem for logs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch.utils.tensorboard import SummaryWriter

from src.training.train_loop_1 import StepResult


class TrainingLogger:
    def __init__(self, log_dir: str | Path, *, flush_every: int = 50):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self.flush_every = flush_every

    def log_step(self, result: StepResult) -> None:
        step = result.global_step
        self.writer.add_scalar("loss/total", result.loss, step)
        self.writer.add_scalar("loss/asr", result.asr_loss, step)
        self.writer.add_scalar("loss/balance", result.balance_loss, step)
        if result.tau is not None:
            self.writer.add_scalar("gate/tau", result.tau, step)

        self.log_expert_utilization(result.gate_weights, step)

        if step % self.flush_every == 0:
            self.writer.flush()

    def log_expert_utilization(self, gate_weights: torch.Tensor, step: int) -> None:
        """Logs P_k (mean soft gate probability per expert, Section 4.5's
        notation) as individual scalars -- one line per expert on the same
        TensorBoard plot, so expert collapse is visually obvious as lines
        diverging toward 0/1 rather than staying near 1/K. Also logs the
        entropy of the mean distribution as a single summary number
        (low entropy = collapse, high entropy = balanced) for at-a-glance
        monitoring without needing to look at K separate lines.
        """
        P = gate_weights.mean(dim=0)  # (K,)
        for k in range(P.shape[0]):
            self.writer.add_scalar(f"expert_utilization/P_{k}", P[k].item(), step)

        entropy = -(P.clamp(min=1e-9) * P.clamp(min=1e-9).log()).sum().item()
        max_entropy = torch.log(torch.tensor(float(P.shape[0]))).item()
        self.writer.add_scalar("expert_utilization/entropy", entropy, step)
        self.writer.add_scalar("expert_utilization/entropy_normalized", entropy / max_entropy if max_entropy > 0 else 0.0, step)

    def close(self) -> None:
        self.writer.close()

    def __enter__(self) -> "TrainingLogger":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
