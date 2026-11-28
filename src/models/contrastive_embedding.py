"""
phi^ctr -- Section 4.3's contrastively-learned acoustic-condition embedding.

Three pieces:
  1. sample_crops: draws two temporal sub-segments from the SAME clip as a
     positive pair (the key design choice, discussed at length in the
     project's design notes: this is what isolates "acoustic condition"
     from "content" -- same recording/background across crops, different
     local phonetic content).
  2. ConditionEncoder (psi_gamma): a small conv stack + pooling + projection,
     turning a crop into a fixed-dim embedding.
  3. info_nce_loss: the exact contrastive objective from Section 4.3,
        L_cond = -1/N_b * sum_i log[ exp(sim(z_i^1,z_i^2)/tau) /
                                      sum_j exp(sim(z_i^1,z_j^2)/tau) ]
"""
from __future__ import annotations

import random
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_crops(
    x: torch.Tensor,           # (d, T) feature tensor for ONE clip (e.g. one item's log-mel, not a batch)
    *,
    crop_len: int,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw two temporal crops of length crop_len from the same clip x, at
    independently random start positions (may overlap -- overlap is fine
    and expected, this is not meant to guarantee disjoint crops). Raises if
    the clip is shorter than crop_len, rather than silently padding --
    silent padding here would let near-empty crops become positive-pair
    training signal, which is a worse failure mode than an explicit error
    the caller has to handle (e.g. by filtering short clips upstream).
    """
    T = x.shape[-1]
    if T < crop_len:
        raise ValueError(f"Clip length {T} is shorter than crop_len {crop_len} -- filter short clips upstream, don't silently pad here")

    max_start = T - crop_len
    if generator is not None:
        start1 = torch.randint(0, max_start + 1, (1,), generator=generator).item()
        start2 = torch.randint(0, max_start + 1, (1,), generator=generator).item()
    else:
        start1 = random.randint(0, max_start)
        start2 = random.randint(0, max_start)

    crop1 = x[..., start1:start1 + crop_len]
    crop2 = x[..., start2:start2 + crop_len]
    return crop1, crop2


def batch_sample_crops(
    batch: torch.Tensor,         # (B, d, T) -- a batch of EQUAL-length clips (crop before dynamic padding, not after)
    *,
    crop_len: int,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized convenience wrapper: independently crops each item in the
    batch. NOTE: intended to run on UNPADDED per-clip features (crop before
    Section 2.1's dynamic-length collation, not after) -- cropping a
    zero-padded region would silently produce a degenerate near-silent
    "positive pair" for short clips in a padded batch, defeating the whole
    point of the contrastive objective.
    """
    crops1, crops2 = [], []
    for i in range(batch.shape[0]):
        c1, c2 = sample_crops(batch[i], crop_len=crop_len, generator=generator)
        crops1.append(c1)
        crops2.append(c2)
    return torch.stack(crops1), torch.stack(crops2)


class ConditionEncoder(nn.Module):
    """psi_gamma: small conv1d stack -> mask-free mean+std pooling -> linear
    projection to embedding_dim. Deliberately small (this is a pretext-task
    encoder trained via Stage 0 contrastive pretraining, Section 4.6 --
    not meant to have anywhere near the capacity of the ASR backbone).
    """

    def __init__(self, in_channels: int, embedding_dim: int = 64, hidden_channels: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=5, padding=2, stride=2),
            nn.ReLU(),
        )
        self.proj = nn.Linear(hidden_channels * 2, embedding_dim)  # *2 for mean+std pooling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, d, T) crop -> (B, embedding_dim)."""
        h = self.conv(x)  # (B, hidden_channels, T')
        mean = h.mean(dim=-1)
        std = h.std(dim=-1)
        pooled = torch.cat([mean, std], dim=-1)  # (B, 2*hidden_channels)
        return self.proj(pooled)


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, *, temperature: float = 0.1) -> torch.Tensor:
    """Section 4.3's L_cond. z1, z2: (N_b, embedding_dim), where (z1[i], z2[i])
    is a positive pair (same clip, different crop) and all other (i, j!=i)
    combinations are treated as negatives.
    """
    if z1.shape != z2.shape:
        raise ValueError(f"z1 and z2 must have the same shape, got {z1.shape} vs {z2.shape}")
    N = z1.shape[0]
    if N < 2:
        raise ValueError(f"info_nce_loss needs at least 2 items in the batch to have any negatives, got {N}")

    z1n = F.normalize(z1, dim=-1)
    z2n = F.normalize(z2, dim=-1)
    sim = z1n @ z2n.T / temperature  # (N, N); sim[i, j] = sim(z1_i, z2_j)
    targets = torch.arange(N, device=z1.device)
    return F.cross_entropy(sim, targets)
