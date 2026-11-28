"""
Stage 0 pretraining (Section 4.6): trains psi_gamma via the InfoNCE
objective (Section 4.3) BEFORE Stage 1 joint fine-tuning begins. This
script is the actual training loop; src/models/contrastive_embedding.py
holds the reusable model/loss pieces this loop calls.

Deliberately CPU-runnable at small scale for this project's sandbox (no
GPU here) -- see tests/test_pretrain_condition_encoder.py for a real
convergence smoke test on synthetic audio with distinct synthetic "acoustic
conditions" per source, run for real for a handful of epochs and checked to
actually converge, not just execute without crashing.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.models.contrastive_embedding import ConditionEncoder, info_nce_loss, sample_crops
from src.models.features import WHISPER_N_MELS, extract_log_mel_whisper, load_and_resample


class ConditionPretrainDataset(Dataset):
    """Wraps a manifest: __getitem__ returns the FULL (uncropped) log-mel
    feature tensor for one clip. Cropping happens in the collate function,
    not here -- keeps each clip's full context available for crop sampling
    (Section 4.3's design: crops need to be drawn from the whole clip, not
    from an already-truncated view of it).

    Clips shorter than min_len_frames are excluded at construction time
    (not at collate time) so a bad clip fails loudly during dataset setup,
    not nondeterministically inside a DataLoader worker mid-training.
    """

    def __init__(self, manifest: pd.DataFrame, *, min_len_frames: int, n_mels: int = WHISPER_N_MELS):
        self.n_mels = n_mels
        self.min_len_frames = min_len_frames
        self.rows = []
        n_excluded = 0
        for _, row in manifest.iterrows():
            # NOTE: this does one pass of feature extraction just to check
            # length, then discards it -- acceptable for dataset
            # construction (happens once), not efficient enough to repeat
            # inside __getitem__ (which re-extracts, see below). A
            # production version would cache this; left as a documented
            # inefficiency rather than premature optimization here.
            waveform = load_and_resample(row["audio_path"])
            log_mel = extract_log_mel_whisper(waveform, n_mels=n_mels)
            if log_mel.shape[-1] >= min_len_frames:
                self.rows.append(row["audio_path"])
            else:
                n_excluded += 1
        if n_excluded > 0:
            print(f"[ConditionPretrainDataset] excluded {n_excluded}/{len(manifest)} clips shorter than {min_len_frames} frames")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> torch.Tensor:
        waveform = load_and_resample(self.rows[idx])
        return extract_log_mel_whisper(waveform, n_mels=self.n_mels)


def make_crop_collate_fn(crop_len: int, generator: Optional[torch.Generator] = None) -> Callable:
    """generator: if provided, threads a seeded torch.Generator through to
    sample_crops so crop selection during training is actually controlled
    by train_condition_encoder's `seed` argument. Without this, crop
    randomness falls back to sample_crops' use of Python's global `random`
    module, which torch.manual_seed(seed) does NOT control -- a real
    reproducibility gap, not just a test-flakiness annoyance, found via a
    test that passed in isolation but flaked when run after other tests
    perturbed global `random` state. Fixed here, not papered over.
    """
    def collate(batch_items: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        crops1, crops2 = [], []
        for item in batch_items:
            c1, c2 = sample_crops(item, crop_len=crop_len, generator=generator)
            crops1.append(c1)
            crops2.append(c2)
        return torch.stack(crops1), torch.stack(crops2)
    return collate


@dataclasses.dataclass
class PretrainResult:
    encoder: ConditionEncoder
    loss_history: list[float]


def train_condition_encoder(
    manifest_path: str,
    *,
    crop_len: int = 100,
    embedding_dim: int = 64,
    hidden_channels: int = 32,
    n_mels: int = WHISPER_N_MELS,
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 1e-3,
    temperature: float = 0.1,
    device: str = "cpu",
    checkpoint_path: Optional[str] = None,
    log_fn: Callable[[str], None] = print,
    seed: int = 42,
) -> PretrainResult:
    torch.manual_seed(seed)

    manifest = pd.read_csv(manifest_path)
    dataset = ConditionPretrainDataset(manifest, min_len_frames=crop_len, n_mels=n_mels)
    if len(dataset) < 2:
        raise ValueError(
            f"Only {len(dataset)} clip(s) long enough for crop_len={crop_len} -- "
            "info_nce_loss needs at least 2 items per batch to have any negatives"
        )
    effective_batch_size = min(batch_size, len(dataset))
    crop_generator = torch.Generator().manual_seed(seed)  # controls crop-window randomness, see make_crop_collate_fn's docstring
    loader = DataLoader(
        dataset, batch_size=effective_batch_size, shuffle=True, drop_last=True,
        collate_fn=make_crop_collate_fn(crop_len, generator=crop_generator),
        generator=torch.Generator().manual_seed(seed),  # controls shuffling order explicitly, not just via global state
    )
    if len(loader) == 0:
        raise ValueError(
            f"DataLoader produced 0 batches (dataset size {len(dataset)}, batch_size "
            f"{effective_batch_size}, drop_last=True) -- need at least one full batch"
        )

    encoder = ConditionEncoder(in_channels=n_mels, embedding_dim=embedding_dim, hidden_channels=hidden_channels).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)

    loss_history = []
    for epoch in range(epochs):
        epoch_losses = []
        for crops1, crops2 in loader:
            crops1, crops2 = crops1.to(device), crops2.to(device)
            optimizer.zero_grad()
            z1 = encoder(crops1)
            z2 = encoder(crops2)
            loss = info_nce_loss(z1, z2, temperature=temperature)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        mean_epoch_loss = sum(epoch_losses) / len(epoch_losses)
        loss_history.append(mean_epoch_loss)
        log_fn(f"[epoch {epoch+1}/{epochs}] mean InfoNCE loss = {mean_epoch_loss:.4f}")

    if checkpoint_path:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(encoder.state_dict(), checkpoint_path)
        log_fn(f"Saved encoder checkpoint to {checkpoint_path}")

    return PretrainResult(encoder=encoder, loss_history=loss_history)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--crop-len", type=int, default=100)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    train_condition_encoder(
        args.manifest, crop_len=args.crop_len, embedding_dim=args.embedding_dim,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        temperature=args.temperature, device=args.device, checkpoint_path=args.checkpoint,
    )
