"""
Audio feature extraction utilities (Section 4.2 of the paper).

IMPORTANT DESIGN NOTE, worth stating plainly rather than glossing over:
Whisper and the CTC backbone do NOT consume the same feature representation.
- Whisper's encoder expects 80-channel log-mel spectrograms (this module's
  extract_log_mel_whisper).
- Wav2Vec2-family / Conformer-CTC models (Section 4.2's CTC backbone; see
  src/models/ctc_backbone.py for why Wav2Vec2ConformerForCTC is used as a
  stand-in for AI4Bharat's IndicConformer) consume RAW WAVEFORM directly --
  they have their own learned convolutional feature encoder as the first
  network stage, not a fixed log-mel front-end.

So "shared feature extraction" in the roadmap means shared *utilities*
(resampling, dynamic-length padding/collation -- docs/compute_budget.md
Section 2.1's decision) applied before backbone-specific final tensors are
produced, not one identical tensor feeding both backbones.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

import torch
import torchaudio

WHISPER_SAMPLE_RATE = 16000
WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160
WHISPER_N_MELS = 80  # 80 for tiny/base/small/medium; large-v3 uses 128 -- pass n_mels explicitly if targeting large-v3


def load_and_resample(path: str, target_sr: int = WHISPER_SAMPLE_RATE) -> torch.Tensor:
    """Load an audio file and resample/downmix to a single-channel waveform
    at target_sr. Shared by both backbones -- this is the one piece of
    "feature extraction" that's genuinely identical for both.
    """
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)  # downmix multi-channel to mono
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    return waveform.squeeze(0)  # (n_samples,)


def extract_log_mel_whisper(
    waveform: torch.Tensor,
    *,
    sample_rate: int = WHISPER_SAMPLE_RATE,
    n_mels: int = WHISPER_N_MELS,
    n_fft: int = WHISPER_N_FFT,
    hop_length: int = WHISPER_HOP_LENGTH,
) -> torch.Tensor:
    """Log-mel spectrogram matching Whisper's expected input format:
    (n_mels, n_frames), log-compressed and clamp-normalized the way
    Whisper's own feature extractor does (clip to [max-8, max], rescale to
    roughly [-1, 1] after subtracting max and dividing by 4 -- see the
    original Whisper preprocessing; replicated here rather than depended on,
    so this module has no hard transformers dependency for this function).
    """
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
    )
    mel = mel_transform(waveform)  # (n_mels, n_frames)
    log_mel = torch.log10(torch.clamp(mel, min=1e-10))
    log_mel = torch.maximum(log_mel, log_mel.max() - 8.0)
    log_mel = (log_mel + 4.0) / 4.0
    return log_mel


@dataclasses.dataclass
class Batch:
    """Generic padded-batch container. `lengths` records the TRUE
    (pre-padding) length of each item along the padded dimension --
    required for both correct CTC loss computation (Section 4.2) and
    mask-aware pooling (phi^pool, Section 4.3) later; never discard this.
    """
    features: torch.Tensor       # (B, ..., T_max) or (B, T_max, ...) depending on collate mode
    lengths: torch.Tensor        # (B,) int64, true lengths before padding
    attention_mask: torch.Tensor  # (B, T_max) bool, True where real (non-pad) content


def dynamic_pad_collate(
    items: list[torch.Tensor],
    *,
    mode: str = "log_mel",
    pad_value: float = 0.0,
) -> Batch:
    """Pad a list of variable-length tensors to the LONGEST item in this
    batch (not to Whisper's native 30s/3000-frame window) -- this is the
    §2.1 decision from docs/compute_budget.md, implemented for real here.
    Confirmed in that doc's Step-6 sweep to be roughly 3-4x cheaper in
    activation memory than fixed-30s padding at our ~8.5s average clip
    length.

    mode="log_mel": each item is (n_mels, T_i); pads along the last (time)
      dimension, output features shape (B, n_mels, T_max).
    mode="raw_waveform": each item is (T_i,) (1-D waveform); pads to
      (B, T_max).
    """
    if not items:
        raise ValueError("dynamic_pad_collate got an empty batch")

    lengths = torch.tensor([item.shape[-1] for item in items], dtype=torch.int64)
    t_max = int(lengths.max())

    if mode == "log_mel":
        n_mels = items[0].shape[0]
        for item in items:
            if item.shape[0] != n_mels:
                raise ValueError(f"Inconsistent n_mels across batch items: {item.shape[0]} vs {n_mels}")
        padded = torch.full((len(items), n_mels, t_max), pad_value, dtype=items[0].dtype)
        for i, item in enumerate(items):
            padded[i, :, : item.shape[-1]] = item
    elif mode == "raw_waveform":
        padded = torch.full((len(items), t_max), pad_value, dtype=items[0].dtype)
        for i, item in enumerate(items):
            padded[i, : item.shape[-1]] = item
    else:
        raise ValueError(f"Unknown mode: {mode!r} (expected 'log_mel' or 'raw_waveform')")

    attention_mask = torch.arange(t_max).unsqueeze(0) < lengths.unsqueeze(1)  # (B, T_max) bool

    return Batch(features=padded, lengths=lengths, attention_mask=attention_mask)
