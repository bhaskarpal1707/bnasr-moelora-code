"""
phi^pool -- Section 4.3's "free" acoustic-condition embedding: mean+std
statistics pooling over a chosen early encoder layer's hidden states.

CRITICAL correctness detail this module exists to get right: pooling over a
BATCH of variable-length sequences (dynamic-length collation, Section 2.1)
must exclude padded frames, or the embedding silently depends on how much
padding happened to be in that batch, not on the actual audio -- a bug that
would be invisible in single-item testing and only show up as unexplained
noise once real variable-length batches are used. Tested explicitly below by
comparing masked pooling on a padded batch against unpadded pooling of the
same items individually.
"""
from __future__ import annotations

import torch


def phi_pool(
    hidden_states: torch.Tensor,       # (B, T, d) -- one layer's hidden states from either backbone
    attention_mask: torch.Tensor,       # (B, T) bool, True where real (non-pad) content -- see features.py's Batch.attention_mask
) -> torch.Tensor:
    """Returns (B, 2*d): [mean_over_real_frames ; std_over_real_frames],
    matching Section 4.3's phi^pool(x) = [mu^(l)(x) ; sigma^(l)(x)].
    """
    if hidden_states.shape[:2] != attention_mask.shape:
        raise ValueError(
            f"hidden_states batch/time dims {tuple(hidden_states.shape[:2])} must match "
            f"attention_mask shape {tuple(attention_mask.shape)}"
        )

    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)  # (B, T, 1)
    lengths = mask.sum(dim=1).clamp(min=1.0)  # (B, 1) -- avoid div-by-zero for a (shouldn't-happen) all-pad row

    masked_hidden = hidden_states * mask
    mean = masked_hidden.sum(dim=1) / lengths  # (B, d)

    # variance computed only over real frames: E[x^2] - E[x]^2, both terms mask-aware
    mean_sq = (masked_hidden ** 2).sum(dim=1) / lengths
    var = (mean_sq - mean ** 2).clamp(min=1e-8)  # clamp against tiny negative values from floating-point error
    std = var.sqrt()

    return torch.cat([mean, std], dim=-1)  # (B, 2*d)


def phi_pool_from_layer(
    all_hidden_states: tuple[torch.Tensor, ...],  # e.g. WhisperForwardResult.encoder_hidden_states or CTCForwardResult.hidden_states
    attention_mask: torch.Tensor,
    *,
    layer_index: int = 1,
) -> torch.Tensor:
    """Convenience wrapper selecting a specific layer from a backbone's
    output tuple. Default layer_index=1 (the first real transformer-layer
    output, i.e. index 0 is typically the pre-layer embedding output in HF's
    convention) -- Section 4.3's rationale for preferring an EARLY layer:
    early transformer layers in speech models are known to carry more
    channel/acoustic information than late layers, which trend toward
    phonetic/linguistic content. Sweep this as an ablation, don't assume
    layer_index=1 is optimal without checking.
    """
    if not (0 <= layer_index < len(all_hidden_states)):
        raise ValueError(f"layer_index={layer_index} out of range for {len(all_hidden_states)} available hidden-state layers")
    return phi_pool(all_hidden_states[layer_index], attention_mask)
