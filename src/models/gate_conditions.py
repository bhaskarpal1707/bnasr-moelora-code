"""
Gate producers for the "static" and "oracle" conditions of the 2x4
backbone-by-gating grid (Section 4.7). The two learned/unsupervised
conditions (phi^pool, phi^ctr) produce gate tensors via SharedGate directly
(src/models/gated_lora_moe.py); these two do NOT use SharedGate at all --
"static" has no gate in any meaningful sense, and "oracle" is a fixed
lookup, not a learned function of phi(x).

Both producers return a (B, K) tensor in exactly the format
GatedLoRALinear/set_all_gates expect, so all four gating conditions plug
into the identical injected-model forward pass (Step 22's actual point).
"""
from __future__ import annotations

from typing import Dict, Sequence

import torch

from src.data.channel_bucketing import apply_channel_buckets, fit_channel_buckets


def static_gate(batch_size: int, *, device: str = "cpu") -> torch.Tensor:
    """The "static" condition: a single (implicit K=1) adapter, no routing
    at all. Returns (B, 1) of ones -- every "expert" (there is exactly one)
    gets full weight, for every sample. Using K=1 with GatedLoRALinear
    (rather than a special-cased non-gated LoRA layer) means the static
    condition shares the exact same forward/injection code path as the
    other three conditions, which is precisely the point: comparisons
    across the grid (Section 4.7) shouldn't be confounded by different
    layers of implementation on top of different conditions.
    """
    return torch.ones(batch_size, 1, device=device)


def oracle_gate(
    channel_ids: Sequence[str],
    bucket_map: Dict[str, int],
    *,
    K: int,
    device: str = "cpu",
) -> torch.Tensor:
    """The "oracle" condition: one-hot on the TRUE (frequency-bucketed)
    channel identity, g(x) = e_{c^K(x)} (Section 4.7). bucket_map MUST come
    from fit_channel_buckets() run on D_train ONLY -- never refit on
    dev/test, and never refit at K values other than the one this call
    specifies (fit_channel_buckets(train_df, K=K) must have used the same K).
    """
    import pandas as pd
    # apply_channel_buckets expects a DataFrame with a channel_id column;
    # wrap the raw sequence here so callers don't need to construct one
    df = pd.DataFrame({"channel_id": channel_ids})
    bucket_indices = apply_channel_buckets(df, bucket_map, K=K).to_numpy()

    one_hot = torch.zeros(len(channel_ids), K, device=device)
    one_hot[torch.arange(len(channel_ids)), torch.as_tensor(bucket_indices, dtype=torch.long)] = 1.0
    return one_hot


def build_oracle_bucket_map(train_channel_ids: Sequence[str], *, K: int) -> Dict[str, int]:
    """Convenience wrapper: fit_channel_buckets expects a DataFrame; this
    lets callers pass a plain list of training-split channel IDs directly.
    """
    import pandas as pd
    df = pd.DataFrame({"channel_id": train_channel_ids})
    return fit_channel_buckets(df, K=K)
