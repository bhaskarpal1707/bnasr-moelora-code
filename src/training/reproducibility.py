"""
Reproducibility utilities (roadmap Step 30).

Found via direct testing, not by inspection: two StagedTrainer instances
built from the IDENTICAL ExperimentConfig (including the same seed field)
produced DIFFERENT initial LoRA weights, because config.seed was never
actually threaded into torch's RNG anywhere -- it was a field that looked
load-bearing but wasn't connected to anything. This module fixes that, and
states plainly what is and isn't covered.
"""
from __future__ import annotations

import hashlib
import json
import random

import numpy as np
import torch


def set_all_seeds(seed: int) -> None:
    """Seeds every RNG this project's code path actually touches:
    Python's `random` (used by sample_crops' non-generator-injected path
    and any other stdlib randomness), numpy (used by data-fixture
    generation and permutation_test_nmi's default rng construction sites),
    and torch (model init, dropout, DataLoader shuffling when no explicit
    generator is passed).

    Call this ONCE at the start of anything that needs reproducibility --
    StagedTrainer.__init__ calls this automatically now (see the fix in
    train_loop.py); call it again yourself before any additional
    randomness-touching code (e.g. before building synthetic data) if you
    need that to be reproducible too.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def config_hash(config) -> str:
    """Short, stable hash of an ExperimentConfig's full contents (via its
    dataclass field dict, JSON-serialized with sorted keys so field order
    never affects the hash) -- useful for tagging checkpoint/log
    directories uniquely and for verifying two configs are byte-identical
    without a manual field-by-field diff. Takes any dataclass instance
    (imports dataclasses.asdict lazily to avoid a hard dependency on the
    specific ExperimentConfig class living in this module).
    """
    import dataclasses
    as_dict = dataclasses.asdict(config)
    serialized = json.dumps(as_dict, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12]


# ============================================================================
# What this project does and does NOT guarantee about determinism
# (documented here, not just asserted in docs/, so it travels with the code)
# ============================================================================
DETERMINISM_NOTES = """
GUARANTEED (verified in this project's test suite):
  - Two StagedTrainer instances built from configs with the same `seed`
    produce IDENTICAL initial weights (LoRA A/B, gate W_g).
  - src/data/split_dataset.py's assign_splits is deterministic given the
    same (seed, ratios) -- re-running never reshuffles an existing split.
  - src/models/contrastive_embedding.py's sample_crops is deterministic
    when called with an explicit torch.Generator (as
    pretrain_condition_encoder.py's training loop does internally).

NOT GUARANTEED (real limitations, not oversights):
  - Bit-exact reproducibility ACROSS different hardware (CPU vs. GPU,
    different GPU models) is not claimed -- matmul/conv reduction order can
    differ across backends even with identical seeds.
  - torch.use_deterministic_algorithms(True) is NOT enabled by default
    (it can significantly slow down training and isn't necessary for this
    project's evaluation methodology, which relies on distributional
    claims across a K-sweep and multiple seeds, not bit-exact
    reproduction of a single run).
  - DataLoader workers (num_workers > 0) introduce additional
    nondeterminism from worker-process scheduling unless explicitly seeded
    per-worker -- this project's training scripts default to
    num_workers=0 for exactly this reason; raise it only with the
    corresponding worker_init_fn seeding in place.
"""
