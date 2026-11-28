"""
Experiment configuration schema (Section 4.7's experimental grid).

One ExperimentConfig fully specifies a single trainable model variant:
which backbone, which gating condition, K, LoRA hyperparameters, gate
annealing schedule, load-balance weight, and training hyperparameters.
generate_grid() builds the full 2x4 grid (backbone x gating condition) at a
given K -- matching the paper's Section 4.7 design decision that K is
shared identically across static/oracle/pool/ctr so the oracle-vs-
unsupervised comparison is capacity-matched, not just the oracle-vs-static
gap.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Literal, Optional

import yaml

Backbone = Literal["whisper", "ctc"]
GatingCondition = Literal["static", "oracle", "phi_pool", "phi_ctr"]


class ConfigValidationError(ValueError):
    pass


@dataclasses.dataclass
class ExperimentConfig:
    # --- identity ---
    backbone: Backbone
    gating_condition: GatingCondition
    seed: int = 42

    # --- gating / LoRA-MoE (Section 4.4) ---
    K: int = 4
    lora_rank: int = 8
    lora_alpha: float = 1.0
    target_layer_indices: Optional[list[int]] = None  # None = every eligible layer

    # --- gate annealing (Section 4.4) ---
    tau0: float = 1.0
    tau_min: float = 0.05
    T_anneal: int = 1000
    anneal_mode: Literal["exp", "linear", "cosine"] = "exp"
    top_m: Optional[int] = None  # None = fully soft throughout; set to sparsify after annealing

    # --- load balancing (Section 4.5) ---
    lambda_balance: float = 0.01

    # --- phi^ctr-specific (Section 4.3), ignored for other gating conditions ---
    phi_ctr_crop_len: int = 100
    phi_ctr_embedding_dim: int = 64
    phi_ctr_pretrain_epochs: int = 5
    phi_ctr_checkpoint_path: Optional[str] = None

    # --- training ---
    learning_rate: float = 1e-4
    batch_size: int = 8
    max_steps: int = 10000
    gradient_checkpointing: bool = True
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"

    # --- data ---
    manifest_path: str = ""
    checkpoint_dir: str = "results/checkpoints"

    def __post_init__(self):
        self._validate()

    def _validate(self) -> None:
        if self.gating_condition == "static":
            if self.K != 1:
                raise ConfigValidationError(
                    f"gating_condition='static' requires K=1 (a single non-gated adapter), got K={self.K}. "
                    "Static is deliberately K=1 so it shares GatedLoRALinear's code path "
                    "(see src/models/gate_conditions.py::static_gate) rather than being a special case."
                )
        else:
            if self.K < 2:
                raise ConfigValidationError(
                    f"gating_condition='{self.gating_condition}' requires K >= 2 "
                    f"(need at least one named bucket/expert plus, for oracle, an 'other' bucket), got K={self.K}"
                )

        if self.top_m is not None and not (1 <= self.top_m <= self.K):
            raise ConfigValidationError(f"top_m={self.top_m} must be in [1, K]=[1, {self.K}]")

        if self.gating_condition == "oracle" and self.top_m is not None:
            raise ConfigValidationError(
                "gating_condition='oracle' uses a fixed one-hot gate (Section 4.7) -- "
                "top_m sparsification is meaningless here (a one-hot vector IS already "
                "maximally sparse) and its presence would suggest a copy-paste config error."
            )

        if self.lora_rank < 1:
            raise ConfigValidationError(f"lora_rank must be >= 1, got {self.lora_rank}")

        if self.backbone not in ("whisper", "ctc"):
            raise ConfigValidationError(f"Unknown backbone: {self.backbone!r}")

        if self.gating_condition not in ("static", "oracle", "phi_pool", "phi_ctr"):
            raise ConfigValidationError(f"Unknown gating_condition: {self.gating_condition!r}")

    @property
    def experiment_name(self) -> str:
        """Consistent naming for checkpoint dirs / logs / result tables --
        computed, never hand-typed, so it can't drift out of sync with the
        actual config values it's supposed to describe.

        NOTE: includes a layer-placement marker when target_layer_indices is
        set. An earlier version omitted this, so all four configs from
        generate_layer_placement_ablation() (Step 39) shared the identical
        experiment_name despite targeting different layers -- caught by
        directly checking `len(set(names))` before assuming it was fine,
        which would have meant later runs silently overwrote earlier ones'
        checkpoints/logs under the same directory.
        """
        parts = [self.backbone, self.gating_condition, f"K{self.K}", f"r{self.lora_rank}"]
        if self.target_layer_indices is not None:
            indices_str = "-".join(map(str, self.target_layer_indices))
            if len(indices_str) > 16:
                import hashlib
                indices_str = "h" + hashlib.sha256(indices_str.encode()).hexdigest()[:6]
            parts.append(f"L{indices_str}")
        if self.top_m is not None:
            parts.append(f"top{self.top_m}")
        default_lambda = self.__dataclass_fields__["lambda_balance"].default
        if self.lambda_balance != default_lambda:
            parts.append(f"lam{self.lambda_balance}")
        parts.append(f"seed{self.seed}")
        return "_".join(parts)

    @property
    def config_hash(self) -> str:
        """Short stable hash of every field's value -- see
        src/training/reproducibility.py::config_hash. Two configs with the
        same experiment_name but a changed hyperparameter NOT reflected in
        the name (e.g. lambda_balance) will still get different hashes,
        catching exactly the kind of silent config drift a name-only
        checkpoint directory scheme would miss.
        """
        from src.training.reproducibility import config_hash
        return config_hash(self)

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(dataclasses.asdict(self), f, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)


def generate_grid(
    *,
    K: int = 4,
    backbones: tuple[Backbone, ...] = ("whisper", "ctc"),
    gating_conditions: tuple[GatingCondition, ...] = ("static", "oracle", "phi_pool", "phi_ctr"),
    **shared_overrides,
) -> list[ExperimentConfig]:
    """Builds the 2x4 grid from Section 4.7: |backbones| x |gating_conditions|
    configs, all sharing K (except 'static', which is always K=1 by
    definition -- see ExperimentConfig._validate). shared_overrides are
    passed through to every config (e.g. seed=123, manifest_path=...).
    """
    configs = []
    for backbone in backbones:
        for condition in gating_conditions:
            effective_K = 1 if condition == "static" else K
            configs.append(ExperimentConfig(backbone=backbone, gating_condition=condition, K=effective_K, **shared_overrides))
    return configs


def generate_k_sweep(
    *,
    k_values: tuple[int, ...] = (2, 3, 4, 6),
    backbones: tuple[Backbone, ...] = ("whisper", "ctc"),
    gating_conditions: tuple[GatingCondition, ...] = ("oracle", "phi_pool", "phi_ctr"),  # static excluded: K is fixed=1, nothing to sweep
    **shared_overrides,
) -> list[ExperimentConfig]:
    """The K in {2,3,4,6} ablation (Part 3's Experiment Plan / roadmap Step
    33). Excludes 'static' by default since K doesn't apply to it.
    """
    configs = []
    for K in k_values:
        configs.extend(generate_grid(K=K, backbones=backbones, gating_conditions=gating_conditions, **shared_overrides))
    return configs


# ============================================================================
# Additional ablations (Part 3's Experiment Plan / roadmap Step 39):
# layer placement, soft-vs-hard routing, lambda sweep. phi-variant ablation
# is already covered by gating_condition in the main grid (phi_pool vs.
# phi_ctr) -- not duplicated here.
# ============================================================================

def generate_layer_placement_ablation(
    *,
    backbone: Backbone = "whisper",
    gating_condition: GatingCondition = "phi_pool",
    K: int = 4,
    placements: dict[str, Optional[list[int]]] = None,
    **shared_overrides,
) -> list[ExperimentConfig]:
    """Where should gated LoRA experts actually be inserted? Section 4.4
    leaves target_layer_indices=None (every eligible layer) as the default
    but flags encoder-only/decoder-only/subset as an open ablation. Layer
    indices below are placeholders assuming a 12-layer encoder (Whisper-
    small's actual depth) -- adjust to match whichever real checkpoint size
    you actually train, this is not backbone-size-aware automatically.
    """
    if placements is None:
        placements = {
            "all_layers": None,
            "encoder_only_early": [0, 1, 2, 3],
            "encoder_only_late": [8, 9, 10, 11],
            "encoder_only_all": list(range(12)),
        }
    configs = []
    for label, layer_indices in placements.items():
        configs.append(ExperimentConfig(
            backbone=backbone, gating_condition=gating_condition, K=K,
            target_layer_indices=layer_indices, **shared_overrides,
        ))
    return configs


def generate_routing_ablation(
    *,
    backbone: Backbone = "whisper",
    gating_condition: GatingCondition = "phi_pool",
    K: int = 4,
    top_m_values: tuple[Optional[int], ...] = (None, 1, 2, 3),
    **shared_overrides,
) -> list[ExperimentConfig]:
    """Soft (top_m=None, every expert always contributes) vs. hard/top-m
    routing (Section 4.4). top_m=None means fully soft throughout training
    -- NOT the same as "no annealing schedule" (tau still anneals per
    ExperimentConfig.tau0/tau_min/T_anneal regardless of top_m).
    """
    return [
        ExperimentConfig(backbone=backbone, gating_condition=gating_condition, K=K, top_m=m, **shared_overrides)
        for m in top_m_values
    ]


def generate_lambda_balance_ablation(
    *,
    backbone: Backbone = "whisper",
    gating_condition: GatingCondition = "phi_pool",
    K: int = 4,
    lambda_values: tuple[float, ...] = (0.0, 0.001, 0.01, 0.1, 1.0),
    **shared_overrides,
) -> list[ExperimentConfig]:
    """Section 4.5's load-balancing weight. lambda=0.0 is a legitimate,
    important arm: does the balance loss actually matter, or does the
    gate stay reasonably balanced anyway under the soft-start/annealing
    schedule alone? Don't skip it just because it looks like a trivial
    "off" setting -- it's the whole point of the ablation.
    """
    return [
        ExperimentConfig(backbone=backbone, gating_condition=gating_condition, K=K, lambda_balance=lam, **shared_overrides)
        for lam in lambda_values
    ]
