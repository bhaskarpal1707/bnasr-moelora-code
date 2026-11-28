"""
Materializes the experiment grid (Section 4.7) and K-sweep as actual YAML
files under configs/, so `ls configs/grid/` shows every planned run
explicitly rather than requiring someone to run Python to see what exists.

Run: python configs/generate_grid_configs.py
"""
import argparse
import sys
from pathlib import Path

THIS_DIR = Path(__file__).parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    # running this script directly (`python configs/generate_grid_configs.py`)
    # puts configs/ on sys.path, not the repo root -- `src` lives at the
    # repo root, a sibling of configs/, so it wouldn't be importable
    # without this. Same class of issue as src/data/*.py's script-mode
    # imports; fixed here at the entry point instead since this file has no
    # natural "package-import" caller the way src/data/schema.py does.
    sys.path.insert(0, str(REPO_ROOT))

from src.training.config import (
    generate_grid,
    generate_k_sweep,
    generate_lambda_balance_ablation,
    generate_layer_placement_ablation,
    generate_routing_ablation,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", default="data/manifest_final.csv",
                         help="Should match docs/phase4_data_pipeline.md Step 4's --merge-output path")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    grid_dir = THIS_DIR / "grid"
    sweep_dir = THIS_DIR / "k_sweep"

    grid_configs = generate_grid(K=4, manifest_path=args.manifest_path, seed=args.seed)
    for cfg in grid_configs:
        cfg.to_yaml(grid_dir / f"{cfg.experiment_name}.yaml")
    print(f"Wrote {len(grid_configs)} configs to {grid_dir}/")

    sweep_configs = generate_k_sweep(manifest_path=args.manifest_path, seed=args.seed)
    for cfg in sweep_configs:
        cfg.to_yaml(sweep_dir / f"{cfg.experiment_name}.yaml")
    print(f"Wrote {len(sweep_configs)} configs to {sweep_dir}/")

    # Roadmap Step 39: layer placement / soft-vs-hard routing / lambda-balance
    # ablations. phi-variant ablation is already covered by the main grid
    # (phi_pool vs. phi_ctr), not duplicated here.
    ablation_dir = THIS_DIR / "ablations"
    ablation_configs = (
        generate_layer_placement_ablation(manifest_path=args.manifest_path, seed=args.seed)
        + generate_routing_ablation(manifest_path=args.manifest_path, seed=args.seed)
        + generate_lambda_balance_ablation(manifest_path=args.manifest_path, seed=args.seed)
    )
    for cfg in ablation_configs:
        cfg.to_yaml(ablation_dir / f"{cfg.experiment_name}.yaml")
    print(f"Wrote {len(ablation_configs)} configs to {ablation_dir}/")


if __name__ == "__main__":
    main()
