"""
Evaluation script -- the piece that was missing from the pipeline so far:
everything built before this computes TRAINING loss via teacher-forcing
(real labels fed in alongside the audio); getting real WER numbers
requires actual autoregressive GENERATION (no labels given), a genuinely
different code path never exercised anywhere else in this project.

Usage:
    python3 scripts/evaluate_checkpoint.py \
        --config configs/grid/whisper_static_K1_r8_seed42.yaml \
        --checkpoint results/checkpoints_4/whisper_static_K1_r8_seed42_final.pt \
        --manifest data/manifest_final.csv \
        --model-name openai/whisper-medium \
        --output-csv results/eval/whisper_static_K1_r8_seed42_predictions.csv

        python3 scripts/evaluate_checkpoint.py \
                --config configs/grid/whisper_phi_pool_K3_r8_seed42_v2.yaml \
                --checkpoint results/structured_checkpoints/whisper_phi_pool_K3_r8_seed42_v2/bs8_mbs1/whisper_phi_pool_K3_r8_lam0.1_seed42_final.pt \
                --manifest data/manifest_final.csv \
                --model-name openai/whisper-medium \
                --output-csv results/eval/whisper_phi_pool_K3_r8_seed42_v2_predictions.csv

Notes:
- --model-name is NOT stored in the checkpoint itself (only
  backbone_state_dict, gate_module_state_dict, config, global_step are), so
  it must match whatever base model was actually used during training. If it
  doesn't match, load_state_dict will fail loudly with a shape mismatch --
  that is a deliberate fail-loud design, not a silent wrong-numbers bug.
- Evaluation only runs on rows where split == "test" AND gold_transcript is
  not null, i.e. the gold-verified held-out set built by annotate_gold.py.
  Rows without a gold_transcript (unverified test clips) are excluded so the
  reported WER/CER is never silently mixed with unverified ASR-derived
  "ground truth".
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.schema import load_manifest
from src.evaluation.metrics import assign_nisqa_tertiles, stratified_evaluation
from src.models.gated_lora_moe import set_all_gates
from src.models.whisper_backbone import WhisperBackbone
from src.training.config import ExperimentConfig
from src.training.dataset import ASRDataset, whisper_collate, whisper_tokenizer_adapter
from src.training.train_loop import StagedTrainer


def run(
    config_path: str,
    checkpoint_path: str,
    manifest_path: str,
    output_csv: str,
    *,
    model_name: str = "openai/whisper-medium",
    batch_size: int = 8,
    max_new_tokens: int = 128,
) -> pd.DataFrame:
    config = ExperimentConfig.from_yaml(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    manifest = load_manifest(manifest_path)
    test_df = manifest[
        (manifest["split"] == "test") & (manifest["gold_transcript"].notna())
    ].reset_index(drop=True)
    if len(test_df) == 0:
        raise ValueError(
            "No gold-verified test clips found (split=='test' AND gold_transcript "
            "not null). Confirm --manifest points at the post-gold-annotation "
            "manifest (e.g. manifest_final.csv), not an earlier pre-annotation one."
        )
    print(f"Evaluating on {len(test_df)} gold-verified test clips.")

    def backbone_factory():
        return WhisperBackbone.from_pretrained(model_name)

    oracle_channels = None
    if config.gating_condition == "oracle":
        oracle_channels = manifest[manifest["split"] == "train"]["channel_id"].tolist()

    trainer = StagedTrainer(
        config, backbone_factory, oracle_train_channel_ids=oracle_channels, device=device
    )

    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    trainer.backbone.model.load_state_dict(ckpt["backbone_state_dict"])
    if trainer.gate_module is not None and ckpt.get("gate_module_state_dict") is not None:
        trainer.gate_module.load_state_dict(ckpt["gate_module_state_dict"])
    print(f"  checkpoint global_step={ckpt.get('global_step')}")
    trainer.backbone.model.eval()

    from transformers import WhisperTokenizer

    hf_tokenizer = WhisperTokenizer.from_pretrained(
        model_name, language="bengali", task="transcribe"
    )
    tokenizer_fn = whisper_tokenizer_adapter(hf_tokenizer)

    test_ds = ASRDataset(
        test_df, backbone_kind="whisper", tokenizer=tokenizer_fn, text_col="gold_transcript"
    )
    loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=whisper_collate
    )

    hypotheses: list[str] = []
    n_done = 0
    for batch in loader:
        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
        }
        with torch.no_grad():
            gate_weights = trainer.compute_gate_weights(batch)
            set_all_gates(trainer.gated_layers, gate_weights)
            generated_ids = trainer.backbone.model.generate(
                batch["input_features"], max_new_tokens=max_new_tokens
            )
        texts = hf_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        hypotheses.extend(texts)
        n_done += len(texts)
        print(f"  [{n_done}/{len(test_df)}] generated")

    test_df = test_df.copy()
    test_df["hypothesis"] = hypotheses
    test_df["nisqa_tertile"] = assign_nisqa_tertiles(test_df)

    result = stratified_evaluation(
        test_df, hyp_col="hypothesis", ref_col="gold_transcript", strata_col="nisqa_tertile"
    )
    print("\n=== WER/CER by NISQA tertile ===")
    print(result.to_string(index=False))

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(output_csv, index=False)
    print(f"\nSaved per-clip predictions to {output_csv}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument(
        "--model-name",
        default="openai/whisper-medium",
        help="MUST match the base checkpoint used during training -- not stored in the checkpoint itself",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    run(
        args.config,
        args.checkpoint,
        args.manifest,
        args.output_csv,
        model_name=args.model_name,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
