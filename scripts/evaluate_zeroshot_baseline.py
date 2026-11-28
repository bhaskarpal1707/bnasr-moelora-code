"""
Zero-shot baseline evaluation -- plain pretrained Whisper, NO LoRA adapters,
NO gating, NO fine-tuning of any kind. This is the number that tells us
whether the gated-LoRA-MoE approach actually helps: without it, the
fine-tuned-checkpoint WER/CER from evaluate_checkpoint.py is meaningless on
its own (a 47% WER could be a big improvement over an 85% baseline, or it
could be barely better than doing nothing -- we cannot tell without this).

Deliberately does NOT reuse StagedTrainer: that class always injects LoRA
layers into the backbone (even if you never load fine-tuned weights into
them, freshly-initialized LoRA adapters still perturb the forward pass
slightly vs the true pretrained model, since the injection changes which
modules are wrapped). This script loads WhisperBackbone.from_pretrained()
directly and runs generate() with nothing else touching the model, so the
number is a clean apples-to-apples "off the shelf" baseline.

Usage:
    python3 scripts/evaluate_zeroshot_baseline.py \
        --manifest data/manifest_final.csv \
        --model-name openai/whisper-medium \
        --output-csv results/eval/whisper_medium_zeroshot_predictions.csv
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
from src.models.whisper_backbone import WhisperBackbone
from src.training.dataset import ASRDataset, whisper_collate, whisper_tokenizer_adapter


def run(
    manifest_path: str,
    output_csv: str,
    *,
    model_name: str = "openai/whisper-medium",
    batch_size: int = 8,
    max_new_tokens: int = 128,
) -> pd.DataFrame:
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
            "manifest (e.g. manifest_final.csv)."
        )
    print(f"Evaluating zero-shot {model_name} on {len(test_df)} gold-verified test clips.")

    backbone = WhisperBackbone.from_pretrained(model_name)
    backbone.model.to(device)
    backbone.model.eval()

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
        input_features = batch["input_features"].to(device)
        with torch.no_grad():
            generated_ids = backbone.model.generate(input_features, max_new_tokens=max_new_tokens)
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
    print(f"\n=== ZERO-SHOT {model_name} -- WER/CER by NISQA tertile ===")
    print(result.to_string(index=False))

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(output_csv, index=False)
    print(f"\nSaved per-clip predictions to {output_csv}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--model-name", default="openai/whisper-medium")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    run(
        args.manifest,
        args.output_csv,
        model_name=args.model_name,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
