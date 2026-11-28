"""
Evaluation script for CTC-backbone checkpoints -- a genuinely different code
path from evaluate_checkpoint.py (Whisper), not just a different backbone
class swapped into the same generate() call:

  - Whisper decodes autoregressively via model.generate().
  - CTC does ONE forward pass producing per-frame logits, then a GREEDY CTC
    DECODE: argmax each frame -> collapse consecutive repeated symbols ->
    drop the blank symbol -> map remaining ids back to characters. This is
    the standard CTC decoding algorithm (Graves et al. 2006), matching
    src/models/ctc_backbone.py's blank=0 / pad_token_id convention and
    src/data/text_vocab.py's decode_ids (which only drops blanks -- the
    repeat-collapse step happens here, since decode_ids doesn't do it).
  - The character vocabulary is corpus-specific (there is no pretrained CTC
    tokenizer the way Whisper has one), so this script LOADS the exact vocab
    JSON that training saved (results/.../{experiment_name}_vocab.json) --
    it does not rebuild the vocab, since a rebuilt vocab could silently
    diverge from the one the checkpoint's output layer was actually trained
    against (same character set, different insertion order would mean the
    same id maps to a different character).

Usage:
    python3 scripts/evaluate_checkpoint_ctc.py \
        --config configs/grid/ctc_static_K1_r8_seed42.yaml \
        --checkpoint results/structured_checkpoints/ctc_static_K1_r8_seed42/bs8_mbs1/ctc_static_K1_r8_seed42_final.pt \
        --vocab results/structured_checkpoints/ctc_static_K1_r8_seed42/bs8_mbs1/ctc_static_K1_r8_seed42_vocab.json \
        --manifest data/manifest_final.csv \
        --output-csv results/eval/ctc_static_K1_r8_seed42_final_predictions.csv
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
from transformers import Wav2Vec2ConformerConfig

from src.data.schema import load_manifest
from src.data.text_vocab import decode_ids, encode_text, load_vocab
from src.evaluation.metrics import assign_nisqa_tertiles, stratified_evaluation
from src.models.ctc_backbone import CTCBackbone
from src.models.gated_lora_moe import set_all_gates
from src.training.config import ExperimentConfig
from src.training.dataset import ASRDataset, ctc_collate
from src.training.train_loop import StagedTrainer


def greedy_ctc_decode(log_probs_row: torch.Tensor, length: int, vocab: dict) -> str:
    """log_probs_row: (T, V) for ONE sample (already sliced to its real,
    non-padded length). Standard greedy CTC decode: argmax per frame,
    collapse consecutive repeats, then drop blanks and map to characters
    via decode_ids (which only handles the blank-dropping half).
    """
    ids = log_probs_row[:length].argmax(dim=-1).tolist()

    collapsed = []
    prev = None
    for i in ids:
        if i != prev:
            collapsed.append(i)
        prev = i

    return decode_ids(collapsed, vocab)


def run(
    config_path: str,
    checkpoint_path: str,
    vocab_path: str,
    manifest_path: str,
    output_csv: str,
    *,
    batch_size: int = 8,
) -> pd.DataFrame:
    config = ExperimentConfig.from_yaml(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    vocab = load_vocab(vocab_path)
    print(f"Loaded vocab: {len(vocab)} symbols (from {vocab_path})")

    manifest = load_manifest(manifest_path)
    test_df = manifest[
        (manifest["split"] == "test") & (manifest["gold_transcript"].notna())
    ].reset_index(drop=True)
    if len(test_df) == 0:
        raise ValueError(
            "No gold-verified test clips found (split=='test' AND gold_transcript not null)."
        )
    print(f"Evaluating on {len(test_df)} gold-verified test clips.")

    conformer_config = Wav2Vec2ConformerConfig(vocab_size=len(vocab), pad_token_id=vocab["<blank>"])

    def backbone_factory():
        return CTCBackbone.from_config(conformer_config)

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

    tokenizer_fn = lambda text: encode_text(text, vocab)

    test_ds = ASRDataset(
        test_df, backbone_kind="ctc", tokenizer=tokenizer_fn, text_col="gold_transcript"
    )
    collate_fn = lambda items: ctc_collate(items, pad_token_id=vocab["<blank>"])
    loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, drop_last=False, collate_fn=collate_fn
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

            outputs = trainer.backbone.model(input_values=batch["input_values"])
            log_probs = torch.log_softmax(outputs.logits, dim=-1)  # (B, T', V)
            output_lengths = trainer.backbone._output_length_from_input_length(batch["input_lengths"])

        for row, length in zip(log_probs, output_lengths):
            hypotheses.append(greedy_ctc_decode(row, int(length), vocab))

        n_done += log_probs.shape[0]
        print(f"  [{n_done}/{len(test_df)}] decoded")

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
    print(f"Saved per-clip predictions (CSV):  {output_csv}")

    output_xlsx = str(Path(output_csv).with_suffix(".xlsx"))
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        test_df.to_excel(writer, sheet_name="predictions", index=False)
        result.to_excel(writer, sheet_name="wer_cer_by_tertile", index=False)
    print(f"Saved per-clip predictions (Excel): {output_xlsx}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab", required=True, help="Path to the {experiment_name}_vocab.json saved during training")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    run(
        args.config, args.checkpoint, args.vocab, args.manifest, args.output_csv,
        batch_size=args.batch_size,
    )
