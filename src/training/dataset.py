"""
Real (non-synthetic) ASR dataset + collate functions -- the piece that
turns a validated manifest into actual training batches, for both
backbones, matching exactly the batch dict shape
StagedTrainer.training_step expects (src/training/train_loop.py).

Tokenization is injected as a plain Callable[[str], list[int]] for BOTH
backbones (not tied to HF's exact tokenizer API), specifically so this
module's Dataset/collate LOGIC is testable in this sandbox with a trivial
fake tokenizer, while real training on your machine wires in either a real
WhisperTokenizer (via whisper_tokenizer_adapter, needs HF Hub access this
sandbox doesn't have) or the char-vocab-based encode_text from
src/data/text_vocab.py (built from your real corpus, Step 34).
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.models.contrastive_embedding import sample_crops
from src.models.features import (
    WHISPER_N_MELS,
    dynamic_pad_collate,
    extract_log_mel_whisper,
    load_and_resample,
)

WHISPER_LABEL_PAD_ID = -100  # HF convention: ignored by the cross-entropy loss


def whisper_tokenizer_adapter(hf_tokenizer) -> Callable[[str], list[int]]:
    """Wraps a real transformers WhisperTokenizer into this module's plain
    Callable[[str], list[int]] interface. Not exercised in this sandbox (no
    HF Hub access to load a real tokenizer) -- correctness of THIS specific
    adapter function should be spot-checked on your machine before a full
    training run, e.g.:
        tok = WhisperTokenizer.from_pretrained("openai/whisper-small", language="bengali", task="transcribe")
        f = whisper_tokenizer_adapter(tok)
        assert f("some bengali text") == tok("some bengali text").input_ids
    """
    def encode(text: str) -> list[int]:
        return hf_tokenizer(text).input_ids
    return encode


class ASRDataset(Dataset):
    """One item = one manifest row. Returns raw (unpadded, untokenized-
    into-tensor-batches) per-item data; all padding/batching happens in the
    collate functions below, matching this project's established pattern
    (Section 2.1's dynamic-length collation).
    """

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        *,
        backbone_kind: str,
        tokenizer: Callable[[str], list[int]],
        text_col: str = "subtitle_text",
        split: Optional[str] = None,
        condition_crop_len: int = 100,
    ):
        if backbone_kind not in ("whisper", "ctc"):
            raise ValueError(f"Unknown backbone_kind: {backbone_kind!r}")
        self.df = manifest_df[manifest_df["split"] == split].reset_index(drop=True) if split else manifest_df.reset_index(drop=True)
        self.backbone_kind = backbone_kind
        self.tokenizer = tokenizer
        self.text_col = text_col
        self.condition_crop_len = condition_crop_len

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        waveform = load_and_resample(row["audio_path"])
        text = row[self.text_col]
        if not isinstance(text, str) or not text.strip():
            text = ""  # empty transcript still produces a (degenerate but non-crashing) training example

        label_ids = self.tokenizer(text)

        # phi_ctr's condition_crop is always an 80-mel log-mel crop
        # regardless of backbone (Section 4.3) -- computed here once so
        # both backbones' collate functions can just pass it through unchanged.
        full_log_mel = extract_log_mel_whisper(waveform, n_mels=WHISPER_N_MELS)
        if full_log_mel.shape[-1] >= self.condition_crop_len:
            condition_crop, _ = sample_crops(full_log_mel, crop_len=self.condition_crop_len)
        else:
            # too short for a real crop -- pad with the clip's own last
            # frame repeated, rather than raising and losing the whole
            # training example over one downstream auxiliary input
            pad_amount = self.condition_crop_len - full_log_mel.shape[-1]
            last_frame = full_log_mel[:, -1:].expand(-1, pad_amount)
            condition_crop = torch.cat([full_log_mel, last_frame], dim=-1)

        item = {"label_ids": label_ids, "channel_id": row["channel_id"], "condition_crop": condition_crop}
        if self.backbone_kind == "whisper":
            item["features"] = extract_log_mel_whisper(waveform, n_mels=WHISPER_N_MELS)
        else:
            item["waveform"] = waveform
        return item


def whisper_collate(items: list[dict]) -> dict:
    features_batch = dynamic_pad_collate([it["features"] for it in items], mode="log_mel")
    max_label_len = max(len(it["label_ids"]) for it in items)
    labels = torch.full((len(items), max_label_len), WHISPER_LABEL_PAD_ID, dtype=torch.long)
    for i, it in enumerate(items):
        labels[i, : len(it["label_ids"])] = torch.tensor(it["label_ids"], dtype=torch.long)

    return {
        "input_features": features_batch.features,
        "labels": labels,
        "channel_ids": [it["channel_id"] for it in items],
        "condition_crop": torch.stack([it["condition_crop"] for it in items]),
    }


def ctc_collate(items: list[dict], *, pad_token_id: int = 0) -> dict:
    waveform_batch = dynamic_pad_collate([it["waveform"] for it in items], mode="raw_waveform")

    target_lengths = torch.tensor([len(it["label_ids"]) for it in items], dtype=torch.int64)
    # torch.nn.CTCLoss (via compute_ctc_loss) accepts either a padded (B, L)
    # target tensor or a flat 1-D concatenation; use padded here since
    # CTCBackbone.forward's docstring specifies "(B, L)".
    max_target_len = int(target_lengths.max())
    targets = torch.full((len(items), max_target_len), pad_token_id, dtype=torch.long)
    for i, it in enumerate(items):
        targets[i, : len(it["label_ids"])] = torch.tensor(it["label_ids"], dtype=torch.long)

    return {
        "input_values": waveform_batch.features,
        "input_lengths": waveform_batch.lengths,
        "targets": targets,
        "target_lengths": target_lengths,
        "channel_ids": [it["channel_id"] for it in items],
        "condition_crop": torch.stack([it["condition_crop"] for it in items]),
    }


def get_collate_fn(backbone_kind: str) -> Callable[[list[dict]], dict]:
    return whisper_collate if backbone_kind == "whisper" else ctc_collate
