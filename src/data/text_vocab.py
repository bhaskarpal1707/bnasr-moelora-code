"""
Character-level vocabulary for the CTC backbone (Section 4.2). Unlike
Whisper, which ships a pretrained multilingual BPE tokenizer that already
covers Bengali, the CTC backbone (Wav2Vec2ConformerForCTC / eventual
IndicConformer) has no built-in tokenizer -- CTC models are conventionally
trained with a small, corpus-specific character (or short subword)
vocabulary. Built fresh from D_train's transcripts, never hand-specified,
so it always matches whatever text actually appears in this corpus.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional

BLANK_TOKEN = "<blank>"
UNK_TOKEN = "<unk>"


def build_char_vocab(texts: list[str], *, min_freq: int = 1) -> dict[str, int]:
    """blank=0 (CTC's required blank symbol, id 0 matching
    CTCBackbone/compute_ctc_loss's default blank=0), then every character
    appearing at least min_freq times across `texts`, sorted for
    determinism, then a trailing <unk> for anything unseen at inference.
    """
    counter = Counter()
    for t in texts:
        if isinstance(t, str):
            counter.update(t)

    chars = sorted(c for c, freq in counter.items() if freq >= min_freq)

    vocab = {BLANK_TOKEN: 0}
    for i, c in enumerate(chars, start=1):
        vocab[c] = i
    vocab[UNK_TOKEN] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int]) -> list[int]:
    unk_id = vocab[UNK_TOKEN]
    return [vocab.get(c, unk_id) for c in text]


def decode_ids(ids: list[int], vocab: dict[str, int]) -> str:
    """Inverse of encode_text. Drops blank tokens (CTC's blank is a
    training/alignment device, not part of the actual output text) but
    keeps <unk> visible as a literal marker -- silently dropping unknowns
    would hide real vocabulary-coverage problems on real data.
    """
    inv = {v: k for k, v in vocab.items()}
    blank_id = vocab[BLANK_TOKEN]
    return "".join(inv.get(i, "") for i in ids if i != blank_id)


def vocab_from_manifest_column(texts, *, min_freq: int = 1) -> dict[str, int]:
    """Convenience wrapper: build_char_vocab over a pandas Series/list,
    skipping NaN/empty entries (real transcripts, not the placeholder empty
    strings a not-yet-annotated gold_transcript column would contain).
    """
    clean = [t for t in texts if isinstance(t, str) and t.strip()]
    if not clean:
        raise ValueError("No non-empty text found to build a vocabulary from")
    return build_char_vocab(clean, min_freq=min_freq)


def save_vocab(vocab: dict[str, int], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(vocab, ensure_ascii=False, indent=2))


def load_vocab(path: str | Path) -> dict[str, int]:
    return json.loads(Path(path).read_text())
