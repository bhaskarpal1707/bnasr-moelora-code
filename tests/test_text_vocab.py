import pytest

from src.data.text_vocab import (
    BLANK_TOKEN,
    UNK_TOKEN,
    build_char_vocab,
    decode_ids,
    encode_text,
    load_vocab,
    save_vocab,
    vocab_from_manifest_column,
)


class TestBuildCharVocab:
    def test_blank_is_always_id_zero(self):
        vocab = build_char_vocab(["hello"])
        assert vocab[BLANK_TOKEN] == 0

    def test_includes_every_unique_character(self):
        vocab = build_char_vocab(["ab", "bc"])
        assert set(vocab.keys()) >= {"a", "b", "c"}

    def test_unk_is_present_and_last(self):
        vocab = build_char_vocab(["ab"])
        assert UNK_TOKEN in vocab
        assert vocab[UNK_TOKEN] == max(vocab.values())

    def test_min_freq_excludes_rare_characters(self):
        vocab = build_char_vocab(["aaaa", "b"], min_freq=2)
        assert "a" in vocab
        assert "b" not in vocab  # appears only once, below min_freq=2

    def test_deterministic_given_same_input(self):
        v1 = build_char_vocab(["hello world"])
        v2 = build_char_vocab(["hello world"])
        assert v1 == v2

    def test_bengali_characters_are_captured(self):
        vocab = build_char_vocab(["আমি ভাত খাই"])
        for ch in "আমিভাতখ":
            assert ch in vocab, f"expected Bengali character {ch!r} in vocab"


class TestEncodeDecodeRoundTrip:
    def test_ascii_round_trip(self):
        vocab = build_char_vocab(["hello world"])
        ids = encode_text("hello world", vocab)
        assert decode_ids(ids, vocab) == "hello world"

    def test_bengali_round_trip(self):
        text = "আমার সোনার বাংলা"
        vocab = build_char_vocab([text])
        ids = encode_text(text, vocab)
        assert decode_ids(ids, vocab) == text

    def test_unseen_character_maps_to_unk_not_a_crash(self):
        vocab = build_char_vocab(["abc"])
        ids = encode_text("abz", vocab)  # 'z' never seen during vocab construction
        assert ids[-1] == vocab[UNK_TOKEN]

    def test_blank_tokens_are_dropped_on_decode(self):
        vocab = build_char_vocab(["ab"])
        blank_id = vocab[BLANK_TOKEN]
        ids = [vocab["a"], blank_id, blank_id, vocab["b"]]  # CTC-style repeated blanks
        assert decode_ids(ids, vocab) == "ab"


class TestVocabFromManifestColumn:
    def test_skips_nan_and_empty_entries(self):
        texts = ["hello", float("nan"), "", "world", None]
        vocab = vocab_from_manifest_column(texts)
        assert "h" in vocab and "w" in vocab

    def test_raises_if_nothing_usable(self):
        with pytest.raises(ValueError, match="No non-empty text"):
            vocab_from_manifest_column([None, "", float("nan")])


class TestVocabPersistence:
    def test_save_and_load_round_trip(self, tmp_path):
        vocab = build_char_vocab(["আমি হ্যালো world"])
        path = tmp_path / "vocab.json"
        save_vocab(vocab, path)
        loaded = load_vocab(path)
        assert loaded == vocab

    def test_saved_file_is_valid_utf8_json(self, tmp_path):
        vocab = build_char_vocab(["বাংলা"])
        path = tmp_path / "vocab.json"
        save_vocab(vocab, path)
        content = path.read_text(encoding="utf-8")
        assert "বাংলা"[0] in content  # not escaped into \uXXXX form, genuinely readable
