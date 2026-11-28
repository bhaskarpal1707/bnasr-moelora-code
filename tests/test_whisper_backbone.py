import torch
import pytest

from src.models.whisper_backbone import (
    WhisperBackbone,
    enable_variable_length_encoder,
    tiny_whisper_config_for_testing,
)
from transformers import WhisperForConditionalGeneration


@pytest.fixture(scope="module")
def tiny_backbone():
    config = tiny_whisper_config_for_testing()
    return WhisperBackbone.from_config(config)  # variable_length=True by default


def _dummy_batch(config, batch_size=2, n_frames=40, label_len=6):
    # n_frames=40 is deliberately SHORTER than this config's native
    # max_source_positions*conv_stride (=64*2=128) -- this is exactly the
    # dynamic-length case that requires enable_variable_length_encoder;
    # the stock (unpatched) encoder forward would raise ValueError here.
    input_features = torch.randn(batch_size, config.num_mel_bins, n_frames)
    labels = torch.randint(3, config.vocab_size, (batch_size, label_len))
    return input_features, labels


class TestVariableLengthEncoderPatch:
    def test_stock_forward_rejects_short_input(self):
        # regression anchor: confirms the ORIGINAL problem this patch fixes
        # is real and still present in the installed transformers version
        # (i.e. this test would fail-to-fail if a future transformers
        # version changes this behavior -- a useful tripwire).
        config = tiny_whisper_config_for_testing()
        model = WhisperForConditionalGeneration(config)  # unpatched
        input_features, labels = _dummy_batch(config)
        with pytest.raises(ValueError, match="Whisper expects the mel input features to be of length"):
            model(input_features=input_features, labels=labels)

    def test_patched_forward_accepts_short_input(self, tiny_backbone):
        input_features, labels = _dummy_batch(tiny_backbone.model.config)
        result = tiny_backbone(input_features, labels)  # should NOT raise
        assert torch.isfinite(result.loss)

    def test_patched_forward_matches_stock_forward_at_full_length(self):
        # correctness check: when input IS the full native length, the
        # patch must reproduce EXACTLY the same output as the stock
        # (unpatched) implementation -- proves the patch is a strict
        # generalization, not a behavior change at the length that used
        # to work.
        config = tiny_whisper_config_for_testing()
        torch.manual_seed(0)
        model_a = WhisperForConditionalGeneration(config)
        model_b = WhisperForConditionalGeneration(config)
        model_b.load_state_dict(model_a.state_dict())  # identical weights

        full_length = config.max_source_positions * 2  # conv1 stride 1, conv2 stride 2
        input_features = torch.randn(2, config.num_mel_bins, full_length)
        labels = torch.randint(3, config.vocab_size, (2, 6))

        out_stock = model_a(input_features=input_features, labels=labels)

        enable_variable_length_encoder(model_b)
        out_patched = model_b(input_features=input_features, labels=labels)

        assert torch.allclose(out_stock.logits, out_patched.logits, atol=1e-5), (
            "patched encoder must reproduce stock output exactly at the model's native full length"
        )
        assert torch.allclose(out_stock.loss, out_patched.loss, atol=1e-5)

    def test_input_longer_than_max_positions_raises_clear_error(self, tiny_backbone):
        config = tiny_backbone.model.config
        too_long = config.max_source_positions * 2 + 10
        input_features = torch.randn(1, config.num_mel_bins, too_long)
        labels = torch.randint(3, config.vocab_size, (1, 4))
        with pytest.raises(ValueError, match="exceeding this model's max_source_positions"):
            tiny_backbone(input_features, labels)


class TestWhisperBackboneForward:
    def test_forward_produces_finite_loss(self, tiny_backbone):
        config = tiny_backbone.model.config
        input_features, labels = _dummy_batch(config)
        result = tiny_backbone(input_features, labels)
        assert torch.isfinite(result.loss)
        assert result.loss.ndim == 0  # scalar

    def test_backward_pass_populates_gradients(self, tiny_backbone):
        config = tiny_backbone.model.config
        input_features, labels = _dummy_batch(config)
        tiny_backbone.zero_grad()
        result = tiny_backbone(input_features, labels)
        result.loss.backward()

        n_params_with_grad = sum(
            1 for p in tiny_backbone.parameters() if p.grad is not None and torch.isfinite(p.grad).all()
        )
        assert n_params_with_grad > 0, "backward() ran but no parameter received a finite gradient"

    def test_encoder_hidden_states_returned_per_layer(self, tiny_backbone):
        config = tiny_backbone.model.config
        input_features, labels = _dummy_batch(config)
        result = tiny_backbone(input_features, labels)
        # encoder_layers=2 -> embeddings + 2 layer outputs = 3 hidden_states entries
        assert len(result.encoder_hidden_states) == config.encoder_layers + 1
        for hs in result.encoder_hidden_states:
            assert hs.shape[0] == input_features.shape[0]  # batch dim preserved
            assert hs.shape[-1] == config.d_model

    def test_different_labels_give_different_loss(self, tiny_backbone):
        # weak but real check that the loss is actually a function of the labels
        config = tiny_backbone.model.config
        input_features, labels_a = _dummy_batch(config)
        _, labels_b = _dummy_batch(config)
        loss_a = tiny_backbone(input_features, labels_a).loss.item()
        loss_b = tiny_backbone(input_features, labels_b).loss.item()
        assert loss_a != loss_b


class TestLoraTargetEnumeration:
    def test_finds_q_k_v_o_projections(self, tiny_backbone):
        names = tiny_backbone.lora_target_linear_names()
        assert any("q_proj" in n for n in names)
        assert any("k_proj" in n for n in names)
        assert any("v_proj" in n for n in names)
        assert any("out_proj" in n for n in names)

    def test_covers_both_encoder_and_decoder(self, tiny_backbone):
        names = tiny_backbone.lora_target_linear_names()
        assert any(".encoder." in n for n in names)
        assert any(".decoder." in n for n in names)

    def test_layer_index_filtering_restricts_results(self, tiny_backbone):
        all_names = tiny_backbone.lora_target_linear_names()
        restricted = tiny_backbone.lora_target_linear_names(layer_indices=[0])
        assert 0 < len(restricted) < len(all_names)
        for name in restricted:
            parts = name.split(".")
            layer_idx = int(parts[parts.index("layers") + 1])
            assert layer_idx == 0


class TestFreezeBase:
    def test_freeze_base_sets_requires_grad_false_everywhere(self):
        config = tiny_whisper_config_for_testing()
        backbone = WhisperBackbone.from_config(config)
        backbone.freeze_base()
        counts = backbone.count_parameters()
        assert counts["trainable"] == 0
        assert counts["total"] > 0

    def test_unfrozen_model_has_expected_trainable_params(self):
        # NOTE: this is intentionally NOT counts["trainable"] == counts["total"].
        # Whisper's ENCODER positional embedding is a fixed (non-trainable)
        # table by architectural design -- confirmed by inspecting
        # WhisperEncoder directly after an earlier version of this test
        # wrongly assumed every parameter is trainable by default and failed.
        # The DECODER positional embedding, by contrast, IS learned. Both
        # facts are asserted explicitly here so this is a real regression
        # test, not just a loosened assertion.
        config = tiny_whisper_config_for_testing()
        backbone = WhisperBackbone.from_config(config)
        counts = backbone.count_parameters()
        assert 0 < counts["trainable"] < counts["total"]

        encoder_pos_emb = backbone.model.model.encoder.embed_positions.weight
        decoder_pos_emb = backbone.model.model.decoder.embed_positions.weight
        assert encoder_pos_emb.requires_grad is False, "encoder positional embedding should be fixed/sinusoidal, not learned"
        assert decoder_pos_emb.requires_grad is True, "decoder positional embedding should be learned"
