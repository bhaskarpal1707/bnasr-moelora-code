import torch
import pytest

from src.models.gate_conditions import build_oracle_bucket_map, oracle_gate, static_gate
from src.models.gated_lora_moe import inject_gated_lora, set_all_gates
from src.models.whisper_backbone import WhisperBackbone, tiny_whisper_config_for_testing


class TestStaticGate:
    def test_shape_and_value(self):
        g = static_gate(batch_size=5)
        assert g.shape == (5, 1)
        assert torch.all(g == 1.0)


class TestOracleGate:
    def test_onehot_matches_expected_bucket(self):
        train_channels = ["A"] * 10 + ["B"] * 5 + ["C"] * 1  # A most frequent, C rarest
        bucket_map = build_oracle_bucket_map(train_channels, K=3)  # K-1=2 named + 1 "other"
        assert bucket_map["A"] == 0  # most frequent -> bucket 0
        assert bucket_map["B"] == 1  # second -> bucket 1
        assert bucket_map["C"] == 2  # rarest -> pooled "other" bucket (index K-1=2)

        gate = oracle_gate(["A", "B", "C", "A"], bucket_map, K=3)
        expected = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ])
        assert torch.equal(gate, expected)

    def test_unseen_channel_falls_into_other_bucket(self):
        bucket_map = build_oracle_bucket_map(["A", "A", "B"], K=3)
        gate = oracle_gate(["never_seen_channel"], bucket_map, K=3)
        assert gate[0, 2] == 1.0  # "other" bucket
        assert gate.sum() == 1.0  # still exactly one-hot

    def test_rows_are_exactly_onehot(self):
        bucket_map = build_oracle_bucket_map(["A", "B", "C", "D"] * 3, K=4)
        gate = oracle_gate(["A", "B", "C", "D"], bucket_map, K=4)
        assert torch.all(gate.sum(dim=-1) == 1.0)
        assert torch.all((gate == 0.0) | (gate == 1.0))


class TestEndToEndStaticAndOracleOnRealWhisperBackbone:
    """The actual point of Step 22: prove static and oracle conditions run
    forward+backward end-to-end through the REAL (tiny, for CPU-testing)
    Whisper backbone with gated LoRA layers injected -- not a toy
    nn.Sequential, not GatedLoRALinear tested in isolation. This is the
    first test in the project that exercises the full Section 4.4 + 4.7
    pipeline together, on a real (if small) pretrained-style architecture.
    """

    def _build_injected_backbone(self, K: int, r: int = 2):
        config = tiny_whisper_config_for_testing()
        backbone = WhisperBackbone.from_config(config)
        target_names = backbone.lora_target_linear_names(layer_indices=[0])  # keep it small for CPU speed
        gated_layers = inject_gated_lora(backbone.model, target_names, K=K, r=r)
        # nonzero B so the LoRA path actually contributes (default zero-init
        # would make static vs. oracle produce identical output trivially)
        with torch.no_grad():
            for layer in gated_layers:
                layer.B.copy_(torch.randn_like(layer.B) * 0.1)
        return backbone, gated_layers, config

    def test_static_condition_runs_end_to_end(self):
        backbone, gated_layers, config = self._build_injected_backbone(K=1)
        batch_size = 2
        gate_weights = static_gate(batch_size)
        set_all_gates(gated_layers, gate_weights)

        input_features = torch.randn(batch_size, config.num_mel_bins, 40)
        labels = torch.randint(3, config.vocab_size, (batch_size, 6))
        result = backbone(input_features, labels)

        assert torch.isfinite(result.loss)
        result.loss.backward()
        assert any(layer.A.grad is not None and torch.isfinite(layer.A.grad).all() for layer in gated_layers)

    def test_oracle_condition_runs_end_to_end(self):
        K = 3
        backbone, gated_layers, config = self._build_injected_backbone(K=K)
        train_channels = ["newsA"] * 8 + ["dramaB"] * 4 + ["rareC"] * 1
        bucket_map = build_oracle_bucket_map(train_channels, K=K)

        batch_channels = ["newsA", "dramaB"]
        gate_weights = oracle_gate(batch_channels, bucket_map, K=K)
        set_all_gates(gated_layers, gate_weights)

        input_features = torch.randn(len(batch_channels), config.num_mel_bins, 40)
        labels = torch.randint(3, config.vocab_size, (len(batch_channels), 6))
        result = backbone(input_features, labels)

        assert torch.isfinite(result.loss)
        result.loss.backward()
        assert any(layer.A.grad is not None and torch.isfinite(layer.A.grad).all() for layer in gated_layers)

    def test_static_and_oracle_give_different_outputs_when_lora_is_nonzero(self):
        # sanity: with a nonzero LoRA delta, routing through K=1 "static"
        # vs. a K=3 oracle one-hot on a DIFFERENT expert subspace should
        # generally produce different logits for the same input -- if they
        # were identical, gating wouldn't be doing anything, which would
        # indicate a wiring bug (e.g. gate_weights silently ignored).
        torch.manual_seed(0)
        config = tiny_whisper_config_for_testing()

        backbone_static = WhisperBackbone.from_config(config)
        backbone_oracle = WhisperBackbone.from_config(config)
        backbone_oracle.model.load_state_dict(backbone_static.model.state_dict())  # identical base weights for a fair comparison

        names_static = backbone_static.lora_target_linear_names(layer_indices=[0])
        names_oracle = backbone_oracle.lora_target_linear_names(layer_indices=[0])
        gated_static = inject_gated_lora(backbone_static.model, names_static, K=1, r=2)
        gated_oracle = inject_gated_lora(backbone_oracle.model, names_oracle, K=3, r=2)

        torch.manual_seed(1)
        for layer in gated_static:
            with torch.no_grad():
                layer.B.copy_(torch.randn_like(layer.B) * 0.5)
        for i, layer in enumerate(gated_oracle):
            with torch.no_grad():
                # match static's expert-0 weights into oracle's expert 0 slot,
                # but give experts 1/2 DIFFERENT weights, so the only way
                # oracle's output can differ from static is if it's actually
                # routing to a different expert for this batch
                layer.A.copy_(gated_static[i].A.repeat(3, 1, 1)[: layer.A.shape[0]])
                layer.B[0] = gated_static[i].B[0]
                layer.B[1:] = torch.randn_like(layer.B[1:]) * 0.5

        input_features = torch.randn(2, config.num_mel_bins, 40)
        labels = torch.randint(3, config.vocab_size, (2, 6))

        set_all_gates(gated_static, static_gate(2))  # always expert 0
        out_static = backbone_static(input_features, labels).logits

        bucket_map = build_oracle_bucket_map(["chanX", "chanY"], K=3)
        # route this batch to expert 1 (not expert 0) via the oracle one-hot
        gate_oracle = torch.zeros(2, 3)
        gate_oracle[:, 1] = 1.0
        set_all_gates(gated_oracle, gate_oracle)
        out_oracle = backbone_oracle(input_features, labels).logits

        assert not torch.allclose(out_static, out_oracle, atol=1e-4), (
            "routing to a different expert (via oracle one-hot) should change the output "
            "when that expert has different LoRA weights -- identical output would indicate "
            "gate_weights is being silently ignored somewhere in the pipeline"
        )
