import torch
import torch.nn as nn
import pytest

from src.models.gated_lora_moe import GatedLoRALinear, SharedGate, inject_gated_lora, set_all_gates


class TestSharedGate:
    def test_output_is_a_valid_probability_distribution(self):
        gate = SharedGate(phi_dim=32, K=4)
        phi_x = torch.randn(5, 32)
        probs = gate(phi_x)
        assert probs.shape == (5, 4)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(5), atol=1e-5)
        assert (probs >= 0).all()

    def test_lower_temperature_sharpens_distribution(self):
        gate = SharedGate(phi_dim=16, K=4)
        phi_x = torch.randn(3, 16)
        gate.tau = 10.0
        soft_probs = gate(phi_x)
        gate.tau = 0.01
        sharp_probs = gate(phi_x)
        soft_entropy = -(soft_probs * soft_probs.clamp(min=1e-9).log()).sum(dim=-1).mean()
        sharp_entropy = -(sharp_probs * sharp_probs.clamp(min=1e-9).log()).sum(dim=-1).mean()
        assert sharp_entropy < soft_entropy

    def test_gradients_flow_to_gate_weights(self):
        gate = SharedGate(phi_dim=16, K=4)
        phi_x = torch.randn(3, 16, requires_grad=True)
        probs = gate(phi_x)
        probs.sum().backward()
        assert gate.W_g.weight.grad is not None
        assert torch.isfinite(gate.W_g.weight.grad).all()


class TestGatedLoRALinearInitialization:
    def test_zero_init_means_output_equals_base_layer_exactly(self):
        torch.manual_seed(0)
        base = nn.Linear(16, 8)
        layer = GatedLoRALinear(base, K=4, r=2)
        u = torch.randn(3, 16)
        gate_weights = torch.softmax(torch.randn(3, 4), dim=-1)

        layer.set_gate_weights(gate_weights)
        out = layer(u)
        base_out = base(u)
        assert torch.allclose(out, base_out, atol=1e-6)

    def test_base_layer_parameters_are_frozen(self):
        base = nn.Linear(16, 8)
        layer = GatedLoRALinear(base, K=4, r=2)
        for p in layer.base.parameters():
            assert p.requires_grad is False

    def test_lora_parameters_are_trainable(self):
        base = nn.Linear(16, 8)
        layer = GatedLoRALinear(base, K=4, r=2)
        assert layer.A.requires_grad is True
        assert layer.B.requires_grad is True


class TestForwardRequiresGateWeightsSet:
    def test_forward_without_set_gate_weights_raises_clear_error(self):
        # this is exactly the failure mode that motivated the
        # settable-attribute redesign: forgetting to call
        # set_gate_weights() before a forward pass (e.g. because the layer
        # is invoked deep inside library code, like HF's WhisperAttention,
        # which calls self.q_proj(hidden_states) with no extra argument)
        # must fail LOUDLY, not silently default to something plausible-
        # looking.
        base = nn.Linear(16, 8)
        layer = GatedLoRALinear(base, K=4, r=2)
        u = torch.randn(3, 16)
        with pytest.raises(RuntimeError, match="before set_gate_weights"):
            layer(u)


class TestGatedLoRALinearForward:
    def test_output_shape_3d_input(self):
        base = nn.Linear(16, 8)
        layer = GatedLoRALinear(base, K=4, r=2)
        u = torch.randn(3, 10, 16)  # (B, T, d_in)
        layer.set_gate_weights(torch.softmax(torch.randn(3, 4), dim=-1))
        out = layer(u)
        assert out.shape == (3, 10, 8)

    def test_output_shape_2d_input(self):
        base = nn.Linear(16, 8)
        layer = GatedLoRALinear(base, K=4, r=2)
        u = torch.randn(3, 16)  # (B, d_in), no time dim
        layer.set_gate_weights(torch.softmax(torch.randn(3, 4), dim=-1))
        out = layer(u)
        assert out.shape == (3, 8)

    def test_onehot_gate_reduces_to_single_expert_computation(self):
        torch.manual_seed(1)
        base = nn.Linear(6, 4)
        layer = GatedLoRALinear(base, K=3, r=2, alpha=2.0)
        with torch.no_grad():
            layer.B.copy_(torch.randn_like(layer.B))

        u = torch.randn(2, 6)
        selected_expert = 1
        gate_weights = torch.zeros(2, 3)
        gate_weights[:, selected_expert] = 1.0
        layer.set_gate_weights(gate_weights)

        out = layer(u)

        expected_base = base(u)
        A_k, B_k = layer.A[selected_expert], layer.B[selected_expert]
        expected_delta = (u @ A_k.T) @ B_k.T
        expected = expected_base + (layer.alpha / layer.r) * expected_delta

        assert torch.allclose(out, expected, atol=1e-5)

    def test_uniform_gate_averages_all_experts(self):
        torch.manual_seed(2)
        base = nn.Linear(6, 4)
        layer = GatedLoRALinear(base, K=3, r=2, alpha=1.0)
        with torch.no_grad():
            layer.B.copy_(torch.randn_like(layer.B))

        u = torch.randn(2, 6)
        layer.set_gate_weights(torch.full((2, 3), 1.0 / 3))

        out = layer(u)

        expected_base = base(u)
        expected_delta = torch.zeros(2, 4)
        for k in range(3):
            A_k, B_k = layer.A[k], layer.B[k]
            expected_delta += (1.0 / 3) * ((u @ A_k.T) @ B_k.T)
        expected = expected_base + (layer.alpha / layer.r) * expected_delta

        assert torch.allclose(out, expected, atol=1e-5)

    def test_gradients_flow_to_both_A_and_B(self):
        base = nn.Linear(16, 8)
        layer = GatedLoRALinear(base, K=4, r=2)
        with torch.no_grad():
            layer.B.copy_(torch.randn_like(layer.B))
        u = torch.randn(3, 16)
        layer.set_gate_weights(torch.softmax(torch.randn(3, 4), dim=-1))

        out = layer(u)
        out.sum().backward()

        assert layer.A.grad is not None and torch.isfinite(layer.A.grad).all()
        assert layer.B.grad is not None and torch.isfinite(layer.B.grad).all()
        assert layer.base.weight.grad is None  # frozen -- must never accumulate a gradient

    def test_gate_weights_without_requires_grad_still_works(self):
        base = nn.Linear(16, 8)
        layer = GatedLoRALinear(base, K=4, r=2)
        u = torch.randn(3, 16)
        layer.set_gate_weights(torch.softmax(torch.randn(3, 4), dim=-1))  # no requires_grad
        out = layer(u)
        assert torch.isfinite(out).all()

    def test_count_parameters_matches_direct_computation(self):
        base = nn.Linear(16, 8)
        layer = GatedLoRALinear(base, K=4, r=2)
        counts = layer.count_parameters()
        assert counts["base"] == 16 * 8 + 8
        assert counts["lora"] == 4 * 2 * 16 + 4 * 8 * 2
        assert counts["total"] == counts["base"] + counts["lora"]


class TestInjectGatedLora:
    def test_injects_into_a_small_real_module_tree(self):
        model = nn.Sequential(
            nn.Linear(8, 8),
            nn.ModuleDict({"block": nn.Linear(8, 8)}),
        )
        # dotted name matching model.get_submodule's addressing
        gated_layers = inject_gated_lora(model, ["0", "1.block"], K=3, r=2)
        assert len(gated_layers) == 2
        assert isinstance(model[0], GatedLoRALinear)
        assert isinstance(model[1]["block"], GatedLoRALinear)

    def test_rejects_non_linear_target(self):
        model = nn.Sequential(nn.ReLU())
        with pytest.raises(TypeError, match="Expected"):
            inject_gated_lora(model, ["0"], K=2, r=1)

    def test_set_all_gates_broadcasts_same_tensor_to_every_layer(self):
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        gated_layers = inject_gated_lora(model, ["0", "1"], K=3, r=2)
        gate_weights = torch.softmax(torch.randn(4, 3), dim=-1)
        set_all_gates(gated_layers, gate_weights)
        for layer in gated_layers:
            assert layer._gate_weights is gate_weights  # exact same tensor object, not a copy

    def test_injected_model_forward_pass_runs_end_to_end(self):
        # the actual point of this whole redesign: a model containing
        # injected GatedLoRALinear layers must be forward-callable with the
        # STANDARD single-argument calling convention (as real library code
        # like HF's WhisperAttention would call it), after gates are set
        # once via set_all_gates.
        torch.manual_seed(3)
        model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
        gated_layers = inject_gated_lora(model, ["0", "2"], K=3, r=2)
        with torch.no_grad():
            for layer in gated_layers:
                layer.B.copy_(torch.randn_like(layer.B))

        x = torch.randn(5, 8)
        gate_weights = torch.softmax(torch.randn(5, 3), dim=-1)
        set_all_gates(gated_layers, gate_weights)

        out = model(x)  # standard nn.Module call, single argument throughout
        assert out.shape == (5, 4)
        assert torch.isfinite(out).all()

        out.sum().backward()
        for layer in gated_layers:
            assert layer.A.grad is not None and torch.isfinite(layer.A.grad).all()
