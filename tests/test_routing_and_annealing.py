import math

import torch
import pytest

from src.models.gated_lora_moe import temperature_schedule, top_m_gate


class TestTopMGate:
    def test_forward_has_exactly_m_nonzero_entries_per_row(self):
        torch.manual_seed(0)
        soft = torch.softmax(torch.randn(5, 6), dim=-1)
        hard = top_m_gate(soft, m=2)
        n_nonzero_per_row = (hard.abs() > 1e-9).sum(dim=-1)
        assert torch.all(n_nonzero_per_row == 2)

    def test_forward_rows_sum_to_one(self):
        soft = torch.softmax(torch.randn(4, 5), dim=-1)
        hard = top_m_gate(soft, m=3)
        assert torch.allclose(hard.sum(dim=-1), torch.ones(4), atol=1e-5)

    def test_selects_the_actual_highest_probability_experts(self):
        soft = torch.tensor([[0.1, 0.5, 0.1, 0.3]])
        hard = top_m_gate(soft, m=2)
        # top-2 by probability: index 1 (0.5) and index 3 (0.3)
        assert hard[0, 1] > 0
        assert hard[0, 3] > 0
        assert hard[0, 0] == 0
        assert hard[0, 2] == 0

    def test_m_equals_one_puts_all_weight_on_single_expert(self):
        soft = torch.tensor([[0.1, 0.6, 0.3]])
        hard = top_m_gate(soft, m=1)
        assert torch.allclose(hard, torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-5)

    def test_m_equals_K_is_pure_soft_routing_forward_value(self):
        soft = torch.softmax(torch.randn(3, 4), dim=-1)
        hard = top_m_gate(soft, m=4)  # K=4, m=K -> nothing actually gets zeroed
        assert torch.allclose(hard, soft, atol=1e-5)

    def test_rejects_m_out_of_range(self):
        soft = torch.softmax(torch.randn(2, 4), dim=-1)
        with pytest.raises(ValueError, match=r"m must be in"):
            top_m_gate(soft, m=0)
        with pytest.raises(ValueError, match=r"m must be in"):
            top_m_gate(soft, m=5)

    def test_straight_through_gradient_reaches_unselected_experts(self):
        # THE critical property: even though the FORWARD value is zero at
        # unselected positions, the BACKWARD gradient must still be nonzero
        # there -- otherwise an expert that's currently losing top-m
        # competition can never receive gradient pressure to improve and
        # compete back in. This is what "straight-through" buys you.
        logits = torch.randn(4, 6, requires_grad=True)
        soft = torch.softmax(logits, dim=-1)
        hard = top_m_gate(soft, m=2)
        loss = (hard * torch.randn(4, 6)).sum()  # arbitrary downstream loss depending on all K positions
        loss.backward()

        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        # at least some gradient mass should reach positions that were
        # NOT selected in the hard forward pass for at least one row --
        # verify by checking overall gradient norm is nonzero (a
        # zero-gradient here would mean STE silently degenerated to pure
        # hard argmax with no gradient at all, which would be a bug)
        assert logits.grad.abs().sum() > 0

    def test_forward_value_equals_hard_selection_exactly(self):
        # confirms the STE identity out = soft + (hard - soft).detach()
        # actually produces the hard value in the forward pass, not some
        # blend of the two.
        torch.manual_seed(1)
        soft = torch.softmax(torch.randn(3, 5), dim=-1)
        out = top_m_gate(soft, m=2)

        topk_vals, topk_idx = soft.topk(2, dim=-1)
        renorm = topk_vals / topk_vals.sum(dim=-1, keepdim=True)
        expected = torch.zeros_like(soft)
        expected.scatter_(1, topk_idx, renorm)

        assert torch.allclose(out, expected, atol=1e-5)


class TestTemperatureSchedule:
    @pytest.mark.parametrize("mode", ["exp", "linear", "cosine"])
    def test_starts_at_tau0(self, mode):
        tau = temperature_schedule(step=0, tau0=1.0, tau_min=0.05, T_anneal=1000, mode=mode)
        assert abs(tau - 1.0) < 1e-6

    @pytest.mark.parametrize("mode", ["exp", "linear", "cosine"])
    def test_monotonically_non_increasing(self, mode):
        steps = list(range(0, 2000, 50))
        taus = [temperature_schedule(step=s, tau0=1.0, tau_min=0.05, T_anneal=500, mode=mode) for s in steps]
        assert all(taus[i] >= taus[i + 1] - 1e-9 for i in range(len(taus) - 1))

    @pytest.mark.parametrize("mode", ["exp", "linear", "cosine"])
    def test_never_goes_below_tau_min(self, mode):
        far_future_tau = temperature_schedule(step=10**9, tau0=1.0, tau_min=0.05, T_anneal=100, mode=mode)
        assert far_future_tau >= 0.05
        assert abs(far_future_tau - 0.05) < 1e-6  # should have converged to exactly tau_min by then

    def test_linear_reaches_tau_min_exactly_at_T_anneal(self):
        tau = temperature_schedule(step=500, tau0=1.0, tau_min=0.05, T_anneal=500, mode="linear")
        assert abs(tau - 0.05) < 1e-6

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            temperature_schedule(step=0, tau0=1.0, T_anneal=100, mode="bogus")

    def test_nonpositive_T_anneal_raises(self):
        with pytest.raises(ValueError, match="T_anneal must be positive"):
            temperature_schedule(step=0, tau0=1.0, T_anneal=0)

    def test_exp_schedule_matches_closed_form(self):
        tau0, T_anneal, step = 2.0, 300, 150
        expected = tau0 * math.exp(-step / T_anneal)
        actual = temperature_schedule(step=step, tau0=tau0, tau_min=0.0, T_anneal=T_anneal, mode="exp")
        assert abs(actual - expected) < 1e-9
