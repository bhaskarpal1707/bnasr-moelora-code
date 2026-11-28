import torch
import pytest

from src.models.acoustic_condition import phi_pool, phi_pool_from_layer


class TestPhiPoolCorrectness:
    def test_output_shape_is_2x_hidden_dim(self):
        B, T, d = 3, 20, 16
        hidden = torch.randn(B, T, d)
        mask = torch.ones(B, T, dtype=torch.bool)
        out = phi_pool(hidden, mask)
        assert out.shape == (B, 2 * d)

    def test_padding_does_not_affect_result_vs_unpadded_computation(self):
        # THE critical test: pool a padded batch of variable-length items,
        # then separately pool each item alone (no padding at all), and
        # confirm they match. This is exactly the bug class described in
        # the module docstring -- silently wrong if padded frames leak into
        # the mean/std.
        torch.manual_seed(0)
        d = 8
        item_a = torch.randn(1, 15, d)   # shorter
        item_b = torch.randn(1, 25, d)   # longer -- this sets T_max

        t_max = 25
        padded_a = torch.zeros(1, t_max, d)
        padded_a[:, :15] = item_a
        padded_b = item_b  # already at t_max

        batch_hidden = torch.cat([padded_a, padded_b], dim=0)  # (2, 25, d)
        batch_mask = torch.zeros(2, t_max, dtype=torch.bool)
        batch_mask[0, :15] = True
        batch_mask[1, :25] = True

        batched_result = phi_pool(batch_hidden, batch_mask)

        unpadded_a = phi_pool(item_a, torch.ones(1, 15, dtype=torch.bool))
        unpadded_b = phi_pool(item_b, torch.ones(1, 25, dtype=torch.bool))

        assert torch.allclose(batched_result[0], unpadded_a[0], atol=1e-5), (
            "padded-batch pooling for the SHORT item must match its unpadded, standalone pooling"
        )
        assert torch.allclose(batched_result[1], unpadded_b[0], atol=1e-5), (
            "the long (unpadded-in-this-batch) item should trivially match too -- sanity check"
        )

    def test_naive_unmasked_mean_would_have_failed_this_test(self):
        # documents WHY the masking matters, by explicitly showing the naive
        # (bug-prone) approach gives a DIFFERENT, wrong answer on the same data
        torch.manual_seed(1)
        d = 4
        item_a = torch.randn(1, 10, d)
        t_max = 20
        padded_a = torch.zeros(1, t_max, d)
        padded_a[:, :10] = item_a
        mask = torch.zeros(1, t_max, dtype=torch.bool)
        mask[:, :10] = True

        correct = phi_pool(padded_a, mask)
        naive_wrong_mean = padded_a.mean(dim=1)  # includes the 10 zero-padded frames -- WRONG
        correct_mean = correct[:, :d]

        assert not torch.allclose(naive_wrong_mean, correct_mean), (
            "expected the naive unmasked mean to differ from the correct masked mean here -- "
            "if they're equal, this test setup isn't actually exercising the bug"
        )

    def test_std_is_nonnegative_and_finite(self):
        torch.manual_seed(2)
        hidden = torch.randn(4, 30, 12) * 5  # larger scale to stress the variance computation
        mask = torch.ones(4, 30, dtype=torch.bool)
        out = phi_pool(hidden, mask)
        std_part = out[:, 12:]
        assert (std_part >= 0).all()
        assert torch.isfinite(std_part).all()

    def test_constant_input_gives_zero_std(self):
        hidden = torch.full((1, 10, 4), 3.0)
        mask = torch.ones(1, 10, dtype=torch.bool)
        out = phi_pool(hidden, mask)
        std_part = out[:, 4:]
        assert torch.allclose(std_part, torch.zeros_like(std_part), atol=1e-4)

    def test_shape_mismatch_raises(self):
        hidden = torch.randn(2, 10, 8)
        wrong_mask = torch.ones(3, 10, dtype=torch.bool)  # wrong batch dim
        with pytest.raises(ValueError, match="must match"):
            phi_pool(hidden, wrong_mask)

    def test_gradients_flow_through_pooling(self):
        hidden = torch.randn(2, 10, 8, requires_grad=True)
        mask = torch.ones(2, 10, dtype=torch.bool)
        out = phi_pool(hidden, mask)
        out.sum().backward()
        assert hidden.grad is not None
        assert torch.isfinite(hidden.grad).all()


class TestPhiPoolFromLayer:
    def test_selects_requested_layer(self):
        layers = tuple(torch.randn(2, 10, 8) for _ in range(4))
        mask = torch.ones(2, 10, dtype=torch.bool)
        out_layer1 = phi_pool_from_layer(layers, mask, layer_index=1)
        out_layer2 = phi_pool_from_layer(layers, mask, layer_index=2)
        expected_layer1 = phi_pool(layers[1], mask)
        assert torch.allclose(out_layer1, expected_layer1)
        assert not torch.allclose(out_layer1, out_layer2)  # different layers -> different (random) results

    def test_out_of_range_layer_index_raises(self):
        layers = tuple(torch.randn(1, 5, 4) for _ in range(2))
        mask = torch.ones(1, 5, dtype=torch.bool)
        with pytest.raises(ValueError, match="out of range"):
            phi_pool_from_layer(layers, mask, layer_index=5)
