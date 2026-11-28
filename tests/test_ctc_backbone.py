import torch
import torch.nn.functional as F
import pytest

from src.models.ctc_backbone import CTCBackbone, compute_ctc_loss, tiny_conformer_config_for_testing


@pytest.fixture(scope="module")
def tiny_backbone():
    config = tiny_conformer_config_for_testing()
    return CTCBackbone.from_config(config)


def _dummy_batch(config, batch_size=2, raw_len=2000, target_len=4):
    input_values = torch.randn(batch_size, raw_len)
    input_lengths = torch.full((batch_size,), raw_len, dtype=torch.int64)
    # avoid the blank id (pad_token_id=0) as a target token
    targets = torch.randint(1, config.vocab_size, (batch_size, target_len))
    target_lengths = torch.full((batch_size,), target_len, dtype=torch.int64)
    return input_values, targets, input_lengths, target_lengths


class TestComputeCtcLossStandalone:
    def test_matches_torch_reference_implementation_directly(self):
        # compute_ctc_loss is a thin wrapper around F.ctc_loss -- this test
        # exists to pin that down explicitly and catch any accidental
        # deviation (wrong blank index, wrong reduction, transposed axes)
        # rather than trusting the wrapper by inspection.
        torch.manual_seed(0)
        T, B, V, L = 10, 3, 8, 3
        log_probs = F.log_softmax(torch.randn(T, B, V), dim=-1)
        targets = torch.randint(1, V, (B, L))
        input_lengths = torch.full((B,), T, dtype=torch.int64)
        target_lengths = torch.full((B,), L, dtype=torch.int64)

        ours = compute_ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0)
        reference = F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, reduction="mean", zero_infinity=True)
        assert torch.allclose(ours, reference)

    def test_matching_target_gets_much_lower_loss_than_mismatched_target(self):
        # a real correctness test, replacing an earlier flawed one that
        # compared losses on *random* log_probs against different-length
        # *random* targets -- there's no valid monotonicity guarantee there
        # (random log_probs aren't "harder" for a longer random target,
        # they're just uncorrelated with both targets equally). This
        # version instead constructs log_probs that confidently encode a
        # KNOWN greedy path, then checks CTC scores the matching decoded
        # target far better than an unrelated one -- an actual test of
        # whether the loss rewards correct alignment.
        T, B, V = 6, 1, 4  # V=4: 0=blank, 1/2/3=real tokens
        # greedy path per timestep: 1,1,2,2,3,3 -> CTC-collapses to [1,2,3]
        greedy_path = [1, 1, 2, 2, 3, 3]
        logits = torch.full((T, B, V), -10.0)
        for t, tok in enumerate(greedy_path):
            logits[t, 0, tok] = 10.0
        log_probs = F.log_softmax(logits, dim=-1)
        input_lengths = torch.tensor([T])

        matching_target = torch.tensor([[1, 2, 3]])
        mismatched_target = torch.tensor([[3, 2, 1]])  # reversed -- not what the log_probs encode

        matching_loss = compute_ctc_loss(log_probs, matching_target, input_lengths, torch.tensor([3]))
        mismatched_loss = compute_ctc_loss(log_probs, mismatched_target, input_lengths, torch.tensor([3]))

        assert matching_loss < 0.01, f"expected near-zero loss for the exactly-matching target, got {matching_loss}"
        assert mismatched_loss > matching_loss + 5.0, (
            f"expected the mismatched target to score substantially worse, "
            f"got matching={matching_loss}, mismatched={mismatched_loss}"
        )


class TestCTCBackboneForward:
    def test_forward_produces_finite_loss(self, tiny_backbone):
        config = tiny_backbone.model.config
        batch = _dummy_batch(config)
        result = tiny_backbone(*batch)
        assert torch.isfinite(result.loss)
        assert result.loss.ndim == 0

    def test_backward_pass_populates_gradients(self, tiny_backbone):
        config = tiny_backbone.model.config
        batch = _dummy_batch(config)
        tiny_backbone.zero_grad()
        result = tiny_backbone(*batch)
        result.loss.backward()
        n_with_grad = sum(1 for p in tiny_backbone.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
        assert n_with_grad > 0

    def test_output_lengths_are_shorter_than_raw_input_length(self, tiny_backbone):
        # the conv feature encoder MUST downsample -- if output_lengths ==
        # input raw length, _get_feat_extract_output_lengths is being
        # bypassed or misused somewhere
        config = tiny_backbone.model.config
        input_values, targets, input_lengths, target_lengths = _dummy_batch(config, raw_len=4000)
        result = tiny_backbone(input_values, targets, input_lengths, target_lengths)
        assert (result.output_lengths < input_lengths).all()
        assert result.log_probs.shape[1] == result.output_lengths.max()

    def test_hidden_states_returned_per_layer(self, tiny_backbone):
        config = tiny_backbone.model.config
        batch = _dummy_batch(config)
        result = tiny_backbone(*batch)
        # hidden_states includes the embedding output + one per transformer
        # layer, per standard HF convention
        assert len(result.hidden_states) == config.num_hidden_layers + 1
        for hs in result.hidden_states:
            assert hs.shape[-1] == config.hidden_size


class TestLoraTargetEnumerationCTC:
    def test_finds_conformer_attention_projections(self, tiny_backbone):
        names = tiny_backbone.lora_target_linear_names()
        assert any("linear_q" in n for n in names)
        assert any("linear_k" in n for n in names)
        assert any("linear_v" in n for n in names)
        assert any("linear_out" in n for n in names)


class TestFreezeBaseCTC:
    def test_freeze_base_zeroes_trainable_count(self):
        config = tiny_conformer_config_for_testing()
        backbone = CTCBackbone.from_config(config)
        backbone.freeze_base()
        counts = backbone.count_parameters()
        assert counts["trainable"] == 0
        assert counts["total"] > 0
