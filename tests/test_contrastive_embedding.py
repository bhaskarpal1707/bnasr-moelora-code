import torch
import pytest

from src.models.contrastive_embedding import (
    ConditionEncoder,
    batch_sample_crops,
    info_nce_loss,
    sample_crops,
)


class TestSampleCrops:
    def test_crops_have_requested_length(self):
        x = torch.randn(80, 100)
        c1, c2 = sample_crops(x, crop_len=30)
        assert c1.shape == (80, 30)
        assert c2.shape == (80, 30)

    def test_raises_when_clip_shorter_than_crop_len(self):
        x = torch.randn(80, 10)
        with pytest.raises(ValueError, match="shorter than crop_len"):
            sample_crops(x, crop_len=30)

    def test_exact_length_clip_works_and_crop_equals_whole_clip(self):
        x = torch.randn(80, 30)
        c1, c2 = sample_crops(x, crop_len=30)
        assert torch.equal(c1, x)
        assert torch.equal(c2, x)

    def test_crops_are_actually_drawn_from_within_the_clip(self):
        x = torch.arange(100).float().unsqueeze(0)  # (1, 100), values 0..99 -- lets us check crop content directly
        gen = torch.Generator().manual_seed(0)
        c1, c2 = sample_crops(x, crop_len=20, generator=gen)
        for crop in (c1, c2):
            # every value in the crop must be a contiguous run of the original sequence
            diffs = crop[0, 1:] - crop[0, :-1]
            assert torch.all(diffs == 1.0)

    def test_reproducible_with_seeded_generator(self):
        x = torch.randn(80, 100)
        gen1 = torch.Generator().manual_seed(42)
        gen2 = torch.Generator().manual_seed(42)
        c1a, c2a = sample_crops(x, crop_len=30, generator=gen1)
        c1b, c2b = sample_crops(x, crop_len=30, generator=gen2)
        assert torch.equal(c1a, c1b)
        assert torch.equal(c2a, c2b)


class TestBatchSampleCrops:
    def test_output_shapes(self):
        batch = torch.randn(4, 80, 100)
        c1, c2 = batch_sample_crops(batch, crop_len=25)
        assert c1.shape == (4, 80, 25)
        assert c2.shape == (4, 80, 25)


class TestConditionEncoder:
    def test_output_shape(self):
        enc = ConditionEncoder(in_channels=80, embedding_dim=32)
        x = torch.randn(5, 80, 40)
        out = enc(x)
        assert out.shape == (5, 32)

    def test_gradients_flow(self):
        enc = ConditionEncoder(in_channels=80, embedding_dim=32)
        x = torch.randn(3, 80, 40, requires_grad=True)
        out = enc(x)
        out.sum().backward()
        assert x.grad is not None
        assert any(p.grad is not None for p in enc.parameters())


class TestInfoNceLoss:
    def test_perfect_positive_pairs_with_separated_negatives_give_low_loss(self):
        # construct embeddings where each positive pair is IDENTICAL and
        # different i's are far apart (orthogonal-ish) -- this should be
        # the easiest possible case for the loss, so it should be small.
        torch.manual_seed(0)
        N, d = 8, 16
        base = torch.eye(N, d) * 10.0  # well-separated one-hot-ish vectors, large magnitude -> confident similarity
        z1 = base.clone()
        z2 = base.clone()  # exact positive-pair match
        loss = info_nce_loss(z1, z2, temperature=0.1)
        assert loss.item() < 0.01

    def test_shuffled_pairs_give_higher_loss_than_correctly_matched_pairs(self):
        torch.manual_seed(1)
        N, d = 8, 16
        base = torch.eye(N, d) * 10.0
        z1 = base.clone()
        z2_correct = base.clone()
        z2_shuffled = base[torch.randperm(N)]

        loss_correct = info_nce_loss(z1, z2_correct, temperature=0.1)
        loss_shuffled = info_nce_loss(z1, z2_shuffled, temperature=0.1)
        assert loss_shuffled > loss_correct

    def test_rejects_mismatched_shapes(self):
        z1 = torch.randn(4, 16)
        z2 = torch.randn(5, 16)
        with pytest.raises(ValueError, match="same shape"):
            info_nce_loss(z1, z2)

    def test_rejects_batch_size_below_two(self):
        z1 = torch.randn(1, 16)
        z2 = torch.randn(1, 16)
        with pytest.raises(ValueError, match="at least 2 items"):
            info_nce_loss(z1, z2)

    def test_gradients_flow_through_both_inputs(self):
        z1 = torch.randn(4, 16, requires_grad=True)
        z2 = torch.randn(4, 16, requires_grad=True)
        loss = info_nce_loss(z1, z2)
        loss.backward()
        assert z1.grad is not None and torch.isfinite(z1.grad).all()
        assert z2.grad is not None and torch.isfinite(z2.grad).all()

    def test_lower_temperature_sharpens_the_loss_landscape(self):
        # not a strict correctness requirement, but a useful sanity check
        # that temperature actually does something: with well-separated
        # embeddings, a lower temperature should make the (already easy)
        # loss even lower, since it sharpens the softmax toward the
        # already-correct match.
        torch.manual_seed(2)
        N, d = 6, 10
        base = torch.eye(N, d) * 5.0
        z1, z2 = base.clone(), base.clone()
        loss_high_temp = info_nce_loss(z1, z2, temperature=1.0)
        loss_low_temp = info_nce_loss(z1, z2, temperature=0.05)
        assert loss_low_temp <= loss_high_temp


class TestEndToEndConditionEmbeddingPipeline:
    """Exercises sample_crops -> ConditionEncoder -> info_nce_loss together,
    the actual Stage 0 pretraining step (Section 4.6) this module supports.
    """

    def test_full_pipeline_runs_and_produces_finite_loss(self):
        torch.manual_seed(3)
        batch = torch.randn(6, 80, 100)  # 6 clips, 80 mel bins, 100 frames each
        crops1, crops2 = batch_sample_crops(batch, crop_len=40)

        encoder = ConditionEncoder(in_channels=80, embedding_dim=32)
        z1 = encoder(crops1)
        z2 = encoder(crops2)
        loss = info_nce_loss(z1, z2)

        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())
