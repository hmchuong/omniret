import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_mlp_projector_accepts_float32_tokens_when_weights_are_bfloat16():
    from omniret.modules import MLPProjector

    module = MLPProjector(4, 8).to(torch.bfloat16)

    out = module(torch.randn(2, 3, 4, dtype=torch.float32))

    assert out.dtype == torch.bfloat16
    assert out.shape == (2, 3, 8)


def test_mlp_projector_accepts_cuda_inference_tokens():
    import pytest

    from omniret.modules import MLPProjector

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to reproduce inference tensor autograd failures")

    module = MLPProjector(4, 8).cuda()
    with torch.inference_mode():
        tokens = torch.randn(2, 3, 4, device="cuda")

    out = module(tokens)
    out.sum().backward()

    assert out.is_inference() is False


def test_shared_media_resampler_shape():
    from omniret.modules import SharedMediaResampler

    module = SharedMediaResampler(dim=8, num_latents=4, num_heads=2)
    out = module(torch.randn(2, 5, 8), modality="image")

    assert out.shape == (2, 4, 8)


def test_shared_media_resampler_uses_modality_latents():
    from omniret.modules import SharedMediaResampler

    module = SharedMediaResampler(dim=8, num_latents=4, num_heads=2)
    x = torch.randn(2, 5, 8)

    image = module(x, modality="image")
    audio = module(x, modality="audio")

    assert not torch.allclose(image, audio)


def test_shared_media_resampler_attends_to_latents_and_tokens():
    from torch import nn

    from omniret.modules import SharedMediaResampler

    # The reference PerceiverAttention builds kv from cat([latents, tokens]) and prepends
    # an all-valid block for the latents onto the key-padding mask.
    class CaptureAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.kv_len = None
            self.mask_shape = None

        def forward(self, x, latents, key_padding_mask=None):
            self.kv_len = latents.shape[1] + x.shape[1]
            self.mask_shape = None if key_padding_mask is None else tuple(key_padding_mask.shape)
            return torch.zeros_like(latents)

    module = SharedMediaResampler(dim=8, num_latents=4, num_heads=2, depth=1)
    capture = CaptureAttention()
    module.layers[0][0] = capture

    module(torch.randn(2, 5, 8), modality="image", mask=torch.ones(2, 5, dtype=torch.bool))

    # 4 latents + 5 tokens attended together; mask is the raw (B, N) token mask.
    assert capture.kv_len == 9
    assert capture.mask_shape == (2, 5)


def test_aswp_shape_and_finite_values():
    from omniret.modules import AttentionSlicedWassersteinPooling

    module = AttentionSlicedWassersteinPooling(dim=8, num_references=3, num_projections=6)
    out = module(torch.randn(2, 5, 8), torch.ones(2, 5, dtype=torch.bool))

    assert out.shape == (2, 6)
    assert torch.isfinite(out).all()


def test_aswp_initializes_projection_basis_to_identity_when_possible():
    from omniret.modules import AttentionSlicedWassersteinPooling

    module = AttentionSlicedWassersteinPooling(dim=5, num_references=2, num_projections=3)

    assert torch.equal(module.theta_v, torch.eye(5, 3))
    assert module.theta is module.theta_v


def test_aswp_get_slice_sanitizes_projection_values():
    from omniret.modules import AttentionSlicedWassersteinPooling

    module = AttentionSlicedWassersteinPooling(dim=3, num_references=2, num_projections=3)
    with torch.no_grad():
        module.theta_v.copy_(torch.tensor([[float("nan"), 0.0, 0.0], [float("inf"), 0.0, 0.0], [0.0, 0.0, 0.0]]))

    slices = module.get_slice(torch.ones(1, 2, 3))

    assert torch.equal(slices, torch.zeros_like(slices))


def test_aswp_uses_straight_through_max_pooling():
    from omniret.modules import AttentionSlicedWassersteinPooling

    # The sliced-Wasserstein step runs on the dense latents produced by the in-pooler
    # latent attention. In eval mode the pooling is a plain max over (reference - sorted
    # slices); in train mode it is the straight-through max, whose forward value equals it.
    module = AttentionSlicedWassersteinPooling(dim=4, num_references=3, num_projections=5)
    module.eval()
    tokens = torch.randn(2, 6, 4)

    latents = module.latent_attention(tokens, None)
    sorted_slices = torch.sort(module.get_slice(latents), dim=1).values
    refs = module.reference.unsqueeze(0).expand_as(sorted_slices)
    _, ref_order = torch.sort(refs, dim=1)
    sorted_slices = torch.gather(sorted_slices, dim=1, index=ref_order)
    expected = (refs - sorted_slices).max(dim=1).values

    out = module(tokens)

    assert out.shape == (2, 5)
    assert torch.allclose(out, expected, atol=1e-5)
    # Old affine reference parameterization is gone; a learnable uniform reference remains.
    assert not hasattr(module, "ref_alpha")
    assert not hasattr(module, "base_reference")
    assert module.reference.requires_grad


def test_aswp_latent_attention_makes_output_length_independent():
    from omniret.modules import AttentionSlicedWassersteinPooling

    # The latent-attention pre-pooler compresses any (masked) sequence length to
    # num_references dense latents, so padding tokens (mask=False) do not change the
    # pooled embedding. This replaces the old grid_sample interpolation branch.
    module = AttentionSlicedWassersteinPooling(dim=4, num_references=2, num_projections=3)
    module.eval()

    valid = torch.randn(1, 2, 4)
    padded = torch.cat([valid, torch.randn(1, 3, 4)], dim=1)

    expected = module(valid, torch.ones(1, 2, dtype=torch.bool))
    out = module(padded, torch.tensor([[True, True, False, False, False]]))

    assert torch.allclose(out, expected, atol=1e-5)
