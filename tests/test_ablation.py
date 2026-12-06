import pytest
import torch

from models.volatility import PatchTransformer


@pytest.mark.parametrize("width", [1, 5])
def test_token_block_preserves_other_tokens(width):
    model = PatchTransformer(patch_size=width, attention=False).eval()
    assert not any(isinstance(layer, torch.nn.MultiheadAttention) for layer in model.modules())
    tokens = torch.randn(3, 20 // width, 32)
    before = model.encoder.blocks(tokens)
    tokens[:, 0] = torch.randn(3, 32)
    torch.testing.assert_close(before[:, 1:], model.encoder.blocks(tokens)[:, 1:])
    prediction = model(torch.randn(2, 20, 3), torch.tensor([0, 1]))
    assert prediction.shape == (2,) and (prediction > 0).all()
    prediction.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_one_day_patches_keep_three_separate_channels():
    model = PatchTransformer(patch_size=1)
    assert model.encoder.position.shape == (20, 32)
    assert model.encoder.projection.in_features == 1
    with pytest.raises(ValueError):
        PatchTransformer(patch_size=3)
