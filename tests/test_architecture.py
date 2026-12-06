import pytest
import torch

from benchmark.architecture import CONFIGS, MODELS


@pytest.mark.parametrize("family", MODELS)
@pytest.mark.parametrize("config", CONFIGS)
def test_architecture_dimensions(family, config):
    width, heads, layers, hidden = CONFIGS[config]
    model = MODELS[family](width=width, heads=heads, layers=layers, hidden=hidden)
    assert len(model.encoder.blocks) == layers
    block = model.encoder.blocks[0]
    assert block.self_attn.num_heads == heads
    assert block.linear1.weight.shape == (hidden, width)
    prediction = model(torch.randn(2, 20, 3), torch.tensor([0, 1]))
    assert prediction.shape == (2,) and (prediction > 0).all()
    if config == "base":
        assert sum(p.numel() for p in model.parameters()) == {"daily": 19113, "patch": 20713}[family]
