"""Exercise shared neural training failures on small CPU batches."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark.transformer_pilot import make_loader, predict, train_model


class SmallModel(nn.Module):
    def __init__(self, *, dropout=0.1, lookback=20):
        super().__init__()
        self.level = nn.Parameter(torch.tensor(0.2))

    def forward(self, x, ticker):
        return self.level.expand(len(x))


@pytest.fixture
def split():
    return {"x": np.zeros((2, 20, 3), dtype=np.float32), "ticker_id": np.zeros(2, dtype=np.int64),
            "target": np.full(2, 0.25, dtype=np.float32)}


@pytest.mark.parametrize(("key", "value", "message"), [
    ("x", np.zeros((0, 20, 3), dtype=np.float32), "empty neural dataset"),
    ("x", np.zeros((2, 20, 4), dtype=np.float32), "floating-point windows"),
    ("target", np.array([0.1], dtype=np.float32), "one floating-point target"),
    ("target", np.array([np.nan, 0.2], dtype=np.float32), "targets must be finite"),
    ("ticker_id", np.array([0.0, 1.0]), "one integer ticker ID"),
])
def test_make_loader_rejects_invalid_datasets(split, key, value, message):
    split[key] = value
    with pytest.raises(ValueError, match=message):
        make_loader(split, shuffle=True)


@pytest.mark.parametrize("empty_split", ["training", "validation"])
def test_train_rejects_empty_loaders(split, empty_split):
    loader = make_loader(split, shuffle=False)
    empty = DataLoader(TensorDataset(*(tensor[:0] for tensor in loader.dataset.tensors)))
    loaders = dict(training=loader, validation=loader)
    loaders[empty_split] = empty
    with pytest.raises(ValueError, match=rf"{empty_split} dataset must produce at least one batch"):
        train_model(SmallModel, **loaders, target=torch.from_numpy(split["target"]))


def test_train_rejects_invalid_validation_targets(split):
    loader = make_loader(split, shuffle=False)
    with pytest.raises(ValueError, match="Validation targets must be a nonempty vector of finite"):
        train_model(SmallModel, loader, loader, torch.tensor([0.2, float("nan")]))
    with pytest.raises(ValueError, match="Validation predictions and targets must have the same shape"):
        train_model(SmallModel, loader, loader, torch.tensor([0.2]))


@pytest.mark.parametrize(("value", "during_training", "message"), [
    (float("nan"), True, "Nonfinite training predictions at epoch 1, batch 1"),
    (1e20, True, "Nonfinite training loss at epoch 1, batch 1"),
    (float("inf"), False, "Neural model produced nonfinite predictions"),
    (1e20, False, "Nonfinite validation loss at epoch 1"),
])
def test_train_rejects_nonfinite_predictions_and_losses(split, value, during_training, message):
    class BrokenModel(SmallModel):
        def forward(self, x, ticker):
            forecast = super().forward(x, ticker)
            return forecast + value if self.training == during_training else forecast

    loader = make_loader(split, shuffle=False)
    with pytest.raises(RuntimeError, match=message):
        train_model(BrokenModel, loader, loader, torch.from_numpy(split["target"]))


def test_predict_rejects_empty_loader(split):
    loader = make_loader(split, shuffle=False)
    empty = DataLoader(TensorDataset(*(tensor[:0] for tensor in loader.dataset.tensors)))
    with pytest.raises(ValueError, match="Cannot predict on an empty neural dataset"):
        predict(SmallModel(), empty)


def test_train_rejects_invalid_checkpoint(split):
    class InvalidStateModel(SmallModel):
        def __init__(self, **settings):
            super().__init__(**settings)
            self.register_buffer("invalid", torch.tensor(float("nan")))

    loader = make_loader(split, shuffle=False)
    with pytest.raises(RuntimeError, match="Invalid best-model checkpoint at epoch 1"):
        train_model(InvalidStateModel, loader, loader, torch.from_numpy(split["target"]))
