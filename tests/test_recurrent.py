"""Check recurrent architectures and their prepared-data training interface."""

from pathlib import Path
from zipfile import ZipFile

import pytest
import torch
from torch import nn

from benchmark.io import load_split
from benchmark.transformer_pilot import make_loader, predict, train_model
from models.recurrent import GRUModel, LSTMModel
from models.volatility import VolatilityHead


@pytest.fixture(scope="module", autouse=True)
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=(LSTMModel, GRUModel))
def model_type(request):
    return request.param


@pytest.fixture(scope="module")
def prepared_batches(tmp_path_factory):
    repository = Path(__file__).resolve().parents[1]
    root = repository / "data" / "prepared"
    if not (root / "manifest.json").is_file():
        snapshot_root = tmp_path_factory.mktemp("recurrent-handoff")
        with ZipFile(repository / "handoff" / "prepared-data-2018-2024.zip") as snapshot:
            snapshot.extractall(snapshot_root)
        root = snapshot_root / "data" / "prepared"

    batches = []
    for name in ("train", "validation"):
        split = load_split(root, 2021, name)
        batches.append({key: split[key][:64] for key in ("x", "ticker_id", "target")})
    return batches


@pytest.mark.parametrize(("model_class", "layer_class"), [(LSTMModel, nn.LSTM), (GRUModel, nn.GRU)])
def test_architecture_uses_two_recurrent_layers_and_shared_head(model_class, layer_class):
    model = model_class(ticker_count=3, dropout=0.25)
    layers = [layer for layer in model.children() if isinstance(layer, layer_class)]
    assert [(layer.input_size, layer.hidden_size, layer.batch_first) for layer in layers] == [
        (3, 64, True), (64, 32, True),
    ]
    assert isinstance(model.head, VolatilityHead)
    assert model.head.ticker_embedding.num_embeddings == 3
    assert isinstance(model.head.regression[-1], nn.Softplus)
    assert model.dropout.p == 0.25


@pytest.mark.parametrize(("batch_size", "lookback"), [(1, 20), (64, 20), (4, 60)])
def test_forward_and_backward(model_type, batch_size, lookback):
    generator = torch.Generator().manual_seed(576)
    x = torch.randn(batch_size, lookback, 3, generator=generator, requires_grad=True)
    ticker = torch.randint(0, 10, (batch_size,), generator=generator)
    target = torch.rand(batch_size, generator=generator)
    model = model_type(lookback=lookback)

    forecast = model(x, ticker)

    assert forecast.shape == (batch_size,)
    assert torch.isfinite(forecast).all()
    assert (forecast > 0).all()
    nn.functional.mse_loss(forecast, target).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("shape", [(1, 20), (1, 19, 3), (1, 20, 4)])
def test_rejects_incorrect_window_shape(model_type, shape):
    model = model_type()
    with pytest.raises(ValueError, match="Expected"):
        model(torch.zeros(shape), torch.zeros(1, dtype=torch.long))


@pytest.mark.parametrize("lookback", [0, -1])
def test_rejects_nonpositive_lookback(model_type, lookback):
    with pytest.raises(ValueError, match="lookback must be positive"):
        model_type(lookback=lookback)


def test_dropout_is_disabled_in_evaluation_mode(model_type):
    model = model_type(dropout=1.0)
    x = torch.ones(4, 20, 3)
    ticker = torch.arange(4)
    with torch.inference_mode():
        torch.testing.assert_close(model(x, ticker), model.head(torch.zeros(4, 32), ticker))
        model.eval()
        assert not model.dropout.training
        torch.testing.assert_close(model(x, ticker), model(x, ticker), rtol=0, atol=0)


def test_prepared_batches_work_with_shared_trainer(model_type, prepared_batches):
    training_split, validation_split = prepared_batches
    training = make_loader(training_split, shuffle=True)
    validation = make_loader(validation_split, shuffle=False)
    target = torch.from_numpy(validation_split["target"])

    model, stats = train_model(model_type, training, validation, target)
    forecast = predict(model, validation)

    assert len(training) == len(validation) == 1
    assert 1 <= stats["best_epoch"] <= stats["epochs"] <= 50
    assert forecast.shape == target.shape == (64,)
    assert torch.isfinite(forecast).all()
    assert (forecast > 0).all()
