"""Run the 2021 fold pilot with python -m benchmark.transformer_pilot."""
import argparse
import copy
from math import isfinite
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.volatility import DailyTransformer, PatchTransformer
from .baselines import score
from .io import load_split


def make_loader(split, shuffle):
    try:
        x, ticker, target = (torch.from_numpy(split[key]) for key in ("x", "ticker_id", "target"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("A neural dataset requires NumPy arrays for x, ticker_id, and target") from error
    if x.ndim != 3 or x.shape[1] == 0 or x.shape[2] != 3 or not x.is_floating_point():
        raise ValueError("Neural dataset inputs must be floating-point windows with shape [N, lookback, 3]")
    if not len(x):
        raise ValueError("Cannot create a loader for an empty neural dataset")
    if ticker.shape != (len(x),) or ticker.dtype not in (torch.int32, torch.int64):
        raise ValueError("A neural dataset requires one integer ticker ID per window")
    if target.shape != (len(x),) or not target.is_floating_point():
        raise ValueError("A neural dataset requires one floating-point target per window")
    if not torch.isfinite(x).all() or not torch.isfinite(target).all():
        raise ValueError("Neural dataset inputs and targets must be finite")
    dataset = TensorDataset(x, ticker, target)
    return DataLoader(dataset, batch_size=64, shuffle=shuffle)


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    batches = []
    for x, ticker, _ in loader:
        forecast = model(x, ticker)
        if forecast.shape != (len(x),):
            raise ValueError("The neural model must return one prediction per input window")
        batches.append(forecast)
    if not batches or not any(batch.numel() for batch in batches):
        raise ValueError("Cannot predict on an empty neural dataset")
    predictions = torch.cat(batches)
    if not torch.isfinite(predictions).all():
        raise RuntimeError("Neural model produced nonfinite predictions")
    return predictions


def train_model(model_type, training, validation, target, *, learning_rate=0.001, dropout=0.1, seed=576, lookback=20,
                training_loss=torch.nn.functional.mse_loss):
    for name, loader in (("training", training), ("validation", validation)):
        if not isinstance(loader, DataLoader) or not len(loader):
            raise ValueError(f"The {name} dataset must produce at least one batch")
    if (not isinstance(target, torch.Tensor) or target.ndim != 1 or not target.numel()
            or not target.is_floating_point() or not torch.isfinite(target).all()):
        raise ValueError("Validation targets must be a nonempty vector of finite floating-point values")
    torch.manual_seed(seed)
    start = perf_counter()
    model = model_type(dropout=dropout, lookback=lookback)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, 51):
        model.train()
        for batch, (x, ticker, y) in enumerate(training, start=1):
            optimizer.zero_grad()
            forecast = model(x, ticker)
            if forecast.shape != (len(x),) or y.shape != forecast.shape:
                raise ValueError("Training batches require one prediction and target per input window")
            loss = training_loss(forecast, y)
            if not torch.isfinite(loss):
                if not torch.isfinite(forecast).all():
                    raise RuntimeError(f"Nonfinite training predictions at epoch {epoch}, batch {batch}")
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}, batch {batch}")
            loss.backward()
            optimizer.step()
        forecast = predict(model, validation)
        if forecast.shape != target.shape:
            raise ValueError("Validation predictions and targets must have the same shape")
        validation_loss = (forecast - target).square().mean().item()
        if not isfinite(validation_loss):
            raise RuntimeError(f"Nonfinite validation loss at epoch {epoch}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            if not all(torch.isfinite(value).all() for value in best_state.values()):
                raise RuntimeError(f"Invalid best-model checkpoint at epoch {epoch}: nonfinite model state")
        if epoch - best_epoch == 5:
            break
    if best_state is None:
        raise RuntimeError("Training ended without a valid best-model checkpoint")
    model.load_state_dict(best_state)
    return model, dict(best_epoch=best_epoch, epochs=epoch, fit_seconds=perf_counter() - start)


def fit(model_type, training, validation, target, **settings):
    model, stats = train_model(model_type, training, validation, target, **settings)
    start = perf_counter()
    prediction = predict(model, validation)
    inference_seconds = perf_counter() - start
    return dict(model=model_type.__name__, **score(target, prediction), **stats,
                inference_seconds=inference_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true", help="Evaluate the validation grid and select by RMSE")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path("data/prepared")
    train = make_loader(load_split(root, 2021, "train"), True)
    split = load_split(root, 2021, "validation")
    validation = make_loader(split, False)
    target = torch.from_numpy(split["target"])
    rows = [dict(model="Persistence", **score(target, split["metadata"].trailing_volatility_5d))]
    if args.search:
        rows = []
    for model_type in (DailyTransformer, PatchTransformer):
        if args.search:
            candidates = []
            for learning_rate in (0.001, 0.0003):
                for dropout in (0.1, 0.2):
                    result = fit(model_type, train, validation, target,
                                 learning_rate=learning_rate, dropout=dropout)
                    candidates.append(dict(result, learning_rate=learning_rate, dropout=dropout,
                                           fold=2021, seed=576, selected=False))
            min(candidates, key=lambda row: row["rmse"])["selected"] = True
            rows.extend(candidates)
        else:
            rows.append(fit(model_type, train, validation, target))
    print(pd.DataFrame(rows).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
