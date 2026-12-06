"""Run the 2021 fold pilot with python -m benchmark.transformer_pilot."""
import argparse
import copy
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.volatility import DailyTransformer, PatchTransformer
from .baselines import score
from .io import load_split


def make_loader(split, shuffle):
    dataset = TensorDataset(*(torch.from_numpy(split[key]) for key in ("x", "ticker_id", "target")))
    return DataLoader(dataset, batch_size=64, shuffle=shuffle)


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    return torch.cat([model(x, ticker) for x, ticker, _ in loader])


def train_model(model_type, training, validation, target, *, learning_rate=0.001, dropout=0.1, seed=576, lookback=20,
                training_loss=torch.nn.functional.mse_loss):
    torch.manual_seed(seed)
    model = model_type(dropout=dropout, lookback=lookback)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_loss = float("inf")
    best_epoch = 0
    start = perf_counter()
    for epoch in range(1, 51):
        model.train()
        for x, ticker, y in training:
            optimizer.zero_grad()
            loss = training_loss(model(x, ticker), y)
            loss.backward()
            optimizer.step()
        validation_loss = (predict(model, validation) - target).square().mean().item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch == 5:
            break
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
