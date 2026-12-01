"""Matched validation experiment: python -m benchmark.lookback."""
import pandas as pd
import torch

from models.volatility import DailyTransformer, PatchTransformer
from .data import make_windows, prepare_fold
from .transformer_pilot import fit, make_loader


def main():
    torch.set_num_threads(1)
    features = pd.read_csv("data/prepared/daily_features.csv", parse_dates=["date", "target_end_date"])
    windows = make_windows(features, lookback=60)
    fold = prepare_fold(features, 2021, windows=windows)
    rows = []
    for days in (20, 60):
        def loader(split):
            data = fold[split]
            return make_loader(dict(data, x=data["x"][:, -days:, :].copy()), split == "train")
        train, validation = loader("train"), loader("validation")
        target = torch.from_numpy(fold["validation"]["target"])
        for architecture, lr in ((DailyTransformer, 0.001), (PatchTransformer, 0.0003)):
            for seed in (576, 577, 578):
                result = fit(architecture, train, validation, target, learning_rate=lr, seed=seed, lookback=days)
                rows.append(dict(result, days=days, seed=seed, learning_rate=lr, train_samples=len(train.dataset)))
    frame = pd.DataFrame(rows)
    frame.to_csv("results/lookback_validation.csv", index=False)
    print(frame.groupby(["model", "days"])[["rmse", "mae", "qlike", "fit_seconds", "inference_seconds"]].mean())


if __name__ == "__main__":
    main()
