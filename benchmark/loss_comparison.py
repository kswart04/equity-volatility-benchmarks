"""Compare patch training objectives on matched validation splits."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.volatility import PatchTransformer
from .baselines import score
from .io import load_split
from .transformer_pilot import fit, make_loader


def qlike(prediction, target):
    """QLIKE on variances with the same floor as the benchmark scorer."""
    ratio = target.square().clamp_min(1e-12) / prediction.square().clamp_min(1e-12)
    return (ratio - ratio.log() - 1).mean()


def matched_garch(split, forecasts):
    keys = ["ticker", "date"]
    indexed = forecasts.set_index(keys)
    requested = pd.MultiIndex.from_frame(split["metadata"][keys])
    if not indexed.index.is_unique or not requested.is_unique:
        raise ValueError("Duplicate stock-date keys")
    aligned = indexed.loc[requested]
    np.testing.assert_allclose(aligned.target, split["target"], rtol=1e-6)
    return score(split["target"], aligned.garch)


def main():
    torch.set_num_threads(1)
    root = Path("data/prepared")
    baseline = pd.read_csv(root / "baselines/predictions.csv", parse_dates=["date"])
    rows = []
    for year in range(2020, 2024):
        training = make_loader(load_split(root, year + 1, "train"), True)
        split = load_split(root, year + 1, "validation")
        validation = make_loader(split, False)
        target = torch.from_numpy(split["target"])
        forecasts = baseline.query("fold == @year + 1 and split == 'validation'")
        rows.append(dict(year=year, model="GARCH", objective="baseline", **matched_garch(split, forecasts)))
        for seed in (576, 577, 578):
            for name, loss in (("MSE", torch.nn.functional.mse_loss), ("QLIKE", qlike)):
                # A common validation MSE rule isolates the effect of the training loss.
                run = fit(PatchTransformer, training, validation, target, learning_rate=0.0003,
                          seed=seed, training_loss=loss)
                rows.append(dict(year=year, objective=name, seed=seed, **run))
                print(year, seed, name, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv("results/loss_validation.csv", index=False)
    print(frame.groupby(["year", "objective"])[["mae", "rmse", "qlike"]].mean())


if __name__ == "__main__":
    main()
