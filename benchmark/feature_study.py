"""Retrain the original patch model with specified information withheld."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd
import torch

from models.volatility import PatchTransformer
from .baselines import score
from .io import load_split
from .transformer_pilot import make_loader, predict, train_model

MASKS = {"full": (), "no_volume": (2,), "no_returns": (0,), "no_volatility": (1,),
         "no_ticker": (), "volatility_only": (0, 2), "returns_only": (1, 2)}


def mask_inputs(split, condition):
    # Each split is loaded afresh. Zero represents the training mean after scaling.
    split["x"][:, :, list(MASKS[condition])] = 0
    if condition == "no_ticker":
        split["ticker_id"].fill(0)


def run(job):
    condition, year, seed = job
    torch.set_num_threads(1)
    train = load_split("data/prepared", year + 1, "train")
    val = load_split("data/prepared", year + 1, "validation")
    for split in (train, val):
        mask_inputs(split, condition)
    training = make_loader(train, True)
    validation = make_loader(val, False)
    model, stats = train_model(PatchTransformer, training, validation, torch.from_numpy(val["target"]),
                               seed=seed, learning_rate=0.0003)
    forecast = predict(model, validation).numpy()
    summary = dict(condition=condition, year=year, seed=seed, **stats, **score(val["target"], forecast))
    records = None
    if condition == "full":
        records = val["metadata"][["ticker", "date", "fold"]].assign(
            seed=seed, target=val["target"], forecast=forecast)
    print(condition, year, seed, flush=True)
    return summary, records


def main():
    jobs = product(MASKS, range(2020, 2024), (576, 577, 578))
    with ProcessPoolExecutor(max_workers=4) as pool:
        scores, predictions = zip(*pool.map(run, jobs))
    pd.DataFrame(scores).to_csv("results/feature_validation.csv", index=False)
    pd.concat([p for p in predictions if p is not None]).to_csv(
        "results/patch_validation.csv.gz", index=False, date_format="%Y-%m-%d")


if __name__ == "__main__":
    main()
