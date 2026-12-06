"""Matched architecture screen on the first and last validation periods."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import pandas as pd
import torch

from models.volatility import DailyTransformer, PatchTransformer
from .ablation import measure
from .baselines import score
from .io import load_split
from .transformer_pilot import make_loader, predict, train_model

CONFIGS = {
    "tiny": (16, 2, 1, 32), "light": (32, 4, 1, 64), "base": (32, 4, 2, 64),
    "heads": (32, 8, 2, 64), "deep": (32, 4, 3, 64), "wide": (64, 4, 2, 128),
}
MODELS = {"daily": DailyTransformer, "patch": PatchTransformer}


def run(job):
    family, config, year, seed = job
    torch.set_num_threads(1)
    train = load_split("data/prepared", year + 1, "train")
    val = load_split("data/prepared", year + 1, "validation")
    loader = make_loader(train, True)
    loader.sampler.generator = torch.Generator().manual_seed(seed)
    validation = make_loader(val, False)
    x, ticker, target = validation.dataset.tensors
    width, heads, layers, hidden = CONFIGS[config]
    factory = partial(MODELS[family], width=width, heads=heads, layers=layers, hidden=hidden)
    model, stats = train_model(factory, loader, validation, target, seed=seed,
                               learning_rate=0.001 if family == "daily" else 0.0003)
    prediction = predict(model, validation).numpy()
    with torch.inference_mode():
        metrics = measure(lambda n: model(x[:n], ticker[:n]), target)
    row = dict(family=family, config=config, year=year, seed=seed, **metrics, **stats,
               seconds_per_epoch=stats["fit_seconds"]/stats["epochs"],
               parameters=sum(p.numel() for p in model.parameters()))
    for regime, group in val["metadata"].groupby("regime"):
        row[regime] = score(val["target"][group.index], prediction[group.index])["rmse"]
    print(family, config, year, seed, flush=True)
    return row


def main():
    jobs = product(MODELS, CONFIGS, (2020, 2023), (576, 577, 578))
    with ProcessPoolExecutor(max_workers=4) as pool:
        frame = pd.DataFrame(list(pool.map(run, jobs)))
    frame.to_csv(Path("results/architecture_validation.csv"), index=False)


if __name__ == "__main__":
    main()
