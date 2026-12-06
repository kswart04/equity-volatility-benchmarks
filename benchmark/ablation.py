"""First-fold validation study. Run python -m benchmark.ablation."""
from functools import partial
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from models.volatility import PatchTransformer
from .baselines import score
from .io import load_split
from .transformer_pilot import make_loader, train_model


def ridge_inputs(split):
    x = split["x"].reshape(len(split["x"]), -1)
    return np.column_stack((x, np.eye(10)[split["ticker_id"]], np.ones(len(x))))


def ridge(train):
    x = ridge_inputs(train)
    penalty = np.eye(x.shape[1])
    penalty[-1, -1] = 0
    return np.linalg.solve(x.T @ x + penalty, x.T @ train["target"])


def measure(predict, target):
    times = {}
    for size in (1, 64):
        predict(size)
        elapsed = []
        for _ in range(31):
            start = perf_counter()
            predict(size)
            elapsed.append(perf_counter() - start)
        times[f"batch_{size}_ms"] = median(elapsed) * 1000
    return {**score(target, predict(len(target))), **times}


def main():
    torch.set_num_threads(1)
    train = load_split("data/prepared", 2021, "train")
    val = load_split("data/prepared", 2021, "validation")
    x, ticker, target = (torch.from_numpy(val[k]) for k in ("x", "ticker_id", "target"))
    start = perf_counter()
    weights = ridge(train)
    seconds = perf_counter() - start
    design = ridge_inputs(val)
    rows = [dict(model="ridge", parameters=len(weights), fit_seconds=seconds,
                 **measure(lambda n: np.maximum(design[:n] @ weights, 1e-6), target))]
    for width in (1, 5):
        for attention in (False, True):
            factory = partial(PatchTransformer, patch_size=width, attention=attention)
            for seed in (576, 577, 578):
                training = make_loader(train, True)
                training.generator = torch.Generator().manual_seed(seed)
                training.sampler.generator = training.generator
                model, stats = train_model(factory, training, make_loader(val, False), target,
                                           learning_rate=0.0003, seed=seed)
                model.eval()
                with torch.inference_mode():
                    metrics = measure(lambda n: model(x[:n], ticker[:n]), target)
                rows.append(dict(model=f"{width}d_attention_{attention}", seed=seed,
                                 parameters=sum(p.numel() for p in model.parameters()),
                                 seconds_per_epoch=stats["fit_seconds"]/stats["epochs"], **stats, **metrics))
                print(rows[-1]["model"], seed, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv("results/ablation_validation.csv", index=False)
    print(frame.groupby("model").mean().T.to_string())


if __name__ == "__main__":
    main()
