"""Evaluate frozen Transformer configurations with python -m benchmark.transformer_test."""
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from models.volatility import DailyTransformer, PatchTransformer
from .baselines import score
from .forecast_results import SEEDS, TEST_YEARS
from .io import load_split
from .transformer_pilot import make_loader, predict, train_model


def main():
    torch.set_num_threads(1)
    root = Path("data/prepared")
    runs, predictions = [], []
    for year in TEST_YEARS:
        train = make_loader(load_split(root, year, "train"), True)
        val = load_split(root, year, "validation")
        validation = make_loader(val, False)
        test = load_split(root, year, "test")
        loader = make_loader(test, False)
        for model_type, lr in ((DailyTransformer, 0.001), (PatchTransformer, 0.0003)):
            for seed in SEEDS:
                model, stats = train_model(model_type, train, validation, torch.from_numpy(val["target"]),
                                           learning_rate=lr, dropout=0.1, seed=seed)
                start = perf_counter()
                forecast = predict(model, loader).numpy()
                seconds = perf_counter() - start
                keys = dict(fold=year, model=model_type.__name__, seed=seed)
                runs.append(dict(**keys, **score(test["target"], forecast), **stats,
                                 inference_seconds=seconds, parameters=sum(p.numel() for p in model.parameters()),
                                 learning_rate=lr, dropout=0.1))
                predictions.append(test["metadata"][["ticker", "date", "regime"]].assign(
                    **keys, target=test["target"], forecast=forecast))
                print(year, model_type.__name__, seed, flush=True)
    output = Path("results")
    pd.DataFrame(runs).to_csv(output / "transformer_test_runs.csv", index=False)
    frame = pd.concat(predictions, ignore_index=True)
    frame.to_csv(output / "transformer_test_predictions.csv.gz", index=False)
    groups = []
    for dimension in ("ticker", "regime"):
        for (year, model, seed, label), rows in frame.groupby(["fold", "model", "seed", dimension]):
            groups.append(dict(fold=year, model=model, seed=seed, dimension=dimension,
                               group=label, **score(rows.target, rows.forecast)))
    pd.DataFrame(groups).to_csv(output / "transformer_test_groups.csv", index=False)


if __name__ == "__main__":
    main()
