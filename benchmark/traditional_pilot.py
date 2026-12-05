"""Score fixed traditional models on the 2021 fold's validation split."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
from threadpoolctl import threadpool_limits

from models.traditional import (
    SEED,
    predict_volatility,
    train_random_forest,
    train_ridge,
    train_xgboost,
)

from .baselines import score
from .environment import CPU_THREADS
from .io import load_split


MODELS = (
    ("RandomForest", train_random_forest),
    ("Ridge", train_ridge),
    ("XGBoost", train_xgboost),
)


def evaluate_model(name, trainer, train, split):
    """Return metrics and forecasts while discarding the fitted estimator."""
    _, stats, predictions = fit_and_evaluate_model(name, trainer, train, split)
    return stats, predictions


def fit_and_evaluate_model(name, trainer, train, split):
    """Fit and forecast on one CPU thread, timing each step with feature conversion."""
    with threadpool_limits(limits=CPU_THREADS):
        start = perf_counter()
        model = trainer(train)
        fit_seconds = perf_counter() - start

        start = perf_counter()
        forecast, clipped = predict_volatility(model, split)
        inference_seconds = perf_counter() - start

    stats = dict(
        model=name,
        **score(split["target"], forecast),
        fit_seconds=fit_seconds,
        inference_seconds=inference_seconds,
        clipped_count=int(clipped.sum()),
        clipped_fraction=float(clipped.mean()),
    )
    predictions = split["metadata"][["ticker", "date", "regime"]].assign(
        target=split["target"], forecast=forecast, clipped=clipped,
    )
    return model, stats, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    year = 2021
    train = load_split(args.data, year, "train")
    validation = load_split(args.data, year, "validation")
    rows = []
    for name, trainer in MODELS:
        stats, _ = evaluate_model(name, trainer, train, validation)
        rows.append(dict(fold=year, split="validation", seed=SEED, **stats))
    print(pd.DataFrame(rows).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
