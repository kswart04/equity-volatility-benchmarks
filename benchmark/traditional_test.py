"""Evaluate the frozen traditional settings on the prepared test folds."""

import argparse
from functools import partial
import json
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from models.traditional import PREDICTION_FLOOR, SEED

from .io import load_split, sha256
from .recurrent_test import TEST_YEARS, benchmark_environment, write_test_results
from .traditional_pilot import MODELS, fit_and_evaluate_model


def model_size(model):
    """Count fitted values using a definition appropriate to each estimator."""
    if isinstance(model, Ridge):
        return model.coef_.size + 1, "coefficients plus intercept"
    if isinstance(model, RandomForestRegressor):
        return sum(tree.tree_.node_count for tree in model.estimators_), "tree thresholds and leaf values"
    return len(model.get_booster().trees_to_dataframe()), "tree thresholds and leaf values"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--configs", type=Path, default=Path("results/selected_model_configs.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    configs = json.loads(args.configs.read_text(encoding="utf-8"))["traditional"]
    environment = benchmark_environment(("numpy", "pandas", "scikit-learn", "xgboost", "threadpoolctl"))
    config_hash = sha256(args.configs)
    runs, predictions = [], []
    for year in TEST_YEARS:
        train = load_split(args.data, year, "train")
        test = load_split(args.data, year, "test")
        for name, trainer in MODELS:
            settings = configs[name]
            model, stats, forecast = fit_and_evaluate_model(name, partial(trainer, **settings), train, test)
            count, definition = model_size(model)
            keys = dict(fold=year, seed=SEED)
            runs.append(dict(
                **keys, split="test", **stats, **settings, config_sha256=config_hash, **environment,
                parameters=count, parameter_definition=definition,
                prediction_floor=None if isinstance(model, RandomForestRegressor) else PREDICTION_FLOOR,
            ))
            predictions.append(forecast.assign(**keys, model=name))
            print(year, name, flush=True)

    write_test_results(args.output, "traditional", runs, predictions)


if __name__ == "__main__":
    main()
