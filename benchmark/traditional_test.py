"""Evaluate the frozen traditional settings on the prepared test folds."""

import argparse
from functools import partial
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from models.traditional import PREDICTION_FLOOR

from .forecast_results import CONFIG_FILENAMES, FAMILY_MODEL_SEEDS, SEEDS, TEST_YEARS, run_test
from .io import load_split
from .runner_options import add_years_argument, resolve_paths
from .traditional_pilot import MODELS, fit_and_evaluate_model


PRIMARY_MODEL_SEEDS = FAMILY_MODEL_SEEDS["traditional"]
STOCHASTIC_MODELS = ("RandomForest", "XGBoost")
ROBUSTNESS_MODEL_SEEDS = PRIMARY_MODEL_SEEDS | {name: SEEDS for name in STOCHASTIC_MODELS}


def model_size(model):
    """Count fitted values using a definition appropriate to each estimator."""
    if isinstance(model, Ridge):
        return model.coef_.size + 1, "regression coefficients plus intercept"
    if isinstance(model, RandomForestRegressor):
        return sum(tree.tree_.node_count for tree in model.estimators_), "Random Forest tree nodes"
    return len(model.get_booster().trees_to_dataframe()), "XGBoost tree nodes"


def evaluate(prepared, configs, config_hash, *, years=TEST_YEARS, model_seeds=PRIMARY_MODEL_SEEDS):
    runs, predictions = [], []
    for year in years:
        train = load_split(prepared, year, "train")
        test = load_split(prepared, year, "test")
        for name, trainer in MODELS:
            for seed in model_seeds[name]:
                settings = configs[name]
                if name in STOCHASTIC_MODELS:
                    settings = settings | {"random_state": seed}
                model, stats, forecast = fit_and_evaluate_model(name, partial(trainer, **settings), train, test)
                count, definition = model_size(model)
                keys = dict(fold=year, seed=seed)
                runs.append(dict(
                    **keys, split="test", **stats, **settings, config_sha256=config_hash,
                    parameters=count, parameter_definition=definition, model_size=count, size_definition=definition,
                    prediction_floor=None if isinstance(model, RandomForestRegressor) else PREDICTION_FLOOR,
                ))
                predictions.append(forecast.assign(**keys, model=name))
                print(f"Finished {name}, seed {seed}, fold {year}.", flush=True)
    return runs, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--configs", type=Path, default=Path("results") / CONFIG_FILENAMES["traditional"])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--multi-seed", action="store_true",
                        help="Run extra Random Forest and XGBoost seeds under traditional_seed_robustness")
    add_years_argument(parser)
    args = parser.parse_args()
    years, args.data, args.output = resolve_paths(parser, args)
    if args.multi_seed:
        output = args.output / "traditional_seed_robustness"
        run_test(output, "traditional", args.data, args.configs,
                 partial(evaluate, model_seeds=ROBUSTNESS_MODEL_SEEDS), model_seeds=ROBUSTNESS_MODEL_SEEDS, years=years if args.years is not None else None)
    else:
        run_test(args.output, "traditional", args.data, args.configs, evaluate, years=years if args.years is not None else None)


if __name__ == "__main__":
    main()
