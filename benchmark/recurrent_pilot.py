"""Select recurrent and traditional settings on the first fold's validation data."""

import argparse
from functools import partial
from pathlib import Path

import pandas as pd
import torch

from models.recurrent import GRUModel, LSTMModel
from models.traditional import SEED

from .io import load_split, stage_result_files, write_json
from .traditional_pilot import MODELS as TRADITIONAL_MODELS, evaluate_model
from .transformer_pilot import fit, make_loader


FOLD = 2021
RECURRENT_GRID = ((0.001, 0.1), (0.001, 0.2), (0.0003, 0.1), (0.0003, 0.2))
TRADITIONAL_GRIDS = {
    "RandomForest": (
        "max_depth", (4, 8, 12),
        dict(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=1),
    ),
    "Ridge": ("alpha", (0.1, 1.0, 10.0), {}),
    "XGBoost": (
        "max_depth", (3, 4, 6),
        dict(n_estimators=200, learning_rate=0.05, subsample=0.8,
             objective="reg:squarederror", random_state=SEED, n_jobs=1),
    ),
}


def select_by_rmse(candidates):
    """Mark one winner per model, breaking ties in grid order."""
    winner = min(candidates, key=lambda row: row["rmse"])
    for row in candidates:
        row["selected"] = row is winner
    return winner


def search_recurrent(train, validation):
    training = make_loader(train, shuffle=True)
    validation_loader = make_loader(validation, shuffle=False)
    target = torch.from_numpy(validation["target"])
    rows, selected = [], {}
    for model in (LSTMModel, GRUModel):
        candidates = []
        for learning_rate, dropout in RECURRENT_GRID:
            settings = dict(learning_rate=learning_rate, dropout=dropout, lookback=20)
            stats = fit(model, training, validation_loader, target, seed=SEED, **settings)
            candidates.append(dict(fold=FOLD, split="validation", seed=SEED, **stats, **settings))
            print(f"{model.__name__} lr={learning_rate:g} dropout={dropout:g} "
                  f"validation RMSE={stats['rmse']:.6f}", flush=True)
        winner = select_by_rmse(candidates)
        selected[model.__name__] = {parameter: winner[parameter] for parameter in settings}
        rows.extend(candidates)
    return rows, selected


def search_traditional(train, validation):
    rows, selected = [], {}
    for name, trainer in TRADITIONAL_MODELS:
        parameter, values, fixed = TRADITIONAL_GRIDS[name]
        candidates = []
        for value in values:
            settings = fixed | {parameter: value}
            stats, _ = evaluate_model(name, partial(trainer, **settings), train, validation)
            candidates.append(dict(fold=FOLD, split="validation", seed=SEED, **stats, **settings))
            print(f"{name} {parameter}={value:g} validation RMSE={stats['rmse']:.6f}", flush=True)
        winner = select_by_rmse(candidates)
        selected[name] = fixed | {parameter: winner[parameter]}
        rows.extend(candidates)
    return rows, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    train = load_split(args.data, FOLD, "train")
    validation = load_split(args.data, FOLD, "validation")
    recurrent_rows, recurrent = search_recurrent(train, validation)
    traditional_rows, traditional = search_traditional(train, validation)
    pilot_rows = [
        row for row in recurrent_rows
        if (row["learning_rate"], row["dropout"]) == RECURRENT_GRID[0]
    ]
    selection = {
        "selection": {
            "fold": FOLD, "split": "validation", "seed": SEED, "metric": "rmse",
            "training_years": [2018, 2019], "validation_year": 2020,
        },
        "recurrent": recurrent,
        "traditional": traditional,
    }
    tables = {
        "recurrent_pilot_2021.csv": pilot_rows,
        "recurrent_validation_search_2021.csv": recurrent_rows,
        "traditional_validation_search_2021.csv": traditional_rows,
    }
    config_file = "selected_model_configs.json"
    with stage_result_files(args.output, (*tables, config_file)) as staged:
        for name, rows in tables.items():
            pd.DataFrame(rows).to_csv(staged[name], index=False)
        write_json(staged[config_file], selection)


if __name__ == "__main__":
    main()
