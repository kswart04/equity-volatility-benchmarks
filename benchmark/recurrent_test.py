"""Evaluate the frozen LSTM and GRU settings on the prepared test folds."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from models.recurrent import GRUModel, LSTMModel

from .baselines import score
from .environment import CPU_THREADS
from .forecast_results import CONFIG_FILENAMES, SEEDS, TEST_YEARS, run_test
from .io import load_split
from .runner_options import add_years_argument, resolve_paths
from .transformer_pilot import make_loader, predict, train_model


MODELS = (LSTMModel, GRUModel)


def evaluate(prepared, configs, config_hash, *, years=TEST_YEARS, seeds=SEEDS):
    torch.set_num_threads(CPU_THREADS)
    runs, predictions = [], []
    for year in years:
        training = make_loader(load_split(prepared, year, "train"), shuffle=True)
        val = load_split(prepared, year, "validation")
        validation = make_loader(val, shuffle=False)
        validation_target = torch.from_numpy(val["target"])
        test = load_split(prepared, year, "test")
        test_loader = make_loader(test, shuffle=False)
        for model_type in MODELS:
            name = model_type.__name__
            settings = configs[name]
            for seed in seeds:
                model, stats = train_model(
                    model_type, training, validation, validation_target, seed=seed, **settings,
                )
                start = perf_counter()
                forecast = predict(model, test_loader).numpy()
                inference_seconds = perf_counter() - start

                keys = dict(fold=year, model=name, seed=seed)
                size = sum(p.numel() for p in model.parameters() if p.requires_grad)
                runs.append(dict(
                    **keys, **score(test["target"], forecast), **stats,
                    inference_seconds=inference_seconds,
                    parameters=size, parameter_definition="trainable tensor elements",
                    model_size=size, size_definition="trainable neural network parameters",
                    **settings, optimizer="Adam", loss="MSE", batch_size=training.batch_size,
                    max_epochs=50, patience=5, config_sha256=config_hash,
                ))
                predictions.append(test["metadata"][["ticker", "date", "regime"]].assign(
                    **keys, target=test["target"], forecast=forecast,
                ))
                print(f"Finished {name}, seed {seed}, fold {year}.", flush=True)
    return runs, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--configs", type=Path, default=Path("results") / CONFIG_FILENAMES["recurrent"])
    parser.add_argument("--output", type=Path, default=None)
    add_years_argument(parser)
    args = parser.parse_args()
    years, args.data, args.output = resolve_paths(parser, args)
    run_test(args.output, "recurrent", args.data, args.configs, evaluate, years=years if args.years is not None else None)


if __name__ == "__main__":
    main()
