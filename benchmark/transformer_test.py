"""Evaluate frozen Transformer configurations with python -m benchmark.transformer_test."""
import argparse
from pathlib import Path
from time import perf_counter

import torch

from models.volatility import DailyTransformer, PatchTransformer
from .baselines import score
from .environment import CPU_THREADS
from .forecast_results import CONFIG_FILENAMES, SEEDS, TEST_YEARS, run_test
from .io import load_split
from .runner_options import add_years_argument, resolve_paths
from .transformer_pilot import make_loader, predict, train_model


def evaluate(prepared, configs, config_hash, *, years=TEST_YEARS, seeds=SEEDS):
    torch.set_num_threads(CPU_THREADS)
    runs, predictions = [], []
    for year in years:
        train = make_loader(load_split(prepared, year, "train"), True)
        val = load_split(prepared, year, "validation")
        validation = make_loader(val, False)
        validation_target = torch.from_numpy(val["target"])
        test = load_split(prepared, year, "test")
        loader = make_loader(test, False)
        for model_type in (DailyTransformer, PatchTransformer):
            name = model_type.__name__
            settings = configs[name]
            for seed in seeds:
                model, stats = train_model(model_type, train, validation, validation_target, seed=seed, **settings)
                start = perf_counter()
                forecast = predict(model, loader).numpy()
                seconds = perf_counter() - start
                keys = dict(fold=year, model=name, seed=seed)
                size = sum(p.numel() for p in model.parameters() if p.requires_grad)
                runs.append(dict(**keys, **score(test["target"], forecast), **stats,
                                 inference_seconds=seconds, parameters=size, model_size=size,
                                 size_definition="trainable neural network parameters",
                                 **settings, config_sha256=config_hash))
                predictions.append(test["metadata"][["ticker", "date", "regime"]].assign(
                    **keys, target=test["target"], forecast=forecast))
                print(f"Finished {name}, seed {seed}, fold {year}.", flush=True)
    return runs, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--configs", type=Path, default=Path("results") / CONFIG_FILENAMES["transformer"])
    parser.add_argument("--output", type=Path, default=None)
    add_years_argument(parser)
    args = parser.parse_args()
    years, args.data, args.output = resolve_paths(parser, args)
    run_test(args.output, "transformer", args.data, args.configs, evaluate, years=years if args.years is not None else None)


if __name__ == "__main__":
    main()
