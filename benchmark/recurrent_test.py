"""Evaluate the frozen LSTM and GRU settings on the prepared test folds."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from models.recurrent import GRUModel, LSTMModel

from .baselines import score
from .forecast_results import CPU_THREADS, SEEDS, TEST_YEARS, benchmark_environment, run_test
from .io import load_split
from .transformer_pilot import make_loader, predict, train_model


def evaluate(prepared, configs, config_hash):
    environment = benchmark_environment(("numpy", "pandas", "torch"))
    torch.set_num_threads(CPU_THREADS)
    runs, predictions = [], []
    for year in TEST_YEARS:
        training = make_loader(load_split(prepared, year, "train"), shuffle=True)
        val = load_split(prepared, year, "validation")
        validation = make_loader(val, shuffle=False)
        validation_target = torch.from_numpy(val["target"])
        test = load_split(prepared, year, "test")
        test_loader = make_loader(test, shuffle=False)
        for model_type in (LSTMModel, GRUModel):
            name = model_type.__name__
            settings = configs[name]
            for seed in SEEDS:
                model, stats = train_model(
                    model_type, training, validation, validation_target, seed=seed, **settings,
                )
                start = perf_counter()
                forecast = predict(model, test_loader).numpy()
                inference_seconds = perf_counter() - start

                keys = dict(fold=year, model=name, seed=seed)
                runs.append(dict(
                    **keys, **score(test["target"], forecast), **stats,
                    inference_seconds=inference_seconds,
                    parameters=sum(parameter.numel() for parameter in model.parameters()),
                    parameter_definition="trainable tensor elements",
                    **settings, optimizer="Adam", loss="MSE", batch_size=training.batch_size,
                    max_epochs=50, patience=5, config_sha256=config_hash, **environment,
                ))
                predictions.append(test["metadata"][["ticker", "date", "regime"]].assign(
                    **keys, target=test["target"], forecast=forecast,
                ))
                print(f"Finished {name}, seed {seed}, fold {year}.", flush=True)
    return runs, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--configs", type=Path, default=Path("results/selected_model_configs.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_test(args.output, "recurrent", args.data, args.configs, evaluate)


if __name__ == "__main__":
    main()
