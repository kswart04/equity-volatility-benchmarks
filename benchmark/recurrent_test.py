"""Evaluate the frozen LSTM and GRU settings on the prepared test folds."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import pandas as pd
import torch

from models.recurrent import GRUModel, LSTMModel

from .baselines import score
from .io import load_split, sha256, stage_result_files
from .transformer_pilot import make_loader, predict, train_model


TEST_YEARS = (2021, 2022, 2023, 2024)
SEEDS = (576, 577, 578)
CPU_THREADS = 1
PREDICTION_COLUMNS = ["ticker", "date", "regime", "fold", "model", "seed", "target", "forecast"]


def benchmark_environment(packages):
    """Identify the local hardware and package versions for timing comparisons."""
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass

    return dict(
        cpu=cpu,
        cpu_threads=CPU_THREADS,
        logical_cpus=os.cpu_count(),
        platform=platform.platform(),
        python_version=platform.python_version(),
        **{f"{name.replace('-', '_')}_version": version(name) for name in packages},
    )


def write_test_results(output, prefix, runs, predictions):
    """Write per-run and grouped metrics alongside ordered, compatible forecasts."""
    frame = pd.concat(predictions, ignore_index=True)
    groups = []
    for dimension in ("ticker", "regime"):
        for (year, model, seed, label), rows in frame.groupby(["fold", "model", "seed", dimension]):
            stats = dict(fold=year, model=model, seed=seed, dimension=dimension, group=label,
                         **score(rows["target"], rows["forecast"]))
            if "clipped" in rows:
                stats.update(split="test", clipped_count=int(rows["clipped"].sum()),
                             clipped_fraction=float(rows["clipped"].mean()))
            groups.append(stats)

    tables = {
        f"{prefix}_test_runs.csv": pd.DataFrame(runs),
        f"{prefix}_test_predictions.csv.gz": frame[PREDICTION_COLUMNS],
        f"{prefix}_test_groups.csv": pd.DataFrame(groups),
    }
    with stage_result_files(output, tables) as staged:
        for name, table in tables.items():
            table.to_csv(staged[name], index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--configs", type=Path, default=Path("results/selected_model_configs.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    configs = json.loads(args.configs.read_text(encoding="utf-8"))["recurrent"]
    environment = benchmark_environment(("numpy", "pandas", "torch"))
    config_hash = sha256(args.configs)
    torch.set_num_threads(CPU_THREADS)
    runs, predictions = [], []
    for year in TEST_YEARS:
        training = make_loader(load_split(args.data, year, "train"), shuffle=True)
        val = load_split(args.data, year, "validation")
        validation = make_loader(val, shuffle=False)
        validation_target = torch.from_numpy(val["target"])
        test = load_split(args.data, year, "test")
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
                print(year, name, seed, flush=True)

    write_test_results(args.output, "recurrent", runs, predictions)


if __name__ == "__main__":
    main()
