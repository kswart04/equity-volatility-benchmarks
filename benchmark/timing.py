"""Time all nine models sequentially on one CPU thread using the frozen settings."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from threadpoolctl import threadpool_limits

from models.traditional import SEED

from . import recurrent_test, traditional_test, transformer_test
from .baselines import BASELINE_MODELS, BASELINE_PACKAGES, evaluate_baselines
from .data import TEST_YEARS
from .environment import CPU_THREADS, benchmark_environment
from .forecast_results import CONFIG_FILENAMES, FAMILY_MODEL_SEEDS, FAMILY_PACKAGES
from .io import sha256, write_json


RUNNERS = {"transformer": transformer_test.evaluate, "recurrent": recurrent_test.evaluate,
           "traditional": traditional_test.evaluate}
TIMING_COLUMNS = ["fold", "model", "seed", "samples", "fit_seconds", "inference_seconds",
                  "fitted_models", "model_size", "size_definition"]


def run_timing(prepared, output, years):
    if output.exists():
        raise FileExistsError(f"Timing output already exists: {output}. Choose a fresh output directory.")
    started_at = datetime.now(timezone.utc).isoformat()
    dataset = prepared / "manifest.json"
    dataset_hash = sha256(dataset)
    config_dir = Path(__file__).resolve().parents[1] / "results"
    config_bytes = {name: (config_dir / name).read_bytes() for name in set(CONFIG_FILENAMES.values())}
    config_hashes = {name: hash_bytes(content).hexdigest() for name, content in config_bytes.items()}
    rows = []
    with threadpool_limits(limits=CPU_THREADS):
        _, _, statistical_runs = evaluate_baselines(prepared, years=years)
        rows.extend(statistical_runs)
        for family, evaluate in RUNNERS.items():
            name = CONFIG_FILENAMES[family]
            configs = json.loads(config_bytes[name])[family]
            kwargs = {"seeds": (SEED,)} if family != "traditional" else {}
            learned_runs, _ = evaluate(prepared, configs, config_hashes[name], years=years, **kwargs)
            rows.extend(dict(row, fitted_models=1) for row in learned_runs)
    if sha256(dataset) != dataset_hash:
        raise ValueError("Prepared dataset manifest changed during timing")

    runs = pd.DataFrame(rows)[TIMING_COLUMNS].sort_values(["fold", "model"])
    runs["seed"] = runs.seed.astype("Int64")
    models = {*BASELINE_MODELS, *(model for family in FAMILY_MODEL_SEEDS.values() for model in family)}
    expected = {(fold, model) for fold in years for model in models}
    if len(runs) != len(expected) or set(zip(runs.fold, runs.model)) != expected:
        raise ValueError("Timing results do not cover all nine models in every requested fold")
    grouped = runs.groupby(["model", "size_definition"])
    summary = grouped.agg(folds=("fold", "size"), mean_fit_seconds=("fit_seconds", "mean"),
                          mean_inference_seconds=("inference_seconds", "mean"), model_size=("model_size", "mean"))
    summary = summary.reset_index()[["model", "folds", "mean_fit_seconds", "mean_inference_seconds",
                                     "model_size", "size_definition"]]
    packages = set(BASELINE_PACKAGES).union(*FAMILY_PACKAGES.values())
    environment = dict(benchmark_environment(sorted(packages)), folds=list(years), learned_model_seed=SEED,
                       started_at_utc=started_at, completed_at_utc=datetime.now(timezone.utc).isoformat(),
                       prepared_manifest_sha256=dataset_hash, configuration_sha256=config_hashes)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "timing"
        staged.mkdir()
        runs.to_csv(staged / "timing_runs.csv", index=False)
        summary.to_csv(staged / "timing_summary.csv", index=False)
        write_json(staged / "timing_environment.json", environment)
        staged.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("results/timing-rerun"))
    parser.add_argument("--fold", type=int, choices=TEST_YEARS, help="Time one fold. Defaults to all four folds.")
    args = parser.parse_args()
    years = (args.fold,) if args.fold is not None else TEST_YEARS
    summary = run_timing(args.data, args.output, years)
    print(summary.to_string(index=False, na_rep="N/A"))
    print(f"Saved timing measurements and environment to {args.output}")


if __name__ == "__main__":
    main()
