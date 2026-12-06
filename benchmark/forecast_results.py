"""Track, publish, and verify held-out forecasts across model families."""

from datetime import datetime, timezone
from hashlib import sha256 as hash_bytes
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4
import warnings

from filelock import FileLock
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from models.traditional import SEED as TRADITIONAL_SEED

from .baselines import score
from .data import TEST_YEARS
from .environment import CPU_THREADS, benchmark_environment
from .io import sha256, stage_result_files, write_json
from .runner_options import checked_years


SEEDS = (576, 577, 578)
PREDICTION_COLUMNS = ["ticker", "date", "regime", "fold", "model", "seed", "target", "forecast"]
RUN_KEYS = ["model", "seed", "fold"]
METRICS = ["mae", "rmse", "qlike"]
FAMILY_MODEL_SEEDS = {
    "transformer": {"DailyTransformer": SEEDS, "PatchTransformer": SEEDS},
    "recurrent": {"LSTMModel": SEEDS, "GRUModel": SEEDS},
    "traditional": {name: (TRADITIONAL_SEED,) for name in ("RandomForest", "Ridge", "XGBoost")},
}
CONFIG_FILENAMES = {
    "transformer": "selected_transformer_configs.json",
    "recurrent": "selected_model_configs.json",
    "traditional": "selected_model_configs.json",
}
FAMILY_PACKAGES = {
    "transformer": ("torch", "threadpoolctl"),
    "recurrent": ("torch", "threadpoolctl"),
    "traditional": ("scipy", "scikit-learn", "xgboost", "threadpoolctl"),
}
ARCHIVE_ROOT = Path(".test_runs")


def validate_test_runs(forecasts, runs, required_model_seeds, *, years=TEST_YEARS):
    """Check the fixed test schedule and match the predictions to the run logs."""
    years = checked_years(years)
    prediction_keys = [*RUN_KEYS, "ticker", "date"]
    if not set(prediction_keys).issubset(forecasts.columns) or forecasts[prediction_keys].isna().any(axis=None):
        raise ValueError("Predictions contain missing model, seed, or forecast keys")
    if not set(RUN_KEYS).issubset(runs.columns) or runs[RUN_KEYS].isna().any(axis=None) or runs.duplicated(RUN_KEYS).any():
        raise ValueError("Run logs require unique, complete model, seed, and fold keys")

    logged_runs = set(runs[RUN_KEYS].itertuples(index=False, name=None))
    expected_runs = {(model, seed, year) for model, seeds in required_model_seeds.items()
                     for seed in seeds for year in years}
    if missing := expected_runs - logged_runs:
        raise ValueError(f"Missing required experiment runs: {sorted(missing, key=repr)}")
    if extra := logged_runs - expected_runs:
        raise ValueError(f"Unexpected experiment runs: {sorted(extra, key=repr)}")

    forecast_runs = set(forecasts[RUN_KEYS].drop_duplicates().itertuples(index=False, name=None))
    missing_runs = logged_runs - forecast_runs
    extra_runs = forecast_runs - logged_runs
    if missing_runs or extra_runs:
        raise ValueError(
            f"Prediction runs differ from run logs: missing {sorted(missing_runs, key=repr)}, "
            f"extra {sorted(extra_runs, key=repr)}"
        )


def validate_metrics(rows, description):
    if not set(METRICS).issubset(rows.columns):
        raise ValueError(f"{description} must contain MAE, RMSE, and QLIKE")
    values = rows[METRICS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{description} must contain finite MAE, RMSE, and QLIKE")


def result_names(family):
    return tuple(f"{family}_test_{suffix}" for suffix in ("runs.csv", "predictions.csv.gz", "groups.csv"))


def previous_run(output, family, manifest):
    if manifest is not None and manifest["status"] != "complete":
        previous = manifest.get("previous_completed_run")
    else:
        earlier = manifest or {}
        previous = {"run_id": earlier.get("run_id"), "archive_directory": earlier.get(
            "archive_directory", (ARCHIVE_ROOT / family / "legacy").as_posix())}
    if previous and ((output / previous["archive_directory"]).is_dir()
                     or all((output / name).is_file() for name in result_names(family))):
        return previous
    return None


def archive_previous(output, family, previous, old_manifest, manifest_name):
    """Copy pre-tracking results before replacing the standard filenames."""
    archive = output / previous["archive_directory"]
    if archive.exists():
        return
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive.parent) as temporary:
        staged = Path(temporary) / "results"
        staged.mkdir()
        for name in result_names(family):
            copyfile(output / name, staged / name)
        if old_manifest and old_manifest["status"] == "complete":
            write_json(staged / manifest_name, old_manifest)
        staged.rename(archive)


def save_manifest(output, manifest_name, manifest):
    with stage_result_files(output, (manifest_name,)) as staged:
        write_json(staged[manifest_name], manifest)


def run_test(output, family, prepared, config_path, evaluate, *, model_seeds=None, years=None):
    """Publish standard filenames only after the new run has a complete archive."""
    explicit_years = years is None or tuple(years) != TEST_YEARS
    years = checked_years(years)
    output.mkdir(parents=True, exist_ok=True)
    manifest_name = f"{family}_test_manifest.json"
    with FileLock(str(output / f".{family}_test.lock"), timeout=0):
        old_manifest = read_manifest(output / manifest_name)
        previous = previous_run(output, family, old_manifest)
        if model_seeds is None:
            model_seeds = FAMILY_MODEL_SEEDS[family]
        run_id = uuid4().hex
        archive_directory = ARCHIVE_ROOT / family / run_id
        manifest = {
            "schema_version": 2, "family": family, "run_id": run_id, "status": "running",
            "started_at_utc": datetime.now(timezone.utc).isoformat(), "completed_at_utc": None,
            "models": list(model_seeds), "folds": list(years),
            "seeds": sorted({seed for seeds in model_seeds.values() for seed in seeds}),
            "seeds_by_model": {model: list(seeds) for model, seeds in model_seeds.items()},
            "archive_directory": archive_directory.as_posix(), "previous_completed_run": previous,
        }
        save_manifest(output, manifest_name, manifest)
        print(f"Started {family} test run {run_id}.", flush=True)

        try:
            if previous:
                archive_previous(output, family, previous, old_manifest, manifest_name)
            dataset = prepared / "manifest.json"
            config_bytes = config_path.read_bytes()
            manifest["prepared_manifest_sha256"] = sha256(dataset)
            manifest["config_sha256"] = hash_bytes(config_bytes).hexdigest()
            environment = benchmark_environment(("numpy", "pandas", "filelock", *FAMILY_PACKAGES[family]))
            manifest["environment"] = environment
            configs = json.loads(config_bytes)[family]
            manifest["selected_configs"] = configs
            save_manifest(output, manifest_name, manifest)

            with threadpool_limits(limits=CPU_THREADS):
                runs, predictions = evaluate(prepared, configs, manifest["config_sha256"],
                                             **({"years": years} if explicit_years else {}))
            run_log = pd.DataFrame(runs).assign(run_id=run_id, **environment)
            if not predictions:
                raise ValueError(f"The {family} evaluation produced no forecasts")
            forecasts = pd.concat(predictions, ignore_index=True)
            validate_test_runs(forecasts, run_log, model_seeds, years=years)
            validate_metrics(run_log, f"{family} run logs")
            tables = build_test_tables(family, run_log, forecasts)
            archive = output / archive_directory
            archive.mkdir(parents=True)
            for name, table in tables.items():
                table.to_csv(archive / name, index=False)
            if sha256(dataset) != manifest["prepared_manifest_sha256"]:
                raise ValueError("Prepared dataset manifest changed during training")
            complete = dict(manifest, status="complete", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                            files_sha256={name: sha256(archive / name) for name in tables})
            write_json(archive / manifest_name, complete)
            with stage_result_files(output, (*tables, manifest_name)) as staged:
                for name in tables:
                    copyfile(archive / name, staged[name])
                write_json(staged[manifest_name], complete)
        except (Exception, KeyboardInterrupt) as error:
            manifest["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            save_manifest(output, manifest_name, manifest)
            raise
        print(f"Completed {family} test run {run_id}. Results saved to {output}.", flush=True)


def build_test_tables(family, run_log, frame):
    """Build the per-run metrics, grouped metrics, and dated forecasts."""
    groups = []
    for dimension in ("ticker", "regime"):
        for (year, model, seed, label), rows in frame.groupby(["fold", "model", "seed", dimension]):
            stats = dict(fold=year, model=model, seed=seed, dimension=dimension, group=label,
                         **score(rows["target"], rows["forecast"]))
            if "clipped" in rows:
                stats.update(split="test", clipped_count=int(rows["clipped"].sum()),
                             clipped_fraction=float(rows["clipped"].mean()))
            groups.append(stats)

    groups = pd.DataFrame(groups)
    validate_metrics(groups, f"{family} grouped results")
    return dict(zip(result_names(family), (run_log, frame[PREDICTION_COLUMNS], groups), strict=True))


def read_manifest(path):
    try:
        manifest = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise ValueError(f"Invalid experiment manifest: {path}") from error
    if not isinstance(manifest, dict) or not {"status", "run_id"}.issubset(manifest):
        raise ValueError(f"Experiment manifest is missing status or run ID: {path}")
    return manifest


def read_test_manifest(results, family, *, years=None):
    manifest = read_manifest(results / f"{family}_test_manifest.json")
    if manifest is None:
        return None
    if manifest["status"] != "complete":
        previous = manifest.get("previous_completed_run")
        earlier = f" Earlier results are under {previous['archive_directory']}." if previous else ""
        raise ValueError(
            f"The {family} test run {manifest['run_id']} is incomplete ({manifest['status']}). "
            f"Wait for it to finish or rerun python -m benchmark.{family}_test.{earlier}"
        )
    required = {"prepared_manifest_sha256", "config_sha256", "files_sha256"}
    if manifest.get("schema_version") == 2:
        required.update(("started_at_utc", "completed_at_utc", "environment", "archive_directory", "selected_configs"))
        model_seeds = FAMILY_MODEL_SEEDS[family]
        recorded_years = checked_years(manifest.get("folds", ()))
        expected_years = checked_years(years) if years is not None else recorded_years
        expected = {"models": set(model_seeds), "folds": set(expected_years),
                    "seeds": {seed for seeds in model_seeds.values() for seed in seeds}}
        if manifest.get("family") != family or any(
            not isinstance(manifest.get(key), list) or set(manifest[key]) != values
            for key, values in expected.items()
        ):
            raise ValueError(f"The {family} test manifest does not match the required model, fold, and seed schedule")
        if "seeds_by_model" in manifest and manifest["seeds_by_model"] != {
            model: list(seeds) for model, seeds in model_seeds.items()
        }:
            raise ValueError(f"The {family} test manifest has an unexpected seed schedule by model")
    if any(not manifest.get(key) for key in required) or not isinstance(manifest["files_sha256"], dict):
        raise ValueError(f"The completed {family} test manifest is missing required metadata")
    return manifest


def load_test_tables(results, family, prepared, manifest):
    """Load the prediction and run files belonging to the recorded experiment."""
    if manifest is not None and sha256(prepared / "manifest.json") != manifest["prepared_manifest_sha256"]:
        raise ValueError(f"The {family} test run used a different prepared dataset")

    def read_table(suffix, compression=None):
        path = results / f"{family}_test_{suffix}"
        try:
            content = path.read_bytes()
        except FileNotFoundError as error:
            raise ValueError(f"Missing {family} experiment artifact: {path}") from error
        if manifest is not None and hash_bytes(content).hexdigest() != manifest["files_sha256"].get(path.name):
            raise ValueError(f"{path.name} differs from the completed {family} test run")
        return pd.read_csv(BytesIO(content), compression=compression)

    runs = read_table("runs.csv")
    if "run_id" in runs:
        if manifest is None:
            raise ValueError(f"The {family} run log requires its {family}_test_manifest.json")
        if not runs["run_id"].eq(manifest["run_id"]).all():
            raise ValueError(f"The {family} run log has a different run ID from its manifest")
    if manifest is not None:
        if manifest.get("schema_version") == 2 and "run_id" not in runs:
            raise ValueError(f"The {family} run log is missing its run ID")
        if "config_sha256" not in runs or not runs["config_sha256"].eq(manifest["config_sha256"]).all():
            raise ValueError(f"The {family} run log has a different configuration hash from its manifest")
    forecasts = read_table("predictions.csv.gz", compression="gzip")
    validate_test_runs(forecasts, runs, FAMILY_MODEL_SEEDS[family],
                       years=manifest.get("folds", TEST_YEARS) if manifest else TEST_YEARS)
    validate_metrics(read_table("groups.csv"), f"{family} grouped results")
    if manifest is None or manifest.get("schema_version") != 2:
        fields = ["start and completion timestamps"]
        if manifest is None:
            fields.extend(("run ID", "dataset manifest hash", "result file checksums"))
        if "config_sha256" not in runs and manifest is None:
            fields.append("configuration hash")
        if "cpu" not in runs or "platform" not in runs:
            fields.append("hardware and operating system")
        if "python_version" not in runs:
            fields.append("Python and package versions")
        if "device" not in runs:
            fields.append("execution device field")
        if "cpu_threads" not in runs:
            fields.append("thread count field")
        if family == "transformer" and "lookback" not in runs:
            fields.append("per-run lookback")
        warnings.warn(f"Legacy {family} results have no recorded {', '.join(fields)}.", stacklevel=2)
    return forecasts, runs
