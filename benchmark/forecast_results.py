"""Publish and verify held-out forecasts from the traditional and recurrent runners."""

from hashlib import sha256 as hash_bytes
from importlib.metadata import version
from io import BytesIO
import json
import os
import platform
from uuid import uuid4

from filelock import FileLock
import pandas as pd

from .baselines import score
from .io import sha256, stage_result_files, write_json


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


def run_test(output, family, prepared, config_path, evaluate):
    """Track a test from startup through publication, leaving interrupted runs incomplete."""
    output.mkdir(parents=True, exist_ok=True)
    manifest_name = f"{family}_test_manifest.json"
    with FileLock(str(output / f".{family}_test.lock"), timeout=0):
        run_id = uuid4().hex
        manifest = {"run_id": run_id, "status": "running"}
        with stage_result_files(output, (manifest_name,)) as staged:
            write_json(staged[manifest_name], manifest)
        print(f"Started {family} test run {run_id}.", flush=True)

        dataset = prepared / "manifest.json"
        config_bytes = config_path.read_bytes()
        manifest["prepared_manifest_sha256"] = sha256(dataset)
        manifest["config_sha256"] = hash_bytes(config_bytes).hexdigest()
        configs = json.loads(config_bytes)[family]
        runs, predictions = evaluate(prepared, configs, manifest["config_sha256"])
        tables = build_test_tables(family, runs, predictions)
        with stage_result_files(output, (*tables, manifest_name)) as staged:
            for name, table in tables.items():
                table.to_csv(staged[name], index=False)
            if sha256(dataset) != manifest["prepared_manifest_sha256"]:
                raise ValueError("Prepared dataset manifest changed during training")
            manifest["files_sha256"] = {name: sha256(staged[name]) for name in tables}
            manifest["status"] = "complete"
            # The manifest is staged last so it only becomes visible after all CSVs are replaced.
            write_json(staged[manifest_name], manifest)
        print(f"Completed {family} test run {run_id}. Results saved to {output}.", flush=True)


def build_test_tables(family, runs, predictions):
    """Build the per-run metrics, grouped metrics, and dated forecasts."""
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

    return {
        f"{family}_test_runs.csv": pd.DataFrame(runs),
        f"{family}_test_predictions.csv.gz": frame[PREDICTION_COLUMNS],
        f"{family}_test_groups.csv": pd.DataFrame(groups),
    }


def read_test_manifest(results, family):
    path = results / f"{family}_test_manifest.json"
    try:
        manifest = json.loads(path.read_bytes())
    except FileNotFoundError:
        # The original published results predate test manifests.
        return None
    if manifest["status"] != "complete":
        raise ValueError(
            f"The {family} test run {manifest['run_id']} is incomplete. "
            f"Wait for it to finish or rerun python -m benchmark.{family}_test."
        )
    return manifest


def load_test_tables(results, family, prepared, manifest):
    """Load the prediction and run files belonging to the recorded experiment."""
    if manifest is not None and sha256(prepared / "manifest.json") != manifest["prepared_manifest_sha256"]:
        raise ValueError(f"The {family} test run used a different prepared dataset")

    def read_table(suffix, compression=None):
        path = results / f"{family}_test_{suffix}"
        if manifest is None:
            return pd.read_csv(path)
        content = path.read_bytes()
        if hash_bytes(content).hexdigest() != manifest["files_sha256"].get(path.name):
            raise ValueError(f"{path.name} differs from the completed {family} test run")
        return pd.read_csv(BytesIO(content), compression=compression)

    forecasts = read_table("predictions.csv.gz", compression="gzip")
    runs = read_table("runs.csv")
    if manifest is not None and not runs["config_sha256"].eq(manifest["config_sha256"]).all():
        raise ValueError(f"The {family} run log has a different configuration hash from its manifest")
    return forecasts, runs
