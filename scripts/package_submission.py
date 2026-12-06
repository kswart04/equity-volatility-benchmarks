"""Build the submission ZIP from source and completed benchmark artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT = "equity-volatility-benchmarks"
ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = (".gitignore", "README.md", "requirements.txt", "requirements.lock.txt")
SOURCE_DIRS = ("benchmark", "models", "scripts", "tests")
HANDOFF = "handoff/prepared-data-2018-2024.zip"
FAMILIES = ("transformer", "recurrent", "traditional")
TEST_OUTPUTS = ("runs.csv", "predictions.csv.gz", "groups.csv")
RESULT_FILES = (
    "selected_model_configs.json", "selected_transformer_configs.json",
    "held_out_comparison.csv", "held_out_comparison.md", "held_out_per_stock.csv",
    "bootstrap_comparison.csv", "transformer_comparison.md", "lookback_validation.csv",
    "transformer_pilot_2021.csv", "recurrent_pilot_2021.csv",
    "overall_rmse.png", "regime_errors.png", "stock_rmse.png", "aapl_2022_forecasts.png",
    "training_cost_rmse.png", "bootstrap_rmse_intervals.png",
    "timing_cpu/timing_runs.csv", "timing_cpu/timing_summary.csv", "timing_cpu/timing_environment.json",
)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_files(root, directory, suffix):
    source = root / directory
    if not source.is_dir():
        raise FileNotFoundError(f"Missing submission directory: {source}")
    for path in source.rglob(f"*{suffix}"):
        relative = path.relative_to(root)
        if path.is_file() and all(not part.startswith(".") and part != "__pycache__" for part in relative.parts):
            yield relative


def submission_files(root):
    files = {Path(name) for name in ROOT_FILES}
    for directory in SOURCE_DIRS:
        files.update(source_files(root, directory, ".py"))
    files.update(source_files(root, "docs", ".md"))
    files.update(Path("results") / name for name in RESULT_FILES)
    files.update(Path(name) for name in (
        HANDOFF, "handoff/README.md", "handoff/prepared-data-2018-2024.sha256",
        "handoff/prepared-data-2025.zip", "handoff/prepared-data-2025.sha256",
        "reproduction/README.md", "reproduction/audit.md", "reproduction/reproduce_random_forest.py",
        "reproduction/results/metrics.csv", "reproduction/results/run.json",
    ))
    for family in FAMILIES:
        files.add(Path(f"results/{family}_validation_search_2021.csv"))
        outputs = [f"{family}_test_{name}" for name in TEST_OUTPUTS]
        files.update(Path("results") / name for name in outputs)
        manifest_path = Path(f"results/{family}_test_manifest.json")
        if (root / manifest_path).is_file():
            manifest = json.loads((root / manifest_path).read_bytes())
            if manifest.get("status") != "complete":
                raise ValueError(f"Complete the {family} test run before packaging its results")
            for name in outputs:
                if digest(root / "results" / name) != manifest.get("files_sha256", {}).get(name):
                    raise ValueError(f"{name} does not match the completed {family} run")
            files.add(manifest_path)

    missing = sorted(path.as_posix() for path in files if not (root / path).is_file())
    if missing:
        raise FileNotFoundError(f"Missing submission files: {', '.join(missing)}")
    for path in files:
        if not (root / path).resolve().is_relative_to(root):
            raise ValueError(f"Submission file points outside the project: {path}")
    for name in (HANDOFF, "handoff/prepared-data-2025.zip"):
        handoff = root / name
        expected = handoff.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
        if digest(handoff) != expected:
            raise ValueError(f"Prepared-data handoff checksum mismatch: {name}")
    return sorted(files)


def build_submission(root, output):
    if output.suffix.lower() != ".zip":
        raise ValueError("The submission output must have a .zip extension")
    files = submission_files(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(root / path, (Path(PROJECT) / path).as_posix())
        with ZipFile(staged) as archive:
            if damaged := archive.testzip():
                raise ValueError(f"Submission ZIP failed its integrity check at {damaged}")
        staged.replace(output)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / f"{PROJECT}-submission.zip")
    args = parser.parse_args()
    try:
        count = build_submission(ROOT, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Packaged {count} files in {args.output}")
    print(f"SHA-256 {digest(args.output)}")


if __name__ == "__main__":
    main()
