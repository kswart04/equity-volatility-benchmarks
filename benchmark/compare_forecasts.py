"""Generate the held-out comparison from saved forecasts, from the repository root."""
from pathlib import Path

import numpy as np
import pandas as pd

from models.traditional import SEED as TRADITIONAL_SEED

from .baselines import score
from .forecast_results import SEEDS, TEST_YEARS, load_test_tables, read_test_manifest


FORECAST_KEYS = ["fold", "ticker", "date"]
RUN_KEYS = ["model", "seed", "fold"]
TEST_SAMPLE_COUNT = 9850
MODEL_FAMILIES = ("transformer", "recurrent", "traditional")
REQUIRED_MODEL_SEEDS = {
    "DailyTransformer": SEEDS,
    "PatchTransformer": SEEDS,
    "GRUModel": SEEDS,
    "LSTMModel": SEEDS,
    "RandomForest": (TRADITIONAL_SEED,),
}


def validate_run_coverage(forecasts, runs):
    """Check the fixed test schedule and match the predictions to the run logs."""
    if forecasts[[*RUN_KEYS, "ticker", "date"]].isna().any(axis=None):
        raise ValueError("Predictions contain missing model, seed, or forecast keys")
    if runs[RUN_KEYS].isna().any(axis=None) or runs.duplicated(RUN_KEYS).any():
        raise ValueError("Run logs require unique, complete model, seed, and fold keys")

    logged_runs = set(runs[RUN_KEYS].itertuples(index=False, name=None))
    expected_pairs = {
        (model, seed) for model, seeds in REQUIRED_MODEL_SEEDS.items() for seed in seeds
    }
    expected_pairs.update(
        (model, seed) for model, seed, _ in logged_runs if model not in REQUIRED_MODEL_SEEDS
    )
    expected_runs = {(model, seed, year) for model, seed in expected_pairs for year in TEST_YEARS}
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


def compare(baseline, forecasts, runs):
    """Validate model coverage and score each seed on the same held-out rows."""
    required_baseline = [*FORECAST_KEYS, "regime", "target_end_date"]
    if len(baseline) != TEST_SAMPLE_COUNT or baseline[required_baseline].isna().any(axis=None):
        raise ValueError(f"Expected {TEST_SAMPLE_COUNT:,} complete held-out baseline rows")
    baseline = baseline.set_index(FORECAST_KEYS).sort_index()
    if not baseline.index.is_unique:
        raise ValueError("Duplicate forecast keys in held-out baseline rows")

    validate_run_coverage(forecasts, runs)

    # Within each test year, space forecast origins five observed trading dates apart.
    dates = baseline.index.to_frame(index=False)[["fold", "date"]].drop_duplicates().sort_values(["fold", "date"])
    dates["offset"] = dates.groupby("fold").cumcount() % 5
    offsets = baseline.reset_index().merge(dates, on=["fold", "date"], validate="many_to_one").set_index(FORECAST_KEYS)
    spacing_groups = []
    for offset, subset in offsets.groupby("offset"):
        for _, stock in subset.groupby(level=["fold", "ticker"]):
            origins = stock.index.get_level_values("date")
            if (stock.target_end_date.to_numpy()[:-1] > origins.to_numpy()[1:]).any():
                raise ValueError("Overlapping target windows within an offset")
        spacing_groups.append((f"offset_{offset}", baseline.loc[subset.index]))

    scoring_groups = [("Overall", baseline), *baseline.groupby("regime"),
                      *baseline.groupby(level="fold"), *spacing_groups]
    rows = []

    def measure(model, seed, forecast):
        values = forecast.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{model} seed {seed}: forecasts must be finite and nonnegative")
        for group, frame in scoring_groups:
            rows.append(dict(group=str(group), model=model, seed=seed,
                             **score(frame.target, forecast.loc[frame.index])))

    for model in ("persistence", "garch"):
        measure(model, 0, baseline[model])
    reference_targets = baseline.target.to_numpy(dtype=np.float32)
    for (model, seed), frame in forecasts.groupby(["model", "seed"]):
        label = f"{model} seed {seed}"
        aligned = frame.set_index(FORECAST_KEYS).sort_index()
        if not aligned.index.is_unique:
            raise ValueError(f"{label}: duplicate forecast keys")
        if not aligned.index.equals(baseline.index):
            raise ValueError(f"{label}: forecast keys differ from the {len(baseline):,} held-out rows")
        # The exports serialize the same prepared float32 targets at different precisions.
        if not np.array_equal(aligned.target.to_numpy(dtype=np.float32), reference_targets):
            raise ValueError(f"{label}: forecast targets differ from the prepared targets")
        if not aligned.regime.equals(baseline.regime):
            raise ValueError(f"{label}: volatility regimes differ from the prepared regimes")
        measure(model, seed, aligned.forecast)

    scores = pd.DataFrame(rows)
    grouped = scores.groupby(["group", "model"])
    metrics = ["mae", "rmse", "qlike"]
    return grouped[["samples", *metrics]].mean().join(grouped[metrics].std().add_suffix("_seed_sd"))


def load_saved_forecasts(results, prepared=Path("data/prepared")):
    """Read a stable snapshot of the baseline, predictions, and run logs."""
    manifests = {family: read_test_manifest(results, family) for family in MODEL_FAMILIES}
    baseline = pd.read_csv(prepared / "baselines/predictions.csv").query("split == 'test'")
    forecasts, runs = zip(*(
        load_test_tables(results, family, prepared, manifest) for family, manifest in manifests.items()
    ))
    for family, manifest in manifests.items():
        if read_test_manifest(results, family) != manifest:
            raise ValueError(f"The {family} test results changed while loading. Run the comparison again.")
    return baseline, pd.concat(forecasts, ignore_index=True), pd.concat(runs, ignore_index=True)


def main():
    results = Path("results")
    baseline, forecasts, runs = load_saved_forecasts(results)
    summary = compare(baseline, forecasts, runs)
    summary.to_csv(results / "held_out_comparison.csv")
    print(summary.round(5).to_string())
    print(runs.groupby("model")[["parameters", "fit_seconds", "inference_seconds"]].mean())
    print(runs.pivot(index=["fold", "seed"], columns="model", values="rmse"))


if __name__ == "__main__":
    main()
