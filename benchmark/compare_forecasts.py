"""Generate the held-out comparison from saved forecasts, from the repository root."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import BASELINE_MODELS, score
from .data import TICKERS, TEST_YEARS
from .forecast_results import (
    CONFIG_FILENAMES, FAMILY_MODEL_SEEDS, METRICS, RUN_KEYS,
    load_test_tables, read_test_manifest, validate_metrics, validate_test_runs,
)
from .io import stage_result_files
from .runner_options import add_years_argument, resolve_paths, checked_years


FORECAST_KEYS = ["fold", "ticker", "date"]
TEST_SAMPLE_COUNT = 9850
TEST_SAMPLE_COUNTS = {2021: 2470, 2022: 2460, 2023: 2450, 2024: 2470, 2025: 2450}
MODEL_FAMILIES = tuple(FAMILY_MODEL_SEEDS)
REQUIRED_MODEL_SEEDS = {
    model: seeds for family in FAMILY_MODEL_SEEDS.values() for model, seeds in family.items()
}
FROZEN_CONFIG_DIR = Path(__file__).resolve().parents[1] / "results"


def validate_run_coverage(forecasts, runs, *, years=TEST_YEARS):
    """Require the full comparison schedule on the saved forecasts."""
    validate_test_runs(forecasts, runs, REQUIRED_MODEL_SEEDS, years=years)


def frozen_settings(family):
    return json.loads((FROZEN_CONFIG_DIR / CONFIG_FILENAMES[family]).read_bytes())[family]


def validate_run_settings(runs):
    for family, models in FAMILY_MODEL_SEEDS.items():
        frozen = frozen_settings(family)
        for model in models:
            model_runs = runs.loc[runs.model.eq(model)]
            for setting, expected in frozen[model].items():
                recorded = model_runs.reindex(columns=[setting])[setting]
                matches = recorded.eq(expected).fillna(False)
                if family == "transformer" and setting == "lookback":
                    # The original Transformer log recorded only the tuned settings.
                    untracked = model_runs.reindex(columns=["run_id", "config_sha256"]).isna().all(axis=1)
                    matches |= recorded.isna() & untracked
                mismatched = model_runs.assign(recorded=recorded).loc[~matches]
                if not mismatched.empty:
                    row = mismatched.iloc[0]
                    raise ValueError(f"{model} seed {row.seed} fold {row.fold}: {setting} differs from the frozen "
                                     f"setting (recorded {row.recorded!r}, expected {expected!r})")


def compare(baseline, forecasts, runs):
    """Return the original comparison groups for existing callers."""
    summary, _ = compare_summaries(baseline, forecasts, runs, include_stocks=False)
    return summary


def align_forecasts(baseline, forecasts, runs, *, require_all_tickers=False, years=TEST_YEARS):
    """Align each model and seed to the validated fold, ticker, and date keys."""
    years = checked_years(years)
    sample_count = TEST_SAMPLE_COUNT if years == TEST_YEARS else sum(TEST_SAMPLE_COUNTS[y] for y in years)
    required_baseline = [*FORECAST_KEYS, "regime", "target_end_date", "target", "persistence", "garch"]
    if (len(baseline) != sample_count or not set(required_baseline).issubset(baseline.columns)
            or baseline[required_baseline].isna().any(axis=None)):
        raise ValueError(f"Expected {sample_count:,} complete held-out baseline rows")
    baseline = baseline.set_index(FORECAST_KEYS).sort_index()
    if not baseline.index.is_unique:
        raise ValueError("Duplicate forecast keys in held-out baseline rows")
    if require_all_tickers and set(baseline.index.get_level_values("ticker")) != set(TICKERS):
        raise ValueError(f"Stock comparison requires all ten benchmark tickers: {', '.join(TICKERS)}")

    validate_run_coverage(forecasts, runs, years=years)
    if not {"regime", "target", "forecast"}.issubset(forecasts.columns):
        raise ValueError("Predictions must contain volatility regimes, targets, and forecasts")
    validate_metrics(runs, "Experiment run logs")
    if "samples" not in runs:
        raise ValueError("Experiment run logs must record their sample counts")
    validate_run_settings(runs)

    def checked_forecast(model, seed, forecast):
        values = forecast.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{model} seed {seed}: forecasts must be finite and nonnegative")
        return forecast

    predictions = {(model, 0): checked_forecast(model, 0, baseline[model]) for model in BASELINE_MODELS}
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
        predictions[model, seed] = checked_forecast(model, seed, aligned.forecast)
    return baseline, predictions


def compare_summaries(baseline, forecasts, runs, *, include_stocks=True, years=TEST_YEARS):
    """Score each seed on the same held-out rows and summarize across seeds."""
    baseline, predictions = align_forecasts(baseline, forecasts, runs, require_all_tickers=include_stocks, years=years)
    logged = runs.set_index(RUN_KEYS)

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
    if include_stocks:
        scoring_groups.extend(baseline.groupby(level="ticker"))
    rows = []

    def measure(model, seed, forecast):
        for group, frame in scoring_groups:
            stats = score(frame.target, forecast.loc[frame.index])
            if not all(np.isfinite(stats[metric]) for metric in METRICS):
                raise ValueError(f"{model} seed {seed}, group {group}: evaluation metrics must be finite")
            key = (model, seed, group)
            if key in logged.index:
                if logged.at[key, "samples"] != stats["samples"]:
                    raise ValueError(f"{model} seed {seed} fold {group}: sample count differs from the saved forecasts")
                expected = logged.loc[key, METRICS].to_numpy(dtype=float)
                actual = [stats[metric] for metric in METRICS]
                if not np.allclose(actual, expected, rtol=1e-6, atol=1e-9):
                    raise ValueError(f"{model} seed {seed} fold {group}: run log metrics differ from the saved forecasts")
            rows.append(dict(group=str(group), model=model, seed=seed, **stats))

    for (model, seed), forecast in predictions.items():
        measure(model, seed, forecast)

    scores = pd.DataFrame(rows)
    grouped = scores.groupby(["group", "model"])
    summary = grouped[["samples", *METRICS]].mean().join(grouped[METRICS].std().add_suffix("_seed_sd"))
    summary.insert(1, "seed_count", grouped.size())
    deviations = summary.loc[summary.seed_count.gt(1), [f"{metric}_seed_sd" for metric in METRICS]]
    if not np.isfinite(deviations.to_numpy()).all():
        raise ValueError("Training-seed standard deviations must be finite for models with multiple seeds")
    validate_metrics(summary, "Comparison summaries")
    if not include_stocks:
        return summary, None

    stock_rows = summary.index.get_level_values("group").isin(TICKERS)
    stocks = summary.loc[stock_rows].rename_axis(index={"group": "ticker"})
    models = sorted((*REQUIRED_MODEL_SEEDS, *BASELINE_MODELS))
    expected = pd.MultiIndex.from_product([sorted(TICKERS), models], names=["ticker", "model"])
    if not stocks.index.equals(expected):
        raise ValueError("Stock comparison requires all nine models for every ticker")
    columns = ["samples", "rmse", "mae", "qlike", "seed_count", "rmse_seed_sd", "mae_seed_sd", "qlike_seed_sd"]
    stocks = stocks[columns].astype({"samples": int})
    return summary.loc[~stock_rows], stocks


def load_saved_forecasts(results, prepared=Path("data/prepared"), *, years=TEST_YEARS):
    """Read a stable snapshot of the baseline, predictions, and run logs."""
    manifests = {family: read_test_manifest(results, family, years=years) for family in MODEL_FAMILIES}
    for family, manifest in manifests.items():
        if manifest and manifest.get("schema_version") == 2 and manifest["selected_configs"] != frozen_settings(family):
            raise ValueError(f"The {family} test manifest configuration differs from the frozen settings")
    baseline = pd.read_csv(prepared / "baselines/predictions.csv").query("split == 'test'")
    forecasts, runs = zip(*(
        load_test_tables(results, family, prepared, manifest) for family, manifest in manifests.items()
    ))
    for family, manifest in manifests.items():
        if read_test_manifest(results, family, years=years) != manifest:
            raise ValueError(f"The {family} test results changed while loading. Run the comparison again.")
    return baseline, pd.concat(forecasts, ignore_index=True), pd.concat(runs, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_years_argument(parser)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", "--results", dest="output", type=Path)
    args = parser.parse_args()
    years, prepared, results = resolve_paths(parser, args)
    baseline, forecasts, runs = load_saved_forecasts(results, prepared, years=years)
    summary, stocks = compare_summaries(baseline, forecasts, runs, years=years)
    name = "held_out_comparison.csv"
    stock_name = "held_out_per_stock.csv"
    with stage_result_files(results, (name, stock_name)) as staged:
        summary.to_csv(staged[name])
        stocks.to_csv(staged[stock_name])
    print(summary.round(5).to_string(na_rep="N/A"))
    print(runs.pivot(index=["fold", "seed"], columns="model", values="rmse").to_string(na_rep="N/A"))
    print(f"Saved {len(stocks)} stock-model scores to {results / stock_name}")


if __name__ == "__main__":
    main()
