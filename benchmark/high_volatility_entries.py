"""Summarize high-volatility forecast errors. Run python -m benchmark.high_volatility_entries."""
import json
from pathlib import Path

import pandas as pd

from .compare_forecasts import align_forecasts, load_saved_forecasts


def high_days(baseline, prepared):
    daily = pd.read_csv(
        prepared / "daily_features.csv",
        usecols=["ticker", "date", "trailing_volatility_20d"],
    ).set_index(["ticker", "date"]).sort_index()
    if not daily.index.is_unique:
        raise ValueError("Duplicate stock-date in daily features")
    # Shift before selecting test dates so January uses the previous trading session.
    daily["previous_volatility"] = daily.groupby(level="ticker").trailing_volatility_20d.shift()
    groups = []
    for fold, rows in baseline.groupby(level="fold"):
        transforms = json.loads((prepared / f"fold_{fold}/transforms.json").read_bytes())
        upper = {ticker: pair[1] for ticker, pair in transforms["regime_thresholds"].items()}
        values = daily.loc[rows.index.droplevel("fold")].copy()
        values.index = rows.index
        threshold = rows.index.get_level_values("ticker").map(upper)
        if threshold.hasnans or values.isna().any(axis=None):
            raise ValueError(f"Missing threshold or trading-session volatility in {fold}")
        high = values.trailing_volatility_20d > threshold
        if not high.equals(rows.regime.eq("high")):
            raise ValueError(f"High days disagree with the prepared regime in {fold}")
        entry = values.previous_volatility <= threshold
        groups.append(entry[high].map({True: "entry", False: "continuing_high"}))
    return pd.concat(groups).rename("phase")


def main():
    prepared, results = Path("data/prepared"), Path("results")
    baseline, forecasts = align_forecasts(*load_saved_forecasts(results, prepared))
    phase = high_days(baseline, prepared)
    # Each stock-date counts once per model. Signed errors are averaged over saved seeds.
    predictions = pd.DataFrame(forecasts, index=baseline.index).loc[phase.index]
    errors = predictions.sub(baseline.target.loc[phase.index], axis=0).T.groupby(level=0).mean().T
    errors.columns.name = "model"
    records = []
    for year, subset in [("pooled", phase), *phase.groupby(level="fold")]:
        for label, days in subset.groupby(subset):
            means = errors.loc[days.index].mean().rename("mean_forecast_minus_actual").reset_index()
            records.append(means.assign(year=year, phase=label, stock_days=len(days),
                                        dates=days.index.get_level_values("date").nunique()))
    columns = ["year", "phase", "model", "stock_days", "dates", "mean_forecast_minus_actual"]
    pd.concat(records)[columns].to_csv(results / "high_volatility_entries.csv", index=False)


if __name__ == "__main__":
    main()
