"""Generate the held-out comparison from saved forecasts, from the repository root."""
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import score


def main():
    results = Path("results")
    keys = ["fold", "ticker", "date"]
    baseline = pd.read_csv("data/prepared/baselines/predictions.csv").query("split == 'test'").set_index(keys).sort_index()
    neural = pd.read_csv(results / "transformer_test_predictions.csv.gz")
    runs = pd.read_csv(results / "transformer_test_runs.csv")
    # Within each test year, space forecast origins five observed trading dates apart.
    dates = baseline.index.to_frame(index=False)[["fold", "date"]].drop_duplicates().sort_values(["fold", "date"])
    dates["offset"] = dates.groupby("fold").cumcount() % 5
    offsets = baseline.reset_index().merge(dates, on=["fold", "date"], validate="many_to_one").set_index(keys)
    spacing_groups = []
    for offset, subset in offsets.groupby("offset"):
        for _, stock in subset.groupby(level=["fold", "ticker"]):
            origins = stock.index.get_level_values("date")
            if (stock.target_end_date.to_numpy()[:-1] > origins.to_numpy()[1:]).any():
                raise ValueError("Overlapping target windows within an offset")
        spacing_groups.append((f"offset_{offset}", baseline.loc[subset.index]))
    rows = []

    def measure(model, seed, forecast):
        for group, frame in [("Overall", baseline), *baseline.groupby("regime"), *baseline.groupby(level="fold"), *spacing_groups]:
            rows.append(dict(group=str(group), model=model, seed=seed,
                             **score(frame.target, forecast.loc[frame.index])))

    for model in ("persistence", "garch"):
        measure(model, 0, baseline[model])
    for (model, seed), frame in neural.groupby(["model", "seed"]):
        aligned = frame.set_index(keys).sort_index()
        if not aligned.index.is_unique or not aligned.index.equals(baseline.index):
            raise ValueError("Forecast keys differ across models")
        np.testing.assert_allclose(aligned.target, baseline.target, rtol=1e-6)
        pd.testing.assert_series_equal(aligned.regime, baseline.regime)
        measure(model, seed, aligned.forecast)

    scores = pd.DataFrame(rows)
    grouped = scores.groupby(["group", "model"])
    metrics = ["mae", "rmse", "qlike"]
    summary = grouped[["samples", *metrics]].mean().join(grouped[metrics].std().add_suffix("_seed_sd"))
    summary.to_csv(results / "held_out_comparison.csv")
    print(summary.round(5).to_string())
    print(runs.groupby("model")[["parameters", "fit_seconds", "inference_seconds"]].mean())
    print(runs.pivot(index=["fold", "seed"], columns="model", values="rmse"))


if __name__ == "__main__":
    main()
