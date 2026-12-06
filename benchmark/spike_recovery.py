"""Score forecasts around observed volatility crossings, using saved test predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

from .bootstrap_comparison import sample_date_weights
from .compare_forecasts import align_forecasts, load_saved_forecasts


def phases(values, high, median):
    """Track one active episode at a time within one ticker-year."""
    active = values[0] > high
    observed = False
    for i in range(1, len(values)):
        if active and values[i] <= median:
            if observed:
                yield i, "recovery"
                if i + 5 < len(values):
                    yield i + 5, "five_days_later"
            active = observed = False
        elif not active and values[i] > high:
            active = observed = True
            yield i - 1, "prior"
            yield i, "onset"


def events(baseline, root):
    for year, frame in baseline.reset_index().groupby("fold"):
        train = pd.read_csv(root / f"fold_{year}/train_samples.csv")
        thresholds = train.groupby("ticker").trailing_volatility_5d.quantile([.5, .9]).unstack()
        for ticker, stock in frame.groupby("ticker"):
            stock = stock.sort_values("date")
            median, high = thresholds.loc[ticker]
            for i, phase in phases(stock.trailing_volatility_5d.to_numpy(), high, median):
                yield dict(fold=year, ticker=ticker, date=stock.date.iloc[i], phase=phase,
                           median=median, high=high)


def main():
    results = Path("results")
    baseline, predictions = align_forecasts(*load_saved_forecasts(results), require_all_tickers=True)
    event = pd.DataFrame(events(baseline, Path("data/prepared")))
    event.to_csv(results / "spike_dates.csv", index=False)
    dates = baseline.index.droplevel("ticker").unique().sort_values()
    weights = sample_date_weights(dates.get_level_values("fold"), 20, 2000, np.random.default_rng(576))
    errors = pd.DataFrame(predictions).sub(baseline.target, axis=0)
    rows = []
    intervals = []
    for phase, subset in event.groupby("phase"):
        index = pd.MultiIndex.from_frame(subset[baseline.index.names])
        selected = errors.loc[index]
        # Average losses across seeds before averaging over stock events.
        absolute = selected.abs().T.groupby(level=0).mean().T
        signed = selected.T.groupby(level=0).mean().T
        delta = absolute.PatchTransformer - absolute.GRUModel
        daily = delta.groupby(level=["fold", "date"]).agg(["sum", "size"]).reindex(dates, fill_value=0)
        sampled = weights @ daily.to_numpy()
        lower, upper = np.quantile(sampled[:, 0] / sampled[:, 1], [.025, .975])
        intervals.append(dict(phase=phase, patch_minus_gru_mae=delta.mean(), lower=lower, upper=upper))
        for model in absolute:
            rows.append(dict(phase=phase, model=model, events=len(selected),
                             bias=signed[model].mean(), mae=absolute[model].mean()))
    pd.DataFrame(intervals).to_csv(results / "spike_intervals.csv", index=False)
    scores = pd.DataFrame(rows)
    scores.to_csv(results / "spike_scores.csv", index=False)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
