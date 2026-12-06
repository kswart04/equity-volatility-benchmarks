"""Estimate paired loss differences using saved held-out forecasts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .baselines import pointwise_losses
from .compare_forecasts import align_forecasts, load_saved_forecasts
from .io import stage_result_files
from .plot_results import PLOT_STYLE, plot_bootstrap_rmse


REFERENCE_MODEL = "XGBoost"
COMPARATORS = ("RandomForest", "Ridge", "LSTMModel", "GRUModel", "DailyTransformer", "PatchTransformer", "garch")
METRICS = ("rmse", "mae", "qlike")
DEFAULT_BLOCK_LENGTH = 20
DEFAULT_REPLICATIONS = 2000
DEFAULT_SEED = 202412


def moving_date_blocks(dates, block_length):
    """Enumerate overlapping blocks of sorted trading dates from one fold."""
    if not 1 <= block_length <= len(dates):
        raise ValueError(f"Block length {block_length} must be between 1 and the fold's {len(dates)} trading dates")
    return sliding_window_view(dates, block_length)


def sample_date_weights(date_folds, block_length, replications, rng):
    """Draw moving blocks within each fold, preserving its original date count."""
    if replications < 2:
        raise ValueError("At least two bootstrap replications are required")
    date_folds = np.asarray(date_folds)
    weights = np.zeros((replications, len(date_folds)), dtype=np.int32)
    for fold in np.unique(date_folds):
        dates = np.flatnonzero(date_folds == fold)
        blocks = moving_date_blocks(dates, block_length)
        draws_per_replication = (len(dates) + block_length - 1) // block_length
        starts = rng.integers(len(blocks), size=(replications, draws_per_replication))
        sampled = blocks[starts].reshape(replications, -1)[:, :len(dates)]
        np.add.at(weights, (np.arange(replications)[:, None], sampled), 1)
    return weights


def losses_by_date(target, forecasts):
    """Sum each seed's pointwise losses over all stocks on a trading date."""
    if not forecasts.index.equals(target.index) or not target.index.is_unique:
        raise ValueError("Bootstrap forecasts and targets require identical, unique stock-date keys")
    observation_dates = target.index.droplevel("ticker")
    dates = observation_dates.unique().sort_values()
    folds = dates.get_level_values("fold").to_numpy()
    if not np.array_equal(pd.to_datetime(dates.get_level_values("date")).year, folds):
        raise ValueError("Bootstrap trading dates must belong to their test year")
    date_ids = dates.get_indexer(observation_dates)
    counts = np.bincount(date_ids, minlength=len(dates))
    if not np.all(counts == target.index.get_level_values("ticker").nunique()):
        raise ValueError("Every bootstrap trading date must contain all stocks")
    values = forecasts.to_numpy(dtype=float)
    targets = np.broadcast_to(target.to_numpy(dtype=float)[:, None], values.shape)
    losses = np.stack(pointwise_losses(targets, values), axis=-1)
    summed = np.zeros((len(dates), values.shape[1], len(METRICS)))
    np.add.at(summed, date_ids, losses)
    if not np.isfinite(summed).all():
        raise ValueError("Bootstrap loss contributions must be finite")
    return folds, summed, counts


def model_scores(weights, losses, counts, models):
    """Pool sampled stock-date losses within each seed, then average seed scores."""
    pooled = weights @ losses.reshape(len(counts), -1)
    mean_losses = (pooled / (weights @ counts)[:, None]).reshape(-1, len(models), len(METRICS))
    mean_losses[..., 0] = np.sqrt(mean_losses[..., 0])
    return {model: mean_losses[:, models == model].mean(axis=1) for model in dict.fromkeys(models)}


def bootstrap_comparison(baseline, forecasts, *, block_lengths=(DEFAULT_BLOCK_LENGTH,),
                         replications=DEFAULT_REPLICATIONS, seed=DEFAULT_SEED,
                         reference=REFERENCE_MODEL, comparators=COMPARATORS):
    """Return point differences and percentile intervals for aligned out-of-sample forecasts."""
    models = (reference, *comparators)
    predictions = pd.DataFrame({key: forecast for key, forecast in forecasts.items() if key[0] in models})
    folds, losses, counts = losses_by_date(baseline.target, predictions)
    model_names = predictions.columns.get_level_values(0).to_numpy()
    if set(model_names) != set(models):
        raise ValueError("Bootstrap forecasts must cover the reference model and all comparators")
    observed = model_scores(np.ones((1, len(folds))), losses, counts, model_names)

    rows = []
    for length in dict.fromkeys(block_lengths):
        # Restarting the generator makes each length reproducible on its own.
        weights = sample_date_weights(folds, length, replications, np.random.default_rng(seed))
        sampled = model_scores(weights, losses, counts, model_names)
        for comparator in comparators:
            point = observed[reference][0] - observed[comparator][0]
            lower, upper = np.quantile(sampled[reference] - sampled[comparator], [0.025, 0.975], axis=0)
            for metric, difference, low, high in zip(METRICS, point, lower, upper, strict=True):
                rows.append(dict(reference_model=reference, comparator=comparator, metric=metric,
                                 observed_difference=difference, ci_lower=low, ci_upper=high, confidence_level=0.95,
                                 block_length=length, replications=replications, bootstrap_seed=seed,
                                 trading_dates=len(folds), samples=int(counts.sum())))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-length", type=int, action="append", help="Trading days per block. Repeat for sensitivity checks (default 20).")
    parser.add_argument("--replications", type=int, default=DEFAULT_REPLICATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    results = Path("results")
    baseline, forecasts = align_forecasts(*load_saved_forecasts(results), require_all_tickers=True)
    summary = bootstrap_comparison(baseline, forecasts, block_lengths=args.block_length or (DEFAULT_BLOCK_LENGTH,),
                                   replications=args.replications, seed=args.seed)
    plt.switch_backend("Agg")
    csv_name, plot_name = "bootstrap_comparison.csv", "bootstrap_rmse_intervals.png"
    with stage_result_files(results, (csv_name, plot_name)) as staged:
        summary.to_csv(staged[csv_name], index=False)
        with plt.rc_context(PLOT_STYLE):
            plot_bootstrap_rmse(summary, staged[plot_name])
    print(f"Saved {len(summary)} metric comparisons to {results / csv_name} and {results / plot_name}")


if __name__ == "__main__":
    main()
