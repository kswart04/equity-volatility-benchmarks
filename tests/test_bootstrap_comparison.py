"""Check date-block sampling and the paired, seed-aware loss calculation."""

import numpy as np
import pandas as pd
import pytest

from benchmark.baselines import score
from benchmark.bootstrap_comparison import (
    COMPARATORS, METRICS, bootstrap_comparison, losses_by_date, model_scores, moving_date_blocks, sample_date_weights,
)


@pytest.fixture
def forecasts():
    keys = [(year, ticker, date)
            for year, count in ((2021, 5), (2022, 6))
            for ticker in ("AAPL", "MSFT")
            for date in pd.bdate_range(f"{year}-01-04", periods=count)]
    index = pd.MultiIndex.from_tuples(keys, names=["fold", "ticker", "date"])
    target = pd.Series(np.linspace(0.10, 0.30, len(keys)), index=index, name="target")
    prediction = {("XGBoost", 576): 0.85 * target}
    prediction.update({(model, 576): target + 0.01 + k * 0.003 for k, model in enumerate(COMPARATORS)})
    prediction["LSTMModel", 577] = 0.9 * target
    prediction["LSTMModel", 578] = 1.08 * target
    return target.to_frame(), prediction


def test_blocks_overlap_and_follow_trading_date_order():
    dates = pd.bdate_range("2021-01-07", periods=4).to_numpy()
    np.testing.assert_array_equal(moving_date_blocks(dates, 3), [dates[:3], dates[1:]])
    with pytest.raises(ValueError, match="fold's 4 trading dates"):
        moving_date_blocks(dates, 5)


def test_sampling_keeps_fold_counts_and_never_wraps_or_crosses_a_fold():
    class LastBlock:
        def integers(self, high, *, size):
            return np.full(size, high - 1)

    folds = np.repeat([2021, 2022], [4, 5])
    weights = sample_date_weights(folds, 3, 2, LastBlock())
    np.testing.assert_array_equal(weights, [[0, 2, 1, 1, 0, 0, 2, 2, 1]] * 2)
    np.testing.assert_array_equal(weights[:, :4].sum(axis=1), [4, 4])
    np.testing.assert_array_equal(weights[:, 4:].sum(axis=1), [5, 5])


def test_weighted_metrics_match_explicit_paired_stock_rows_and_seed_means(forecasts):
    baseline, predictions = forecasts
    matrix = pd.DataFrame(predictions)
    folds, losses, counts = losses_by_date(baseline.target, matrix)
    weights = sample_date_weights(folds, 3, 4, np.random.default_rng(1))
    actual = model_scores(weights, losses, counts, matrix.columns.get_level_values(0).to_numpy())
    observation_dates = baseline.index.droplevel("ticker")
    date_ids = observation_dates.unique().sort_values().get_indexer(observation_dates)
    for replicate, weight in enumerate(weights):
        rows = np.repeat(np.arange(len(baseline)), weight[date_ids])
        assert len(rows) == len(baseline)
        assert np.all(counts == 2)
        per_seed = {key: score(baseline.target.iloc[rows], forecast.iloc[rows])
                    for key, forecast in predictions.items()}
        for model in actual:
            expected = np.mean([[values[metric] for metric in METRICS] for key, values in per_seed.items()
                                if key[0] == model], axis=0)
            np.testing.assert_allclose(actual[model][replicate], expected, rtol=1e-13)


def test_identical_forecasts_have_zero_differences_in_every_paired_draw(forecasts):
    baseline, predictions = forecasts
    predictions["RandomForest", 576] = predictions["XGBoost", 576]
    summary = bootstrap_comparison(baseline, predictions, block_lengths=(2,), replications=25)
    same = summary.loc[summary.comparator.eq("RandomForest")]
    assert len(same) == 3
    assert same[["observed_difference", "ci_lower", "ci_upper"]].eq(0).all(axis=None)


def test_bootstrap_is_reproducible_for_the_same_seed_and_block_length(forecasts):
    baseline, predictions = forecasts
    first = bootstrap_comparison(baseline, predictions, block_lengths=(3,), replications=50, seed=7)
    repeated = bootstrap_comparison(baseline, predictions, block_lengths=(2, 3), replications=50, seed=7)
    pd.testing.assert_frame_equal(first, repeated.loc[repeated.block_length.eq(3)].reset_index(drop=True))
    different = bootstrap_comparison(baseline, predictions, block_lengths=(3,), replications=50, seed=8)
    pd.testing.assert_series_equal(first.observed_difference, different.observed_difference)
    assert not first.ci_lower.equals(different.ci_lower)


def test_date_grouping_rejects_cross_year_keys_and_incomplete_stock_clusters(forecasts):
    baseline, predictions = forecasts
    matrix = pd.DataFrame(predictions)
    with pytest.raises(ValueError, match="contain all stocks"):
        losses_by_date(baseline.target.iloc[1:], matrix.iloc[1:])
    index = baseline.index.set_levels([2019, 2022], level="fold")
    with pytest.raises(ValueError, match="belong to their test year"):
        losses_by_date(baseline.set_axis(index).target, matrix.set_axis(index))
