"""Catch target lookahead, split contamination and wrong model input contracts."""
import numpy as np
import pandas as pd
import pytest

from benchmark.data import make_features, make_windows, prepare_fold, validate_prices


def prices(start="2018-01-01", end="2025-01-01", tickers=("AAPL", "MSFT")):
    dates = pd.bdate_range(start, end, inclusive="left")
    frames = []
    for k, ticker in enumerate(tickers):
        n = len(dates)
        r = .01 * np.sin(np.arange(n) * .31 + k) + .002
        frames.append(pd.DataFrame({"ticker": ticker, "date": dates,
            "adj_close": 100 * np.exp(np.cumsum(r)),
            "volume": 1000 + np.arange(n) * (k + 1)}))
    return pd.concat(frames, ignore_index=True)


def test_target_is_next_five_returns_and_window_is_past_twenty():
    raw = prices(end="2018-05-01", tickers=("AAPL",))
    f = make_features(raw)
    w = make_windows(f, ("AAPL",))
    row = w["metadata"].iloc[0]
    t = raw.index[raw.date.eq(row.date)][0]
    future = np.diff(np.log(raw.adj_close.to_numpy()[t:t+6]))
    assert w["target"][0] == pytest.approx(np.std(future, ddof=1) * np.sqrt(252), rel=1e-6)
    assert row.target_end_date == raw.date.iloc[t+5]
    expected = np.diff(np.log(raw.adj_close.to_numpy()[t-20:t+1]))
    np.testing.assert_allclose(w["x"][0, :, 0], expected, rtol=1e-6)
    assert w["x"].shape[1:] == (20, 3)
    assert w["x"].dtype == np.float32
    assert w["ticker_id"].dtype == np.int64
    assert w["target"].dtype == np.float32


def test_future_changes_do_not_change_historical_features():
    raw = prices(end="2018-05-01")
    changed = raw.copy()
    cut = pd.Timestamp("2018-03-01")
    changed.loc[changed.date.gt(cut), "adj_close"] *= 3
    a, b = make_features(raw), make_features(changed)
    cols = ["log_return", "trailing_volatility_5d", "log_volume", "trailing_volatility_20d"]
    np.testing.assert_allclose(a.loc[a.date.le(cut), cols], b.loc[b.date.le(cut), cols], equal_nan=True)


def test_windows_never_cross_tickers_and_mapping_is_stable():
    f = make_features(prices(end="2018-05-01"))
    w = make_windows(f, ("MSFT", "AAPL"))
    for ticker, tid in [("MSFT", 0), ("AAPL", 1)]:
        mask = w["metadata"].ticker.eq(ticker)
        assert (w["ticker_id"][mask] == tid).all()
        np.testing.assert_allclose(w["x"][mask, -1, 2], np.log1p(f.loc[f.ticker.eq(ticker)].set_index("date").loc[w["metadata"].loc[mask, "date"], "volume"]), rtol=1e-6)


def test_fold_purges_cross_year_targets_and_preserves_historical_inputs():
    f = make_features(prices())
    fold = prepare_fold(f, 2021, ("AAPL", "MSFT"))
    for split, end in [("train", "2020-01-01"), ("validation", "2021-01-01"), ("test", "2022-01-01")]:
        m = fold[split]["metadata"]
        assert (m.target_end_date < pd.Timestamp(end)).all()
        assert not m.duplicated(["ticker", "date"]).any()
    assert fold["test"]["metadata"].date.min() == pd.Timestamp("2021-01-01")
    assert fold["audit"]["purged_targets"] > 0


def test_validation_and_test_cannot_change_training_scaler_or_regimes():
    raw = prices()
    changed = raw.copy()
    changed.loc[changed.date.ge("2020-01-01"), "volume"] *= 1000
    changed.loc[changed.date.ge("2020-01-01"), "adj_close"] *= 2
    a = prepare_fold(make_features(raw), 2021, ("AAPL", "MSFT"))
    b = prepare_fold(make_features(changed), 2021, ("AAPL", "MSFT"))
    assert a["transforms"] == b["transforms"]
    np.testing.assert_array_equal(a["train"]["x"], b["train"]["x"])
    assert a["train"]["metadata"].regime.tolist() == b["train"]["metadata"].regime.tolist()


@pytest.mark.parametrize("damage", ["duplicate", "nan", "negative", "date", "unknown"])
def test_invalid_prices_are_rejected(damage):
    raw = prices(end="2018-05-01", tickers=("AAPL",))
    if damage == "duplicate": raw = pd.concat([raw, raw.iloc[:1]])
    if damage == "nan": raw.loc[5, "volume"] = np.nan
    if damage == "negative": raw.loc[5, "adj_close"] = -1
    if damage == "date": raw.loc[5, "date"] = pd.NaT
    if damage == "unknown": raw.loc[5, "ticker"] = "UNKNOWN"
    with pytest.raises(ValueError):
        validate_prices(raw, ("AAPL",), check_calendar=False)


def test_missing_exchange_session_is_rejected():
    import exchange_calendars as xcals
    dates = xcals.get_calendar("XNYS").sessions_in_range("2018-01-01", "2024-12-31")
    raw = pd.DataFrame({"ticker":"AAPL", "date":dates.tz_localize(None), "adj_close":100., "volume":1000.})
    with pytest.raises(ValueError, match="missing"):
        validate_prices(raw.drop(index=20), ("AAPL",))
