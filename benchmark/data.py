"""Pure transformations; no downloads or files are written by this module."""
import numpy as np
import pandas as pd

TICKERS = ("AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "JPM", "GS", "BAC", "XOM", "CVX")
FEATURES = ("log_return", "trailing_volatility_5d", "log_volume")
ANNUALIZATION = np.sqrt(252)
TEST_YEARS = (2021, 2022, 2023, 2024)
SUPPORTED_TEST_YEARS = (*TEST_YEARS, 2025)


def validate_prices(prices, tickers=TICKERS, *, check_calendar=True, end_year=2024):
    """Reject incomplete/ambiguous inputs instead of imputing or skipping them."""
    if end_year not in (2024, 2025):
        raise ValueError("Coverage must end in 2024 or 2025")
    required = {"ticker", "date", "adj_close", "volume"}
    if not required.issubset(prices.columns):
        raise ValueError(f"Required columns: {sorted(required)}")
    p = prices.copy()
    p["date"] = pd.to_datetime(p["date"], errors="raise")
    if p.empty or p.date.isna().any() or p.ticker.isna().any():
        raise ValueError("Empty data or missing dates/tickers")
    if p.date.dt.tz is not None or not p.date.eq(p.date.dt.normalize()).all():
        raise ValueError("Dates must be timezone-naive trading dates at midnight")
    if set(p.ticker) != set(tickers):
        raise ValueError("Input ticker set must exactly match the requested tickers")
    if p.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker-date pairs")
    values = p[["adj_close", "volume"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, 0] <= 0).any() or (values[:, 1] < 0).any():
        raise ValueError("Prices must be finite and positive; volume finite and nonnegative")
    if (p.date < "2018-01-01").any() or (p.date >= f"{end_year+1}-01-01").any():
        raise ValueError(f"Data must lie within 2018-{end_year}")
    if check_calendar:
        import exchange_calendars as xcals
        expected = xcals.get_calendar("XNYS").sessions_in_range("2018-01-01", f"{end_year}-12-31").tz_localize(None)
        for ticker, group in p.groupby("ticker"):
            actual = pd.DatetimeIndex(group.date)
            missing, extra = expected.difference(actual), actual.difference(expected)
            if len(missing) or len(extra):
                raise ValueError(f"{ticker}: {len(missing)} missing and {len(extra)} unexpected market sessions; first missing: {list(missing[:5])}")
    return p.sort_values(["ticker", "date"]).reset_index(drop=True)


def make_features(prices):
    """Generate trailing features and explicitly forward-aligned five-day labels."""
    groups = []
    for _, g in prices.sort_values(["ticker", "date"]).groupby("ticker", sort=True):
        g = g.copy().reset_index(drop=True)
        r = np.log(g.adj_close).diff()
        g["log_return"] = r
        g["trailing_volatility_5d"] = r.rolling(5).std(ddof=1) * ANNUALIZATION
        g["trailing_volatility_20d"] = r.rolling(20).std(ddof=1) * ANNUALIZATION
        g["log_volume"] = np.log1p(g.volume)
        g["target_volatility_5d"] = r.rolling(5).std(ddof=1).shift(-5) * ANNUALIZATION
        g["target_end_date"] = g.date.shift(-5)
        groups.append(g)
    return pd.concat(groups, ignore_index=True)


def make_windows(features, tickers=TICKERS, *, lookback=20):
    """Raw windows, targets and metadata in the same deterministic row order."""
    xs, ys, ids, metadata = [], [], [], []
    for tid, ticker in enumerate(tickers):
        g = features.loc[features.ticker.eq(ticker)].sort_values("date").reset_index(drop=True)
        values = g[list(FEATURES)].to_numpy(dtype=float)
        for t in range(lookback - 1, len(g) - 5):
            window = values[t-lookback+1:t+1]
            row = g.iloc[t]
            target = row.target_volatility_5d
            if not np.isfinite(window).all() or not np.isfinite(target) or not np.isfinite(row.trailing_volatility_20d):
                continue
            xs.append(window)
            ys.append(target)
            ids.append(tid)
            metadata.append({"ticker":ticker, "date":row.date,
                "input_start_date":g.date.iloc[t-lookback+1], "target_end_date":row.target_end_date,
                "trailing_volatility_5d":row.trailing_volatility_5d,
                "trailing_volatility_20d":row.trailing_volatility_20d})
    if not xs:
        raise ValueError("No complete inputs with five future returns")
    return {"x":np.asarray(xs, dtype=np.float32), "target":np.asarray(ys, dtype=np.float32),
            "ticker_id":np.asarray(ids, dtype=np.int64), "metadata":pd.DataFrame(metadata)}


def prepare_fold(features, test_year, tickers=TICKERS, *, windows=None):
    """Purged chronological split, train-only transforms and regime assignment."""
    if test_year not in SUPPORTED_TEST_YEARS:
        raise ValueError("Test year must be one of 2021–2025")
    w = make_windows(features, tickers) if windows is None else windows
    m = w["metadata"]
    periods = {"train":("2018-01-01", f"{test_year-1}-01-01"),
               "validation":(f"{test_year-1}-01-01", f"{test_year}-01-01"),
               "test":(f"{test_year}-01-01", f"{test_year+1}-01-01")}
    masks, purged = {}, 0
    for split, (start, end) in periods.items():
        by_date = m.date.ge(start) & m.date.lt(end)
        masks[split] = by_date & m.target_end_date.lt(end)
        purged += int((by_date & ~masks[split]).sum())
        if not masks[split].any():
            raise ValueError(f"Fold {test_year}: no {split} samples")

    # Scale each distinct daily feature row used by training windows once.
    training_rows = []
    for ticker in tickers:
        selected = m.loc[masks["train"] & m.ticker.eq(ticker)]
        if selected.empty:
            raise ValueError(f"Fold {test_year}: no training samples for {ticker}")
        g = features.loc[features.ticker.eq(ticker)].set_index("date").sort_index()
        used = pd.Series(False, index=g.index)
        for row in selected.itertuples():
            used.loc[row.input_start_date:row.date] = True
        training_rows.append(g.loc[used, list(FEATURES)].to_numpy(dtype=float))
    train = np.concatenate(training_rows)
    mean, scale = train.mean(axis=0), train.std(axis=0, ddof=0)
    scale[scale == 0] = 1.
    thresholds = {}
    for ticker in tickers:
        historical = m.loc[masks["train"] & m.ticker.eq(ticker), "trailing_volatility_20d"]
        thresholds[ticker] = [float(v) for v in historical.quantile([.33, .67])]
    result = {"transforms":{"features":list(FEATURES), "mean":mean.tolist(),
                            "scale":scale.tolist(), "regime_thresholds":thresholds,
                            "scaler_training_rows":len(train)},
              "audit":{"purged_targets":purged, "splits":{}}}
    for split, mask in masks.items():
        meta = m.loc[mask].copy().reset_index(drop=True)
        meta["fold"] = test_year
        meta["split"] = split
        meta["regime"] = ["low" if row.trailing_volatility_20d <= thresholds[row.ticker][0]
                          else "medium" if row.trailing_volatility_20d <= thresholds[row.ticker][1]
                          else "high" for row in meta.itertuples()]
        x = ((w["x"][mask].astype(np.float64) - mean) / scale).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite scaled inputs")
        result[split] = {"x":x, "target":w["target"][mask], "ticker_id":w["ticker_id"][mask], "metadata":meta}
        result["audit"]["splits"][split] = {"samples":len(meta),
            "first_forecast":str(meta.date.min().date()), "last_forecast":str(meta.date.max().date()),
            "last_target_end":str(meta.target_end_date.max().date()),
            "counts_by_ticker":{str(k):int(v) for k,v in meta.ticker.value_counts().items()},
            "counts_by_regime":{str(k):int(v) for k,v in meta.regime.value_counts().items()}}
    return result
