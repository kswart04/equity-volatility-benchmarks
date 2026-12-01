"""Catch misaligned exports, corrupted handoffs and incomplete calendar input."""
import json
import numpy as np
import pandas as pd
import pytest
import exchange_calendars as xcals

from benchmark.io import build_dataset, load_split


def market_prices():
    dates = xcals.get_calendar("XNYS").sessions_in_range("2018-01-01", "2024-12-31").tz_localize(None)
    n = len(dates)
    return pd.DataFrame({"ticker":"AAPL", "date":dates,
        "adj_close":100*np.exp(np.cumsum(.01*np.sin(np.arange(n)*.3))),
        "volume":1000+np.arange(n)})


def test_export_loads_exact_sample_order_and_has_recomputable_example(tmp_path):
    raw = tmp_path / "prices.csv"
    market_prices().to_csv(raw, index=False)
    out = tmp_path / "prepared"
    report = build_dataset(raw, out, tickers=("AAPL",))
    data = load_split(out, 2021, "test")
    assert len(data["metadata"]) == len(data["x"]) == len(data["target"])
    assert data["x"].shape[1:] == (20, 3)
    assert data["metadata"].date.dt.year.eq(2021).all()
    sample = pd.read_csv(out / "sample_25_rows.csv")
    assert len(sample) == 25
    forecast = sample.iloc[19]
    expected = sample.log_return.iloc[20:25].std(ddof=1)*np.sqrt(252)
    assert forecast.target_volatility_5d == pytest.approx(expected)
    assert report["sample_check"]["passed"]
    assert report["checks"]["missing_market_sessions"] == 0
    assert json.loads((out / "manifest.json").read_text())["raw_sha256"]
    assert report["status"] == "passed"
    with pytest.raises(FileExistsError):
        build_dataset(raw, out, tickers=("AAPL",))


def test_loader_rejects_corrupted_metadata(tmp_path):
    raw = tmp_path / "prices.csv"
    market_prices().to_csv(raw, index=False)
    out = tmp_path / "prepared"
    build_dataset(raw, out, tickers=("AAPL",))
    p = out / "fold_2021" / "test_samples.csv"
    p.write_text(p.read_text()+"\n")
    with pytest.raises(ValueError, match="hash"):
        load_split(out, 2021, "test")
