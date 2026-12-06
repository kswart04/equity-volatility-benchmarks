"""Explicit acquisition, provenance, checked exports and model-ready loading."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import sys
import tempfile
from uuid import uuid4

import numpy as np
import pandas as pd

from .data import TICKERS, FEATURES, TEST_YEARS, SUPPORTED_TEST_YEARS, validate_prices, make_features, make_windows, prepare_fold


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


@contextmanager
def stage_result_files(output, names):
    """Stage sibling files under the output directory's inherited permissions."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    staged = {}
    token = uuid4().hex
    try:
        for name in names:
            path = output / f".{token}.{name}"
            path.touch(exist_ok=False)
            staged[name] = path
        yield staged
        for name, path in staged.items():
            path.replace(output / name)
    finally:
        for path in staged.values():
            path.unlink(missing_ok=True)


def package_versions():
    result = {"python":sys.version.split()[0]}
    for package in ("numpy", "pandas", "yfinance", "exchange-calendars", "arch", "torch"):
        try: result[package] = version(package)
        except PackageNotFoundError: pass
    return result


def download_prices(path, tickers=TICKERS):
    """Download the specified date range; fail rather than export partial coverage."""
    import yfinance as yf
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Raw data already exists: {path}; reuse it or choose another path")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep yfinance's timezone/cookie databases inside the project, not the user's home.
    yf.set_tz_cache_location(str(path.parent / "yfinance-cache"))
    frames = []
    for ticker in tickers:
        print(f"Downloading {ticker}: 2018-2024", flush=True)
        d = yf.download(ticker, start="2018-01-01", end="2025-01-01", interval="1d",
            auto_adjust=False, actions=False, repair=False, keepna=True,
            threads=False, progress=False, multi_level_index=False, timeout=30)
        if d is None or d.empty or "Adj Close" not in d or "Volume" not in d:
            raise RuntimeError(f"Yahoo download failed or lacked adjusted prices for {ticker}; nothing exported")
        dates = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        frames.append(pd.DataFrame({"ticker":ticker, "date":dates,
            "adj_close":d["Adj Close"].to_numpy(), "volume":d["Volume"].to_numpy()}))
    raw = validate_prices(pd.concat(frames, ignore_index=True), tickers)
    raw.to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.17g")
    write_json(path.with_suffix(".source.json"), {
        "source":"Yahoo Finance via yfinance", "downloaded_at_utc":datetime.now(timezone.utc).isoformat(),
        "start_inclusive":"2018-01-01", "end_exclusive":"2025-01-01", "tickers":list(tickers),
        "auto_adjust":False, "price_field":"Adj Close", "volume_field":"Volume",
        "repair":False, "raw_sha256":sha256(path), "rows":len(raw),
        "versions":package_versions(), "command":[sys.executable, "-m", "benchmark", *sys.argv[1:]]})
    return raw


def build_dataset(raw_path, output, tickers=TICKERS, *, years=TEST_YEARS):
    """Validate and atomically export selected folds without any network access."""
    raw_path, output = Path(raw_path), Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; choose a new directory")
    years = tuple(years)
    if not years or len(set(years)) != len(years) or any(y not in SUPPORTED_TEST_YEARS for y in years):
        raise ValueError("Select distinct supported test years (2021–2025)")
    prices = validate_prices(pd.read_csv(raw_path), tickers, end_year=max(2024, max(years)))
    features = make_features(prices)
    windows = make_windows(features, tickers)
    source_path = raw_path.with_suffix(".source.json")
    source = json.loads(source_path.read_text()) if source_path.exists() else {"source":"User-supplied CSV; download date not recorded"}
    raw_hash = sha256(raw_path)
    if "raw_sha256" in source and source["raw_sha256"] != raw_hash:
        raise ValueError("Raw data hash differs from acquisition metadata")
    report = {"status":"passed", "raw_rows":len(prices), "tickers":list(tickers),
        "checks":{"missing_market_sessions":0, "duplicate_ticker_dates":0,
            "nonfinite_raw_values":0, "nonfinite_model_inputs":0,
            "cross_ticker_windows":0, "cross_split_targets":0}, "folds":{}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".preparing-", dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        features.to_csv(stage / "daily_features.csv", index=False, date_format="%Y-%m-%d", float_format="%.17g")
        first = windows["metadata"].iloc[0]
        sample = features.loc[features.ticker.eq(first.ticker) & features.date.ge(first.input_start_date)].head(25)
        observed = float(sample.iloc[19].target_volatility_5d)
        recomputed = float(sample.log_return.iloc[20:25].std(ddof=1)*np.sqrt(252))
        passed = len(sample) == 25 and bool(np.isclose(observed, recomputed, rtol=1e-10, atol=1e-12))
        if not passed: raise ValueError("Independent 25-row target check failed")
        sample.to_csv(stage / "sample_25_rows.csv", index=False, date_format="%Y-%m-%d", float_format="%.17g")
        report["sample_check"] = {"passed":passed, "ticker":str(first.ticker),
            "forecast_date":str(sample.date.iloc[19].date()), "target_end_date":str(sample.date.iloc[24].date()),
            "target_volatility_5d":observed, "recomputed_from_five_returns":recomputed}
        for year in years:
            print(f"Preparing fold {year}", flush=True)
            fold = prepare_fold(features, year, tickers, windows=windows)
            folder = stage / f"fold_{year}"
            folder.mkdir()
            for split in ("train", "validation", "test"):
                d = fold[split]
                np.savez_compressed(folder / f"{split}.npz", x=d["x"], target=d["target"], ticker_id=d["ticker_id"])
                d["metadata"].to_csv(folder / f"{split}_samples.csv", index=False, date_format="%Y-%m-%d", float_format="%.17g")
            write_json(folder / "transforms.json", fold["transforms"])
            report["folds"][str(year)] = fold["audit"]
        write_json(stage / "validation_report.json", report)
        hashes = {
            path.relative_to(stage).as_posix(): sha256(path)
            for path in sorted(stage.rglob("*"))
            if path.is_file()
        }
        write_json(stage / "manifest.json", {"schema_version":1, "raw_sha256":raw_hash,
            "raw_path":str(raw_path.resolve()), "output_path":str(output.resolve()),
            "built_at_utc":datetime.now(timezone.utc).isoformat(), "source":source,
            "versions":package_versions(), "feature_order":list(FEATURES),
            "ticker_to_id":{ticker:i for i,ticker in enumerate(tickers)},
            "volume_transform":"log1p(volume)", "volatility_std_ddof":1,
            "annualization_trading_days":252, "target_unit":"annualized decimal volatility",
            "scaling":"Per-fold pooled mean/std (ddof=0), distinct training input rows only",
            "regimes":"Per-ticker 33rd/67th percentiles of trailing 20d vol on eligible training forecast dates",
            "preprocessing":"No imputation, duplicate removal, future backfill, winsorizing or target scaling",
            "warmup":"Initial unavailable returns/rolling features excluded; final unavailable five-day targets excluded",
            "command":[sys.executable, "-m", "benchmark", *sys.argv[1:]], "files_sha256":hashes})
        stage.rename(output)
    return report


def load_split(root, year, split):
    """Return NumPy arrays plus aligned metadata, verifying hashes before use."""
    if split not in ("train", "validation", "test") or year not in SUPPORTED_TEST_YEARS:
        raise ValueError("Unknown fold or split")
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    # Older Windows exports used backslashes in their manifest keys.
    hashes = {
        path.replace("\\", "/"): digest
        for path, digest in manifest["files_sha256"].items()
    }
    paths = [f"fold_{year}/{split}.npz", f"fold_{year}/{split}_samples.csv"]
    for path in paths:
        if sha256(root / path) != hashes[path]:
            raise ValueError(f"Dataset hash mismatch: {path}")
    with np.load(root / paths[0], allow_pickle=False) as archive:
        arrays = {key:archive[key] for key in ("x", "target", "ticker_id")}
    arrays["metadata"] = pd.read_csv(root / paths[1], parse_dates=["date", "input_start_date", "target_end_date"])
    if not (len(arrays["metadata"]) == len(arrays["x"]) == len(arrays["target"]) == len(arrays["ticker_id"])):
        raise ValueError("Misaligned dataset arrays and metadata")
    return arrays
