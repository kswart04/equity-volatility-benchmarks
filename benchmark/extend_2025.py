"""Build an isolated held-out 2025 fold from frozen history and Yahoo continuation.

Run python -m benchmark.extend_2025; no models are fitted or evaluated.
"""
import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import pandas as pd

from .data import TICKERS, validate_prices
from .io import build_dataset, package_versions, sha256, write_json


def append_continuation(history, downloaded, tickers=TICKERS):
    """Anchor adjusted-close levels to frozen history, preserving all 2025 returns.

    Yahoo may revise adjustment levels after the original snapshot. A constant
    per-stock multiplier joins the two vintages without an artificial first
    return; it changes neither within-2025 returns nor any historical value.
    """
    history = validate_prices(history, tickers)
    downloaded = downloaded.copy()
    downloaded['date'] = pd.to_datetime(downloaded['date'])
    if set(downloaded.ticker) != set(tickers) or downloaded.duplicated(['ticker', 'date']).any():
        raise ValueError('Continuation requires exactly the requested tickers and unique dates')
    frames, factors = [history], {}
    for ticker in tickers:
        last = history.loc[history.ticker.eq(ticker)].iloc[-1]
        fresh = downloaded.loc[downloaded.ticker.eq(ticker)].copy()
        overlap = fresh.loc[fresh.date.eq(last.date)]
        if len(overlap) != 1:
            raise ValueError(f'{ticker}: expected exactly one overlap at {last.date.date()}')
        anchor = float(overlap.adj_close.iloc[0])
        if not 0 < anchor < float('inf'):
            raise ValueError(f'{ticker}: invalid overlap adjusted close')
        factors[ticker] = float(last.adj_close) / anchor
        fresh = fresh.loc[fresh.date.ge('2025-01-01')]
        fresh['adj_close'] *= factors[ticker]
        frames.append(fresh)
    result = validate_prices(pd.concat(frames, ignore_index=True), tickers, end_year=2025)
    return result, factors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, default=Path('handoff/prepared-data-2018-2024.zip'))
    parser.add_argument('--output', type=Path, default=Path('data/extension-2025'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new directory')
    import yfinance as yf
    # All writes, including provider caches, stay under the requested output parent.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.extension-2025-', dir=args.output.parent) as temp:
        stage = Path(temp)/'dataset'
        rawdir = stage/'raw'
        rawdir.mkdir(parents=True)
        yf.set_tz_cache_location(str(Path(temp)/'yfinance-cache'))
        with ZipFile(args.history) as archive:
            original = archive.read('data/raw/prices.csv')
            history = pd.read_csv(io.BytesIO(original))
        history = validate_prices(history)
        frames = []
        for ticker in TICKERS:
            print(f'Downloading {ticker}: final 2024 overlap and 2025', flush=True)
            d = yf.download(ticker, start='2024-12-31', end='2026-01-01', interval='1d',
                auto_adjust=False, actions=False, repair=False, keepna=True,
                threads=False, progress=False, multi_level_index=False, timeout=30)
            if d is None or d.empty or 'Adj Close' not in d or 'Volume' not in d:
                raise RuntimeError(f'Yahoo download failed for {ticker}; no dataset published')
            frames.append(pd.DataFrame(dict(ticker=ticker,
                date=pd.DatetimeIndex(d.index).tz_localize(None).normalize(),
                adj_close=d['Adj Close'].to_numpy(), volume=d['Volume'].to_numpy())))
        downloaded = pd.concat(frames, ignore_index=True)
        downloaded.to_csv(rawdir/'yahoo-continuation.csv', index=False, float_format='%.17g')
        combined, factors = append_continuation(history, downloaded)
        path = rawdir/'prices.csv'
        # Preserve original CSV bytes as well as values; avoid round-trip drift.
        new_rows = combined.loc[combined.date.ge('2025-01-01')]
        path.write_bytes(original.rstrip(b'\r\n') + b'\n' + new_rows.to_csv(
            index=False, header=False, date_format='%Y-%m-%d', float_format='%.17g').encode())
        write_json(path.with_suffix('.source.json'), dict(
            source='Frozen 2018–2024 handoff + Yahoo Finance via yfinance 2025 continuation',
            downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
            history_archive_sha256=sha256(args.history),
            continuation_sha256=sha256(rawdir/'yahoo-continuation.csv'),
            start_inclusive='2018-01-01', end_exclusive='2026-01-01',
            continuation_start_inclusive='2024-12-31', auto_adjust=False, repair=False,
            price_field='Adj Close', volume_field='Volume', tickers=list(TICKERS),
            adjustment_join='Multiply 2025 adjusted closes by frozen/downloaded final 2024 close; history unchanged',
            adjustment_factors=factors, raw_sha256=sha256(path), versions=package_versions()))
        report = build_dataset(path, stage/'prepared', years=(2025,))
        manifest_path = stage/'prepared'/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['raw_path'] = str((args.output/'raw'/'prices.csv').resolve())
        manifest['output_path'] = str((args.output/'prepared').resolve())
        write_json(manifest_path, manifest)
        stage.rename(args.output)
    print(json.dumps(report['folds']['2025'], indent=2))


if __name__ == '__main__':
    main()
