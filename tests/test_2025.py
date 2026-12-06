"""2025 remains held out; extending coverage cannot change old folds."""
import numpy as np
import pandas as pd
import pytest
import exchange_calendars as xcals
from benchmark.data import TEST_YEARS, make_features, prepare_fold, validate_prices
from benchmark.io import build_dataset, load_split


def history():
    dates = xcals.get_calendar('XNYS').sessions_in_range('2018-01-01', '2025-12-31').tz_localize(None)
    n = len(dates)
    return pd.DataFrame(dict(ticker='AAPL', date=dates,
        adj_close=100*np.exp(np.cumsum(.01*np.sin(np.arange(n)*.3))), volume=1000+np.arange(n)))


def test_2025_requires_explicit_coverage_and_keeps_original_defaults():
    raw = history()
    with pytest.raises(ValueError):
        validate_prices(raw, ('AAPL',))
    assert len(validate_prices(raw, ('AAPL',), end_year=2025)) == len(raw)
    assert TEST_YEARS == (2021, 2022, 2023, 2024)
    with pytest.raises(ValueError, match='missing'):
        validate_prices(raw.iloc[:-1], ('AAPL',), end_year=2025)


def test_2025_fold_boundaries_and_train_only_transforms():
    raw = history()
    fold = prepare_fold(make_features(raw), 2025, ('AAPL',))
    changed = raw.copy()
    changed.loc[changed.date.ge('2024-01-01'), 'volume'] *= 100
    changed.loc[changed.date.ge('2024-01-01'), 'adj_close'] *= 2
    other = prepare_fold(make_features(changed), 2025, ('AAPL',))
    assert fold['transforms'] == other['transforms']
    np.testing.assert_array_equal(fold['train']['x'], other['train']['x'])
    np.testing.assert_array_equal(fold['train']['target'], other['train']['target'])
    for split, start, end in [('train', '2018-01-01', '2024-01-01'),
                              ('validation', '2024-01-01', '2025-01-01'),
                              ('test', '2025-01-01', '2026-01-01')]:
        meta = fold[split]['metadata']
        assert meta.date.ge(start).all() and meta.target_end_date.lt(end).all()
    assert fold['test']['metadata'].date.min() == pd.Timestamp('2025-01-02')
    assert fold['test']['metadata'].input_start_date.min() < pd.Timestamp('2025-01-01')
    # Appending a year must preserve every old eligible row and transform.
    old = make_features(raw.loc[raw.date.lt('2025-01-01')])
    for year in TEST_YEARS:
        a, b = prepare_fold(old, year, ('AAPL',)), prepare_fold(make_features(raw), year, ('AAPL',))
        assert a['transforms'] == b['transforms']
        for split in ('train', 'validation', 'test'):
            for key in ('x', 'target', 'ticker_id'):
                np.testing.assert_array_equal(a[split][key], b[split][key])


def test_2025_export_and_loader(tmp_path):
    raw = tmp_path/'prices.csv'
    history().to_csv(raw, index=False)
    out = tmp_path/'prepared'
    report = build_dataset(raw, out, tickers=('AAPL',), years=(2025,))
    assert set(report['folds']) == {'2025'}
    test = load_split(out, 2025, 'test')
    assert test['x'].shape == (245, 20, 3)
    assert test['metadata'].target_end_date.max() == pd.Timestamp('2025-12-31')


def test_continuation_preserves_history_and_avoids_adjustment_jump():
    from benchmark.extend_2025 import append_continuation
    raw = history()
    old = raw.loc[raw.date.lt('2025-01-01')].copy()
    downloaded = raw.loc[raw.date.ge('2024-12-31')].copy()
    downloaded['adj_close'] *= .75
    combined, factors = append_continuation(old, downloaded, ('AAPL',))
    pd.testing.assert_frame_equal(combined.loc[combined.date.lt('2025-01-01')].reset_index(drop=True), old.reset_index(drop=True))
    np.testing.assert_allclose(combined.adj_close, raw.adj_close, rtol=1e-14)
    assert factors['AAPL'] == pytest.approx(1/.75)
    with pytest.raises(ValueError, match='overlap'):
        append_continuation(old, downloaded.iloc[1:], ('AAPL',))
