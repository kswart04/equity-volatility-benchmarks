"""Independently check the delivered 2025 data; never fit or train a model."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from benchmark.data import TICKERS, TEST_YEARS, make_features, prepare_fold
from benchmark.io import load_split, sha256, write_json
from models.recurrent import LSTMModel, GRUModel
from models.traditional import flatten_features
from models.volatility import DailyTransformer, PatchTransformer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/extension-2025'))
    parser.add_argument('--history', type=Path, default=Path('handoff/prepared-data-2018-2024.zip'))
    args = parser.parse_args()
    root = args.data/'prepared'
    manifest = json.loads((root/'manifest.json').read_text())
    assert sha256(args.data/'raw/prices.csv') == manifest['raw_sha256']
    for name, digest in manifest['files_sha256'].items():
        assert sha256(root/name) == digest, name
    with ZipFile(args.history) as archive:
        original = archive.read('data/raw/prices.csv')
        old = pd.read_csv(BytesIO(original), parse_dates=['date'])
    raw_bytes = (args.data/'raw/prices.csv').read_bytes()
    assert raw_bytes.startswith(original.rstrip(b'\r\n')+b'\n'), 'Original raw bytes changed'
    raw = pd.read_csv(args.data/'raw/prices.csv', parse_dates=['date'])
    stocks, used = {}, {}
    for ticker in TICKERS:
        g = raw.loc[raw.ticker.eq(ticker)].sort_values('date').reset_index(drop=True)
        r = np.r_[np.nan, np.log(g.adj_close.to_numpy()[1:]/g.adj_close.to_numpy()[:-1])]
        trailing = np.full(len(g), np.nan)
        vol20 = np.full(len(g), np.nan)
        for i in range(5, len(g)):
            trailing[i] = np.std(r[i-4:i+1], ddof=1)*np.sqrt(252)
        for i in range(20, len(g)):
            vol20[i] = np.std(r[i-19:i+1], ddof=1)*np.sqrt(252)
        stocks[ticker] = (g, r, np.column_stack([r, trailing, np.log1p(g.volume)]), vol20)
        used[ticker] = set()
    transforms = json.loads((root/'fold_2025/transforms.json').read_text())
    mean, scale = np.array(transforms['mean']), np.array(transforms['scale'])
    samples, splits = 0, {}
    for split, end in [('train','2024-01-01'), ('validation','2025-01-01'), ('test','2026-01-01')]:
        d = load_split(root, 2025, split)
        assert d['x'].dtype == np.float32 and d['ticker_id'].dtype == np.int64
        assert d['target'].dtype == np.float32 and d['x'].shape[1:] == (20,3)
        assert np.isfinite(d['x']).all() and np.isfinite(d['target']).all()
        assert not d['metadata'].duplicated(['ticker','date']).any()
        for j, row in enumerate(d['metadata'].itertuples()):
            g, r, values, vol20 = stocks[row.ticker]
            t = g.date.searchsorted(row.date)
            expected = np.std(r[t+1:t+6], ddof=1)*np.sqrt(252)
            np.testing.assert_allclose(d['target'][j], expected, rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(d['x'][j], (values[t-19:t+1].astype(np.float32).astype(float)-mean)/scale,
                                       rtol=2e-6, atol=2e-6)
            assert row.input_start_date == g.date.iloc[t-19]
            assert row.target_end_date == g.date.iloc[t+5] < pd.Timestamp(end)
            assert d['ticker_id'][j] == TICKERS.index(row.ticker)
            lo, hi = transforms['regime_thresholds'][row.ticker]
            assert row.regime == ('low' if vol20[t] <= lo else 'medium' if vol20[t] <= hi else 'high')
            if split == 'train':
                used[row.ticker].update(range(t-19,t+1))
            samples += 1
        assert flatten_features(d).shape == (len(d['target']),70)
        splits[split] = len(d['target'])
    distinct = np.concatenate([stocks[t][2][sorted(used[t])] for t in TICKERS])
    np.testing.assert_allclose(mean, distinct.mean(axis=0), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(scale, distinct.std(axis=0), rtol=1e-10, atol=1e-12)
    train_meta = load_split(root, 2025, 'train')['metadata']
    for ticker in TICKERS:
        g, _, _, vol20 = stocks[ticker]
        idx = g.date.searchsorted(train_meta.loc[train_meta.ticker.eq(ticker),'date'])
        np.testing.assert_allclose(transforms['regime_thresholds'][ticker], np.quantile(vol20[idx],[.33,.67]), rtol=1e-10)
    # The historical folds must match the delivered snapshot on actual prices.
    f = make_features(raw)
    with ZipFile(args.history) as archive:
        for year in TEST_YEARS:
            rebuilt = prepare_fold(f, year)
            reference = json.loads(archive.read(f'data/prepared/fold_{year}/transforms.json'))
            assert rebuilt['transforms'] == reference
            for split in ('train','validation','test'):
                with np.load(BytesIO(archive.read(f'data/prepared/fold_{year}/{split}.npz'))) as saved:
                    for key in ('x','target','ticker_id'):
                        np.testing.assert_array_equal(rebuilt[split][key], saved[key])
    torch.set_num_threads(1)
    torch.manual_seed(576)
    d = load_split(root, 2025, 'test')
    model_checks = {}
    for cls in (DailyTransformer, PatchTransformer, LSTMModel, GRUModel):
        model = cls().eval()
        with torch.inference_mode():
            prediction = model(torch.from_numpy(d['x']), torch.from_numpy(d['ticker_id']))
        assert prediction.shape == (len(d['target']),)
        assert torch.isfinite(prediction).all() and (prediction > 0).all()
        model_checks[cls.__name__] = 'all 2450 held-out inputs; finite positive outputs; no fitting'
    report = dict(status='passed', samples_independently_recomputed=samples, splits=splits,
        original_raw_bytes_preserved=True, original_four_folds_bit_identical=True,
        train_only_scaler_and_regimes_recomputed=True, files_verified=len(manifest['files_sha256']),
        neural_forward_checks=model_checks, traditional_input_shape=[2450,70],
        training_performed=False, note='Randomly initialized neural forward checks validate interfaces, not accuracy. No fitted-model forecasts generated.')
    write_json(root/'independent_audit_2025.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
