# Tolga's data and statistical-baseline handoff

## Start here

The checked data is included in `handoff/prepared-data-2018-2024.zip`. From the
repository root, run `python -m zipfile -e handoff/prepared-data-2018-2024.zip .`
once to create `data/raw` and `data/prepared`. This uses the delivered snapshot
without downloading revised data. Extract into a fresh checkout or directory.

The prepared data uses the existing models without changes. To use the delivered
data files, install the requirements and run this from the repository root:

```python
import torch
from benchmark.io import load_split
from models.volatility import DailyTransformer, PatchTransformer

data = load_split("data/prepared", 2021, "train")
dataset = torch.utils.data.TensorDataset(
    torch.from_numpy(data["x"]),
    torch.from_numpy(data["ticker_id"]),
    torch.from_numpy(data["target"]),
)
loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
model = DailyTransformer()  # or PatchTransformer()
for x, ticker_id, target in loader:
    prediction = model(x, ticker_id)
    loss = torch.nn.functional.mse_loss(prediction, target)
    # Add your optimizer step here.
    break
```

Use `validation` for tuning and `test` only for final evaluation. Shuffle training
examples only after their chronological splits have been constructed. Do not
resplit, rescale or reorder feature columns. `metadata` row i corresponds to
array row i, including each prediction's ticker, date, target end date, fold,
split and volatility regime. Use the same eligible rows for Random Forest and
recurrent models; Random Forest can flatten each input window if desired.

## Reproduce from scratch

Use the project's pinned Python 3.12 environment. To rebuild from Yahoo
Finance, start in a copy with fresh `data/` output paths and run these commands
from the repository root. [Environment setup](../README.md#set-up-the-project)

```bash
python -m benchmark download
python -m benchmark build
python -m benchmark baselines
```

Only `download` accesses Yahoo Finance. `build` and `baselines` work offline.
Commands refuse to overwrite existing outputs: use `--output` to select a new
raw filename or dataset directory, `build --input` to select an existing raw CSV,
`baselines --data` for a different prepared directory, and `baselines --output`
for a separate baseline results directory. No install happens
inside these commands. Downloads keep their cookie/timezone cache under the
raw-data directory. No system Python configuration is changed.

Raw input columns are `ticker,date,adj_close,volume`. Dates are ISO trading dates,
adjusted close comes from Yahoo's `Adj Close`, and volume is Yahoo's daily volume.
All ten tickers must have every XNYS session from 2018 through 2024. Missing,
duplicate, nonfinite, negative-volume and nonpositive-price records cause an
error; they are never silently dropped or filled. The exact downloaded CSV is
retained with a SHA-256 digest and source/download metadata. Later downloads may
differ because the provider can revise historical records.

## Delivered files

| File | Use |
| --- | --- |
| `data/raw/prices.csv` | Exact input prices and volume, 17,610 rows |
| `data/raw/prices.source.json` | Source, download timestamp, acquisition settings and input hash |
| `data/prepared/daily_features.csv` | Unscaled features, prices and targets for inspection |
| `data/prepared/sample_25_rows.csv` | One independently checkable AAPL example |
| `data/prepared/fold_YYYY/{train,validation,test}.npz` | Model arrays: `x`, `ticker_id`, `target` |
| `data/prepared/fold_YYYY/*_samples.csv` | Metadata in exactly the same row order |
| `data/prepared/fold_YYYY/transforms.json` | Training-only scaler and per-stock regime thresholds |
| `data/prepared/manifest.json` | Feature/ID contract, provenance, versions and export hashes |
| `data/prepared/validation_report.json` | Data checks, sample check, counts and split boundaries |
| `data/prepared/model_integration_check.json` | Actual forward/backward smoke checks with both existing models |
| `data/prepared/independent_audit.json` | Independent raw-price recomputation of all 53,810 exported samples |
| `data/prepared/baselines/predictions.csv` | Persistence/GARCH predictions and targets on identical eligible rows |
| `data/prepared/baselines/metrics.csv` | RMSE, MAE and QLIKE by fold, split, model and regime |
| `data/prepared/baselines/garch_parameters.json` | All 40 training fits, timings and convergence flags |
| `data/prepared/baselines/method.json` | Baseline protocol, metric definition and file hashes |

Generated data and environments are ignored by Git. The handoff archive includes
the prepared data and exact raw CSV, but excludes environments and cookie caches.
The loader verifies array and metadata hashes before returning data.

The final raw-price audit checked 53,810 samples across the four folds (including
reused history across folds), 3,228,600 input values, and all 31 originally exported
file hashes. All matched. These sample totals are not independent observations:
the folds intentionally reuse earlier training years.

## Exact conventions

- Feature order: log return, trailing five-day annualized sample volatility,
  `log1p(volume)`. All returns are based on adjusted-close ratios within a ticker.
- `x` is float32 `[N,20,3]`, ticker IDs are int64 `[N]`, and targets are float32
  `[N]` in annualized decimal volatility units. IDs follow the README ticker order:
  AAPL, MSFT, GOOGL, AMZN, TSLA, JPM, GS, BAC, XOM, CVX.
- At close t, inputs span t−19 through t. The target uses log returns t+1 through
  t+5, sample standard deviation (`ddof=1`), multiplied by sqrt(252).
- A sample is assigned by its forecast date; targets must finish inside that
  split. An input may legitimately include earlier-split observations.
- Each fold scales using the pooled mean and population standard deviation of
  distinct daily rows used in eligible training inputs. Targets remain unscaled.
  Zero-variance feature scales become 1. No clipping or winsorization is applied.
- Per-stock regime thresholds are the 33rd/67th percentiles of trailing 20-day
  annualized sample volatility on eligible training forecast dates. Equal-to-lower
  thresholds map to low; equal-to-upper thresholds map to medium.
- The initial return/rolling-feature warmup and final five unavailable targets
  are excluded. No days are invented; exchange holidays are not missing data.

## Verified sample and counts

In `sample_25_rows.csv`, row 20 (excluding the header) is the forecast at
**2018-02-06**. Rows 21–25 provide the five future returns through **2018-02-13**.
The target is **0.43648959312343755** annualized decimal volatility, approximately
43.65%. The example starts after feature warmup so its first 20 feature rows are
all usable. Returns for its first feature rows use earlier retained raw history.

| Test year | Training years | Validation year | Train samples | Validation samples | Test samples |
| --- | --- | --- | ---: | ---: | ---: |
| 2021 | 2018–2019 | 2020 | 4,740 | 2,480 | 2,470 |
| 2022 | 2018–2020 | 2021 | 7,270 | 2,470 | 2,460 |
| 2023 | 2018–2021 | 2022 | 9,790 | 2,460 | 2,450 |
| 2024 | 2018–2022 | 2023 | 12,300 | 2,450 | 2,470 |

## Statistical baselines

Persistence predicts the current trailing five-day annualized sample volatility.
GARCH uses zero-mean Gaussian GARCH(1,1) fitted separately to each stock's training
returns, expressed as percentages for numerical stability. Parameters are frozen
for the fold. Its variance state updates causally with each newly observed return,
including returns from validation and earlier test dates. No future return is used
to predict at a given origin. All 40 fits converged in the delivered run.

GARCH maps the average of its next-five daily variance forecasts to annualized
volatility: `sqrt(252 * mean(variance_forecasts)) / 100`. This is a variance-derived
volatility proxy, not the exact conditional mean of the sample standard deviation.
Parameters are not refitted daily and no validation/test parameter tuning occurs.

Fresh baseline runs also write `timing.csv`, with one row per test fold and
model and the recorded CPU, operating system, device, thread count, Python,
and package versions. This file can be regenerated alongside the existing
snapshot with `python -m benchmark baselines --output results/statistical-rerun`.
Fit time sums the ten GARCH optimizations per fold. The inference time covers
causal state updates and forecast construction through the last test origin,
including test-row alignment. Persistence times the extraction of its prepared
trailing-volatility forecasts and has no fitting step.

RMSE and MAE use annualized decimal volatility. QLIKE uses squared forecasts and
targets, ratio form `r - log(r) - 1`, where `r = target_variance / forecast_variance`;
both variances are floored at 1e-12. This differs from `log(forecast_variance) +
target_variance / forecast_variance` by a target-dependent constant; use one
definition consistently across all models. Regime results include sample counts.

| Test year | Persistence RMSE | GARCH RMSE | Persistence MAE | GARCH MAE |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 0.154971 | 0.125708 | 0.110351 | 0.091498 |
| 2022 | 0.216162 | 0.171918 | 0.160416 | 0.130884 |
| 2023 | 0.173185 | 0.140865 | 0.123724 | 0.108860 |
| 2024 | 0.203589 | 0.161321 | 0.134093 | 0.119356 |

The data integration check covers one batch with both Transformer models.
The completed held-out experiments extend the evaluation to all nine models
on the same eligible rows. [Held-out model comparison](../results/held_out_comparison.md)
