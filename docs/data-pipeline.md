# Data Pipeline Specification

The equity-volatility benchmark uses daily adjusted closing prices and volume from
2018 through 2024 for AAPL, MSFT, GOOGL, AMZN, TSLA, JPM, GS, BAC, XOM, and CVX.
Each example uses 20 consecutive trading days for one stock to forecast its
annualized volatility over the next five trading days.

## Features and target

A daily export can use CSV or Parquet with one row per ticker and trading date.
A prebuilt dataset can provide the same fields as ordered feature windows and
per-example metadata. Use ISO dates and sort each ticker's records from earliest
to latest.

| Field | Definition |
| --- | --- |
| `ticker` | Stock symbol. Use a stable ticker-to-integer mapping for all folds and learned models. |
| `date` | Trading date of a daily row. On the final input row, this is the forecast date, with features available at market close. |
| `log_return` | Natural log of the adjusted close divided by the previous trading day's adjusted close. |
| `trailing_volatility_5d` | Sample standard deviation of the five daily log returns ending on the row date, multiplied by √252. |
| `log_volume` | Log-transformed daily volume. Record the chosen transform in the dataset metadata. |
| `target_volatility_5d` | Sample standard deviation of the five daily log returns immediately after the forecast date, multiplied by √252. Store the result as a decimal, such as `0.159` for 15.9%. |
| `target_end_date` | Trading date of the fifth return used in the target. |

For a forecast at trading day *t*, the input spans *t−19* through *t*. The
target uses returns *t+1* through *t+5*. If the export contains daily features,
form windows within each ticker. If it contains prebuilt windows, preserve the
same feature order and retain the forecast date and target end date for each
example.

## Chronological evaluation

| Test year | Training years | Validation year |
| --- | --- | --- |
| 2021 | 2018–2019 | 2020 |
| 2022 | 2018–2020 | 2021 |
| 2023 | 2018–2021 | 2022 |
| 2024 | 2018–2022 | 2023 |

Assign examples by forecast date within each fold. Require the entire target
window to fall within the assigned split. Historical inputs may include trading
days from an earlier split because those observations are available at forecast
time. Fit feature scaling on training data only for each fold and apply the
fitted transformation to validation and test inputs. Preserve targets in
annualized volatility units.

For regime reporting, compute trailing 20-day volatility by ticker. Estimate
each ticker's 33rd and 67th percentile thresholds on training data and apply
those thresholds to validation and test data. Record the regime with each
eligible forecast. Use the same eligible ticker-date pairs for every model
within a fold and split.

## Transformer inputs

Both models use the same batch of tensors.

| Tensor | Shape | Type |
| --- | --- | --- |
| Feature window `x` | `[batch_size, 20, 3]` | `float32` |
| Ticker ID `ticker_id` | `[batch_size]` | `int64` |
| Volatility target `target` | `[batch_size]` | `float32` |

Order the feature columns as log return, trailing five-day volatility, and log
volume. Both models accept `model(x, ticker_id)` and return one estimate per
example. The patch-based model forms its own patches. Retain ticker, forecast
date, fold, split, and regime alongside each prediction for evaluation.

## Reproduction and validation

Record the data generation command, source and download date, package versions,
and the input and output paths. Document adjustments for missing or duplicate
records and any preprocessing already applied to the exported features.

Include a sample of about 25 consecutive trading rows for one ticker, with
column names and valid features for the first 20 rows. The sample should allow
a reader to verify that the 20th row is the forecast date and to recompute its
target from the following five returns. For each fold, check input and target
alignment, ticker boundaries, duplicate ticker-date pairs, split boundaries,
and eligible sample counts before training.
