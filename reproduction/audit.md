# Reference study implementation audit

The original audit inspected the supplied `Volatility_Analysis_Colab.ipynb`
and its saved outputs. Cell numbers here count from one, including Markdown
cells. The audit recorded the attachment's SHA-256 as
`68350d5d2ab2e65b94d0ecedacb3cdbba3349dd1f5837bea5fd6d9bb9bf4232`.
The authors' public revision confirms the target shift, Random Forest inputs,
chronological split, and saved averages. Those averages round to the values
in Table 2. [Paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0354643) ·
[Reviewed notebook revision](https://github.com/pragadeeshwaran7/Volatality_analysis/blob/150f232d479ba47d5bf58efcb63363588353a8e2/Volatility_Analysis_Colab.ipynb) ·
[Table 2](https://doi.org/10.1371/journal.pone.0354643.t002)

## Target alignment

Let `r[t]` be the adjusted-close log return known at the close of trading session
`t`. In cell 6, `rv[t]` is the sample standard deviation of `r[t−4]` through
`r[t]`, annualized by `sqrt(252)`. The notebook shifts that trailing statistic
forward by one session. The adaptation uses the five sessions after the
origin, as described in the paper. [Paper, data and modelling framework](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0354643)

| Protocol | Label on day `t` | Return window | Returns known by close of `t` |
| --- | --- | --- | ---: |
| Notebook replay | `rv.shift(-1)` | `t−3` through `t+1` | 4 of 5 |
| Forward adaptation and main benchmark | `rv.shift(-5)` | `t+1` through `t+5` | 0 of 5 |

The Random Forest's latest lagged volatility feature is `rv[t−1]`, which
already contains three of the five returns in the notebook label. The other
features use information at or before `t`. The lower notebook errors describe a
forecast for an overlapping, largely observed volatility window.

For AAPL at the first test origin, August 9, 2023, a direct calculation from the
adjusted closes gives the following labels. Each date is the session on which
the corresponding return ends.

| Label | Return dates in August 2023 | Annualized volatility |
| --- | --- | ---: |
| Notebook replay | 4, 7, 8, 9, 10 | 0.337808504 |
| Forward adaptation | 10, 11, 14, 15, 16 | 0.119985696 |

## Split and input provenance

The local run uses the team's frozen Yahoo Finance snapshot downloaded on
December 1, 2026 UTC. The handoff uses `Adj Close` from an unadjusted download
and the notebook uses `Close` from an auto-adjusted download. The reference
notebook passes `end='2024-12-31'`, and its last saved observation is December 30.
The script uses the same end-exclusive cutoff. This yields 1,760 price sessions
and 1,759 return sessions per stock after dropping the first price row for the
return calculation. The handoff includes December 31 for the main benchmark.
The original Yahoo price snapshot and scikit-learn version are unavailable in
the attachment, so the exact cause of the small remaining numerical gaps is
unverified. [Team data handoff](../docs/data-handoff.md) · [Run configuration](results/run.json)

Nine return rows are lost to the rolling volatility and lag warmup. The
notebook loses one more row at the end, giving 1,749 labeled rows per stock.
Cell 12 splits at `int(1749 * 0.8)`. The last training label ends on the first
test origin, so the nominal training slice uses one return from the test-origin
period. The adaptation keeps that first test origin and requires every training
label to end strictly earlier. Five training origins are purged and four fewer
test origins have complete labels at the end of the sample.

| Protocol | Train / test rows per stock | Last train origin | Last train label ends | First test origin | Last test origin |
| --- | ---: | --- | --- | --- | --- |
| Notebook replay | 1,399 / 350 | 2023-08-08 | 2023-08-09 | 2023-08-09 | 2024-12-27 |
| Forward adaptation | 1,394 / 346 | 2023-08-01 | 2023-08-08 | 2023-08-09 | 2024-12-20 |

Both protocols use January 17, 2018 as the first training origin and
December 30, 2024 as the final test label end. [Per-stock split records](results/metrics.csv)

## Other implementation differences

The paper's Sections III–VI describe the feature matrix, training, evaluation,
and regime analysis. The main benchmark's conventions are recorded in the data
specification and selected model settings. [Paper](https://doi.org/10.1371/journal.pone.0354643) ·
[Benchmark data specification](../docs/data-pipeline.md) ·
[Selected benchmark configurations](../results/selected_model_configs.json)

| Decision | Published method and attached notebook | Main benchmark |
| --- | --- | --- |
| Evaluation | One chronological 80/20 split. RF splits labeled rows, while the RNNs split after their 20-step warmup. The RNN test starts four sessions later, on August 15, 2023. | Four expanding-window tests in 2021–2024, each preceded by a validation year. Shared eligible dates and targets ending within their assigned split. |
| RF features | The paper states 13 columns. Cell 12's `FULL_FEATS` lists 12: five log-return lags, five RV lags, current `log1p(volume)`, and a sector code. Current return and current RV are intermediate columns. Sector is constant in each stock's model, so its contribution cannot be inferred from the ablation. | One pooled model on 60 flattened values from a 20-day, three-feature window plus ten ticker indicators. |
| RF fit | Cell 12 uses a training-only scaler per stock, 200 trees, depth 8, leaf minimum 5 and seed 42. The notebook uses the scikit-learn default for split candidates, which considers all features (`max_features=1.0` in the replay environment). | Train-only prepared scaling. Selected forest uses 200 trees, depth 12, leaf minimum 5 and seed 576. |
| Recurrent features and architecture | Cells 14 and 16 form sequences of 20 preceding rows with the same 12 engineered columns. The row carrying the label is excluded from its input sequence. Two layers of 64 and 32 units, dropout 0.2 and a dense head. | Sequences end at the forecast origin, have three inputs per day and use a ticker-conditioned head. Recurrent widths are 64 and 32 with selected dropout 0.1. |
| Recurrent training | The paper says the features use training statistics and the data are unshuffled. Cell 14 fits its scaler on all rows before splitting, exposing future feature statistics. It reserves the last 10% of the training sequences for validation, and array-based Keras `fit` shuffles the fitting rows by default. Epoch cap 30, batch 32, patience 5. | Training-only feature statistics, a separate validation year, shuffling within training, epoch cap 50, batch 64 and patience 5. |
| Regimes | Cell 24 fits three K-means clusters per stock on full-period trailing five-day RV, including held-out observations. It orders clusters by volatility and skips stock/regime groups with fewer than five forecasts. | Per-stock training percentiles (33rd and 67th) of trailing 20-day RV define regime boundaries for each fold. |
| GARCH | Cell 9 refits GARCH and GJR-GARCH on rolling 252-session windows and saves annualized one-step volatility. The paper describes the rolling estimation and reports VaR calibration. | GARCH(1,1) parameters are fitted per training fold and frozen, with causal state updates and an average of five future conditional variances. |

The replay and forward adaptation preserve the notebook's QLIKE calculation,
which adds `1e-12` to forecast variance. The main benchmark floors both the
realized and forecast variances at `1e-12` before taking their ratio.

Cell 21 reports error and risk metrics for RF, LSTM and GRU. Its risk test uses
returns on the forecast's index date. The GARCH VaR helper is defined in cell 9
and has no call in the notebook. The GARCH and GJR-GARCH calibration figures in
Table 2 remain unverified by this reproduction. [Keras `Model.fit`](https://keras.io/api/models/model_training_apis/#fit-method) ·
[PLOS One, Table 2](https://doi.org/10.1371/journal.pone.0354643.t002)

## Published findings

| Model | Finding in the paper | RMSE | MAE | QLIKE |
| --- | --- | ---: | ---: | ---: |
| Random Forest | Lowest reported point-forecast errors, including the lowest RMSE for each ticker | 0.0892 | 0.0614 | 0.3105 |
| GRU | Lower mean errors than LSTM on all three measures | 0.1083 | 0.0792 | 0.4618 |
| LSTM | Highest mean errors among the three ML models | 0.1192 | 0.0888 | 0.6159 |
| GARCH and GJR-GARCH | Reported 95% VaR breach rates near 5% (about 5.5% and 5.3%) | — | — | — |

The paper also reports that point-forecast errors rose in stressed regimes.
The overall error table gives point scores for RF, GRU and LSTM and shows
calibration metrics for the two GARCH models. [PLOS One, Table 2](https://doi.org/10.1371/journal.pone.0354643.t002) ·
[Table 3](https://doi.org/10.1371/journal.pone.0354643.t003) ·
[Table 5](https://doi.org/10.1371/journal.pone.0354643.t005)

## Comparison with the main benchmark

The existing held-out RF, GRU and LSTM runs share 9,850 stock-date pairs, with
identical targets and regimes. The table gives per-year RMSE pooled over stock
dates and averaged over three runs for GRU and LSTM. The RF has one run per
year. The MAE and QLIKE winners use the same aggregation. [Traditional runs](../results/traditional_test_runs.csv) ·
[Recurrent runs](../results/recurrent_test_runs.csv)

| Test year | RF RMSE | GRU RMSE | LSTM RMSE | Lowest MAE | Lowest QLIKE |
| --- | ---: | ---: | ---: | --- | --- |
| 2021 | 0.128492 | 0.124401 | **0.124091** | GRU | RF |
| 2022 | **0.171944** | 0.172080 | 0.175744 | GRU | GRU |
| 2023 | **0.130831** | 0.135078 | 0.134074 | RF | RF |
| 2024 | 0.150586 | 0.148180 | **0.147540** | LSTM | RF |

RF leads on RMSE in two of four years and on QLIKE in three. GRU improves on
LSTM's QLIKE in three years and its RMSE in one. The main benchmark files used
here report realized-volatility losses. Whether GARCH's published risk
calibration holds requires a VaR or ES backtest with aligned subsequent returns.

## Verification and interpretation

A fresh offline run reproduced the archived metrics and run metadata exactly.
An independent check rebuilt returns from adjusted closes and verified the
target windows, feature lags, and split boundaries for all 34,940 labeled rows
across both protocols and all ten stocks. The forward test dates were a subset
of the replay's test dates for every stock, with 346 shared origins per stock.

The replay's losses also match the notebook's Random Forest preprocessing and
training functions on the handoff input within floating-point tolerance.
Compared with the cached Colab output, the largest absolute stock-level RMSE
difference is about 0.000022. At four decimal places, the replay's three mean
losses match Table 2 under the notebook's overlapping label. The matched-date
adaptation is a separate experiment with forward targets and training labels
ending before the first test origin. [Matched-date results](README.md)
