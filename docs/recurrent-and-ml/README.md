# Recurrent and traditional ML experiments

XGBoost had the lowest overall RMSE, LSTM had the lowest MAE, and GARCH had
the lowest QLIKE on the 9,850 held-out forecasts. GRU led the neural models
on overall RMSE and QLIKE. Ridge, Random Forest, and GARCH each led a
different error metric in the high-volatility regime. [Unified comparison](../../results/held_out_comparison.md)

## 1. Match the forecasts and select configurations

At each market close, the models forecast the annualized sample standard
deviation of the next five daily log returns. All learned models use the same
20-session history of log returns, trailing five-day volatility, and log volume.
LSTM and GRU read the three daily features as sequences with recurrent layers
of 64 and 32 units and a ticker-conditioned output head. Random Forest, Ridge,
and XGBoost flatten the history to 60 values and append ten ticker indicators.
The benchmark scores the same dates and stocks across four expanding-window
test folds from 2021 through 2024. [Data specification](../data-pipeline.md) ·
[Recurrent models](../../models/recurrent.py) · [Traditional models](../../models/traditional.py)

The search used the first fold, with training data from 2018–2019 and 2,480
validation examples from 2020. Minimum validation RMSE at seed 576 selected
each configuration. The selected settings were then used for all four test
years. [Recurrent search](../../results/recurrent_validation_search_2021.csv) ·
[Traditional search](../../results/traditional_validation_search_2021.csv) ·
[Frozen settings](../../results/selected_model_configs.json)

| Model | Selected settings | 2020 validation RMSE |
| --- | --- | ---: |
| Random Forest | 200 trees, depth 12, minimum 5 samples per leaf | 0.35721 |
| Ridge | Regularization strength α = 10 | 0.33088 |
| XGBoost | 200 trees, depth 3, learning rate 0.05, subsample 0.8 | 0.33692 |
| LSTM | Learning rate 0.001, dropout 0.1 | 0.32994 |
| GRU | Learning rate 0.0003, dropout 0.1 | 0.33249 |

## 2. Does traditional ML outperform deep learning?

XGBoost beat all four neural models on RMSE and QLIKE. LSTM had slightly lower
MAE than XGBoost. Random Forest beat the Daily Transformer and LSTM on RMSE,
and had lower QLIKE than all four neural models. Ridge beat the Daily Transformer
on RMSE and had the highest QLIKE among the learned models. GARCH still had the
lowest QLIKE overall. [Full scores and seed variability](../../results/held_out_comparison.csv)

![Overall RMSE for all nine models on 9,850 test forecasts](../../results/overall_rmse.png)

| Model | RMSE | MAE | QLIKE |
| --- | ---: | ---: | ---: |
| Persistence | 0.18854 | 0.13213 | 1.58773 |
| GARCH | 0.15102 | 0.11264 | **0.46655** |
| Daily Transformer | 0.14875 | 0.10386 | 0.52545 |
| PatchTST | 0.14637 | 0.10337 | 0.54529 |
| Random Forest | 0.14652 | 0.10327 | 0.51522 |
| Ridge | 0.14764 | 0.10458 | 0.63009 |
| XGBoost | **0.14492** | 0.10278 | 0.51402 |
| LSTM | 0.14665 | **0.10255** | 0.53870 |
| GRU | 0.14602 | 0.10285 | 0.51922 |

All three losses are lower-is-better. RMSE and MAE use annualized decimal
volatility. QLIKE evaluates the ratio of observed to forecast variance. Each
neural score pools the four test folds within a seed, then averages the scores
from seeds 576, 577, and 578. Traditional scores use one seed.

## 3. Does GRU outperform LSTM?

GRU had lower mean RMSE (0.14602 vs. 0.14665) and QLIKE (0.51922 vs. 0.53870).
LSTM had lower mean MAE (0.10255 vs. 0.10285), even though GRU had lower MAE in
two paired seeds. The RMSE difference of about 0.00063 is smaller than either
model's sample standard deviation across seeds (0.00092 for GRU and 0.00098 for
LSTM). The seed scores describe sensitivity to training randomness on the same
test dates. [Recurrent forecasts](../../results/recurrent_test_predictions.csv.gz) ·
[Recurrent run log](../../results/recurrent_test_runs.csv)

| Seed | GRU RMSE | LSTM RMSE | GRU MAE | LSTM MAE | GRU QLIKE | LSTM QLIKE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 576 | 0.14580 | **0.14552** | **0.10250** | 0.10293 | 0.51053 | **0.49772** |
| 577 | **0.14522** | 0.14729 | **0.10200** | 0.10243 | **0.53069** | 0.54613 |
| 578 | **0.14703** | 0.14713 | 0.10405 | **0.10229** | **0.51643** | 0.57224 |

Across individual test years, GRU led LSTM on mean RMSE only in 2022, and on
mean QLIKE in three years. On each of the five every-fifth-date schedules, GRU
had lower mean RMSE and QLIKE than LSTM. [Scores by year and schedule](../../results/held_out_comparison.csv)

## 4. Do Transformers improve on RNNs, and what does complexity buy?

PatchTST had lower overall RMSE than LSTM and the Daily Transformer. GRU had
lower RMSE than both Transformers. LSTM led both Transformers on MAE, and GRU
led both on QLIKE. PatchTST was the fastest neural model in the saved runs,
with a mean fit time of 4.15 seconds and a mean inference time of 22.3 ms per
test fold. The Daily Transformer logged 8.04 seconds and 58.8 ms. The recurrent
runs used the same recorded single-threaded Intel Core Ultra 9 288V setup as
the traditional runs. The Transformer walkthrough reports single-threaded
timings, and its run logs omit the CPU model. Cross-family elapsed times are
descriptive. [Transformer runs](../../results/transformer_test_runs.csv) ·
[Recurrent runs](../../results/recurrent_test_runs.csv) ·
[Traditional runs](../../results/traditional_test_runs.csv) ·
[Transformer timing notes](../transformers/README.md)

| Model | Mean fit time (s) | Mean test inference (ms) | Recorded size | Overall RMSE |
| --- | ---: | ---: | --- | ---: |
| Ridge | 0.0069 | 0.56 | 70 coefficients plus intercept | 0.14764 |
| XGBoost | 0.995 | 5.76 | 2,981 tree nodes | **0.14492** |
| PatchTST | 4.15 | 22.32 | 20,713 trainable parameters | 0.14637 |
| Daily Transformer | 8.04 | 58.83 | 19,113 trainable parameters | 0.14875 |
| LSTM | 19.42 | 137.30 | 31,465 trainable parameters | 0.14665 |
| GRU | 34.05 | 158.71 | 23,913 trainable parameters | 0.14602 |
| Random Forest | 44.08 | 67.33 | 120,965 tree nodes | 0.14652 |

Times average four fold runs for each traditional model and twelve fold–seed
runs for each neural model. Inference covers a full test fold with 2,450–2,470
rows. Neural fit times include validation and early stopping. Tree counts are
mean node counts across fitted ensembles. Each size entry uses its estimator's
own representation.

![Training time on a log scale versus held-out RMSE for the seven learned models](../../results/training_cost_rmse.png)

Ridge and XGBoost form the measured fit-time/RMSE frontier. Ridge had the
shortest fit and inference times, with RMSE about 1.9% above XGBoost. XGBoost
had better overall RMSE, MAE, and QLIKE than Random Forest and
took about one second to fit per fold on the same recorded setup. GRU had fewer
trainable parameters than LSTM and took longer to fit. Its runs averaged 14.1
epochs compared with LSTM's 11.5, so parameter count alone gives an incomplete
picture of training cost.

## 5. Which models handle high volatility best?

The regimes use each stock's training-period 33rd and 67th percentiles of
trailing 20-session volatility. All models had higher high-regime RMSE and MAE
than low-regime RMSE and MAE. On the 3,309 high-regime forecasts, Ridge led RMSE,
Random Forest led MAE, and GARCH led QLIKE. XGBoost was close to Ridge on
high-regime RMSE (0.15712 vs. 0.15686). PatchTST had the lowest high-regime
RMSE among the neural models (0.15959). [Regime breakdown](../../results/held_out_comparison.csv)

| Regime | Pairs | Lowest RMSE | Lowest MAE | Lowest QLIKE |
| --- | ---: | --- | --- | --- |
| Low | 2,706 | XGBoost (0.12652) | PatchTST (0.08588) | GARCH (0.50814) |
| Medium | 3,835 | Random Forest (0.14520) | LSTM (0.10255) | GARCH (0.45272) |
| High | 3,309 | Ridge (0.15686) | Random Forest (0.11356) | GARCH (0.44856) |

![Grouped model errors by low, medium, and high regimes for RMSE, MAE, and QLIKE](../../results/regime_errors.png)

### Per-stock performance

The heatmap shows RMSE over 985 forecasts per stock. Color represents the percent
above that stock's lowest model RMSE, and cell labels give the absolute value.
The Daily Transformer led on GOOGL, GS, JPM, and MSFT. LSTM led on AAPL and
AMZN, PatchTST on TSLA, Random Forest on CVX, XGBoost on BAC, and GARCH on XOM.
The stock-level ranks can differ from the pooled ranks because pooled RMSE
gives more weight to large absolute errors. [Figure calculations](../../benchmark/plot_results.py)

![Ten-stock RMSE heatmap with the best model highlighted in each row](../../results/stock_rmse.png)

### AAPL in 2022

The first two panels compare saved forecasts with the same realized targets
over 246 AAPL test dates. The bottom panel compares the 20-forecast rolling MAE
of each displayed learned model with GARCH in percentage points. Positive values
indicate lower MAE than GARCH. At seed 576, LSTM led this case on RMSE (0.13516), MAE
(0.10232), and QLIKE (0.35840). The advantage varied over the year. This
single-stock view complements the full benchmark, where XGBoost led overall
RMSE. [Case study generator](../../benchmark/forecast_case_study.py)

![Actual and forecast AAPL volatility in 2022 with GARCH, PatchTST, XGBoost, GRU, and LSTM](../../results/aapl_2022_forecasts.png)

## 6. Are the published findings reproducible?

The notebook replay matches the paper's reported Random Forest errors at
four decimal places (RMSE 0.0892, MAE 0.0614, QLIKE 0.3105). Its label includes
four returns already observed at the forecast origin. A separate adaptation
uses five future returns and a purged training split. It gives mean per-stock
RMSE of 0.13634 on the shared 2023–2024 test origins, compared with 0.08916 for
the replay on those origins. The main benchmark uses the fully forward target,
four test folds, and different features and aggregation. [PLOS One, Table 2](https://doi.org/10.1371/journal.pone.0354643.t002) ·
[Notebook audit](../../reproduction/audit.md) · [Replay and adaptation](../../reproduction/README.md)

The paper's Random Forest won on all three point-forecast losses. The main
benchmark's Random Forest won high-regime MAE, with other models leading the
overall metrics. The paper's GRU beat LSTM on all three overall losses. The
benchmark reproduces that ordering on RMSE and QLIKE, and LSTM leads on MAE.
The paper reports GARCH VaR breach rates near the 5% target. The benchmark
supports GARCH's QLIKE advantage, and VaR calibration remains untested here.

## 7. Are the rankings robust to overlapping targets?

Neighboring forecasts share four future returns. Each sensitivity schedule
starts from one of the first five eligible dates in each fold and keeps every
fifth date, with all stocks on that date. The script verifies that target
windows for the same stock within a schedule are disjoint. [All schedule scores](../../results/held_out_comparison.csv)

| Starting date in each fold | Pairs | Lowest RMSE | Lowest MAE | Lowest QLIKE |
| --- | ---: | --- | --- | --- |
| First | 1,990 | PatchTST (0.14565) | LSTM (0.10218) | GARCH (0.46147) |
| Second | 1,980 | GRU (0.14585) | LSTM (0.10317) | GARCH (0.47713) |
| Third | 1,960 | XGBoost (0.14197) | LSTM (0.10084) | GARCH (0.46330) |
| Fourth | 1,960 | XGBoost (0.14538) | XGBoost (0.10268) | GARCH (0.45808) |
| Fifth | 1,960 | XGBoost (0.14446) | GRU (0.10298) | GARCH (0.47275) |

GARCH's QLIKE lead persists in every schedule. XGBoost and LSTM each lead on
their overall winning metric in three schedules. The choice of starting date
changes the leading model for RMSE and MAE. These schedules reuse the same
market history, so they measure sensitivity to forecast dates.

## Reproduce the results offline

Use Python 3.12 with the [locked requirements](../../requirements.lock.txt).
Run from the repository root and extract the [prepared-data archive](../../handoff/README.md)
once if `data/prepared/` is absent. The archive supplies the raw prices,
prepared folds, and statistical forecasts. The saved Transformer predictions
and run logs are included under `results/`.

```sh
python -m pip install -r requirements.lock.txt
python -m zipfile -e handoff/prepared-data-2018-2024.zip .
python -m pytest -q

python -m benchmark.traditional_pilot
python -m benchmark.recurrent_pilot
python -m benchmark.traditional_test
python -m benchmark.recurrent_test

python -m benchmark.compare_forecasts
python -m benchmark.plot_results
python -m benchmark.forecast_case_study
```

`traditional_pilot` prints the fixed-configuration validation scores.
`recurrent_pilot` runs both hyperparameter grids by default and writes the
recurrent pilot rows, the two search tables, and the selected configurations.
The test commands regenerate the prediction exports using those configurations.
Each progress line identifies one completed model, seed, and fold. Wait for both
commands to report `Completed` before regenerating the comparison and figures.
Each command records its run ID, completion status, and checksums in
`results/<family>_test_manifest.json`. Keep the manifest with its CSV exports.
If a run is interrupted, rerun the test command for that family before
regenerating the comparison and figures.

Run the last three commands alone to regenerate the comparison table and all
five figures from the saved predictions. For the reference-study experiment,
run `python -m reproduction.reproduce_random_forest` against the same archive's
raw prices. [Reference reproduction instructions](../../reproduction/README.md)
