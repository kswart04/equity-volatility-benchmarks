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
from seeds 576, 577, and 578. Traditional models use seed 576, and each
statistical baseline contributes one deterministic score. The comparison CSV
records `seed_count` and leaves seed standard deviations blank for these
single-score rows. The terminal displays them as `N/A`.

## 3. Does GRU outperform LSTM?

GRU had lower mean RMSE (0.14602 vs. 0.14665) and QLIKE (0.51922 vs. 0.53870).
LSTM had lower mean MAE (0.10255 vs. 0.10285), even though GRU had lower MAE in
two paired seeds. The RMSE difference of about 0.00063 is smaller than either
model's sample standard deviation across seeds (0.00092 for GRU and 0.00098 for
LSTM). The seed scores describe sensitivity to training randomness on the same
test dates. Market-sample uncertainty concerns changes in scores across market
observations. Overlapping five-day targets and the shared trading dates across
stocks make those observations dependent. [Recurrent forecasts](../../results/recurrent_test_predictions.csv.gz) ·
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
led both on QLIKE.

### Computational cost on a single CPU thread

The timing experiment runs all nine models sequentially on the same machine.
It uses the frozen settings and seed 576 for every learned model, with one
measurement per model and fold. The deterministic baselines need no seed.
The archived Transformer run logs omit the CPU model, so cross-family timing
comparisons use this separate rerun. The recorded setup was an Intel Core
Ultra 9 288V on Windows 11 with Python 3.12.14, running on one CPU thread.
[Per-fold timing runs](../../results/timing_cpu/timing_runs.csv) ·
[Timing summary](../../results/timing_cpu/timing_summary.csv) ·
[Recorded hardware and package versions](../../results/timing_cpu/timing_environment.json)

| Model | Mean fit time (s) | Mean inference time (ms) | Model size | Size definition |
| --- | ---: | ---: | ---: | --- |
| Persistence | — | 0.09 | 0 | No fitted coefficients |
| GARCH | 0.1393 | 108.15 | 30 | GARCH coefficients across ten stock models |
| Random Forest | 38.53 | 38.26 | 120,965 | Random Forest tree nodes |
| Ridge | 0.0045 | 0.37 | 71 | Regression coefficients plus intercept |
| XGBoost | 0.7803 | 3.67 | 2,981 | XGBoost tree nodes |
| LSTM | 16.29 | 85.47 | 31,465 | Trainable neural network parameters |
| GRU | 28.80 | 120.33 | 23,913 | Trainable neural network parameters |
| Daily Transformer | 22.39 | 155.77 | 19,113 | Trainable neural network parameters |
| PatchTST | 16.33 | 118.50 | 20,713 | Trainable neural network parameters |

The clock measures wall time using prepared inputs. It excludes disk reads,
split loading, metric calculation, and output writing. Neural fit time includes
model and optimizer setup, validation, early stopping, and checkpoint
restoration. Neural inference includes test-batch iteration. Traditional fit
and inference include feature conversion, with inference also applying any
forecast floor. These learned-model inference times cover 2,450–2,470 test
forecasts per fold.

GARCH fit time sums the ten stock-level fits within a fold. Its inference time
includes the causal pass from the first observed return through the last test
origin and the alignment of forecasts to the test rows. This includes the
state warmup needed before the test period. Persistence copies the prepared
trailing five-day volatility for the same test rows and has no fitting step.
Each `model_size` is reported in the units of its `size_definition`. GARCH
counts three fitted coefficients per stock and excludes the updated variance
state. Tree sizes average node counts across the fitted ensembles for the four
folds.

The figure pairs the single-seed fit timings with the published held-out
RMSE. Persistence appears in the table because fit time is undefined for its
forecast rule and the plot uses a logarithmic time axis.

![Single-threaded CPU fit time versus held-out RMSE](../../results/training_cost_rmse.png)

Run this command from the repository root with the locked dependencies and
prepared data.

```sh
python -m benchmark.timing --output results/timing-rerun
```

Add `--fold 2021` for a single-fold run. The command writes fresh timing files
to its own directory alongside the saved accuracy results.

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

The per-stock export covers the same 985 test dates for each ticker. It gives
RMSE, MAE, QLIKE, seed counts, and seed standard deviations for all nine
models. [Per-stock results](../../results/held_out_per_stock.csv)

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

The paired moving-block bootstrap estimates uncertainty in XGBoost's loss
differences using shared blocks of dates across all stocks and models. It keeps
the fitted models and seed aggregation fixed. The intervals are exploratory and
conditional on the observed test years. [Method and sensitivity results](../../results/held_out_comparison.md#paired-block-bootstrap-intervals)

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
python -m benchmark.bootstrap_comparison --block-length 20 --block-length 10 --block-length 5
python -m benchmark.plot_results
python -m benchmark.forecast_case_study
```

`traditional_pilot` prints the fixed-configuration validation scores.
`recurrent_pilot` runs both hyperparameter grids by default and writes the
recurrent pilot rows, the two search tables, and the selected configurations.
The test commands regenerate the prediction exports using those configurations.
Each progress line identifies one completed model, seed, and fold. The
`Completed` message confirms that the full schedule passed validation and the
files were saved. Regenerate the comparison and figures after both test commands
report `Completed`.
All three test runners record a run ID, UTC timestamps, model and seed
schedule, dataset and configuration hashes, package versions, and computing
environment in `results/<family>_test_manifest.json`. The comparison requires
a completed manifest and matching exports for tracked runs. A failed or
interrupted attempt blocks the comparison while the previous valid exports
remain available under `results/.test_runs/<family>/`. Rerun the interrupted
family before regenerating the comparison and figures. Keep the manifest
with the three CSV exports when moving a completed run.

The committed legacy runs predate these manifests. Their run IDs, timestamps,
dataset manifest hashes, and export checksums are unavailable. The archived
recurrent and traditional logs contain configuration hashes and environment
details. The Transformer archive also lacks those fields and its per-run
lookback field. The comparison reports the missing metadata and checks the
archived forecasts and recorded settings. [Transformer reproduction](../transformers/README.md#reproduce-the-experiments)

Run the last four commands alone to regenerate the comparison tables and all
six figures from the saved predictions. For the reference-study experiment,
run `python -m reproduction.reproduce_random_forest` against the same archive's
raw prices. [Reference reproduction instructions](../../reproduction/README.md)

### Optional traditional-model seed robustness

```sh
python -m benchmark.traditional_test --multi-seed
```

This runs Random Forest and XGBoost with seeds 576, 577, and 578 on all four
folds and evaluates deterministic Ridge once per fold. The selected settings
and chronological splits are the same as in the primary run. The command
writes predictions, metrics, and a manifest under
`results/traditional_seed_robustness/`. When `--output` is supplied, that
directory is created inside the chosen output path. The published comparison
continues to read the primary single-seed traditional exports.
