# Held-out model comparison, 2021–2024

XGBoost had the lowest overall RMSE, LSTM had the lowest MAE, and GARCH had
the lowest QLIKE. Among the seven core models, GRU had the lowest RMSE.

Every model and seed was scored on the same 9,850 stock-date pairs across four
test years. RMSE and MAE use annualized decimal volatility. QLIKE uses squared
volatility. For each Transformer and recurrent model, we pooled all four years
within each seed and averaged the three seed scores. Each traditional model
uses seed 576, and each statistical baseline contributes one deterministic
score. [Full results by year, regime, and schedule](held_out_comparison.csv)

| Model | Seeds | RMSE | RMSE seed SD | MAE | QLIKE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 1 | 0.18854 | — | 0.13213 | 1.58773 |
| GARCH | 1 | 0.15102 | — | 0.11264 | **0.46655** |
| Daily Transformer | 3 | 0.14875 | 0.00073 | 0.10386 | 0.52545 |
| PatchTST | 3 | 0.14637 | 0.00097 | 0.10337 | 0.54529 |
| Random Forest | 1 | 0.14652 | — | 0.10327 | 0.51522 |
| LSTM | 3 | 0.14665 | 0.00098 | **0.10255** | 0.53870 |
| GRU | 3 | 0.14602 | 0.00092 | 0.10285 | 0.51922 |
| Ridge Regression | 1 | 0.14764 | — | 0.10458 | 0.63009 |
| XGBoost | 1 | **0.14492** | — | 0.10278 | 0.51402 |

An em dash marks a sample standard deviation that is undefined with one
score. Seed standard deviations describe training variability on the same
held-out observations. Market-sample uncertainty concerns how scores would
vary across different market observations, with dependence from overlapping
targets and stocks observed on the same dates.

The per-stock CSV gives all three metrics for all ten tickers and nine models.
Each row covers 985 eligible dates. The scores pool the test years for each
seed before averaging across seeds. Missing seed standard deviations are
blank. [Per-stock results](held_out_per_stock.csv)

## Sensitivity to overlapping targets

Consecutive daily forecasts share four of their five future returns. Starting
from each of the first five eligible dates in each test year, we scored every
fifth eligible date and kept all stocks on each selected date. The script checks
that targets for the same stock and year within each schedule use disjoint
return windows. Each winner below is the lowest mean score across all nine
models for that schedule.

| Starting date in each fold | Stock-date pairs | Lowest RMSE | Lowest MAE | Lowest QLIKE |
| --- | ---: | --- | --- | --- |
| First | 1,990 | PatchTST (0.14565) | LSTM (0.10218) | GARCH (0.46147) |
| Second | 1,980 | GRU (0.14585) | LSTM (0.10317) | GARCH (0.47713) |
| Third | 1,960 | XGBoost (0.14197) | LSTM (0.10084) | GARCH (0.46330) |
| Fourth | 1,960 | XGBoost (0.14538) | XGBoost (0.10268) | GARCH (0.45808) |
| Fifth | 1,960 | XGBoost (0.14446) | GRU (0.10298) | GARCH (0.47275) |

GARCH led on QLIKE in every schedule. XGBoost and LSTM each led on their
respective overall metrics in three of the five schedules. PatchTST led on
RMSE in the first schedule. The schedules reuse the same market history, so
these results describe how rankings vary with the choice of forecast dates.

## Paired block-bootstrap intervals

The bootstrap uses the saved forecasts on 985 trading dates and 9,850
stock-date pairs. Within each test year it samples overlapping blocks of
consecutive trading dates with replacement, then trims the final drawn block
to preserve that year's date count. All ten stocks on a date and every model
and seed share each draw. The procedure scores each seed on the pooled sampled
rows across years and averages the seed scores afterward. [Moving-block bootstrap reference](https://doi.org/10.1214/aos/1176347265)

Each difference is XGBoost minus the comparator. Negative values favor XGBoost.
The default uses 20 trading days per block, 2,000 replications, and bootstrap
seed 202412. The 95% intervals are the 2.5th and 97.5th percentiles of the
paired differences. The CSV also reports sensitivity to 5- and 10-day blocks.
[All bootstrap results](bootstrap_comparison.csv)

At all three block lengths, the RMSE intervals fall below zero against Ridge,
the Daily Transformer, and GARCH. The RMSE intervals against Random Forest,
LSTM, GRU, and PatchTST include zero. The QLIKE intervals against GARCH are
above zero at all three block lengths. These are exploratory, unadjusted comparisons. The
intervals describe uncertainty conditional on the fitted models and the
2021–2024 evaluation period. Claims of superiority under future market
conditions require new evidence.

![Paired 95% RMSE intervals for XGBoost minus each comparator](bootstrap_rmse_intervals.png)

Regenerate the checked-in sensitivity table and the main 20-day interval plot
with this command. Running the command without flags gives the 20-day results.

```sh
python -m benchmark.bootstrap_comparison --block-length 20 --block-length 10 --block-length 5
```

## Regenerate the comparison

From the repository root, use the project environment and extract the
prepared-data handoff if needed. The command reads the saved predictions and
checks the 60 required learned-model runs against the frozen settings and
every model and seed against the baseline keys, targets, and regimes. The CSV
includes `seed_count` and leaves undefined standard deviations blank. The
terminal displays those values as `N/A`. The command also writes
`held_out_per_stock.csv`. [Prepared-data handoff](../handoff/README.md)

```sh
python -m benchmark.compare_forecasts
```

## Do the Transformers outperform recurrent networks?

Run `python -m benchmark.compare_neural` to regenerate the [paired differences](neural_comparison.csv).
Each difference is the Transformer score minus the recurrent score. Negative values favor the Transformer.
The calculation resamples 20-date blocks within each test year 2,000 times, keeping all stocks and models together.

All four pairwise 95% intervals included zero for both RMSE and MAE. For example,
patch minus GRU RMSE was 0.00035 with an interval of −0.00218 to 0.00267.
GRU had lower QLIKE than patch by 0.02608 (95% interval 0.01351 to 0.04205).
This was the only interval among twelve to exclude zero. These exploratory
intervals have no multiple-comparison adjustment. The legacy forecasts lack
complete execution metadata, so the analysis verifies forecast alignment and
saved scores but cannot establish identical runtime conditions across models.
