# Held-out model comparison, 2021–2024

XGBoost had the lowest overall RMSE, LSTM had the lowest MAE, and GARCH had
the lowest QLIKE. Among the seven core models, GRU had the lowest RMSE.

Every model and seed was scored on the same 9,850 stock-date pairs across four
test years. RMSE and MAE use annualized decimal volatility. QLIKE uses squared
volatility. For each Transformer and recurrent model, we pooled all four years
within each seed and averaged the three seed scores. The traditional estimators
use one seed each. [Full results by year, regime, and schedule](held_out_comparison.csv)

| Model | RMSE | MAE | QLIKE |
| --- | ---: | ---: | ---: |
| Persistence | 0.18854 | 0.13213 | 1.58773 |
| GARCH | 0.15102 | 0.11264 | **0.46655** |
| Daily Transformer | 0.14875 | 0.10386 | 0.52545 |
| PatchTST | 0.14637 | 0.10337 | 0.54529 |
| Random Forest | 0.14652 | 0.10327 | 0.51522 |
| LSTM | 0.14665 | **0.10255** | 0.53870 |
| GRU | 0.14602 | 0.10285 | 0.51922 |
| Ridge Regression | 0.14764 | 0.10458 | 0.63009 |
| XGBoost | **0.14492** | 0.10278 | 0.51402 |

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

## Regenerate the comparison

From the repository root, use the project environment and extract the
prepared-data handoff if needed. The command reads the saved predictions and
checks every model and seed against the baseline keys, targets, and regimes.
The CSV includes sample counts and standard deviations across training seeds
where multiple seeds are available. [Prepared-data handoff](../handoff/README.md)

```sh
python -m benchmark.compare_forecasts
```
