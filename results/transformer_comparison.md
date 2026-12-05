# Five-day equity volatility forecasts, 2021–2024

The four available models were evaluated on the same 9,850 held-out stock-date pairs. Scores use annualized decimal volatility for MAE and RMSE and squared volatility for QLIKE. Lower values are better. For each Transformer, forecasts from all four test years were pooled within each seed before scoring. The table gives the mean and sample standard deviation across the three seed scores.

| Model | MAE | RMSE | QLIKE | Model size | Size definition | Archived mean fit per fold | Archived mean inference per fold |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Persistence | 0.13213 | 0.18854 | 1.58773 | 0 | No fitted coefficients | — | — |
| GARCH | 0.11264 | 0.15102 | **0.46655** | 30 | GARCH coefficients across stock models | — | — |
| Daily Transformer | 0.10386 ± 0.00099 | 0.14875 ± 0.00073 | 0.52545 ± 0.01462 | 19,113 | Trainable neural network parameters | 8.04 s | 58.8 ms |
| Patch Transformer | **0.10337** ± 0.00104 | **0.14637** ± 0.00097 | 0.54529 ± 0.01309 | 20,713 | Trainable neural network parameters | 4.15 s | 22.3 ms |

Archived neural timings average 12 reported single-threaded CPU runs per architecture. The CPU model is unavailable. Fit time includes validation and early stopping. Inference time covers one complete test fold (2,450–2,470 examples). The common-environment timing rerun includes the statistical baselines. [All-nine-model timing results](timing_cpu/timing_summary.csv)

## Performance by volatility regime

Regimes are relative to each stock's training-period distribution of trailing 20-day volatility. Each cell gives RMSE / QLIKE. Counts are unique stock-date pairs.

| Regime | Count | Persistence | GARCH | Daily Transformer | Patch Transformer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low | 2,706 | 0.1542 / 2.5556 | 0.1337 / 0.5081 | 0.1299 / 0.5901 | 0.1272 / 0.6059 |
| Medium | 3,835 | 0.1771 / 1.4118 | 0.1474 / 0.4527 | 0.1491 / 0.5322 | 0.1471 / 0.5661 |
| High | 3,309 | 0.2236 / 1.0001 | 0.1676 / 0.4486 | 0.1622 / 0.4647 | 0.1596 / 0.4717 |

## Conclusion

The patch Transformer achieved the lowest MAE and RMSE in each regime. Its RMSE improvement over GARCH was largest in the high regime (0.1596 versus 0.1676) and smallest in the medium regime (0.1471 versus 0.1474). GARCH achieved the lowest QLIKE in every regime and every test year.

The patch model also completed inference in about 38% of the daily model's time. Its RMSE advantage over the daily model varied by year. It won all three seeds in both 2021 and 2023, one seed in 2022, and two in 2024. Across seeds, the daily model had slightly lower mean RMSE in 2022 and 2024.

These results support patching when absolute forecast error and inference time are the priorities. GARCH remains competitive when scoring variance forecasts with QLIKE. Adjacent five-day targets overlap, so three-seed variability describes training sensitivity and cannot establish statistical significance. The expanded comparison includes the recurrent and traditional models. [Unified held-out comparison](held_out_comparison.md)

Run `python -m benchmark.compare_forecasts` after extracting the project's prepared data to reproduce the [full metric breakdown](held_out_comparison.csv).
