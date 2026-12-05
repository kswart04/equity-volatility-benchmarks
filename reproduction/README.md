# Stage 6 — Reference study reproduction

The reference notebook's Random Forest label is five-day trailing volatility
ending one trading session after the forecast origin. Four of its five returns
are already available at the origin. The notebook replay matches the paper's
three Random Forest averages at their published precision. A separate
adaptation forecasts volatility over the five sessions immediately after the
origin. [PLOS One, Table 2](https://doi.org/10.1371/journal.pone.0354643.t002)

| Random Forest result | RMSE | MAE | QLIKE |
| --- | ---: | ---: | ---: |
| PLOS One, Table 2 | 0.0892 | 0.0614 | 0.3105 |
| Saved Colab output | 0.089162 | 0.061365 | 0.310478 |
| Local notebook replay | 0.089159 | 0.061365 | 0.310494 |
| Local notebook replay, on the adaptation's test dates | 0.089165 | 0.061243 | 0.310492 |
| Local five-day-forward adaptation | 0.136340 | 0.103193 | 0.586503 |

Each local row reports the unweighted mean of ten per-stock losses. RMSE and
MAE are in annualized decimal volatility units. On the common test dates, the
adaptation's RMSE is about 53% higher for its fully forward target. The adaptation
also purges five training rows per stock to enforce the split. The benchmark
evaluates a separate expanding-window experiment on the prepared data. Results
and methodological differences are documented in the [audit](audit.md).

## Run the Random Forest experiments

From the repository root, use the project's Python environment with the
[locked dependencies](../requirements.lock.txt). If `data/raw/prices.csv` is
absent, extract the [prepared-data handoff](../handoff/README.md). The script
builds the notebook's features directly from the handoff's raw adjusted closes
and volume and runs offline.

```bash
python -m reproduction.reproduce_random_forest
```

Both protocols train a forest per stock using 200 trees, depth 8, a minimum of
five samples per leaf, and seed 42. Each scaler is fitted to its own training
rows. The replay uses one worker for deterministic aggregation and a stable
encoding for the per-stock constant sector feature. The notebook uses all
workers and assigns sector integers by enumerating a set. The sector's scaled
value is zero for each stock in both versions.

The command writes [per-stock metrics and split dates](results/metrics.csv) and
the [run configuration, source hash, versions, and means](results/run.json).
Use `--output` for another results directory and `--prices` to point to a raw
CSV with the same ten tickers and full 2018–2024 trading calendar. The default
run regenerates both checked-in output files.
