# Reference-study reproduction

The reference notebook's Random Forest label is five-day trailing volatility
ending one trading session after the forecast origin. Four of its five returns
are already available at the origin. The replay matches the paper's three
Random Forest averages at their published precision on the handoff snapshot.
The forward adaptation forecasts volatility over the next five sessions,
using a purged split. It answers a different forecasting question.
[Published results](https://doi.org/10.1371/journal.pone.0354643.t002) ·
[Notebook at the reviewed revision](https://github.com/pragadeeshwaran7/Volatality_analysis/blob/150f232d479ba47d5bf58efcb63363588353a8e2/Volatility_Analysis_Colab.ipynb)

| Random Forest result | RMSE | MAE | QLIKE |
| --- | ---: | ---: | ---: |
| PLOS One, Table 2 | 0.0892 | 0.0614 | 0.3105 |
| Saved Colab output | 0.089162 | 0.061365 | 0.310478 |
| Local notebook replay | 0.089159 | 0.061365 | 0.310494 |
| Local notebook replay, on the adaptation's test dates | 0.089165 | 0.061243 | 0.310492 |
| Local five-day-forward adaptation | 0.136340 | 0.103193 | 0.586503 |

Each local row reports the unweighted mean of ten per-stock scores. RMSE and
MAE are in annualized decimal volatility units. The matched comparison uses
346 origins per stock, from August 9, 2023 through December 20, 2024. On those
origins, the adaptation's RMSE is 0.047175 higher, about 53%. MAE increases by
0.041950 and QLIKE by 0.276011. Each protocol is scored against its own target.
The comparison reflects the combined change in target and training cutoff.
The primary nine-model comparison uses a separate expanding-window protocol
and reads only the main benchmark's forecast exports. [Protocol audit](audit.md)

## Run the Random Forest experiments

From the repository root, use the project's Python environment with the
[locked dependencies](../requirements.lock.txt). If `data/raw/prices.csv` is
absent, extract the [prepared-data handoff](../handoff/README.md). The script
builds the notebook's features directly from the handoff's raw adjusted closes
and volume and runs offline.

```sh
python -m reproduction.reproduce_random_forest --output dist/reference-recheck
```

Both protocols train a forest per stock using 200 trees, depth 8, a minimum of
five samples per leaf, and seed 42. Each scaler is fitted to its own training
rows. The replay uses one worker for deterministic aggregation and a stable
encoding for the per-stock constant sector feature. The notebook uses all
workers and assigns sector integers by enumerating a set. The sector's scaled
value is zero for each stock in both versions.

The command writes the per-stock metrics and split dates, plus the run
configuration, source hash, versions, and means. The archived outputs match a
fresh run on the checked handoff. [Per-stock metrics](results/metrics.csv) ·
[Archived run configuration](results/run.json)
Use `--prices` to point to a raw CSV with the same ten tickers and full
2018–2024 trading calendar. The default output directory is
`reproduction/results`, which contains the checked-in files.
