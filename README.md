# Equity Volatility Benchmarks

This COMP 576 project benchmarks nine models for five-day equity volatility
forecasting. On 9,850 held-out stock-date pairs, XGBoost had the lowest observed
RMSE, LSTM had the lowest MAE, and GARCH had the lowest QLIKE.
[Held-out results](results/held_out_comparison.md) · [Per-stock scores](results/held_out_per_stock.csv)

The additional held-out **2025 dataset is ready**: [download/extract and run](docs/data-2025.md).
The existing test, baseline and comparison commands now default to **2021–2025**.
They automatically prepare all five folds offline and save learned-model results
under `results/2021-2025`. Use `--years 2025` for 2025 alone, or
`--years 2021 2022 2023 2024` to reproduce the original four-year schedule.

## Set up the project

Use Python 3.12 in a fresh virtual environment. The timing rerun and reference
replay record Python 3.12.14. Required versions include NumPy 2.5.5, pandas
3.1.2, PyTorch 2.15.0, scikit-learn 1.9.1, XGBoost 3.4.1, arch 9.0.0,
exchange-calendars 4.13.4, yfinance 1.8.0, and Matplotlib 3.10.8. The files
below record all direct requirements and the pinned environment.
[Dependencies](requirements.txt) ·
[Lock file](requirements.lock.txt)

From the repository root, create and activate the environment. On macOS or
Linux, use `python3.12 -m venv .venv` and `source .venv/bin/activate`. On
Windows PowerShell, use `py -3.12 -m venv .venv` and
`.\.venv\Scripts\Activate.ps1`. Then run the following commands.

```sh
python -m pip install -r requirements.lock.txt
python -m pip check
python -m zipfile -e handoff/prepared-data-2018-2024.zip .
python -m pytest -q
```

The checked handoff supplies the exact raw input, prepared folds, and baseline
forecasts under `data/`. Extract it in a fresh checkout or an extracted
submission. The project can evaluate saved forecasts and rebuild tables and
plots offline after dependency installation. [Handoff and checksum](handoff/README.md)

## Models and frozen settings

| Model | Primary configuration |
| --- | --- |
| Historical volatility persistence | Trailing five-day annualized sample volatility |
| GARCH(1,1) | Zero-mean Gaussian, fitted per stock and fold with causal variance updates |
| Random Forest | 200 trees, maximum depth 12, at least 5 samples per leaf |
| Ridge Regression | Regularization strength 10 |
| XGBoost | 200 trees, maximum depth 3, learning rate 0.05, subsampling 0.8, squared-error objective |
| LSTM | Two recurrent layers of widths 64 and 32, learning rate 0.001 |
| GRU | Two recurrent layers of widths 64 and 32, learning rate 0.0003 |
| Daily Transformer | Two encoder blocks with 4 attention heads, daily tokens, learning rate 0.001 |
| PatchTST-based Transformer | Two shared encoder blocks with 4 attention heads, five-day patches, learning rate 0.0003 |

All four neural models use dropout 0.1, Adam, MSE, batch size 64, and at most
50 epochs. Training stops after five epochs without validation improvement
and restores the best checkpoint. The learned configurations were selected
by 2020 validation RMSE after training on 2018–2019, then frozen for all test
folds. [Traditional and recurrent settings](results/selected_model_configs.json) ·
[Transformer settings](results/selected_transformer_configs.json)

## Evaluation

The dataset contains daily Yahoo Finance adjusted closes and volumes for
AAPL, MSFT, GOOGL, AMZN, TSLA, JPM, GS, BAC, XOM, and CVX from 2018 through
2024. At the forecast origin, learned models use the last 20 sessions of log
returns, trailing five-day volatility, and `log1p(volume)`. The target is the
annualized sample standard deviation of returns over the next five sessions.

The four expanding-window folds hold out 2021–2024. Each fold trains on the
history through two years before its test year and validates on the preceding
year. Targets that extend past their assigned split are purged. Scaling and
each stock's regime thresholds are estimated from training data. All models
score the same eligible stock-date pairs. [Data and split specification](docs/data-pipeline.md)

The comparison expects 60 learned-model runs across the four folds. Four
neural models use seeds 576, 577, and 578 for 48 runs. Three traditional models
use one run per fold at seed 576 for 12 runs. The two deterministic baselines
each produce one test forecast set per fold. RMSE and MAE use annualized
decimal volatility. QLIKE is a unitless loss on forecast and realized
variance. For neural models, each seed is scored on the pooled test rows before
averaging across seeds. `seed_count` is one for each traditional model and
baseline and three for each neural model. Seed standard deviations are
undefined with one score and appear as blank CSV cells, `N/A` in terminal
output, or a dash in tables.

## Regenerate tables and figures from saved forecasts

```sh
python -m benchmark.compare_forecasts
python -m benchmark.bootstrap_comparison --block-length 20 --block-length 10 --block-length 5
python -m benchmark.plot_results
python -m benchmark.forecast_case_study
```

These commands use the saved forecasts and regenerate the main and per-stock
tables, the bootstrap CSV, and six figures. The paired bootstrap draws 2,000
samples of trading-date blocks within test years for each block length. Stocks
on the same date stay together, and every model and seed uses the same draw.
The default block length is 20 sessions. Its percentile intervals are
exploratory and conditional on the fitted models and observed period.
[Bootstrap method and results](results/held_out_comparison.md#paired-block-bootstrap-intervals)

## Rerun experiments

The three held-out runners now default to the five 2021–2025 folds, using the
frozen configurations and writing predictions, run logs, and grouped metrics
under `results/2021-2025/`. On first use, the combined dataset is built offline
from the checked 2025 handoff. Use `--output` to choose another results directory.
The archived scores above still describe the completed 2021–2024 experiments;
changing the runner default does not create new trained results.

```sh
python -m benchmark.transformer_test
python -m benchmark.recurrent_test
python -m benchmark.traditional_test
```

The handoff already includes the statistical forecasts. For a fresh baseline
run, use `python -m benchmark baselines --output dist/statistical-rerun`.
For separate seed-sensitivity runs of Random Forest and XGBoost, use
`python -m benchmark.traditional_test --multi-seed`. The primary comparison
continues to use the single-seed exports. Validation commands and the
download-and-build path are documented separately. [Transformer experiments](docs/transformers/README.md) ·
[Recurrent and traditional experiments](docs/recurrent-and-ml/README.md) ·
[Rebuild the data pipeline](docs/data-handoff.md#reproduce-from-scratch)

The timing suite runs all nine models sequentially on one CPU thread with
seed 576 for the learned models. It records fit and inference times, hardware,
software versions, and model-size definitions. The GARCH fit time sums ten
stock-level fits per fold, and its inference time includes causal state warmup.
Persistence has an inference time and no fitting step. Rerun the suite with
`python -m benchmark.timing --output dist/timing-rerun`. Compare elapsed times
within the recorded environment. [Timing protocol and results](docs/recurrent-and-ml/README.md#computational-cost-on-a-single-cpu-thread)

## Reference-study reproduction

The separate Random Forest replay matches the study's three published scores
at their reported precision. The notebook's target includes four returns known
at the forecast origin. The forward adaptation uses only the next five
returns and purges labels that reach the first test origin. On 346 common
origins per stock, the replay and adaptation have mean RMSE of 0.089165 and
0.136340 under their respective targets. These protocols use per-stock forests
and a single split. The primary benchmark uses separate expanding-window
experiments. To rerun both reference protocols in a new directory, use
`python -m reproduction.reproduce_random_forest --output dist/reference-recheck`.
[Reference-study audit](reproduction/audit.md) · [Matched-date results](reproduction/README.md)

## Limitations

- The evaluation covers ten U.S. equities and four test years. Results describe this sample and period.
- Adjacent targets share future returns, and stocks can move together. Seed dispersion describes training variability on fixed observations. Bootstrap intervals describe sampling uncertainty over date blocks and are unadjusted for multiple comparisons.
- GARCH maps conditional variances to a volatility forecast, which is a proxy for the conditional mean of the target. The benchmark evaluates point forecasts and leaves VaR and expected shortfall calibration outside its scope.
- Wall times depend on hardware and software. The archived Transformer logs omit CPU details, so cross-family timing uses the separate common-environment run.

## Build the submission ZIP

```sh
python -m scripts.package_submission
```

This writes `dist/equity-volatility-benchmarks-submission.zip` from source,
tests, documentation, dependency files, the checked handoff, frozen settings,
and completed results and figures. The ZIP uses the handoff archive in place
of extracted data and excludes local environments, caches, run archives, and
Git metadata. Extract it and follow the setup steps above to work from a clean
copy.

## Team

- **Keanu Swart** develops and trains the two Transformer models and measures their efficiency.
- **Tolga Destici** handles data preparation, leakage checks, and the statistical baselines.
- **James Vescovo** leads the team and implements Random Forest and the recurrent models, including reproduction of selected baselines from the reference study.

## References

- [Pragadeeshwaran et al., stock-level volatility forecasting benchmark](https://doi.org/10.1371/journal.pone.0354643)
- [Nie et al., PatchTST](https://arxiv.org/abs/2211.14730)
- [yfinance, the data acquisition library](https://github.com/ranaroussi/yfinance)
