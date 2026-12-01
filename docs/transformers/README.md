# Transformer experiments for five-day volatility forecasting

## 1. Define one forecast

At each stock's close on trading day *t*, use the latest 20 days of log return, trailing five-day volatility, and log-transformed volume. The target is the sample standard deviation of the next five log returns multiplied by √252. Both models receive a ticker ID and return one positive annualized volatility estimate. The prepared data covers ten US equities from 2018 through 2024. [Data specification](../data-pipeline.md)

## 2. Build and check the two models

The daily Transformer projects each day's three features into one token. The compact PatchTST-based model divides each feature into four five-day patches and applies the same encoder to each feature independently. Both use learned positions, two encoder blocks, four attention heads, embedding width 32 and feed-forward width 64. Each model averages its encoded tokens over time, combines the resulting summary with a ticker embedding and produces a forecast through a Softplus head. We checked predictions and gradients on synthetic windows and then on a batch from the prepared dataset. [PyTorch implementation](../../models/volatility.py)

## 3. Pilot the training loop

The first fold trained on 2018–2019 and validated on 2,480 forecasts from 2020. Adam minimized volatility MSE in batches of 64, with a maximum of 50 epochs and early stopping after five epochs without improvement. The best validation checkpoint was restored. At learning rate 0.001 and dropout 0.1, daily and patch validation RMSE were 0.3356 and 0.3471. Persistence scored 0.3157. Both Transformers had lower MAE than persistence. [Pilot results](../../results/transformer_pilot_2021.csv)

## 4. Select configurations using validation forecasts

At seed 576, each architecture ran all four combinations of learning rate (0.001 or 0.0003) and dropout (0.1 or 0.2). Minimum validation RMSE selected 0.001 for daily and 0.0003 for patch, both with dropout 0.1. Patch validation RMSE improved to 0.3434. These settings were frozen before evaluating the test years. [Eight validation runs](../../results/transformer_validation_search_2021.csv)

## 5. Test on four expanding-window folds

For each test year from 2021 through 2024, training began in 2018 and validation used the preceding year. Each fold used training-only scaling and excluded targets crossing split boundaries. Seeds 576, 577 and 578 produced 24 neural runs. We matched all models on the same 9,850 held-out ticker-date pairs, pooled the four years within each seed and then averaged scores across seeds. Lower is better for all three metrics.

| Model | MAE | RMSE | QLIKE |
| --- | ---: | ---: | ---: |
| Persistence | 0.13213 | 0.18854 | 1.58773 |
| GARCH | 0.11264 | 0.15102 | **0.46655** |
| Daily Transformer | 0.10386 | 0.14875 | 0.52545 |
| Patch Transformer | **0.10337** | **0.14637** | 0.54529 |

Patch had the lowest RMSE within each volatility regime. Its advantage over daily varied by year, with daily ahead in 2022 and 2024. Patch averaged 4.15 seconds to fit and 22.3 milliseconds to forecast a test fold, compared with 8.04 seconds and 58.8 milliseconds for daily on the same single-threaded CPU setup. Early stopping affects total fit time. [Regime scores, seed variability and timing](../../results/transformer_comparison.md)

## 6. Check sensitivity to overlapping targets

Consecutive daily forecasts share four of their five future returns. We repeated scoring using every fifth eligible forecast date, starting from each of the first five dates in each test year. All tickers on a date stayed together. We checked the recorded target end dates to verify that consecutive windows within each stock and schedule used disjoint future returns.

| Starting date within each fold | Stock-date pairs | Daily RMSE | Patch RMSE | GARCH RMSE |
| --- | ---: | ---: | ---: | ---: |
| First | 1,990 | 0.14872 | 0.14565 | 0.15009 |
| Second | 1,980 | 0.14969 | 0.14758 | 0.15159 |
| Third | 1,960 | 0.14756 | 0.14506 | 0.14947 |
| Fourth | 1,960 | 0.14907 | 0.14689 | 0.15093 |
| Fifth | 1,960 | 0.14867 | 0.14665 | 0.15298 |

Patch led on RMSE and GARCH led on QLIKE on all five schedules. The smaller MAE difference between the Transformers was less stable: daily edged out patch on the second schedule. The schedules reuse the same market history and can share future returns across schedules. This sensitivity check describes ranking stability; it does not establish statistical significance. [All scores by schedule](../../results/held_out_comparison.csv)

## Reproduce the experiments

From the repository root, install the project requirements in a Python environment and extract the prepared snapshot. To reproduce just the comparison and overlap check, run the first and last commands using the committed prediction files.

```sh
python -m zipfile -e handoff/prepared-data-2018-2024.zip .
python -m benchmark.transformer_pilot
python -m benchmark.transformer_pilot --search
python -m benchmark.transformer_test
python -m benchmark.compare_forecasts
```

The pilot and search print CSV to standard output. The test runner writes per-run metrics, per-stock and regime scores, and dated predictions under `results/`. The comparison script writes `held_out_comparison.csv`. Runtime depends on hardware and software versions.

## Remaining experiments

The core Transformer benchmark is complete. A useful optional extension is a controlled 20-day versus 60-day lookback comparison. Build both window lengths with identical forecast dates, use the same folds, seeds and feature definitions, and compare validation accuracy and runtime before interpreting any additional test results. The seven-model conclusion still requires aligned Random Forest, LSTM and GRU forecasts.
