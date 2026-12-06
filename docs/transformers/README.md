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

The pilot and search print CSV to standard output. The test runner uses the
frozen validation settings in `results/selected_transformer_configs.json`.
It writes the per-run metrics, grouped scores, and dated predictions under
`results/`, then publishes `transformer_test_manifest.json` with the run ID,
timestamps, environment, schedule, and checksums. The comparison script writes
`held_out_comparison.csv` and blocks while any tracked run is incomplete.
The archived Transformer CSVs predate manifests. Their run ID, timestamps,
dataset and configuration hashes, export checksums, CPU model, operating
system, Python and package versions, and per-run lookback field are unavailable.
The timing method documented for those runs used a single CPU thread.
The all-nine-model timing command records a common execution environment and
includes the statistical baselines. [Timing protocol and results](../recurrent-and-ml/README.md#computational-cost-on-a-single-cpu-thread)

## 7. Does a longer history improve the forecast?

The follow-up compares 20 and 60 days on the same 4,340 training and 2,480 validation examples in the first fold. Both lengths use a common training-only scaler and the same endpoints. The 20-day input is the final 20 days of its matched 60-day window. The selected learning rates, dropout, three seeds and stopping rule are fixed. The longer window also increases the size of the learned position table. Run `python -m benchmark.lookback` to reproduce the [12 validation runs](../../results/lookback_validation.csv).

| Architecture | Days | Mean validation RMSE | Mean validation MAE | Mean inference per validation fold |
| --- | ---: | ---: | ---: | ---: |
| Daily | 20 | 0.3351 | 0.2040 | 62 ms |
| Daily | 60 | 0.3435 | 0.2105 | 192 ms |
| Patch | 20 | 0.3348 | 0.2026 | 22 ms |
| Patch | 60 | 0.3528 | 0.2141 | 108 ms |

With these training settings, both architectures were faster and more accurate with 20 days on the 2020 validation period. The smaller matched training set explains why the 20-day control is a separate run from the original pilot. A general claim about lookback length would require additional evaluation periods.

## Presentation case study and open questions

![AAPL 2022 forecast and rolling error comparison](../../results/aapl_2022_forecasts.png)

The first two panels compare forecasts from GARCH, PatchTST, XGBoost, GRU, and LSTM with the volatility realized over the next five trading days. The lower panel shows the 20-forecast rolling difference in MAE relative to GARCH. The chart illustrates one stock, year and seed. The four-year tables measure performance across all tickers. Recreate the figure using `python -m benchmark.forecast_case_study`.

The existing predictions support a paired block-bootstrap comparison that resamples contiguous trading dates together across stocks. This would quantify uncertainty in the small patch–daily error gap. New training runs could test feature ablations (remove volume or trailing volatility separately), patch length, or the effect of shared channel encoding. Each experiment should use a fixed validation protocol and report compute cost alongside accuracy. A later, untouched evaluation period would allow prospective confirmation of hypotheses developed from the existing test results.

The unified benchmark includes the Random Forest, LSTM, and GRU scores on the same dates, along with Ridge Regression and XGBoost. [Unified held-out comparison](../../results/held_out_comparison.md)

## Does the training loss change the ranking?

Run `python -m benchmark.loss_comparison` after extracting the prepared data.
The [validation results](../../results/loss_validation.csv) cover 24 patch fits and four matched GARCH scores.
For each validation year from 2020 through 2023, train on 2018 through the previous year.
Pair seeds 576–578 at learning rate 0.0003 and dropout 0.1. Both variants select checkpoints by validation MSE.
The alternative loss is r − log(r) − 1, where r is observed divided by predicted variance, each floored at 1e−12.

| Training method | Mean annual MAE | Mean annual RMSE | Mean annual QLIKE |
| --- | ---: | ---: | ---: |
| Patch, volatility MSE | 0.12673 | 0.18848 | 0.73219 |
| Patch, variance QLIKE | 0.12932 | 0.18694 | 0.59011 |
| GARCH | 0.13515 | 0.19142 | 0.64475 |

Average seed scores within years, then weight years equally. QLIKE training lowered QLIKE in 11 of 12
paired runs. It beat GARCH in 2020 and 2021 and trailed in 2022 and 2023. Excluding 2020,
GARCH averaged 0.42627 versus 0.42849 for the QLIKE-trained model. The aggregate ranking
depends on 2020. These exploratory validation scores reuse checkpoint-selection data.
The original held-out comparison remains the primary benchmark.

## How do forecasts change around volatility spikes?

Run `python -m benchmark.spike_recovery` with the prepared snapshot and saved nine-model forecasts.
For each ticker and fold, estimate the 90th percentile and median of trailing five-day volatility
from eligible training rows. Within each test year, mark a crossing above the 90th percentile
as onset and wait for the first close at or below the median before allowing a new episode.
Skip episodes already above threshold at the first close. Keep incomplete episodes for available
phases only. The five-day follow-up includes any subsequent shocks.

| Forecast close | Stock events | Lowest MAE | Patch MAE | Patch bias |
| --- | ---: | --- | ---: | ---: |
| Before crossing | 147 | GARCH 0.19038 | 0.21623 | −0.18668 |
| Crossing | 147 | GRU 0.10945 | 0.11832 | +0.01135 |
| Recovery | 143 | Random Forest 0.09672 | 0.11205 | +0.01978 |
| Five sessions after recovery | 140 | XGBoost 0.09927 | 0.10253 | −0.00648 |

Bias is forecast minus actual annualized volatility. Average errors across seeds within events.
Each forecast targets the next five returns. The prior target contains the crossing-day return,
whereas the onset target starts the following session. Events are identified retrospectively.
The change in errors therefore cannot establish advance detection or reaction speed.
These are the original held-out models, including the MSE-trained patch model.

[Event dates](../../results/spike_dates.csv) · [All nine models](../../results/spike_scores.csv) ·
[Patch minus GRU MAE intervals](../../results/spike_intervals.csv)

We resampled 20-date blocks within test years 2,000 times (seed 576), keeping stocks together
and using the same sampled dates for both models. All four exploratory 95% intervals include zero.

## Interval 4. Architecture and inference cost

Run `python -m benchmark.architecture` and `python -m benchmark.plot_architecture`.
The screen uses 2020 and 2023 validation, seeds 576–578 and both model families.
Each run uses a fixed shuffled order per seed, the original family learning rate, MSE and 20 days.
The base uses width 32, four heads, two blocks and feed-forward width 64.
Light removes one block, deep adds one, heads uses eight heads, wide doubles both widths,
and tiny uses width 16, two heads, one block and feed-forward width 32.

The light daily model averaged 0.22978 RMSE against 0.23125 for base and reduced
warm batch latency from 1.76 to 0.84 ms. Differences are exploratory. Four concurrent
single-thread workers shared the CPU. Each point averages six runs, each timed using
the median of 31 warm calls. The [run table](../../results/architecture_validation.csv)
includes single-example latency, training time and RMSE by regime.

![Validation accuracy and batch latency](../../results/architecture_frontier.png)

## Interval 5. Which inputs help?

Run `python -m benchmark.feature_study`. We retrained the original MSE patch model under
seven conditions, four validation years (2020–2023) and three seeds. Masking standardized
channels at zero and assigning one shared ticker ID for the no-ticker condition preserves
network size. The single-feature runs retain ticker identity. Returns plus ticker had the
lowest mean RMSE (0.18577 versus 0.18848 for full), MAE and QLIKE, with lower RMSE than
full in three years. The full model did better in 2023. Removing volume alone helped most
in 2020. These are exploratory validation comparisons. [All runs](../../results/feature_validation.csv)
and [full-model validation forecasts](../../results/patch_validation.csv.gz).

## Interval 6. Combine patch and GARCH forecasts

Run `python -m benchmark.hybrid` after Interval 5. The forecast is a weighted average
of annualized volatilities. Select the patch fraction from 0%, 25%, 50%, 75% and 100%
by minimum prior-year validation RMSE averaged over seeds. Ties favor less patch weight.
Freeze that fraction for the next year. The selected fractions were 0%, 75%, 50% and
100% for 2021 through 2024. The remaining weight goes to GARCH.

Across the 9,850 test pairs, pooled RMSE was 0.14530 versus patch 0.14637 and GARCH
0.15102. MAE was 0.10482 versus patch 0.10337. QLIKE was 0.49324 versus GARCH 0.46655.
Pool annual squared RMSE by sample count before taking the square root within each
seed, then average seeds. For MAE and QLIKE use sample-weighted annual means.
The blend beat both standalone models on RMSE in 2022 and 2023. This exploratory
extension uses previously analyzed years and needs independent confirmation.
[Validation grid and frozen test scores](../../results/hybrid_scores.csv)
