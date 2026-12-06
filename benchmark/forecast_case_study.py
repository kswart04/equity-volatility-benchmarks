"""Draw the AAPL 2022 case study from saved out-of-sample forecasts."""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from .compare_forecasts import align_forecasts, load_saved_forecasts
from .plot_results import MODEL_COLORS, MODEL_LABELS, PLOT_STYLE, save_figure


def main():
    plt.switch_backend("Agg")
    results = Path("results")
    baseline, forecasts = align_forecasts(*load_saved_forecasts(results))
    fold, ticker, seed = 2022, "AAPL", 576
    levels = ("fold", "ticker")
    case = baseline.xs((fold, ticker), level=levels)[["target", "garch"]].copy()
    comparison_models = ["XGBoost", "GRUModel", "LSTMModel"]
    case_models = ["PatchTransformer", *comparison_models]
    for model in case_models:
        case[model] = forecasts[model, seed].xs((fold, ticker), level=levels)
    dates = pd.to_datetime(case.index)
    maximum = case[["target", "garch", *case_models]].max().max() * 100

    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(3, 1, sharex=True, figsize=(10.7, 8.5), layout="constrained")
        figure.suptitle(f"{ticker} in {fold}  |  Five-day volatility forecasts", weight="bold", fontsize=15)
        for ax, models, title in (
            (axes[0], ["garch", "PatchTransformer"], "GARCH and PatchTST"),
            (axes[1], comparison_models, "XGBoost, GRU, and LSTM"),
        ):
            ax.plot(dates, case.target * 100, color="#454b52", label="Realized over next 5 sessions",
                    linewidth=1.05, alpha=0.8)
            for model in models:
                ax.plot(dates, case[model] * 100, color=MODEL_COLORS[model],
                        label=MODEL_LABELS[model], linewidth=1.45)
            ax.grid(axis="y")
            ax.set(ylim=(0, maximum * 1.05), title=title, ylabel="Annualized volatility (%)")
            ax.legend(loc="upper left", ncols=len(models) + 1, fontsize=9)

        garch_error = (case.target - case.garch).abs()
        for model in case_models:
            advantage = garch_error - (case.target - case[model]).abs()
            axes[2].plot(dates, advantage.rolling(20).mean() * 100, color=MODEL_COLORS[model],
                         label=MODEL_LABELS[model], linewidth=1.4)
        axes[2].axhline(0, color="#87929b", linewidth=0.9)
        axes[2].grid(axis="y")
        axes[2].set(title="20-forecast rolling MAE advantage over GARCH",
                    ylabel="GARCH MAE minus model (pp)", xlabel=f"Forecast date  ·  Learned-model seed {seed}",
                    xlim=(pd.Timestamp(f"{fold}-01-01"), pd.Timestamp(f"{fold}-12-31")))
        axes[2].legend(loc="upper left", ncols=4, fontsize=9)
        axes[2].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        save_figure(figure, results / "aapl_2022_forecasts.png")


if __name__ == "__main__":
    main()
