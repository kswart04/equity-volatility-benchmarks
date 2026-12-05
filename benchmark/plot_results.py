"""Render the accuracy, regime, stock and training-cost figures from saved runs."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .compare_forecasts import FORECAST_KEYS, compare, load_saved_forecasts


MODEL_LABELS = {
    "persistence": "Persistence", "garch": "GARCH", "DailyTransformer": "Daily Transformer",
    "PatchTransformer": "PatchTST", "GRUModel": "GRU", "LSTMModel": "LSTM",
    "RandomForest": "Random Forest", "Ridge": "Ridge", "XGBoost": "XGBoost",
}
MODEL_COLORS = {
    "persistence": "#687784", "garch": "#a55527", "DailyTransformer": "#5279ae",
    "PatchTransformer": "#176787", "GRUModel": "#6d54a2", "LSTMModel": "#b34a72",
    "RandomForest": "#487e6d", "Ridge": "#649268", "XGBoost": "#107451",
}
REGIME_COLORS = {"low": "#578db4", "medium": "#6e6a9e", "high": "#b85a39"}
PLOT_STYLE = {
    "axes.labelcolor": "#283743", "axes.edgecolor": "#afb9c2", "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "font.size": 11, "text.color": "#1f2d3b", "xtick.color": "#3e5060", "ytick.color": "#3e5060",
    "grid.color": "#e3e8ed", "legend.frameon": False, "savefig.dpi": 170,
}


def save_figure(figure, path):
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def plot_overall(overall, path):
    rmse = overall.rmse.sort_values()
    figure, ax = plt.subplots(figsize=(8.5, 4.9), layout="constrained")
    bars = ax.barh([MODEL_LABELS[model] for model in rmse.index], rmse,
                   color=[MODEL_COLORS[model] for model in rmse.index], zorder=3)
    ax.bar_label(bars, fmt="%.5f", padding=6)
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    count = int(overall.samples.iloc[0])
    ax.set(xlim=(0, rmse.max() * 1.18), xlabel="RMSE (annualized decimal volatility)",
           title=f"Held-out RMSE across {count:,} stock-date pairs")
    save_figure(figure, path)


def plot_regimes(summary, model_order, path):
    figure, axes = plt.subplots(1, 3, sharey=True, figsize=(12.5, 5.5), layout="constrained")
    positions = np.arange(len(model_order))
    metrics = [("rmse", "RMSE"), ("mae", "MAE"), ("qlike", "QLIKE")]
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        for step, (regime, color) in enumerate(REGIME_COLORS.items(), start=-1):
            scores = summary.xs(regime).loc[model_order]
            count = int(scores.samples.iloc[0])
            ax.barh(positions + step * 0.24, scores[metric], height=0.22, color=color,
                    label=f"{regime.capitalize()} ({count:,})", zorder=3)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
        ax.set(xlim=(0, None), title=label)
    axes[0].set_yticks(positions, [MODEL_LABELS[model] for model in model_order])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.suptitle("Forecast error by volatility regime", weight="bold")
    figure.legend(handles, labels, loc="outside lower center", ncols=3)
    save_figure(figure, path)


def stock_rmse(baseline, forecasts):
    """Pool test years by stock and seed, then average RMSE across seeds."""
    keys = [*FORECAST_KEYS, "model", "seed", "forecast"]
    rows = pd.concat([
        forecasts[keys],
        baseline.assign(model="persistence", seed=0, forecast=baseline.persistence)[keys],
        baseline.assign(model="garch", seed=0, forecast=baseline.garch)[keys],
    ], ignore_index=True).merge(baseline[[*FORECAST_KEYS, "target"]], on=FORECAST_KEYS, validate="many_to_one")
    rows["squared_error"] = (rows.forecast - rows.target) ** 2
    per_seed = np.sqrt(rows.groupby(["ticker", "model", "seed"]).squared_error.mean())
    return per_seed.groupby(level=["ticker", "model"]).mean().unstack("model")


def plot_stocks(stock_scores, model_order, path):
    rmse = stock_scores[model_order]
    excess = rmse.div(rmse.min(axis=1), axis=0).sub(1)
    figure, ax = plt.subplots(figsize=(11.6, 6.2), layout="constrained")
    heatmap = ax.imshow(excess, cmap="YlGnBu", aspect="auto", vmin=0)
    colorbar = figure.colorbar(heatmap, ax=ax, pad=0.025, format=PercentFormatter(xmax=1))
    colorbar.set_label("RMSE above the stock's lowest score")
    ax.set_xticks(range(len(model_order)), [MODEL_LABELS[model] for model in model_order],
                  rotation=28, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rmse)), rmse.index)
    ax.tick_params(length=0)
    ax.set_title("Held-out RMSE by stock and model")
    for row, values in enumerate(rmse.to_numpy()):
        for column, value in enumerate(values):
            shade = heatmap.norm(excess.iat[row, column])
            ax.text(column, row, f"{value:.4f}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if shade > 0.58 else "#1f2d3b",
                    weight="bold" if value == values.min() else "normal")
    save_figure(figure, path)


def plot_training_cost(overall, runs, path):
    costs = runs.groupby("model").fit_seconds.mean().to_frame().join(overall.rmse)
    figure, ax = plt.subplots(figsize=(8.7, 5.2), layout="constrained")
    for row in costs.itertuples():
        ax.scatter(row.fit_seconds, row.rmse, s=72, color=MODEL_COLORS[row.Index], zorder=3)
        move_left = row.fit_seconds > 20
        ax.annotate(MODEL_LABELS[row.Index], (row.fit_seconds, row.rmse), fontsize=10,
                    xytext=(-6, -15) if move_left else (6, 8), textcoords="offset points",
                    ha="right" if move_left else "left")
    ax.grid()
    ax.set(xscale="log", xlabel="Mean fit time per fold and seed (seconds, log scale)",
           ylabel="Held-out RMSE (annualized decimal volatility)",
           title="Training cost and test accuracy for learned models")
    ax.set_ylim(costs.rmse.min() - 0.00065, costs.rmse.max() + 0.00075)
    save_figure(figure, path)


def main():
    plt.switch_backend("Agg")
    results = Path("results")
    baseline, forecasts, runs = load_saved_forecasts(results)
    summary = compare(baseline, forecasts, runs)
    overall = summary.xs("Overall")
    model_order = overall.rmse.sort_values().index
    with plt.rc_context(PLOT_STYLE):
        plot_overall(overall, results / "overall_rmse.png")
        plot_regimes(summary, model_order, results / "regime_errors.png")
        plot_stocks(stock_rmse(baseline, forecasts), model_order, results / "stock_rmse.png")
        plot_training_cost(overall, runs, results / "training_cost_rmse.png")


if __name__ == "__main__":
    main()
