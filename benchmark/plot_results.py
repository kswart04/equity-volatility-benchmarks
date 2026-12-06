"""Render the accuracy, regime, stock and training-cost figures from saved runs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .compare_forecasts import compare_summaries, load_saved_forecasts
from .io import sha256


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
        units = "Annualized decimal volatility" if metric != "qlike" else "Unitless loss"
        ax.set(xlim=(0, None), title=label, xlabel=units)
    axes[0].set_yticks(positions, [MODEL_LABELS[model] for model in model_order])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.suptitle("Forecast error by volatility regime", weight="bold")
    figure.legend(handles, labels, loc="outside lower center", ncols=3)
    save_figure(figure, path)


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
    ax.set_title("Held-out RMSE by stock and model (annualized decimal volatility)")
    for row, values in enumerate(rmse.to_numpy()):
        for column, value in enumerate(values):
            shade = heatmap.norm(excess.iat[row, column])
            ax.text(column, row, f"{value:.4f}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if shade > 0.58 else "#1f2d3b",
                    weight="bold" if value == values.min() else "normal")
    save_figure(figure, path)


def plot_training_cost(overall, runs, path, *, consistent_timing=False):
    costs = runs.groupby("model").fit_seconds.mean().to_frame().join(overall.rmse).dropna(subset=["fit_seconds"])
    figure, ax = plt.subplots(figsize=(8.7, 5.2), layout="constrained")
    for row in costs.itertuples():
        ax.scatter(row.fit_seconds, row.rmse, s=72, color=MODEL_COLORS[row.Index], zorder=3)
        offset = (-6, -15) if row.fit_seconds > 20 else (6, 8)
        if consistent_timing:
            offset = {"PatchTransformer": (-6, 2), "RandomForest": (6, 2)}.get(row.Index, offset)
        ax.annotate(MODEL_LABELS[row.Index], (row.fit_seconds, row.rmse), fontsize=10,
                    xytext=offset, textcoords="offset points", ha="right" if offset[0] < 0 else "left")
    ax.grid()
    title = ("Single-threaded CPU fit time and held-out RMSE" if consistent_timing else
             "Archived fit times and held-out accuracy\nTransformer hardware is undocumented")
    ax.set(xscale="log", xlabel="Mean fit time per fold (seconds, log scale)",
           ylabel="Held-out RMSE (annualized decimal volatility)",
           title=title)
    if consistent_timing:
        ax.set_xlim(right=costs.fit_seconds.max() * 4)
    ax.set_ylim(costs.rmse.min() - 0.00065, costs.rmse.max() + 0.00075)
    save_figure(figure, path)


def plot_bootstrap_rmse(summary, path):
    rmse = summary.loc[summary.metric.eq("rmse")]
    length = rmse.block_length.max()
    scores = rmse.loc[rmse.block_length.eq(length)].sort_values("observed_difference")
    figure, ax = plt.subplots(figsize=(9.1, 4.7), layout="constrained")
    positions = np.arange(len(scores))
    colors = [MODEL_COLORS[model] for model in scores.comparator]
    ax.axvline(0, color="#566678", linestyle="--", linewidth=1.2, zorder=2.5)
    ax.hlines(positions, scores.ci_lower, scores.ci_upper, colors=colors, linewidth=2, zorder=3)
    ax.scatter(scores.observed_difference, positions, c=colors, s=48, zorder=4)
    ax.set_yticks(positions, [MODEL_LABELS[model] for model in scores.comparator])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.set(title=f"Paired 95% bootstrap intervals for RMSE differences\n"
                 f"{length}-day blocks · {int(scores.replications.iloc[0]):,} resamples",
           xlabel="XGBoost minus comparator RMSE (annualized decimal volatility)\nNegative values favor XGBoost")
    save_figure(figure, path)


def load_comparable_timing(results, prepared):
    """Use the common-environment run when its recorded dataset and schedule match."""
    timing_directory = results / "timing_cpu"
    path = timing_directory / "timing_runs.csv"
    metadata_path = timing_directory / "timing_environment.json"
    if not path.is_file() or not metadata_path.is_file():
        return None
    environment = json.loads(metadata_path.read_bytes())
    if (environment.get("device") != "cpu" or environment.get("cpu_threads") != 1
            or not environment.get("cpu") or not environment.get("platform")
            or environment.get("prepared_manifest_sha256") != sha256(prepared / "manifest.json")):
        return None
    runs = pd.read_csv(path)
    expected = {(year, model) for year in environment.get("folds", ()) for model in MODEL_LABELS}
    if len(runs) != len(expected) or set(zip(runs.fold, runs.model)) != expected:
        return None
    return runs


def main():
    plt.switch_backend("Agg")
    results = Path("results")
    prepared = Path("data/prepared")
    baseline, forecasts, runs = load_saved_forecasts(results, prepared)
    summary, stocks = compare_summaries(baseline, forecasts, runs)
    overall = summary.xs("Overall")
    model_order = overall.rmse.sort_values().index
    timing_runs = load_comparable_timing(results, prepared)
    bootstrap_path = results / "bootstrap_comparison.csv"
    with plt.rc_context(PLOT_STYLE):
        plot_overall(overall, results / "overall_rmse.png")
        plot_regimes(summary, model_order, results / "regime_errors.png")
        plot_stocks(stocks.rmse.unstack("model"), model_order, results / "stock_rmse.png")
        if timing_runs is not None:
            plot_training_cost(overall, timing_runs, results / "training_cost_rmse.png", consistent_timing=True)
        else:
            plot_training_cost(overall, runs, results / "training_cost_rmse.png")
        if bootstrap_path.is_file():
            plot_bootstrap_rmse(pd.read_csv(bootstrap_path), results / "bootstrap_rmse_intervals.png")


if __name__ == "__main__":
    main()
