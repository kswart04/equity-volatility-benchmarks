"""Draw the AAPL 2022 case study from saved out-of-sample forecasts."""
import matplotlib.pyplot as plt
import pandas as pd


def main():
    baseline = pd.read_csv("data/prepared/baselines/predictions.csv", parse_dates=["date"])
    baseline = baseline.query("ticker == 'AAPL' and fold == 2022 and split == 'test'").set_index("date")
    neural = pd.read_csv("results/transformer_test_predictions.csv.gz", parse_dates=["date"])
    patch = neural.query("ticker == 'AAPL' and fold == 2022 and model == 'PatchTransformer' and seed == 576").set_index("date")
    forecast = baseline.join(patch.forecast.rename("patch"), validate="one_to_one").sort_index()
    assert forecast.patch.notna().all() and len(forecast) == len(patch)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout="constrained")
    for column, label, color in (("target", "Observed over next five days", "#555555"),
                                 ("patch", "Patch Transformer", "#0072B2"), ("garch", "GARCH", "#D55E00")):
        axes[0].plot(forecast.index, forecast[column]*100, label=label, color=color, linewidth=1.4)
    axes[0].set(title="AAPL in 2022  |  Five-day volatility forecasts", ylabel="Annualized volatility (%)")
    axes[0].legend(frameon=False, ncol=3, fontsize=9)
    advantage = (forecast.target - forecast.garch).abs() - (forecast.target - forecast.patch).abs()
    axes[1].plot(forecast.index, advantage.rolling(20).mean()*100, color="#0072B2")
    axes[1].axhline(0, color="gray", linewidth=.8)
    axes[1].set(title="20-forecast mean absolute error difference · positive favors patch",
                ylabel="GARCH minus patch (pp)", xlabel="Forecast date · neural training seed 576")
    fig.savefig("results/aapl_2022_forecasts.png", dpi=180)


if __name__ == "__main__":
    main()
