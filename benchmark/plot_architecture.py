"""Plot validation accuracy against warm batch latency."""
import matplotlib.pyplot as plt
import pandas as pd


def main():
    data = pd.read_csv("results/architecture_validation.csv")
    means = data.groupby(["family", "config"], as_index=False).mean()
    means = means.sort_values(["batch_64_ms", "rmse"])
    frontier = means[means.rmse < means.rmse.cummin().shift(fill_value=float("inf"))]
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.plot(frontier.batch_64_ms, frontier.rmse, "--", color="#777777", label="Pareto frontier")
    for family, color in [("daily", "#1966aa"), ("patch", "#c45117")]:
        points = means[means.family == family]
        ax.scatter(points.batch_64_ms, points.rmse, s=points.parameters/170,
                   alpha=.75, color=color, label=family.title())
        for row in points.itertuples():
            ax.annotate(row.config, (row.batch_64_ms, row.rmse), xytext=((-20, 14) if row.config == "tiny" and family == "daily" else (0, 14)),
                        textcoords="offset points", ha="center", color=color)
    ax.set(xscale="log", xlabel="Median latency per 64 forecasts (ms, log scale)",
           ylabel="Mean validation RMSE", title="Accuracy and inference cost across 12 Transformer designs")
    ax.margins(x=.14, y=.18)
    ax.legend()
    fig.text(.5, -.035, "Lower and farther left is better. Circle area represents parameter count. Mean over 2020 and 2023, three seeds each.", ha="center")
    fig.savefig("results/architecture_frontier.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
