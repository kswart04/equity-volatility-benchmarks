"""Replay the reference notebook's Random Forest and fit a five-day adaptation."""

import argparse
import hashlib
import io
import json
import platform
from pathlib import Path

import exchange_calendars
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from benchmark.data import ANNUALIZATION, TICKERS, validate_prices


START_DATE = "2018-01-01"
END_EXCLUSIVE = "2024-12-31"
TEST_FRACTION = 0.20
WINDOW = 5
QLIKE_EPSILON = 1e-12

FEATURE_COLUMNS = (
    *(f"ret_lag{lag}" for lag in range(1, WINDOW + 1)),
    *(f"rv_lag{lag}" for lag in range(1, WINDOW + 1)),
    "volume_norm",
    "sector_code",
)
# The notebook enumerates a set. Each stock gets its own model, so every sector
# encoding is constant within each fit and becomes zero after standardization.
SECTOR_CODES = {
    "AAPL": 3, "MSFT": 3, "GOOGL": 3, "AMZN": 3, "TSLA": 0,
    "JPM": 2, "GS": 2, "BAC": 2, "XOM": 1, "CVX": 1,
}
FOREST_PARAMETERS = {
    "n_estimators": 200,
    "max_depth": 8,
    "min_samples_leaf": 5,
    "random_state": 42,
    "n_jobs": 1,
}


def make_feature_rows(returns, volume, sector_code):
    trailing_rv = returns.rolling(WINDOW).std(ddof=1) * ANNUALIZATION
    rows = pd.DataFrame(index=returns.index)
    for lag in range(1, WINDOW + 1):
        rows[f"ret_lag{lag}"] = returns.shift(lag)
        rows[f"rv_lag{lag}"] = trailing_rv.shift(lag)
    rows["volume_norm"] = np.log1p(volume)
    rows["sector_code"] = sector_code
    return rows, trailing_rv


def attach_target(rows, trailing_rv, shift):
    target_dates = rows.index.to_series()
    return rows.assign(
        target=trailing_rv.shift(-shift),
        target_start=target_dates.shift(WINDOW - 1 - shift),
        target_end=target_dates.shift(-shift),
    ).dropna()


def score(y_true, y_pred):
    error = y_true - y_pred
    ratio = y_true ** 2 / (y_pred ** 2 + QLIKE_EPSILON)
    losses = {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "qlike": float(np.mean(ratio - np.log(ratio) - 1)),
    }
    if not all(np.isfinite(value) for value in losses.values()):
        raise ValueError("Nonfinite forecast losses under the notebook's metric formula")
    return losses


def evaluate(ticker, protocol, train, test, comparison_dates):
    columns = list(FEATURE_COLUMNS)
    scaler = StandardScaler()
    model = RandomForestRegressor(**FOREST_PARAMETERS)
    model.fit(scaler.fit_transform(train[columns].to_numpy()), train.target.to_numpy())
    predictions = model.predict(scaler.transform(test[columns].to_numpy()))
    matched = test.index.isin(comparison_dates)
    return {
        "protocol": protocol,
        "ticker": ticker,
        "train_rows": len(train),
        "test_rows": len(test),
        "first_train_origin": train.index[0].date().isoformat(),
        "last_train_origin": train.index[-1].date().isoformat(),
        "last_train_target_end": train.target_end.iloc[-1].date().isoformat(),
        "first_test_origin": test.index[0].date().isoformat(),
        "first_test_target_start": test.target_start.iloc[0].date().isoformat(),
        "last_test_origin": test.index[-1].date().isoformat(),
        "last_test_target_end": test.target_end.iloc[-1].date().isoformat(),
        "train_targets_ending_on_or_after_first_test_origin": int(
            train.target_end.ge(test.index[0]).sum()
        ),
        **score(test.target.to_numpy(), predictions),
        "matched_test_rows": int(matched.sum()),
        **{
            f"matched_{metric}": value
            for metric, value in score(test.target.to_numpy()[matched], predictions[matched]).items()
        },
    }


def run(prices_path, output_dir):
    source = prices_path.read_bytes()
    prices = validate_prices(pd.read_csv(io.BytesIO(source)))
    prices = prices.loc[prices.date.ge(START_DATE) & prices.date.lt(END_EXCLUSIVE)]
    close = prices.pivot(index="date", columns="ticker", values="adj_close")
    volume = prices.pivot(index="date", columns="ticker", values="volume")
    returns = np.log(close / close.shift(1)).dropna()

    results = []
    for ticker in TICKERS:
        rows, trailing_rv = make_feature_rows(returns[ticker], volume[ticker], SECTOR_CODES[ticker])

        notebook = attach_target(rows, trailing_rv, shift=1)
        split = int(len(notebook) * (1 - TEST_FRACTION))
        notebook_train, notebook_test = notebook.iloc[:split], notebook.iloc[split:]

        first_test_origin = notebook_test.index[0]
        forward = attach_target(rows, trailing_rv, shift=WINDOW)
        forward_train = forward.loc[forward.target_end.lt(first_test_origin)]
        forward_test = forward.loc[forward.index >= first_test_origin]

        results.append(evaluate(ticker, "notebook_replay", notebook_train, notebook_test, forward_test.index))
        results.append(evaluate(ticker, "forward_5d_adaptation", forward_train, forward_test, forward_test.index))

    metrics = pd.DataFrame(results)
    mean_columns = ["rmse", "mae", "qlike", "matched_rmse", "matched_mae", "matched_qlike"]
    means = metrics.groupby("protocol", sort=False)[mean_columns].mean()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "metrics.csv", index=False, lineterminator="\n")
    config = {
        "input": {
            "path": prices_path.as_posix(),
            "sha256": hashlib.sha256(source).hexdigest(),
            "start_inclusive": START_DATE,
            "end_exclusive": END_EXCLUSIVE,
            "first_price_date": close.index[0].date().isoformat(),
            "last_price_date": close.index[-1].date().isoformat(),
            "price_rows": len(prices),
            "return_sessions_per_ticker": len(returns),
        },
        "tickers": list(TICKERS),
        "feature_columns": list(FEATURE_COLUMNS),
        "sector_codes_by_ticker": SECTOR_CODES,
        "scaler": "StandardScaler fitted separately on each ticker's training rows for each protocol",
        "random_forest": RandomForestRegressor(**FOREST_PARAMETERS).get_params(),
        "notebook_test_fraction": TEST_FRACTION,
        "protocols": {
            "notebook_replay": {
                "return_offsets": [-3, -2, -1, 0, 1],
                "split": "floor(0.8 * labeled rows) per ticker, without a purge",
            },
            "forward_5d_adaptation": {
                "return_offsets": [1, 2, 3, 4, 5],
                "split": "same first test origin, with training targets ending strictly before it",
            },
        },
        "target": {"window": WINDOW, "std_ddof": 1, "annualization_sessions": 252},
        "metrics": {
            "aggregation": "Unweighted mean of per-ticker losses",
            "matched_origins": "Both models scored on the forward adaptation's test dates with their own targets",
            "qlike_ratio": "actual^2 / (prediction^2 + 1e-12)",
        },
        "mean_metrics": means.to_dict(orient="index"),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "exchange_calendars": exchange_calendars.__version__,
        },
    }
    (output_dir / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(means.to_string(float_format=lambda value: f"{value:.6f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=Path("data/raw/prices.csv"), help="Raw handoff CSV")
    parser.add_argument("--output", type=Path, default=Path("reproduction/results"), help="Metrics output directory")
    args = parser.parse_args()
    run(args.prices, args.output)


if __name__ == "__main__":
    main()
