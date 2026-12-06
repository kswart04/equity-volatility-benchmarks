"""Check pooled features, forecasts, reproducibility, and clipping reports."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from benchmark.baselines import score
from benchmark.compare_forecasts import FROZEN_CONFIG_DIR
from benchmark.traditional_pilot import evaluate_model
from benchmark import traditional_test
from models.traditional import (
    PREDICTION_FLOOR,
    flatten_features,
    predict_random_forest,
    predict_volatility,
    train_random_forest,
    train_ridge,
    train_xgboost,
)


@pytest.fixture
def split():
    rng = np.random.default_rng(576)
    ticker_ids = rng.permutation(np.repeat(np.arange(10), 4))
    windows = rng.normal(size=(len(ticker_ids), 20, 3)).astype(np.float32)
    return {
        "x": windows,
        "ticker_id": ticker_ids,
        "target": 0.2 + 0.02 * windows[:, -1, 1] + 0.01 * ticker_ids,
        "metadata": pd.DataFrame({
            "ticker": [f"stock_{ticker_id}" for ticker_id in ticker_ids],
            "date": pd.bdate_range("2020-01-01", periods=len(ticker_ids))[::-1],
            "regime": "medium",
        }, index=np.arange(len(ticker_ids)) * 2),
    }


def test_flatten_features_preserves_windows_and_ticker_ids(split):
    features = flatten_features(split)
    samples = len(split["x"])
    assert features.shape == (samples, 70)

    history = features[:, :60]
    assert history.shape == (samples, 60)
    np.testing.assert_array_equal(history.reshape(samples, 20, 3), split["x"])

    one_hot = features[:, 60:]
    assert one_hot.shape == (samples, 10)
    np.testing.assert_array_equal(one_hot.sum(axis=1), np.ones(samples))
    np.testing.assert_array_equal(np.count_nonzero(one_hot, axis=1), np.ones(samples))
    np.testing.assert_array_equal(one_hot.argmax(axis=1), split["ticker_id"])


@pytest.mark.parametrize("ticker_id", [-1, 10])
def test_flatten_rejects_out_of_range_tickers(split, ticker_id):
    split["ticker_id"][0] = ticker_id
    with pytest.raises(ValueError, match="between 0 and 9"):
        flatten_features(split)


@pytest.mark.parametrize("train, settings", [
    (train_random_forest, {"n_estimators": 12}),
    (train_ridge, {}),
    (train_xgboost, {"n_estimators": 12}),
])
def test_traditional_forecasts_are_valid_and_reproducible(split, train, settings):
    first_model = train(split, **settings)
    second_model = train(split, **settings)
    forecast, clipped = predict_volatility(first_model, split)
    repeated, repeated_clips = predict_volatility(second_model, split)

    assert forecast.shape == split["target"].shape
    assert np.isfinite(forecast).all()
    assert (forecast >= 0).all()
    np.testing.assert_array_equal(forecast, repeated)
    np.testing.assert_array_equal(clipped, repeated_clips)
    if train is train_random_forest:
        np.testing.assert_array_equal(forecast, predict_random_forest(first_model, split))
        assert not clipped.any()


@pytest.mark.parametrize("model_type", [Ridge, XGBRegressor])
def test_floor_and_clipping_report_preserve_metadata_order(split, model_type, monkeypatch):
    model = model_type()
    raw = np.linspace(0.01, 0.40, len(split["target"]))
    raw[:4] = [-0.1, 0, PREDICTION_FLOOR / 2, PREDICTION_FLOOR]
    monkeypatch.setattr(model, "predict", lambda _: raw)

    stats, predictions = evaluate_model(model_type.__name__, lambda _: model, split, split)

    pd.testing.assert_frame_equal(predictions[["ticker", "date", "regime"]], split["metadata"])
    np.testing.assert_array_equal(predictions["target"], split["target"])
    np.testing.assert_array_equal(predictions["forecast"], np.maximum(raw, PREDICTION_FLOOR))
    np.testing.assert_array_equal(predictions["clipped"], raw < PREDICTION_FLOOR)
    assert stats["clipped_count"] == 3
    assert stats["clipped_fraction"] == pytest.approx(3 / len(raw))
    assert stats["fit_seconds"] >= 0
    assert stats["inference_seconds"] >= 0
    for metric, value in score(split["target"], predictions["forecast"]).items():
        assert stats[metric] == pytest.approx(value)


def test_multi_seed_isolated_output(tmp_path, split, monkeypatch):
    prepared = tmp_path / "prep"
    prepared.mkdir()
    (prepared / "manifest.json").write_text("{}")
    primary = tmp_path / "traditional_test_runs.csv"
    primary.write_text("primary archive")
    config_path = FROZEN_CONFIG_DIR / "selected_model_configs.json"
    frozen = config_path.read_bytes()
    monkeypatch.setattr(traditional_test, "load_split", lambda *_: split)
    monkeypatch.setattr(sys, "argv", ["traditional_test", "--multi-seed", "--years", "2021", "2022", "2023", "2024", "--data", str(prepared),
                                     "--configs", str(config_path), "--output", str(tmp_path)])
    traditional_test.main()

    assert primary.read_text() == "primary archive"
    assert config_path.read_bytes() == frozen
    output = tmp_path / "traditional_seed_robustness"
    manifest = json.loads((output / "traditional_test_manifest.json").read_bytes())
    assert manifest["status"] == "complete"
    expected = {"RandomForest": [576, 577, 578], "XGBoost": [576, 577, 578], "Ridge": [576]}
    assert manifest["seeds_by_model"] == expected
    runs = pd.read_csv(output / "traditional_test_runs.csv")
    assert len(runs) == 28
    assert not runs.duplicated(["model", "fold", "seed"]).any()
    for model, seeds in expected.items():
        actual = runs.loc[runs.model.eq(model)]
        assert actual.groupby("fold").seed.apply(list).tolist() == [seeds] * 4
        for setting, value in manifest["selected_configs"][model].items():
            expected_value = actual.seed if setting == "random_state" else value
            assert actual[setting].eq(expected_value).all()
