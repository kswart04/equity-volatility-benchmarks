"""Guard aligned scoring against incomplete or inconsistent forecast exports."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from benchmark import compare_forecasts, recurrent_test, traditional_test
from benchmark.io import sha256


FAMILY_MODELS = {
    "transformer": ("DailyTransformer", "PatchTransformer"),
    "recurrent": ("GRUModel", "LSTMModel"),
    "traditional": ("RandomForest", "Ridge", "XGBoost"),
}


@pytest.fixture
def comparison_inputs(monkeypatch):
    folds = []
    for year in (2021, 2022, 2023, 2024):
        dates = pd.bdate_range(f"{year}-01-04", periods=15).strftime("%Y-%m-%d")
        folds.append(pd.DataFrame({
            "fold": year, "ticker": "AAPL", "date": dates[:10], "target_end_date": dates[5:],
            "regime": "low", "target": float(np.float32(0.2)), "persistence": 0.35, "garch": 0.3,
        }))
    baseline = pd.concat(folds, ignore_index=True)
    rows = baseline[["fold", "ticker", "date", "regime"]].assign(target=0.2)
    neural_models = FAMILY_MODELS["recurrent"] + FAMILY_MODELS["transformer"]
    forecasts = pd.concat([
        rows.assign(model=model, seed=seed, forecast=forecast)
        for model in neural_models
        for seed, forecast in [(576, 0.21), (577, 0.22), (578, 0.23)]
    ] + [
        rows.assign(model=model, seed=576, forecast=0.24) for model in FAMILY_MODELS["traditional"]
    ], ignore_index=True)
    runs = forecasts[compare_forecasts.RUN_KEYS].drop_duplicates()
    monkeypatch.setattr(compare_forecasts, "TEST_SAMPLE_COUNT", len(baseline))
    return baseline, forecasts, runs


def test_compare_aligns_shuffled_rows_and_scores_all_five_schedules(comparison_inputs):
    baseline, forecasts, runs = comparison_inputs
    summary = compare_forecasts.compare(baseline, forecasts.iloc[::-1], runs)
    gru = summary.xs("GRUModel", level="model")
    assert gru.loc["Overall", "samples"] == 40
    assert gru.loc["Overall", "rmse"] == pytest.approx(0.02)
    assert gru.loc["Overall", "rmse_seed_sd"] == pytest.approx(0.01)
    assert gru.filter(like="offset_", axis="index")["samples"].to_dict() == {
        f"offset_{offset}": 8 for offset in range(5)
    }


@pytest.mark.parametrize(("column", "value", "error"), [
    ("target", float(np.nextafter(np.float32(0.2), np.float32(1))), "targets differ"),
    ("regime", "high", "regimes differ"),
    ("forecast", np.inf, "must be finite"),
    ("forecast", -0.2, "must be finite and nonnegative"),
])
def test_compare_rejects_inconsistent_prediction_values(comparison_inputs, column, value, error):
    baseline, forecasts, runs = comparison_inputs
    forecasts.loc[0, column] = value
    with pytest.raises(ValueError, match=error):
        compare_forecasts.compare(baseline, forecasts, runs)


def test_compare_rejects_missing_date_duplicate_key_and_missing_seed(comparison_inputs):
    baseline, forecasts, runs = comparison_inputs
    with pytest.raises(ValueError, match="forecast keys differ"):
        compare_forecasts.compare(baseline, forecasts.iloc[1:], runs)
    with pytest.raises(ValueError, match="duplicate forecast keys"):
        compare_forecasts.compare(baseline, pd.concat([forecasts, forecasts.iloc[:1]]), runs)
    with pytest.raises(ValueError, match="Prediction runs differ from run logs"):
        compare_forecasts.compare(baseline, forecasts.loc[forecasts.seed.eq(576)], runs)


@pytest.mark.parametrize(("model", "seed", "fold"), [
    ("GRUModel", 578, None),
    ("RandomForest", 576, 2024),
    ("Ridge", 576, 2022),
    ("XGBoost", 576, 2023),
])
def test_compare_rejects_runs_missing_from_both_exports(comparison_inputs, model, seed, fold):
    baseline, forecasts, runs = comparison_inputs

    def remove_runs(frame):
        missing = frame.model.eq(model) & frame.seed.eq(seed)
        if fold is not None:
            missing &= frame.fold.eq(fold)
        return frame.loc[~missing]

    with pytest.raises(ValueError, match=rf"Missing required experiment runs: .*{model}.*{seed}"):
        compare_forecasts.compare(baseline, remove_runs(forecasts), remove_runs(runs))


def test_compare_rejects_overlapping_windows_within_a_schedule(comparison_inputs):
    baseline, forecasts, runs = comparison_inputs
    baseline.loc[0, "target_end_date"] = baseline.date.iloc[6]
    with pytest.raises(ValueError, match="Overlapping target windows"):
        compare_forecasts.compare(baseline, forecasts, runs)


@pytest.fixture
def saved_comparison(tmp_path, comparison_inputs):
    baseline, forecasts, runs = comparison_inputs
    prepared = tmp_path / "prepared"
    (prepared / "baselines").mkdir(parents=True)
    baseline.assign(split="test").to_csv(prepared / "baselines/predictions.csv", index=False)
    (prepared / "manifest.json").write_text("{}")
    results = tmp_path / "results"
    results.mkdir()
    for family, models in FAMILY_MODELS.items():
        forecasts.loc[forecasts.model.isin(models)].to_csv(results / f"{family}_test_predictions.csv.gz", index=False)
        runs.loc[runs.model.isin(models)].to_csv(results / f"{family}_test_runs.csv", index=False)
    return results, prepared


@pytest.mark.parametrize(("family", "runner"), [
    ("traditional", traditional_test),
    ("recurrent", recurrent_test),
])
def test_interrupted_rerun_blocks_old_forecasts(saved_comparison, family, runner, monkeypatch, capsys):
    results, prepared = saved_comparison
    config_path = results / "selected_model_configs.json"
    config_path.write_text(json.dumps({family: {}}))
    marker = results / f"{family}_test_manifest.json"
    predictions_path = results / f"{family}_test_predictions.csv.gz"
    runs_path = results / f"{family}_test_runs.csv"
    monkeypatch.setattr(sys, "argv", [
        f"{family}_test", "--data", str(prepared), "--configs", str(config_path), "--output", str(results),
    ])

    def interrupt(*_args):
        with pytest.raises(ValueError, match=rf"The {family} test run .* is incomplete"):
            compare_forecasts.load_saved_forecasts(results, prepared)
        raise KeyboardInterrupt

    legacy_predictions = predictions_path.read_bytes()
    monkeypatch.setattr(runner, "evaluate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.main()
    interrupted = json.loads(marker.read_text())
    assert interrupted["status"] == "running"
    assert "Completed" not in capsys.readouterr().out
    assert predictions_path.read_bytes() == legacy_predictions
    with pytest.raises(ValueError, match=rf"The {family} test run .* is incomplete"):
        compare_forecasts.load_saved_forecasts(results, prepared)

    def finish(_prepared, _configs, config_hash):
        runs = pd.read_csv(runs_path).assign(config_sha256=config_hash)
        return runs.to_dict("records"), [pd.read_csv(predictions_path)]

    monkeypatch.setattr(runner, "evaluate", finish)
    runner.main()
    complete = json.loads(marker.read_text())
    assert complete["status"] == "complete"
    assert complete["run_id"] != interrupted["run_id"]
    assert f"Completed {family} test run {complete['run_id']}" in capsys.readouterr().out
    assert complete["prepared_manifest_sha256"] == sha256(prepared / "manifest.json")
    assert complete["config_sha256"] == sha256(config_path)
    assert complete["files_sha256"][predictions_path.name] == sha256(predictions_path)
    compare_forecasts.compare(*compare_forecasts.load_saved_forecasts(results, prepared))

    with predictions_path.open("ab") as handle:
        handle.write(b"unexpected bytes")
    with pytest.raises(ValueError, match="differs from the completed"):
        compare_forecasts.load_saved_forecasts(results, prepared)
