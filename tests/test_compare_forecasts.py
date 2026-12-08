"""Guard aligned scoring against incomplete or inconsistent forecast exports."""

import json
import sys
from pathlib import Path


import numpy as np
import pandas as pd
import pytest

from benchmark import compare_forecasts, recurrent_test, traditional_test, transformer_test
from benchmark.baselines import score
from benchmark.data import TICKERS
from benchmark.forecast_results import CONFIG_FILENAMES, RUN_KEYS, build_test_tables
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
        for ticker in TICKERS:
            folds.append(pd.DataFrame({
                "fold": year, "ticker": ticker, "date": dates[:10], "target_end_date": dates[5:],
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
    configs = {}
    for family, filename in CONFIG_FILENAMES.items():
        configs.update(json.loads((compare_forecasts.FROZEN_CONFIG_DIR / filename).read_bytes())[family])
    runs = pd.DataFrame([
        dict(zip(RUN_KEYS, key, strict=True), **configs[key[0]], **score(frame.target, frame.forecast),
             parameters=10, fit_seconds=1.0, inference_seconds=0.1)
        for key, frame in forecasts.groupby(RUN_KEYS)
    ])
    monkeypatch.setattr(compare_forecasts, "TEST_SAMPLE_COUNT", len(baseline))
    return baseline, forecasts, runs


def test_compare_aligns_shuffled_rows_and_scores_all_five_schedules(comparison_inputs):
    baseline, forecasts, runs = comparison_inputs
    summary = compare_forecasts.compare(baseline, forecasts.iloc[::-1], runs)
    assert len(runs) == 60
    gru = summary.xs("GRUModel", level="model")
    assert gru.loc["Overall", "samples"] == 400
    assert gru.loc["Overall", "seed_count"] == 3
    assert gru.loc["Overall", "rmse"] == pytest.approx(0.02)
    assert gru.loc["Overall", "rmse_seed_sd"] == pytest.approx(0.01)
    assert gru.filter(like="offset_", axis="index")["samples"].to_dict() == {
        f"offset_{offset}": 80 for offset in range(5)
    }
    single = summary.xs("Overall").loc[["RandomForest", "Ridge", "XGBoost", "garch", "persistence"]]
    assert single.seed_count.eq(1).all()
    assert single.filter(like="_seed_sd").isna().all(axis=None)


def test_per_stock_scores_cover_all_models_and_pool_within_seed(comparison_inputs):
    baseline, forecasts, runs = comparison_inputs
    summary, stocks = compare_forecasts.compare_summaries(baseline, forecasts, runs)
    pd.testing.assert_frame_equal(summary, compare_forecasts.compare(baseline, forecasts, runs))
    assert len(stocks) == 90
    assert set(stocks.index.get_level_values("ticker")) == set(TICKERS)
    assert stocks.groupby(level="ticker").size().eq(9).all()
    assert stocks.samples.eq(40).all()

    stock = baseline.loc[baseline.ticker.eq("AAPL")]
    garch = stocks.loc[("AAPL", "garch")]
    expected = score(stock.target, stock.garch)
    assert garch[["rmse", "mae", "qlike"]].to_dict() == pytest.approx(
        {name: expected[name] for name in ("rmse", "mae", "qlike")}
    )
    assert garch.seed_count == 1
    assert np.isnan(garch.rmse_seed_sd)
    gru = stocks.loc[("AAPL", "GRUModel")]
    assert gru.seed_count == 3
    assert gru.rmse_seed_sd == pytest.approx(0.01)


def test_per_stock_scores_require_the_benchmark_ticker_set(comparison_inputs):
    baseline, forecasts, runs = comparison_inputs
    baseline = baseline.replace({"ticker": {"AAPL": "OTHER"}})
    with pytest.raises(ValueError, match="requires all ten benchmark tickers"):
        compare_forecasts.compare_summaries(baseline, forecasts, runs)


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


def test_compare_rejects_duplicate_run_log_key(comparison_inputs):
    baseline, forecasts, runs = comparison_inputs
    with pytest.raises(ValueError, match="Run logs require unique"):
        compare_forecasts.compare(baseline, forecasts, pd.concat([runs, runs.iloc[:1]]))


@pytest.mark.parametrize(("column", "value", "error"), [
    ("rmse", np.inf, "finite MAE, RMSE, and QLIKE"),
    ("qlike", np.nan, "finite MAE, RMSE, and QLIKE"),
    ("rmse", 0.5, "metrics differ from the saved forecasts"),
    ("learning_rate", 0.004, "learning_rate differs from the frozen setting"),
    ("lookback", 60, "lookback differs from the frozen setting"),
])
def test_compare_rejects_invalid_run_log(comparison_inputs, column, value, error):
    baseline, forecasts, runs = comparison_inputs
    runs.loc[0, column] = value
    with pytest.raises(ValueError, match=error):
        compare_forecasts.compare(baseline, forecasts, runs)


@pytest.mark.parametrize(("model", "seed", "fold"), [
    ("DailyTransformer", 576, None),
    ("PatchTransformer", 577, None),
    ("LSTMModel", 578, None),
    ("RandomForest", 576, 2024),
    ("Ridge", 576, 2022),
    ("Ridge", 576, None),
    ("XGBoost", 576, 2023),
    ("XGBoost", 576, None),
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
    prepared = tmp_path / "data/prepared"
    (prepared / "baselines").mkdir(parents=True)
    baseline.assign(split="test").to_csv(prepared / "baselines/predictions.csv", index=False)
    (prepared / "manifest.json").write_text("{}")
    results = tmp_path / "results"
    results.mkdir()
    for family, models in FAMILY_MODELS.items():
        family_runs = runs.loc[runs.model.isin(models)].dropna(axis=1, how="all")
        if family == "transformer":
            family_runs = family_runs.drop(columns="lookback")  # Original Transformer CSV schema.
        tables = build_test_tables(family, family_runs, forecasts.loc[forecasts.model.isin(models)])
        for name, table in tables.items():
            table.to_csv(results / name, index=False)
    return results, prepared


def test_comparison_command_rejects_missing_gru_seed(saved_comparison, monkeypatch):
    results, _ = saved_comparison
    for name in ("recurrent_test_predictions.csv.gz", "recurrent_test_runs.csv"):
        path = results / name
        frame = pd.read_csv(path)
        missing_seed = frame.model.eq("GRUModel") & frame.seed.eq(578)
        frame.loc[~missing_seed].to_csv(path, index=False)

    monkeypatch.chdir(results.parent)
    monkeypatch.setattr(sys, "argv", ["compare_forecasts", "--years", "2021", "2022", "2023", "2024"])
    with pytest.raises(ValueError, match=r"Missing required experiment runs: .*GRUModel.*578"):
        compare_forecasts.main()
    assert not (results / "held_out_comparison.csv").exists()


def test_comparison_command_prints_na_and_leaves_csv_deviations_blank(saved_comparison, monkeypatch, capsys):
    results, _ = saved_comparison
    monkeypatch.chdir(results.parent)
    monkeypatch.setattr(sys, "argv", ["compare_forecasts", "--years", "2021", "2022", "2023", "2024"])
    with pytest.warns(UserWarning, match="Legacy transformer results.*per-run lookback"):
        compare_forecasts.main()
    output = capsys.readouterr().out
    assert "N/A" in output
    assert "NaN" not in output
    summary = pd.read_csv(results / "held_out_comparison.csv")
    single = summary.loc[summary.seed_count.eq(1)]
    assert not single.empty
    assert single.filter(like="_seed_sd").isna().all(axis=None)
    stocks = pd.read_csv(results / "held_out_per_stock.csv")
    assert len(stocks) == 90
    assert stocks.groupby("ticker").model.nunique().eq(9).all()


@pytest.fixture(params=[("traditional", traditional_test), ("recurrent", recurrent_test),
                        ("transformer", transformer_test)], ids=["traditional", "recurrent", "transformer"])
def runner_command(request, saved_comparison, monkeypatch):
    results, prepared = saved_comparison
    family, runner = request.param
    config_path = compare_forecasts.FROZEN_CONFIG_DIR / CONFIG_FILENAMES[family]
    monkeypatch.setattr(sys, "argv", [
        f"{family}_test", "--years", "2021", "2022", "2023", "2024", "--data", str(prepared), "--configs", str(config_path), "--output", str(results),
    ])
    return runner, family, results, prepared, config_path


@pytest.fixture
def complete_evaluation(runner_command):
    _, family, results, _, _ = runner_command

    def finish(_prepared, configs, config_hash):
        runs = pd.read_csv(results / f"{family}_test_runs.csv").assign(config_sha256=config_hash)
        for model, settings in configs.items():
            for key, value in settings.items():
                runs.loc[runs.model.eq(model), key] = value
        return runs.to_dict("records"), [pd.read_csv(results / f"{family}_test_predictions.csv.gz")]

    return finish


def test_incomplete_run_is_not_published(runner_command, monkeypatch, capsys):
    runner, family, results, prepared, _ = runner_command
    predictions_path = results / f"{family}_test_predictions.csv.gz"
    runs_path = results / f"{family}_test_runs.csv"
    missing_model = FAMILY_MODELS[family][0]

    def partial(_prepared, _configs, config_hash):
        runs = pd.read_csv(runs_path)
        runs = runs.loc[runs.model.ne(missing_model)].assign(config_sha256=config_hash)
        forecasts = pd.read_csv(predictions_path)
        return runs.to_dict("records"), [forecasts.loc[forecasts.model.ne(missing_model)]]

    previous_exports = predictions_path.read_bytes(), runs_path.read_bytes()
    monkeypatch.setattr(runner, "evaluate", partial)
    with pytest.raises(ValueError, match=rf"Missing required experiment runs: .*{missing_model}"):
        runner.main()
    assert "Completed" not in capsys.readouterr().out
    assert (predictions_path.read_bytes(), runs_path.read_bytes()) == previous_exports
    with pytest.raises(ValueError, match=rf"The {family} test run .* is incomplete"):
        compare_forecasts.load_saved_forecasts(results, prepared)


def test_runner_can_replace_partial_legacy_exports(runner_command, complete_evaluation, monkeypatch):
    runner, family, results, prepared, _ = runner_command
    path = results / f"{family}_test_groups.csv"
    path.unlink()

    monkeypatch.setattr(runner, "evaluate", complete_evaluation)
    runner.main()
    manifest = json.loads((results / f"{family}_test_manifest.json").read_text())
    assert manifest["previous_completed_run"] is None
    assert manifest["files_sha256"][path.name] == sha256(path)
    compare_forecasts.compare(*compare_forecasts.load_saved_forecasts(results, prepared))


def test_interrupted_rerun_blocks_old_forecasts(runner_command, complete_evaluation, monkeypatch, capsys):
    runner, family, results, prepared, config_path = runner_command
    marker = results / f"{family}_test_manifest.json"
    predictions_path = results / f"{family}_test_predictions.csv.gz"
    runs_path = results / f"{family}_test_runs.csv"

    def interrupt(*_args):
        with pytest.raises(ValueError, match=rf"The {family} test run .* is incomplete"):
            compare_forecasts.load_saved_forecasts(results, prepared)
        raise KeyboardInterrupt

    legacy_predictions = predictions_path.read_bytes()
    monkeypatch.setattr(runner, "evaluate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.main()
    interrupted = json.loads(marker.read_text())
    assert interrupted["status"] == "interrupted"
    assert interrupted["prepared_manifest_sha256"] == sha256(prepared / "manifest.json")
    assert interrupted["config_sha256"] == sha256(config_path)
    assert "Completed" not in capsys.readouterr().out
    assert predictions_path.read_bytes() == legacy_predictions
    legacy = results / interrupted["previous_completed_run"]["archive_directory"]
    assert (legacy / predictions_path.name).read_bytes() == legacy_predictions
    with pytest.raises(ValueError, match=rf"The {family} test run .* is incomplete"):
        compare_forecasts.load_saved_forecasts(results, prepared)

    monkeypatch.setattr(runner, "evaluate", complete_evaluation)
    runner.main()
    complete = json.loads(marker.read_text())
    assert complete["status"] == "complete"
    assert complete["run_id"] != interrupted["run_id"]
    assert f"Completed {family} test run {complete['run_id']}" in capsys.readouterr().out
    assert complete["prepared_manifest_sha256"] == sha256(prepared / "manifest.json")
    assert complete["config_sha256"] == sha256(config_path)
    assert complete["started_at_utc"] <= complete["completed_at_utc"]
    assert set(complete["models"]) == set(FAMILY_MODELS[family])
    assert complete["folds"] == [2021, 2022, 2023, 2024]
    assert complete["seeds"] == ([576] if family == "traditional" else [576, 577, 578])
    assert {"cpu", "platform", "python_version", "numpy_version"} <= complete["environment"].keys()
    assert complete["files_sha256"][predictions_path.name] == sha256(predictions_path)
    archive = results / complete["archive_directory"]
    assert json.loads((archive / marker.name).read_text()) == complete
    assert pd.read_csv(runs_path)["run_id"].unique().tolist() == [complete["run_id"]]
    compare_forecasts.compare(*compare_forecasts.load_saved_forecasts(results, prepared))

    changed = json.loads(marker.read_text())
    changed["selected_configs"][FAMILY_MODELS[family][0]]["lookback"] = 60
    marker.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="test manifest configuration differs from the frozen settings"):
        compare_forecasts.load_saved_forecasts(results, prepared)
    marker.write_text(json.dumps(complete))

    dataset_manifest = prepared / "manifest.json"
    dataset_manifest.write_text('{"other": true}')
    with pytest.raises(ValueError, match="used a different prepared dataset"):
        compare_forecasts.load_saved_forecasts(results, prepared)
    dataset_manifest.write_text("{}")

    moved_marker = marker.rename(marker.with_suffix(".bak"))
    with pytest.raises(ValueError, match=rf"The {family} run log requires its .*_test_manifest.json"):
        compare_forecasts.load_saved_forecasts(results, prepared)
    moved_marker.rename(marker)

    with predictions_path.open("ab") as handle:
        handle.write(b"unexpected bytes")
    with pytest.raises(ValueError, match="differs from the completed"):
        compare_forecasts.load_saved_forecasts(results, prepared)

    monkeypatch.setattr(runner, "evaluate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.main()
    latest = json.loads(marker.read_text())
    assert latest["previous_completed_run"]["run_id"] == complete["run_id"]
    assert sha256(archive / predictions_path.name) == complete["files_sha256"][predictions_path.name]


@pytest.mark.parametrize('family,runner', [
    ('transformer', transformer_test), ('recurrent', recurrent_test), ('traditional', traditional_test),
])
def test_existing_runner_publishes_2025_without_training(tmp_path, monkeypatch, comparison_inputs, family, runner):
    from benchmark.forecast_results import read_test_manifest, load_test_tables
    _, forecasts, runs = comparison_inputs
    forecasts = forecasts.loc[forecasts.fold.eq(2024) & forecasts.model.isin(FAMILY_MODELS[family])].replace({'fold':{2024:2025}})
    runs = runs.loc[runs.fold.eq(2024) & runs.model.isin(FAMILY_MODELS[family])].replace({'fold':{2024:2025}})
    prepared = tmp_path/'data/extension-2025/prepared'
    prepared.mkdir(parents=True)
    (prepared/'manifest.json').write_text('{}')
    calls = []
    def evaluate(path, configs, config_hash, *, years):
        assert path == Path('data/extension-2025/prepared')
        assert years == (2025,)
        calls.append(years)
        return runs.assign(config_sha256=config_hash).to_dict('records'), [forecasts]
    config = compare_forecasts.FROZEN_CONFIG_DIR / CONFIG_FILENAMES[family]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    monkeypatch.setattr(sys, 'argv', [family+'_test','--years','2025','--configs',str(config)])
    runner.main()
    result = Path('results/2025')
    manifest = read_test_manifest(result, family, years=(2025,))
    assert manifest['folds'] == [2025] and manifest['status'] == 'complete'
    loaded, log = load_test_tables(result, family, prepared, manifest)
    assert loaded.fold.eq(2025).all() and log.fold.eq(2025).all()
    assert calls == [(2025,)]
    assert not Path('results/'+family+'_test_runs.csv').exists()


def test_2025_comparison_accepts_complete_schedule_and_rejects_missing_run(monkeypatch, comparison_inputs):
    baseline, forecasts, runs = comparison_inputs
    rows = [f.loc[f.fold.eq(2024)].replace({'fold':{2024:2025}}) for f in (baseline,forecasts,runs)]
    monkeypatch.setattr(compare_forecasts, 'TEST_SAMPLE_COUNTS', {2025:len(rows[0])})
    summary, stocks = compare_forecasts.compare_summaries(*rows, years=(2025,))
    assert summary.xs('Overall').samples.eq(100).all()
    assert len(stocks) == 90
    with pytest.raises(ValueError, match='Missing required experiment runs'):
        compare_forecasts.compare_summaries(rows[0], rows[1], rows[2].iloc[1:], years=(2025,))


@pytest.mark.parametrize('years', [(2026,), (2025,2025), ()])
def test_runner_rejects_invalid_years_before_creating_results(tmp_path, years):
    from benchmark.forecast_results import run_test
    with pytest.raises(ValueError, match='years'):
        run_test(tmp_path/'output', 'traditional', tmp_path/'data', tmp_path/'config', None, years=years)
    assert not (tmp_path/'output').exists()


def test_2025_baseline_cli_selects_extension_without_fitting(tmp_path, monkeypatch, comparison_inputs):
    from shutil import copyfile
    from benchmark import __main__ as command, baselines
    from benchmark.io import load_split
    handoff = compare_forecasts.FROZEN_CONFIG_DIR.parent/'handoff'
    (tmp_path/'handoff').mkdir()
    for name in ('prepared-data-2025.zip', 'prepared-data-2025.sha256'):
        copyfile(handoff/name, tmp_path/'handoff'/name)
    baseline, _, _ = comparison_inputs
    baseline = baseline.loc[baseline.fold.eq(2024)].replace({'fold':{2024:2025}}).assign(split='test')
    calls = []
    def evaluate(root, *, years):
        assert root == Path('data/extension-2025/prepared') and years == (2025,)
        assert (root/'manifest.json').is_file()
        assert len(load_split(root, 2025, 'test')['target']) == 2450
        calls.append(years)
        return baseline, [], []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(baselines, 'evaluate_baselines', evaluate)
    monkeypatch.setattr(sys, 'argv', ['benchmark','baselines','--years','2025'])
    command.main()
    path = Path('data/extension-2025/prepared/baselines/predictions.csv')
    assert pd.read_csv(path).fold.eq(2025).all()
    assert calls == [(2025,)]


def test_2025_runner_roundtrip_comparison_cli(tmp_path, monkeypatch, comparison_inputs):
    from benchmark.forecast_results import run_test
    baseline, forecasts, runs = comparison_inputs
    baseline, forecasts, runs = [f.loc[f.fold.eq(2024)].replace({'fold':{2024:2025}}) for f in (baseline,forecasts,runs)]
    prepared = tmp_path/'data/extension-2025/prepared'
    (prepared/'baselines').mkdir(parents=True)
    (prepared/'manifest.json').write_text('{}')
    baseline.assign(split='test').to_csv(prepared/'baselines/predictions.csv', index=False)
    results = tmp_path/'results/2025'
    for family, models in FAMILY_MODELS.items():
        def evaluate(_path, _configs, config_hash, *, years):
            assert years == (2025,)
            return runs.loc[runs.model.isin(models)].assign(config_sha256=config_hash).to_dict('records'), [forecasts.loc[forecasts.model.isin(models)]]
        run_test(results, family, prepared, compare_forecasts.FROZEN_CONFIG_DIR/CONFIG_FILENAMES[family], evaluate, years=(2025,))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['compare_forecasts','--years','2025'])
    monkeypatch.setattr(compare_forecasts, 'TEST_SAMPLE_COUNTS', {2025:len(baseline)})
    compare_forecasts.main()
    assert len(pd.read_csv(results/'held_out_per_stock.csv')) == 90
    assert not Path('results/held_out_comparison.csv').exists()
    with pytest.raises(ValueError, match='required model, fold, and seed schedule'):
        compare_forecasts.load_saved_forecasts(results, prepared)


@pytest.mark.parametrize('family,runner', [
    ('transformer', transformer_test), ('recurrent', recurrent_test), ('traditional', traditional_test),
])
def test_no_year_flag_runs_2021_through_2025(tmp_path, monkeypatch, comparison_inputs, family, runner):
    _, forecasts, runs = comparison_inputs
    models = FAMILY_MODELS[family]
    forecasts = forecasts.loc[forecasts.model.isin(models)]
    runs = runs.loc[runs.model.isin(models)]
    forecasts = pd.concat([forecasts, forecasts.loc[forecasts.fold.eq(2024)].replace({'fold':{2024:2025}})])
    runs = pd.concat([runs, runs.loc[runs.fold.eq(2024)].replace({'fold':{2024:2025}})])
    prepared = tmp_path/'data/combined-2021-2025/prepared'
    prepared.mkdir(parents=True)
    (prepared/'manifest.json').write_text('{}')
    def evaluate(path, configs, config_hash, *, years):
        assert path == Path('data/combined-2021-2025/prepared')
        assert years == (2021,2022,2023,2024,2025)
        return runs.assign(config_sha256=config_hash).to_dict('records'), [forecasts]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    config = compare_forecasts.FROZEN_CONFIG_DIR/CONFIG_FILENAMES[family]
    monkeypatch.setattr(sys, 'argv', [family+'_test','--configs',str(config)])
    runner.main()
    manifest = json.loads(Path(f'results/2021-2025/{family}_test_manifest.json').read_text())
    assert manifest['folds'] == [2021,2022,2023,2024,2025]
    assert manifest['status'] == 'complete'
    assert not Path(f'results/{family}_test_runs.csv').exists()


def test_combined_snapshot_built_offline_from_checked_handoff(tmp_path):
    from benchmark.runner_options import prepare_default_data
    project = compare_forecasts.FROZEN_CONFIG_DIR.parent
    destination = tmp_path/'combined'
    prepare_default_data(destination/'prepared', handoff=project/'handoff/prepared-data-2025.zip')
    from benchmark.io import load_split
    assert sum(len(load_split(destination/'prepared',year,'test')['target']) for year in range(2021,2026)) == 12300
    manifest = json.loads((destination/'prepared/manifest.json').read_text())
    assert set(manifest['files_sha256']) >= {f'fold_{year}/test.npz' for year in range(2021,2026)}
    from io import BytesIO
    from zipfile import ZipFile
    from benchmark.io import sha256
    before = sha256(destination/'prepared/manifest.json')
    prepare_default_data(destination/'prepared', handoff=project/'handoff/prepared-data-2025.zip')
    assert sha256(destination/'prepared/manifest.json') == before
    for year in range(2021,2026):
        archive_path = project/'handoff'/('prepared-data-2025.zip' if year==2025 else 'prepared-data-2018-2024.zip')
        prefix = 'data/extension-2025/prepared' if year==2025 else 'data/prepared'
        with ZipFile(archive_path) as archive:
            for split in ('train','validation','test'):
                with np.load(BytesIO(archive.read(f'{prefix}/fold_{year}/{split}.npz'))) as reference:
                    actual = load_split(destination/'prepared', year, split)
                    for key in ('x','target','ticker_id'):
                        np.testing.assert_array_equal(actual[key], reference[key])


def test_default_baselines_and_comparison_cover_all_five_years(tmp_path, monkeypatch, comparison_inputs):
    from benchmark import __main__ as command, baselines
    from benchmark.forecast_results import run_test
    baseline, forecasts, runs = comparison_inputs
    baseline, forecasts, runs = [pd.concat([f, f.loc[f.fold.eq(2024)].replace({'fold':{2024:2025}})]) for f in (baseline,forecasts,runs)]
    prepared = tmp_path/'data/combined-2021-2025/prepared'
    prepared.mkdir(parents=True)
    (prepared/'manifest.json').write_text('{}')
    monkeypatch.chdir(tmp_path)
    def baseline_evaluate(root, *, years):
        assert root == Path('data/combined-2021-2025/prepared')
        assert years == (2021,2022,2023,2024,2025)
        return baseline.assign(split='test'), [], []
    monkeypatch.setattr(baselines, 'evaluate_baselines', baseline_evaluate)
    monkeypatch.setattr(sys, 'argv', ['benchmark','baselines'])
    command.main()
    results = Path('results/2021-2025')
    for family, models in FAMILY_MODELS.items():
        def evaluate(path, configs, config_hash, *, years):
            assert years == (2021,2022,2023,2024,2025)
            return runs.loc[runs.model.isin(models)].assign(config_sha256=config_hash).to_dict('records'), [forecasts.loc[forecasts.model.isin(models)]]
        run_test(results, family, prepared, compare_forecasts.FROZEN_CONFIG_DIR/CONFIG_FILENAMES[family], evaluate)
    monkeypatch.setattr(compare_forecasts, 'TEST_SAMPLE_COUNTS', {year:100 for year in range(2021,2026)})
    monkeypatch.setattr(sys, 'argv', ['compare_forecasts'])
    compare_forecasts.main()
    summary = pd.read_csv(results/'held_out_comparison.csv')
    assert summary.loc[summary.group.eq('Overall'), 'samples'].eq(500).all()
    assert set(summary.group) >= set(map(str,range(2021,2026)))
    assert not Path('results/held_out_comparison.csv').exists()
