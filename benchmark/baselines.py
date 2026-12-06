"""Persistence and training-only GARCH(1,1) with causal daily state updates."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import TEST_YEARS
from .environment import CPU_THREADS, benchmark_environment
from .io import load_split, sha256, write_json
from .runner_options import checked_years


BASELINE_MODELS = ("persistence", "garch")
GARCH_COEFFICIENTS = ("omega", "alpha", "beta")
BASELINE_PACKAGES = ("numpy", "pandas", "scipy", "arch", "threadpoolctl")


def fit_garch(training_returns_pct):
    """Zero-mean normal GARCH, percentage-return scale for stable optimization."""
    from arch import arch_model
    values = np.asarray(training_returns_pct, dtype=float)
    if len(values) < 100 or not np.isfinite(values).all() or values.std() <= 0:
        raise ValueError("GARCH needs at least 100 finite, nonconstant training returns")
    with threadpool_limits(limits=CPU_THREADS):
        start = time.perf_counter()
        result = arch_model(values, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False).fit(disp="off")
        fit_seconds = time.perf_counter() - start
    if result.convergence_flag != 0:
        raise RuntimeError(f"GARCH optimizer did not converge: {result.optimization_result.message}")
    return {"omega":float(result.params["omega"]), "alpha":float(result.params["alpha[1]"]),
        "beta":float(result.params["beta[1]"]), "initial_variance":float(result.conditional_volatility[0]**2),
        "fit_observations":len(values), "convergence_flag":int(result.convergence_flag),
        "fit_seconds":fit_seconds}


def garch_forecasts(returns_pct, *, omega, alpha, beta, initial_variance):
    """At each close t forecast sqrt(252 * mean(next five variances)) / 100."""
    r = np.asarray(returns_pct, dtype=float)
    if not np.isfinite(r).all(): raise ValueError("Nonfinite GARCH input")
    variance = float(initial_variance)
    predictions = []
    for observed in r:
        next_variance = omega + alpha * observed**2 + beta * variance
        horizon = [next_variance]
        for _ in range(4):
            horizon.append(omega + (alpha + beta) * horizon[-1])
        predictions.append(np.sqrt(252*np.mean(horizon))/100)
        variance = next_variance
    return np.asarray(predictions)


def pointwise_losses(target, prediction):
    """Squared error, absolute error, and QLIKE with a variance floor of 1e-12."""
    y, p = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    if y.shape != p.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(p).all() or (y < 0).any() or (p < 0).any():
        raise ValueError("Metrics require matching, finite, nonnegative forecasts and targets")
    ratio = np.maximum(y*y, 1e-12)/np.maximum(p*p, 1e-12)
    error = y - p
    return error**2, np.abs(error), ratio-np.log(ratio)-1


def score(target, prediction):
    squared, absolute, qlike = pointwise_losses(target, prediction)
    return {"samples":int(squared.size), "rmse":float(np.sqrt(np.mean(squared))),
            "mae":float(np.mean(absolute)), "qlike":float(np.mean(qlike))}


def evaluate_baselines(root, *, years=TEST_YEARS):
    """Use exactly the prepared eligible validation/test rows, never train on them."""
    manifest = json.loads((root / "manifest.json").read_text())
    daily_path = root / "daily_features.csv"
    if sha256(daily_path) != manifest["files_sha256"]["daily_features.csv"]:
        raise ValueError("Daily feature hash mismatch")
    daily = pd.read_csv(daily_path, parse_dates=["date"])
    predictions, parameters, timing = [], [], []
    for year in years:
        print(f"Fitting statistical baselines for fold {year}", flush=True)
        splits = {split: load_split(root, year, split) for split in ("validation", "test")}
        last_origin = splits["test"]["metadata"].date.max()
        by_ticker = {}
        fit_seconds = garch_seconds = 0.0
        for ticker in manifest["ticker_to_id"]:
            stock = daily.loc[daily.ticker.eq(ticker) & daily.log_return.notna() & daily.date.le(last_origin)]
            returns = stock.sort_values("date").set_index("date").log_return * 100
            train = returns.loc[returns.index < f"{year-1}-01-01"]
            params = fit_garch(train.to_numpy())
            fit_seconds += params["fit_seconds"]
            parameters.append(dict(fold=year, ticker=ticker, training_end=str(train.index.max().date()), **params))

            start = time.perf_counter()
            forecasts = garch_forecasts(returns.to_numpy(),
                **{key: params[key] for key in (*GARCH_COEFFICIENTS, "initial_variance")})
            by_ticker[ticker] = pd.Series(forecasts, index=returns.index)
            garch_seconds += time.perf_counter() - start
        for split, d in splits.items():
            meta = d["metadata"].copy()
            meta["target"] = d["target"]

            start = time.perf_counter()
            persistence = meta.trailing_volatility_5d.to_numpy(copy=True)
            persistence_seconds = time.perf_counter() - start
            start = time.perf_counter()
            garch = [by_ticker[row.ticker].loc[row.date] for row in meta.itertuples()]
            alignment_seconds = time.perf_counter() - start
            meta["persistence"] = persistence
            meta["garch"] = garch
            predictions.append(meta)

            if split == "test":
                timing.extend([
                    dict(fold=year, model="persistence", samples=len(meta), fit_seconds=None,
                         inference_seconds=persistence_seconds, fitted_models=0, model_size=0,
                         size_definition="no fitted coefficients"),
                    dict(fold=year, model="garch", samples=len(meta), fit_seconds=fit_seconds,
                         inference_seconds=garch_seconds + alignment_seconds, fitted_models=len(by_ticker),
                         model_size=len(by_ticker) * len(GARCH_COEFFICIENTS),
                         size_definition="GARCH coefficients across stock models"),
                ])
    return pd.concat(predictions, ignore_index=True), parameters, timing


def run_baselines(root, *, output=None, years=TEST_YEARS):
    years = checked_years(years)
    root = Path(root)
    out = root / "baselines" if output is None else Path(output)
    if out.exists(): raise FileExistsError(f"Baseline outputs already exist: {out}")
    pred, parameters, timing = evaluate_baselines(root, years=years)
    rows = []
    for (fold, split), group in pred.groupby(["fold", "split"]):
        for model in BASELINE_MODELS:
            for regime in ("all", "low", "medium", "high"):
                g = group if regime == "all" else group.loc[group.regime.eq(regime)]
                if len(g): rows.append({"fold":int(fold), "split":split, "model":model, "regime":regime, **score(g.target, g[model])})
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as directory:
        staged = Path(directory) / "baselines"
        staged.mkdir()
        pred.to_csv(staged / "predictions.csv", index=False, date_format="%Y-%m-%d", float_format="%.17g")
        pd.DataFrame(rows).to_csv(staged / "metrics.csv", index=False, float_format="%.17g")
        pd.DataFrame(timing).assign(**benchmark_environment(BASELINE_PACKAGES)).to_csv(staged / "timing.csv", index=False)
        write_json(staged / "garch_parameters.json", parameters)
        write_json(staged / "method.json", {"garch":"Zero-mean Gaussian GARCH(1,1), fit once per ticker/fold to training returns only; fixed parameters during validation/test; states update only with returns observed by forecast close",
            "garch_target_mapping":"Annualized sqrt(mean of five conditional daily variance forecasts); a variance-derived volatility proxy, not the exact conditional mean of sample standard deviation",
            "persistence":"Current trailing five-day annualized sample volatility",
            "qlike":"target_variance/predicted_variance - log(target_variance/predicted_variance) - 1; variance floor 1e-12",
            "selection":"No validation/test tuning; no baseline rows dropped",
            "files_sha256":{p.name:sha256(p) for p in staged.iterdir() if p.is_file()}})
        staged.rename(out)
    return rows
