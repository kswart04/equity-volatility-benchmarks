"""Persistence and training-only GARCH(1,1) with causal daily state updates."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .io import load_split, sha256, write_json


def fit_garch(training_returns_pct):
    """Zero-mean normal GARCH, percentage-return scale for stable optimization."""
    from arch import arch_model
    values = np.asarray(training_returns_pct, dtype=float)
    if len(values) < 100 or not np.isfinite(values).all() or values.std() <= 0:
        raise ValueError("GARCH needs at least 100 finite, nonconstant training returns")
    start = time.perf_counter()
    result = arch_model(values, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False).fit(disp="off")
    if result.convergence_flag != 0:
        raise RuntimeError(f"GARCH optimizer did not converge: {result.optimization_result.message}")
    return {"omega":float(result.params["omega"]), "alpha":float(result.params["alpha[1]"]),
        "beta":float(result.params["beta[1]"]), "initial_variance":float(result.conditional_volatility[0]**2),
        "fit_observations":len(values), "convergence_flag":int(result.convergence_flag),
        "fit_seconds":time.perf_counter()-start}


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


def score(target, prediction):
    """QLIKE ratio form on variances, floored at 1e-12 for numerical safety."""
    y, p = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    if y.shape != p.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(p).all() or (y < 0).any() or (p < 0).any():
        raise ValueError("Metrics require matching, finite, nonnegative forecasts and targets")
    ratio = np.maximum(y*y, 1e-12)/np.maximum(p*p, 1e-12)
    return {"samples":int(y.size), "rmse":float(np.sqrt(np.mean((y-p)**2))),
            "mae":float(np.mean(np.abs(y-p))), "qlike":float(np.mean(ratio-np.log(ratio)-1))}


def run_baselines(root):
    """Use exactly the prepared eligible validation/test rows, never train on them."""
    root = Path(root)
    out = root / "baselines"
    if out.exists(): raise FileExistsError(f"Baseline outputs already exist: {out}")
    manifest = json.loads((root / "manifest.json").read_text())
    daily_path = root / "daily_features.csv"
    if sha256(daily_path) != manifest["files_sha256"]["daily_features.csv"]:
        raise ValueError("Daily feature hash mismatch")
    daily = pd.read_csv(daily_path, parse_dates=["date"])
    predictions, parameters = [], []
    for year in (2021, 2022, 2023, 2024):
        print(f"Fitting statistical baselines for fold {year}", flush=True)
        by_ticker = {}
        for ticker in manifest["ticker_to_id"]:
            g = daily.loc[daily.ticker.eq(ticker) & daily.log_return.notna()].sort_values("date")
            train_mask = g.date.lt(f"{year-1}-01-01")
            params = fit_garch(g.loc[train_mask, "log_return"].to_numpy()*100)
            parameters.append({"fold":year, "ticker":ticker, "training_end":str(g.loc[train_mask,"date"].max().date()), **params})
            forecasts = garch_forecasts(g.log_return.to_numpy()*100,
                **{k:params[k] for k in ("omega", "alpha", "beta", "initial_variance")})
            by_ticker[ticker] = pd.Series(forecasts, index=g.date)
        for split in ("validation", "test"):
            d = load_split(root, year, split)
            meta = d["metadata"].copy()
            meta["target"] = d["target"]
            meta["persistence"] = meta.trailing_volatility_5d
            meta["garch"] = [by_ticker[row.ticker].loc[row.date] for row in meta.itertuples()]
            predictions.append(meta)
    pred = pd.concat(predictions, ignore_index=True)
    rows = []
    for (fold, split), group in pred.groupby(["fold", "split"]):
        for model in ("persistence", "garch"):
            for regime in ("all", "low", "medium", "high"):
                g = group if regime == "all" else group.loc[group.regime.eq(regime)]
                if len(g): rows.append({"fold":int(fold), "split":split, "model":model, "regime":regime, **score(g.target, g[model])})
    out.mkdir()
    pred.to_csv(out / "predictions.csv", index=False, date_format="%Y-%m-%d", float_format="%.17g")
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False, float_format="%.17g")
    write_json(out / "garch_parameters.json", parameters)
    write_json(out / "method.json", {"garch":"Zero-mean Gaussian GARCH(1,1), fit once per ticker/fold to training returns only; fixed parameters during validation/test; states update only with returns observed by forecast close",
        "garch_target_mapping":"Annualized sqrt(mean of five conditional daily variance forecasts); a variance-derived volatility proxy, not the exact conditional mean of sample standard deviation",
        "persistence":"Current trailing five-day annualized sample volatility",
        "qlike":"target_variance/predicted_variance - log(target_variance/predicted_variance) - 1; variance floor 1e-12",
        "selection":"No validation/test tuning; no baseline rows dropped",
        "files_sha256":{p.name:sha256(p) for p in out.iterdir() if p.is_file()}})
    return rows
