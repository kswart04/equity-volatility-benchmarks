"""Pooled regressors for the prepared 20-day volatility benchmark."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor


SEED = 576
PREDICTION_FLOOR = 1e-6


def flatten_features(split):
    """Return 60 day-major features followed by ten ticker indicators per row."""
    windows = np.asarray(split["x"])
    ticker_ids = np.asarray(split["ticker_id"])
    if windows.ndim != 3 or windows.shape[1:] != (20, 3):
        raise ValueError(f"Expected windows of shape [N, 20, 3], got {windows.shape}")
    if ticker_ids.shape != (len(windows),) or not np.issubdtype(ticker_ids.dtype, np.integer):
        raise ValueError("Expected one integer ticker ID per window")
    if ((ticker_ids < 0) | (ticker_ids >= 10)).any():
        raise ValueError("Ticker IDs must be between 0 and 9")

    history = windows.reshape(len(windows), 60)
    ticker_features = np.eye(10, dtype=history.dtype)[ticker_ids]
    return np.concatenate((history, ticker_features), axis=1)


def train_random_forest(train, **settings):
    """Fit the reference Random Forest settings on pooled training windows."""
    defaults = dict(n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=SEED, n_jobs=1)
    model = RandomForestRegressor(**(defaults | settings))
    return model.fit(flatten_features(train), train["target"])


def train_ridge(train, **settings):
    """Fit Ridge on the prepared features and unscaled volatility targets."""
    model = Ridge(**({"alpha": 1.0} | settings))
    return model.fit(flatten_features(train), train["target"])


def train_xgboost(train, **settings):
    """Fit a squared-error XGBoost regressor on pooled training windows."""
    defaults = dict(
        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
        objective="reg:squarederror", random_state=SEED, n_jobs=1,
    )
    model = XGBRegressor(**(defaults | settings))
    return model.fit(flatten_features(train), train["target"])


def _predict(model, split):
    forecast = np.asarray(model.predict(flatten_features(split)), dtype=float)
    if not np.isfinite(forecast).all():
        raise ValueError("Traditional model produced a nonfinite volatility forecast")
    return forecast


def predict_random_forest(model, split):
    """Return one annualized decimal volatility forecast per input window."""
    return _predict(model, split)


def predict_volatility(model, split):
    """Return forecasts and a mask of rows raised to the 1e-6 volatility floor.

    Ridge and XGBoost can predict values below the floor. Random Forest
    averages nonnegative training targets and uses its predictions directly.
    """
    if isinstance(model, RandomForestRegressor):
        forecast = predict_random_forest(model, split)
        return forecast, np.zeros(forecast.shape, dtype=bool)

    forecast = _predict(model, split)
    return np.maximum(forecast, PREDICTION_FLOOR), forecast < PREDICTION_FLOOR
