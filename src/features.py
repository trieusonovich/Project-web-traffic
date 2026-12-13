"""Shared helpers: data loading, lag features, metrics and the recursive forecast."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "web_traffic_knn.pkl"
IMAGES_DIR = ROOT / "images"
RESULTS_DIR = ROOT / "results"

N_LAGS = 9  # the previous 9 days are used to predict the current day


def load_series(file_name: str) -> pd.DataFrame:
    """Read a CSV with columns `date` (YYYY-MM-DD) and `users`."""
    df = pd.read_csv(DATA_DIR / file_name, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def lag_feature_names(n_lags: int = N_LAGS) -> list[str]:
    return [f"users_t-{i}" for i in range(1, n_lags + 1)]


def make_lag_features(df: pd.DataFrame, n_lags: int = N_LAGS) -> pd.DataFrame:
    """Add columns users_t-1 ... users_t-n (most recent day first) and drop incomplete rows."""
    out = df.copy()
    for i in range(1, n_lags + 1):
        out[f"users_t-{i}"] = out["users"].shift(i)
    return out.dropna().reset_index(drop=True)


def evaluate(y_true, y_pred) -> dict:
    """MAE, RMSE, R² and MAE as a share of the mean actual value."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    return {
        "MAE": round(mae, 1),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 1),
        "R2": round(r2_score(y_true, y_pred), 3),
        "MAE_pct_of_mean": round(100 * mae / y_true.mean(), 1),
    }


def recursive_forecast(model, history: np.ndarray, steps: int, n_lags: int = N_LAGS) -> np.ndarray:
    """Forecast `steps` days ahead, feeding each prediction back in as the newest lag.

    `history` is in chronological order (oldest first). The model expects features
    ordered users_t-1 (yesterday) ... users_t-n, so the window is reversed before predicting.
    """
    window = list(np.asarray(history, dtype=float)[-n_lags:])
    columns = lag_feature_names(n_lags)
    predictions = []
    for _ in range(steps):
        features = pd.DataFrame([window[::-1]], columns=columns)
        next_value = float(model.predict(features)[0])
        predictions.append(next_value)
        window = window[1:] + [next_value]
    return np.array(predictions)
