"""Load the saved model and check it on 101 unseen days (26 Aug - 4 Dec 2021).

Two checks are made:
  1. One-day-ahead: each day is predicted from the 9 actual days before it. The last 9 days
     of the training file are used as history, so every one of the 101 new days gets a prediction.
  2. Recursive: the 100-day forecast made by train_model.py (no new data used) is compared
     with what actually happened.

Run from the repository root after train_model.py:  python src/predict_new_data.py
"""
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from features import (
    IMAGES_DIR, MODEL_PATH, N_LAGS, RESULTS_DIR, evaluate, lag_feature_names,
    load_series, make_lag_features,
)

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

history = load_series("web_traffic.csv")
new = load_series("web_traffic_new_data.csv")
print(f"New data: {len(new)} days, {new.date.min():%Y-%m-%d} to {new.date.max():%Y-%m-%d}")

# ---------------------------------------------------------------------------
# 1. One-day-ahead predictions on the new period
# ---------------------------------------------------------------------------
combined = pd.concat([history.tail(N_LAGS), new], ignore_index=True)
lagged = make_lag_features(combined)  # exactly the 101 new days remain
X_new, y_new = lagged[lag_feature_names()], lagged["users"]
y_pred = model.predict(X_new)

metrics = {
    "KNN one-day-ahead": evaluate(y_new, y_pred),
    "Naive: yesterday's value": evaluate(y_new, X_new["users_t-1"]),
    "Seasonal naive: same weekday last week": evaluate(y_new, X_new["users_t-7"]),
}

# ---------------------------------------------------------------------------
# 2. Recursive 100-day forecast vs actual
# ---------------------------------------------------------------------------
forecast = pd.read_csv(RESULTS_DIR / "forecast_100_days.csv", parse_dates=["date"])
check = forecast.merge(new, on="date")
metrics["KNN recursive 100-day forecast"] = evaluate(check.users, check.forecast_users)
mean_level = pd.Series(history.users.mean(), index=check.index)
metrics["Flat forecast: training mean"] = evaluate(check.users, mean_level)

result = pd.DataFrame(metrics).T
result.index.name = "model"
result.to_csv(RESULTS_DIR / "new_data_metrics.csv")
print(result.to_string())

out = lagged[["date", "users"]].assign(predicted_one_day_ahead=y_pred.round(0).astype(int))
out = out.merge(forecast, on="date", how="left").rename(columns={"users": "actual_users"})
out["date"] = out["date"].dt.strftime("%Y-%m-%d")
out.to_csv(RESULTS_DIR / "new_data_predictions.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(lagged.date, y_new, color="#1f4e79", lw=1.5, label="Actual")
ax.plot(lagged.date, y_pred, color="#e07b39", lw=1.5, ls="--", label="One-day-ahead prediction")
ax.plot(forecast.date, forecast.forecast_users, color="#7a7a7a", lw=1.5, ls=":", label="Recursive 100-day forecast")
ax.set(title="Saved model on unseen data, 26 Aug - 4 Dec 2021", ylabel="Users")
ax.legend()
fig.tight_layout()
fig.savefig(IMAGES_DIR / "new_data_predictions.png", dpi=150)
plt.close(fig)
print("Saved results/new_data_metrics.csv, results/new_data_predictions.csv and images/new_data_predictions.png")
