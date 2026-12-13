"""Train a KNN regressor on lagged daily web traffic, compare it with naive baselines,
then refit on all training data, save the model and produce a 100-day recursive forecast.

Run from the repository root:  python src/train_model.py
"""
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor

from features import (
    IMAGES_DIR, MODEL_PATH, RESULTS_DIR, evaluate, lag_feature_names,
    load_series, make_lag_features, recursive_forecast,
)

FORECAST_DAYS = 100
TEST_SHARE = 0.2

for folder in (IMAGES_DIR, RESULTS_DIR, MODEL_PATH.parent):
    folder.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load data and explore
# ---------------------------------------------------------------------------
raw = load_series("web_traffic.csv")
print(f"Training data: {len(raw)} days, {raw.date.min():%Y-%m-%d} to {raw.date.max():%Y-%m-%d}")
print(raw["users"].describe().round(1).to_string(), "\n")

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(raw.date, raw.users, lw=0.8, color="#9db4d0", label="Daily users")
ax.plot(raw.date, raw.users.rolling(7, center=True).mean(), lw=2, color="#1f4e79", label="7-day rolling mean")
ax.set(title="Daily website users, Jul 2020 - Aug 2021", ylabel="Users")
ax.legend()
fig.tight_layout()
fig.savefig(IMAGES_DIR / "traffic_history.png", dpi=150)
plt.close(fig)

weekday = raw.groupby(raw.date.dt.day_name())["users"].mean()
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekday = weekday.reindex(order)
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(weekday.index.str[:3], weekday.values, color=["#1f4e79"] * 5 + ["#e07b39"] * 2)
ax.set(title="Average users by day of week", ylabel="Users")
fig.tight_layout()
fig.savefig(IMAGES_DIR / "weekday_pattern.png", dpi=150)
plt.close(fig)
print("Average users by weekday:\n", weekday.round(0).to_string(), "\n")

# ---------------------------------------------------------------------------
# 2. Lag features and chronological train/test split (no shuffling)
# ---------------------------------------------------------------------------
data = make_lag_features(raw)
features = lag_feature_names()
X, y = data[features], data["users"]
split = int((1 - TEST_SHARE) * len(data))
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
print(f"Samples after lagging: {len(data)} (train {len(X_train)}, test {len(X_test)})")

# ---------------------------------------------------------------------------
# 3. Tune k and weighting with time-series cross-validation on the training part only
# ---------------------------------------------------------------------------
search = GridSearchCV(
    KNeighborsRegressor(),
    {"n_neighbors": [3, 5, 7, 10, 15, 20, 30], "weights": ["uniform", "distance"]},
    cv=TimeSeriesSplit(n_splits=5),
    scoring="neg_mean_absolute_error",
)
search.fit(X_train, y_train)
cv = pd.DataFrame(search.cv_results_)[["param_n_neighbors", "param_weights", "mean_test_score", "std_test_score"]]
cv.columns = ["n_neighbors", "weights", "cv_MAE", "cv_MAE_std"]
cv[["cv_MAE", "cv_MAE_std"]] = cv[["cv_MAE", "cv_MAE_std"]].abs().round(1)
cv = cv.sort_values("cv_MAE").reset_index(drop=True)
cv.to_csv(RESULTS_DIR / "cv_results.csv", index=False)
best = search.best_params_
print(f"Best parameters by 5-fold TimeSeriesSplit MAE: {best}\n")

# ---------------------------------------------------------------------------
# 4. Evaluate on the hold-out test period against naive baselines
# ---------------------------------------------------------------------------
model = KNeighborsRegressor(**best).fit(X_train, y_train)
y_pred = model.predict(X_test)
original = KNeighborsRegressor(n_neighbors=15, weights="distance").fit(X_train, y_train)

test_metrics = pd.DataFrame({
    f"KNN (k={best['n_neighbors']}, {best['weights']}) - tuned": evaluate(y_test, y_pred),
    "KNN (k=15, distance) - original setting": evaluate(y_test, original.predict(X_test)),
    "Naive: yesterday's value": evaluate(y_test, X_test["users_t-1"]),
    "Seasonal naive: same weekday last week": evaluate(y_test, X_test["users_t-7"]),
}).T
test_metrics.index.name = "model"
test_metrics.to_csv(RESULTS_DIR / "test_metrics.csv")
print("Hold-out test period", f"{data.date.iloc[split]:%Y-%m-%d} to {data.date.iloc[-1]:%Y-%m-%d}")
print(test_metrics.to_string(), "\n")

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(data.date.iloc[:split], y_train, color="#9db4d0", lw=1, label="Train (actual)")
ax.plot(data.date.iloc[split:], y_test, color="#1f4e79", lw=1.5, label="Test (actual)")
ax.plot(data.date.iloc[split:], y_pred, color="#e07b39", lw=1.5, ls="--", label="KNN one-day-ahead prediction")
ax.set(title="KNN one-day-ahead predictions on the hold-out period", ylabel="Users")
ax.legend()
fig.tight_layout()
fig.savefig(IMAGES_DIR / "test_predictions.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Refit on the full training period, save the model, forecast 100 days recursively
# ---------------------------------------------------------------------------
final_model = KNeighborsRegressor(**best).fit(X, y)
with open(MODEL_PATH, "wb") as f:
    pickle.dump(final_model, f)
print(f"Final model refit on all {len(X)} samples and saved to {MODEL_PATH.relative_to(MODEL_PATH.parents[1])}")

future = recursive_forecast(final_model, raw["users"].values, FORECAST_DAYS)
future_dates = pd.date_range(raw.date.iloc[-1] + pd.Timedelta(days=1), periods=FORECAST_DAYS, freq="D")
pd.DataFrame({"date": future_dates.strftime("%Y-%m-%d"), "forecast_users": future.round(0).astype(int)}).to_csv(
    RESULTS_DIR / "forecast_100_days.csv", index=False)
print(f"Recursive forecast saved: {future_dates[0]:%Y-%m-%d} to {future_dates[-1]:%Y-%m-%d}")
