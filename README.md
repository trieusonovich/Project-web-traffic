# Web Traffic Forecasting with KNN

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.1-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20analysis-150458?logo=pandas&logoColor=white)

A time series forecasting project that predicts the number of daily website users from the previous 9 days with a **K-Nearest Neighbors regressor**. The model is tuned with time-series cross-validation, compared with naive baselines, saved, and then checked on 101 days of data it has never seen.

**Key findings**

- One day ahead, the tuned KNN (k = 5, distance-weighted) reaches **R² = 0.90 and MAE = 174 users (6.8% of the mean)** on the hold-out period. It beats both naive baselines, including the strong "same weekday last week" forecast (MAE 208).
- On **101 unseen days** (26 Aug - 4 Dec 2021) the saved model still explains **79% of the variance** (MAE 444, 12.5% of the mean) and stays ahead of both baselines, even though traffic moved to levels well above the end of the training period.
- **Forecasting 100 days ahead recursively does not work.** Fed its own predictions, the model settles into a repeating weekly pattern around 2,200 users and misses the autumn surge. On the new data it is worse than simply forecasting the training mean (MAE 1,730 vs 1,456).
- Takeaway: a lag-based KNN is a good short-term (next-day) forecaster for this site, not a long-horizon one.

![Saved model on unseen data](images/new_data_predictions.png)

---

## Table of Contents

- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Limitations and Next Steps](#limitations-and-next-steps)
- [Author](#author)

---

## Dataset

| File | Period | Days | Use |
|---|---|---|---|
| `data/web_traffic.csv` | 01 Jul 2020 - 25 Aug 2021 | 421 | Training, tuning and hold-out test |
| `data/web_traffic_new_data.csv` | 26 Aug 2021 - 04 Dec 2021 | 101 | Final check on unseen data |

Each file has two columns, `date` (YYYY-MM-DD) and `users` (daily users). There are no missing days or values. In the training file the mean is about 2,792 users per day (min 133, max 6,807). An automated EDA report made with ydata-profiling is in [`reports/web_traffic_eda_report.html`](reports/web_traffic_eda_report.html) (download it and open it in a browser).

![Daily website users](images/traffic_history.png)

The series has a clear **weekly cycle**: weekdays average 2,900-3,200 users, Saturdays about 2,200 and Sundays about 1,900. It also has large slow swings, with a peak in late November 2020 and a sharp drop around New Year.

![Average users by day of week](images/weekday_pattern.png)

## Methodology

1. **Lag features.** Each day is described by the user counts of the 9 days before it (`users_t-1` ... `users_t-9`). Nine lags cover more than one full week, so the weekly cycle is visible to the model. After dropping the first 9 days, 412 samples remain.
2. **Chronological split.** The first 80% (329 samples) is used for training and the last 20% (83 samples, 4 Jun - 25 Aug 2021) for testing, without shuffling, so no future information leaks into training.
3. **Tuning.** `n_neighbors` (3 to 30) and `weights` (uniform or distance) are chosen by 5-fold `TimeSeriesSplit` cross-validation on the training part only, minimizing MAE. The best setting is **k = 5, distance-weighted** (full grid in `results/cv_results.csv`).
4. **Baselines.** The model is compared with two naive forecasts: yesterday's value, and the value on the same weekday last week (seasonal naive).
5. **Final model.** After testing, the model is refit on the full training period and saved to `models/web_traffic_knn.pkl`.
6. **Unseen data.** The saved model is checked on the 101 new days in two ways: one day ahead (each day predicted from the 9 actual days before it, using the end of the training file as history for the first days), and as a recursive 100-day forecast made only from the training data, where each prediction is fed back in as the newest lag.

Metrics: MAE, RMSE, R², and MAE as a percentage of the mean actual value.

## Results

### Hold-out test period (4 Jun - 25 Aug 2021, 83 days)

| Model | MAE | RMSE | R² | MAE % of mean |
|---|---|---|---|---|
| **KNN (k=5, distance) - tuned** | **173.8** | **244.8** | **0.900** | **6.8** |
| KNN (k=15, distance) - first version of this project | 181.8 | 250.5 | 0.895 | 7.1 |
| Naive: yesterday's value | 430.0 | 575.6 | 0.447 | 16.9 |
| Seasonal naive: same weekday last week | 208.2 | 293.8 | 0.856 | 8.2 |

![KNN predictions on the hold-out period](images/test_predictions.png)

The seasonal naive forecast is already strong because of the weekly cycle. KNN improves on it by about 17% in MAE because it also reacts to the level of the last few days.

### Unseen data (26 Aug - 4 Dec 2021, 101 days)

| Model | MAE | RMSE | R² | MAE % of mean |
|---|---|---|---|---|
| **KNN one day ahead** | **443.9** | **704.6** | **0.788** | **12.5** |
| Naive: yesterday's value | 661.4 | 888.5 | 0.662 | 18.6 |
| Seasonal naive: same weekday last week | 898.1 | 1,165.2 | 0.420 | 25.3 |
| KNN recursive 100-day forecast | 1,729.5 | 2,042.0 | -0.775 | 48.6 |
| Flat forecast: training mean | 1,455.9 | 1,715.3 | -0.253 | 40.9 |

The new period is harder than the test period: traffic climbs to almost 6,800 users in October and then falls to a few hundred in late November, a pattern similar to the same months of 2020. One day ahead, the model follows these moves with a short lag and keeps most of its accuracy. The recursive forecast cannot see them at all, because after a few steps it only sees its own predictions and repeats an average week.

## Project Structure

```
web-traffic-report/
├── data/
│   ├── web_traffic.csv               # training data, 421 days
│   └── web_traffic_new_data.csv      # unseen data, 101 days
├── src/
│   ├── features.py                   # loading, lag features, metrics, recursive forecast
│   ├── train_model.py                # EDA charts, tuning, test vs baselines, final model, forecast
│   └── predict_new_data.py           # saved model on unseen data
├── models/
│   └── web_traffic_knn.pkl           # final KNN model (scikit-learn 1.7.1)
├── results/                          # metrics, CV grid, forecasts and predictions as CSV
├── images/                           # charts used in this README
├── reports/
│   └── web_traffic_eda_report.html   # ydata-profiling EDA report
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/trieusonovich/Pet-project-web-traffic.git
cd Pet-project-web-traffic
pip install -r requirements.txt

# 1. Charts, tuning, hold-out test, save the model, 100-day forecast
python src/train_model.py

# 2. Check the saved model on the unseen data
python src/predict_new_data.py
```

All paths are relative to the repository, so the scripts can be run from any folder. Running step 1 regenerates `models/web_traffic_knn.pkl`, so a different scikit-learn version is not a problem.

## Limitations and Next Steps

- The model only uses past user counts. Calendar features (day of week, holidays), marketing campaigns or traffic sources would likely explain the large swings better.
- KNN cannot predict values outside the range it has seen in training, and its recursive forecasts collapse towards an average week. For longer horizons, models such as SARIMA, Prophet or gradient boosting with calendar features should be tried.
- The data covers just over one year, so the yearly pattern (autumn peak, drop at New Year) cannot be learned yet.
- In production the model should be retrained regularly, for example weekly, on the latest data.

## Author

**Nguyen Dinh Trieu** - [trieu31072004@gmail.com](mailto:trieu31072004@gmail.com)
