# train_model.py
# Trains Linear Regression + Random Forest forecasting models
# Evaluates performance and saves best model + predictions
# Input:  data/featured_sales.csv
# Output: models/random_forest_model.pkl
#         data/predictions.csv
#         data/feature_importances.csv

import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def train_and_evaluate():
    print("=" * 55)
    print("  Model Training — Store Sales Forecasting")
    print("=" * 55)

    # ── Load featured data ─────────────────────────────────
    print("\n[1/5] Loading featured data...")
    df = pd.read_csv("data/featured_sales.csv", parse_dates=["date"])
    print(f"      Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ── Time-series split (last 6 months = test) ──────────
    print("\n[2/5] Preparing train/test split...")
    cutoff = df["date"].max() - pd.DateOffset(months=6)
    train_df = df[df["date"] <= cutoff]
    test_df  = df[df["date"] >  cutoff]

    # Sample 200k from train to keep training fast
    train_sample = train_df.sample(n=min(200000, len(train_df)), random_state=42)

    # ── Define features & target ───────────────────────────
    feature_cols = [
        "store_nbr", "family_encoded", "onpromotion",
        "year", "month", "quarter", "day_of_week",
        "day_of_year", "week_of_year", "is_weekend",
        "is_month_start", "is_month_end",
        "is_holiday_season", "is_summer", "is_new_year",
        "sales_lag_7", "sales_lag_14", "sales_lag_30",
        "rolling_mean_7", "rolling_mean_30",
        "rolling_std_7", "rolling_max_7"
    ]

    X_train = train_sample[feature_cols]
    y_train = train_sample["sales"]
    X_test  = test_df[feature_cols]
    y_test  = test_df["sales"]
    test_dates = test_df["date"]

    print(f"      Train size : {len(X_train):,} rows")
    print(f"      Test size  : {len(X_test):,} rows")
    print(f"      Test period: {test_df['date'].min().date()} → {test_df['date'].max().date()}")

    # ── Model 1: Linear Regression (baseline) ────────────
    print("\n[3/5] Training Linear Regression (baseline)...")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_pred = np.clip(lr_pred, 0, None)
    lr_metrics = {
        "MAE":  mean_absolute_error(y_test, lr_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, lr_pred)),
        "MAPE": mape(y_test, lr_pred),
        "R2":   r2_score(y_test, lr_pred),
    }
    print(f"      MAE={lr_metrics['MAE']:.2f} | RMSE={lr_metrics['RMSE']:.2f} | MAPE={lr_metrics['MAPE']:.1f}% | R²={lr_metrics['R2']:.3f}")

    # ── Model 2: Random Forest (main model) ───────────────
    print("\n[4/5] Training Random Forest (main model)...")
    print("      This may take 1-2 minutes...")
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_pred = np.clip(rf_pred, 0, None)
    rf_metrics = {
        "MAE":  mean_absolute_error(y_test, rf_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, rf_pred)),
        "MAPE": mape(y_test, rf_pred),
        "R2":   r2_score(y_test, rf_pred),
    }
    print(f"      MAE={rf_metrics['MAE']:.2f} | RMSE={rf_metrics['RMSE']:.2f} | MAPE={rf_metrics['MAPE']:.1f}% | R²={rf_metrics['R2']:.3f}")

    # ── Print comparison table ─────────────────────────────
    print("\n" + "─" * 55)
    print("  MODEL COMPARISON")
    print("─" * 55)
    print(f"  {'Model':<22} {'MAE':>7} {'RMSE':>7} {'MAPE':>7} {'R²':>7}")
    print(f"  {'─'*22} {'─'*7} {'─'*7} {'─'*7} {'─'*7}")
    print(f"  {'Linear Regression':<22} {lr_metrics['MAE']:>7.2f} {lr_metrics['RMSE']:>7.2f} {lr_metrics['MAPE']:>6.1f}% {lr_metrics['R2']:>7.3f}")
    print(f"  {'Random Forest':<22} {rf_metrics['MAE']:>7.2f} {rf_metrics['RMSE']:>7.2f} {rf_metrics['MAPE']:>6.1f}% {rf_metrics['R2']:>7.3f}")
    print("─" * 55)

    # ── Save model & predictions ───────────────────────────
    print("\n[5/5] Saving model and predictions...")
    os.makedirs("models", exist_ok=True)

    with open("models/random_forest_model.pkl", "wb") as f:
        pickle.dump(rf, f)
    with open("models/linear_regression_model.pkl", "wb") as f:
        pickle.dump(lr, f)
    print("      models/random_forest_model.pkl ✓")
    print("      models/linear_regression_model.pkl ✓")

    # Save predictions for visualization
    pred_df = pd.DataFrame({
        "date":    test_dates.values,
        "actual":  y_test.values,
        "lr_pred": lr_pred,
        "rf_pred": rf_pred,
    }).sort_values("date")
    pred_df.to_csv("data/predictions.csv", index=False)
    print("      data/predictions.csv ✓")

    # Save feature importances
    fi_df = pd.DataFrame({
        "feature":    feature_cols,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False)
    fi_df.to_csv("data/feature_importances.csv", index=False)
    print("      data/feature_importances.csv ✓")

    print("\n" + "─" * 55)
    print(f"  Best model : Random Forest (R² = {rf_metrics['R2']:.3f})")
    print(f"  Avg error  : ±{rf_metrics['MAE']:.2f} units per prediction")
    print("─" * 55)
    print("\n  ✓ Training complete!")
    print("=" * 55)

if __name__ == "__main__":
    train_and_evaluate()
