# feature_engineering.py
# Reads cleaned_sales.csv, creates time-based features for ML model
# Input:  data/cleaned_sales.csv
# Output: data/featured_sales.csv (saved in same data/ folder)

import pandas as pd
import numpy as np

def engineer_features():
    print("=" * 55)
    print("  Feature Engineering — Store Sales Dataset")
    print("=" * 55)

    # ── Load cleaned data ──────────────────────────────────
    print("\n[1/5] Loading cleaned data...")
    df = pd.read_csv("data/cleaned_sales.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    print(f"      Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ── Step 1: Time-based features ────────────────────────
    print("\n[2/5] Creating time-based features...")
    df["year"]         = df["date"].dt.year
    df["month"]        = df["date"].dt.month
    df["quarter"]      = df["date"].dt.quarter
    df["day_of_week"]  = df["date"].dt.dayofweek      # 0=Mon, 6=Sun
    df["day_of_year"]  = df["date"].dt.dayofyear
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"]   = (df["date"].dt.dayofweek >= 5).astype(int)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"]   = df["date"].dt.is_month_end.astype(int)
    print("      year, month, quarter, day_of_week ✓")
    print("      week_of_year, is_weekend, month_start/end ✓")

    # ── Step 2: Seasonality flags ──────────────────────────
    print("\n[3/5] Adding seasonality flags...")
    df["is_holiday_season"] = df["month"].isin([11, 12]).astype(int)  # Nov/Dec
    df["is_summer"]         = df["month"].isin([6, 7, 8]).astype(int) # Jun-Aug
    df["is_new_year"]       = df["month"].isin([1]).astype(int)       # Jan
    print("      holiday_season (Nov/Dec), summer (Jun-Aug), new_year (Jan) ✓")

    # ── Step 3: Lag features (per store + family group) ────
    print("\n[4/5] Creating lag & rolling features...")
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    grp = df.groupby(["store_nbr", "family"])["sales"]

    # Lag features — past sales as predictors
    df["sales_lag_7"]  = grp.shift(7)    # sales 1 week ago
    df["sales_lag_14"] = grp.shift(14)   # sales 2 weeks ago
    df["sales_lag_30"] = grp.shift(30)   # sales 1 month ago

    # Rolling statistics — smoothed trends
    df["rolling_mean_7"]  = df.groupby(["store_nbr", "family"])["sales"].transform(lambda x: x.shift(1).rolling(window=7,  min_periods=1).mean())
    df["rolling_mean_30"] = df.groupby(["store_nbr", "family"])["sales"].transform(lambda x: x.shift(1).rolling(window=30, min_periods=1).mean())
    df["rolling_std_7"]   = df.groupby(["store_nbr", "family"])["sales"].transform(lambda x: x.shift(1).rolling(window=7,  min_periods=1).std().fillna(0))
    df["rolling_max_7"]   = df.groupby(["store_nbr", "family"])["sales"].transform(lambda x: x.shift(1).rolling(window=7,  min_periods=1).max())

    print("      lag_7, lag_14, lag_30 ✓")
    print("      rolling_mean_7, rolling_mean_30, rolling_std_7, rolling_max_7 ✓")

    # ── Step 4: Encode categorical columns ────────────────
    print("\n[5/5] Encoding categorical columns...")

    # Label encode family (keeps it as numbers, lighter than dummies for 33 categories)
    df["family_encoded"] = df["family"].astype("category").cat.codes

    # Store number is already numeric — keep as is
    print("      family → family_encoded (0–32) ✓")
    print("      store_nbr kept as numeric ✓")

    # ── Drop rows with NaN from lag features ──────────────
    before = len(df)
    df = df.dropna(subset=["sales_lag_7", "sales_lag_30"]).reset_index(drop=True)
    dropped = before - len(df)

    # ── Summary ────────────────────────────────────────────
    print("\n" + "─" * 55)
    print("  FEATURE ENGINEERING SUMMARY")
    print("─" * 55)
    print(f"  Rows before : {before:,}")
    print(f"  Rows after  : {len(df):,}  (dropped {dropped:,} lag NaN rows)")
    print(f"  Total features: {df.shape[1]} columns")
    print(f"  New features added: 16")
    print("─" * 55)
    print("  Features created:")
    new_cols = ["year","month","quarter","day_of_week","day_of_year",
                "week_of_year","is_weekend","is_month_start","is_month_end",
                "is_holiday_season","is_summer","is_new_year",
                "sales_lag_7","sales_lag_14","sales_lag_30",
                "rolling_mean_7","rolling_mean_30","rolling_std_7",
                "rolling_max_7","family_encoded"]
    for col in new_cols:
        print(f"  + {col}")
    print("─" * 55)

    # ── Save to data/ folder ───────────────────────────────
    output_path = "data/featured_sales.csv"
    df.to_csv(output_path, index=False)
    print(f"\n  ✓ Featured data saved to: {output_path}")
    print("=" * 55)

    return df

if __name__ == "__main__":
    engineer_features()