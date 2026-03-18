# clean_data.py
# Cleans the Store Sales - Time Series Forecasting dataset
# Input:  data/train.csv
# Output: data/cleaned_sales.csv (saved in the same folder)

import pandas as pd
import numpy as np
import os

def clean_data():
    print("=" * 55)
    print("  Data Cleaning — Store Sales Dataset")
    print("=" * 55)

    # ── Load raw data ──────────────────────────────────────
    print("\n[1/6] Loading raw data...")
    df = pd.read_csv("data/train.csv")
    print(f"      Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ── Step 1: Parse date column ──────────────────────────
    print("\n[2/6] Parsing date column...")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    print(f"      Date range: {df['date'].min().date()} → {df['date'].max().date()}")

    # ── Step 2: Check & report missing values ─────────────
    print("\n[3/6] Checking missing values...")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("      No missing values found — all columns complete ✓")
    else:
        print(f"      Missing values found:\n{missing[missing > 0]}")
        df = df.fillna(method="ffill")
        print("      Filled using forward fill ✓")

    # ── Step 3: Remove duplicates ──────────────────────────
    print("\n[4/6] Checking duplicates...")
    before = len(df)
    df = df.drop_duplicates(subset=["date", "store_nbr", "family"])
    removed = before - len(df)
    print(f"      Duplicates removed: {removed}")

    # ── Step 4: Fix data types ─────────────────────────────
    print("\n[5/6] Fixing data types...")
    df["store_nbr"]    = df["store_nbr"].astype(int)
    df["sales"]        = df["sales"].astype(float)
    df["onpromotion"]  = df["onpromotion"].astype(int)
    df["family"]       = df["family"].astype("category")
    print("      store_nbr → int ✓")
    print("      sales     → float ✓")
    print("      onpromotion → int ✓")
    print("      family    → category ✓")

    # ── Step 5: Handle outliers (IQR per family) ──────────
    print("\n[6/6] Handling outliers...")
    before = len(df)
    Q1 = df["sales"].quantile(0.25)
    Q3 = df["sales"].quantile(0.75)
    IQR = Q3 - Q1
    upper_limit = Q3 + 3 * IQR   # generous cap — sales can spike legitimately
    # Cap rather than remove (preserves time continuity)
    outliers_count = (df["sales"] > upper_limit).sum()
    df["sales"] = df["sales"].clip(upper=upper_limit)
    print(f"      Outliers capped (sales > {upper_limit:.0f}): {outliers_count:,} rows")
    print(f"      Note: zero-sales rows kept ({(df['sales']==0).sum():,}) — valid business data")

    # ── Summary ────────────────────────────────────────────
    print("\n" + "─" * 55)
    print("  CLEANING SUMMARY")
    print("─" * 55)
    print(f"  Rows before : {before:,}")
    print(f"  Rows after  : {len(df):,}")
    print(f"  Columns     : {df.shape[1]}")
    print(f"  Missing vals: {df.isnull().sum().sum()}")
    print(f"  Date range  : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Stores      : {df['store_nbr'].nunique()}")
    print(f"  Categories  : {df['family'].nunique()}")
    print(f"  Sales range : {df['sales'].min():.2f} → {df['sales'].max():.2f}")
    print("─" * 55)

    # ── Save cleaned data to same folder ──────────────────
    output_path = "data/cleaned_sales.csv"
    df.to_csv(output_path, index=False)
    print(f"\n  ✓ Cleaned data saved to: {output_path}")
    print("=" * 55)

    return df

if __name__ == "__main__":
    clean_data()