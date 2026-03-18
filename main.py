# main.py
# Sales & Demand Forecasting — FutureInterns ML Task 1
# Run this single file to execute the complete pipeline
#
# Usage:
#   python main.py
#
# Pipeline:
#   Step 1 → clean_data.py          (clean raw data)
#   Step 2 → feature_engineering.py (create ML features)
#   Step 3 → train_model.py         (train & evaluate model)
#   Step 4 → visualize.py           (generate all charts)

import time
import sys
import os

def print_banner():
    print("\n" + "=" * 55)
    print("   SALES & DEMAND FORECASTING")
    print("   FutureInterns — Machine Learning Task 1")
    print("=" * 55)
    print("   Dataset  : Store Sales — Time Series")
    print("   Models   : Linear Regression + Random Forest")
    print("   Output   : 4 business-ready charts")
    print("=" * 55 + "\n")

def run_step(step_num, title, func):
    print(f"\n{'─' * 55}")
    print(f"  STEP {step_num}/4 — {title}")
    print(f"{'─' * 55}")
    start = time.time()
    try:
        func()
        elapsed = time.time() - start
        print(f"\n  ✓ Completed in {elapsed:.1f}s")
    except Exception as e:
        print(f"\n  ✗ ERROR in Step {step_num}: {e}")
        print("  Fix the error above and re-run main.py")
        sys.exit(1)

def main():
    print_banner()
    total_start = time.time()

    # ── Step 1: Clean Data ────────────────────────────────
    from clean_data import clean_data
    run_step(1, "Data Cleaning", clean_data)

    # ── Step 2: Feature Engineering ───────────────────────
    from feature_engineering import engineer_features
    run_step(2, "Feature Engineering", engineer_features)

    # ── Step 3: Train Model ───────────────────────────────
    from train_model import train_and_evaluate
    run_step(3, "Model Training & Evaluation", train_and_evaluate)

    # ── Step 4: Visualize ─────────────────────────────────
    from visualize import create_visualizations
    run_step(4, "Creating Visualizations", create_visualizations)

    # ── Done ───────────────────────────────────────────────
    total_time = time.time() - total_start
    print("\n" + "=" * 55)
    print("  PIPELINE COMPLETE!")
    print(f"  Total time : {total_time:.1f}s")
    print("=" * 55)
    print("\n  Your results are ready:")
    print("  📁 data/cleaned_sales.csv       — cleaned dataset")
    print("  📁 data/featured_sales.csv      — engineered features")
    print("  📁 data/predictions.csv         — model predictions")
    print("  📁 models/random_forest_model.pkl — saved model")
    print("  📊 outputs/1_actual_vs_predicted.png")
    print("  📊 outputs/2_monthly_trend.png")
    print("  📊 outputs/3_future_forecast.png")
    print("  📊 outputs/4_feature_importances.png")
    print("\n  Share outputs/ screenshots on LinkedIn")
    print("  and tag Future Interns!")
    print("=" * 55 + "\n")

if __name__ == "__main__":
    main()