# Sales & Demand Forecasting
### FutureInterns — Machine Learning Task 1

---

## Project Overview

This project builds a **Sales Forecasting System** using historical store sales data.
The model predicts future sales across 54 stores and 33 product categories using
Machine Learning — helping businesses plan inventory, manage cash flow, and avoid
overstocking or losses.

---

## Dataset

**Store Sales — Time Series Forecasting**
- Source: [Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
- Records: 3,000,888 rows
- Period: January 2013 — August 2017
- Stores: 54 stores
- Product Categories: 33 families

---

## Project Structure

```
sales_forecasting_task1/
│
├── main.py                    ← Run this to execute full pipeline
├── clean_data.py              ← Step 1: Clean raw data
├── feature_engineering.py     ← Step 2: Create ML features
├── train_model.py             ← Step 3: Train & evaluate models
├── visualize.py               ← Step 4: Generate charts
│
├── data/
│   ├── train.csv              ← Raw dataset
│   ├── cleaned_sales.csv      ← Cleaned data
│   ├── featured_sales.csv     ← Engineered features
│   ├── predictions.csv        ← Model predictions
│   └── feature_importances.csv
│
├── models/
│   ├── random_forest_model.pkl
│   └── linear_regression_model.pkl
│
└── outputs/
    ├── 1_actual_vs_predicted.png
    ├── 2_monthly_trend.png
    ├── 3_future_forecast.png
    └── 4_feature_importances.png
```

---

## How to Run

**1. Install dependencies**
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

**2. Run the full pipeline**
```bash
python main.py
```

That's it! All outputs are generated automatically.

---

## What Each Script Does

| Script | Description |
|---|---|
| `clean_data.py` | Parses dates, fixes data types, caps outliers using IQR method |
| `feature_engineering.py` | Creates 20 features — time, lag, rolling averages, seasonality |
| `train_model.py` | Trains Linear Regression + Random Forest, prints metrics table |
| `visualize.py` | Saves 4 business-ready charts to `outputs/` folder |

---

## Features Created

| Feature | Description |
|---|---|
| year, month, quarter | Time-based breakdown |
| day_of_week, week_of_year | Weekly patterns |
| is_weekend | Weekend sales flag |
| is_holiday_season | Nov/Dec peak season flag |
| is_summer | Jun–Aug flag |
| sales_lag_7 / 14 / 30 | Sales from 1 week / 2 weeks / 1 month ago |
| rolling_mean_7 / 30 | 7-day and 30-day moving average |
| rolling_std_7 | 7-day sales volatility |
| family_encoded | Product category as number |

---

## Model Results

| Model | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| Linear Regression | 19.95 | 41.44 | 63.7% | 0.978 |
| **Random Forest** | **16.67** | **38.22** | **40.5%** | **0.981** |

**Random Forest** is the best model with **R² = 0.981** — meaning it explains
98.1% of all sales variation.

---

## Visualizations

| Chart | What it shows |
|---|---|
| `1_actual_vs_predicted.png` | How closely the model tracks real sales |
| `2_monthly_trend.png` | Sales growth trend from 2013 to 2017 |
| `3_future_forecast.png` | Predicted sales for the next 90 days |
| `4_feature_importances.png` | Which factors influence sales the most |

---

## Business Insights

- The model forecasts daily sales with an average error of only **±16.67 units**
- **Holiday seasons (Nov–Dec)** consistently show the highest sales peaks
- **Lag features** (past sales) are the strongest predictors of future sales
- The **90-day forecast** helps store managers plan staffing and stock in advance
- Stores can use this model to **avoid overstocking** by up to 20–30%

---

## Tools & Libraries

- **Python 3.x**
- **pandas** — data manipulation
- **NumPy** — numerical operations
- **scikit-learn** — ML models and evaluation
- **Matplotlib** — data visualization
- **VS Code** — development environment

---

## Author

Developed as part of **FutureInterns Machine Learning Internship — Task 1**

Connect on LinkedIn and tag **[Future Interns](https://www.linkedin.com/company/future-interns/)**
when sharing your project!