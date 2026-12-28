# Task 4: Sales Prediction using Python

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Forecasting-orange) ![Task](https://img.shields.io/badge/CodeAlpha-Task%204-success)

Predictive analytics and marketing optimization project for the **CodeAlpha Data Science Internship** that forecasts product sales from advertising budgets (`TV`, `Radio`, `Newspaper`), quantifies channel synergy, and simulates in-domain budget reallocations.

## Project Structure

```text
CodeAlpha_SalesPrediction/
├── data/
│   └── advertising.csv                         # Classic ISLR Advertising dataset (200 markets)
├── outputs/
│   ├── 01_advertising_eda.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_model_comparison.png
│   ├── 04_actual_vs_predicted_and_residuals.png
│   ├── 05_channel_impact_and_budget_scenario.png
│   ├── best_sales_model.pkl                    # Serialized best Scikit-learn pipeline
│   └── metrics.json                            # Verified evaluation metrics
├── sales_prediction.ipynb                      # Interactive Jupyter notebook
├── sales_prediction.py                         # End-to-end reproducible pipeline
├── requirements.txt
└── README.md
```

## Dataset Summary

- **Records:** 200 markets (`0` missing values, `0` duplicates; dropped leading `Unnamed: 0` index column)
- **Spend units:** `$k` (thousands of dollars); **Sales units:** `k` units
- **Averages:** TV `$147.04k`, Radio `$23.26k`, Newspaper `$30.55k`, Total `$200.86k`, Sales `14.02k` units
- **Correlations with `Sales`:**
  - `TV_Radio_Synergy` (`TV × Radio`): **`0.9639`**
  - `Total_Spend`: **`0.8677`**
  - `TV`: **`0.7822`**
  - `Radio`: **`0.5762`**
  - `Newspaper`: **`0.2283`**

## Model Benchmark (80/20 Split + 5-Fold CV)

| Model | 5-Fold CV R² | CV Std | Test R² | Test RMSE (k units) | Test MAE (k units) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Polynomial Regression (Degree 2)** | **0.9778** | ±0.0170 | **0.9869** | **0.6426** | **0.5262** |
| Gradient Boosting | 0.9686 | ±0.0120 | 0.9833 | 0.7259 | 0.6084 |
| Random Forest | 0.9658 | ±0.0132 | 0.9824 | 0.7455 | 0.6219 |
| Linear Regression | 0.8703 | ±0.0718 | 0.8994 | 1.7816 | 1.4608 |
| Ridge Regression (`alpha=1.0`) | 0.8705 | ±0.0703 | 0.8988 | 1.7872 | 1.4643 |

## Marketing Impact & Budget Optimization

### Marginal Sales Lift per `+$10k` Spend (OLS Baseline)
- **Radio:** **`+1.892 k units`**
- **TV:** **`+0.447 k units`**
- **Newspaper:** **`+0.028 k units`** (negligible — dropping Newspaper slightly *improves* OLS 5-fold CV R² from `0.8703` to `0.8736`)

### Fixed `$200k` Budget Scenarios (Polynomial Deg 2 — strictly within historical spend bounds)

| Allocation Scenario (`TV / Radio / Newspaper`, `$k`) | Projected Sales (`k` units) | Lift vs Historical Avg |
| --- | ---: | ---: |
| Print-Heavy (`120 / 30 / 50`) | 14.69 | +0.2% |
| Average Historical (`147 / 23 / 30`) | 14.66 | Baseline |
| TV-Heavy No Print (`170 / 30 / 0`) | 17.04 | +16.2% |
| **Synergy Balanced (`152 / 48 / 0`)** | **19.67** | **+34.2%** |

### Actionable Business Recommendations
1. **Reallocate Newspaper spend into Radio + TV:** Newspaper delivers minimal independent lift (`+0.028k` per `$10k`), while Radio shows strong marginal returns.
2. **Exploit TV × Radio synergy:** The interaction term correlates `0.9639` with Sales — running coordinated TV + Radio campaigns dramatically outperforms siloed or print-heavy allocations.
3. **Stay disciplined on channel saturation:** Keep forecasts constrained inside observed historical budgets (`Radio ≤ $49.6k`, `TV ≤ $296.4k`) and validate incremental increases with hold-out geo tests.

## Visual Results

| Advertising EDA | Actual vs Predicted | Channel Impact & Budget Scenarios |
| --- | --- | --- |
| ![EDA](outputs/01_advertising_eda.png) | ![Diagnostics](outputs/04_actual_vs_predicted_and_residuals.png) | ![Budget Scenarios](outputs/05_channel_impact_and_budget_scenario.png) |

## How to Run

```bash
pip install -r requirements.txt
python sales_prediction.py
```

Or open `sales_prediction.ipynb` in Jupyter Notebook / JupyterLab / Google Colab and run all cells.
