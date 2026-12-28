"""
CodeAlpha Data Science Internship - Task 4: Sales Prediction using Python
=======================================================================
Forecasts product sales from multi-channel advertising spend (TV, Radio,
Newspaper), quantifies channel impact & synergy, compares regression models,
and simulates budget reallocation for actionable marketing decisions.

Outputs saved to ./outputs/:
  - 01_advertising_eda.png
  - 02_correlation_heatmap.png
  - 03_model_comparison.png
  - 04_actual_vs_predicted_and_residuals.png
  - 05_channel_impact_and_budget_scenario.png
  - metrics.json
  - best_sales_model.pkl
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "advertising.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 140


def load_and_clean_data() -> tuple[pd.DataFrame, dict]:
    """Load and standardize the Advertising dataset."""
    df = pd.read_csv(DATA_PATH)
    # Drop unnamed CSV index column if present
    unnamed_cols = [c for c in df.columns if c.lower().startswith("unnamed")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    df = df.rename(
        columns={
            "TV": "TV",
            "radio": "Radio",
            "newspaper": "Newspaper",
            "sales": "Sales",
        }
    )
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Feature engineering
    df["Total_Spend"] = df["TV"] + df["Radio"] + df["Newspaper"]
    df["TV_Radio_Synergy"] = df["TV"] * df["Radio"]

    print("=" * 70)
    print("TASK 4: SALES PREDICTION - DATA CLEANING & EXPLORATION")
    print("=" * 70)
    print(f"Dataset shape         : {df.shape}")
    print(f"Missing values        : {missing}")
    print(f"Duplicate rows        : {duplicates}")
    print("\nDescriptive Statistics (Spend in $k, Sales in k units):")
    print(df[["TV", "Radio", "Newspaper", "Total_Spend", "Sales"]].describe().round(2).to_string())

    stats = {
        "rows": int(len(df)),
        "missing_values": missing,
        "duplicates": duplicates,
        "mean_sales": round(float(df["Sales"].mean()), 2),
        "std_sales": round(float(df["Sales"].std()), 2),
        "mean_spend": {
            "TV": round(float(df["TV"].mean()), 2),
            "Radio": round(float(df["Radio"].mean()), 2),
            "Newspaper": round(float(df["Newspaper"].mean()), 2),
        },
        "correlations_with_sales": {
            col: round(float(df[col].corr(df["Sales"])), 4)
            for col in ["TV", "Radio", "Newspaper", "Total_Spend", "TV_Radio_Synergy"]
        },
    }
    return df, stats


def perform_eda(df: pd.DataFrame) -> None:
    """Save exploratory scatter/regression and correlation visuals."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    channels = [("TV", "#1d3557"), ("Radio", "#2a9d8f"), ("Newspaper", "#e76f51")]

    for idx, (col, color) in enumerate(channels):
        sns.histplot(df[col], kde=True, bins=20, color=color, ax=axes[0, idx])
        axes[0, idx].set_title(f"{col} Ad Spend Distribution ($k)", fontweight="bold")
        axes[0, idx].set_xlabel(f"{col} Spend ($k)")

        sns.regplot(
            data=df,
            x=col,
            y="Sales",
            scatter_kws={"alpha": 0.6, "s": 36, "color": color},
            line_kws={"color": "#222222", "linewidth": 2},
            ax=axes[1, idx],
        )
        r_val = df[col].corr(df["Sales"])
        axes[1, idx].set_title(f"{col} Spend vs Sales (r = {r_val:.2f})", fontweight="bold")
        axes[1, idx].set_xlabel(f"{col} Spend ($k)")
        axes[1, idx].set_ylabel("Sales (k units)")

    fig.suptitle("Advertising Spend & Sales - Exploratory Analysis", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_advertising_eda.png", bbox_inches="tight")
    plt.close(fig)

    # Correlation heatmap
    corr_cols = ["TV", "Radio", "Newspaper", "Total_Spend", "TV_Radio_Synergy", "Sales"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        df[corr_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("Feature & Channel Synergy Correlation Heatmap", fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(df: pd.DataFrame) -> dict:
    """Compare regression models and run channel impact & budget simulations."""
    base_features = ["TV", "Radio", "Newspaper"]
    X = df[base_features].copy()
    y = df["Sales"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models: dict[str, Pipeline] = {
        "Linear Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "Ridge Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE))]
        ),
        "Polynomial (Deg 2)": Pipeline(
            [
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300, max_depth=8, random_state=RANDOM_STATE
                    ),
                )
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=3,
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        ),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    fitted_models: dict[str, Pipeline] = {}

    print("\n" + "=" * 70)
    print("MODEL TRAINING & EVALUATION (80/20 Split + 5-Fold CV)")
    print("=" * 70)
    for name, pipe in models.items():
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=kf, scoring="r2")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        r2 = r2_score(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = mean_absolute_error(y_test, preds)

        fitted_models[name] = pipe
        results.append(
            {
                "model": name,
                "cv_r2_mean": round(float(cv_r2.mean()), 4),
                "cv_r2_std": round(float(cv_r2.std()), 4),
                "test_r2": round(float(r2), 4),
                "test_rmse": round(rmse, 4),
                "test_mae": round(float(mae), 4),
            }
        )
        print(
            f"{name:20s} | CV R2: {cv_r2.mean():.4f} (+/- {cv_r2.std():.4f}) "
            f"| Test R2: {r2:.4f} | RMSE: {rmse:.3f} | MAE: {mae:.3f}"
        )

    results_df = pd.DataFrame(results).sort_values(by="test_r2", ascending=False).reset_index(drop=True)
    best_name = results_df.iloc[0]["model"]
    best_pipe = fitted_models[best_name]
    y_pred_best = best_pipe.predict(X_test)

    # Interpretable linear regression on raw units (for exact marginal ROI per $10k)
    raw_ols = LinearRegression().fit(X_train, y_train)
    ols_coefs = {col: round(float(coef), 4) for col, coef in zip(base_features, raw_ols.coef_)}
    ols_intercept = round(float(raw_ols.intercept_), 4)

    # Also test feature selection: dropping Newspaper
    no_news_cv = cross_val_score(
        LinearRegression(), X_train[["TV", "Radio"]], y_train, cv=kf, scoring="r2"
    )
    print("\n" + "-" * 70)
    print(f"Best Model Selected: {best_name} (Test R2 = {results_df.iloc[0]['test_r2']:.4f})")
    print(f"Linear Model Marginal Gain per +$1k spend: {ols_coefs}")
    print(f"Linear Model (TV + Radio only) 5-Fold CV R2: {no_news_cv.mean():.4f}")
    print("-" * 70)

    # Save best model artifact
    with open(OUTPUT_DIR / "best_sales_model.pkl", "wb") as f:
        pickle.dump(
            {
                "model_name": best_name,
                "pipeline": best_pipe,
                "features": base_features,
                "ols_raw": raw_ols,
            },
            f,
        )

    # 3. Model comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(results_df))
    width = 0.36
    b1 = axes[0].bar(x - width / 2, results_df["cv_r2_mean"], width, label="5-Fold CV R²", color="#2a9d8f")
    b2 = axes[0].bar(x + width / 2, results_df["test_r2"], width, label="Test R²", color="#264653")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(results_df["model"], rotation=18, ha="right")
    axes[0].set_ylim(0.8, 1.03)
    axes[0].set_ylabel("R² Score")
    axes[0].set_title("Model R² Comparison", fontweight="bold")
    axes[0].legend(loc="lower left")
    axes[0].bar_label(b1, fmt="%.3f", padding=2, fontsize=7.5)
    axes[0].bar_label(b2, fmt="%.3f", padding=2, fontsize=7.5)

    b3 = axes[1].bar(x - width / 2, results_df["test_rmse"], width, label="RMSE (k units)", color="#e76f51")
    b4 = axes[1].bar(x + width / 2, results_df["test_mae"], width, label="MAE (k units)", color="#f4a261")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(results_df["model"], rotation=18, ha="right")
    axes[1].set_ylabel("Prediction Error (k units)")
    axes[1].set_title("Test Error Comparison (Lower is Better)", fontweight="bold")
    axes[1].legend()
    axes[1].bar_label(b3, fmt="%.2f", padding=2, fontsize=8)
    axes[1].bar_label(b4, fmt="%.2f", padding=2, fontsize=8)

    fig.suptitle("Sales Prediction - Model Performance Benchmark", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Actual vs Predicted + Residuals
    residuals = y_test - y_pred_best
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test, y_pred_best, alpha=0.8, color="#264653", edgecolor="white", s=60)
    min_v = min(float(y_test.min()), float(y_pred_best.min()))
    max_v = max(float(y_test.max()), float(y_pred_best.max()))
    axes[0].plot([min_v, max_v], [min_v, max_v], "--", color="#e63946", linewidth=2, label="Ideal Fit")
    axes[0].set_title(f"Actual vs Predicted Sales ({best_name})", fontweight="bold")
    axes[0].set_xlabel("Actual Sales (k units)")
    axes[0].set_ylabel("Predicted Sales (k units)")
    axes[0].legend()

    axes[1].scatter(y_pred_best, residuals, alpha=0.8, color="#2a9d8f", edgecolor="white", s=60)
    axes[1].axhline(0, color="#e63946", linestyle="--", linewidth=2)
    axes[1].set_title("Residuals vs Predicted Sales", fontweight="bold")
    axes[1].set_xlabel("Predicted Sales (k units)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_actual_vs_predicted_and_residuals.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Channel impact (per +$10k spend) & Budget Reallocation Scenario ($200k fixed budget)
    marginal_per_10k = {k: round(v * 10.0, 3) for k, v in ols_coefs.items()}
    # Keep every scenario within historical channel bounds (TV: 0.7-296.4, Radio: 0-49.6, Newspaper: 0.3-114)
    scenarios = pd.DataFrame(
        [
            {"Scenario": "Print-Heavy\n(120/30/50)", "TV": 120.0, "Radio": 30.0, "Newspaper": 50.0},
            {"Scenario": "Average Historical\n(147/23/30)", "TV": 147.0, "Radio": 23.0, "Newspaper": 30.0},
            {"Scenario": "TV-Heavy No Print\n(170/30/0)", "TV": 170.0, "Radio": 30.0, "Newspaper": 0.0},
            {"Scenario": "Synergy Balanced\n(152/48/0)", "TV": 152.0, "Radio": 48.0, "Newspaper": 0.0},
        ]
    )
    scenarios["Predicted_Sales"] = best_pipe.predict(scenarios[base_features]).round(2)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    bars_roi = axes[0].bar(
        list(marginal_per_10k.keys()),
        list(marginal_per_10k.values()),
        color=["#1d3557", "#2a9d8f", "#e76f51"],
    )
    axes[0].set_title("Marginal Sales Lift per +$10k Ad Spend (OLS)", fontweight="bold")
    axes[0].set_ylabel("Additional Sales (k units)")
    axes[0].set_ylim(0, max(marginal_per_10k.values()) * 1.2)
    axes[0].axhline(0, color="#333333", linewidth=0.9)
    axes[0].bar_label(bars_roi, fmt="%.2f", padding=3, fontsize=9)

    bars_scen = axes[1].bar(
        scenarios["Scenario"],
        scenarios["Predicted_Sales"],
        color=["#6c757d", "#457b9d", "#2a9d8f", "#1d3557"],
    )
    axes[1].set_title(f"Fixed $200k Budget Scenarios ({best_name})", fontweight="bold")
    axes[1].set_ylabel("Projected Sales (k units)")
    axes[1].bar_label(bars_scen, fmt="%.2f", padding=3, fontsize=9)
    axes[1].set_ylim(0, float(scenarios["Predicted_Sales"].max()) * 1.18)

    fig.suptitle("Business Marketing Insights & Budget Optimization", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_channel_impact_and_budget_scenario.png", bbox_inches="tight")
    plt.close(fig)

    print("\nFixed $200k Budget Scenario Simulation:")
    for _, row in scenarios.iterrows():
        label = row["Scenario"].replace("\n", " ")
        print(f"  {label:32s} -> Projected Sales: {row['Predicted_Sales']:.2f} k units")

    return {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "best_model": best_name,
        "models": results_df.to_dict(orient="records"),
        "ols_intercept": ols_intercept,
        "ols_coef_per_1k_spend": ols_coefs,
        "ols_lift_per_10k_spend": marginal_per_10k,
        "ols_tv_radio_only_cv_r2": round(float(no_news_cv.mean()), 4),
        "budget_scenarios": [
            {
                "scenario": r["Scenario"].replace("\n", " "),
                "TV": float(r["TV"]),
                "Radio": float(r["Radio"]),
                "Newspaper": float(r["Newspaper"]),
                "predicted_sales": float(r["Predicted_Sales"]),
            }
            for _, r in scenarios.iterrows()
        ],
    }


def main() -> None:
    df, clean_stats = load_and_clean_data()
    perform_eda(df)
    eval_stats = train_and_evaluate(df)

    summary = {"dataset": clean_stats, "evaluation": eval_stats}
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll outputs saved successfully to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
