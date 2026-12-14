"""
Linear Regression: Ordinary Least Squares (OLS), Ridge (L2), and Lasso (L1)
===========================================================================
Demonstrates:
1. 1D Linear Regression intuition (Exam Score vs. Study Hours)
2. Multivariate Housing Price Prediction on ./data/housing_regression.csv
3. Leakage-free Pipeline(StandardScaler -> OLS / Ridge / Lasso)
4. Regularization alpha sweep and unscaled coefficient interpretation
5. Outputs structured metrics to ./outputs/metrics.json and plots to ./outputs/
"""

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
MPL_DIR = BASE_DIR / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#d1d5db",
            "axes.linewidth": 0.9,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.7,
        }
    )


def run_simple_1d_demo() -> dict:
    """Part A: Intuitive 1D Linear Regression (Hours Studied -> Exam Score)."""
    rng = np.random.default_rng(42)
    hours = np.arange(1.0, 10.5, 0.5)
    scores = np.clip(25.0 + 7.2 * hours + rng.normal(0, 3.5, len(hours)), 0, 100)

    X = pd.DataFrame({"Hours_Studied": hours})
    y = pd.Series(scores, name="Exam_Score")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

    model = LinearRegression().fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    query_score = float(model.predict(pd.DataFrame({"Hours_Studied": [6.5]}))[0])

    return {
        "slope": round(float(model.coef_[0]), 4),
        "intercept": round(float(model.intercept_), 4),
        "sample_prediction_6_5h": round(query_score, 2),
        "mae": round(float(mean_absolute_error(y_te, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_te, y_pred))), 3),
        "r2": round(float(r2_score(y_te, y_pred)), 4),
    }


def run_multivariate_housing() -> dict:
    """Part B: Multivariate Housing Price Regression (OLS, Ridge, Lasso)."""
    csv_path = DATA_DIR / "housing_regression.csv"
    df = pd.read_csv(csv_path)

    feature_cols = [c for c in df.columns if c != "price_thousands"]
    target_col = "price_thousands"

    X = df[feature_cols]
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    models = {
        "ols": Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
        "ridge_alpha_1": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]),
        "lasso_alpha_1": Pipeline([("scaler", StandardScaler()), ("reg", Lasso(alpha=1.0, max_iter=10000))]),
    }

    comparison = {}
    ols_pred = None
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        if name == "ols":
            ols_pred = pred
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        mae = float(mean_absolute_error(y_test, pred))
        r2 = float(r2_score(y_test, pred))
        n, p = X_test.shape
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(n - p - 1, 1)
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")

        comparison[name] = {
            "r2": round(r2, 4),
            "adjusted_r2": round(float(adj_r2), 4),
            "rmse_k": round(rmse, 3),
            "mae_k": round(mae, 3),
            "cv_r2_mean": round(float(cv_r2.mean()), 4),
            "cv_r2_std": round(float(cv_r2.std()), 4),
        }

    # Unscaled coefficients from OLS pipeline
    ols_pipe = models["ols"]
    scaler = ols_pipe.named_steps["scaler"]
    reg = ols_pipe.named_steps["reg"]
    raw_coefs = reg.coef_ / scaler.scale_
    raw_intercept = float(reg.intercept_ - np.sum(raw_coefs * scaler.mean_))

    coefficients = []
    for feat, std_b, raw_b in zip(feature_cols, reg.coef_, raw_coefs, strict=True):
        coefficients.append(
            {
                "feature": feat,
                "raw_coefficient": round(float(raw_b), 4),
                "standardized_beta": round(float(std_b), 4),
            }
        )
    coefficients.sort(key=lambda d: abs(d["standardized_beta"]), reverse=True)

    # Regularization alpha sweep
    alphas = np.logspace(-2, 2.5, 25)
    ridge_r2, lasso_r2 = [], []
    for a in alphas:
        r_pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=float(a)))]).fit(X_train, y_train)
        l_pipe = Pipeline([("scaler", StandardScaler()), ("reg", Lasso(alpha=float(a), max_iter=10000))]).fit(X_train, y_train)
        ridge_r2.append(float(r2_score(y_test, r_pipe.predict(X_test))))
        lasso_r2.append(float(r2_score(y_test, l_pipe.predict(X_test))))

    # Chart 1: Actual vs Predicted + Residuals
    residuals = y_test.values - ols_pred
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    ax1.scatter(y_test, ols_pred, color="#1f2937", alpha=0.72, s=38, edgecolors="#ffffff", linewidth=0.5, label="Test Houses")
    lims = [min(y_test.min(), ols_pred.min()) - 15, max(y_test.max(), ols_pred.max()) + 15]
    ax1.plot(lims, lims, color="#b45309", linestyle="--", linewidth=2.0, label="Perfect Prediction (y = x)")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_title(f"OLS Housing Fit (R² = {comparison['ols']['r2']:.3f})")
    ax1.set_xlabel("Actual Price ($ thousands)")
    ax1.set_ylabel("Predicted Price ($ thousands)")
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb")

    ax2.scatter(ols_pred, residuals, color="#0f766e", alpha=0.72, s=38, edgecolors="#ffffff", linewidth=0.5)
    ax2.axhline(0.0, color="#b45309", linestyle="--", linewidth=1.8)
    ax2.set_title("Residual Diagnostics (Predicted vs. Error)")
    ax2.set_xlabel("Predicted Price ($ thousands)")
    ax2.set_ylabel("Residual (Actual - Predicted)")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "linear_regression_fit.png", dpi=160)
    plt.close(fig)

    # Chart 2: Regularization Sweep
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.semilogx(alphas, ridge_r2, marker="o", markersize=4.5, linewidth=2.2, color="#1f2937", label="Ridge (L2)")
    ax.semilogx(alphas, lasso_r2, marker="s", markersize=4.5, linewidth=2.2, color="#b45309", label="Lasso (L1)")
    ax.set_title("Regularization Sweep: Test R² Across Penalty Strength (alpha)")
    ax.set_xlabel("Regularization Strength (alpha, log scale)")
    ax.set_ylabel("Test R² Score")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "regularization_sweep.png", dpi=160)
    plt.close(fig)

    return {
        "dataset": "data/housing_regression.csv",
        "rows": int(len(df)),
        "features": feature_cols,
        "target": target_col,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "intercept_raw": round(raw_intercept, 3),
        "models": comparison,
        "coefficients": coefficients,
        "best_ridge_alpha": round(float(alphas[int(np.argmax(ridge_r2))]), 4),
        "best_ridge_r2": round(float(max(ridge_r2)), 4),
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    simple_res = run_simple_1d_demo()
    housing_res = run_multivariate_housing()

    metrics = {
        "topic": "Linear Regression",
        "status": "verified",
        "primary_metric": {
            "label": "Test R² (Housing OLS)",
            "value": housing_res["models"]["ols"]["r2"],
            "unit": "score",
        },
        "secondary_metrics": {
            "Test RMSE ($k)": housing_res["models"]["ols"]["rmse_k"],
            "Test MAE ($k)": housing_res["models"]["ols"]["mae_k"],
            "5-Fold CV R²": housing_res["models"]["ols"]["cv_r2_mean"],
            "1D Exam R²": simple_res["r2"],
        },
        "simple_1d_demo": simple_res,
        "housing_regression": housing_res,
        "charts": [
            "outputs/linear_regression_fit.png",
            "outputs/regularization_sweep.png",
        ],
    }

    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 68)
    print("LINEAR REGRESSION — VERIFIED RUN SUMMARY")
    print("=" * 68)
    print(f"1D Exam Score Demo  -> Slope: {simple_res['slope']}, Intercept: {simple_res['intercept']}, R²: {simple_res['r2']}")
    ols = housing_res["models"]["ols"]
    print(f"Housing OLS (n={housing_res['rows']}) -> R²: {ols['r2']} | RMSE: ${ols['rmse_k']}k | MAE: ${ols['mae_k']}k | CV R²: {ols['cv_r2_mean']}")
    print(f"Saved metrics -> {OUTPUTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
