"""
General ML Foundations: Evaluation Metrics, Validation, Data Leakage & Pipelines
================================================================================
Demonstrates:
1. Stratified vs. Random split distribution shift on ./data/loan_classification.csv
2. Data Leakage Audit: fit-before-split scaling vs. leakage-free Pipeline on ./data/housing_regression.csv
3. Imbalanced Accuracy Trap (DummyClassifier vs. LogisticRegression F1/Recall)
4. Polynomial Bias-Variance Trade-off sweep (degree = 1..8)
5. Mixed-type ColumnTransformer + Pipeline + 5-Fold Cross-Validation
6. Outputs metrics to ./outputs/metrics.json and plots to ./outputs/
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
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_squared_error,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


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


def run_split_and_imbalance_audit() -> dict:
    df = pd.read_csv(DATA_DIR / "loan_classification.csv")
    X = df.drop(columns=["default_risk"])
    y = df["default_risk"]

    pop_rate = float(y.mean())
    _, _, _, y_rand_te = train_test_split(X, y, test_size=0.25, random_state=7, stratify=None)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)

    # Dummy vs Logistic Regression
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]).fit(X_tr, y_tr)

    dummy_pred = dummy.predict(X_te)
    lr_pred = lr.predict(X_te)
    cv_f1 = cross_val_score(lr, X, y, cv=5, scoring="f1")

    return {
        "population_positive_rate": round(pop_rate, 4),
        "random_split_test_rate": round(float(y_rand_te.mean()), 4),
        "stratified_split_test_rate": round(float(y_te.mean()), 4),
        "dummy_accuracy": round(float(accuracy_score(y_te, dummy_pred)), 4),
        "dummy_balanced_acc": round(float(balanced_accuracy_score(y_te, dummy_pred)), 4),
        "logistic_accuracy": round(float(accuracy_score(y_te, lr_pred)), 4),
        "logistic_balanced_acc": round(float(balanced_accuracy_score(y_te, lr_pred)), 4),
        "logistic_f1": round(float(f1_score(y_te, lr_pred, zero_division=0)), 4),
        "logistic_5fold_cv_f1": round(float(cv_f1.mean()), 4),
    }


def run_data_leakage_audit() -> dict:
    df = pd.read_csv(DATA_DIR / "housing_regression.csv")
    X = df.drop(columns=["price_thousands"])
    y = df["price_thousands"]

    # Flawed: fit scaler on FULL dataset before splitting
    X_leaked_all = StandardScaler().fit_transform(X)
    Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(X_leaked_all, y, test_size=0.20, random_state=42)
    leaked_model = Ridge(alpha=1.0).fit(Xl_tr, yl_tr)
    leaked_rmse = float(np.sqrt(mean_squared_error(yl_te, leaked_model.predict(Xl_te))))

    # Proper: split first, then Pipeline fits scaler ONLY on training folds
    Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(X, y, test_size=0.20, random_state=42)
    proper_pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]).fit(Xp_tr, yp_tr)
    proper_rmse = float(np.sqrt(mean_squared_error(yp_te, proper_pipe.predict(Xp_te))))

    return {
        "leaked_test_rmse_k": round(leaked_rmse, 4),
        "proper_test_rmse_k": round(proper_rmse, 4),
    }


def run_bias_variance_sweep() -> list:
    rng = np.random.default_rng(42)
    x = np.linspace(-3, 3, 90)
    y_true = 0.5 * x**2 + 1.2 * x - 0.8
    y = y_true + rng.normal(0, 1.1, size=len(x))
    X = x.reshape(-1, 1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42)

    sweep = []
    for deg in range(1, 9):
        pipe = Pipeline([
            ("poly", PolynomialFeatures(degree=deg, include_bias=False)),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=1e-4)),
        ]).fit(X_tr, y_tr)
        tr_rmse = float(np.sqrt(mean_squared_error(y_tr, pipe.predict(X_tr))))
        te_rmse = float(np.sqrt(mean_squared_error(y_te, pipe.predict(X_te))))
        sweep.append({"degree": deg, "train_rmse": round(tr_rmse, 4), "test_rmse": round(te_rmse, 4)})
    return sweep


def run_mixed_pipeline_demo() -> dict:
    """Demonstrates ColumnTransformer + SimpleImputer + OneHotEncoder + StandardScaler."""
    rng = np.random.default_rng(42)
    n = 160
    df_mixed = pd.DataFrame(
        {
            "age": np.where(rng.random(n) < 0.08, np.nan, rng.integers(20, 65, n)),
            "income_k": rng.normal(68, 22, n).round(1),
            "city": rng.choice(["Austin", "Boston", "Seattle"], n),
        }
    )
    y = ((df_mixed["income_k"] > 66) & (df_mixed["city"] != "Austin")).astype(int)

    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", num_pipe, ["age", "income_k"]), ("cat", cat_pipe, ["city"])])
    full_pipe = Pipeline([("prep", pre), ("clf", LogisticRegression(max_iter=1000))])

    cv_acc = cross_val_score(full_pipe, df_mixed, y, cv=5, scoring="accuracy")
    return {"mixed_pipeline_5fold_acc": round(float(cv_acc.mean()), 4)}


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    split_res = run_split_and_imbalance_audit()
    leak_res = run_data_leakage_audit()
    bv_sweep = run_bias_variance_sweep()
    mixed_res = run_mixed_pipeline_demo()

    # Chart: Bias-Variance U-Curve + Dummy vs Logistic Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    degs = [d["degree"] for d in bv_sweep]
    ax1.plot(degs, [d["train_rmse"] for d in bv_sweep], marker="o", linewidth=2.2, color="#0f766e", label="Train RMSE")
    ax1.plot(degs, [d["test_rmse"] for d in bv_sweep], marker="s", linewidth=2.2, color="#b45309", label="Test RMSE")
    ax1.set_xticks(degs)
    ax1.set_title("Bias-Variance Trade-Off (Polynomial Degree Sweep)")
    ax1.set_xlabel("Polynomial Degree")
    ax1.set_ylabel("RMSE")
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb")

    labels = ["Dummy\nAccuracy", "Dummy\nBalanced Acc", "Logistic\nAccuracy", "Logistic\nBalanced Acc"]
    vals = [
        split_res["dummy_accuracy"] * 100,
        split_res["dummy_balanced_acc"] * 100,
        split_res["logistic_accuracy"] * 100,
        split_res["logistic_balanced_acc"] * 100,
    ]
    bars = ax2.bar(labels, vals, color=["#9ca3af", "#dc2626", "#1f2937", "#0f766e"], width=0.52)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Majority-Class Trap: Accuracy vs. Balanced Accuracy")
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", fontweight="bold", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "validation_diagnostics.png", dpi=160)
    plt.close(fig)

    best_deg = min(bv_sweep, key=lambda d: d["test_rmse"])
    metrics = {
        "topic": "General",
        "status": "verified",
        "primary_metric": {
            "label": "5-Fold CV F1 (Leakage-Free)",
            "value": split_res["logistic_5fold_cv_f1"],
            "unit": "score",
        },
        "secondary_metrics": {
            "Optimal Poly Degree": best_deg["degree"],
            "Best Test RMSE": best_deg["test_rmse"],
            "Mixed Pipeline CV Acc": mixed_res["mixed_pipeline_5fold_acc"],
            "Dummy Balanced Acc": split_res["dummy_balanced_acc"],
        },
        "datasets": ["data/housing_regression.csv", "data/loan_classification.csv"],
        "split_and_imbalance": split_res,
        "leakage_audit": leak_res,
        "bias_variance_sweep": bv_sweep,
        "mixed_pipeline": mixed_res,
        "charts": ["outputs/validation_diagnostics.png"],
    }

    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 68)
    print("GENERAL ML VALIDATION & PIPELINES — VERIFIED RUN SUMMARY")
    print("=" * 68)
    print(f"Dummy Trap  -> Acc: {split_res['dummy_accuracy']*100:.1f}% | Balanced Acc: {split_res['dummy_balanced_acc']*100:.1f}%")
    print(f"Logistic CV -> 5-Fold F1: {split_res['logistic_5fold_cv_f1']} | Mixed Pipeline Acc: {mixed_res['mixed_pipeline_5fold_acc']}")
    print(f"Optimal Poly Degree: {best_deg['degree']} (Test RMSE: {best_deg['test_rmse']})")
    print(f"Saved metrics -> {OUTPUTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
