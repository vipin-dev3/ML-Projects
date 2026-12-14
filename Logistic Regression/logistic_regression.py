"""
Logistic Regression: Binary Classification, Sigmoid Curves, ROC & Thresholding
==============================================================================
Demonstrates:
1. 1D Sigmoid Intuition (Exam Pass/Fail probability vs. Hours Studied)
2. Loan Default Risk Classification on ./data/loan_classification.csv
3. Stratified train/test split + StandardScaler Pipeline
4. ROC-AUC, PR-AUC, Confusion Matrix, Odds Ratios exp(beta), and Threshold Tuning
5. Outputs metrics to ./outputs/metrics.json and plots to ./outputs/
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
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


def run_1d_sigmoid_demo() -> dict:
    """Part A: 1D Logistic Regression Pass/Fail Sigmoid Curve."""
    hours = np.array([0.5, 1.0, 1.5, 2.0, 2.2, 2.8, 3.0, 3.2, 3.5, 3.8,
                      4.0, 4.2, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 9.0])
    passed = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1])

    X = pd.DataFrame({"Hours_Studied": hours})
    X_tr, X_te, y_tr, y_te = train_test_split(X, passed, test_size=0.3, random_state=42)
    clf = LogisticRegression().fit(X_tr, y_tr)
    acc = float(accuracy_score(y_te, clf.predict(X_te)))

    coef = float(clf.coef_[0][0])
    intercept = float(clf.intercept_[0])
    boundary = float(-intercept / coef) if coef != 0 else 0.0

    # Plot S-curve
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x_grid = np.linspace(0, 10, 250)
    probs = clf.predict_proba(pd.DataFrame({"Hours_Studied": x_grid}))[:, 1]
    ax.scatter(hours[passed == 0], passed[passed == 0], color="#dc2626", s=65, label="Actual: Fail (0)", zorder=4)
    ax.scatter(hours[passed == 1], passed[passed == 1], color="#0f766e", s=65, label="Actual: Pass (1)", zorder=4)
    ax.plot(x_grid, probs, color="#111827", linewidth=2.5, label="Sigmoid P(Pass)")
    ax.axhline(0.5, color="#b45309", linestyle="--", linewidth=1.6, label="Threshold = 0.50")
    ax.axvline(boundary, color="#6b7280", linestyle=":", linewidth=1.5, label=f"Boundary ({boundary:.2f} hrs)")
    ax.set_title("1D Logistic Regression: Sigmoid Probability Curve")
    ax.set_xlabel("Hours Studied")
    ax.set_ylabel("Probability of Passing")
    ax.set_ylim(-0.08, 1.08)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "logistic_sigmoid_curve.png", dpi=160)
    plt.close(fig)

    return {
        "accuracy": round(acc, 4),
        "coef": round(coef, 4),
        "intercept": round(intercept, 4),
        "decision_boundary_hours": round(boundary, 3),
    }


def run_loan_default_classification() -> dict:
    """Part B: Multivariate Loan Default Classification with ROC & Threshold Sweep."""
    df = pd.read_csv(DATA_DIR / "loan_classification.csv")
    feature_cols = [c for c in df.columns if c != "default_risk"]
    target_col = "default_risk"

    X = df[feature_cols]
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc")

    metrics_05 = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "specificity": round(float(tn / max(tn + fp, 1)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
    }

    # Odds Ratios (standardized 1-SD shift)
    clf_step = pipe.named_steps["clf"]
    odds_ratios = []
    for feat, beta in zip(feature_cols, clf_step.coef_[0], strict=True):
        odds_ratios.append(
            {
                "feature": feat,
                "log_odds_beta": round(float(beta), 4),
                "odds_ratio": round(float(np.exp(beta)), 4),
            }
        )
    odds_ratios.sort(key=lambda d: abs(d["log_odds_beta"]), reverse=True)

    # Threshold sweep
    thresholds = [0.25, 0.35, 0.45, 0.50, 0.60, 0.70]
    threshold_sweep = []
    for t in thresholds:
        preds_t = (y_prob >= t).astype(int)
        threshold_sweep.append(
            {
                "threshold": t,
                "precision": round(float(precision_score(y_test, preds_t, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds_t, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, preds_t, zero_division=0)), 4),
            }
        )

    # Chart: ROC Curve + Confusion Matrix
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    ax1.plot(fpr, tpr, color="#b45309", linewidth=2.4, label=f"Logistic Regression (AUC = {roc_auc:.3f})")
    ax1.plot([0, 1], [0, 1], color="#9ca3af", linestyle="--", linewidth=1.4, label="Random Chance (AUC = 0.50)")
    ax1.set_title("ROC Curve — Loan Default Classification")
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Solvent (0)", "Default (1)"])
    disp.plot(ax=ax2, cmap="Greys", colorbar=False)
    ax2.set_title("Confusion Matrix (Threshold = 0.50)")
    ax2.grid(False)

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "logistic_roc_confusion.png", dpi=160)
    plt.close(fig)

    return {
        "dataset": "data/loan_classification.csv",
        "rows": int(len(df)),
        "features": feature_cols,
        "target": target_col,
        "positive_rate": round(float(y.mean()), 4),
        "metrics_at_0_50": metrics_05,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "odds_ratios": odds_ratios,
        "threshold_sweep": threshold_sweep,
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    sigmoid_res = run_1d_sigmoid_demo()
    loan_res = run_loan_default_classification()
    m = loan_res["metrics_at_0_50"]

    metrics = {
        "topic": "Logistic Regression",
        "status": "verified",
        "primary_metric": {
            "label": "ROC-AUC (Loan Default)",
            "value": m["roc_auc"],
            "unit": "score",
        },
        "secondary_metrics": {
            "Test Accuracy": m["accuracy"],
            "F1-Score": m["f1_score"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "5-Fold CV ROC-AUC": m["cv_roc_auc_mean"],
        },
        "sigmoid_1d_demo": sigmoid_res,
        "loan_classification": loan_res,
        "charts": [
            "outputs/logistic_roc_confusion.png",
            "outputs/logistic_sigmoid_curve.png",
        ],
    }

    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 68)
    print("LOGISTIC REGRESSION — VERIFIED RUN SUMMARY")
    print("=" * 68)
    print(f"1D Pass/Fail Sigmoid -> Accuracy: {sigmoid_res['accuracy']*100:.1f}% | Boundary: {sigmoid_res['decision_boundary_hours']} hrs")
    print(f"Loan Default (n={loan_res['rows']}) -> Acc: {m['accuracy']*100:.1f}% | ROC-AUC: {m['roc_auc']} | F1: {m['f1_score']}")
    print(f"Saved metrics -> {OUTPUTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
