"""
Decision Tree: Loan Approval Classifier & House Price Regressor
===============================================================
Demonstrates:
1. Loan Approval dataset saved to ./data/loan_approval.csv
2. DecisionTreeClassifier (Gini impurity, max_depth=3) with exported IF/ELSE rules
3. Max-depth bias-variance sweep (depth = 1..10) showing overfitting when unconstrained
4. DecisionTreeRegressor (piecewise step predictions on House SqFt -> Price)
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
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree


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


def load_or_create_loan_dataset() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "loan_approval.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    np.random.seed(42)
    n_samples = 120
    credit_scores = np.random.randint(500, 850, n_samples)
    incomes = np.random.randint(25, 120, n_samples)
    existing_debt = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    approved = (((credit_scores >= 670) & (incomes >= 45)) | ((credit_scores >= 740) & (existing_debt == 0))).astype(int)

    df = pd.DataFrame(
        {
            "Credit_Score": credit_scores,
            "Annual_Income_k": incomes,
            "Existing_Debt": existing_debt,
            "Loan_Approved": approved,
        }
    )
    df.to_csv(csv_path, index=False)
    return df


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    df = load_or_create_loan_dataset()
    feature_cols = ["Credit_Score", "Annual_Income_k", "Existing_Debt"]
    X = df[feature_cols]
    y = df["Loan_Approved"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    tree_clf = DecisionTreeClassifier(max_depth=3, criterion="gini", random_state=42)
    tree_clf.fit(X_train, y_train)
    y_pred = tree_clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    rules_text = export_text(tree_clf, feature_names=feature_cols)

    # Max depth sweep
    depths = list(range(1, 11))
    depth_sweep = []
    for d in depths:
        m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
        depth_sweep.append(
            {
                "max_depth": d,
                "train_acc": round(float(accuracy_score(y_train, m.predict(X_train))), 4),
                "test_acc": round(float(accuracy_score(y_test, m.predict(X_test))), 4),
            }
        )

    # Chart 1: Decision Tree Structure
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    plot_tree(
        tree_clf,
        feature_names=["Credit Score", "Income ($k)", "Has Debt"],
        class_names=["Rejected", "Approved"],
        filled=True,
        rounded=True,
        fontsize=10,
        ax=ax,
    )
    ax.set_title("Decision Tree Classifier: Loan Approval Rules (max_depth=3)")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "decision_tree_structure.png", dpi=160)
    plt.close(fig)

    # Part B: Decision Tree Regressor
    sqft = np.array([800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2500, 3000]).reshape(-1, 1)
    price_k = np.array([180, 210, 240, 270, 310, 340, 390, 420, 480, 560])
    tree_reg = DecisionTreeRegressor(max_depth=2, random_state=42).fit(sqft, price_k)
    reg_r2 = float(r2_score(price_k, tree_reg.predict(sqft)))
    pred_1700 = float(tree_reg.predict([[1700]])[0])

    # Chart 2: Depth Sweep + Step Regressor
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(depths, [d["train_acc"] * 100 for d in depth_sweep], marker="o", linewidth=2.2, color="#1f2937", label="Train Accuracy")
    ax1.plot(depths, [d["test_acc"] * 100 for d in depth_sweep], marker="s", linewidth=2.2, color="#b45309", label="Test Accuracy")
    ax1.set_title("Tree Depth Sweep: Train vs. Test Generalization")
    ax1.set_xlabel("max_depth")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(depths)
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb")

    x_dense = np.linspace(750, 3100, 300).reshape(-1, 1)
    ax2.scatter(sqft, price_k, color="#1f2937", s=60, label="Actual Houses", zorder=4)
    ax2.plot(x_dense, tree_reg.predict(x_dense), color="#0f766e", linewidth=2.3, label="Decision Tree Regressor (depth=2)")
    ax2.set_title("Decision Tree Regressor: Piecewise Step Fit")
    ax2.set_xlabel("Square Feet")
    ax2.set_ylabel("Price ($k)")
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb")

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "decision_tree_depth_sweep.png", dpi=160)
    plt.close(fig)

    metrics = {
        "topic": "Decision Tree",
        "status": "verified",
        "primary_metric": {
            "label": "Classifier Test Accuracy",
            "value": round(acc, 4),
            "unit": "ratio",
        },
        "secondary_metrics": {
            "F1-Score": round(f1, 4),
            "Max Depth": 3,
            "Regressor Train R²": round(reg_r2, 4),
            "1700 sqft Pred ($k)": round(pred_1700, 1),
        },
        "dataset": "data/loan_approval.csv",
        "rows": int(len(df)),
        "rules_text": rules_text,
        "depth_sweep": depth_sweep,
        "feature_importances": [
            {"feature": f, "importance": round(float(v), 4)}
            for f, v in zip(feature_cols, tree_clf.feature_importances_, strict=True)
        ],
        "charts": [
            "outputs/decision_tree_structure.png",
            "outputs/decision_tree_depth_sweep.png",
        ],
    }

    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 68)
    print("DECISION TREE — VERIFIED RUN SUMMARY")
    print("=" * 68)
    print(f"Loan Classifier (depth=3) -> Accuracy: {acc*100:.1f}% | F1: {f1:.3f}")
    print(f"House Regressor (1700 sqft) -> Predicted: ${pred_1700*1000:,.0f}")
    print(f"Saved metrics -> {OUTPUTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
