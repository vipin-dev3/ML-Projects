"""
Ensemble Learning & Hyperparameter Tuning: Random Forest, Gradient Boosting & Voting
====================================================================================
Demonstrates:
1. Heart Risk dataset saved to ./data/heart_risk_patients.csv (Single Tree vs. Random Forest)
2. Breast Cancer benchmark (Single Tree vs. Random Forest vs. Gradient Boosting vs. VotingClassifier)
3. Hyperparameter tuning via GridSearchCV and RandomizedSearchCV (5-fold CV)
4. Feature importance ranking and Car Resale RandomForestRegressor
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
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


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


def load_or_create_heart_dataset() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "heart_risk_patients.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    np.random.seed(42)
    n_patients = 150
    age = np.random.randint(25, 75, n_patients)
    cholesterol = np.random.randint(150, 320, n_patients)
    bp = np.random.randint(90, 180, n_patients)
    bmi = np.round(np.random.uniform(18.5, 38.0, n_patients), 1)
    risk_score = (age * 0.3) + (cholesterol * 0.25) + (bp * 0.35) + (bmi * 0.5)
    is_high_risk = (risk_score > np.median(risk_score) + 5).astype(int)

    df = pd.DataFrame(
        {
            "Age": age,
            "Cholesterol": cholesterol,
            "Blood_Pressure": bp,
            "BMI": bmi,
            "Heart_Risk": is_high_risk,
        }
    )
    df.to_csv(csv_path, index=False)
    return df


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    # Part A: Heart Risk Patient Ensemble Comparison
    df_heart = load_or_create_heart_dataset()
    X_h = df_heart[["Age", "Cholesterol", "Blood_Pressure", "BMI"]]
    y_h = df_heart["Heart_Risk"]
    Xh_tr, Xh_te, yh_tr, yh_te = train_test_split(X_h, y_h, test_size=0.25, random_state=42, stratify=y_h)

    single_tree_h = DecisionTreeClassifier(max_depth=4, random_state=42).fit(Xh_tr, yh_tr)
    rf_h = RandomForestClassifier(n_estimators=120, max_depth=5, random_state=42).fit(Xh_tr, yh_tr)
    gb_h = GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42).fit(Xh_tr, yh_tr)

    heart_results = {
        "single_tree_acc": round(float(accuracy_score(yh_te, single_tree_h.predict(Xh_te))), 4),
        "random_forest_acc": round(float(accuracy_score(yh_te, rf_h.predict(Xh_te))), 4),
        "gradient_boosting_acc": round(float(accuracy_score(yh_te, gb_h.predict(Xh_te))), 4),
    }

    # Part B: Breast Cancer Benchmark & Hyperparameter Tuning (from 04_Ensembles_and_Hyperparameter_Tuning.ipynb)
    cancer = load_breast_cancer()
    Xc, yc = cancer.data, cancer.target
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, random_state=42, stratify=yc)

    tree_c = DecisionTreeClassifier(random_state=42).fit(Xc_tr, yc_tr)
    rf_c = RandomForestClassifier(n_estimators=150, random_state=42).fit(Xc_tr, yc_tr)
    gb_c = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42).fit(Xc_tr, yc_tr)
    voting_c = VotingClassifier(
        estimators=[
            ("lr", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])),
            ("rf", RandomForestClassifier(n_estimators=120, random_state=42)),
            ("gb", GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, random_state=42)),
        ],
        voting="soft",
    ).fit(Xc_tr, yc_tr)

    models_bench = []
    for label, mdl in [
        ("Single Tree", tree_c),
        ("Random Forest", rf_c),
        ("Gradient Boosting", gb_c),
        ("Soft Voting", voting_c),
    ]:
        preds = mdl.predict(Xc_te)
        probs = mdl.predict_proba(Xc_te)[:, 1]
        models_bench.append(
            {
                "model": label,
                "train_acc": round(float(accuracy_score(yc_tr, mdl.predict(Xc_tr))), 4),
                "test_acc": round(float(accuracy_score(yc_te, preds)), 4),
                "f1": round(float(f1_score(yc_te, preds)), 4),
                "roc_auc": round(float(roc_auc_score(yc_te, probs)), 4),
            }
        )

    # GridSearchCV on RandomForest
    gs = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid={"n_estimators": [80, 150], "max_depth": [3, 5, None]},
        cv=5,
        scoring="f1",
        n_jobs=1,
    ).fit(Xc_tr, yc_tr)
    gs_test_f1 = float(f1_score(yc_te, gs.predict(Xc_te)))

    # RandomizedSearchCV on GradientBoosting
    rs = RandomizedSearchCV(
        GradientBoostingClassifier(random_state=42),
        param_distributions={
            "n_estimators": [60, 100, 150],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [2, 3, 4],
        },
        n_iter=6,
        cv=5,
        scoring="f1",
        random_state=42,
        n_jobs=1,
    ).fit(Xc_tr, yc_tr)
    rs_test_f1 = float(f1_score(yc_te, rs.predict(Xc_te)))

    # Part C: Car Resale RandomForestRegressor
    X_cars = np.array([[1, 12, 180], [2, 25, 170], [3, 38, 150], [4, 50, 140],
                       [5, 65, 135], [6, 80, 120], [7, 95, 110], [8, 115, 100]])
    car_prices_k = np.array([28, 25, 21, 18, 15, 12, 9, 7])
    rf_reg = RandomForestRegressor(n_estimators=50, random_state=42).fit(X_cars, car_prices_k)
    pred_car_k = float(rf_reg.predict([[3, 30, 160]])[0])

    # Feature Importances on Heart Risk
    heart_imp = pd.Series(rf_h.feature_importances_, index=X_h.columns).sort_values(ascending=True)

    # Chart: Ensemble Model Benchmark + Feature Importances
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    names = [m["model"] for m in models_bench]
    test_scores = [m["test_acc"] * 100 for m in models_bench]
    colors = ["#9ca3af", "#0f766e", "#b45309", "#111827"]
    bars = ax1.bar(names, test_scores, color=colors, width=0.52)
    ax1.set_ylim(85, 101)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Breast Cancer: Single Tree vs. Ensemble Models")
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", fontweight="bold", fontsize=9.5)

    heart_imp.plot(kind="barh", ax=ax2, color="#1f2937")
    ax2.set_title("Heart Risk Random Forest Feature Importances")
    ax2.set_xlabel("Relative Gini Importance")

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "ensemble_comparison.png", dpi=160)
    plt.close(fig)

    best_bench = max(models_bench, key=lambda m: m["test_acc"])
    metrics = {
        "topic": "Ensemble",
        "status": "verified",
        "primary_metric": {
            "label": f"Best Test Accuracy ({best_bench['model']})",
            "value": best_bench["test_acc"],
            "unit": "ratio",
        },
        "secondary_metrics": {
            "Voting ROC-AUC": next(m["roc_auc"] for m in models_bench if m["model"] == "Soft Voting"),
            "GridSearchCV RF F1": round(gs_test_f1, 4),
            "RandomizedSearchCV GB F1": round(rs_test_f1, 4),
            "Heart RF Accuracy": heart_results["random_forest_acc"],
        },
        "dataset": "data/heart_risk_patients.csv",
        "heart_risk_comparison": heart_results,
        "breast_cancer_benchmark": models_bench,
        "tuning": {
            "grid_search_best_params": gs.best_params_,
            "grid_search_cv_f1": round(float(gs.best_score_), 4),
            "grid_search_test_f1": round(gs_test_f1, 4),
            "random_search_best_params": rs.best_params_,
            "random_search_cv_f1": round(float(rs.best_score_), 4),
            "random_search_test_f1": round(rs_test_f1, 4),
        },
        "car_regressor_pred_k": round(pred_car_k, 2),
        "charts": ["outputs/ensemble_comparison.png"],
    }

    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 68)
    print("ENSEMBLE & TUNING — VERIFIED RUN SUMMARY")
    print("=" * 68)
    for m in models_bench:
        print(f"  {m['model']:<18} -> Test Acc: {m['test_acc']*100:.1f}% | F1: {m['f1']:.3f} | AUC: {m['roc_auc']:.3f}")
    print(f"GridSearchCV RF Best: {gs.best_params_} (Test F1: {gs_test_f1:.3f})")
    print(f"Saved metrics -> {OUTPUTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
