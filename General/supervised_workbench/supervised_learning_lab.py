"""
Supervised Machine Learning Laboratory
Regression and Classification Models: Training, Evaluation, and Visualization

Standalone, warning-free implementation of five core supervised learning algorithms:
1. Linear Regression (Exam Score Prediction)
2. Logistic Regression (Exam Pass/Fail Classification & Confusion Matrix)
3. K-Nearest Neighbors (Fruit Classification with Feature Scaling)
4. Decision Tree (Loan Approval Classifier & House Price Regressor)
5. Random Forest (Medical Heart Risk Classifier & Car Resale Regressor)

Outputs:
- Clean console report for all models
- High-resolution Matplotlib figures in ./assets/charts/
- Structured metrics and dataset summary in ./data/results.json
"""

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MPL_DIR = BASE_DIR / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree


CHARTS_DIR = BASE_DIR / "assets" / "charts"
DATA_DIR = BASE_DIR / "data"


def configure_plotting() -> None:
    """Configure consistent, clean matplotlib styling without missing-glyph warnings."""
    style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    plt.style.use(style)
    plt.rcParams.update(
        {
            "figure.figsize": (10, 6),
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
        }
    )


def run_linear_regression() -> dict:
    """1. Linear Regression: Predicting Exam Score from Study Hours."""
    print("\n" + "=" * 68)
    print("1. LINEAR REGRESSION: EXAM SCORE PREDICTION")
    print("=" * 68)

    np.random.seed(42)
    hours_studied = np.array(
        [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5,
         6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0]
    )
    exam_scores = 25 + (7.2 * hours_studied) + np.random.normal(0, 3.5, len(hours_studied))
    exam_scores = np.clip(exam_scores, 0, 100)

    df_linear = pd.DataFrame({"Hours_Studied": hours_studied, "Exam_Score": exam_scores})
    print("\nSample Student Data (First 5 records):")
    print(df_linear.head().to_string(index=False))

    X = df_linear[["Hours_Studied"]]
    y = df_linear["Exam_Score"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)

    slope = float(linear_model.coef_[0])
    intercept = float(linear_model.intercept_)
    print(f"\nLearned Formula: Exam Score = ({slope:.2f} * Hours) + {intercept:.2f}")

    y_pred_test = linear_model.predict(X_test)
    new_student_df = pd.DataFrame({"Hours_Studied": [6.5]})
    predicted_score = float(linear_model.predict(new_student_df)[0])
    print(f"Prediction: A student studying 6.5 hours is expected to score {predicted_score:.1f} / 100")

    mae = float(mean_absolute_error(y_test, y_pred_test))
    mse = float(mean_squared_error(y_test, y_pred_test))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred_test))

    print("\nModel Evaluation Metrics:")
    print(f"  - Mean Absolute Error (MAE):  {mae:.2f} marks")
    print(f"  - Root Mean Squared Error:    {rmse:.2f} marks")
    print(f"  - R-squared Score:            {r2:.3f} ({r2 * 100:.1f}% variance explained)")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        X_train["Hours_Studied"], y_train,
        color="#1d4ed8", s=80, alpha=0.85, label="Training Data Points"
    )
    ax.scatter(
        X_test["Hours_Studied"], y_test,
        color="#dc2626", s=110, edgecolors="#0f172a", linewidths=1.0, label="Test Data Points (Actual)"
    )

    x_line_vals = np.linspace(0.5, 10.5, 100)
    x_line_df = pd.DataFrame({"Hours_Studied": x_line_vals})
    y_line = linear_model.predict(x_line_df)
    ax.plot(
        x_line_vals, y_line,
        color="#0f766e", linewidth=2.8, label=f"Best Fit Line: y = {slope:.2f}x + {intercept:.2f}"
    )

    for xt, yt, yp in zip(X_test["Hours_Studied"].values, y_test.values, y_pred_test):
        ax.plot([xt, xt], [yt, yp], color="#dc2626", linestyle="--", linewidth=1.4, alpha=0.85)

    ax.scatter(
        [6.5], [predicted_score],
        color="#d97706", s=210, marker="*", zorder=5, edgecolors="#0f172a", linewidths=0.8,
        label=f"Query (6.5 hrs -> {predicted_score:.1f})"
    )

    ax.set_title("Linear Regression: Predicting Exam Score from Study Hours")
    ax.set_xlabel("Hours Studied (Feature X)")
    ax.set_ylabel("Exam Score (Target y)")
    ax.set_ylim(10, 105)
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    fig.tight_layout()
    chart_path = CHARTS_DIR / "01_linear_regression.png"
    fig.savefig(chart_path, dpi=160)
    plt.close(fig)

    return {
        "slope": round(slope, 4),
        "intercept": round(intercept, 4),
        "sample_prediction": {"hours": 6.5, "predicted_score": round(predicted_score, 2)},
        "metrics": {
            "mae": round(mae, 3),
            "mse": round(mse, 3),
            "rmse": round(rmse, 3),
            "r2": round(r2, 4),
        },
        "points": [
            {
                "hours": float(h),
                "score": round(float(s), 2),
                "split": "test" if idx in set(X_test.index) else "train",
            }
            for idx, (h, s) in enumerate(zip(hours_studied, exam_scores))
        ],
        "chart": "assets/charts/01_linear_regression.png",
    }


def run_logistic_regression() -> dict:
    """2. Logistic Regression: Predicting Exam Pass/Fail Probabilities."""
    print("\n" + "=" * 68)
    print("2. LOGISTIC REGRESSION: EXAM PASS/FAIL CLASSIFICATION")
    print("=" * 68)

    hours = np.array(
        [0.5, 1.0, 1.5, 2.0, 2.2, 2.8, 3.0, 3.2, 3.5, 3.8,
         4.0, 4.2, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 9.0]
    )
    pass_fail = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1])

    df_logistic = pd.DataFrame({"Hours_Studied": hours, "Passed_Exam": pass_fail})
    print("\nStudent Pass/Fail Dataset (First 6 records):")
    print(df_logistic.head(6).to_string(index=False))

    X = df_logistic[["Hours_Studied"]]
    y = df_logistic["Passed_Exam"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    logistic_model = LogisticRegression()
    logistic_model.fit(X_train, y_train)

    y_pred = logistic_model.predict(X_test)
    test_students_df = pd.DataFrame({"Hours_Studied": [2.0, 3.7, 6.0]})
    student_preds = logistic_model.predict(test_students_df)
    student_probs = logistic_model.predict_proba(test_students_df)[:, 1]

    print("\nPredictions for Sample Students:")
    sample_predictions = []
    for h, pred, prob in zip(test_students_df["Hours_Studied"], student_preds, student_probs):
        status = "PASSED" if pred == 1 else "FAILED"
        print(f"  - Studied {h:.1f} hrs -> Pass probability: {prob * 100:.1f}% -> Verdict: {status}")
        sample_predictions.append(
            {"hours": float(h), "probability": round(float(prob), 4), "prediction": int(pred), "label": status}
        )

    acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nModel Accuracy on Test Data: {acc * 100:.1f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Fail (0)", "Pass (1)"]))

    coef = float(logistic_model.coef_[0][0])
    intercept = float(logistic_model.intercept_[0])
    decision_boundary = float(-intercept / coef) if coef != 0 else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    x_curve_vals = np.linspace(0, 10, 200)
    x_curve_df = pd.DataFrame({"Hours_Studied": x_curve_vals})
    y_curve_probs = logistic_model.predict_proba(x_curve_df)[:, 1]

    ax1.scatter(hours[pass_fail == 0], pass_fail[pass_fail == 0], color="#dc2626", s=80, label="Actual: Fail (0)", zorder=4)
    ax1.scatter(hours[pass_fail == 1], pass_fail[pass_fail == 1], color="#0f766e", s=80, label="Actual: Pass (1)", zorder=4)
    ax1.plot(x_curve_vals, y_curve_probs, color="#1e293b", linewidth=2.8, label="Logistic S-Curve")
    ax1.axhline(0.5, color="#d97706", linestyle="--", linewidth=1.8, label="Decision Threshold (50%)")
    ax1.axvline(decision_boundary, color="#64748b", linestyle=":", linewidth=1.5, label=f"Boundary ({decision_boundary:.2f} hrs)")

    for h, prob in zip(test_students_df["Hours_Studied"], student_probs):
        ax1.scatter([h], [prob], color="#d97706", s=160, marker="*", edgecolors="#0f172a", zorder=5)

    ax1.set_title("Logistic Regression S-Curve (Hours vs Pass Probability)")
    ax1.set_xlabel("Hours Studied")
    ax1.set_ylabel("Probability of Passing")
    ax1.set_ylim(-0.06, 1.06)
    ax1.legend(loc="center right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9.5)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fail (0)", "Pass (1)"])
    disp.plot(ax=ax2, cmap="Blues", colorbar=False)
    ax2.set_title("Confusion Matrix (Test Split)")
    ax2.grid(False)

    fig.tight_layout()
    chart_path = CHARTS_DIR / "02_logistic_regression.png"
    fig.savefig(chart_path, dpi=160)
    plt.close(fig)

    return {
        "coef": round(coef, 4),
        "intercept": round(intercept, 4),
        "decision_boundary_hours": round(decision_boundary, 3),
        "accuracy": round(acc, 4),
        "confusion_matrix": cm.tolist(),
        "sample_predictions": sample_predictions,
        "points": [{"hours": float(h), "passed": int(p)} for h, p in zip(hours, pass_fail)],
        "test_points": [{"hours": float(h), "passed": int(p)} for h, p in zip(X_test["Hours_Studied"], y_test)],
        "chart": "assets/charts/02_logistic_regression.png",
    }


def run_knn() -> dict:
    """3. K-Nearest Neighbors: Fruit Classification with Feature Scaling."""
    print("\n" + "=" * 68)
    print("3. K-NEAREST NEIGHBORS (KNN): FRUIT CLASSIFICATION")
    print("=" * 68)

    np.random.seed(42)
    apple_weights = np.random.normal(150, 10, 20)
    apple_lengths = np.random.normal(8, 1, 20)
    banana_weights = np.random.normal(120, 10, 20)
    banana_lengths = np.random.normal(18, 1.5, 20)

    weights = np.concatenate([apple_weights, banana_weights])
    lengths = np.concatenate([apple_lengths, banana_lengths])
    labels = np.array([0] * 20 + [1] * 20)

    df_fruit = pd.DataFrame(
        {
            "Weight_grams": weights,
            "Length_cm": lengths,
            "Fruit_Type": labels,
            "Fruit_Name": ["Apple" if lbl == 0 else "Banana" for lbl in labels],
        }
    )

    print("\nFruit Classification Dataset (5-row sample):")
    print(df_fruit.sample(5, random_state=42).to_string(index=False))

    X = df_fruit[["Weight_grams", "Length_cm"]]
    y = df_fruit["Fruit_Type"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train_scaled, y_train)

    mystery_df = pd.DataFrame({"Weight_grams": [145.0], "Length_cm": [8.5]})
    mystery_scaled = scaler.transform(mystery_df)
    pred_class = int(knn_model.predict(mystery_scaled)[0])
    pred_name = "Apple" if pred_class == 0 else "Banana"

    distances, neighbor_indices = knn_model.kneighbors(mystery_scaled)
    neighbor_labels = y_train.iloc[neighbor_indices[0]].values
    apple_votes = int(np.sum(neighbor_labels == 0))
    banana_votes = int(np.sum(neighbor_labels == 1))

    print("\nMystery Fruit Inspection (Weight=145g, Length=8.5cm):")
    print(f"  - 5 Nearest Neighbors Vote: {apple_votes} Apple | {banana_votes} Banana")
    print(f"  - Predicted Class: {pred_name}")

    test_acc = float(accuracy_score(y_test, knn_model.predict(X_test_scaled)))
    print(f"\nKNN Test Accuracy (K=5): {test_acc * 100:.1f}%")

    # Plot with clean decision contour
    fig, ax = plt.subplots(figsize=(10, 6))
    w_min, w_max = weights.min() - 10, weights.max() + 10
    l_min, l_max = lengths.min() - 2, lengths.max() + 2
    ww, ll = np.meshgrid(np.linspace(w_min, w_max, 180), np.linspace(l_min, l_max, 180))
    grid_df = pd.DataFrame({"Weight_grams": ww.ravel(), "Length_cm": ll.ravel()})
    grid_preds = knn_model.predict(scaler.transform(grid_df)).reshape(ww.shape)
    ax.contourf(ww, ll, grid_preds, alpha=0.14, colors=["#dc2626", "#d97706"])

    ax.scatter(
        X_train.loc[y_train == 0, "Weight_grams"],
        X_train.loc[y_train == 0, "Length_cm"],
        color="#dc2626", s=80, label="Apple (Train)", alpha=0.88,
    )
    ax.scatter(
        X_train.loc[y_train == 1, "Weight_grams"],
        X_train.loc[y_train == 1, "Length_cm"],
        color="#d97706", s=80, label="Banana (Train)", alpha=0.88,
    )
    ax.scatter(
        [145.0], [8.5],
        color="#0f766e", s=240, marker="*", edgecolors="#0f172a", zorder=5,
        label="Mystery Fruit (145g, 8.5cm)",
    )

    train_unscaled = X_train.values
    for idx in neighbor_indices[0]:
        neighbor_pt = train_unscaled[idx]
        ax.plot([145.0, neighbor_pt[0]], [8.5, neighbor_pt[1]], color="#1e293b", linestyle=":", linewidth=1.7)

    ax.set_title("K-Nearest Neighbors (K=5): Decision Regions and Nearest Neighbors")
    ax.set_xlabel("Weight (grams)")
    ax.set_ylabel("Length (cm)")
    ax.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    fig.tight_layout()
    chart_path = CHARTS_DIR / "03_knn_classification.png"
    fig.savefig(chart_path, dpi=160)
    plt.close(fig)

    return {
        "k": 5,
        "accuracy": round(test_acc, 4),
        "scaler_mean": [round(float(v), 4) for v in scaler.mean_],
        "scaler_scale": [round(float(v), 4) for v in scaler.scale_],
        "mystery_fruit": {
            "weight": 145.0,
            "length": 8.5,
            "apple_votes": apple_votes,
            "banana_votes": banana_votes,
            "prediction": pred_name,
        },
        "points": [
            {
                "weight": round(float(w), 2),
                "length": round(float(l), 2),
                "label": int(lbl),
                "name": "Apple" if lbl == 0 else "Banana",
                "split": "test" if idx in set(X_test.index) else "train",
            }
            for idx, (w, l, lbl) in enumerate(zip(weights, lengths, labels))
        ],
        "chart": "assets/charts/03_knn_classification.png",
    }


def run_decision_tree() -> dict:
    """4. Decision Tree: Loan Approval Classifier and House Price Regressor."""
    print("\n" + "=" * 68)
    print("4. DECISION TREE: LOAN APPROVAL CLASSIFIER & HOUSE PRICE REGRESSOR")
    print("=" * 68)

    np.random.seed(42)
    n_samples = 100
    credit_scores = np.random.randint(500, 850, n_samples)
    incomes = np.random.randint(25, 120, n_samples)
    existing_debt = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])

    approved = (
        ((credit_scores >= 670) & (incomes >= 45))
        | ((credit_scores >= 740) & (existing_debt == 0))
    ).astype(int)

    df_loan = pd.DataFrame(
        {
            "Credit_Score": credit_scores,
            "Annual_Income_k": incomes,
            "Existing_Debt": existing_debt,
            "Loan_Approved": approved,
        }
    )

    print("\nLoan Approval Dataset (First 5 records):")
    print(df_loan.head().to_string(index=False))

    X_loan = df_loan[["Credit_Score", "Annual_Income_k", "Existing_Debt"]]
    y_loan = df_loan["Loan_Approved"]
    X_tr, X_te, y_tr, y_te = train_test_split(X_loan, y_loan, test_size=0.25, random_state=42)

    tree_clf = DecisionTreeClassifier(max_depth=3, criterion="gini", random_state=42)
    tree_clf.fit(X_tr, y_tr)

    loan_acc = float(accuracy_score(y_te, tree_clf.predict(X_te)))
    print(f"\nDecision Tree Classifier Accuracy: {loan_acc * 100:.1f}%")

    new_applicants = pd.DataFrame(
        [
            {"Credit_Score": 720, "Annual_Income_k": 60, "Existing_Debt": 0},
            {"Credit_Score": 550, "Annual_Income_k": 30, "Existing_Debt": 1},
        ]
    )
    app_preds = tree_clf.predict(new_applicants)
    print("\nPredictions for New Loan Applicants:")
    applicant_results = []
    for i, (pred, row) in enumerate(zip(app_preds, new_applicants.to_dict("records"))):
        verdict = "APPROVED" if pred == 1 else "REJECTED"
        print(
            f"  - Applicant {i + 1} (Credit: {row['Credit_Score']}, Income: ${row['Annual_Income_k']}k, "
            f"Existing Debt: {row['Existing_Debt']}) -> {verdict}"
        )
        applicant_results.append({**row, "prediction": int(pred), "verdict": verdict})

    rules_text = export_text(tree_clf, feature_names=["Credit_Score", "Annual_Income_k", "Existing_Debt"])

    tree_obj = tree_clf.tree_
    feature_labels = ["Credit_Score", "Annual_Income_k", "Existing_Debt"]
    tree_nodes = []
    for node_id in range(tree_obj.node_count):
        feat_idx = int(tree_obj.feature[node_id])
        is_leaf = feat_idx < 0
        counts = [int(v) for v in tree_obj.value[node_id][0]]
        tree_nodes.append(
            {
                "id": node_id,
                "is_leaf": is_leaf,
                "feature": None if is_leaf else feature_labels[feat_idx],
                "threshold": None if is_leaf else round(float(tree_obj.threshold[node_id]), 2),
                "left": int(tree_obj.children_left[node_id]),
                "right": int(tree_obj.children_right[node_id]),
                "gini": round(float(tree_obj.impurity[node_id]), 3),
                "samples": int(tree_obj.n_node_samples[node_id]),
                "counts": counts,
                "predicted_class": int(np.argmax(counts)),
            }
        )

    fig, ax = plt.subplots(figsize=(14, 7.5))
    plot_tree(
        tree_clf,
        feature_names=["Credit Score", "Annual Income ($k)", "Has Debt"],
        class_names=["Rejected", "Approved"],
        filled=True,
        rounded=True,
        fontsize=10,
        ax=ax,
    )
    ax.set_title("Decision Tree Classifier: Loan Approval Logic (max_depth=3)")
    fig.tight_layout()
    chart_path = CHARTS_DIR / "04_decision_tree.png"
    fig.savefig(chart_path, dpi=160)
    plt.close(fig)

    # Part B: Decision Tree Regressor (House Prices)
    print("\nDecision Tree Regressor (House Price Estimation):")
    sqft = np.array([800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2500, 3000]).reshape(-1, 1)
    price_k = np.array([180, 210, 240, 270, 310, 340, 390, 420, 480, 560])

    tree_reg = DecisionTreeRegressor(max_depth=2, random_state=42)
    tree_reg.fit(sqft, price_k)
    predicted_price_k = float(tree_reg.predict([[1700]])[0])
    print(f"  - House with 1,700 sqft -> Predicted Price: ${predicted_price_k * 1000:,.0f}")

    return {
        "classifier_accuracy": round(loan_acc, 4),
        "max_depth": 3,
        "applicants": applicant_results,
        "rules_text": rules_text,
        "tree_nodes": tree_nodes,
        "sample_rows": df_loan.head(12).to_dict("records"),
        "regressor": {
            "query_sqft": 1700,
            "predicted_price_usd": round(predicted_price_k * 1000, 0),
            "dataset": [{"sqft": int(s[0]), "price_k": int(p)} for s, p in zip(sqft, price_k)],
        },
        "chart": "assets/charts/04_decision_tree.png",
    }


def run_random_forest() -> dict:
    """5. Random Forest: Heart Risk Classifier and Car Resale Regressor."""
    print("\n" + "=" * 68)
    print("5. RANDOM FOREST: MEDICAL HEART RISK & CAR RESALE PRICE")
    print("=" * 68)

    np.random.seed(42)
    n_patients = 150
    age = np.random.randint(25, 75, n_patients)
    cholesterol = np.random.randint(150, 320, n_patients)
    blood_pressure = np.random.randint(90, 180, n_patients)
    bmi = np.random.uniform(18.5, 38.0, n_patients)

    risk_score = (age * 0.3) + (cholesterol * 0.25) + (blood_pressure * 0.35) + (bmi * 0.5)
    is_high_risk = (risk_score > np.median(risk_score) + 5).astype(int)

    df_health = pd.DataFrame(
        {
            "Age": age,
            "Cholesterol": cholesterol,
            "Blood_Pressure": blood_pressure,
            "BMI": np.round(bmi, 1),
            "Heart_Risk": is_high_risk,
        }
    )

    print("\nPatient Health Dataset (First 5 records):")
    print(df_health.head().to_string(index=False))

    X_health = df_health[["Age", "Cholesterol", "Blood_Pressure", "BMI"]]
    y_health = df_health["Heart_Risk"]
    X_tr, X_te, y_tr, y_te = train_test_split(X_health, y_health, test_size=0.25, random_state=42)

    single_tree = DecisionTreeClassifier(max_depth=4, random_state=42)
    single_tree.fit(X_tr, y_tr)
    single_tree_acc = float(accuracy_score(y_te, single_tree.predict(X_te)))

    rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf_model.fit(X_tr, y_tr)
    rf_acc = float(accuracy_score(y_te, rf_model.predict(X_te)))

    print("\nSingle Tree vs Random Forest Comparison:")
    print(f"  - Single Decision Tree Accuracy:      {single_tree_acc * 100:.1f}%")
    print(f"  - 100-Tree Random Forest Accuracy:    {rf_acc * 100:.1f}%")

    new_patient = pd.DataFrame([{"Age": 58, "Cholesterol": 260, "Blood_Pressure": 145, "BMI": 31.5}])
    forest_pred = int(rf_model.predict(new_patient)[0])
    forest_votes = rf_model.predict_proba(new_patient)[0]
    verdict = "HIGH RISK" if forest_pred == 1 else "LOW RISK"

    print("\nNew Patient Check (Age 58, Chol 260, BP 145, BMI 31.5):")
    print(f"  - Forest Vote Share: {forest_votes[0] * 100:.0f}% Low Risk | {forest_votes[1] * 100:.0f}% High Risk")
    print(f"  - Diagnosis: {verdict}")

    importances = pd.Series(rf_model.feature_importances_, index=X_health.columns).sort_values(ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    models = ["Single Decision Tree", "Random Forest (100 Trees)"]
    accuracies = [single_tree_acc * 100, rf_acc * 100]
    bars = ax1.bar(models, accuracies, color=["#dc2626", "#0f766e"], width=0.48)
    ax1.set_ylim(50, 100)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Single Tree vs Random Forest Accuracy")
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, yval + 1.2, f"{yval:.1f}%", ha="center", fontweight="bold")

    importances.plot(kind="barh", ax=ax2, color="#1e3a8a")
    ax2.set_title("Feature Importance Scores (100-Tree Ensemble)")
    ax2.set_xlabel("Relative Importance (Sums to 1.0)")

    fig.tight_layout()
    chart_path = CHARTS_DIR / "05_random_forest.png"
    fig.savefig(chart_path, dpi=160)
    plt.close(fig)

    # Part B: Random Forest Regressor (Car Resale Price)
    print("\nRandom Forest Regressor (Car Resale Value):")
    X_cars = np.array(
        [
            [1, 12, 180], [2, 25, 170], [3, 38, 150], [4, 50, 140],
            [5, 65, 135], [6, 80, 120], [7, 95, 110], [8, 115, 100],
        ]
    )
    car_prices_k = np.array([28, 25, 21, 18, 15, 12, 9, 7])
    rf_reg = RandomForestRegressor(n_estimators=50, random_state=42)
    rf_reg.fit(X_cars, car_prices_k)
    pred_car_price_k = float(rf_reg.predict([[3, 30, 160]])[0])
    print(f"  - Car (3 yrs old, 30k miles, 160 hp) -> Predicted Resale Value: ${pred_car_price_k * 1000:,.0f}")

    return {
        "single_tree_accuracy": round(single_tree_acc, 4),
        "random_forest_accuracy": round(rf_acc, 4),
        "sample_patient": {
            "age": 58,
            "cholesterol": 260,
            "blood_pressure": 145,
            "bmi": 31.5,
            "low_risk_vote_pct": round(float(forest_votes[0]) * 100, 1),
            "high_risk_vote_pct": round(float(forest_votes[1]) * 100, 1),
            "verdict": verdict,
        },
        "feature_importances": [
            {"feature": str(feat), "score": round(float(val), 4)}
            for feat, val in importances.sort_values(ascending=False).items()
        ],
        "sample_rows": df_health.head(12).to_dict("records"),
        "car_regressor": {
            "query": {"age_years": 3, "mileage_k": 30, "horsepower": 160},
            "predicted_value_usd": round(pred_car_price_k * 1000, 0),
        },
        "chart": "assets/charts/05_random_forest.png",
    }


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    configure_plotting()

    results = {
        "linear_regression": run_linear_regression(),
        "logistic_regression": run_logistic_regression(),
        "knn": run_knn(),
        "decision_tree": run_decision_tree(),
        "random_forest": run_random_forest(),
    }

    out_json = DATA_DIR / "results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    out_js = DATA_DIR / "results.js"
    with open(out_js, "w", encoding="utf-8") as f:
        f.write("window.ML_LAB_RESULTS = ")
        json.dump(results, f, indent=2)
        f.write(";\n")

    print("\n" + "=" * 68)
    print("EXECUTION COMPLETE")
    print(f"  - Charts saved to: {CHARTS_DIR}")
    print(f"  - JSON summary saved to: {out_json}")
    print(f"  - JS bundle saved to: {out_js}")
    print("=" * 68)


if __name__ == "__main__":
    main()
