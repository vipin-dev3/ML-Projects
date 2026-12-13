"""
K-Nearest Neighbors (KNN): Distance-Based Classification & Feature Scaling
==========================================================================
Demonstrates:
1. Fruit Classification (Apple vs. Banana) saved to ./data/fruit_classification.csv
2. Impact of StandardScaler (unscaled vs. scaled KNN accuracy)
3. Cross-validated K-value sweep (K = 1, 3, 5, ..., 15)
4. Nearest-neighbor voting inspection & 2D decision boundary visualization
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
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


def load_or_create_fruit_dataset() -> pd.DataFrame:
    """Create or load the standardized Fruit Classification dataset."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "fruit_classification.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    np.random.seed(42)
    apple_weights = np.random.normal(150, 10, 40)
    apple_lengths = np.random.normal(8.0, 1.0, 40)
    banana_weights = np.random.normal(125, 11, 40)
    banana_lengths = np.random.normal(17.5, 1.8, 40)

    df = pd.DataFrame(
        {
            "Weight_grams": np.round(np.concatenate([apple_weights, banana_weights]), 2),
            "Length_cm": np.round(np.concatenate([apple_lengths, banana_lengths]), 2),
            "Fruit_Type": [0] * 40 + [1] * 40,
            "Fruit_Name": ["Apple"] * 40 + ["Banana"] * 40,
        }
    )
    df.to_csv(csv_path, index=False)
    return df


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    df = load_or_create_fruit_dataset()
    X = df[["Weight_grams", "Length_cm"]]
    y = df["Fruit_Type"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Compare Unscaled vs Scaled KNN (K=5)
    unscaled_knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
    unscaled_acc = float(accuracy_score(y_test, unscaled_knn.predict(X_test)))

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    knn_model = KNeighborsClassifier(n_neighbors=5).fit(X_train_scaled, y_train)
    y_pred = knn_model.predict(X_test_scaled)
    scaled_acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Mystery fruit inspection
    mystery_df = pd.DataFrame({"Weight_grams": [145.0], "Length_cm": [8.5]})
    mystery_scaled = scaler.transform(mystery_df)
    pred_class = int(knn_model.predict(mystery_scaled)[0])
    pred_name = "Apple" if pred_class == 0 else "Banana"
    distances, neighbor_indices = knn_model.kneighbors(mystery_scaled)
    neighbor_labels = y_train.iloc[neighbor_indices[0]].values

    # Odd-K sweep with 5-fold CV
    k_values = [1, 3, 5, 7, 9, 11, 13, 15]
    k_cv_scores = []
    for k in k_values:
        pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=k))])
        scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
        k_cv_scores.append({"k": k, "cv_accuracy": round(float(scores.mean()), 4)})

    # Chart: Decision Regions + K-Value Sweep
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    w_min, w_max = X["Weight_grams"].min() - 10, X["Weight_grams"].max() + 10
    l_min, l_max = X["Length_cm"].min() - 2, X["Length_cm"].max() + 2
    ww, ll = np.meshgrid(np.linspace(w_min, w_max, 180), np.linspace(l_min, l_max, 180))
    grid_df = pd.DataFrame({"Weight_grams": ww.ravel(), "Length_cm": ll.ravel()})
    grid_preds = knn_model.predict(scaler.transform(grid_df)).reshape(ww.shape)
    ax1.contourf(ww, ll, grid_preds, alpha=0.14, colors=["#b45309", "#0f766e"])

    ax1.scatter(X_train.loc[y_train == 0, "Weight_grams"], X_train.loc[y_train == 0, "Length_cm"],
                color="#b45309", s=65, label="Apple (Train)", alpha=0.88)
    ax1.scatter(X_train.loc[y_train == 1, "Weight_grams"], X_train.loc[y_train == 1, "Length_cm"],
                color="#0f766e", s=65, label="Banana (Train)", alpha=0.88)
    ax1.scatter([145.0], [8.5], color="#111827", s=210, marker="*", zorder=5, label="Query (145g, 8.5cm)")
    for idx in neighbor_indices[0]:
        pt = X_train.values[idx]
        ax1.plot([145.0, pt[0]], [8.5, pt[1]], color="#374151", linestyle=":", linewidth=1.5)
    ax1.set_title("KNN (K=5) Scaled Decision Boundary")
    ax1.set_xlabel("Weight (grams)")
    ax1.set_ylabel("Length (cm)")
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb")

    ax2.plot([d["k"] for d in k_cv_scores], [d["cv_accuracy"] * 100 for d in k_cv_scores],
             marker="o", linewidth=2.3, color="#1f2937")
    ax2.set_title("5-Fold CV Accuracy Across Odd K Values")
    ax2.set_xlabel("Number of Neighbors (K)")
    ax2.set_ylabel("CV Accuracy (%)")
    ax2.set_xticks(k_values)
    ax2.set_ylim(80, 102)

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "knn_decision_boundary.png", dpi=160)
    plt.close(fig)

    metrics = {
        "topic": "KNN",
        "status": "verified",
        "primary_metric": {
            "label": "Test Accuracy (Scaled K=5)",
            "value": round(scaled_acc, 4),
            "unit": "ratio",
        },
        "secondary_metrics": {
            "Unscaled Test Accuracy": round(unscaled_acc, 4),
            "Best CV Accuracy": max(d["cv_accuracy"] for d in k_cv_scores),
            "Dataset Rows": int(len(df)),
            "K Neighbors": 5,
        },
        "dataset": "data/fruit_classification.csv",
        "confusion_matrix": cm,
        "mystery_query": {
            "weight_grams": 145.0,
            "length_cm": 8.5,
            "apple_votes": int(np.sum(neighbor_labels == 0)),
            "banana_votes": int(np.sum(neighbor_labels == 1)),
            "prediction": pred_name,
            "mean_neighbor_distance_z": round(float(distances.mean()), 4),
        },
        "k_sweep": k_cv_scores,
        "charts": ["outputs/knn_decision_boundary.png"],
    }

    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 68)
    print("KNN — VERIFIED RUN SUMMARY")
    print("=" * 68)
    print(f"Scaled Test Accuracy (K=5):   {scaled_acc * 100:.1f}%")
    print(f"Unscaled Test Accuracy (K=5): {unscaled_acc * 100:.1f}%")
    print(f"Mystery Fruit (145g, 8.5cm):  {pred_name}")
    print(f"Saved metrics -> {OUTPUTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
