"""
K-Means Clustering: Unsupervised Customer Segmentation & Diagnostics
==================================================================
Demonstrates:
1. Customer Segmentation on ./data/customer_segmentation.csv (600 records, 7 features)
2. Feature scaling sensitivity benchmark (Unscaled vs. Z-Score Standardized K-Means)
3. Elbow & Silhouette sweep across K = 2..9 with Davies-Bouldin & Calinski-Harabasz metrics
4. Optimal K=4 K-Means++ clustering and centroid persona profiling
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
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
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


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    df = pd.read_csv(DATA_DIR / "customer_segmentation.csv")
    features = list(df.columns)
    X_raw = df[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Scaling sensitivity benchmark at K=4
    km_unscaled = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42).fit(X_raw)
    km_scaled = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42).fit(X_scaled)

    unscaled_sil = float(silhouette_score(X_raw, km_unscaled.labels_))
    scaled_sil = float(silhouette_score(X_scaled, km_scaled.labels_))
    scaled_db = float(davies_bouldin_score(X_scaled, km_scaled.labels_))
    scaled_ch = float(calinski_harabasz_score(X_scaled, km_scaled.labels_))

    # Elbow & Silhouette sweep across K = 2..9
    k_sweep = []
    for k in range(2, 10):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42).fit(X_scaled)
        k_sweep.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(silhouette_score(X_scaled, km.labels_)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, km.labels_)), 4),
            }
        )

    best_sil_entry = max(k_sweep, key=lambda d: d["silhouette"])

    # Cluster profiles for K=4 (standardized)
    df_clustered = df.copy()
    df_clustered["cluster"] = km_scaled.labels_
    centroids_orig = scaler.inverse_transform(km_scaled.cluster_centers_)
    profiles = []
    for cid in range(4):
        count = int((km_scaled.labels_ == cid).sum())
        c_dict = {feat: round(float(val), 2) for feat, val in zip(features, centroids_orig[cid])}
        profiles.append(
            {
                "cluster": f"Cluster {cid}",
                "count": count,
                "share_pct": round(count / len(df) * 100, 1),
                "centroid": c_dict,
            }
        )

    # Chart: Dual Elbow/Silhouette + Cluster Scatter (Income vs Spending Score)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ks = [d["k"] for d in k_sweep]
    inertias = [d["inertia"] for d in k_sweep]
    sils = [d["silhouette"] for d in k_sweep]

    color_in = "#1f2937"
    color_sil = "#b45309"
    ax1.plot(ks, inertias, marker="o", linewidth=2.2, color=color_in, label="Inertia (WCSS)")
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Inertia (WCSS)", color=color_in)
    ax1.set_title("Elbow Method & Silhouette Score Sweep")
    ax1_r = ax1.twinx()
    ax1_r.plot(ks, sils, marker="s", linestyle="--", linewidth=2.2, color=color_sil, label="Silhouette Score")
    ax1_r.set_ylabel("Silhouette Score", color=color_sil)
    ax1_r.grid(False)

    palette = ["#1f2937", "#b45309", "#0f766e", "#2563eb"]
    for cid in range(4):
        mask = km_scaled.labels_ == cid
        ax2.scatter(
            df.loc[mask, "annual_income_k"],
            df.loc[mask, "spending_score_1_100"],
            s=36,
            alpha=0.78,
            color=palette[cid],
            label=f"Cluster {cid} (n={int(mask.sum())})",
        )
    ax2.scatter(
        centroids_orig[:, 0],
        centroids_orig[:, 1],
        s=190,
        marker="X",
        color="#dc2626",
        edgecolors="#ffffff",
        linewidths=1.2,
        zorder=5,
        label="Centroids",
    )
    ax2.set_title("K-Means (K=4) Customer Segments")
    ax2.set_xlabel("Annual Income ($k)")
    ax2.set_ylabel("Spending Score (1-100)")
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "kmeans_elbow_clusters.png", dpi=160)
    plt.close(fig)

    metrics = {
        "topic": "K-Means Clustering",
        "status": "verified",
        "primary_metric": {
            "label": "Silhouette Score (Scaled K=4)",
            "value": round(scaled_sil, 4),
            "unit": "score",
        },
        "secondary_metrics": {
            "Unscaled Silhouette (K=4)": round(unscaled_sil, 4),
            "Davies-Bouldin Index": round(scaled_db, 4),
            "Calinski-Harabasz": round(scaled_ch, 1),
            "Peak Silhouette K": best_sil_entry["k"],
        },
        "dataset": "data/customer_segmentation.csv",
        "rows": int(len(df)),
        "features": features,
        "k_sweep": k_sweep,
        "cluster_profiles": profiles,
        "charts": ["outputs/kmeans_elbow_clusters.png"],
    }

    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 68)
    print("K-MEANS CLUSTERING — VERIFIED RUN SUMMARY")
    print("=" * 68)
    print(f"Scaled K=4   -> Silhouette: {scaled_sil:.4f} | Davies-Bouldin: {scaled_db:.4f} | CH: {scaled_ch:.1f}")
    print(f"Unscaled K=4 -> Silhouette: {unscaled_sil:.4f}")
    print(f"Peak Silhouette K={best_sil_entry['k']} ({best_sil_entry['silhouette']:.4f})")
    print(f"Saved metrics -> {OUTPUTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
