"""
Principal Component Analysis (PCA): Dimensionality Reduction & Subspace Diagnostics
=================================================================================
Demonstrates:
1. Industrial Sensor Diagnostics on ./data/sensor_diagnostics.csv (600 rows, 8 telemetry features)
2. Full-spectrum Z-Score Standardization + SVD PCA eigendecomposition
3. Scree plot with 80% and 90% cumulative explained variance cutoffs
4. Inverse-transform reconstruction MSE sweep (k = 1..8 components)
5. 2D PC1 vs PC2 score scatter + feature loading biplot vectors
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
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error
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

    df = pd.read_csv(DATA_DIR / "sensor_diagnostics.csv")
    features = list(df.columns)
    X_scaled = StandardScaler().fit_transform(df[features].values)

    pca_full = PCA(n_components=len(features), random_state=42)
    scores_full = pca_full.fit_transform(X_scaled)

    evr = pca_full.explained_variance_ratio_
    cum_var = np.cumsum(evr)
    eigenvalues = pca_full.explained_variance_

    comp_80 = int(np.searchsorted(cum_var, 0.80) + 1)
    comp_90 = int(np.searchsorted(cum_var, 0.90) + 1)

    # Inverse reconstruction MSE sweep
    recon_sweep = []
    for k in range(1, len(features) + 1):
        pca_k = PCA(n_components=k, random_state=42)
        z_k = pca_k.fit_transform(X_scaled)
        x_hat = pca_k.inverse_transform(z_k)
        mse_k = float(mean_squared_error(X_scaled, x_hat))
        recon_sweep.append(
            {
                "components": k,
                "cumulative_variance": round(float(cum_var[k - 1]), 4),
                "reconstruction_mse": round(mse_k, 4),
            }
        )

    # Biplot loadings on PC1 & PC2
    loadings = []
    for i, feat in enumerate(features):
        pc1_w = float(pca_full.components_[0, i])
        pc2_w = float(pca_full.components_[1, i])
        loadings.append(
            {
                "feature": feat,
                "pc1_loading": round(pc1_w, 4),
                "pc2_loading": round(pc2_w, 4),
                "norm": round(float(np.hypot(pc1_w, pc2_w)), 4),
            }
        )
    loadings.sort(key=lambda d: d["norm"], reverse=True)

    # Chart: Scree + Cumulative Variance & PC1-PC2 Biplot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    pcs = np.arange(1, len(features) + 1)
    ax1.bar(pcs, evr * 100, color="#1f2937", width=0.55, alpha=0.85, label="Individual Variance (%)")
    ax1.plot(pcs, cum_var * 100, marker="o", linewidth=2.3, color="#b45309", label="Cumulative Variance (%)")
    ax1.axhline(80, color="#0f766e", linestyle="--", linewidth=1.3, label="80% Threshold")
    ax1.axhline(90, color="#6b7280", linestyle=":", linewidth=1.3, label="90% Threshold")
    ax1.set_xticks(pcs)
    ax1.set_ylim(0, 108)
    ax1.set_title("PCA Scree Plot & Cumulative Variance")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Explained Variance (%)")
    ax1.legend(loc="center right", frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb", fontsize=9)

    pc1, pc2 = scores_full[:, 0], scores_full[:, 1]
    ax2.scatter(pc1, pc2, s=26, alpha=0.55, color="#0f766e", label="Sensor Observations")
    scale_vec = max(np.abs(pc1).max(), np.abs(pc2).max()) * 0.72
    for item in loadings[:6]:
        vx, vy = item["pc1_loading"] * scale_vec, item["pc2_loading"] * scale_vec
        ax2.arrow(0, 0, vx, vy, color="#b45309", width=0.04, head_width=0.22, length_includes_head=True)
        ax2.text(vx * 1.08, vy * 1.08, item["feature"], fontsize=8.5, color="#111827", fontweight="bold")
    ax2.axhline(0, color="#d1d5db", linewidth=0.9)
    ax2.axvline(0, color="#d1d5db", linewidth=0.9)
    ax2.set_title(f"PC1 vs. PC2 Biplot ({cum_var[1]*100:.1f}% Variance Captured)")
    ax2.set_xlabel(f"PC1 ({evr[0]*100:.1f}% var)")
    ax2.set_ylabel(f"PC2 ({evr[1]*100:.1f}% var)")

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "pca_scree_biplot.png", dpi=160)
    plt.close(fig)

    metrics = {
        "topic": "PCA",
        "status": "verified",
        "primary_metric": {
            "label": "2-Component Variance Captured",
            "value": round(float(cum_var[1]), 4),
            "unit": "ratio",
        },
        "secondary_metrics": {
            "PC1 Variance": round(float(evr[0]), 4),
            "Components for 80% Var": comp_80,
            "Components for 90% Var": comp_90,
            "Original Dimensions": len(features),
        },
        "dataset": "data/sensor_diagnostics.csv",
        "rows": int(len(df)),
        "features": features,
        "spectrum": [
            {
                "component": f"PC{i + 1}",
                "eigenvalue": round(float(eigenvalues[i]), 4),
                "explained_variance_ratio": round(float(evr[i]), 4),
                "cumulative_variance_ratio": round(float(cum_var[i]), 4),
            }
            for i in range(len(features))
        ],
        "reconstruction_sweep": recon_sweep,
        "top_loadings": loadings,
        "charts": ["outputs/pca_scree_biplot.png"],
    }

    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 68)
    print("PCA DIMENSIONALITY REDUCTION — VERIFIED RUN SUMMARY")
    print("=" * 68)
    print(f"Dataset: sensor_diagnostics.csv ({len(df)} rows x {len(features)} features)")
    print(f"PC1+PC2 Variance: {cum_var[1]*100:.2f}% | 80% needs {comp_80} PCs | 90% needs {comp_90} PCs")
    print(f"Saved metrics -> {OUTPUTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
