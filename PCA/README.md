# Principal Component Analysis (PCA)

## 1. Definition & Intuition
**Principal Component Analysis (PCA)** is an **unsupervised dimensionality reduction** technique that compresses many correlated features into a smaller set of uncorrelated synthetic axes called **Principal Components (PCs)** while preserving as much variance (information) as possible.

Imagine taking a 3D photograph of a sculpture: PCA finds the exact camera angle (PC1) where the sculpture looks widest and most informative, then the perpendicular angle (PC2) capturing the next largest spread.

---

## 2. Core Mechanics & Key Formulas

### Step-by-Step Pipeline
1. **Standardize Features:** Center to mean 0 and unit variance (`StandardScaler`), because PCA maximizes variance and raw units (RPM vs. Voltage) would distort directions.
2. **Covariance / SVD Decomposition:** Factorize standardized matrix $Z = U \Sigma V^T$ (or eigendecompose covariance matrix $C = \frac{1}{n-1} Z^T Z$).
3. **Orthogonal Principal Components:** Columns of $V$ are orthonormal **loadings** ($v_k$) ordered by eigenvalue $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p$.
4. **Projection:**
   $$Z_{\text{reduced}} = Z V_k$$

### Key Diagnostics
- **Explained Variance Ratio:**
  $$\text{EVR}_j = \frac{\lambda_j}{\sum_{m=1}^{p} \lambda_m}$$
- **Cumulative Variance Threshold:** Choose minimum $k$ such that $\sum_{j=1}^k \text{EVR}_j \ge 0.80$ or $0.90$.
- **Reconstruction Error (MSE):**
  $$\text{MSE}_k = \frac{1}{n \cdot p} \|Z - Z_{\text{reduced}} V_k^T\|_F^2$$

---

## 3. When to Use & Trade-offs

| Aspect | Details |
| :--- | :--- |
| **Strengths** | Eliminates multicollinearity, accelerates downstream training, filters high-frequency sensor noise, enables 2D/3D visualization of high-dimensional data. |
| **Limitations** | Principal components are linear combinations of all features (harder to interpret than raw features); captures only linear variance structure. |
| **Key Requirements** | Always apply **`StandardScaler` before PCA** unless all features share identical physical units; fit PCA **only on `X_train`** in supervised pipelines. |
| **Real-World Uses** | Industrial sensor telemetry compression, noise filtering, visualization/biplots, preprocessing before K-Means or linear models. |

---

## 4. Code Walkthrough & How to Run

### Files in This Folder
- [`pca_dimensionality_reduction.py`](./pca_dimensionality_reduction.py) — Runs full-spectrum PCA on 8-channel industrial telemetry, identifies 80% and 90% variance component counts, sweeps inverse-reconstruction MSE across `k = 1..8`, and plots Scree + PC1/PC2 Biplot vectors.
- [`data/sensor_diagnostics.csv`](./data/sensor_diagnostics.csv) — 600 machinery telemetry records across 8 features (`vibration_hz`, `temperature_c`, `pressure_psi`, `voltage_v`, `current_a`, `rotational_speed_rpm`, `oil_viscosity_cst`, `acoustic_db`).
- `outputs/` — Stores `metrics.json` and `pca_scree_biplot.png`.

### Run Command
```bash
# From the repository root
.\.venv\Scripts\python.exe "PCA\pca_dimensionality_reduction.py"

# Or from inside this folder
python pca_dimensionality_reduction.py
```
