# K-Means Clustering

## 1. Definition & Intuition
**K-Means Clustering** is an **unsupervised** machine learning algorithm that partitions unlabeled observations into $K$ distinct, non-overlapping groups (clusters). Because there are no target labels $y$, K-Means discovers structure automatically by grouping points that sit close together in feature space around $K$ learned center points called **centroids**.

Think of it as placing $K$ pins on a map and iteratively adjusting each pin to the center of the neighborhood assigned to it until nothing moves.

---

## 2. Core Mechanics & Key Formulas

### Lloyd's Iterative Algorithm (`k-means++` Initialization)
1. **Initialize** $K$ centroids (using `k-means++` to spread initial centers apart).
2. **Assign Step:** Assign every point $x_i$ to its nearest centroid using Euclidean distance:
   $$c_i = \arg\min_{k \in \{1,\dots,K\}} \|x_i - \mu_k\|_2^2$$
3. **Update Step:** Recompute each centroid as the mean of points assigned to it:
   $$\mu_k = \frac{1}{|C_k|} \sum_{x_i \in C_k} x_i$$
4. **Repeat** until centroids stabilize or `max_iter` is reached.

### Objective Function: Inertia (Within-Cluster Sum of Squares / WCSS)
$$J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - \mu_k\|_2^2$$

### Choosing $K$ & Evaluating Unlabeled Clusters
- **Elbow Method:** Plot Inertia vs. $K$ and locate the "knee" where marginal drop slows down.
- **Silhouette Score $\in [-1, +1]$:** Measures how tightly a point fits its own cluster ($a$) vs. the nearest neighboring cluster ($b$): $s = \frac{b - a}{\max(a, b)}$ (higher is better).
- **Davies-Bouldin Index:** Average similarity between clusters (lower is better).

---

## 3. When to Use & Trade-offs

| Aspect | Details |
| :--- | :--- |
| **Strengths** | Fast, scales well to large datasets ($O(n \cdot K \cdot d)$ per iteration), simple to interpret via cluster centroid personas. |
| **Limitations** | Must specify $K$ upfront; assumes spherical, roughly equal-sized clusters; sensitive to outliers; struggles with crescent/non-convex shapes. |
| **Critical Requirement** | **Feature Scaling (`StandardScaler`) is mandatory** — without Z-score standardization, high-magnitude features (like income in thousands) completely dominate distance over small-scale features (like return rate %). |
| **Real-World Uses** | Customer segmentation, anomaly grouping, image color quantization, document topic clustering. |

---

## 4. Code Walkthrough & How to Run

### Files in This Folder
- [`kmeans_clustering.py`](./kmeans_clustering.py) — Benchmarks Unscaled vs. Z-Score Standardized K-Means (`K=4`), sweeps `K = 2..9` for Elbow & Silhouette curves, profiles cluster centroids, and saves visualizations.
- [`20. Unsupervised Learning.ipynb`](./20.%20Unsupervised%20Learning.ipynb) — Companion notebook introducing K-Means Clustering and PCA on Iris data.
- [`data/customer_segmentation.csv`](./data/customer_segmentation.csv) — 600 retail customer records across 7 behavioral features (`annual_income_k`, `spending_score_1_100`, `purchase_frequency_monthly`, `avg_order_value_usd`, `return_rate_pct`, `tenure_months`, `loyalty_points_k`).
- `outputs/` — Stores `metrics.json` and `kmeans_elbow_clusters.png`.

### Run Command
```bash
# From the repository root
.\.venv\Scripts\python.exe "K-Means Clustering\kmeans_clustering.py"

# Or from inside this folder
python kmeans_clustering.py
```
