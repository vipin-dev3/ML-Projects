# K-Nearest Neighbors (KNN)

## 1. Definition & Intuition
**K-Nearest Neighbors (KNN)** is a non-parametric, distance-based ("lazy") supervised learning algorithm. Rather than learning explicit weights during training, KNN stores the training examples in memory. When asked to classify a new query point, it measures the distance from the query to all training points, finds the **$K$ closest neighbors**, and predicts the **majority vote** among them (or the mean for regression).

Intuitively: *"Tell me who your $K$ closest neighbors are, and I will tell you what class you belong to."*

---

## 2. Core Mechanics & Key Formulas

### Distance Metrics
- **Euclidean Distance ($L_2$, default):**
  $$d(p, q) = \sqrt{\sum_{j=1}^{m} (q_j - p_j)^2}$$
- **Manhattan Distance ($L_1$):**
  $$d_1(p, q) = \sum_{j=1}^{m} |q_j - p_j|$$

### Mandatory Feature Scaling (Z-Score Standardization)
Because KNN relies directly on geometric distance, a feature measured in hundreds (e.g., `Weight_grams`: 100–170) will overwhelm a feature measured in tens (e.g., `Length_cm`: 6–21) unless standardized:
$$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
Always fit `StandardScaler` **exclusively on `X_train`** inside a `Pipeline` to prevent data leakage.

### Choosing $K$
- **Small $K$ (e.g., $K = 1$):** Flexible, jagged boundary; high variance and sensitive to noisy points.
- **Large $K$:** Smooth boundary; higher bias and may absorb minority clusters.
- **Odd $K$ ($3, 5, 7, \dots$):** Preferred in binary classification to avoid tie votes.

---

## 3. When to Use & Trade-offs

| Aspect | Details |
| :--- | :--- |
| **Strengths** | Zero assumptions about data distribution, naturally models non-linear decision boundaries, trivial to update with new examples. |
| **Limitations** | Slow inference ($O(N \cdot d)$ distance checks per query) on large datasets; suffers severely from the **Curse of Dimensionality** in high-dimensional spaces. |
| **Key Requirements** | Mandatory feature scaling, removal of irrelevant/noisy features, and tuning $K$ via cross-validation. |
| **Real-World Uses** | Recommender similarity search, anomaly detection, handwriting/digit matching, small-to-medium tabular baselines. |

---

## 4. Code Walkthrough & How to Run

### Files in This Folder
- [`knn_classification.py`](./knn_classification.py) — Compares unscaled vs. `StandardScaler` KNN (`K=5`) on fruit classification, runs a 5-fold CV odd-$K$ sweep (`K = 1..15`), inspects the 5 nearest neighbors for a mystery fruit (`145g, 8.5cm`), and plots the 2D decision boundary.
- [`data/fruit_classification.csv`](./data/fruit_classification.csv) — 80 labeled fruit observations (`Weight_grams`, `Length_cm`, `Fruit_Type`, `Fruit_Name`).
- `outputs/` — Stores `metrics.json` and `knn_decision_boundary.png`.

### Run Command
```bash
# From the repository root
.\.venv\Scripts\python.exe "KNN\knn_classification.py"

# Or from inside this folder
python knn_classification.py
```
