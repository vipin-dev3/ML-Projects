# Supervised Machine Learning Reference Notes

**Scope:** Regression and Classification Foundations (`Linear Regression`, `Logistic Regression`, `K-Nearest Neighbors`, `Decision Trees`, `Random Forests`)  
**Executable Script:** `supervised_learning_lab.py`  
**Original Notebook:** `19_Supervised_Learning_Regression_and_Classification (1) (1).ipynb`

---

## 1. Core Concepts of Supervised Learning

Supervised learning trains a model on labeled historical examples where each input observation $X$ (features) is paired with a known outcome $y$ (target label). Once trained, the model maps new, unseen feature vectors to predicted outcomes.

- **Features ($X$):** Measurable input variables (e.g., study hours, fruit weight, credit score, blood pressure). Always represented as a 2D matrix of shape `(n_samples, n_features)`.
- **Target ($y$):** The outcome variable to predict. Represented as a 1D vector of length `n_samples`.
- **Train / Test Split:** Holding out 20%–30% of data as an unseen test set prevents memorizing noise and measures real-world generalization.

### Regression vs. Classification

| Dimension | Regression | Classification |
| :--- | :--- | :--- |
| **Output Type** | Continuous numerical quantity | Discrete category, class, or probability |
| **Core Question** | "How much?" or "How many?" | "Which group?" or "Yes or No?" |
| **Examples** | Exam score, house price, resale value | Pass/Fail, fruit species, loan approval, heart risk |
| **Primary Metrics** | MAE, MSE, RMSE, $R^2$ | Accuracy, Precision, Recall, F1, Confusion Matrix |
| **Covered Algorithms** | Linear Regression, Decision Tree Regressor, Random Forest Regressor | Logistic Regression, KNN, Decision Tree Classifier, Random Forest Classifier |

---

## 2. Algorithm 1 — Linear Regression

### Intuition
Fits a straight line through paired feature-target observations so that the sum of squared vertical residuals (actual minus predicted) is minimized.

### Mathematical Formulation
$$y = m \cdot x + c$$

- **$m$ (Slope / Coefficient):** Expected change in target $y$ for a 1-unit increase in feature $x$.
- **$c$ (Intercept / Bias):** Baseline prediction when $x = 0$.
- **Multivariate Generalization:** $\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_p x_p + b$.

### Evaluation Metrics
- **MAE (Mean Absolute Error):** $\frac{1}{n}\sum |y_i - \hat{y}_i|$ — average error magnitude in original units.
- **RMSE (Root Mean Squared Error):** $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ — penalizes larger errors more heavily than MAE.
- **$R^2$ (Coefficient of Determination):** Proportion of variance in $y$ explained by the model (1.0 is a perfect fit).

### Strengths & Pitfalls
- **Strengths:** Fast, closed-form/convex optimization, directly interpretable coefficients.
- **Pitfalls:** Assumes linear relationships; sensitive to extreme outliers; cannot capture curved trends without feature engineering (e.g., polynomial features).

---

## 3. Algorithm 2 — Logistic Regression

### Intuition
Despite its name, Logistic Regression is a **classification** algorithm. Instead of predicting unbounded numbers like $-2.5$ or $+5.8$, it passes the linear score $z = w \cdot x + b$ through the **Sigmoid function** to produce a calibrated probability in $(0, 1)$.

### Mathematical Formulation
$$z = w \cdot x + b, \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

- **Decision Rule (Default Threshold = 0.50):**
  - If $\sigma(z) \ge 0.50$ $\rightarrow$ Predict Class `1` (Positive / Pass).
  - If $\sigma(z) < 0.50$ $\rightarrow$ Predict Class `0` (Negative / Fail).
- **Decision Boundary:** Occurs where $z = 0$, i.e., $x = -b / w$ in 1D.

### Evaluation Metrics
- **Confusion Matrix:** Breaks predictions into True Negatives (TN), False Positives (FP), False Negatives (FN), and True Positives (TP).
- **Accuracy:** $\frac{TP + TN}{TP + TN + FP + FN}$ — useful when classes are balanced.
- **Precision:** $\frac{TP}{TP + FP}$ — of predicted positives, how many are truly positive.
- **Recall (Sensitivity):** $\frac{TP}{TP + FN}$ — of actual positives, how many were detected.

### Strengths & Pitfalls
- **Strengths:** Outputs meaningful probabilities; fast baseline for binary classification; low variance.
- **Pitfalls:** Assumes a linear decision boundary in feature space; can underperform when classes are separated by complex non-linear curves.

---

## 4. Algorithm 3 — K-Nearest Neighbors (KNN)

### Intuition
A distance-based, non-parametric ("lazy") learner. It stores the training dataset and classifies a new query point by finding the $K$ closest training examples and taking a majority vote.

### Distance Metric (Euclidean)
$$d(p, q) = \sqrt{\sum_{j=1}^{m} (q_j - p_j)^2}$$

### Critical Practical Rules
1. **Feature Scaling is Mandatory:** Features on large numeric scales (e.g., Weight in grams: 100–170 vs. Length in cm: 6–21) will dominate distance calculations unless standardized via `StandardScaler` ($z = \frac{x - \mu}{\sigma}$). Always fit the scaler **only on `X_train`**, then transform `X_test` and new queries to avoid data leakage.
2. **Choosing $K$:**
   - Small $K$ (e.g., $K = 1$): High variance, sensitive to noisy points.
   - Large $K$: Smoother boundary, higher bias, may blur class borders.
   - Prefer **odd values** ($K = 3, 5, 7$) for binary classification to avoid tie votes.

### Strengths & Pitfalls
- **Strengths:** Simple, naturally captures non-linear decision boundaries, zero training cost.
- **Pitfalls:** Slow inference on large datasets ($O(N)$ per query); degrades in high dimensions (curse of dimensionality); requires careful feature scaling.

---

## 5. Algorithm 4 — Decision Tree

### Intuition
Builds an explicit hierarchy of binary threshold questions (e.g., `Credit_Score <= 665`) that partition the feature space into pure regions.

### Tree Anatomy
- **Root Node:** Top-most split that yields the greatest reduction in impurity.
- **Internal Nodes:** Intermediate conditional branches.
- **Leaf Nodes:** Terminal predictions (majority class for Classifier; sample mean for Regressor).

### Impurity Criteria
- **Gini Impurity (Classifier default):** $G = 1 - \sum_{k} p_k^2$ (0 indicates a completely pure node).
- **MSE / Variance Reduction (Regressor default):** Splits minimize within-leaf squared error.

### Controlling Overfitting
Unconstrained trees memorize training records until every leaf has 1 sample. Regularize using:
- `max_depth` (e.g., `max_depth=3`)
- `min_samples_split` / `min_samples_leaf`

### Strengths & Pitfalls
- **Strengths:** Transparent rule flowchart; handles non-linear interactions; requires no feature scaling.
- **Pitfalls:** High variance (small data changes can alter the whole tree); prone to overfitting without depth limits; Regression trees produce piecewise-constant step predictions and cannot extrapolate beyond training target range.

---

## 6. Algorithm 5 — Random Forest

### Intuition
An ensemble of many independent Decision Trees (commonly 100+) trained with **Bootstrap Aggregating (Bagging)** and **random feature subsampling** at every split. Final predictions aggregate across the entire ensemble:
- **Classifier:** Majority vote (and class vote proportions via `predict_proba`).
- **Regressor:** Mean prediction across all trees.

### Why Diversity Works
1. **Row Subsampling (Bootstrap):** Each tree trains on a random sample with replacement, making individual trees uncorrelated.
2. **Feature Subsampling:** Each split considers only a random subset of features, preventing one dominant feature from making all trees identical.
3. **Variance Reduction:** Averaging many low-bias, high-variance trees sharply reduces overfitting while preserving predictive power.
4. **Feature Importance:** Quantifies how much each feature reduces impurity across all trees (normalized to sum to 1.0).

### Strengths & Pitfalls
- **Strengths:** Strong out-of-the-box accuracy on tabular data; robust to outliers and noise; provides feature importance rankings; no scaling required.
- **Pitfalls:** Less interpretable than a single shallow tree; larger memory footprint and slower inference than linear models.

---

## 7. Algorithm Selection Cheat Sheet

| Algorithm | Task Type | Scaling Required? | Key Hyperparameters | Best Used When |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Regression** | Regression | Recommended for regularization | `fit_intercept` | Target varies linearly with features; interpretability is critical |
| **Logistic Regression** | Classification | Recommended | `C` (regularization), `max_iter` | Fast binary/multiclass baseline; calibrated probabilities needed |
| **K-Nearest Neighbors** | Classification / Regression | **Mandatory** (`StandardScaler`) | `n_neighbors` ($K$), `weights`, `metric` | Small-to-medium datasets with local cluster structure |
| **Decision Tree** | Classification / Regression | No | `max_depth`, `min_samples_leaf`, `criterion` | Stakeholder-readable business rules and visual flowcharts required |
| **Random Forest** | Classification / Regression | No | `n_estimators`, `max_depth`, `max_features` | Tabular data requiring high accuracy and robustness without heavy tuning |

---

## 8. Running the Program Locally

```powershell
# Run the complete ML pipeline (generates console metrics, PNG charts, and JSON results)
.\.venv\Scripts\python.exe supervised_learning_lab.py
```

Generated outputs:
- `assets/charts/01_linear_regression.png`
- `assets/charts/02_logistic_regression.png`
- `assets/charts/03_knn_classification.png`
- `assets/charts/04_decision_tree.png`
- `assets/charts/05_random_forest.png`
- `data/results.json`
