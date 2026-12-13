# Ensemble Learning & Hyperparameter Tuning

## 1. Definition & Intuition
**Ensemble Learning** combines predictions from multiple individual models ("weak" or high-variance learners) so the collective committee achieves stronger generalization and lower error than any single model alone. Just as a panel of independent doctors outperforms a single opinion, ensembles cancel out individual blind spots:

- **Bagging (Random Forest):** Trains many deep decision trees in parallel on bootstrap samples with random feature subsets, then averages or takes a majority vote to **slash variance**.
- **Boosting (Gradient Boosting):** Trains shallow trees sequentially where each new tree learns to correct the residual errors of the previous ensemble, systematically **reducing bias**.
- **Voting Ensembles:** Blends diverse model families (e.g., Logistic Regression + Random Forest + Gradient Boosting) via hard votes or averaged probabilities (`voting="soft"`).

---

## 2. Core Mechanics & Key Formulas

### Bagging & Random Forest
$$\hat{f}_{\text{RF}}(x) = \frac{1}{B} \sum_{b=1}^{B} T_b(x)$$
Each tree $T_b$ sees a bootstrap sample (~63.2% unique rows) and considers only $\sqrt{p}$ random features per split, decorrelating tree errors.

### Gradient Boosting (Additive Stagewise Optimization)
$$F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)$$
- $\eta$ (`learning_rate`): Shrinkage step size (smaller $\eta$ like `0.05` with more trees prevents overfitting).
- $h_m(x)$: Shallow tree fitted to the negative gradient (pseudo-residuals) of the loss function.

### Hyperparameter Search (Cross-Validated on Train Only)
- **`GridSearchCV`:** Exhaustively tests every parameter combination across $K$ folds.
- **`RandomizedSearchCV`:** Samples $N$ combinations from parameter distributions — reaches near-optimal settings much faster in large search spaces.
- **Golden Rule:** Never tune hyperparameters on the test set; always fit search CV on `X_train` only.

---

## 3. When to Use & Trade-offs

| Aspect | Details |
| :--- | :--- |
| **Strengths** | State-of-the-art accuracy on structured tabular data, handles non-linearities and missing/unscaled numeric features (tree ensembles), provides feature importance rankings. |
| **Limitations** | Slower training/inference and less transparent than a single shallow tree or linear model; Gradient Boosting overfits if `learning_rate` or `n_estimators` is too aggressive. |
| **Key Tuning Knobs** | Random Forest: `n_estimators`, `max_depth`, `max_features`. Gradient Boosting: `learning_rate`, `n_estimators`, `max_depth`, `subsample`. |
| **Real-World Uses** | Fraud detection, credit underwriting, churn prediction, medical diagnostics, tabular Kaggle/production systems. |

---

## 4. Code Walkthrough & How to Run

### Files in This Folder
- [`ensemble_learning.py`](./ensemble_learning.py) — Benchmarks Single Tree vs. Random Forest vs. Gradient Boosting vs. Soft Voting on Heart Risk and Breast Cancer datasets, runs `GridSearchCV` and `RandomizedSearchCV`, and fits a Car Resale `RandomForestRegressor`.
- [`04_Ensembles_and_Hyperparameter_Tuning.ipynb`](./04_Ensembles_and_Hyperparameter_Tuning.ipynb) — Companion interactive notebook covering Bagging, Boosting, Voting, Leakage traps, and Hyperparameter Tuning.
- [`data/heart_risk_patients.csv`](./data/heart_risk_patients.csv) — 150 patient health records (`Age`, `Cholesterol`, `Blood_Pressure`, `BMI`, `Heart_Risk`).
- `outputs/` — Stores `metrics.json` and `ensemble_comparison.png`.

### Run Command
```bash
# From the repository root
.\.venv\Scripts\python.exe "Ensemble\ensemble_learning.py"

# Or from inside this folder
python ensemble_learning.py
```
