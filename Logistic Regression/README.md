# Logistic Regression & Decision Thresholding

## 1. Definition & Intuition
Despite its name, **Logistic Regression** is a supervised **classification** algorithm used to predict discrete categories (typically binary: `0` vs. `1`, Pass vs. Fail, Solvent vs. Default). Instead of predicting an unbounded number, it computes a linear score (log-odds) and squeezes it through the **Sigmoid function** into a calibrated probability strictly between `0` and `1`.

Think of it as a soft decision switch: far negative scores map near `0%` probability, `z = 0` sits right at `50%`, and far positive scores approach `100%`.

---

## 2. Core Mechanics & Key Formulas

### Linear Score & Sigmoid Activation
$$z = \beta_0 + \beta_1 x_1 + \dots + \beta_p x_p, \qquad \hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

### Log-Odds & Odds Ratios
$$\ln\left(\frac{p}{1 - p}\right) = z \implies \text{Odds Ratio}_j = e^{\beta_j}$$
- If $\text{OR}_j > 1$, increasing feature $x_j$ raises the odds of the positive class; if $\text{OR}_j < 1$, it lowers the odds.

### Loss Function (Binary Cross-Entropy / Log Loss)
$$\mathcal{L} = -\frac{1}{n} \sum_{i=1}^{n} \Big[y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i)\Big]$$

### Classification Metrics & Thresholding
- **Decision Rule:** Predict `1` if $\hat{p} \ge \tau$ (default $\tau = 0.50$). Lowering $\tau$ increases **Recall** at the expense of **Precision**.
- **Precision:** $\frac{TP}{TP + FP}$ | **Recall (Sensitivity):** $\frac{TP}{TP + FN}$ | **ROC-AUC:** Threshold-independent ranking quality across all $\tau \in [0, 1]$.

---

## 3. When to Use & Trade-offs

| Aspect | Details |
| :--- | :--- |
| **Strengths** | Outputs well-calibrated probabilities, fast to train, interpretable via odds ratios, supports L1/L2 regularization (`C` parameter). |
| **Limitations** | Assumes a linear decision boundary in log-odds space; struggles with complex non-linear interactions unless engineered. |
| **Key Assumptions** | Independence of observations, minimal multicollinearity, **feature scaling** for regularized solvers, and **stratified splitting** when classes are imbalanced. |
| **Real-World Uses** | Credit default scoring, fraud detection, medical risk triage, email spam filtering, churn propensity. |

---

## 4. Code Walkthrough & How to Run

### Files in This Folder
- [`logistic_regression.py`](./logistic_regression.py) — Runs a 1D Exam Pass/Fail Sigmoid demo plus a full Loan Default Risk `Pipeline(StandardScaler -> LogisticRegression)` with ROC-AUC, PR-AUC, Confusion Matrix, Odds Ratios, and a probability threshold sweep (`0.25`–`0.70`).
- [`data/loan_classification.csv`](./data/loan_classification.csv) — 500 borrower records with 7 features (`age`, `income_thousands`, `credit_score`, `debt_to_income`, `employment_years`, `loan_amount_thousands`, `prior_defaults`) predicting `default_risk`.
- `outputs/` — Stores `metrics.json`, `logistic_roc_confusion.png`, and `logistic_sigmoid_curve.png`.

### Run Command
```bash
# From the repository root
.\.venv\Scripts\python.exe "Logistic Regression\logistic_regression.py"

# Or from inside this folder
python logistic_regression.py
```
