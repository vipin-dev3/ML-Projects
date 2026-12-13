# Linear Regression (OLS, Ridge & Lasso)

## 1. Definition & Intuition
**Linear Regression** is a supervised machine learning algorithm that predicts a **continuous numerical outcome** by fitting the best straight line (in 1D) or hyperplane (in multi-feature space) through historical observations. Conceptually, it models the target $y$ as a weighted sum of input features plus a baseline intercept, choosing weights that minimize the squared vertical distance between actual values and predictions.

When features are correlated (multicollinearity) or numerous, **Regularized Linear Regression** adds a penalty term to the loss function:
- **Ridge Regression (L2):** Shrinks large coefficients smoothly toward zero without eliminating them.
- **Lasso Regression (L1):** Shrinks coefficients and can force weak feature weights to **exactly zero**, performing automatic feature selection.

---

## 2. Core Mechanics & Key Formulas

### Linear Model Equation
$$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p$$
- $\beta_0$: Intercept (predicted target when all standardized or raw features equal 0).
- $\beta_j$: Slope / feature weight — expected change in $\hat{y}$ per 1-unit increase in $x_j$ holding other features constant.

### Objective Functions
- **Ordinary Least Squares (OLS):**
  $$\min_{\beta} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
- **Ridge (L2):**
  $$\min_{\beta} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} \beta_j^2$$
- **Lasso (L1):**
  $$\min_{\beta} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} |\beta_j|$$

### Evaluation Metrics
- **MAE (Mean Absolute Error):** $\frac{1}{n}\sum |y_i - \hat{y}_i|$ — average error in original target units.
- **RMSE (Root Mean Squared Error):** $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ — penalizes large outlier errors more strongly.
- **$R^2$ (Coefficient of Determination):** Proportion of target variance explained by the model ($1.0$ = perfect fit).

---

## 3. When to Use & Trade-offs

| Aspect | Details |
| :--- | :--- |
| **Strengths** | Fast convex optimization, directly interpretable coefficients, strong baseline for tabular regression, low variance. |
| **Limitations** | Assumes linear relationship between features and target; sensitive to outliers; cannot model non-linear curves without polynomial/interaction features. |
| **Key Assumptions** | Linearity, independent residuals, homoscedasticity (constant error variance), low multicollinearity (check VIF), and **feature scaling (`StandardScaler`)** before Ridge/Lasso. |
| **Real-World Uses** | Real-estate price estimation, demand forecasting, revenue attribution, medical dosage modeling. |

---

## 4. Code Walkthrough & How to Run

### Files in This Folder
- [`linear_regression.py`](./linear_regression.py) — Runs a 1D Exam Score demo plus a multivariate Housing Price pipeline (`StandardScaler` + OLS / Ridge / Lasso), 5-fold cross-validation, unscaled coefficient recovery, and an $\alpha$ regularization sweep.
- [`data/housing_regression.csv`](./data/housing_regression.csv) — 500 housing records with 6 features (`square_feet`, `bedrooms`, `bathrooms`, `distance_miles`, `school_rating`, `age_years`) predicting `price_thousands`.
- `outputs/` — Stores `metrics.json`, `linear_regression_fit.png`, and `regularization_sweep.png`.

### Run Command
```bash
# From the repository root (using the project virtual environment)
.\.venv\Scripts\python.exe "Linear Regression\linear_regression.py"

# Or from inside this folder
python linear_regression.py
```
