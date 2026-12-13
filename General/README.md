# General ML: Model Evaluation, Validation & Feature Engineering

## 1. Definition & Intuition
Choosing an algorithm is only half of Machine Learning; **trustworthy evaluation and leakage-free preprocessing** determine whether a model actually works in production. This module covers the foundational engineering discipline shared across every algorithm:

1. **Pick the Right Metric:** Accuracy misleads on imbalanced datasets (`DummyClassifier` trap); inspect Confusion Matrices, Precision, Recall, F1, and ROC-AUC (or MAE/RMSE/$R^2$ for regression).
2. **Prevent Data Leakage:** Any scaler, imputer, encoder, or feature selector fitted *before* `train_test_split` leaks test-set statistics into training and produces artificially optimistic scores.
3. **Measure Generalization Honest-Way:** Compare Train vs. Test error across model complexity (Bias-Variance U-curve) and validate with $K$-fold Cross-Validation wrapped in Scikit-Learn `Pipeline` + `ColumnTransformer`.

---

## 2. Core Mechanics & Key Patterns

### Leakage-Free `ColumnTransformer` + `Pipeline`
```python
preprocessor = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
model_pipe = Pipeline([("prep", preprocessor), ("clf", LogisticRegression())])
```
When passed into `cross_val_score(model_pipe, X_train, y_train, cv=5)`, every CV fold fits imputers, scalers, and encoders strictly inside its 4 training folds and evaluates cleanly on the held-out fold.

### Bias-Variance Trade-off
$$\text{Total Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible Noise}$$
- **High Bias (Underfitting):** Model too simple (e.g., degree 1 on curved data); both train and test errors are high.
- **High Variance (Overfitting):** Model memorizes noise (e.g., degree 8 polynomial or unconstrained tree); train error is near zero while test error spikes.

---

## 3. Directory Contents & Preserved Workbenches

- [`model_evaluation_and_validation.py`](./model_evaluation_and_validation.py) — Standalone verification script executing Stratified vs. Random split checks, Fit-Before-Split Leakage Audit, Dummy Accuracy Trap, Polynomial Bias-Variance Sweep (`degree = 1..8`), and a mixed-type `ColumnTransformer` Pipeline.
- [`21. Model Evaluation, Validation _ Feature Engineering.ipynb`](./21.%20Model%20Evaluation,%20Validation%20_%20Feature%20Engineering.ipynb) — Companion notebook on evaluation rulers, leakage traps, and pipelines.
- [`19_Supervised_Learning_Regression_and_Classification (1) (1).ipynb`](./19_Supervised_Learning_Regression_and_Classification%20(1)%20(1).ipynb) — End-to-end masterclass notebook covering 5 core supervised algorithms.
- [`ML-Supervised Learning/`](./ML-Supervised%20Learning/) — Full FastAPI + Chart.js Supervised Learning Studio (`app.py`, `demo_cli.py`, `supervised_engine/`).
- [`ML-Unsupervised Learning/`](./ML-Unsupervised%20Learning/) — Full FastAPI + Chart.js Unsupervised Learning Studio (`app.py`, `demo_cli.py`, `unsupervised_engine/`).
- [`supervised_workbench/`](./supervised_workbench/) — Standalone static HTML/JS supervised lab workbench (`supervised_learning_lab.py`, `NOTES.md`).
- [`data/`](./data/) — Local copies of `housing_regression.csv` and `loan_classification.csv`.
- `outputs/` — Stores `metrics.json` and `validation_diagnostics.png`.

---

## 4. Run Command
```bash
# From the repository root
.\.venv\Scripts\python.exe "General\model_evaluation_and_validation.py"

# Or from inside this folder
python model_evaluation_and_validation.py
```
