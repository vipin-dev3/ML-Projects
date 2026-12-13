# Supervised Learning Studio: Regression & Classification

**Port:** `8170` | **Stack:** FastAPI + Scikit-Learn + Chart.js

---

## 1. Overview
Interactive workbench and CLI for supervised learning workflows:
- **Linear, Ridge (L2) & Lasso (L1) Regression:** Standardized scikit-learn pipelines with mathematically consistent unscaled coefficients, residual diagnostics, leverage-adjusted 95% prediction intervals, and alpha regularization sweeps.
- **Logistic Regression & Thresholding:** Binary classification with live decision threshold tuning (`0.05` to `0.95`), ROC/PR curves, threshold trade-off profiles, odds ratios, and log-odds waterfall explanations.
- **Split Validation & Leakage Diagnostics:** Random vs. stratified sampling comparison, fit-before-split `StandardScaler` leakage audit, and synthetic polynomial bias-variance sweeps.
- **Model Interpretability & Dataset Explorer:** Auxiliary regression Variance Inflation Factor (VIF) audit, Pearson correlation heatmap, 1D partial dependence curves, and descriptive dataset statistics.

---

## 2. Directory Layout

```text
ML-Supervised Learning/
├── app.py                                   # FastAPI server & REST API (Port 8170)
├── demo_cli.py                              # Terminal CLI runner
├── run.sh                                   # Unix launch script
├── requirements.txt                         # Python dependencies
├── data/
│   ├── housing_regression.csv               # 500 rows, 6 features, target: price_thousands
│   └── loan_classification.csv              # 500 rows, 7 features, target: default_risk
├── supervised_engine/
│   ├── __init__.py                          # Package exports
│   ├── datasets.py                          # Shared dataset registry & summary helpers
│   ├── regression_engine.py                 # OLS, Ridge, Lasso, intervals & alpha sweeps
│   ├── classification_engine.py             # Logistic regression, ROC/PR & threshold sweeps
│   ├── split_validation_engine.py           # Split comparison, leakage & bias-variance
│   └── interpretation_engine.py             # VIF, correlation matrix & partial dependence
├── static/
│   ├── css/style.css                        # Light & dark workbench theme
│   └── js/main.js                           # Client state, API helpers & Chart.js plots
└── templates/
    └── index.html                           # 6-tab studio UI
```

---

## 3. Running Locally

### Web Dashboard
```bash
# Windows / Cross-platform
python -m uvicorn app:app --host 0.0.0.0 --port 8170

# Linux / macOS
./run.sh
```
Open `http://localhost:8170` (or `http://localhost:8170/docs` for Swagger API docs).

### Terminal CLI
```bash
python demo_cli.py --all
python demo_cli.py --regression --algorithm ridge --alpha 2.5
python demo_cli.py --classification --threshold 0.35
python demo_cli.py --split --leakage --bias-variance --interpret
```
