# ML-Projects — Machine Learning Topic Repository & Showcase

A clean, self-contained Machine Learning repository organized by algorithm and engineering discipline. Each topic folder contains structured study notes (`README.md`), runnable Scikit-Learn scripts and/or notebooks, local datasets (`data/`), and verified evaluation outputs (`outputs/metrics.json` and Matplotlib figures), paired with an editorial React + Vite showcase UI in [`ui/`](./ui/).

---

## Repository Topic Index

| Topic Folder | Category | Script / Notebook | Dataset (`data/`) | Key Verified Metric |
| :--- | :--- | :--- | :--- | :--- |
| [`Linear Regression/`](./Linear%20Regression/) | Supervised · Regression | [`linear_regression.py`](./Linear%20Regression/linear_regression.py) | `housing_regression.csv` (500 rows) | **Test $R^2$ = 0.893** (RMSE \$28.85k) |
| [`Logistic Regression/`](./Logistic%20Regression/) | Supervised · Classification | [`logistic_regression.py`](./Logistic%20Regression/logistic_regression.py) | `loan_classification.csv` (500 rows) | **ROC-AUC = 0.9914** (Acc 94.0%) |
| [`KNN/`](./KNN/) | Supervised · Instance-Based | [`knn_classification.py`](./KNN/knn_classification.py) | `fruit_classification.csv` (80 rows) | **Test Accuracy = 100.0%** ($K=5$) |
| [`Decision Tree/`](./Decision%20Tree/) | Supervised · Tree Model | [`decision_tree.py`](./Decision%20Tree/decision_tree.py) | `loan_approval.csv` (120 rows) | **Test Accuracy = 96.7%** (depth=3) |
| [`Ensemble/`](./Ensemble/) | Supervised · Bagging & Boosting | [`ensemble_learning.py`](./Ensemble/ensemble_learning.py), [`04_Ensembles_and_Hyperparameter_Tuning.ipynb`](./Ensemble/04_Ensembles_and_Hyperparameter_Tuning.ipynb) | `heart_risk_patients.csv` (150 rows) + Breast Cancer | **Test Accuracy = 95.8%** (RF & Soft Voting) |
| [`K-Means Clustering/`](./K-Means%20Clustering/) | Unsupervised · Clustering | [`kmeans_clustering.py`](./K-Means%20Clustering/kmeans_clustering.py), [`20. Unsupervised Learning.ipynb`](./K-Means%20Clustering/20.%20Unsupervised%20Learning.ipynb) | `customer_segmentation.csv` (600 rows) | **Silhouette = 0.6342** (Scaled $K=4$) |
| [`PCA/`](./PCA/) | Unsupervised · Dimensionality | [`pca_dimensionality_reduction.py`](./PCA/pca_dimensionality_reduction.py) | `sensor_diagnostics.csv` (600 rows) | **87.7% Variance** in 2 PCs |
| [`General/`](./General/) | Foundations · Validation & Studios | [`model_evaluation_and_validation.py`](./General/model_evaluation_and_validation.py), Notebooks & FastAPI Studios | `housing_regression.csv`, `loan_classification.csv` | **5-Fold CV F1 = 0.9137** |

---

## Quick Start

### 1. Run Any Topic Script (Python)
Each topic folder is self-contained and reads from its local `data/` directory while saving results to `outputs/`:
```bash
# Run using the repository virtual environment
.\.venv\Scripts\python.exe "Linear Regression\linear_regression.py"
.\.venv\Scripts\python.exe "Logistic Regression\logistic_regression.py"
.\.venv\Scripts\python.exe "KNN\knn_classification.py"
.\.venv\Scripts\python.exe "Decision Tree\decision_tree.py"
.\.venv\Scripts\python.exe "Ensemble\ensemble_learning.py"
.\.venv\Scripts\python.exe "K-Means Clustering\kmeans_clustering.py"
.\.venv\Scripts\python.exe "PCA\pca_dimensionality_reduction.py"
.\.venv\Scripts\python.exe "General\model_evaluation_and_validation.py"
```

### 2. Sync & Launch the Interactive Web Showcase UI (`ui/`)
```bash
# Refresh manifest & charts from all topic folders
.\.venv\Scripts\python.exe scripts\build_manifest.py

# Start the React + Vite editorial showcase
cd ui
npm install
npm run dev
```

### 3. Preserved Interactive Studios (`General/`)
Full FastAPI + Chart.js workbenches are preserved inside [`General/`](./General/):
- [`General/ML-Supervised Learning/`](./General/ML-Supervised%20Learning/) — OLS/Ridge/Lasso, Logistic Thresholding, Leakage & VIF Studio
- [`General/ML-Unsupervised Learning/`](./General/ML-Unsupervised%20Learning/) — K-Means, PCA, Cluster Diagnostics & What-If Inference Studio
- [`General/supervised_workbench/`](./General/supervised_workbench/) — Static Supervised Learning Lab Workbench
