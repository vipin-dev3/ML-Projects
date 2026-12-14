# ML-Projects

**A self-contained Machine Learning topic repository with verified Scikit-Learn pipelines, structured study notes, and an editorial React showcase UI.**

[![CI](https://github.com/vipin-dev3/ML-Projects/actions/workflows/ci.yml/badge.svg)](https://github.com/vipin-dev3/ML-Projects/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e?style=flat-square)](./LICENSE)
![Version](https://img.shields.io/badge/version-v0.1.0-b45309?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12%20|%203.13%20|%203.14-111827?style=flat-square)
![React](https://img.shields.io/badge/UI-React%2018%20%2B%20Vite%206-111827?style=flat-square)

---

## What Does It Do?

Machine learning study repos often end up as scattered notebooks with broken relative paths, unverified outputs, and no clean way to review theory alongside results. **ML-Projects** organizes 8 core ML topics into uniform, self-contained directories—each pairing clear study notes (`README.md`), runnable Scikit-Learn pipelines, local CSV datasets (`data/`), and verified evaluation artifacts (`outputs/metrics.json` + plots)—surfaced through a fast light-mode React showcase UI ([`ui/`](./ui/)).

![ML-Projects Editorial Showcase UI](./docs/ui-showcase.png)

### Key Features
- **8 Verified Topic Pipelines:** Linear Regression (OLS/Ridge/Lasso), Logistic Regression, KNN, Decision Tree, Ensemble & Tuning, K-Means Clustering, PCA, and General Validation & Pipelines.
- **Reproducible Local Execution:** Every script resolves paths relative to `Path(__file__).resolve().parent`, writes structured JSON metrics (`outputs/metrics.json`), and exports clean light-mode Matplotlib figures.
- **Interactive Showcase UI (`ui/`):** Filterable directory sidebar, KaTeX-rendered study notes, syntax-highlighted Python/notebook & CSV previews, and interactive metric/chart inspection.
- **Automated Quality Gates:** Cross-OS GitHub Actions CI (`ubuntu`, `macos`, `windows` across Python `3.12`–`3.14`), `ruff` linting, `pytest` coverage suite, `pip-audit` + `npm audit`, and tag-driven releases.
- **Preserved Interactive Studios (`General/`):** Full FastAPI + Chart.js workbenches and companion `.ipynb` notebooks kept intact and runnable.

<details>
<summary>Preview generated ML output charts across Regression, Classification, Clustering & PCA</summary>

![ML Overview Panel](./docs/ml_overview_panel.png)

</details>

---

## How Does It Work?

Each topic folder runs independently to produce verified evaluation artifacts in `outputs/`. A manifest compiler ([`scripts/build_manifest.py`](./scripts/build_manifest.py)) indexes every topic's notes, code, notebooks, dataset previews, metrics, and plots into [`ui/public/repo-manifest.json`](./ui/public/repo-manifest.json) for static serving by the React + Vite frontend.

```mermaid
flowchart LR
  subgraph Topics["Topic Folders (8 Modules)"]
    D["data/*.csv"] --> S["<topic>.py"]
    S --> M["outputs/metrics.json"]
    S --> P["outputs/*.png"]
    N["README.md & *.ipynb"]
  end

  M --> B["scripts/build_manifest.py"]
  P --> B
  N --> B
  D --> B

  B --> J["ui/public/repo-manifest.json"]
  B --> C["ui/public/outputs/*.png"]

  J --> UI["React + Vite Showcase UI (ui/)"]
  C --> UI
```

### Annotated Folder Structure

```text
ML-Projects/
├── Linear Regression/          # OLS, Ridge (L2), Lasso (L1) + housing_regression.csv
├── Logistic Regression/        # Binary sigmoid, ROC/PR, odds ratios + loan_classification.csv
├── KNN/                        # Distance scaling & K-sweep + fruit_classification.csv
├── Decision Tree/              # Gini classifier, depth sweep & regressor + loan_approval.csv
├── Ensemble/                   # RF, Gradient Boosting, Voting, Grid/RandomSearchCV + notebook
├── K-Means Clustering/         # Elbow, Silhouette, scaling audit + customer_segmentation.csv
├── PCA/                        # SVD scree plot, biplot & reconstruction MSE + sensor_diagnostics.csv
├── General/                    # Validation, leakage audit, notebooks & preserved FastAPI studios
├── scripts/
│   └── build_manifest.py       # Compiles topic notes, code, CSV previews, metrics & charts for ui/
├── tests/                      # Pytest suite verifying all 8 pipelines, schemas, manifest & UI assets
├── docs/
│   └── generate_demo_assets.py # Reproducible overview panel & headless UI screenshot generator
├── ui/                         # React 18 + Vite 6 + Tailwind CSS v4 Neo-Swiss showcase dashboard
├── .github/                    # Cross-OS CI matrix, tag release workflow, Dependabot & templates
├── pyproject.toml              # Project metadata, Ruff lint rules, pytest & coverage settings
├── requirements.txt            # Pinned runtime Python dependencies with rationale
├── requirements-dev.txt        # Pinned test, lint, coverage, and vulnerability audit tools
├── .env.example                # Optional environment variables (no secrets)
├── CHANGELOG.md                # Release history (Keep a Changelog)
├── CONTRIBUTING.md             # Contributor workflow & Conventional Commits guide
└── LICENSE                     # MIT License
```

---

## How Do I Run It?

### Quick Start (< 60 Seconds)

**1. Clone & set up Python environment**

```bash
git clone https://github.com/vipin-dev3/ML-Projects.git
cd ML-Projects
```

*macOS / Linux:*
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*Windows (PowerShell):*
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Run a topic pipeline & sync the UI manifest**
```bash
python "Linear Regression/linear_regression.py"
python scripts/build_manifest.py
```

**3. Launch the React Showcase UI**
```bash
cd ui
npm install
npm run dev
```
Open the local Vite URL printed in your terminal (typically `http://localhost:5173`).

---

### Topic Pipeline Reference

| Topic Folder | Script / Notebook | Dataset (`data/`) | Verified Primary Metric |
| :--- | :--- | :--- | :--- |
| [`Linear Regression/`](./Linear%20Regression/) | [`linear_regression.py`](./Linear%20Regression/linear_regression.py) | `housing_regression.csv` (500 rows) | **Test $R^2$ = 0.893** (RMSE \$28.85k) |
| [`Logistic Regression/`](./Logistic%20Regression/) | [`logistic_regression.py`](./Logistic%20Regression/logistic_regression.py) | `loan_classification.csv` (500 rows) | **ROC-AUC = 0.9914** (Acc 94.0%) |
| [`KNN/`](./KNN/) | [`knn_classification.py`](./KNN/knn_classification.py) | `fruit_classification.csv` (80 rows) | **Test Accuracy = 100.0%** ($K=5$) |
| [`Decision Tree/`](./Decision%20Tree/) | [`decision_tree.py`](./Decision%20Tree/decision_tree.py) | `loan_approval.csv` (120 rows) | **Test Accuracy = 96.7%** (depth=3) |
| [`Ensemble/`](./Ensemble/) | [`ensemble_learning.py`](./Ensemble/ensemble_learning.py), [`04_Ensembles_and_Hyperparameter_Tuning.ipynb`](./Ensemble/04_Ensembles_and_Hyperparameter_Tuning.ipynb) | `heart_risk_patients.csv` (150 rows) | **Test Accuracy = 95.8%** (RF & Soft Voting) |
| [`K-Means Clustering/`](./K-Means%20Clustering/) | [`kmeans_clustering.py`](./K-Means%20Clustering/kmeans_clustering.py), [`20. Unsupervised Learning.ipynb`](./K-Means%20Clustering/20.%20Unsupervised%20Learning.ipynb) | `customer_segmentation.csv` (600 rows) | **Silhouette = 0.6342** (Scaled $K=4$) |
| [`PCA/`](./PCA/) | [`pca_dimensionality_reduction.py`](./PCA/pca_dimensionality_reduction.py) | `sensor_diagnostics.csv` (600 rows) | **87.7% Variance** in 2 PCs |
| [`General/`](./General/) | [`model_evaluation_and_validation.py`](./General/model_evaluation_and_validation.py), Notebooks & Studios | `housing_regression.csv`, `loan_classification.csv` | **5-Fold CV F1 = 0.9137** |

### CLI, Test & UI Commands

| Command | Purpose |
| :--- | :--- |
| `pip install -r requirements-dev.txt` | Install runtime + `pytest`, `pytest-cov`, `ruff`, and `pip-audit` |
| `ruff check .` | Run static lint, unused-import, and bugbear checks |
| `pytest --cov --cov-report=term-missing` | Execute all topic pipelines, manifest tests & coverage report |
| `python scripts/build_manifest.py` | Refresh `ui/public/repo-manifest.json` and copy output charts |
| `python docs/generate_demo_assets.py` | Regenerate `docs/ml_overview_panel.png` and `docs/ui-showcase.png` |
| `cd ui && npm run build` | Build production static bundle into `ui/dist/` |

### Environment Variables & Preserved Studios

Optional configuration is documented in [`.env.example`](./.env.example) (no API keys or secrets are required):

| Variable | Default | Used By |
| :--- | :--- | :--- |
| `PORT` | `8175` | `General/ML-Unsupervised Learning/app.py` (FastAPI server) |
| `MPLCONFIGDIR` | `<topic>/.mplconfig` | Topic Matplotlib scripts (auto-created if unset) |

Preserved standalone workbenches under `General/`:
- [`General/ML-Supervised Learning/`](./General/ML-Supervised%20Learning/) — FastAPI + Chart.js studio (default port `8170`)
- [`General/ML-Unsupervised Learning/`](./General/ML-Unsupervised%20Learning/) — FastAPI + Chart.js studio (default port `8175`)
- [`General/supervised_workbench/`](./General/supervised_workbench/) — Stdlib HTTP workbench (`server.py`, default port `8000`)

---

## What Did You Build It With?

| Layer | Technology | Why It Was Chosen |
| :--- | :--- | :--- |
| **ML Core** | `scikit-learn==1.10.0` | Consistent `Pipeline`, `ColumnTransformer`, CV, and metric APIs across every algorithm |
| **Data & Math** | `numpy==2.5.5`, `pandas==3.1.2` | Vectorized array operations and clean CSV ingestion with column metadata |
| **Visualization** | `matplotlib==3.11.2`, `seaborn==0.13.2` | Reproducible, publication-grade light-mode PNG charts saved per topic |
| **Frontend UI** | React 18, Vite 6, Tailwind CSS v4 | Fast static bundle with clean editorial typography and zero backend lock-in |
| **Notes & Code** | `react-markdown`, `KaTeX`, `prism-react-renderer` | Renders GFM tables, LaTeX equations, and syntax-highlighted Python cleanly |
| **Quality & CI** | `pytest`, `pytest-cov`, `ruff`, `pip-audit` | Enforces schema verification, static analysis, and vulnerability scanning across 3 OSes |

---

## Roadmap
- [x] Organize existing ML work into self-contained topic folders with verified `metrics.json` & charts (`v0.1.0`)
- [x] Build Neo-Swiss React showcase UI with live manifest sync (`v0.1.0`)
- [x] Add cross-OS CI matrix, vulnerability audits, test coverage, and reproducible demo assets (`v0.1.0`)
- [ ] Add interactive browser-side metric comparison view across topics in `ui/`
- [ ] Add end-to-end Playwright UI smoke tests in CI

---

## Contributing & Security
Contributions—especially new ML topic modules following [`.agents/skills/add-ml-topic/SKILL.md`](./.agents/skills/add-ml-topic/SKILL.md)—are welcome! See [CONTRIBUTING.md](./CONTRIBUTING.md) for setup, style checks, and Conventional Commit guidelines.

- **Changelog:** [CHANGELOG.md](./CHANGELOG.md)
- **Security Policy:** [SECURITY.md](./SECURITY.md)

## License
Distributed under the **MIT License**. See [LICENSE](./LICENSE) for details.
