# Decision Tree (Classification & Regression)

## 1. Definition & Intuition
A **Decision Tree** is a supervised algorithm that learns an explicit flowchart of nested `IF / ELSE` threshold rules (for example, `Credit_Score <= 665`). Starting at the **root node**, it recursively splits the dataset along the feature and threshold that best separates target outcomes, creating internal decision nodes until reaching terminal **leaf nodes** that output predictions.

In **classification**, leaves predict the majority class; in **regression**, leaves predict the mean target value of samples falling into that region (producing piecewise-constant step predictions).

---

## 2. Core Mechanics & Key Formulas

### Splitting Criteria (Impurity Reduction)
At each node, the algorithm chooses feature $j$ and threshold $t$ to maximize impurity decrease:
- **Gini Impurity (Classification default):**
  $$G = 1 - \sum_{k=1}^{C} p_k^2$$
  ($G = 0$ means a completely pure leaf; $G = 0.5$ is maximum impurity for balanced binary classes.)
- **Entropy / Information Gain:**
  $$H = -\sum_{k=1}^{C} p_k \log_2(p_k)$$
- **MSE Reduction (Regression default):**
  $$\text{MSE}_{\text{node}} = \frac{1}{n}\sum_{i \in \text{node}} (y_i - \bar{y}_{\text{node}})^2$$

### Regularization Hyperparameters
Unconstrained trees memorize training data down to 1-sample leaves (extreme overfitting). Control tree complexity with:
- `max_depth` (limits vertical rule depth)
- `min_samples_split` & `min_samples_leaf` (prevents tiny, noisy leaves)
- `ccp_alpha` (cost-complexity post-pruning)

---

## 3. When to Use & Trade-offs

| Aspect | Details |
| :--- | :--- |
| **Strengths** | White-box interpretability (`export_text` / `plot_tree`), handles non-linear feature interactions, requires **no feature scaling**. |
| **Limitations** | High variance (small data changes can produce a completely different tree); axis-aligned splits struggle with diagonal boundaries; **regression trees cannot extrapolate** beyond training min/max values. |
| **Best Practice** | Always tune `max_depth` using validation curves or upgrade to an ensemble (Random Forest / Gradient Boosting) for production accuracy. |
| **Real-World Uses** | Credit underwriting rules, clinical triage protocols, interpretable customer segmentation, base learners for ensembles. |

---

## 4. Code Walkthrough & How to Run

### Files in This Folder
- [`decision_tree.py`](./decision_tree.py) — Trains a `DecisionTreeClassifier(max_depth=3)` on loan approval data, exports readable rules, runs a `max_depth = 1..10` train-vs-test overfitting sweep, and fits a `DecisionTreeRegressor(max_depth=2)` on house square footage vs. price.
- [`data/loan_approval.csv`](./data/loan_approval.csv) — 120 applicant records (`Credit_Score`, `Annual_Income_k`, `Existing_Debt`, `Loan_Approved`).
- `outputs/` — Stores `metrics.json`, `decision_tree_structure.png`, and `decision_tree_depth_sweep.png`.

### Run Command
```bash
# From the repository root
.\.venv\Scripts\python.exe "Decision Tree\decision_tree.py"

# Or from inside this folder
python decision_tree.py
```
