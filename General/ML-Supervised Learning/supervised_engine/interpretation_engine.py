"""
Interpretation Engine: Variance Inflation Factor (VIF) Diagnostics,
Pearson Correlation Matrices, and 1D Partial Dependence Marginal Curves.
"""

from typing import Dict, Any, List, Optional
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .datasets import load_dataset, resolve_domain


class InterpretationEngine:
    """Model diagnostics for predictor collinearity (VIF) and partial dependence effects."""

    def __init__(self, data_path_housing: Optional[str] = None, data_path_loan: Optional[str] = None):
        self.data_path_housing = data_path_housing
        self.data_path_loan = data_path_loan

    def _load_for_domain(self, domain: str):
        spec = resolve_domain(domain)
        custom_path = self.data_path_housing if spec.name == "housing" else self.data_path_loan
        return load_dataset(spec.name, custom_path=custom_path)

    def compute_vif_and_correlations(self, domain: str = "housing") -> Dict[str, Any]:
        """
        Compute Variance Inflation Factor (VIF = 1 / (1 - R_j^2)) for each predictor
        via auxiliary OLS regressions, along with the Pearson correlation matrix.
        """
        df, spec = self._load_for_domain(domain)
        features = list(spec.feature_cols)
        X = df[features].values
        n_features = len(features)

        corr_matrix = df[features].corr().round(3).to_dict()

        vif_results: List[Dict[str, Any]] = []
        for i, target_feat in enumerate(features):
            y_i = X[:, i]
            other_indices = [idx for idx in range(n_features) if idx != i]
            X_other = X[:, other_indices]

            reg = LinearRegression()
            reg.fit(X_other, y_i)
            r_squared = float(reg.score(X_other, y_i))

            vif_val = 999.99 if r_squared >= 0.9999 else 1.0 / (1.0 - r_squared)

            if vif_val < 5.0:
                severity = "Low (Healthy)"
                action = "Retain; standard error inflation is minimal."
            elif vif_val < 10.0:
                severity = "Moderate"
                action = "Monitor predictor; moderate correlation with peers."
            else:
                severity = "High (Collinear)"
                action = "Consider Ridge (L2) regularization or feature pruning."

            vif_results.append({
                "feature": target_feat,
                "r_squared_auxiliary": round(r_squared, 4),
                "vif": round(float(vif_val), 2),
                "severity": severity,
                "recommendation": action,
            })

        vif_results.sort(key=lambda item: item["vif"], reverse=True)

        return {
            "domain": spec.name,
            "features": features,
            "vif_table": vif_results,
            "correlation_matrix": corr_matrix,
            "pedagogical_guidance": (
                "Variance Inflation Factor (VIF) measures how much coefficient variance inflates "
                "due to multicollinearity. Values above 5-10 indicate unstable OLS estimates."
            ),
        }

    def compute_partial_dependence(
        self,
        domain: str = "housing",
        feature_name: Optional[str] = None,
        grid_resolution: int = 25,
    ) -> Dict[str, Any]:
        """
        Compute 1D Partial Dependence by varying one predictor across its observed range
        while holding all remaining features fixed at their sample medians.
        """
        df, spec = self._load_for_domain(domain)
        features = list(spec.feature_cols)
        if not feature_name or feature_name not in features:
            feature_name = features[0]

        X = df[features].values
        y = df[spec.target_col].values

        estimator = LinearRegression() if spec.task_type == "regression" else LogisticRegression(max_iter=1000)
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("estimator", estimator),
        ])
        pipeline.fit(X, y)

        target_idx = features.index(feature_name)
        feat_min = float(df[feature_name].min())
        feat_max = float(df[feature_name].max())
        grid_values = np.linspace(feat_min, feat_max, grid_resolution)

        base_row = df[features].median().values
        grid_matrix = np.tile(base_row, (grid_resolution, 1))
        grid_matrix[:, target_idx] = grid_values

        if spec.task_type == "regression":
            preds = [round(float(v), 2) for v in pipeline.predict(grid_matrix)]
            domain_label = "housing (Regression)"
            target_name = "Predicted Price ($k)"
            insight = f"Marginal effect of '{feature_name}' on house price with all other features fixed at median."
        else:
            probs = pipeline.predict_proba(grid_matrix)[:, 1]
            preds = [round(float(v), 4) for v in probs]
            domain_label = "loan (Classification)"
            target_name = "Predicted Default Probability P(Y=1)"
            insight = f"Marginal logistic response showing how '{feature_name}' shifts default probability."

        return {
            "domain": domain_label,
            "target_name": target_name,
            "feature_name": feature_name,
            "feature_median": round(float(df[feature_name].median()), 2),
            "grid_values": [round(float(v), 2) for v in grid_values],
            "predictions": preds,
            "baseline_medians": {f: round(float(df[f].median()), 2) for f in features},
            "insight": insight,
        }
