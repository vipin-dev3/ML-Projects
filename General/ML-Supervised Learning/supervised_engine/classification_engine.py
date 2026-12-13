"""
Classification Engine: Logistic Regression, Odds Ratios, Confusion Matrix,
ROC/PR Curves, Threshold Tradeoff Sweeps, and Waterfall Log-Odds Inference.
"""

import inspect
from typing import Dict, Any, List, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .datasets import load_dataset


def _downsample_indices(length: int, max_points: int = 40) -> np.ndarray:
    """Select evenly spaced indices while always preserving start and end points."""
    if length <= max_points:
        return np.arange(length)
    return np.unique(np.round(np.linspace(0, length - 1, max_points)).astype(int))


class ClassificationEngine:
    """
    Algorithmic engine for Logistic Regression binary classification using scikit-learn Pipelines.
    Computes threshold-dependent confusion matrices, odds ratios, ROC/PR curves,
    and threshold-sweep tradeoff profiles.
    """

    VALID_PENALTIES = ("l1", "l2")

    def __init__(self, data_path: Optional[str] = None):
        self.df, spec = load_dataset("loan", custom_path=data_path)
        self.data_path = data_path or spec.default_path
        self.feature_cols = list(spec.feature_cols)
        self.target_col = spec.target_col
        self.pipeline: Optional[Pipeline] = None
        self.is_trained = False
        self.y_test_cached: Optional[np.ndarray] = None
        self.y_probs_cached: Optional[np.ndarray] = None
        self.meta_cached: Dict[str, Any] = {}

    @classmethod
    def _build_pipeline(cls, penalty: str, c_param: float, random_state: int) -> Pipeline:
        pen = (penalty or "l2").strip().lower()
        if pen not in cls.VALID_PENALTIES:
            raise ValueError(f"Unsupported penalty '{penalty}'. Expected one of: {cls.VALID_PENALTIES}")

        solver = "saga" if pen == "l1" else "lbfgs"
        lr_params = inspect.signature(LogisticRegression.__init__).parameters
        lr_kwargs: Dict[str, Any] = {
            "solver": solver,
            "max_iter": 3000,
            "random_state": random_state,
        }
        if "alpha" in lr_params:
            lr_kwargs["alpha"] = 1.0 / max(1e-6, float(c_param))
        else:
            lr_kwargs["C"] = float(c_param)

        if "penalty" in lr_params:
            lr_kwargs["penalty"] = pen
        elif "l1_ratio" in lr_params:
            lr_kwargs["l1_ratio"] = 1.0 if pen == "l1" else 0.0

        estimator = LogisticRegression(**lr_kwargs)
        return Pipeline([
            ("scaler", StandardScaler()),
            ("estimator", estimator),
        ])

    def train_model(
        self,
        penalty: str = "l2",
        c_param: float = 1.0,
        threshold: float = 0.5,
        test_size: float = 0.2,
        stratify: bool = True,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Train Logistic Regression pipeline and evaluate at the requested threshold."""
        pen = (penalty or "l2").strip().lower()
        X = self.df[self.feature_cols].values
        y = self.df[self.target_col].values

        strat = y if stratify else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=strat, random_state=random_state
        )

        pipeline = self._build_pipeline(pen, c_param, random_state)
        pipeline.fit(X_train, y_train)

        # 5-fold stratified CV ROC-AUC
        cv_pipe = self._build_pipeline(pen, c_param, random_state)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_auc = cross_val_score(cv_pipe, X, y, cv=skf, scoring="roc_auc")

        y_test_probs = pipeline.predict_proba(X_test)[:, 1]
        self.y_test_cached = y_test
        self.y_probs_cached = y_test_probs
        self.pipeline = pipeline
        self.is_trained = True
        self.meta_cached = {
            "penalty": pen.upper(),
            "c_param": float(c_param),
            "test_size": float(test_size),
            "stratify": bool(stratify),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "cv_roc_auc_mean": round(float(np.mean(cv_auc)), 4),
            "cv_roc_auc_std": round(float(np.std(cv_auc)), 4),
        }

        return self.evaluate_at_threshold(threshold=threshold)

    def _compute_threshold_sweep(self, y_test: np.ndarray, y_probs: np.ndarray) -> List[Dict[str, float]]:
        """Evaluate metrics across decision thresholds from 0.05 to 0.95."""
        thresholds = [round(0.05 * i, 2) for i in range(1, 20)]
        sweep: List[Dict[str, float]] = []
        for tau in thresholds:
            y_pred = (y_probs >= tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
            sweep.append({
                "threshold": tau,
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "specificity": round(float(tn / max(1, (tn + fp))), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            })
        return sweep

    def evaluate_at_threshold(self, threshold: float = 0.5) -> Dict[str, Any]:
        """Recompute classification metrics, confusion matrix, and curves at threshold tau."""
        if self.y_test_cached is None or self.y_probs_cached is None or self.pipeline is None:
            return self.train_model(threshold=threshold)

        y_test = self.y_test_cached
        y_probs = self.y_probs_cached
        y_pred = (y_probs >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        spec = float(tn / max(1, (tn + fp)))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_probs))

        fpr, tpr, _ = roc_curve(y_test, y_probs)
        roc_idx = _downsample_indices(len(fpr), max_points=40)
        roc_points = [
            {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
            for i in roc_idx
        ]

        pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_probs)
        pr_idx = _downsample_indices(len(pr_prec), max_points=40)
        pr_points = [
            {"recall": round(float(pr_rec[i]), 4), "precision": round(float(pr_prec[i]), 4)}
            for i in pr_idx
        ]

        estimator: LogisticRegression = self.pipeline.named_steps["estimator"]
        odds_ratios: List[Dict[str, Any]] = []
        for name, coef in zip(self.feature_cols, estimator.coef_[0]):
            or_val = float(np.exp(coef))
            pct_change = round((or_val - 1.0) * 100.0, 1)
            if abs(coef) < 1e-6:
                interp = "Pruned to zero by L1 penalty"
            elif pct_change > 0:
                interp = f"+{pct_change}% higher default odds per +1 SD"
            else:
                interp = f"{pct_change}% lower default odds per +1 SD"

            odds_ratios.append({
                "feature": name,
                "coefficient_beta": round(float(coef), 4),
                "odds_ratio": round(or_val, 4),
                "pct_change_in_odds": pct_change,
                "interpretation": interp,
            })
        odds_ratios.sort(key=lambda item: abs(item["coefficient_beta"]), reverse=True)

        return {
            "threshold": threshold,
            "model_info": self.meta_cached,
            "metrics": {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall_sensitivity": round(rec, 4),
                "specificity": round(spec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4),
                "cv_roc_auc_mean": self.meta_cached.get("cv_roc_auc_mean", roc_auc),
                "cv_roc_auc_std": self.meta_cached.get("cv_roc_auc_std", 0.0),
            },
            "confusion_matrix": {
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "total": int(len(y_test)),
            },
            "odds_ratios": odds_ratios,
            "roc_curve": roc_points,
            "pr_curve": pr_points,
            "threshold_sweep": self._compute_threshold_sweep(y_test, y_probs),
        }

    def predict_sample(self, features: Dict[str, float], threshold: float = 0.5) -> Dict[str, Any]:
        """Run single-sample risk scoring with log-odds feature waterfall contributions."""
        if not self.is_trained or self.pipeline is None:
            self.train_model(threshold=threshold)

        scaler: StandardScaler = self.pipeline.named_steps["scaler"]
        estimator: LogisticRegression = self.pipeline.named_steps["estimator"]

        vec = np.array([[features.get(f, 0.0) for f in self.feature_cols]], dtype=np.float64)
        vec_scaled = scaler.transform(vec)

        prob = float(estimator.predict_proba(vec_scaled)[0, 1])
        prediction = 1 if prob >= threshold else 0

        if prob > 0.75:
            risk_tier = "CRITICAL_RISK"
        elif prob >= threshold:
            risk_tier = "ELEVATED_RISK"
        else:
            risk_tier = "LOW_RISK"

        contributions: List[Dict[str, Any]] = []
        for name, val_scaled, coef in zip(self.feature_cols, vec_scaled[0], estimator.coef_[0]):
            effect = float(val_scaled * coef)
            contributions.append({
                "feature": name,
                "log_odds_effect": round(effect, 3),
                "direction": "Increases risk" if effect > 0 else "Lowers risk",
            })
        contributions.sort(key=lambda item: abs(item["log_odds_effect"]), reverse=True)

        return {
            "default_probability": round(prob, 4),
            "predicted_probability": round(prob, 4),
            "default_probability_pct": round(prob * 100.0, 1),
            "prediction": prediction,
            "decision": "DENIED / DEFAULT RISK" if prediction == 1 else "APPROVED / LOW RISK",
            "risk_tier": risk_tier,
            "threshold_used": threshold,
            "intercept_log_odds": round(float(estimator.intercept_[0]), 3),
            "feature_contributions": contributions,
            "input_features": features,
        }
