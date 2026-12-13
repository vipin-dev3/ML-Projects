"""
Split & Validation Engine: Random vs. Stratified Splitting, Data Leakage Simulation,
and Synthetic Polynomial Bias-Variance Complexity Sweeps.
"""

from typing import Dict, Any, List, Optional
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error

from .datasets import load_dataset


class SplitValidationEngine:
    """Validation laboratory for sampling stratification, preprocessing leakage, and complexity sweeps."""

    def __init__(self, data_path_housing: Optional[str] = None, data_path_loan: Optional[str] = None):
        self.data_path_housing = data_path_housing
        self.data_path_loan = data_path_loan

    def compare_split_strategies(self, test_size: float = 0.25, random_state: int = 42) -> Dict[str, Any]:
        """
        Compare Random Split vs. Stratified Split on the classification target
        to quantify class prevalence shift across train and test subsets.
        """
        df, spec = load_dataset("loan", custom_path=self.data_path_loan)
        y = df[spec.target_col].values
        total_len = len(y)
        overall_pos_rate = float(np.mean(y))

        train_idx_rand, test_idx_rand = train_test_split(
            np.arange(total_len), test_size=test_size, random_state=random_state, shuffle=True
        )
        train_y_rand = y[train_idx_rand]
        test_y_rand = y[test_idx_rand]
        rand_train_pos_rate = float(np.mean(train_y_rand))
        rand_test_pos_rate = float(np.mean(test_y_rand))
        rand_shift = abs(rand_test_pos_rate - overall_pos_rate) / max(1e-9, overall_pos_rate) * 100.0

        train_idx_strat, test_idx_strat = train_test_split(
            np.arange(total_len), test_size=test_size, random_state=random_state, stratify=y
        )
        train_y_strat = y[train_idx_strat]
        test_y_strat = y[test_idx_strat]
        strat_train_pos_rate = float(np.mean(train_y_strat))
        strat_test_pos_rate = float(np.mean(test_y_strat))
        strat_shift = abs(strat_test_pos_rate - overall_pos_rate) / max(1e-9, overall_pos_rate) * 100.0

        return {
            "total_samples": int(total_len),
            "test_size": float(test_size),
            "overall_positive_rate": round(overall_pos_rate, 4),
            "overall_counts": {"class_0": int(np.sum(y == 0)), "class_1": int(np.sum(y == 1))},
            "random_split": {
                "train_counts": {"class_0": int(np.sum(train_y_rand == 0)), "class_1": int(np.sum(train_y_rand == 1))},
                "test_counts": {"class_0": int(np.sum(test_y_rand == 0)), "class_1": int(np.sum(test_y_rand == 1))},
                "train_pos_rate": round(rand_train_pos_rate, 4),
                "test_pos_rate": round(rand_test_pos_rate, 4),
                "distribution_shift_percent": round(rand_shift, 2),
            },
            "stratified_split": {
                "train_counts": {"class_0": int(np.sum(train_y_strat == 0)), "class_1": int(np.sum(train_y_strat == 1))},
                "test_counts": {"class_0": int(np.sum(test_y_strat == 0)), "class_1": int(np.sum(test_y_strat == 1))},
                "train_pos_rate": round(strat_train_pos_rate, 4),
                "test_pos_rate": round(strat_test_pos_rate, 4),
                "distribution_shift_percent": round(strat_shift, 2),
            },
            "pedagogical_insight": (
                "Random splitting introduces sampling variance in class proportions. "
                "Stratified splitting locks identical class prevalence across train and test folds, "
                "preventing evaluation drift on imbalanced targets."
            ),
        }

    def simulate_data_leakage(
        self,
        test_size: float = 0.3,
        random_state: int = 42,
        estimator: str = "ridge",
    ) -> Dict[str, Any]:
        """
        Contrast fit-before-split data leakage against a clean train-only scaling pipeline.
        Uses Ridge regularization by default so scaler parameter shifts propagate into predictions.
        """
        df, spec = load_dataset("housing", custom_path=self.data_path_housing)
        features = list(spec.feature_cols)
        X = df[features].values
        y = df[spec.target_col].values

        def _make_est():
            if (estimator or "ridge").lower() == "linear":
                return LinearRegression()
            return Ridge(alpha=25.0, random_state=random_state)

        # 1. Leaked: StandardScaler fitted on entire dataset prior to splitting
        scaler_leaked = StandardScaler()
        X_all_scaled = scaler_leaked.fit_transform(X)
        X_tr_leak, X_te_leak, y_tr_leak, y_te_leak = train_test_split(
            X_all_scaled, y, test_size=test_size, random_state=random_state
        )
        model_leaked = _make_est()
        model_leaked.fit(X_tr_leak, y_tr_leak)
        preds_leaked = model_leaked.predict(X_te_leak)
        rmse_leaked = float(np.sqrt(mean_squared_error(y_te_leak, preds_leaked)))

        leaked_mean = [float(round(m, 3)) for m in scaler_leaked.mean_]
        leaked_scale = [float(round(s, 3)) for s in scaler_leaked.scale_]

        # 2. Clean: StandardScaler fitted strictly on training split
        X_tr_clean, X_te_clean, y_tr_clean, y_te_clean = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        scaler_clean = StandardScaler()
        X_tr_clean_scaled = scaler_clean.fit_transform(X_tr_clean)
        X_te_clean_scaled = scaler_clean.transform(X_te_clean)

        model_clean = _make_est()
        model_clean.fit(X_tr_clean_scaled, y_tr_clean)
        preds_clean = model_clean.predict(X_te_clean_scaled)
        rmse_clean = float(np.sqrt(mean_squared_error(y_te_clean, preds_clean)))

        clean_mean = [float(round(m, 3)) for m in scaler_clean.mean_]
        clean_scale = [float(round(s, 3)) for s in scaler_clean.scale_]

        mean_delta = [float(round(abs(m_l - m_c), 4)) for m_l, m_c in zip(leaked_mean, clean_mean)]
        std_delta = [float(round(abs(s_l - s_c), 4)) for s_l, s_c in zip(leaked_scale, clean_scale)]

        feature_shifts = [
            {
                "feature": feat,
                "leaked_mean": lm,
                "clean_mean": cm,
                "mean_delta": md,
                "leaked_std": ls,
                "clean_std": cs,
                "std_delta": sd,
            }
            for feat, lm, cm, md, ls, cs, sd in zip(
                features, leaked_mean, clean_mean, mean_delta, leaked_scale, clean_scale, std_delta
            )
        ]

        return {
            "features": features,
            "test_size": float(test_size),
            "estimator_used": "Ridge (alpha=25.0)" if (estimator or "ridge").lower() != "linear" else "LinearRegression",
            "leaked_pipeline": {
                "description": "StandardScaler fit on ALL data before splitting; test statistics contaminate training.",
                "test_rmse": round(rmse_leaked, 4),
                "scaler_means": leaked_mean,
                "scaler_stds": leaked_scale,
                "verdict": "LEAKAGE DETECTED",
            },
            "proper_pipeline": {
                "description": "StandardScaler fit strictly on X_train; X_test transformed using frozen training statistics.",
                "test_rmse": round(rmse_clean, 4),
                "scaler_means": clean_mean,
                "scaler_stds": clean_scale,
                "verdict": "CLEAN PIPELINE",
            },
            "feature_shifts": feature_shifts,
            "leakage_impact": {
                "mean_shift_magnitude": mean_delta,
                "std_shift_magnitude": std_delta,
                "max_mean_shift_feature": features[int(np.argmax(mean_delta))],
                "explanation": (
                    "Fitting StandardScaler before train/test splitting leaks test-set mean and variance "
                    "into training normalization and regularized weights, inflating apparent validation stability "
                    "relative to unseen production data."
                ),
            },
        }

    def bias_variance_sweep(
        self,
        max_degree: int = 8,
        noise_level: float = 0.8,
        n_samples: int = 120,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """
        Perform a polynomial regression sweep from degree 1 to max_degree
        to demonstrate underfitting (high bias) vs. overfitting (high variance).
        """
        rng = np.random.default_rng(random_state)
        x_raw = np.linspace(-3, 3, n_samples)
        y_true = 0.5 * (x_raw ** 2) - 1.2 * x_raw + 2.0 * np.sin(1.8 * x_raw)
        y = y_true + rng.normal(0, noise_level, n_samples)

        X = x_raw.reshape(-1, 1)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.35, random_state=random_state)

        degrees = list(range(1, max_degree + 1))
        train_rmses: List[float] = []
        test_rmses: List[float] = []

        sort_idx = np.argsort(x_raw)
        x_plot = x_raw[sort_idx].reshape(-1, 1)
        all_curves: Dict[int, List[float]] = {}

        for deg in degrees:
            poly = PolynomialFeatures(degree=deg, include_bias=False)
            X_train_poly = poly.fit_transform(X_train)
            X_test_poly = poly.transform(X_test)

            model = LinearRegression()
            model.fit(X_train_poly, y_train)

            tr_rmse = float(np.sqrt(mean_squared_error(y_train, model.predict(X_train_poly))))
            te_rmse = float(np.sqrt(mean_squared_error(y_test, model.predict(X_test_poly))))

            train_rmses.append(round(tr_rmse, 4))
            test_rmses.append(round(te_rmse, 4))

            X_plot_poly = poly.transform(x_plot)
            all_curves[deg] = [float(round(v, 3)) for v in model.predict(X_plot_poly)]

        optimal_deg = degrees[int(np.argmin(test_rmses))]

        degree_diagnostics: List[Dict[str, Any]] = []
        for deg, tr_rmse, te_rmse in zip(degrees, train_rmses, test_rmses):
            if deg == 1 or (deg < optimal_deg and tr_rmse > noise_level * 1.25):
                status = "Underfitting (High Bias)"
            elif deg == optimal_deg:
                status = "Optimal Complexity"
            elif deg > optimal_deg and te_rmse > tr_rmse * 1.35:
                status = "Overfitting (High Variance)"
            else:
                status = "Balanced Fit"

            degree_diagnostics.append({
                "degree": deg,
                "train_rmse": tr_rmse,
                "test_rmse": te_rmse,
                "gap": round(te_rmse - tr_rmse, 4),
                "status": status,
            })

        selected_degrees = sorted(set([1, optimal_deg, max_degree]))
        fitted_curves = {f"degree_{d}": all_curves[d] for d in selected_degrees if d in all_curves}

        return {
            "degrees": degrees,
            "train_rmse": train_rmses,
            "test_rmse": test_rmses,
            "optimal_degree": optimal_deg,
            "degree_diagnostics": degree_diagnostics,
            "plot_data": {
                "x_values": [float(round(v, 3)) for v in x_raw[sort_idx]],
                "y_true": [float(round(v, 3)) for v in y_true[sort_idx]],
                "y_noisy": [float(round(v, 3)) for v in y[sort_idx]],
                "curves": fitted_curves,
            },
            "pedagogical_summary": (
                f"Degree 1 underfits the non-linear signal (high bias). "
                f"Test RMSE reaches its minimum at degree {optimal_deg}. "
                f"Higher degrees increasingly fit training noise (high variance)."
            ),
        }
