#!/usr/bin/env python3
"""
Supervised Learning Studio - Command Line Interface (CLI)
Runs Regression, Classification, Split Validation, Data Leakage, Bias-Variance,
and Model Interpretation diagnostics directly in the terminal.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from supervised_engine import (
    RegressionEngine,
    ClassificationEngine,
    SplitValidationEngine,
    InterpretationEngine,
)


def print_banner():
    banner = """
================================================================================
   SUPERVISED LEARNING STUDIO: REGRESSION & CLASSIFICATION (CLI)
   Scikit-Learn Modeling, Validation, and Diagnostics Workbench
================================================================================
"""
    print(banner)


def run_regression_demo(algorithm="linear", alpha=1.0):
    print("\n" + "=" * 72)
    print(f" [1] REGRESSION LAB: Algorithm = {algorithm.upper()} (alpha={alpha})")
    print("=" * 72)
    engine = RegressionEngine()
    res = engine.train_model(algorithm=algorithm, alpha=alpha)
    m = res["metrics"]

    total_samples = res["train_samples"] + res["test_samples"]
    print(f"Dataset: Housing Regression ({total_samples} rows, {res['train_samples']} train, {res['test_samples']} test)")
    print("Target: House Price ($ thousands)")
    print("-" * 72)
    print("Metrics (Test Set):")
    print(f"  * R-squared (R^2):          {m['r2_score']:.4f} ({m['r2_score']*100:.2f}% variance explained)")
    print(f"  * Adjusted R-squared:       {m['adjusted_r2']:.4f}")
    print(f"  * RMSE:                     ${m['rmse']:.2f}k")
    print(f"  * MAE:                      ${m['mae']:.2f}k")
    print(f"  * 5-Fold Cross-Val R^2:     {m['cv_r2_mean']:.4f} (+/- {m['cv_r2_std']:.4f})")
    print(f"  * Intercept (beta_0):       {res['intercept']:.3f}")

    print("\nFeature Coefficients (Sorted by Standardized Magnitude |beta*|):")
    print(f"  {'Feature':<18} | {'Raw beta':<10} | {'Std beta*':<10} | {'Interpretation':<30}")
    print("  " + "-" * 70)
    for c in res["coefficients"]:
        print(f"  {c['feature']:<18} | {c['raw_coefficient']:>8.3f}   | {c['standardized_beta']:>8.3f}   | {c['interpretation']}")

    print("\nResidual Diagnostics:")
    diag = res["residuals_diagnostics"]
    print(f"  * Mean Residual:            {diag['mean_residual']:.4f} (OLS unbiased expectation ~ 0)")
    print(f"  * Residual Std Dev:         {diag['std_residual']:.4f}")
    print(f"  * Durbin-Watson Stat:       {diag['durbin_watson']:.3f} (Near 2.0 indicates no autocorrelation)")


def run_classification_demo(penalty="l2", threshold=0.5):
    print("\n" + "=" * 72)
    print(f" [2] CLASSIFICATION LAB: Logistic Regression (Penalty={penalty}, Threshold={threshold})")
    print("=" * 72)
    engine = ClassificationEngine()
    res = engine.train_model(penalty=penalty, threshold=threshold)
    m = res["metrics"]
    cm = res["confusion_matrix"]

    print(f"Dataset: Loan Default Risk ({cm['total']} test samples, 7 features)")
    print("Target: Default Risk (0 = Solvent, 1 = Default Risk)")
    print("-" * 72)
    print(f"Metrics (Threshold tau = {threshold}):")
    print(f"  * Accuracy:                 {m['accuracy']:.4f} ({m['accuracy']*100:.2f}%)")
    print(f"  * Precision:                {m['precision']:.4f}")
    print(f"  * Recall (Sensitivity):     {m['recall_sensitivity']:.4f}")
    print(f"  * Specificity:              {m['specificity']:.4f}")
    print(f"  * F1-Score:                 {m['f1_score']:.4f}")
    print(f"  * ROC-AUC Score:            {m['roc_auc']:.4f} (5-fold CV: {m['cv_roc_auc_mean']:.4f})")

    print("\nConfusion Matrix:")
    print("                   Actual 0 (Solvent)     Actual 1 (Default)")
    print(f"  Predicted 0:     TN = {cm['tn']:<10}          FN = {cm['fn']:<10}")
    print(f"  Predicted 1:     FP = {cm['fp']:<10}          TP = {cm['tp']:<10}")

    print("\nOdds Ratios & Log-Odds Interpretation (OR = exp(beta)):")
    print(f"  {'Feature':<22} | {'Log-Odds':<10} | {'Odds Ratio':<12} | {'% Change':<10} | {'Interpretation'}")
    print("  " + "-" * 78)
    for o in res["odds_ratios"]:
        print(f"  {o['feature']:<22} | {o['coefficient_beta']:>8.3f}   | {o['odds_ratio']:>10.3f}   | {o['pct_change_in_odds']:>8.1f}% | {o['interpretation']}")


def run_split_demo():
    print("\n" + "=" * 72)
    print(" [3] SPLIT STRATEGIES: Random vs. Stratified Split Analysis")
    print("=" * 72)
    engine = SplitValidationEngine()
    res = engine.compare_split_strategies()

    print(f"Total Dataset Samples: {res['total_samples']} | Population Positive Rate: {res['overall_positive_rate']*100:.2f}%")
    print(f"Class Counts: Class 0 = {res['overall_counts']['class_0']}, Class 1 = {res['overall_counts']['class_1']}")
    print("-" * 72)
    print("Random Split Results:")
    print(f"  * Train Positive Rate:      {res['random_split']['train_pos_rate']*100:.2f}%")
    print(f"  * Test Positive Rate:       {res['random_split']['test_pos_rate']*100:.2f}%")
    print(f"  * Test Distribution Shift:  {res['random_split']['distribution_shift_percent']:.2f}% shift from population")

    print("\nStratified Split Results:")
    print(f"  * Train Positive Rate:      {res['stratified_split']['train_pos_rate']*100:.2f}%")
    print(f"  * Test Positive Rate:       {res['stratified_split']['test_pos_rate']*100:.2f}%")
    print(f"  * Test Distribution Shift:  {res['stratified_split']['distribution_shift_percent']:.2f}% shift from population")
    print(f"\nInsight:\n  {res['pedagogical_insight']}")


def run_leakage_demo():
    print("\n" + "=" * 72)
    print(" [4] DATA LEAKAGE LAB: Fit-Before-Split vs. Train-Only Scaling")
    print("=" * 72)
    engine = SplitValidationEngine()
    res = engine.simulate_data_leakage()

    leak = res["leaked_pipeline"]
    prop = res["proper_pipeline"]
    print(f"Estimator: {res['estimator_used']}")
    print("1. Flawed Pipeline (LEAKAGE):")
    print(f"   Status:    {leak['verdict']}")
    print(f"   Method:    {leak['description']}")
    print(f"   Test RMSE: ${leak['test_rmse']:.4f}k")

    print("\n2. Proper Pipeline (CLEAN):")
    print(f"   Status:    {prop['verdict']}")
    print(f"   Method:    {prop['description']}")
    print(f"   Test RMSE: ${prop['test_rmse']:.4f}k")

    impact = res["leakage_impact"]
    print("\nContamination Impact:")
    print(f"  * Largest mean shift in feature '{impact['max_mean_shift_feature']}'")
    print(f"  * Explanation: {impact['explanation']}")


def run_bias_variance_demo():
    print("\n" + "=" * 72)
    print(" [5] BIAS-VARIANCE COMPLEXITY SWEEP: Polynomial Regression (d = 1 to 8)")
    print("=" * 72)
    engine = SplitValidationEngine()
    res = engine.bias_variance_sweep(max_degree=8)

    print(f"{'Degree':<8} | {'Train RMSE':<12} | {'Test RMSE':<12} | {'Gap (Test - Train)':<20} | {'Status'}")
    print("-" * 72)
    for d in res["degree_diagnostics"]:
        print(f"d = {d['degree']:<4} | {d['train_rmse']:>10.4f}   | {d['test_rmse']:>10.4f}   | {d['gap']:>16.4f}     | {d['status']}")

    print(f"\nOptimal Polynomial Degree: {res['optimal_degree']}")
    print(f"Summary: {res['pedagogical_summary']}")


def run_interpretation_demo():
    print("\n" + "=" * 72)
    print(" [6] INTERPRETABILITY LAB: Multicollinearity (VIF) & Partial Dependence")
    print("=" * 72)
    engine = InterpretationEngine()
    res_vif = engine.compute_vif_and_correlations(domain="housing")

    print("Variance Inflation Factor (VIF) Analysis [Housing Data]:")
    print(f"  {'Feature':<18} | {'Aux R^2':<12} | {'VIF':<8} | {'Severity':<18} | {'Recommendation'}")
    print("  " + "-" * 78)
    for row in res_vif["vif_table"]:
        print(f"  {row['feature']:<18} | {row['r_squared_auxiliary']:>10.4f}   | {row['vif']:>6.2f} | {row['severity']:<18} | {row['recommendation']}")

    res_pdp = engine.compute_partial_dependence(domain="housing", feature_name="square_feet", grid_resolution=5)
    print(f"\nPartial Dependence Marginal Profile for '{res_pdp['feature_name']}':")
    for val, pred in zip(res_pdp["grid_values"], res_pdp["predictions"]):
        print(f"  * {res_pdp['feature_name']} = {val:>6.0f} sqft  ==> Predicted Price = ${pred:>6.2f}k")


def main():
    parser = argparse.ArgumentParser(description="Supervised Learning Studio CLI")
    parser.add_argument("--all", action="store_true", help="Run full demo across all modules")
    parser.add_argument("--regression", action="store_true", help="Run Regression Lab")
    parser.add_argument("--classification", action="store_true", help="Run Classification Lab")
    parser.add_argument("--split", action="store_true", help="Run Split Strategies Lab")
    parser.add_argument("--leakage", action="store_true", help="Run Data Leakage Lab")
    parser.add_argument("--bias-variance", action="store_true", help="Run Bias-Variance Polynomial Sweep")
    parser.add_argument("--interpret", action="store_true", help="Run VIF & Partial Dependence Lab")
    parser.add_argument("--algorithm", type=str, default="linear", choices=["linear", "ridge", "lasso"], help="Regression algorithm")
    parser.add_argument("--alpha", type=float, default=1.0, help="Regularization strength alpha for Ridge/Lasso")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification decision threshold (0.05 to 0.95)")

    args = parser.parse_args()
    print_banner()

    if not any([args.all, args.regression, args.classification, args.split, args.leakage, args.bias_variance, args.interpret]):
        args.all = True

    if args.all or args.regression:
        run_regression_demo(algorithm=args.algorithm, alpha=args.alpha)

    if args.all or args.classification:
        run_classification_demo(threshold=args.threshold)

    if args.all or args.split:
        run_split_demo()

    if args.all or args.leakage:
        run_leakage_demo()

    if args.all or args.bias_variance:
        run_bias_variance_demo()

    if args.all or args.interpret:
        run_interpretation_demo()

    print("\n" + "=" * 72)
    print(" [DONE] SUPERVISED LEARNING STUDIO CLI RUN COMPLETED.")
    print(" Start web dashboard with: uvicorn app:app --host 0.0.0.0 --port 8170")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
