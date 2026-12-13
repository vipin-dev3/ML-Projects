"""
Dataset Configuration and Metadata Registry
Centralizes dataset paths, feature schemas, domain resolution, and summary statistics.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


@dataclass(frozen=True)
class DatasetSpec:
    """Immutable schema specification for a supervised learning dataset."""
    name: str
    default_path: str
    feature_cols: Tuple[str, ...]
    target_col: str
    task_type: str


HOUSING_SPEC = DatasetSpec(
    name="housing",
    default_path=os.path.join(DATA_DIR, "housing_regression.csv"),
    feature_cols=(
        "square_feet",
        "bedrooms",
        "bathrooms",
        "distance_miles",
        "school_rating",
        "age_years",
    ),
    target_col="price_thousands",
    task_type="regression",
)

LOAN_SPEC = DatasetSpec(
    name="loan",
    default_path=os.path.join(DATA_DIR, "loan_classification.csv"),
    feature_cols=(
        "age",
        "income_thousands",
        "credit_score",
        "debt_to_income",
        "employment_years",
        "loan_amount_thousands",
        "prior_defaults",
    ),
    target_col="default_risk",
    task_type="classification",
)

DOMAIN_SPECS: Dict[str, DatasetSpec] = {
    "housing": HOUSING_SPEC,
    "loan": LOAN_SPEC,
}


def resolve_domain(domain: str) -> DatasetSpec:
    """Resolve a domain key ('housing' or 'loan') to its DatasetSpec."""
    key = (domain or "").strip().lower()
    if key not in DOMAIN_SPECS:
        raise ValueError(f"Unsupported domain '{domain}'. Expected one of: {list(DOMAIN_SPECS.keys())}")
    return DOMAIN_SPECS[key]


def load_dataset(domain: str, custom_path: Optional[str] = None) -> Tuple[pd.DataFrame, DatasetSpec]:
    """Load dataset DataFrame for a given domain or explicit CSV path."""
    spec = resolve_domain(domain)
    path = custom_path or spec.default_path
    df = pd.read_csv(path)
    return df, spec


def summarize_dataset(df: pd.DataFrame, spec: DatasetSpec) -> Dict[str, Any]:
    """Compute descriptive statistics for features and target column."""
    feature_stats: List[Dict[str, Any]] = []
    for col in spec.feature_cols:
        series = df[col]
        feature_stats.append({
            "name": col,
            "min": round(float(series.min()), 3),
            "max": round(float(series.max()), 3),
            "mean": round(float(series.mean()), 3),
            "std": round(float(series.std()), 3),
            "median": round(float(series.median()), 3),
        })

    target_series = df[spec.target_col]
    if spec.task_type == "classification":
        counts = target_series.value_counts().to_dict()
        target_summary: Dict[str, Any] = {
            "column": spec.target_col,
            "positive_rate": round(float(target_series.mean()), 4),
            "class_0_count": int(counts.get(0, 0)),
            "class_1_count": int(counts.get(1, 0)),
        }
    else:
        target_summary = {
            "column": spec.target_col,
            "min": round(float(target_series.min()), 2),
            "max": round(float(target_series.max()), 2),
            "mean": round(float(target_series.mean()), 2),
            "std": round(float(target_series.std()), 2),
            "median": round(float(target_series.median()), 2),
        }

    return {
        "domain": spec.name,
        "task_type": spec.task_type,
        "records": int(len(df)),
        "feature_count": len(spec.feature_cols),
        "features": feature_stats,
        "target": target_summary,
    }
