"""
Supervised Learning Engine Module
Core engines for Regression, Classification, Split Validation, Interpretation, and Dataset Summaries.
"""

from .datasets import summarize_dataset, load_dataset, resolve_domain, HOUSING_SPEC, LOAN_SPEC
from .regression_engine import RegressionEngine
from .classification_engine import ClassificationEngine
from .split_validation_engine import SplitValidationEngine
from .interpretation_engine import InterpretationEngine

__all__ = [
    "RegressionEngine",
    "ClassificationEngine",
    "SplitValidationEngine",
    "InterpretationEngine",
    "summarize_dataset",
    "load_dataset",
    "resolve_domain",
    "HOUSING_SPEC",
    "LOAN_SPEC",
]
