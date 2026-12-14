"""Integration and contract tests for every ML topic folder."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent

TOPICS = [
    ("Linear Regression", "linear_regression.py"),
    ("Logistic Regression", "logistic_regression.py"),
    ("KNN", "knn_classification.py"),
    ("Decision Tree", "decision_tree.py"),
    ("Ensemble", "ensemble_learning.py"),
    ("K-Means Clustering", "kmeans_clustering.py"),
    ("PCA", "pca_dimensionality_reduction.py"),
    ("General", "model_evaluation_and_validation.py"),
]


@pytest.mark.parametrize("topic_name,script_name", TOPICS)
def test_topic_structure_and_readme(topic_name: str, script_name: str) -> None:
    topic_dir = ROOT_DIR / topic_name
    assert topic_dir.is_dir(), f"Missing topic directory: {topic_dir}"
    assert (topic_dir / script_name).is_file(), f"Missing script: {script_name}"

    readme = topic_dir / "README.md"
    assert readme.is_file(), f"Missing README.md in {topic_name}"
    text = readme.read_text(encoding="utf-8")
    assert "## 1." in text
    assert "## 2." in text
    assert "Run" in text

    data_dir = topic_dir / "data"
    assert data_dir.is_dir(), f"Missing data/ directory in {topic_name}"
    csvs = list(data_dir.glob("*.csv"))
    assert len(csvs) >= 1, f"Expected at least one CSV dataset in {topic_name}/data/"
    for csv_path in csvs:
        df = pd.read_csv(csv_path)
        assert len(df) > 0, f"Empty CSV dataset: {csv_path}"
        assert len(df.columns) >= 2, f"Expected >=2 columns in {csv_path}"


@pytest.mark.parametrize("topic_name,script_name", TOPICS)
def test_topic_script_execution_and_metrics(topic_name: str, script_name: str) -> None:
    topic_dir = ROOT_DIR / topic_name
    script_path = topic_dir / script_name

    spec = importlib.util.spec_from_file_location(f"topic_{topic_name.replace(' ', '_')}", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()

    metrics_path = topic_dir / "outputs" / "metrics.json"
    assert metrics_path.is_file(), f"metrics.json not generated for {topic_name}"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert metrics.get("topic") == topic_name
    assert metrics.get("status") == "verified"
    assert isinstance(metrics.get("primary_metric"), dict)
    assert "label" in metrics["primary_metric"]
    assert "value" in metrics["primary_metric"]
    assert isinstance(metrics.get("secondary_metrics"), dict)

    charts = metrics.get("charts", [])
    assert len(charts) >= 1, f"Expected >=1 chart for {topic_name}"
    for rel_chart in charts:
        chart_file = topic_dir / rel_chart
        assert chart_file.is_file(), f"Missing chart file: {chart_file}"
        assert chart_file.stat().st_size > 1000, f"Chart file appears empty: {chart_file}"
