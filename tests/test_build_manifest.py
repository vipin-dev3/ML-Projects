"""Unit and integration tests for scripts/build_manifest.py."""

import json
from pathlib import Path

from scripts import build_manifest

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_summarize_notebook_valid_and_invalid(tmp_path: Path) -> None:
    nb_file = tmp_path / "sample.ipynb"
    nb_file.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "markdown", "source": ["# Heading\n", "Details"]},
                    {"cell_type": "code", "source": ["x = 1 + 1\n", "print(x)"]},
                    {"cell_type": "code", "source": ["   "]},
                ]
            }
        ),
        encoding="utf-8",
    )
    rendered = build_manifest.summarize_notebook(nb_file)
    assert "# Notebook: sample.ipynb" in rendered
    assert "# [Cell 1 · Markdown] # Heading" in rendered
    assert "# %% [Cell 2 · Code]" in rendered
    assert "print(x)" in rendered

    bad_nb = tmp_path / "broken.ipynb"
    bad_nb.write_text("{not-valid-json", encoding="utf-8")
    err_out = build_manifest.summarize_notebook(bad_nb)
    assert err_out.startswith("# Could not parse notebook:")


def test_preview_csv_limits_rows(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(build_manifest, "ROOT_DIR", tmp_path)
    csv_file = tmp_path / "toy.csv"
    lines = ["a,b"] + [f"{i},{i * 2}" for i in range(15)]
    csv_file.write_text("\n".join(lines), encoding="utf-8")

    preview = build_manifest.preview_csv(csv_file, max_rows=5)
    assert preview["name"] == "toy.csv"
    assert preview["path"] == "toy.csv"
    assert preview["row_count"] == 15
    assert preview["columns"] == ["a", "b"]
    assert len(preview["preview_rows"]) == 5


def test_build_manifest_main_generates_valid_index() -> None:
    build_manifest.main()
    manifest_path = ROOT_DIR / "ui" / "public" / "repo-manifest.json"
    assert manifest_path.is_file()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert data["repository"] == "ML-Projects"
    assert data["topic_count"] == 8
    assert data["verified_count"] == 8
    assert len(data["topics"]) == 8

    for topic in data["topics"]:
        assert topic["status"] == "Verified"
        assert len(topic["readme"]) > 100
        assert len(topic["code_files"]) >= 1
        assert len(topic["datasets"]) >= 1
        assert len(topic["charts"]) >= 1
        for chart in topic["charts"]:
            rel = chart["url"].lstrip("/")
            assert (ROOT_DIR / "ui" / "public" / rel).is_file()
