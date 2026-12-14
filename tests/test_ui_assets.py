"""Verification tests for UI configuration and synced static assets."""

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
UI_DIR = ROOT_DIR / "ui"


def test_ui_required_files_exist() -> None:
    for rel in ("package.json", "package-lock.json", "vite.config.js", "index.html", "src/App.jsx"):
        assert (UI_DIR / rel).is_file(), f"Missing UI file: ui/{rel}"


def test_ui_manifest_charts_synced() -> None:
    manifest = json.loads((UI_DIR / "public" / "repo-manifest.json").read_text(encoding="utf-8"))
    for topic in manifest["topics"]:
        for chart in topic["charts"]:
            chart_path = UI_DIR / "public" / chart["url"].lstrip("/")
            assert chart_path.is_file(), f"Synced chart missing: {chart_path}"
