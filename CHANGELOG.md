# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-14

### Fixed
- Added `pythonpath = ["."]` in `pyproject.toml` and invoked `python -m ruff` / `python -m pytest` in CI and release workflows so standalone `pytest` resolves `scripts/` cleanly across all OSes.
- Removed unused `cache: pip` from the `ui-build` job in `.github/workflows/ci.yml` since `scripts/build_manifest.py` uses Python's standard library only.

## [0.1.0] - 2026-12-14

### Added
- Standardized 8 self-contained ML topic directories (`Linear Regression`, `Logistic Regression`, `KNN`, `Decision Tree`, `Ensemble`, `K-Means Clustering`, `PCA`, and `General`), each with study notes (`README.md`), runnable Scikit-Learn scripts, `data/` CSVs, and `outputs/` (`metrics.json` + light-mode Matplotlib charts).
- Root manifest compiler (`scripts/build_manifest.py`) syncing topic documentation, code, dataset previews, metrics, and charts into `ui/public/repo-manifest.json`.
- React 18 + Vite 6 + Tailwind CSS v4 Neo-Swiss light-mode showcase UI (`ui/`) with KaTeX math rendering, syntax-highlighted code viewer, dataset previews, and chart lightbox.
- Root `pyproject.toml`, pinned `requirements.txt` & `requirements-dev.txt`, `.env.example`, `.editorconfig`, `.pre-commit-config.yaml`, and MIT `LICENSE`.
- Root `tests/` suite with `pytest` & `pytest-cov` validating topic structure, pipeline execution, `metrics.json` contracts, manifest generation, and synced UI assets.
- Cross-platform GitHub Actions CI (`.github/workflows/ci.yml` across Ubuntu, macOS, Windows and Python `3.12`–`3.14`), tag-triggered release workflow (`.github/workflows/release.yml`), and Dependabot (`.github/dependabot.yml`).
- Reproducible demo asset generator (`docs/generate_demo_assets.py`) producing `docs/ml_overview_panel.png` and `docs/ui-showcase.png`.
- Community governance docs: `CONTRIBUTING.md`, `SECURITY.md`, and GitHub issue/PR templates.
