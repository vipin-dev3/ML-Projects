---
description: Repository rules for ML-Projects workspace structure, Python environment, Neo-Swiss UI, and manifest sync.
---

# ML-Projects Workspace Rules

## 1. Python & Environment
- Always run Python scripts using `.\.venv\Scripts\python.exe` from the repository root (contains `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`).
- Keep each topic script self-contained using `Path(__file__).resolve().parent` so it works both from the repo root and from inside the topic folder.

## 2. Topic Repository Structure
- Only create topic folders for ML topics actually present in the repository or explicitly requested by the user.
- Every topic folder must follow this standardized layout:
  - `README.md` (Definition & Intuition, Core Mechanics & Key Formulas, When to Use & Trade-offs, Code Walkthrough & Run Command)
  - `<topic_script>.py` (and/or `.ipynb`)
  - `data/` (local `.csv` dataset(s))
  - `outputs/metrics.json` (structured evaluation metrics with `"status": "verified"`) and light-mode Matplotlib `.png` charts.
- Do not delete existing user notebooks or preserved studios under `General/`.

## 3. Showcase UI (`ui/`)
- Stack: React + Vite + Tailwind CSS v4.
- Aesthetic: Crisp light-mode Neo-Swiss editorial design (`#f8f9fa` canvas, `#ffffff` cards, `1px solid #e5e7eb` hairline borders, `#111827` charcoal ink, `#b45309` burnt-sienna and `#0f766e` slate-teal accents). Avoid dark-mode neon tropes.
- Whenever any topic's `README.md`, code, `data/*.csv`, or `outputs/` changes:
  1. Run `.\.venv\Scripts\python.exe scripts\build_manifest.py`
  2. Verify `npm run build` succeeds inside `ui/`.

## 4. Documentation Lookup
- Use the `context7` MCP server (`resolve-library-id` + `query-docs`) before writing new code against `scikit-learn`, `pandas`, `matplotlib`, `React`, or `Tailwind CSS` APIs that may have version-specific deprecations.
