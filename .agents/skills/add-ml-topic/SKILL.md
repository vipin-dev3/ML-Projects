---
name: add-ml-topic
description: >-
  Use this skill when adding a new ML topic folder or updating an existing
  topic's script, dataset, notes, metrics, and UI showcase manifest in ML-Projects.
---

# Add or Update an ML Topic

Follow this workflow whenever adding a new topic or updating an existing topic in `ML-Projects`.

## Steps

1. **Create / Verify Topic Folder Structure**
   Ensure `<Topic Name>/` contains:
   - `README.md` with Definition & Intuition, Core Mechanics & Key Formulas, When to Use & Trade-offs, and Code Walkthrough & Run Command.
   - `<topic_script>.py` reading from `Path(__file__).resolve().parent / "data"` and writing to `Path(__file__).resolve().parent / "outputs"`.
   - `data/*.csv` dataset(s).

2. **Execute & Verify Script**
   Run from the repo root:
   ```powershell
   .\.venv\Scripts\python.exe "<Topic Name>\<topic_script>.py"
   ```
   Verify `outputs/metrics.json` exists with `"status": "verified"`, `"primary_metric"`, and `"charts"`, and confirm zero warnings or tracebacks.

3. **Register Topic in Manifest & Root Index**
   - If adding a brand-new topic folder, add its name and metadata to `TOPIC_ORDER` and `TOPIC_META` in [scripts/build_manifest.py](../../../scripts/build_manifest.py), and add a row to the root [README.md](../../../README.md).
   - If the topic has custom tables in the UI, add a renderer block in [ui/src/App.jsx](../../../ui/src/App.jsx).

4. **Sync Manifest & Verify UI Build**
   ```powershell
   .\.venv\Scripts\python.exe scripts\build_manifest.py
   cd ui
   npm run build
   ```
   Confirm `ui/public/repo-manifest.json` updated cleanly and `vite build` exited with code `0`.
