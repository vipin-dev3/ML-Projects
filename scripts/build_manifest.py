"""
Repository Manifest Builder for the Editorial Showcase UI
=========================================================
Scans all topic folders at the repository root and builds:
  - ui/public/repo-manifest.json
  - ui/public/outputs/<Topic>/<chart>.png
"""

import json
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
UI_PUBLIC = ROOT_DIR / "ui" / "public"
OUT_CHART_DIR = UI_PUBLIC / "outputs"

TOPIC_ORDER = [
    "Linear Regression",
    "Logistic Regression",
    "KNN",
    "Decision Tree",
    "Ensemble",
    "K-Means Clustering",
    "PCA",
    "General",
]

TOPIC_META = {
    "Linear Regression": {"category": "Supervised · Regression", "accent": "sienna"},
    "Logistic Regression": {"category": "Supervised · Classification", "accent": "slate"},
    "KNN": {"category": "Supervised · Instance-Based", "accent": "teal"},
    "Decision Tree": {"category": "Supervised · Tree Model", "accent": "sienna"},
    "Ensemble": {"category": "Supervised · Bagging & Boosting", "accent": "slate"},
    "K-Means Clustering": {"category": "Unsupervised · Clustering", "accent": "teal"},
    "PCA": {"category": "Unsupervised · Dimensionality", "accent": "sienna"},
    "General": {"category": "Foundations · Validation & Studios", "accent": "slate"},
}


def summarize_notebook(nb_path: Path) -> str:
    """Convert an .ipynb notebook into a readable Python + Markdown preview."""
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return f"# Could not parse notebook: {exc}"

    chunks = [f"# Notebook: {nb_path.name}\n"]
    for idx, cell in enumerate(nb.get("cells", []), start=1):
        ctype = cell.get("cell_type", "code")
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        if ctype == "markdown":
            lines = [f"# [Cell {idx} · Markdown] {ln}" for ln in src.splitlines()]
            chunks.append("\n".join(lines))
        else:
            chunks.append(f"# %% [Cell {idx} · Code]\n{src}")
    return "\n\n".join(chunks)


def preview_csv(csv_path: Path, max_rows: int = 8) -> dict:
    lines = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
    headers = [h.strip() for h in lines[0].split(",")] if lines else []
    rows = []
    for ln in lines[1 : 1 + max_rows]:
        rows.append([v.strip() for v in ln.split(",")])
    return {
        "name": csv_path.name,
        "path": str(csv_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "row_count": max(len(lines) - 1, 0),
        "columns": headers,
        "preview_rows": rows,
    }


def main() -> None:
    UI_PUBLIC.mkdir(parents=True, exist_ok=True)
    if OUT_CHART_DIR.exists():
        shutil.rmtree(OUT_CHART_DIR)
    OUT_CHART_DIR.mkdir(parents=True, exist_ok=True)

    topics_payload = []

    for topic_name in TOPIC_ORDER:
        topic_dir = ROOT_DIR / topic_name
        if not topic_dir.is_dir():
            continue

        readme_path = topic_dir / "README.md"
        readme_text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

        # Gather top-level code files (.py, .ipynb) inside topic folder
        code_files = []
        for ext in ("*.py", "*.ipynb"):
            for fp in sorted(topic_dir.glob(ext)):
                if fp.suffix == ".py":
                    content = fp.read_text(encoding="utf-8")
                    lang = "python"
                else:
                    content = summarize_notebook(fp)
                    lang = "notebook"
                code_files.append(
                    {
                        "name": fp.name,
                        "path": f"{topic_name}/{fp.name}",
                        "language": lang,
                        "lines": len(content.splitlines()),
                        "content": content,
                    }
                )

        # Gather datasets in data/
        datasets = []
        data_dir = topic_dir / "data"
        if data_dir.is_dir():
            for csv_fp in sorted(data_dir.glob("*.csv")):
                datasets.append(preview_csv(csv_fp))

        # Gather metrics & charts in outputs/
        outputs_dir = topic_dir / "outputs"
        metrics = None
        charts = []
        if outputs_dir.is_dir():
            m_path = outputs_dir / "metrics.json"
            if m_path.exists():
                metrics = json.loads(m_path.read_text(encoding="utf-8"))
            target_chart_dir = OUT_CHART_DIR / topic_name
            target_chart_dir.mkdir(parents=True, exist_ok=True)
            for img_fp in sorted(outputs_dir.glob("*.png")):
                shutil.copy2(img_fp, target_chart_dir / img_fp.name)
                charts.append(
                    {
                        "name": img_fp.name,
                        "url": f"/outputs/{topic_name}/{img_fp.name}",
                    }
                )

        # Count user files (excluding .mplconfig, __pycache__, .venv)
        all_files = [
            p
            for p in topic_dir.rglob("*")
            if p.is_file()
            and ".mplconfig" not in p.parts
            and "__pycache__" not in p.parts
            and ".venv" not in p.parts
            and ".pytest_cache" not in p.parts
        ]

        # Sub-workbenches (for General/)
        subprojects = [
            d.name
            for d in sorted(topic_dir.iterdir())
            if d.is_dir() and d.name not in ("data", "outputs", ".mplconfig", "__pycache__")
        ]

        meta = TOPIC_META.get(topic_name, {"category": "Machine Learning", "accent": "slate"})
        topics_payload.append(
            {
                "id": topic_name.lower().replace(" ", "-"),
                "name": topic_name,
                "category": meta["category"],
                "accent": meta["accent"],
                "status": "Verified" if metrics and metrics.get("status") == "verified" else "Pending",
                "file_count": len(all_files),
                "subprojects": subprojects,
                "readme": readme_text,
                "code_files": code_files,
                "datasets": datasets,
                "metrics": metrics,
                "charts": charts,
            }
        )

    manifest = {
        "repository": "ML-Projects",
        "github_url": "https://github.com/vipin-dev3/ML-Projects",
        "topic_count": len(topics_payload),
        "verified_count": sum(1 for t in topics_payload if t["status"] == "Verified"),
        "topics": topics_payload,
    }

    out_file = UI_PUBLIC / "repo-manifest.json"
    out_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built manifest with {len(topics_payload)} topics -> {out_file}")


if __name__ == "__main__":
    main()
