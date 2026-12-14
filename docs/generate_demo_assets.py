"""Reproducible Demo Asset Generator for ML-Projects.

Generates:
1. docs/ml_overview_panel.png — 2x2 showcase composite built from verified topic outputs.
2. docs/ui-showcase.png — headless browser screenshot of the built React showcase UI (when Chromium/Chrome/Edge is available).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = Path(__file__).resolve().parent
UI_DIR = ROOT_DIR / "ui"


def build_overview_panel() -> Path:
    """Combine 4 verified topic output figures into a crisp 2x2 overview grid."""
    sources = [
        ROOT_DIR / "Linear Regression" / "outputs" / "linear_regression_fit.png",
        ROOT_DIR / "Logistic Regression" / "outputs" / "logistic_roc_confusion.png",
        ROOT_DIR / "K-Means Clustering" / "outputs" / "kmeans_elbow_clusters.png",
        ROOT_DIR / "PCA" / "outputs" / "pca_scree_biplot.png",
    ]
    cell_w, cell_h = 960, 390
    pad = 24
    canvas = Image.new("RGB", (cell_w * 2 + pad * 3, cell_h * 2 + pad * 3), "#f8f9fa")
    draw = ImageDraw.Draw(canvas)

    for idx, src in enumerate(sources):
        img = Image.open(src).convert("RGB")
        img.thumbnail((cell_w - 16, cell_h - 16), Image.Resampling.LANCZOS)
        col = idx % 2
        row = idx // 2
        x0 = pad + col * (cell_w + pad)
        y0 = pad + row * (cell_h + pad)
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill="#ffffff", outline="#e5e7eb", width=2)
        px = x0 + (cell_w - img.width) // 2
        py = y0 + (cell_h - img.height) // 2
        canvas.paste(img, (px, py))

    out_path = DOCS_DIR / "ml_overview_panel.png"
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def find_browser_binary() -> str | None:
    """Locate Chrome, Edge, or Playwright Chromium for headless UI screenshot capture."""
    env_path = os.environ.get("CHROME_PATH")
    if env_path and Path(env_path).is_file():
        return env_path

    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found

    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        pw_root = Path(local_app) / "ms-playwright"
        if pw_root.is_dir():
            for exe in sorted(pw_root.glob("chromium-*/chrome-win64/chrome.exe"), reverse=True):
                return str(exe)

    return None


def capture_ui_screenshot() -> Path | None:
    """Start `vite preview` briefly and capture a real screenshot of the React UI."""
    browser = find_browser_binary()
    if not browser:
        return None

    node_bin = shutil.which("node")
    vite_js = UI_DIR / "node_modules" / "vite" / "bin" / "vite.js"
    if not node_bin or not vite_js.is_file():
        return None

    port = 4179
    url = f"http://127.0.0.1:{port}/"
    proc = subprocess.Popen(
        [node_bin, str(vite_js), "preview", "--port", str(port), "--host", "127.0.0.1"],
        cwd=str(UI_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(25):
            try:
                with urllib.request.urlopen(url, timeout=1) as resp:
                    if resp.status == 200:
                        break
            except OSError:
                time.sleep(0.25)

        out_path = DOCS_DIR / "ui-showcase.png"
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--window-size=1440,920",
                "--virtual-time-budget=3500",
                f"--screenshot={out_path}",
                url,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        return out_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    panel = build_overview_panel()
    print(f"Generated overview panel -> {panel}")
    ui_shot = capture_ui_screenshot()
    if ui_shot:
        print(f"Captured live UI screenshot -> {ui_shot}")
    else:
        print("Skipped live UI screenshot (no headless browser binary found).")


if __name__ == "__main__":
    main()
