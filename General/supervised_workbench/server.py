r"""
Localhost Web Server for Supervised Machine Learning Workbench

Serves the static site and exposes lightweight local endpoints:
- GET  /api/health   -> server status
- GET  /api/results  -> latest model metrics and dataset JSON
- POST /api/run      -> re-runs supervised_learning_lab.py and returns fresh results

Usage:
    .\.venv\Scripts\python.exe server.py
"""

import argparse
import json
import subprocess
import sys
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
RESULTS_JSON = BASE_DIR / "data" / "results.json"
LAB_SCRIPT = BASE_DIR / "supervised_learning_lab.py"


class WorkbenchHandler(SimpleHTTPRequestHandler):
    """HTTP handler serving static files and local Python ML runner API."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path == "/api/health":
            self._send_json({"status": "ok", "host": self.headers.get("Host", "127.0.0.1")})
            return

        if clean_path == "/api/results":
            if not RESULTS_JSON.exists():
                self._send_json({"error": "results.json not found"}, status=HTTPStatus.NOT_FOUND)
                return
            data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
            self._send_json({"status": "ok", "results": data})
            return

        if clean_path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path != "/api/run":
            self._send_json({"error": "Endpoint not found"}, status=HTTPStatus.NOT_FOUND)
            return

        started = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(LAB_SCRIPT)],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=120,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000)

        if proc.returncode != 0:
            self._send_json(
                {
                    "status": "error",
                    "elapsed_ms": elapsed_ms,
                    "stderr": proc.stderr[-1200:],
                },
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        self._send_json(
            {
                "status": "ok",
                "elapsed_ms": elapsed_ms,
                "stdout": proc.stdout,
                "results": data,
            }
        )

    def log_message(self, format: str, *args) -> None:
        sys.stdout.write(f"[http] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Supervised ML Workbench on localhost.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), WorkbenchHandler)
    print(f"Supervised ML Workbench serving at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down localhost server.", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
