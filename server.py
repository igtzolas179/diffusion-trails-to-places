"""Single unified HTTP+JSON server for Trails to Places (v3) on localhost:9000."""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"

ALLOWED_STATIC = {"index.html", "styles.css", "app.js", "chapters.js", "client_engine.js"}
ALLOWED_DIRS = {"figures", "vendor/katex", "vendor/katex/fonts", "assets"}
REQUEST_SLOT = threading.BoundedSemaphore(2)


@lru_cache(maxsize=1)
def get_engine():
    import engine

    return engine


@lru_cache(maxsize=1)
def metadata_bytes() -> bytes:
    return json.dumps(get_engine().metadata(), allow_nan=False).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def send_json(self, value, status: int = 200):
        payload = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in {"/api/sample", "/api/field"}:
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Request body size out of bounds")
            options = json.loads(self.rfile.read(length))
        except (ValueError, TypeError) as err:
            self.send_json({"error": str(err)}, 400)
            return

        if not REQUEST_SLOT.acquire(timeout=10.0):
            self.send_json({"error": "Server is busy computing another trajectory. Please retry."}, 503)
            return
        try:
            eng = get_engine()
            result = eng.field(options) if path == "/api/field" else eng.sample(options)
            self.send_json(result)
        except ValueError as err:
            self.send_json({"error": str(err)}, 400)
        except Exception as err:
            self.send_json({"error": f"Computation failed: {err}"}, 500)
        finally:
            REQUEST_SLOT.release()

    def do_GET(self):
        route = unquote(urlparse(self.path).path).lstrip("/")
        if route == "api/metadata":
            self.send_json(metadata_bytes())
            return
        if route in ("", "index.html", "tutorial", "tutorial.html", "app"):
            route = "index.html"

        target = (WEB_DIR / route).resolve()
        rel_parent = str(target.parent.relative_to(WEB_DIR.resolve())) if target.is_relative_to(WEB_DIR.resolve()) else ""
        allowed = route in ALLOWED_STATIC or (
            rel_parent in ALLOWED_DIRS and target.suffix in {".png", ".css", ".js", ".woff2", ".json", ".bin"}
        )
        if not target.is_relative_to(WEB_DIR.resolve()) or not allowed or not target.is_file():
            self.send_error(404)
            return

        payload = target.read_bytes()
        kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if kind.startswith("text/") or target.suffix == ".js":
            kind += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, nargs="?", default=9000)
    args = parser.parse_args()
    print(f"Trails to Places v3 running at http://localhost:{args.port}/", flush=True)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.", flush=True)


if __name__ == "__main__":
    main()
