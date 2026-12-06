"""Monitoring dashboard with optional loopback-only host experiment launch.

Monitoring routes (GET):
  /                               the single-page dashboard
  /api/runs.json                  run list
  /api/runs/<run_id>.json         whitelisted snapshot (supports ETag / 304)
  /api/runs/<run_id>/source/<ref>.cu   candidate source (<ref> = candidate id or "starter")
  /healthz                        liveness probe
"""

from __future__ import annotations

import hashlib
import json
import ipaddress
import subprocess
import os
import re
import shutil
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import data

STATIC = Path(__file__).resolve().parent / "static"
ROUTE_RUN = re.compile(r"^/api/runs/([0-9a-f]{32})\.json$")
ROUTE_SRC = re.compile(r"^/api/runs/([0-9a-f]{32})/source/([0-9a-f]{64}|starter)\.cu$")


def run_list(results: Path) -> list[dict]:
    runs = [data.summary(d) for d in data.list_run_dirs(results)]
    runs.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return runs


def make_handler(results: Path, starter: Path | None, *, launches=False):
    class Handler(BaseHTTPRequestHandler):
        server_version = "KernelAgentDashboard/1.0"

        def log_message(self, fmt, *args):  # quieter, one line per request
            if os.environ.get("DASHBOARD_QUIET") != "1":
                super().log_message(fmt, *args)

        def _send(self, status: int, body: bytes, ctype: str, etag: str | None = None,
                  cache: str = "no-cache") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Dashboard-Live", "1")
            if etag:
                self.send_header("ETag", etag)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj) -> None:
            snapshot = isinstance(obj, dict) and "generated_at" in obj
            content = {key: value for key, value in obj.items() if key != "generated_at"} if snapshot else obj
            body = json.dumps(content, separators=(",", ":")).encode()
            etag = ('W/' if snapshot else '') + '"' + hashlib.sha1(body).hexdigest()[:20] + '"'
            if self.headers.get("If-None-Match") == etag:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", etag)
                self.end_headers()
                return
            if snapshot:
                body = json.dumps(obj, separators=(",", ":")).encode()
            self._send(200, body, "application/json; charset=utf-8", etag)

        def _error(self, status: int, msg: str) -> None:
            self._send(status, json.dumps({"error": msg}).encode(), "application/json")

        def _local_host(self):
            host = self.headers.get("Host", "")
            allowed = {"127.0.0.1", "localhost"}
            try:
                hostname = urlparse("http://" + host).hostname
                return hostname in allowed and ipaddress.ip_address(self.client_address[0]).is_loopback
            except ValueError:
                return False

        def do_POST(self):
            if self.path != "/api/launches" or not launches or not self._local_host():
                return self._error(403, "Launch from the local GPU host dashboard")
            if self.headers.get("Origin") != "http://" + self.headers["Host"]:
                return self._error(403, "Use this dashboard to launch an experiment")
            if self.headers.get_content_type() != "application/json":
                return self._error(415, "Expected JSON settings")
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 16384:
                    return self._error(400, "Invalid request length")
                from . import launch
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict):
                    raise ValueError("Expected a submission")
                key = launch.submit(results, request.get("id"), request.get("settings"))
                return self._json({"id": key})
            except (ValueError, KeyError, TypeError) as exc:
                return self._error(400, str(exc))
            except (OSError, subprocess.SubprocessError):
                return self._error(503, "GPU host launcher unavailable")

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = (STATIC / "index.html").read_bytes()
                return self._send(200, body, "text/html; charset=utf-8")
            if path == "/api/launch-options.json":
                if not launches or not self._local_host():
                    return self._json({"devices": [], "message": "Read-only dashboard"})
                from . import launch
                try:
                    return self._json({"devices": launch.devices()})
                except (OSError, subprocess.SubprocessError, ValueError):
                    return self._json({"devices": [], "message": "GPU discovery unavailable on this host"})
            if launches and self._local_host() and (job := re.fullmatch(r"/api/launches/([0-9a-f]{32})", path)):
                from . import launch
                try:
                    return self._json(launch.status(results / ".launches" / job[1]))
                except FileNotFoundError:
                    return self._error(404, "Unknown submission")
            if path == "/healthz":
                return self._send(200, b"ok", "text/plain")
            if path == "/api/runs.json":
                return self._json(run_list(results))
            if path == "/api/operator-catalog.json":
                catalog = data.operator_catalog()
                return self._json(catalog) if catalog is not None else self._error(404, "Catalog unavailable")
            m = ROUTE_RUN.match(path)
            if m:
                run_dir = data.find_run(results, m.group(1))
                if not run_dir:
                    return self._error(404, "run not found")
                return self._json(data.snapshot(run_dir))
            m = ROUTE_SRC.match(path)
            if m:
                run_dir = data.find_run(results, m.group(1))
                src = data.read_source(run_dir, m.group(2), starter) if run_dir else None
                if src is None:
                    return self._error(404, "source not found")
                return self._send(200, src.encode(), "text/plain; charset=utf-8",
                                  cache="public, max-age=3600")
            return self._error(404, "not found")

    return Handler


def serve(results: Path, host: str, port: int, starter: Path | None) -> None:
    httpd = ThreadingHTTPServer((host, port), make_handler(results, starter, launches=host in ("127.0.0.1", "localhost")))
    shown = "localhost" if host in ("0.0.0.0", "::", "") else host
    print(f"Kernel Agent dashboard is running (results: {results})\n"
          f"  Open http://{shown}:{port} in your browser. Press Ctrl+C to stop.", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


def export(results: Path, out: Path, starter: Path | None) -> None:
    """Write a static copy (same URL layout) for GitHub Pages / Netlify / S3."""
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(STATIC / "index.html", out / "index.html")
    (out / ".nojekyll").write_text("")
    api = out / "api" / "runs"
    api.mkdir(parents=True, exist_ok=True)
    if (catalog := data.operator_catalog()) is not None:
        (api.parent / "operator-catalog.json").write_text(json.dumps(catalog))
    runs = run_list(results)
    (out / "api" / "runs.json").write_text(json.dumps(runs))
    for summary in runs:
        run_dir = data.find_run(results, summary["run_id"])
        snap = data.snapshot(run_dir)
        (api / f"{summary['run_id']}.json").write_text(json.dumps(snap))
        src_dir = api / summary["run_id"] / "source"
        src_dir.mkdir(parents=True, exist_ok=True)
        for ref in snap["candidates"] + ["starter"]:
            src = data.read_source(run_dir, ref, starter)
            if src is not None:
                (src_dir / f"{ref}.cu").write_text(src)
    print(f"Exported {len(runs)} runs to {out}")
