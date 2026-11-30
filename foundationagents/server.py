"""Minimal stdlib HTTP server: static web UI + JSON scoring API.

GET  /api/health -> {"ok", "model", "checkpoint"}
POST /api/score  -> ranked rows with reasons (see README / analyze()).
Binds to 127.0.0.1 by default. Nothing is written to disk.
"""
from __future__ import annotations

import io
import json
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from .core import (MODEL_NAMES, DataError, MissingCheckpoint, analyze, inspection_queue,
                   make_model, resolve_checkpoint)

MAX_BODY = 20 * 1024 * 1024
MAX_HISTORY_ROWS = 20_000
MAX_NEW_ROWS = 5_000

PLACEHOLDER = b"""<!doctype html><meta charset="utf-8"><title>FoundationAgents</title>
<p>FoundationAgents API is running. The web UI directory was not found yet.
Try <a href="/api/health">/api/health</a>.</p>"""


class Scorer:
    """Holds one model instance (loaded lazily) and serialises scoring calls."""

    def __init__(self, kind: str, checkpoint: str | None):
        self.kind, self.checkpoint = kind, checkpoint
        self._model = None
        self._lock = threading.Lock()

    @property
    def has_checkpoint(self) -> bool:
        try:
            resolve_checkpoint(self.checkpoint)
            return True
        except MissingCheckpoint:
            return False

    def score(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise DataError("Request body must be a JSON object.")
        hist = _csv(payload.get("history_csv"), "history_csv", MAX_HISTORY_ROWS)
        new = _csv(payload.get("new_csv"), "new_csv", MAX_NEW_ROWS)
        label = payload.get("label_column") or "result"
        id_col = payload.get("id_column") or None
        try:
            budget = float(payload.get("budget", 0.2))
        except (TypeError, ValueError):
            raise DataError("budget must be a number between 0 and 1.")
        with self._lock:
            if self._model is None:
                self._model = make_model(self.kind, self.checkpoint)
            res = analyze(hist, new, label, id_col, model=self._model)
        n_inspect = len(inspection_queue(res["rows"], budget))
        for row in res["rows"]:
            row["inspect"] = row["rank"] <= n_inspect
        res.pop("dropped", None)
        return res


def _csv(text, name: str, max_rows: int) -> pd.DataFrame:
    if not isinstance(text, str) or not text.strip():
        raise DataError(f"'{name}' must be non-empty CSV text.")
    try:
        df = pd.read_csv(io.StringIO(text.lstrip("﻿")))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise DataError(f"Could not parse {name}: {e}")
    if len(df) > max_rows:
        raise DataError(f"{name} has {len(df)} rows; the limit is {max_rows}.")
    return df


class Handler(SimpleHTTPRequestHandler):
    scorer: Scorer
    static_dir: Path

    def log_message(self, fmt, *args):  # keep logs short; never log bodies
        sys.stderr.write(f"{self.command} {self.path.split('?')[0]} -> {args[1] if len(args) > 1 else ''}\n")

    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _cross_origin(self) -> bool:
        origin = self.headers.get("Origin")
        return bool(origin) and urlparse(origin).netloc != self.headers.get("Host")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            return self._json(200, {"ok": True, "model": MODEL_NAMES[self.scorer.kind],
                                    "checkpoint": self.scorer.has_checkpoint})
        if path.startswith("/api/"):
            return self._json(404, {"error": "Not found."})
        if not self.static_dir.is_dir():
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(PLACEHOLDER)))
            self.end_headers()
            self.wfile.write(PLACEHOLDER)
            return
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/score":
            return self._json(404, {"error": "Not found."})
        if self._cross_origin():
            return self._json(403, {"error": "Cross-origin requests are not allowed."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._json(400, {"error": "Invalid Content-Length."})
        if length <= 0:
            return self._json(400, {"error": "Empty request body."})
        if length > MAX_BODY:
            return self._json(413, {"error": f"Request body too large (limit {MAX_BODY // 2**20} MB)."})
        try:
            payload = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._json(400, {"error": "Request body is not valid JSON."})
        try:
            return self._json(200, self.scorer.score(payload))
        except DataError as e:
            return self._json(400, {"error": str(e)})
        except MissingCheckpoint as e:
            return self._json(500, {"error": str(e)})
        except Exception as e:  # noqa: BLE001 - report, don't crash the server
            sys.stderr.write(f"scoring failed: {e!r}\n")
            return self._json(500, {"error": f"Scoring failed: {type(e).__name__}."})


def make_server(port: int = 8000, host: str = "127.0.0.1", static: str = "docs", model_kind: str = "tabicl",
                checkpoint: str | None = None) -> ThreadingHTTPServer:
    static_dir = Path(static).resolve()
    handler = type("BoundHandler", (Handler,), {"scorer": Scorer(model_kind, checkpoint), "static_dir": static_dir})
    return ThreadingHTTPServer((host, port), partial(handler, directory=str(static_dir)))


def serve(port: int = 8000, host: str = "127.0.0.1", static: str = "docs", model_kind: str = "tabicl",
          checkpoint: str | None = None) -> int:
    if model_kind == "tabicl":
        try:
            resolve_checkpoint(checkpoint)  # fail fast; never fall back silently
        except MissingCheckpoint as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    httpd = make_server(port, host, static, model_kind, checkpoint)
    note = "" if Path(static).is_dir() else " (not found yet; serving a placeholder)"
    print(f"FoundationAgents [{MODEL_NAMES[model_kind]}] on http://{host}:{port}  static: {static}{note}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0
