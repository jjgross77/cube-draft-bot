"""Deck review web app: ``python -m cubebot deck-review`` (local server) and ``review-site`` (static build).

Local server routes:

    GET  /                  review/index.html
    GET  /api/info          engine, whether screenshot reading is set up, cube lists
    POST /api/review        {"text": "<Arena export>"} or {"main": {...}, "side": {...}}, optional "cube"
    POST /api/draft         {"text": "<draft log>", "seat"} -> per-pick ratings and a summary
    POST /api/read          {"images": [{"media_type", "data" (base64)}], "cube"} -> deck list (Claude vision)
    GET  /data/<file>       the review bundle (data/derived/review_bundle)
    GET  /py/<path>         the Python modules the static site runs in the browser (Pyodide)

The static build (``review-site``) is the same page plus /data and /py as files; with no /api the page
runs the reviewer in the browser instead.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cubebot import config
from cubebot.review import bundle

PAGE_DIR = config.ROOT / "review"
PKG = config.ROOT / "cubebot"
# Modules the reviewer imports (numpy only); the browser loads exactly these.
PY_FILES = [
    "__init__.py", "config.py", "cards.py", "deckfeatures.py", "lanes.py",
    "evaluators/__init__.py", "evaluators/context.py", "evaluators/outcome.py",
    "evaluators/builder.py", "evaluators/cohesion.py", "evaluators/support.py",
    "review/__init__.py", "review/core.py", "review/lessons.py", "review/trees.py", "review/draft.py", "review/draftlog.py",
    "review/arenalog.py", "review/pickmodel.py",
    "resources/__init__.py", "resources/card_aliases.json",
]
DATA_FILES = ["cards.json", "model.json", "meta.json", "images.json", "pickmodel.json", "arena_ids.json"]
MAX_BODY = 12 * 1024 * 1024
MAX_IMAGES = 4


class App:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self._rv = None
        self._lock = threading.Lock()

    @property
    def reviewer(self):
        with self._lock:
            if self._rv is None:
                from cubebot.review.core import Reviewer

                if not (self.data_dir / "model.json").exists():
                    raise FileNotFoundError(f"no review bundle in {self.data_dir}; run python -m cubebot review-bundle")
                self._rv = Reviewer.load(self.data_dir)
            return self._rv

    def info(self) -> dict:
        from cubebot.review import vision

        cubes = {}
        meta = self.data_dir / "meta.json"
        if meta.exists():
            cubes = {k: v["name"] for k, v in json.loads(meta.read_text(encoding="utf-8")).get("cubes", {}).items()}
        return {"engine": "server", "vision": vision.available(), "cubes": cubes,
                "bundle": meta.exists()}

    def review(self, body: dict) -> dict:
        from cubebot.review.core import parse_decklist

        rv = self.reviewer
        if body.get("text"):
            main, side, bad = parse_decklist(body["text"])
        else:
            main, side, bad = body.get("main") or {}, body.get("side") or {}, []
        if not main:
            raise ValueError("no deck cards found")
        res = rv.review(main, side, cube=body.get("cube") or None)
        res["unparsed_lines"] = bad
        return res

    def draft(self, body: dict) -> dict:
        from cubebot.review import draftlog
        from cubebot.review.draft import review_draft

        rv = self.reviewer
        d = draftlog.parse(body.get("text", ""), int(body.get("seat") or 0), rv.arena_names,
                           int(body["index"]) if body.get("index") not in (None, "") else -1)
        r = review_draft(d, rv)
        r.update({k: d[k] for k in ("source", "drafts", "index", "event", "wins", "losses", "deck", "unknown_ids") if k in d})
        return r

    def read(self, body: dict) -> dict:
        from cubebot.review import vision
        from cubebot.review.core import format_decklist

        if not vision.available():
            raise PermissionError("screenshot reading isn't set up here (needs ANTHROPIC_API_KEY)")
        imgs = body.get("images") or []
        if not imgs or len(imgs) > MAX_IMAGES:
            raise ValueError(f"send 1 to {MAX_IMAGES} images")
        images = [(i.get("media_type", "image/png"), base64.b64decode(i["data"])) for i in imgs]
        cube = body.get("cube")
        names = None
        try:
            names = self.reviewer.meta.get("cubes", {}).get(cube, {}).get("cards") if cube else None
        except FileNotFoundError:
            pass
        out = vision.read_screenshots(images, names)
        out["text"] = format_decklist(out["main"], out["side"])
        return out


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self) -> None:
            path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
            if path in ("/", "/index.html"):
                return self._send(200, (PAGE_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/info":
                return self._json(200, app.info())
            if path == "/config.json":  # the static site's settings; the server needs none
                return self._json(200, {})
            if path.startswith("/data/") and path[6:] in DATA_FILES:
                p = app.data_dir / path[6:]
                if p.is_file():
                    return self._send(200, p.read_bytes(), "application/json")
            if path.startswith("/py/") and path[4:] in PY_FILES:
                return self._send(200, (PKG / path[4:]).read_bytes(), "text/plain; charset=utf-8")
            if path == "/py/manifest.json":
                return self._json(200, {"files": PY_FILES})
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._json(413, {"error": "request too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if path == "/api/review":
                    return self._json(200, app.review(body))
                if path == "/api/draft":
                    return self._json(200, app.draft(body))
                if path == "/api/read":
                    return self._json(200, app.read(body))
                return self._json(404, {"error": "not found"})
            except PermissionError as e:
                self._json(403, {"error": str(e)})
            except (ValueError, KeyError, FileNotFoundError) as e:
                self._json(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001 - surface the reason on the page
                self._json(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def serve(port: int = 8767, data_dir: Path = bundle.OUT, open_browser: bool = True, host: str = "127.0.0.1") -> None:
    app = App(data_dir)
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}"
    print(f"deck review at {url}  (bundle: {data_dir})  Ctrl+C to stop")
    if open_browser:
        import webbrowser

        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def build_site(out: Path, data_dir: Path = bundle.OUT, vision_url: str | None = None) -> Path:
    """Static copy for any static host (GitHub Pages, Cloudflare Pages, ...): page + data + Python sources."""
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(PAGE_DIR / "index.html", out / "index.html")
    (out / "data").mkdir(exist_ok=True)
    for f in DATA_FILES:
        if (data_dir / f).exists():
            shutil.copy(data_dir / f, out / "data" / f)
    for f in PY_FILES:
        dst = out / "py" / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PKG / f, dst)
    (out / "py" / "manifest.json").write_text(json.dumps({"files": PY_FILES}), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({"vision_url": vision_url or os.environ.get("REVIEW_VISION_URL")}),
                                     encoding="utf-8")
    return out
