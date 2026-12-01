"""Local web server for the draft viewer: ``python -m cubebot draft-viewer``.

Serves viewer/index.html plus a tiny JSON API so drafts can be started from the page:

    GET /api/info                              cubes on disk and bot line-ups
    GET /api/draft?cube=lsv&bots=cubecobra&seed=7   run a draft, save it, return the log
    GET /drafts/<file>.json                    a saved draft log
"""

from __future__ import annotations

import json
import mimetypes
import random
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cubebot import config
from cubebot.sim.bots import BOTS
from cubebot.sim.cube import Cube
from cubebot.sim.engine import run_draft

VIEWER_DIR = config.ROOT / "viewer"
CUBES_DIR = config.DERIVED_DIR / "sim_cubes"
DRAFTS_DIR = config.DERIVED_DIR / "drafts"
SEATS = 8


def lineup(spec: str, seats: int = SEATS) -> list[str]:
    """'cubecobra' -> 8 x cubecobra; 'cubecobra+heuristic' alternates seats."""
    names = [s.strip() for s in spec.replace(",", "+").split("+") if s.strip()]
    for n in names:
        if n not in BOTS:
            raise KeyError(f"unknown bot {n!r}; known: {', '.join(BOTS)}")
    if not names:
        raise ValueError("no bots given")
    return [names[i % len(names)] for i in range(seats)]


def available_cubes() -> list[dict]:
    out = []
    for p in sorted(CUBES_DIR.glob("*.json")):
        try:
            head = json.loads(p.read_text(encoding="utf-8"))
            out.append({"key": p.stem, "name": head.get("name", p.stem), "cards": len(head.get("cards", []))})
        except (OSError, ValueError):
            continue
    return out


def save_log(log: dict, out_dir: Path = DRAFTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    bots = "+".join(dict.fromkeys(s["bot"] for s in log["seats"]))
    path = out_dir / f"{log['cube']['key']}_{bots}_seed{log['seed']}.json"
    path.write_text(json.dumps(log), encoding="utf-8")
    return path


class Handler(BaseHTTPRequestHandler):
    lock = threading.Lock()  # one draft at a time (the model is shared)

    def log_message(self, fmt, *args):  # quieter console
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

    def do_GET(self) -> None:  # noqa: N802
        url = urllib.parse.urlparse(self.path)
        q = {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self._send(200, (VIEWER_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/info":
                return self._json(200, {"cubes": available_cubes(), "bots": list(BOTS),
                                        "lineups": ["cubecobra", "heuristic", "cubecobra+heuristic", "random"]})
            if url.path == "/api/draft":
                cube_path = CUBES_DIR / f"{Path(q.get('cube', '')).name}.json"
                if not cube_path.exists():
                    return self._json(404, {"error": f"no cube {q.get('cube')!r}; run python -m cubebot sim-cube"})
                seed = int(q["seed"]) if q.get("seed") else random.randrange(2**31)
                with self.lock:
                    log = run_draft(Cube.load(cube_path), lineup(q.get("bots", "cubecobra")), seed=seed)
                saved = save_log(log)
                return self._json(200, {"log": log, "saved_as": "drafts/" + saved.name})
            if url.path.startswith("/drafts/"):
                p = DRAFTS_DIR / Path(urllib.parse.unquote(url.path)).name
                if p.exists():
                    return self._send(200, p.read_bytes(), "application/json")
            if url.path == "/card_images.json":  # CDN image URLs (see cubebot.cardimages)
                p = config.ROOT / "labeling" / "card_images.json"
                if p.is_file():
                    return self._send(200, p.read_bytes(), "application/json")
            if url.path == "/card_names.json":  # shared name -> Scryfall id map (see cubebot.cardnames)
                p = config.ROOT / "labeling" / "card_names.json"
                if p.is_file():
                    return self._send(200, p.read_bytes(), "application/json")
            static = VIEWER_DIR / Path(url.path).name
            if url.path.count("/") == 1 and static.is_file():
                return self._send(200, static.read_bytes(), mimetypes.guess_type(static.name)[0] or "application/octet-stream")
            self._json(404, {"error": "not found"})
        except Exception as e:  # surface bot/model errors in the page
            self._json(500, {"error": f"{type(e).__name__}: {e}"})


def serve(port: int = 8766, open_browser: bool = True) -> None:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Draft viewer at {url}  (Ctrl+C to stop)")
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
