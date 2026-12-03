"""Local web server for the draft simulator: ``python -m cubebot draft-viewer``.

Two pages: ``/`` watches bot drafts (viewer/index.html) and ``/table`` lets people draft at a table of bots
(viewer/table.html). The JSON API:

    GET  /api/info                              cubes on disk, bots and line-ups, whether the real builder is on
    GET  /api/draft?cube=lsv&bots=ours_running&seed=7   run a bot draft, save it, return the log
    POST /api/table   {"cube", "bots", "players": ["Jonathan", "Sam"], "seed"?, "advisor"?}
                      -> {"id", "players": [{"name", "seat", "token"}]}   a table with human seats
    GET  /api/table/<id>?token=T                that seat's view (pack, pool, who the table waits for)
    POST /api/table/<id>/pick {"token", "card"} pick a card; the bots then play on in the background
    GET  /drafts/<file>.json                    a saved draft log

Decks are built with the real deckbuilder (``evaluators.builder``) and scored with the outcome model when
their data is on disk (the desktop); otherwise the bots' own or the simple builder runs, unscored.
Start with ``--host 0.0.0.0`` so friends on the same network can join a table from their own browser.
"""

from __future__ import annotations

import json
import mimetypes
import random
import secrets
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cubebot import config
from cubebot.sim.bots import BOTS
from cubebot.sim.cube import Cube
from cubebot.sim.engine import HUMAN, DraftTable

VIEWER_DIR = config.ROOT / "viewer"
CUBES_DIR = config.DERIVED_DIR / "sim_cubes"
DRAFTS_DIR = config.DERIVED_DIR / "drafts"
SEATS = 8
DEFAULT_BOTS = "ours_running"
DEFAULT_ADVISOR = "ours_running"
LINEUPS = ["ours_running", "ours_running+cubecobra", "cubecobra", "heuristic", "cubecobra+heuristic", "random"]
TABLE_TTL_S = 12 * 3600


def lineup(spec: str, seats: int = SEATS) -> list[str]:
    """'cubecobra' -> 8 x cubecobra; 'cubecobra+heuristic' alternates seats."""
    names = [s.strip() for s in spec.replace(",", "+").split("+") if s.strip()]
    for n in names:
        if n not in BOTS:
            raise KeyError(f"unknown bot {n!r}; known: {', '.join(BOTS)}")
    if not names:
        raise ValueError("no bots given")
    return [names[i % len(names)] for i in range(seats)]


def human_seats(n_humans: int, seats: int = SEATS) -> list[int]:
    """Spread human players around the table (2 players at 8 seats -> seats 0 and 4)."""
    if not 0 <= n_humans <= seats:
        raise ValueError(f"between 0 and {seats} players")
    return [round(i * seats / n_humans) for i in range(n_humans)] if n_humans else []


def table_lineup(bots: str, players: list[str], seats: int = SEATS) -> tuple[list[str], list[str | None]]:
    """Seat list (bot names and "human") and per-seat display names for a table with ``players``."""
    order = lineup(bots, seats)
    names: list[str | None] = [None] * seats
    for name, s in zip(players, human_seats(len(players), seats)):
        order[s], names[s] = HUMAN, (name or "Player").strip()[:24] or "Player"
    return order, names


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


# ---------------------------------------------------------------- real deckbuilder + deck scores (optional)

_eval: dict = {}


def _evaluators():
    """(ctx, outcome model) when the data is on disk, else None. Loaded once."""
    if "v" not in _eval:
        try:
            from cubebot.__main__ import _raw_17l
            from cubebot.evaluators.context import load_or_build
            from cubebot.evaluators.outcome import OutcomeModel

            game = _raw_17l("game")
            if not game.exists():
                raise FileNotFoundError(game)
            ctx = load_or_build(game, log=lambda *a, **k: None)
            try:
                om = OutcomeModel.load()
            except Exception:  # noqa: BLE001
                om = None
            _eval["v"] = (ctx, om)
        except Exception as e:  # noqa: BLE001 - the simulator works without the evaluators
            _eval["v"] = None
            _eval["why"] = f"{type(e).__name__}: {e}"
    return _eval["v"]


def builder_for(cube: Cube):
    """``build_deck(pool, cube)`` from the real deckbuilder, or None when its data isn't available."""
    ev = _evaluators()
    if ev is None:
        return None
    from cubebot.evaluators import builder as B

    ctx = ev[0]
    cube_id = 1 if cube.key.lower().startswith("lsv") else 0
    return B.sim_builder(ctx, lambda names, _cube: B.card_values(names, ctx, cube_id))


def score_decks(log: dict) -> None:
    """Add ``predicted_wr`` (outcome model, high-skill pilot) to each deck in place, when available."""
    ev = _evaluators()
    if ev is None or ev[1] is None:
        return
    ctx, om = ev
    for d in log.get("decks", []):
        deck: dict[str, int] = {}
        for n in d["main"]:
            deck[n] = deck.get(n, 0) + 1
        for n, k in d.get("basics", {}).items():
            deck[n] = deck.get(n, 0) + k
        try:
            d["predicted_wr"] = round(om.score_deck(deck, ctx), 4)
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------- tables with human seats

class Table:
    def __init__(self, table: DraftTable, tokens: dict[str, int]):
        self.t, self.tokens = table, tokens
        self.lock = threading.Lock()
        self.busy = False
        self.error: str | None = None
        self.saved_as: str | None = None
        self.touched = time.time()

    def advance(self) -> None:
        """Bots play on (off the request thread); save the log when the draft ends."""
        try:
            with self.lock:
                self.t.advance()
                if self.t.done and self.saved_as is None:
                    log = self.t.log()
                    score_decks(log)
                    self.t.decks = log["decks"]
                    self.saved_as = "drafts/" + save_log(log).name
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.busy = False

    def state(self, seat: int) -> dict:
        with self.lock:
            st = self.t.seat_state(seat)
        st.update(busy=self.busy, error=self.error, saved_as=self.saved_as, seed=self.t.seed,
                  cube={"key": self.t.cube.key, "name": self.t.cube.name})
        return st


TABLES: dict[str, Table] = {}
_tables_lock = threading.Lock()


def create_table(cube: Cube, bots: str, players: list[str], seed: int | None = None,
                 advisor: str | None = DEFAULT_ADVISOR, background: bool = True) -> tuple[str, list[dict]]:
    if not players:
        raise ValueError("a table needs at least one player")
    order, names = table_lineup(bots, players)
    dt = DraftTable(cube, order, seed=seed, builder=builder_for(cube), advisor=advisor or None, names=names)
    tokens = {secrets.token_urlsafe(9): s for s in range(len(order)) if order[s] == HUMAN}
    table = Table(dt, tokens)
    tid = secrets.token_urlsafe(6)
    with _tables_lock:
        now = time.time()
        for k in [k for k, v in TABLES.items() if now - v.touched > TABLE_TTL_S]:
            del TABLES[k]
        TABLES[tid] = table
    table.busy = True
    (threading.Thread(target=table.advance, daemon=True).start() if background else table.advance())
    return tid, [{"name": dt.names[s], "seat": s, "token": tok} for tok, s in tokens.items()]


def table_pick(tid: str, token: str, card: str, background: bool = True) -> None:
    table = TABLES.get(tid)
    if table is None:
        raise KeyError("no such table (the server may have restarted)")
    seat = table.tokens.get(token)
    if seat is None:
        raise PermissionError("not a seat at this table")
    with table.lock:
        table.touched = time.time()
        table.t.pick(seat, card, advance=False)
        table.busy = True
    (threading.Thread(target=table.advance, daemon=True).start() if background else table.advance())


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    lock = threading.Lock()  # one bot-only draft at a time (the model is shared)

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

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _cube(self, key: str) -> Cube | None:
        path = CUBES_DIR / f"{Path(key or '').name}.json"
        return Cube.load(path) if path.exists() else None

    def do_POST(self) -> None:  # noqa: N802
        url = urllib.parse.urlparse(self.path)
        try:
            body = self._body()
            if url.path == "/api/table":
                cube = self._cube(body.get("cube", ""))
                if cube is None:
                    return self._json(404, {"error": f"no cube {body.get('cube')!r}; run python -m cubebot sim-cube"})
                players = [str(p) for p in body.get("players") or ["You"]][:SEATS]
                seed = int(body["seed"]) if body.get("seed") not in (None, "") else None
                tid, seats = create_table(cube, body.get("bots") or DEFAULT_BOTS, players, seed,
                                          body.get("advisor", DEFAULT_ADVISOR))
                return self._json(200, {"id": tid, "players": seats})
            parts = url.path.strip("/").split("/")
            if len(parts) == 4 and parts[:2] == ["api", "table"] and parts[3] == "pick":
                table_pick(parts[2], body.get("token", ""), body.get("card", ""))
                return self._json(200, {"ok": True})
            self._json(404, {"error": "not found"})
        except KeyError as e:
            self._json(404, {"error": str(e).strip("'\"")})
        except (PermissionError, ValueError) as e:
            self._json(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def do_GET(self) -> None:  # noqa: N802
        url = urllib.parse.urlparse(self.path)
        q = {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self._send(200, (VIEWER_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path in ("/table", "/table.html"):
                return self._send(200, (VIEWER_DIR / "table.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/info":
                return self._json(200, {"cubes": available_cubes(), "bots": list(BOTS), "lineups": LINEUPS,
                                        "default_bots": DEFAULT_BOTS, "advisor": DEFAULT_ADVISOR,
                                        "real_builder": _evaluators() is not None, "seats": SEATS})
            if url.path == "/api/draft":
                cube = self._cube(q.get("cube", ""))
                if cube is None:
                    return self._json(404, {"error": f"no cube {q.get('cube')!r}; run python -m cubebot sim-cube"})
                seed = int(q["seed"]) if q.get("seed") else random.randrange(2**31)
                with self.lock:
                    dt = DraftTable(cube, lineup(q.get("bots", DEFAULT_BOTS)), seed=seed, builder=builder_for(cube))
                    dt.advance()
                    log = dt.log()
                score_decks(log)
                saved = save_log(log)
                return self._json(200, {"log": log, "saved_as": "drafts/" + saved.name})
            parts = url.path.strip("/").split("/")
            if len(parts) == 3 and parts[:2] == ["api", "table"]:
                table = TABLES.get(parts[2])
                if table is None:
                    return self._json(404, {"error": "no such table (the server may have restarted)"})
                seat = table.tokens.get(q.get("token", ""))
                if seat is None:
                    return self._json(403, {"error": "not a seat at this table"})
                return self._json(200, table.state(seat))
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


def serve(port: int = 8766, open_browser: bool = True, host: str = "127.0.0.1") -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Draft simulator at {url}  (draft at a table: {url}table)  Ctrl+C to stop")
    if host not in ("127.0.0.1", "localhost"):
        import socket

        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("10.255.255.255", 1))
                lan = s.getsockname()[0]
            print(f"Friends on your network can join at http://{lan}:{port}/table")
        except OSError:
            pass
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
