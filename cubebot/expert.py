"""An expert's own 17Lands cube history (``python -m cubebot expert-fetch`` / ``expert-report``).

Fetches one user's public 17Lands history (the user_history link they share), keeps cube events,
and saves each draft's picks, decks and match results as raw JSON under ``data/<name>_17lands/``
(gitignored; never committed). Requests are polite: one at a time, a pause between requests,
backing off on 429.

Endpoints used (the ones the 17Lands pages call):
- ``/api/user_history/events/<user>?start_date=&end_date=[&cursor=]`` -> events (paginated)
- ``/data/draft?draft_id=`` -> picks: pack contents ("available") and the pick, per pick
- ``/api/deck/draft/?draft_id=&deck_index=`` -> a deck: maindeck and sideboard
- ``/data/event_details?draft_id=`` -> match and game results

The loader turns them into the same shapes as our 17Lands public-data records: pick rows
(pack, pick, pool, pack/pick number) and deck records (maindeck, sideboard, wins, losses), with
card names canonicalized through ``cards.normalize`` aliases at match time.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from cubebot import config

BASE = "https://www.17lands.com"
UA = "Mozilla/5.0 (compatible; cube-draft-bot research script)"


def out_dir(name: str = "jonathan") -> Path:
    return config.DATA_DIR / f"{name}_17lands"


PAUSE = float(__import__("os").environ.get("EXPERT_FETCH_PAUSE", "1.5"))
_refused = [0]  # consecutive 403s: more than a few in a row means we're being refused, not one private event


def _get(path: str, pause: float | None = None, tries: int = 6) -> dict | list:
    pause = PAUSE if pause is None else pause
    url = BASE + path
    for i in range(tries):
        time.sleep(pause)
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                _refused[0] = 0
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 403:
                _refused[0] += 1
                if _refused[0] >= 3:
                    raise RuntimeError("17Lands refused 3 requests in a row (403): stopping; rerun later to resume") from e
            if e.code in (429, 502, 503):
                wait = float(e.headers.get("Retry-After") or 0) or 10 * 2 ** i
                print(f"  {e.code} on {path[:60]}; waiting {wait:.0f}s")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"gave up on {url}")


def is_cube(event: dict) -> bool:
    return "cube" in (event.get("expansion") or "").lower() or "cube" in (event.get("format") or "").lower()


def fetch(user: str, start: str = "2019-01-01", end: str = "2026-12-31", name: str = "jonathan", log=print,
          only: str | None = "Cube - Powered") -> dict:
    d = out_dir(name)
    (d / "drafts").mkdir(parents=True, exist_ok=True)
    events, cursor = [], None
    cached = d / "events.json"
    listing = True
    if cached.exists() and __import__("os").environ.get("EXPERT_REUSE_EVENTS"):  # resume without re-listing
        events, listing = json.loads(cached.read_text(encoding="utf-8")), False
    while listing:
        q = f"/api/user_history/events/{user}?start_date={start}T00:00:00-08:00&end_date={end}T23:59:59-08:00"
        page = _get(q + (f"&cursor={cursor}" if cursor else ""))
        events += page.get("events") or []
        cursor = page.get("next_cursor")
        log(f"events: {len(events)}")
        if not cursor or not page.get("events"):
            break
    (d / "events.json").write_text(json.dumps(events, indent=1), encoding="utf-8")
    cube = [e for e in events if is_cube(e)]
    log(f"{len(events)} events, {len(cube)} cube events: {dict(Counter(e['expansion'] for e in cube))}")
    if only:
        cube = [e for e in cube if e.get("expansion") == only]
        log(f"fetching only {only!r}: {len(cube)} events")
    for k, e in enumerate(cube, 1):
        p = d / "drafts" / f"{e['id']}.json"
        if p.exists():
            continue
        rec = {"event": e, "errors": {}}

        def get_or_note(key, path):  # some events refuse a part (403): keep the rest, note it
            try:
                return _get(path)
            except urllib.error.HTTPError as err:
                if err.code not in (403, 404):
                    raise
                rec["errors"][key] = err.code
                return None

        if e.get("has_picks"):
            rec["draft"] = get_or_note("draft", f"/data/draft?draft_id={e['id']}")
        # (no walrus here: `d := ...` inside a comprehension rebinds the enclosing `d`, the output dir)
        decks = (get_or_note(f"deck{i}", f"/api/deck/draft/?draft_id={e['id']}&deck_index={i}")
                 for i in range(e.get("deck_count") or 0))
        rec["decks"] = [dk for dk in decks if dk is not None]
        rec["details"] = get_or_note("details", f"/data/event_details?draft_id={e['id']}")
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec), encoding="utf-8")
        tmp.replace(p)
        log(f"  [{k}/{len(cube)}] {e['event_time']} {e['expansion']} {e['wins']}-{e['losses']}")
    return {"events": len(events), "cube_events": len(cube)}


# ---------------------------------------------------------------- loading


def _deck_cards(deck: dict) -> tuple[dict[str, int], dict[str, int]]:
    deck = deck.get("data", deck)  # the deck API wraps the deck in {"copyright", "notes", "data"}
    cards = deck.get("cards") or {}
    out = {}
    for g in deck.get("groups") or []:
        c = Counter(cards[str(i)]["name"] for i in g.get("cards") or [] if str(i) in cards)
        out[g.get("name", "").lower()] = dict(c)
    return out.get("maindeck", {}), out.get("sideboard", {})


def load(name: str = "jonathan") -> list[dict]:
    """One record per cube draft: event info, ``picks`` [{pack_no, pick_no, pack, picked, pool}],
    ``decks`` [{maindeck, sideboard}], and match results."""
    out = []
    for p in sorted((out_dir(name) / "drafts").glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        e = rec["event"]
        picks, pool = [], []
        for pk in sorted((rec.get("draft") or {}).get("picks") or [], key=lambda x: (x["pack_number"], x["pick_number"])):
            pack = [c["name"] for c in pk.get("available") or []]
            picked = (pk.get("pick") or {}).get("name")
            if not picked or not pack:
                continue
            picks.append({"pack_no": pk["pack_number"], "pick_no": pk["pick_number"] + 1, "pack": pack,
                          "picked": picked, "pool": list(pool)})
            pool.append(picked)
        decks = []
        for dk in rec.get("decks") or []:
            main, side = _deck_cards(dk)
            dd = dk.get("data", dk)
            decks.append({"maindeck": main, "sideboard": side, "main_colors": dd.get("main_colors"),
                          "splash_colors": dd.get("splash_colors")})
        det = (rec.get("details") or {}).get("details") or {}
        games = [(g.get("won"), g.get("deck_index")) for m in det.get("match_results") or [] for g in m.get("game_results") or []]
        out.append({"draft_id": e["id"], "expansion": e["expansion"], "format": e["format"], "time": e["event_time"],
                    "wins": e["wins"], "losses": e["losses"], "colors": e.get("colors"), "picks": picks, "decks": decks,
                    "games": len(games), "game_wins": sum(bool(w) for w, _ in games)})
    return out
