"""Turn an uploaded draft log into the draft-review shape ``{"picks": [{pack_no, pick_no, pack, picked, pool}]}``.

Accepted now:
- MTG Arena's Player.log (``arenalog``), card ids named through the bundle's Arena id table;
- that shape itself (JSON), e.g. a draft saved by this tool or by ``cubebot.expert.load``;
- a 17Lands draft JSON as its draft page loads it (``{"picks": [{"pack_number", "pick_number", "available",
  "pick"}]}``), for someone reviewing their own draft;
- a simulator draft log (``python -m cubebot simulate``), choosing one seat.
"""

from __future__ import annotations

import json


def _with_pools(picks: list[dict]) -> list[dict]:
    pool, out = [], []
    for p in sorted(picks, key=lambda x: (x["pack_no"], x["pick_no"])):
        out.append({**p, "pool": list(pool)})
        pool.append(p["picked"])
    return out


def from_17lands(obj: dict) -> list[dict]:
    picks = []
    for pk in obj.get("picks") or []:
        pack = [c["name"] if isinstance(c, dict) else c for c in pk.get("available") or []]
        pick = pk.get("pick")
        picked = pick.get("name") if isinstance(pick, dict) else pick
        if pack and picked:
            picks.append({"pack_no": int(pk["pack_number"]), "pick_no": int(pk["pick_number"]) + 1,
                          "pack": pack, "picked": picked})
    return _with_pools(picks)


def from_sim(log: dict, seat: int = 0) -> list[dict]:
    picks = [{"pack_no": int(p["pack"]) - 1, "pick_no": int(p["pick"]), "pack": list(p["cards"]), "picked": p["picked"]}
             for p in log.get("picks") or [] if p.get("seat") == seat]
    return _with_pools(picks)


def parse(text: str, seat: int = 0, arena_names: dict | None = None, index: int = -1) -> dict:
    """Uploaded text -> {"picks": [...], "source": str, ...}; raises ValueError when the format isn't known.

    An Arena Player.log can hold several drafts: ``index`` picks one (default the latest), and the result
    lists them all under "drafts"."""
    if "Draft.Notify" in text or "EventPlayerDraftMakePick" in text or "BotDraft_" in text:
        from cubebot.review import arenalog

        found = arenalog.read(text)
        if not found:
            raise ValueError("this Arena log has no complete draft picks (Arena keeps only the last two sessions)")
        named = [arenalog.name_draft(d, arena_names or {}) for d in found]
        pick = named[index if -len(named) <= index < len(named) else -1]
        return {**pick, "source": "arena log",
                "drafts": [{"event": d["event"], "wins": d["wins"], "losses": d["losses"], "picks": len(d["picks"])}
                           for d in named],
                "index": named.index(pick)}
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    if isinstance(obj, dict):
        if "draft" in obj and isinstance(obj["draft"], dict):   # an expert-fetch record
            obj = obj["draft"]
        picks = obj.get("picks")
        if isinstance(picks, list) and picks:
            first = picks[0]
            if "picked" in first and "pack" in first and "seat" not in first:
                return {"picks": _with_pools([{k: p[k] for k in ("pack_no", "pick_no", "pack", "picked")} for p in picks]),
                        "source": "draft json"}
            if "available" in first:
                return {"picks": from_17lands(obj), "source": "17lands"}
            if "seat" in first:
                return {"picks": from_sim(obj, seat), "source": "simulator"}
    raise ValueError("couldn't read this draft log: upload Arena's Player.log or a draft JSON")
