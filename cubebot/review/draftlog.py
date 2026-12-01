"""Turn an uploaded draft log into the draft-review shape ``{"picks": [{pack_no, pick_no, pack, picked, pool}]}``.

Accepted now:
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


def parse(text: str, seat: int = 0) -> dict:
    """Uploaded text -> {"picks": [...], "source": str}; raises ValueError when the format isn't known."""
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
    raise ValueError("couldn't read this draft log; send a draft JSON (Arena Player.log support is coming)")
