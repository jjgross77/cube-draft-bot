"""Read drafts from MTG Arena's own log (Player.log / Player-prev.log).

Arena writes these with detailed logs on (Options > Account > Detailed Logs; the 17Lands client turns it on).
Windows: ``%USERPROFILE%\\AppData\\LocalLow\\Wizards Of The Coast\\MTGA\\Player.log``; Mac:
``~/Library/Logs/Wizards Of The Coast/MTGA/Player.log``. Arena keeps only this session's and the previous one's.

Lines used (human pod drafts; values are Arena card ids, "grpIds"):

- ``[UnityCrossThreadLogger]Draft.Notify {"draftId", "SelfPack": 1-3, "SelfPick": 1-15, "PackCards": "id,id,..."}``
  the pack in front of you;
- ``==> EventPlayerDraftMakePick {"id", "request": "<json: DraftId, GrpIds: [id], Pack, Pick>"}`` your pick;
- ``==> DraftCompleteDraft`` / ``EventJoin`` requests carry ``EventName``;
- ``==> EventSetDeckV3`` (request ``Deck: {MainDeck, Sideboard: [{cardId, quantity}]}``) the deck you registered;
- responses with ``CurrentWins`` / ``CurrentLosses`` the record so far.

Quick (bot) drafts use other messages (``BotDraft_DraftStatus`` / ``BotDraft_DraftPick`` with ``DraftPack`` and
``PickedCards``); they are read the same way where their payload has those fields.

Nothing account-related (ids, tokens, inventory) is kept: only card ids, pack/pick numbers, event names,
decks and records.
"""

from __future__ import annotations

import json
import re

_NOTIFY = re.compile(r"Draft\.Notify (\{.*\})\s*$")
_REQ = re.compile(r"==> (\w+) (\{.*\})\s*$")
_RESP = re.compile(r"<== (\w+)\(")


def _loads(s: str):
    try:
        return json.loads(s)
    except ValueError:
        return None


def _ids(v) -> list[int]:
    if isinstance(v, str):
        return [int(x) for x in v.split(",") if x.strip().isdigit()]
    if isinstance(v, list):
        return [int(x) for x in v if str(x).isdigit()]
    return []


def _deck(d: dict) -> dict:
    def cards(rows):
        out: dict[int, int] = {}
        for r in rows or []:
            cid = r.get("cardId") if isinstance(r, dict) else None
            if cid is not None:
                out[int(cid)] = out.get(int(cid), 0) + int(r.get("quantity", 1))
        return out
    return {"main": cards(d.get("MainDeck")), "side": cards(d.get("Sideboard"))}


def read(text: str) -> list[dict]:
    """Log text -> drafts: [{"draft_id", "event", "picks": [{pack_no 0-2, pick_no, pack: [grpId], picked: grpId}],
    "deck": {"main": {grpId: n}, "side": {...}} | None, "wins", "losses"}], oldest first."""
    drafts: dict[str, dict] = {}
    order: list[str] = []
    packs: dict[tuple, list[int]] = {}
    current = None            # last draft id seen
    event = None
    pending_resp = None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if pending_resp:
            obj = _loads(line.strip())
            pending_resp = None
            if isinstance(obj, dict):
                courses = obj.get("Courses") or ([obj["Course"]] if isinstance(obj.get("Course"), dict) else [obj])
                for c in courses:
                    if not isinstance(c, dict):
                        continue
                    ev = c.get("InternalEventName")
                    for did in reversed(order):
                        d = drafts[did]
                        if d["event"] in (None, ev):
                            if "CurrentWins" in c or "CurrentLosses" in c:  # Arena leaves out a count of 0
                                d["wins"], d["losses"] = c.get("CurrentWins", 0), c.get("CurrentLosses", 0)
                            if isinstance(c.get("CourseDeck"), dict) and c["CourseDeck"].get("MainDeck"):
                                d["deck"] = _deck(c["CourseDeck"])
                            break
            continue
        m = _NOTIFY.search(line)
        if m:
            obj = _loads(m.group(1)) or {}
            did = obj.get("draftId")
            if did:
                if did not in drafts:
                    drafts[did] = {"draft_id": did, "event": event, "picks": [], "deck": None, "wins": None, "losses": None}
                    order.append(did)
                current = did
                packs[(did, int(obj.get("SelfPack", 0)), int(obj.get("SelfPick", 0)))] = _ids(obj.get("PackCards"))
            continue
        m = _REQ.search(line)
        if m:
            method, outer = m.group(1), _loads(m.group(2)) or {}
            req = outer.get("request")
            req = _loads(req) if isinstance(req, str) else req
            if not isinstance(req, dict):
                continue
            if method in ("EventJoin", "DraftCompleteDraft") and req.get("EventName"):
                event = req["EventName"]
                if method == "DraftCompleteDraft" and current and drafts[current]["event"] is None:
                    drafts[current]["event"] = event
            elif method == "EventPlayerDraftMakePick":
                did = req.get("DraftId") or current
                if did not in drafts:
                    drafts[did] = {"draft_id": did, "event": event, "picks": [], "deck": None, "wins": None, "losses": None}
                    order.append(did)
                pk, pi = int(req.get("Pack", 0)), int(req.get("Pick", 0))
                got = _ids(req.get("GrpIds")) or _ids([req.get("GrpId")])
                pack = packs.get((did, pk, pi), [])
                if got:
                    drafts[did]["picks"].append({"pack_no": pk - 1, "pick_no": pi, "pack": pack, "picked": got[0]})
            elif method == "BotDraft_DraftPick":
                p = req.get("PickInfo") or req
                did = current or "bot-draft"
                if did not in drafts:
                    drafts[did] = {"draft_id": did, "event": req.get("EventName") or event, "picks": [], "deck": None,
                                   "wins": None, "losses": None}
                    order.append(did)
                got = _ids(p.get("CardIds") or [p.get("CardId")])
                pk, pi = int(p.get("PackNumber", 0)) + 1, int(p.get("PickNumber", 0)) + 1
                if got:
                    drafts[did]["picks"].append({"pack_no": pk - 1, "pick_no": pi, "pack": packs.get((did, pk, pi), []),
                                                 "picked": got[0]})
            elif method in ("EventSetDeckV3", "EventSetDeckV2") and isinstance(req.get("Deck"), dict):
                ev = req.get("EventName")
                for did in reversed(order):
                    if drafts[did]["event"] in (None, ev):
                        drafts[did]["deck"] = _deck(req["Deck"])
                        drafts[did]["event"] = drafts[did]["event"] or ev
                        break
            continue
        m = _RESP.search(line)
        if m and m.group(1) in ("EventGetCoursesV2", "EventSetDeckV3", "EventSetDeckV2", "EventClaimPrize",
                                "DraftCompleteDraft", "EventJoin"):
            pending_resp = True
            continue
        if "DraftPack" in line and "{" in line:   # bot drafts: BotDraft_DraftStatus responses carry the pack
            obj = _loads(line[line.index("{"):]) or {}
            p = obj.get("Payload")
            p = _loads(p) if isinstance(p, str) else (p or obj)
            if isinstance(p, dict) and p.get("DraftPack") is not None:
                did = current or "bot-draft"
                if did not in drafts:
                    drafts[did] = {"draft_id": did, "event": p.get("EventName") or event, "picks": [], "deck": None,
                                   "wins": None, "losses": None}
                    order.append(did)
                    current = did
                packs[(did, int(p.get("PackNumber", 0)) + 1, int(p.get("PickNumber", 0)) + 1)] = _ids(p.get("DraftPack"))
    return [drafts[d] for d in order if drafts[d]["picks"]]


def name_draft(d: dict, names: dict) -> dict:
    """grpIds -> card names (``names``: {str(grpId): name}); unknown ids stay as "#<id>"."""
    nm = lambda i: names.get(str(i)) or f"#{i}"
    picks, pool = [], []
    for p in sorted(d["picks"], key=lambda x: (x["pack_no"], x["pick_no"])):
        pack = [nm(i) for i in p["pack"]] or [nm(p["picked"])]
        picks.append({"pack_no": p["pack_no"], "pick_no": p["pick_no"], "pack": pack, "picked": nm(p["picked"]),
                      "pool": list(pool)})
        pool.append(nm(p["picked"]))
    deck = None
    if d.get("deck"):
        deck = {k: {nm(i): n for i, n in v.items()} for k, v in d["deck"].items()}
    unknown = sorted({x for p in picks for x in p["pack"] if x.startswith("#")})
    return {"picks": picks, "deck": deck, "event": d.get("event"), "wins": d.get("wins"), "losses": d.get("losses"),
            "draft_id": d.get("draft_id"), "unknown_ids": unknown}
