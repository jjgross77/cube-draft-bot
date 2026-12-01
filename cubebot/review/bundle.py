"""Export the review bundle: ``python -m cubebot review-bundle`` (run on the desktop, where the data is).

Writes ``data/derived/review_bundle/`` (override with ``--out``), a few plain JSON files the review page and the
local server load. Nothing in them needs scikit-learn, torch or the raw data at run time:

- ``model.json``   the outcome model's trees (``trees.export``) and feature names
- ``cards.json``   per-card rules facts, card power (17Lands GIH or the model's fallback) and lane profile,
                   for every card the context knows plus every Arena card in the Scryfall oracle file
- ``meta.json``    lanes, lane roles, reference distributions over 17Lands decks, cube card lists
- ``images.json``  Scryfall CDN image URLs (normal size)
- ``pickmodel.json`` our draft model folded to numpy arrays for draft review (``pickmodel.export``)
- ``arena_ids.json`` Arena card id -> name, for reading drafts from Arena's Player.log

Everything comes from the public 17Lands dataset, Scryfall bulk data and our own models; no user's
personal history goes in.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np

from cubebot import config
from cubebot import deckfeatures as dfx

OUT = config.DERIVED_DIR / "review_bundle"
QS = np.linspace(0, 100, 21)
REF_METRICS = ["power_mean", "power_top10", "castability_shortfall", "lands", "interaction", "finishers",
               "creatures", "lane_focus", "fixers", "curve_distance", "score"]


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


def card_entries(ctx, extra_facts: dict) -> dict:
    out = {}
    for name, f in {**extra_facts, **ctx.facts}.items():
        e = {"types": f.types, "cmc": f.cmc}
        if f.pips:
            e["pips"] = f.pips
        if f.power is not None:
            e["power"] = f.power
        if f.text:
            e["text"] = f.text
        if f.tags:
            e["tags"] = f.tags
        if f.produces:
            e["produces"] = f.produces
        if f.fetches:
            e["fetches"] = f.fetches
        if getattr(f, "mdfc_land", False):
            e["mdfc_land"] = True
        if name in ctx.gih:
            e["gih"] = _r(ctx.gih[name])
        if name in ctx.model_power:
            e["mp"] = _r(ctx.model_power[name])
        if name in ctx.lane_profile:
            e["lane"] = [round(float(v), 3) for v in ctx.lane_profile[name]]
        out[name] = e
    return out


def arena_facts(oracle_path: Path, known: set[str], also: set[str] = frozenset()) -> dict:
    """Facts for Arena cards the context doesn't have (newer cards), plus the paper cards named in ``also``
    (the target cubes' lists), from the oracle bulk file."""
    import gzip

    with gzip.open(oracle_path, "rt", encoding="utf-8") as f:
        text = f.read()
    cards = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    from cubebot.cards import normalize

    known_keys = {normalize(n) for n in known}
    out = {}
    for c in cards:
        if c.get("layout") in ("art_series", "token", "double_faced_token", "emblem"):
            continue
        name = c["name"].split(" // ")[0] if " // " in c["name"] else c["name"]
        if "arena" not in (c.get("games") or []) and name not in also and c["name"] not in also:
            continue
        if name in known or name in out or normalize(c["name"]) in known_keys:
            continue
        out[name] = dfx.from_scryfall(name, c)
    return out


def reference(reviewer, runs: list[dict], n: int = 25000, seed: int = 0, log=print) -> dict:
    """Quantiles of each rated metric over 17Lands decks, and what 6-7 win decks look like."""
    rng = random.Random(seed)
    runs = [r for r in runs if 38 <= sum(r["maindeck"].values()) <= 42]
    sample = rng.sample(runs, min(n, len(runs)))
    rows, curves, wins, buckets = [], [], [], {}
    for k, r in enumerate(sample):
        m = reviewer.metrics(r["maindeck"])
        m["score"] = reviewer.score(r["maindeck"])
        rows.append(m)
        c = np.asarray(m["curve"], float)
        curves.append(c / c.sum() if c.sum() else c)
        wins.append(r["run_wins"] >= 6)
        b = f"{len(m['colors'])}{'+splash' if m['splash_colors'] else ''}"
        g = buckets.setdefault(b, [0, 0])
        g[0] += r["wins"]
        g[1] += r["games"]
        if k % 5000 == 0:
            log(f"  reference decks {k}/{len(sample)}")
    wins = np.array(wins)
    win_share = np.mean(np.array(curves)[wins], axis=0)
    reviewer.meta["reference"] = {"curve_win_share": win_share.tolist()}
    for m in rows:
        m["curve_distance"] = reviewer.curve_distance(m)
    ref = {"curve_win_share": [round(float(v), 4) for v in win_share], "decks": len(rows), "winning_decks": int(wins.sum()),
           "winrate_by_colors": {b: round(w / g, 4) for b, (w, g) in buckets.items() if g >= 500}}
    for k in REF_METRICS:
        v = np.array([m[k] for m in rows], float)
        w = v[wins]
        ref[k] = {"all": [round(float(x), 4) for x in np.percentile(v, QS)],
                  "win_median": _r(np.median(w)), "win_p10": _r(np.percentile(w, 10)),
                  "win_p25": _r(np.percentile(w, 25)), "win_p75": _r(np.percentile(w, 75)),
                  "win_p90": _r(np.percentile(w, 90))}
    return ref


def cube_lists() -> dict:
    out = {}
    d = config.DERIVED_DIR / "sim_cubes"
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        out[p.stem] = {"name": j.get("name", p.stem), "cards": sorted({c["name"] for c in j.get("cards", [])})}
    return out


def images(names: set[str], oracle_path: Path) -> dict:
    from cubebot import cardimages as ci

    idx = ci.oracle_index(oracle_path)
    from cubebot.cards import normalize

    out = {}
    for n in names:
        u = idx.get(normalize(n)) or idx.get(n.lower())
        if u and u.get("normal"):
            out[n] = u["normal"]
    return out


def _plain_name(loc: str) -> str:
    """Arena's localized title -> card name: its rebalanced-card icon becomes the "A-" prefix, other markup
    (``<nobr>Kiki-Jiki</nobr>``) is dropped."""
    loc = re.sub(r'<sprite="[^"]*" name="arena_a">', "A-", loc)
    return re.sub(r"<[^>]+>", "", loc).replace("///", "//").strip()


def arena_ids(oracle_path: Path, log=print) -> dict[str, str]:
    """Arena grpId -> card name: Arena's own card database when it's installed here (every printing),
    plus Scryfall's ``arena_id`` (one printing per card) for the rest."""
    import glob
    import gzip
    import os
    import sqlite3

    out: dict[str, str] = {}
    with gzip.open(oracle_path, "rt", encoding="utf-8") as f:
        text = f.read()
    cards = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    for c in cards:
        if c.get("arena_id"):
            out[str(c["arena_id"])] = c["name"]
    pattern = os.environ.get("ARENA_CARD_DB") or str(
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Wizards of the Coast" / "MTGA" / "MTGA_Data"
        / "Downloads" / "Raw" / "Raw_CardDatabase_*.mtga")
    dbs = sorted(glob.glob(pattern), key=os.path.getmtime)
    if dbs:
        con = sqlite3.connect(f"file:{dbs[-1]}?mode=ro", uri=True)
        try:
            rows = con.execute("SELECT c.GrpId, MIN(l.Loc) FROM Cards c JOIN Localizations_enUS l ON l.LocId = c.TitleId "
                               "GROUP BY c.GrpId").fetchall()
        finally:
            con.close()
        n0 = len(out)
        for gid, name in rows:
            if name:
                out[str(gid)] = _plain_name(name)
        log(f"arena ids: {n0} from Scryfall, {len(out)} after Arena's card database ({Path(dbs[-1]).name})")
    else:
        log(f"arena ids: {len(out)} from Scryfall (Arena's card database not found; set ARENA_CARD_DB)")
    return out


def pick_model(names: list[str], log=print) -> dict | None:
    """Our draft model folded to numpy (``pickmodel.export``), checked against torch on random packs."""
    try:
        import torch

        from cubebot.draftmodel.bot import load_model
        from cubebot.draftmodel.run import HIGH_SKILL_BIN
        from cubebot.draftmodel.run import OUT as MODEL_DIR
        from cubebot.review import pickmodel
    except ImportError as e:
        log(f"pick model: skipped ({e})")
        return None
    model, ids, _, device = load_model(MODEL_DIR)
    try:  # cards the model never saw (newer cube cards) get content-only vectors
        import copy

        from cubebot.expert_report import extend_with_new_cards

        model, ids = copy.deepcopy(model), dict(ids)
        extend_with_new_cards(model, ids, set(names), log)
    except Exception as e:  # noqa: BLE001 - optional
        log(f"pick model: no vectors for new cards ({type(e).__name__}: {e})")
    data = pickmodel.export(model, ids, names, HIGH_SKILL_BIN, cube_id=0)
    pm = pickmodel.PickModel(json.loads(json.dumps(data)))
    from cubebot import cards as cn

    known = [n for n in names if cn.normalize(n) in ids]
    rng = random.Random(0)
    worst = 0.0
    for trial in range(30):
        pack = rng.sample(known, 15 - trial % 15)
        pool = rng.sample(known, trial % 20)
        hist = [(n, rng.random()) for n in rng.sample(known, (trial * 3) % 25)]
        pick_no, pack_no = 16 - len(pack), trial % 3
        t = lambda a, dt=torch.long: torch.as_tensor([a], dtype=dt, device=device)
        b = {"pack": t([ids[cn.normalize(n)] for n in pack]), "pack_mask": t([True] * len(pack), torch.bool),
             "pool": t([ids[cn.normalize(n)] for n in pool] or [0]), "pool_mask": t([bool(pool)] * max(1, len(pool)), torch.bool),
             "hist": t([ids[cn.normalize(n)] for n, _ in hist] or [0]),
             "hist_mask": t([bool(hist)] * max(1, len(hist)), torch.bool),
             "hist_w": t([w for _, w in hist] or [0.0], torch.float32), "skill": t(HIGH_SKILL_BIN).reshape(1),
             "cube": t(0).reshape(1), "pick_frac": t((pick_no - 1) / 14, torch.float32).reshape(1),
             "pack_frac": t(pack_no / 2.0, torch.float32).reshape(1), "pack_no": t(pack_no).reshape(1)}
        with torch.no_grad():
            lg, _ = model(b)
        ref = lg[0].float().cpu().numpy()
        got, _ = pm.logits(pack, pool, hist, pick_no, pack_no)
        worst = max(worst, float(np.abs((got - got.max()) - (ref - ref.max())).max()))
    log(f"pick model: {len(data['row'])} cards; numpy vs torch max |diff| in logits = {worst:.4f}")
    if worst > 0.05:
        raise RuntimeError("numpy pick model disagrees with torch")
    return data


def export(out_dir: Path = OUT, game_path: Path | None = None, log=print) -> Path:
    from cubebot import cardfeatures as cf
    from cubebot.decks import read_jsonl
    from cubebot.evaluators import context
    from cubebot.evaluators.outcome import OutcomeModel
    from cubebot.review import trees
    from cubebot.review.core import Reviewer

    game_path = game_path or (config.RAW_DIR / "17lands" / config.SEVENTEEN_LANDS_CUBE.filename("game"))
    ctx = context.load_or_build(game_path, log)
    om = OutcomeModel.load()
    oracle = cf.download_oracle_cards(config.RAW_DIR / "scryfall")
    cubes = cube_lists()
    extra = arena_facts(oracle, set(ctx.facts), {n.split(" // ")[0] for c in cubes.values() for n in c["cards"]})
    log(f"review bundle: {len(ctx.facts)} context cards + {len(extra)} other Arena cards")
    cards = {"cards": card_entries(ctx, extra)}
    model = {**trees.export(om.model), "feature_names": om.names}
    meta = {
        "version": 1,
        "lane_names": ctx.lane_names,
        "lane_class": {str(k): v for k, v in ctx.lane_class.items()},
        "roles": {str(k): v for k, v in ctx.roles.items()},
        "enabler_target": {str(k): v for k, v in ctx.enabler_target.items()},
        "default_power": ctx.default_power,
        "cubes": cubes,
        "reference": {},
    }
    rv = Reviewer.from_json(json.dumps(cards), json.dumps(model), json.dumps(meta))
    # the portable trees must predict exactly what the sklearn model does
    runs = read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")
    probe = [r["maindeck"] for r in runs[:200]]
    X = np.stack([rv.features(d) for d in probe])
    diff = float(np.abs(rv.forest.predict(X) - om.predict(X)).max())
    log(f"review bundle: tree export max |diff| vs sklearn = {diff:.2e}")
    if diff > 1e-6:
        raise RuntimeError("exported trees disagree with the sklearn model")
    meta["reference"] = reference(rv, runs, log=log)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cards.json").write_text(json.dumps(cards, separators=(",", ":")), encoding="utf-8")
    (out_dir / "model.json").write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
    names = set(cards["cards"])
    (out_dir / "images.json").write_text(json.dumps({"images": images(names, oracle)}, separators=(",", ":")),
                                         encoding="utf-8")
    pm_names = sorted(set(ctx.facts) | {n for c in cubes.values() for n in c["cards"]})
    pm = pick_model(pm_names, log)
    if pm:
        (out_dir / "pickmodel.json").write_text(json.dumps(pm, separators=(",", ":")), encoding="utf-8")
    (out_dir / "arena_ids.json").write_text(json.dumps({"names": arena_ids(oracle, log)}, separators=(",", ":")),
                                            encoding="utf-8")
    for f in ("cards.json", "model.json", "meta.json", "images.json", "pickmodel.json", "arena_ids.json"):
        if not (out_dir / f).exists():
            continue
        log(f"  {f}: {(out_dir / f).stat().st_size / 1e6:.1f} MB")
    return out_dir
