"""Phase 1 command line.

    python -m cubebot download            # 17Lands Powered Cube draft + game files
    python -m cubebot count               # drafts, picks, games, skill buckets
    python -m cubebot fetch-cubes         # Cube Cobra target lists (LSVCube)
    python -m cubebot overlap             # LSVCube vs the Arena cube card pool
    python -m cubebot fetch-cubecobra     # Cube Cobra export metadata + decks + model, stream picks
    python -m cubebot count-cubecobra     # export totals + LSVCube draft/pick counts
    python -m cubebot baseline            # Cube Cobra draft model pick agreement
    python -m cubebot build-decks         # 17Lands decks with >= 6 games -> decks_17lands.jsonl
    python -m cubebot make-batch --n 60   # blind known-outcome deck pairs for labeling/
    python -m cubebot score-labels FILE   # labels exported by labeling/index.html vs truth
    python -m cubebot sim-cube            # cube files for the draft simulator
    python -m cubebot simulate --cube lsv # one 8-bot draft -> data/derived/drafts/*.json
    python -m cubebot draft-viewer        # draft simulator: watch bots draft, or draft at a table of bots
    python -m cubebot lsv-decks           # LSVCube built decks from the Cube Cobra export
    python -m cubebot card-features       # Scryfall oracle data, tags, text embeddings
    python -m cubebot lanes               # archetype lanes across both cubes + report
    python -m cubebot model-data          # pick datasets with seat history for our draft model
    python -m cubebot label-server [--sync] # labeling page that auto-saves labels (labeling/labels/, labels branch)
    python -m cubebot expert-fetch USER   # an expert's own 17Lands cube drafts (data/<name>_17lands/, gitignored)
    python -m cubebot theme-checks        # expert's deck-building themes tested against 17Lands win rates
    python -m cubebot judge-batch FILE    # add the deck judge's take (call, scores, flags, key cards) to a batch
    python -m cubebot running-eval        # agreement of the running-deck bot (17Lands + local expert set)
    python -m cubebot card-images         # CDN image URLs for labeling/viewer pages (labeling/card_images.json)
    python -m cubebot train-model         # train + evaluate our draft model vs Cube Cobra's
    python -m cubebot auto-sheets         # cube sheets for arena/lsv/vintage from the NMF lanes
    python -m cubebot guide-exp           # guide-driven drafting: train without Synergy, eval with its sheet
    python -m cubebot retrain             # production retrain on Arena + LSV + Vintage + Synergy picks (v2/)
    python -m cubebot lane-roles          # enabler/payoff balance, interaction, finishers, mana, fixing
    python -m cubebot train-outcome       # deck -> win rate model + held-out evaluation
    python -m cubebot evaluate-pods       # simulated pods, ours vs Cube Cobra, scored by the evaluators
    python -m cubebot card-value          # card contribution vs pick priority, Power, traps -> guide
    python -m cubebot review-bundle       # deck review data (model trees, cards, reference stats)
    python -m cubebot deck-review         # local deck review page (paste an Arena export or a screenshot)
    python -m cubebot review-site --out D # static deck review site (runs in the browser)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from cubebot import cards, config
from cubebot.data import cubecobra, cubecobra_export, seventeenlands
from cubebot.data.http import download


def _raw_17l(kind: str) -> Path:
    return config.RAW_DIR / "17lands" / config.SEVENTEEN_LANDS_CUBE.filename(kind)


def cmd_download(args: argparse.Namespace) -> None:
    for kind in ("draft", "game"):
        url = config.SEVENTEEN_LANDS_CUBE.url(kind)
        print(f"downloading {url}")
        path = download(url, _raw_17l(kind), force=args.force)
        print(f"  -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


def cmd_count(args: argparse.Namespace) -> None:
    report = {
        "draft": seventeenlands.count_drafts(_raw_17l("draft")).as_dict(),
        "game": seventeenlands.count_games(_raw_17l("game")).as_dict(),
    }
    _write_report("counts_17lands_cube.json", report)


def cmd_fetch_cubes(args: argparse.Namespace) -> None:
    for key, cube_id in config.CUBE_COBRA_TARGETS.items():
        cube = cubecobra.fetch_cube(cube_id, force=args.force)
        print(f"{key}: {cube_id} -> {len(cubecobra.card_names(cube))} mainboard cards")


def cmd_overlap(args: argparse.Namespace) -> None:
    arena = seventeenlands.card_names(_raw_17l("draft"))
    report = {}
    for key, cube_id in config.CUBE_COBRA_TARGETS.items():
        names = cubecobra.card_names(cubecobra.fetch_cube(cube_id))
        report[key] = cards.overlap(names, arena)
        r = report[key]
        print(f"{cube_id}: {r['shared']}/{r['a_size']} cards also in the Arena cube ({r['share_of_a']:.1%})")
    _write_report("overlap_vs_arena.json", report)


def cmd_fetch_cubecobra(args: argparse.Namespace) -> None:
    ce = cubecobra_export
    n = ce.download_files(ce.EXPORT_PREFIX, config.CUBE_COBRA_EXPORT_DIR, strip=ce.EXPORT_PREFIX,
                          skip_folders=("picks", "cubeInstances"))
    print(f"export metadata + decks: fetched {n / 1e9:.2f} GB -> {config.CUBE_COBRA_EXPORT_DIR}")
    n = ce.download_files("cards/carddict.json", config.CUBE_COBRA_EXPORT_DIR, strip="cards/")
    print(f"card dict: fetched {n / 1e6:.0f} MB -> {config.CUBE_COBRA_EXPORT_DIR}")
    n = ce.download_files(ce.MODEL_PREFIX, config.CUBE_COBRA_MODEL_DIR, strip=ce.MODEL_PREFIX)
    print(f"draft model: fetched {n / 1e6:.0f} MB -> {config.CUBE_COBRA_MODEL_DIR}")
    if args.no_picks:
        return
    ce.scan_batches(config.CUBE_COBRA_SCAN_DIR, config.CUBE_COBRA_TARGET_IDS,
                    workers=args.workers, limit=args.limit)


def cmd_count_cubecobra(args: argparse.Namespace) -> None:
    ce = cubecobra_export
    scan = config.CUBE_COBRA_SCAN_DIR
    tot = ce.aggregate(ce.iter_jsonl(scan / "pick_batches.jsonl"))
    exp = config.CUBE_COBRA_EXPORT_DIR
    cube_names = {}
    if (exp / "cubes.json").exists():
        cube_names = {c["id"]: c.get("name") for c in ce.load_json(exp / "cubes.json")}
    n_batches = len(list((exp / "decks").glob("*.json"))) if (exp / "decks").exists() else None
    decks_by_cube = Counter()
    n_decks = 0
    for d in ce.iter_picks(sorted((exp / "decks").glob("*.json"))) if n_batches else ():
        n_decks += 1
        decks_by_cube[d.get("cube")] += 1
    report = {
        "picks": {
            "batches_scanned": tot.batches,
            "batches_in_export": n_batches,
            "picks": tot.picks,
            "full_pack_picks": tot.full_pack_picks,
            "drafts": tot.drafts,
            "cubes_with_picks": len(tot.picks_by_cube),
            "first_pick_date": _iso(tot.min_date),
            "last_pick_date": _iso(tot.max_date),
            "top_cubes_by_picks": [
                {"id": k, "name": cube_names.get(k), "picks": v, "drafts": tot.drafts_by_cube[k]}
                for k, v in tot.picks_by_cube.most_common(20)
            ],
        },
        "decks": {"decks": n_decks, "cubes_with_decks": len(decks_by_cube)},
        "cubes": {"cubes": len(cube_names)},
    }
    for key, cid in config.CUBE_COBRA_TARGET_IDS.items():
        path = scan / f"picks_{key}.jsonl"
        stats = ce.target_pick_stats(ce.iter_jsonl(path)) if path.exists() else {}
        report[key] = {"cube_id": cid, "decks": decks_by_cube.get(cid, 0),
                       "scan_totals": {"picks": tot.picks_by_cube.get(cid, 0),
                                       "drafts": tot.drafts_by_cube.get(cid, 0)},
                       **stats}
    _write_report("counts_cubecobra.json", report)


def cmd_baseline(args: argparse.Namespace) -> None:
    import time

    from cubebot import baseline as bl
    from cubebot.cubecobra_model import DraftModel

    ce = cubecobra_export
    exp = config.CUBE_COBRA_EXPORT_DIR
    model = DraftModel(config.CUBE_COBRA_MODEL_DIR)
    print(f"Cube Cobra draft model: {model.vocab} cards, running on {model.device}")
    carddict = ce.load_json(exp / "carddict.json") if (exp / "carddict.json").exists() else None
    if carddict is None:
        print("warning: carddict.json missing; flavor-named cards will not match (run fetch-cubecobra)")
    card_dict = ce.canonical_card_dict(ce.load_json(exp / "simpleCardDict.json"), carddict)
    del carddict
    export_oracles = ce.index_to_oracle(exp / "indexToOracleMap.json")
    names = bl.name_index(card_dict, model.index_of)
    meta = {"model": str(config.CUBE_COBRA_MODEL_DIR), "model_vocab": model.vocab, "device": model.device}

    def run(tag: str, records, skips, extra: dict) -> None:
        t = time.time()
        scores = model.score_packs([r.pool for r in records], [r.pack for r in records])
        res = {**meta, **extra, "skipped": skips.as_dict(), **bl.evaluate(records, scores)}
        if any(r.date for r in records):
            # The model was trained on export picks from before its release, so only
            # later picks are truly out of sample.
            later = [(r, s) for r, s in zip(records, scores) if r.date and r.date > config.CUBE_COBRA_MODEL_RELEASE_MS]
            res["after_model_release"] = {
                "cutoff": _iso(config.CUBE_COBRA_MODEL_RELEASE_MS),
                **bl.evaluate([r for r, _ in later], [s for _, s in later]),
            }
        res["score_seconds"] = round(time.time() - t, 1)
        o = res["overall"]
        print(f"{tag}: {o['picks']} picks  top1={o.get('top1')} top3={o.get('top3')} "
              f"popularity_top1={o.get('popularity_top1')} contested_top1={o.get('contested_top1')}")
        _write_report(f"baseline_{tag}.json", res)

    # (a) 17Lands Arena Powered Cube, held-out drafts
    arena = [n for n in seventeenlands.card_names(_raw_17l("draft")) if n not in seventeenlands.BASIC_LANDS]
    unknown = sorted(n for n in arena if cards.normalize(n) not in names)
    recs, skips, extra = bl.seventeenlands_records(_raw_17l("draft"), names, holdout_pct=args.holdout_pct)
    run("17lands", recs, skips, {
        "dataset": config.SEVENTEEN_LANDS_CUBE.filename("draft"),
        "holdout": f"{args.holdout_pct}% of drafts by crc32(draft_id)",
        "popularity": "17Lands pick rate (taken/offered) on the other drafts",
        "arena_cards": len(arena), "arena_cards_unknown_to_model": len(unknown),
        "arena_unknown_names": unknown, **extra,
    })

    # (b) LSVCube picks from the export scan
    lsv = config.CUBE_COBRA_SCAN_DIR / "picks_lsv.jsonl"
    if lsv.exists():
        recs, skips, extra = bl.cubecobra_records(ce.iter_jsonl(lsv), export_oracles, model.index_of, card_dict)
        run("lsvcube", recs, skips, {"dataset": str(lsv), "popularity": "Cube Cobra ELO", **extra})
    else:
        print(f"no LSVCube picks yet ({lsv} missing): run fetch-cubecobra first")

    # (c) reference: one general Cube Cobra batch, to compare with the README numbers
    sample = exp / "picks" / "0.json"
    if sample.exists():
        recs, skips, extra = bl.cubecobra_records(ce.load_json(sample), export_oracles, model.index_of, card_dict)
        run("cubecobra_batch0", recs, skips, {"dataset": str(sample), "popularity": "Cube Cobra ELO", **extra})


def _card_info() -> dict:
    from cubebot import labeling

    cache = config.DERIVED_DIR / "card_info.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    src = config.CUBE_COBRA_EXPORT_DIR / "carddict.json"
    if not src.exists():
        print("warning: no carddict.json (run fetch-cubecobra); decks will be sorted by name only")
        return {}
    info = labeling.card_info_from_carddict(cubecobra_export.load_json(src))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(info), encoding="utf-8")
    return info


def cmd_build_decks(args: argparse.Namespace) -> None:
    from cubebot import decks

    kept, summary = decks.build_decks(_raw_17l("game"), min_games=args.min_games)
    out = config.DERIVED_DIR / "decks_17lands.jsonl"
    decks.write_jsonl(kept, out)
    print(f"wrote {len(kept)} decks with {args.min_games}+ games -> {out}")
    _write_report("decks_17lands_summary.json", summary)
    runs, rsummary = decks.build_runs(_raw_17l("game"))
    out = config.DERIVED_DIR / "runs_17lands.jsonl"
    decks.write_jsonl(runs, out)
    print(f"wrote {len(runs)} finished single-build runs -> {out}")
    _write_report("runs_17lands_summary.json", rsummary)


def _batch_facts() -> dict:
    """Card-context facts, so batches show cards at their usual curve slot (X, spree, free and evoke casts)."""
    from cubebot.evaluators.context import load_or_build

    return load_or_build(_raw_17l("game")).facts


def cmd_make_batch(args: argparse.Namespace) -> None:
    from cubebot import decks, labeling

    batch_dir = config.ROOT / "labeling" / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or labeling.next_batch_name(batch_dir)
    if args.from_pods:  # blind bot-vs-bot pairs from pod runs (no judge block; bots only in the truth file)
        plan = {c: int(k) for c, k in (x.split(":") for x in args.pods_plan.split(","))}
        name = args.name or labeling.next_batch_name(batch_dir)
        batch, truth = labeling.pods_batch(Path(args.from_pods), plan, _card_info(), name,
                                           seed=args.seed if args.seed is not None else int(name.split("_")[1]),
                                           facts=_batch_facts())
        (batch_dir / f"{name}.json").write_text(json.dumps(batch, separators=(",", ":")), encoding="utf-8")
        (batch_dir / f"{name}.truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
        print(f"wrote {batch_dir / name}.json ({batch['n']} blind pairs: {plan}) and {name}.truth.json")
        return
    src = "runs_17lands.jsonl" if args.truth == "final-record" else "decks_17lands.jsonl"
    deck_list = decks.read_jsonl(config.DERIVED_DIR / src)
    if args.min_skill or args.min_lands or args.max_shortfall is not None:
        deck_list = _competent(deck_list, args.min_skill, args.min_lands, args.max_shortfall)
    if args.name:  # regenerating a batch: never use it (or later batches) as its own prior
        prior = [(b, t) for b, t in labeling.load_prior(batch_dir) if b["batch"] < args.name]
    else:
        prior = labeling.load_prior(batch_dir)
    group_of = None
    if args.within:
        group_of = labeling.lane_groups(config.DERIVED_DIR / "lane_membership.npz", config.DERIVED_DIR / "lanes.json")
        prior = []  # within-archetype batches don't repeat cross-archetype pairs
    batch, truth = labeling.make_batch(deck_list, _card_info(), name, args.n, truth=args.truth,
                                       prior=prior, seed=args.seed if args.seed is not None else int(name.split("_")[1]),
                                       near_share=args.near_share, group_of=group_of,
                                       low_wins=tuple(int(x) for x in args.low_wins.split("-")),
                                       facts=_batch_facts())
    if args.judge:
        from cubebot import judge as J

        j = J.Judge()
        if j.ref is None:
            J.build_ref(j)
        J.judge_batch(batch, truth, j)
    (batch_dir / f"{name}.json").write_text(json.dumps(batch, separators=(",", ":")), encoding="utf-8")
    (batch_dir / f"{name}.truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    kinds = Counter(t["kind"] for t in truth["items"].values())
    print(f"wrote {batch_dir / name}.json ({batch['n']} items: {dict(kinds)}, truth={args.truth}) "
          f"and {name}.truth.json")


def _competent(deck_list: list[dict], min_skill: float, min_lands: float, max_shortfall: float | None) -> list[dict]:
    """Decks from skilled drafters with a functional mana base: 17Lands skill bucket >= min_skill,
    lands (+ spell // land cards at their land share) >= min_lands, castability shortfall <= max_shortfall."""
    from cubebot import deckfeatures as dfx
    from cubebot.evaluators.context import load_or_build

    facts = load_or_build(_raw_17l("game")).facts
    out = []
    for d in deck_list:
        try:
            if float(d.get("skill") or 0) < min_skill:
                continue
        except ValueError:
            continue
        deck = d["maindeck"]
        lands = sum(c * (1.0 if n in dfx.BASIC_COLOR else facts[n].land_share if n in facts else 0.0) for n, c in deck.items())
        if lands < min_lands:
            continue
        if max_shortfall is not None and dfx.mana_report(deck, facts).shortfall > max_shortfall:
            continue
        out.append(d)
    print(f"competent-deck filter: {len(out)} of {len(deck_list)} decks kept")
    return out


def cmd_score_labels(args: argparse.Namespace) -> None:
    from cubebot import labeling

    batch_dir = config.ROOT / "labeling" / "batches"
    labels, truth = [], {}
    for path in args.files:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        labels += data["labels"]
        for b in {data["batch"]} | {lab["id"].rsplit("-", 1)[0] for lab in data["labels"]}:
            t = batch_dir / f"{b}.truth.json"
            if t.exists():
                truth.update(json.loads(t.read_text(encoding="utf-8"))["items"])
    res = labeling.score_labels(labels, truth)
    h2h = labeling.h2h_stats(labels, truth)
    if h2h:
        res["h2h"] = h2h
    judged = {}
    for b in {lab["id"].rsplit("-", 1)[0] for lab in labels}:
        bp = batch_dir / f"{b}.json"
        if bp.exists():
            judged.update({it["id"]: it["judge"] for it in json.loads(bp.read_text(encoding="utf-8"))["items"] if it.get("judge")})
    if judged:
        res["critique"] = labeling.critique_stats(labels, judged)
    if any(lab.get("ratings") for lab in labels):
        res["ratings"] = labeling.rating_correlations(labels, truth, _deck_feature_lookup())
    print(json.dumps(res, indent=2))


def _deck_feature_lookup():
    """deck key -> measured features used to check attribute ratings (17Lands finished runs)."""
    import numpy as np

    from cubebot import deckfeatures as dfx
    from cubebot.decks import read_jsonl
    from cubebot.evaluators import goldfish as GF
    from cubebot.evaluators.context import load_or_build
    from cubebot.evaluators.outcome import HIGH_SKILL, OutcomeModel, deck_features, feature_names

    ctx = load_or_build(_raw_17l("game"))
    om = OutcomeModel.load()
    names = feature_names(len(ctx.lane_names))
    runs = {r["key"]: r for r in read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")}

    def features_of(key: str) -> dict:
        r = runs[key]
        deck = r["maindeck"]
        x = deck_features(deck, ctx, HIGH_SKILL)
        g = GF.goldfish(deck, ctx.facts, 2000)
        nonland = [(n, c) for n, c in deck.items() if n in ctx.facts and not ctx.facts[n].is_land]
        cmc = sum(ctx.facts[n].cmc * c for n, c in nonland) / max(1, sum(c for _, c in nonland))
        return {
            "castability (−shortfall)": -float(x[names.index("castability_shortfall")]),
            "goldfish: no color screw": -g.color_screw, "fixers": float(x[names.index("fixers")]),
            "goldfish: on-curve turns": g.on_curve, "goldfish: mana by turn 4": g.mana_by_t4,
            "low curve (−mean cmc)": -cmc,
            "interaction count": float(x[names.index("interaction")]),
            "finishers": float(x[names.index("finishers")]),
            "lane focus": float(x[names.index("lane_focus")]),
            "main-lane enabler/payoff balance": float(x[names.index("main_balance")]),
            "outcome model (0.66 pilot)": float(om.predict(x[None, :])[0]),
            "actual game win rate": r["wins"] / r["games"], "actual wins in run": float(r["run_wins"]),
        }

    return features_of


def cmd_lsv_decks(args: argparse.Namespace) -> None:
    from cubebot import lanes
    from cubebot.decks import write_jsonl

    ce = cubecobra_export
    exp = config.CUBE_COBRA_EXPORT_DIR
    cd = ce.canonical_card_dict(ce.load_json(exp / "simpleCardDict.json"), ce.load_json(exp / "carddict.json"))
    names = {o: v["name"] for o, v in cd.items()}
    oracles = ce.index_to_oracle(exp / "indexToOracleMap.json")
    key = getattr(args, "cube", "lsv") or "lsv"
    all_decks = list(ce.cube_decks(sorted((exp / "decks").glob("*.json"), key=lambda p: int(p.stem)),
                                   config.CUBE_COBRA_TARGET_IDS[key], oracles, names))
    built = [d for d in all_decks if lanes.is_built_deck(d["maindeck"])]
    out = config.DERIVED_DIR / ("decks_lsvcube.jsonl" if key == "lsv" else f"decks_{key}.jsonl")
    write_jsonl(built, out)
    print(f"{key}: {len(all_decks)} export decks, {len(built)} look built (36-42 cards, 3+ basics) -> {out}")


def cmd_card_features(args: argparse.Namespace) -> None:
    import pandas as pd

    from cubebot import cardfeatures as cf
    from cubebot import lanes
    from cubebot.decks import read_jsonl

    runs = read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")
    lsv = read_jsonl(config.DERIVED_DIR / "decks_lsvcube.jsonl")
    names = lanes.card_names(runs) | lanes.card_names(lsv)
    picks = config.CUBE_COBRA_SCAN_DIR / "picks_lsv.jsonl"
    if picks.exists():  # every card ever seen in an LSVCube pack (older cube versions too)
        exp = config.CUBE_COBRA_EXPORT_DIR
        oracles = cubecobra_export.index_to_oracle(exp / "indexToOracleMap.json")
        cd = cubecobra_export.canonical_card_dict(cubecobra_export.load_json(exp / "simpleCardDict.json"),
                                                  cubecobra_export.load_json(exp / "carddict.json"))
        ids = {i for p in cubecobra_export.iter_jsonl(picks) for i in p["pack"]}
        names |= {cd[oracles[i]]["name"] for i in ids if 0 <= i < len(oracles) and oracles[i] in cd}
    for key, cube_id in config.CUBE_COBRA_TARGETS.items():  # every target cube's current list
        try:
            names |= set(cubecobra.card_names(cubecobra.fetch_cube(cube_id)))
        except Exception as e:  # noqa: BLE001
            print(f"warning: could not fetch cube {key}: {e}")
    for key in config.CUBE_COBRA_TARGET_IDS:  # every card seen in extracted picks of target cubes
        extra = config.CUBE_COBRA_SCAN_DIR / f"picks_{key}.jsonl"
        if key != "lsv" and extra.exists():
            exp = config.CUBE_COBRA_EXPORT_DIR
            oracles = cubecobra_export.index_to_oracle(exp / "indexToOracleMap.json")
            cd2 = cubecobra_export.canonical_card_dict(cubecobra_export.load_json(exp / "simpleCardDict.json"),
                                                       cubecobra_export.load_json(exp / "carddict.json"))
            ids = {i for p in cubecobra_export.iter_jsonl(extra) for i in p["pack"]}
            names |= {cd2[oracles[i]]["name"] for i in ids if 0 <= i < len(oracles) and oracles[i] in cd2}
    names -= cf.BASICS
    src = cf.download_oracle_cards(config.RAW_DIR / "scryfall", force=args.force)
    oracle = cf.load_oracle(src, names)
    missing = sorted(names - set(oracle))
    print(f"{len(names)} cards in the two cubes' decks; {len(oracle)} found on Scryfall; missing: {missing[:20]}")
    rows = [cf.basic_features(oracle[n]) | {"name": n} for n in sorted(oracle)]
    if missing:  # fall back to Cube Cobra's card data for cards Scryfall lacks
        carddict = cubecobra_export.load_json(config.CUBE_COBRA_EXPORT_DIR / "carddict.json")
        by_name = {}
        for c in carddict.values():
            if not c.get("isExtra") and not c.get("hasFlavorName"):
                by_name.setdefault(c.get("name"), c)
        rows += [cf.features_from_carddict(n, by_name[n]) for n in missing if n in by_name]
        print(f"filled {sum(n in by_name for n in missing)} missing cards from carddict.json")
    tags = {} if args.no_tags else cf.fetch_tags(set(oracle))
    for r in rows:
        r["tags"] = sorted(set(tags.get(r["name"], [])))
    emb = cf.embed_texts([r["text"] for r in rows])
    df = pd.DataFrame(rows)
    df["embedding"] = list(emb.astype("float32"))
    out = Path(args.out) if args.out else config.DERIVED_DIR / "card_features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"wrote {len(df)} cards x {emb.shape[1]}-d embeddings, {sum(bool(t) for t in df.tags)} with tags -> {out}")


def cmd_lanes(args: argparse.Namespace) -> None:
    from cubebot import lanes_run

    lanes_run.run(config.DERIVED_DIR, _raw_17l("game"), config.ROOT / "labeling" / "lanes_report.html",
                  k=args.k, n_functions=args.functions)
    print(f"wrote {config.DERIVED_DIR / 'lanes.json'} and {config.ROOT / 'labeling' / 'lanes_report.html'}")


def cmd_model_data(args: argparse.Namespace) -> None:
    from cubebot.draftmodel.build import build

    build(_raw_17l("draft"))


def cmd_lane_roles(args: argparse.Namespace) -> None:
    from cubebot import lane_roles_run

    from cubebot import lane_roles_report as lrr

    res = lane_roles_run.run(_raw_17l("game"))
    report = config.ROOT / "labeling" / "lanes_report.html"
    if report.exists():
        report.write_text(lrr.inject(report.read_text(encoding="utf-8"), res), encoding="utf-8")
        print(f"updated {report}")
    lanes_json = json.loads((config.DERIVED_DIR / "lanes.json").read_text(encoding="utf-8"))
    model_md = config.DERIVED_DIR / "draftmodel" / "comparison.md"
    md = lrr.guide_findings(res, lanes_json, model_md.read_text(encoding="utf-8") if model_md.exists() else None)
    for out in (config.DERIVED_DIR / "guide_findings.md", config.ROOT / "docs" / "guide_findings.md"):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
    print(f"wrote {config.ROOT / 'docs' / 'guide_findings.md'}")


def cmd_train_outcome(args: argparse.Namespace) -> None:
    from cubebot.evaluators import context, outcome

    ctx = context.load_or_build(_raw_17l("game"))
    om, ev = outcome.train(ctx, _raw_17l("game"))
    om.save(context.CACHE / "outcome_model.pkl")
    (context.CACHE / "outcome_eval.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
    print(json.dumps(ev, indent=1))


def cmd_evaluate_pods(args: argparse.Namespace) -> None:
    from cubebot.evaluators import context, e2e
    from cubebot.evaluators.outcome import OutcomeModel

    ctx = context.load_or_build(_raw_17l("game"))
    om = OutcomeModel.load()
    gate = e2e.gate_from_winners(ctx)
    for cube in args.cubes.split(","):
        for bots in args.bots.split(","):
            e2e.run_pods(cube, bots, range(args.pods), ctx, om, gate)
    res = e2e.summarize(ctx)
    (context.CACHE / "e2e_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def cmd_extract_cube(args: argparse.Namespace) -> None:
    cubecobra_export.extract_cube_picks(config.CUBE_COBRA_SCAN_DIR, args.cube, config.CUBE_COBRA_TARGET_IDS[args.cube],
                                        workers=args.workers, max_drafts=args.max_drafts)


def cmd_cube_baseline(args: argparse.Namespace) -> None:
    from cubebot.draftmodel import cube_eval

    res = cube_eval.run(args.cube, finetune_epochs=args.finetune_epochs)
    print(json.dumps({k: v for k, v in res.items() if k not in ("cards_new_to_our_model",)}, indent=1)[:6000])


def cmd_forge_trial(args: argparse.Namespace) -> None:
    from cubebot.evaluators import forge_trial

    res = forge_trial.run(n_pairs=args.pairs, n_flagged=args.flagged, games=args.games, workers=args.workers)
    print(json.dumps({k: v for k, v in res.items() if k != "pairs"}, indent=1))


def cmd_augment_test(args: argparse.Namespace) -> None:
    from cubebot.draftmodel import augment

    res = augment.run(args.cube, max_extra_picks=args.max_picks, epochs=args.epochs, d=args.dim)
    print(json.dumps(res, indent=1))


def cmd_card_names(args: argparse.Namespace) -> None:
    from cubebot import cardnames
    from cubebot.sim.cube import Cube
    from cubebot.sim.server import CUBES_DIR

    lists = {k: cubecobra.card_names(cubecobra.fetch_cube(v)) for k, v in config.CUBE_COBRA_TARGETS.items()}
    lists["arena"] = seventeenlands.card_names(_raw_17l("draft"))
    for p in CUBES_DIR.glob("*.json"):
        lists["sim_" + p.stem] = [c.name for c in Cube.load(p).cards]
    names = cardnames.collect_names(config.ROOT, lists)
    carddict = cubecobra_export.load_json(config.CUBE_COBRA_EXPORT_DIR / "carddict.json")
    mapped, still = cardnames.build_map(names, carddict)
    out = {"note": "Names Scryfall cards/named?exact= does not resolve -> Scryfall printing id. "
                   "Built by `python -m cubebot card-names`.", "names": dict(sorted(mapped.items())),
           "unresolved": still}
    path = config.ROOT / "labeling" / "card_names.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(mapped)} mapped, {len(still)} unresolved (custom cards?): {still} -> {path}")


def cmd_cube_report(args: argparse.Namespace) -> None:
    from cubebot import cube_report

    res = cube_report.run(args.cube)
    print(json.dumps({k: v for k, v in res.items() if k != "lanes"}, indent=1))


def cmd_card_value(args: argparse.Namespace) -> None:
    from cubebot import card_value, card_value_report

    res = card_value.run()
    doc = config.ROOT / "docs" / "guide_findings.md"
    doc.write_text(card_value_report.append_to(doc.read_text(encoding="utf-8"), res), encoding="utf-8")
    print(f"wrote {config.DERIVED_DIR / 'card_value.json'} and appended sections to {doc}")


def cmd_model_report(args: argparse.Namespace) -> None:
    from cubebot.draftmodel import report
    from cubebot.draftmodel.run import OUT

    abl = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    final = OUT / f"eval_{args.final}.json"
    md = report.table(report.merged(abl, json.loads(final.read_text(encoding="utf-8")) if final.exists() else None))
    (OUT / "comparison.md").write_text(md, encoding="utf-8")
    print(md)


def cmd_unseen_cards(args: argparse.Namespace) -> None:
    from cubebot.draftmodel import unseen

    res = unseen.run(epochs=args.epochs, d=args.dim, dropout=args.dropout)
    print(json.dumps({k: v for k, v in res.items() if k != "held_out_cards"}, indent=1))


def cmd_label_server(args: argparse.Namespace) -> None:
    from cubebot import label_server

    label_server.serve(port=args.port, sync=args.sync)


def cmd_expert_fetch(args: argparse.Namespace) -> None:
    from cubebot import expert

    print(expert.fetch(args.user, start=args.start, name=args.name, only=args.only))


def cmd_theme_checks(args: argparse.Namespace) -> None:
    from cubebot import theme_checks

    res = theme_checks.run(_raw_17l("game"))
    print(json.dumps(res, indent=1))


def cmd_judge_batch(args: argparse.Namespace) -> None:
    from cubebot import judge as J

    if not (config.DERIVED_DIR / "card_value_60plus.json").exists():
        from cubebot import card_value

        card_value.skilled_fit()
    j = J.Judge()
    if j.ref is None or args.rebuild_ref:
        J.build_ref(j)
    for path in args.batches:
        p = Path(path)
        batch = json.loads(p.read_text(encoding="utf-8"))
        truth = json.loads(p.with_name(p.stem + ".truth.json").read_text(encoding="utf-8"))
        ids = [it["id"] for it in batch["items"]]
        J.judge_batch(batch, truth, j)
        assert [it["id"] for it in batch["items"]] == ids
        p.write_text(json.dumps(batch, separators=(",", ":")), encoding="utf-8")
        calls = Counter(it["judge"]["call"] for it in batch["items"])
        print(f"judged {len(ids)} items in {p}: calls {dict(calls)}")


def cmd_running_eval(args: argparse.Namespace) -> None:
    from cubebot import running_eval

    res = running_eval.run()
    print(json.dumps(res, indent=1, default=str))


def cmd_card_images(args: argparse.Namespace) -> None:
    from cubebot import cardimages

    cardimages.run()


def cmd_train_model(args: argparse.Namespace) -> None:
    from cubebot.draftmodel.run import OUT, run

    run(epochs=args.epochs, ablations=not args.no_ablations, d=args.dim, resume=args.resume,
        offset_dropout=args.offset_dropout)
    print(f"wrote eval and model_d{args.dim}_e{args.epochs}.pt to {OUT}; "
          f"copy it to model_full.pt to make it the bot's model")


def cmd_guide_exp(args: argparse.Namespace) -> None:
    from cubebot.draftmodel import guide_exp

    res = guide_exp.run(epochs=args.epochs, extra_sheets=args.sheet, resume=not args.fresh,
                        offset_dropout=args.offset_dropout, aux_weight=args.aux_weight, tag=args.tag)
    print(json.dumps(res["sets"], indent=1))


def cmd_auto_sheets(args: argparse.Namespace) -> None:
    from cubebot import autosheet, cubesheet

    for c in args.cubes:
        p = autosheet.write(c)
        s = cubesheet.load(p)
        print(f"{c}: {len(s.archetypes)} archetypes, {len(s.membership())} anchor cards -> {p}")


def cmd_retrain(args: argparse.Namespace) -> None:
    from cubebot.draftmodel import retrain

    if args.promote:
        retrain.promote()
        return
    res = retrain.run(_raw_17l("draft"), rebuild=args.rebuild, resume=not args.fresh)
    print(json.dumps(res["sets"], indent=1))
    print("no worse on Arena and LSV:", res["no_worse_on_arena_and_lsv"], "| promote with: retrain --promote")


def _iso(ms: int | None) -> str | None:
    import datetime
    return None if ms is None else datetime.datetime.fromtimestamp(ms / 1000, datetime.timezone.utc).isoformat()


def _write_report(name: str, report: dict) -> None:
    out = config.DERIVED_DIR / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items()}, indent=2)[:4000])
    print(f"wrote {out}")


# ---------------------------------------------------------------- draft simulator

def cmd_sim_cube(args: argparse.Namespace) -> None:
    from cubebot.sim import cube as simcube
    from cubebot.sim.server import CUBES_DIR

    if args.list or args.base or args.custom or args.cubecobra:
        return _sim_custom_cube(args)
    built = 0
    if args.cube in ("lsv", "all"):
        path = config.RAW_DIR / "cubecobra" / f"{config.CUBE_COBRA_TARGETS['lsv']}.json"
        if path.exists():
            c = simcube.from_cubecobra_json(json.loads(path.read_text(encoding="utf-8")), "lsv")
            c.save(CUBES_DIR / "lsv.json")
            print(f"lsv: {len(c.cards)} cards -> {CUBES_DIR / 'lsv.json'}")
            built += 1
        else:
            print(f"lsv: {path} missing; run `python -m cubebot fetch-cubes`")
    for key, cube_id in config.CUBE_COBRA_TARGETS.items():  # other Cube Cobra targets (e.g. "friend")
        if key == "lsv" or args.cube not in (key, "all"):
            continue
        path = config.RAW_DIR / "cubecobra" / f"{cube_id}.json"
        if not path.exists():
            print(f"{key}: {path} missing; run `python -m cubebot fetch-cubes`")
            continue
        c = simcube.from_cubecobra_json(json.loads(path.read_text(encoding="utf-8")), key)
        c.save(CUBES_DIR / f"{key}.json")
        print(f"{key}: {len(c.cards)} cards -> {CUBES_DIR / f'{key}.json'}")
        built += 1
    if args.cube in ("arena", "all"):
        draft_file, carddict = _raw_17l("draft"), config.CUBE_COBRA_EXPORT_DIR / "carddict.json"
        if draft_file.exists() and carddict.exists():
            c, missing = simcube.from_names(seventeenlands.card_names(draft_file),
                                            cubecobra_export.load_json(carddict), "arena", "Arena Powered Cube")
            c.save(CUBES_DIR / "arena.json")
            print(f"arena: {len(c.cards)} cards ({len(missing)} without details) -> {CUBES_DIR / 'arena.json'}")
            if missing:
                print("  no carddict entry:", ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
            built += 1
        else:
            print("arena: needs the 17Lands draft file (`download`) and carddict.json (`fetch-cubecobra`)")
    if not built:
        raise SystemExit(1)


def _sim_custom_cube(args: argparse.Namespace) -> None:
    from cubebot.sim import custom
    from cubebot.sim.cube import Cube
    from cubebot.sim.server import CUBES_DIR

    if not args.key:
        raise SystemExit("--key is required with --list/--base/--custom (e.g. --key mycube)")
    if args.base and args.cubecobra:
        raise SystemExit("use --base or --cubecobra, not both")
    base = Cube.load(CUBES_DIR / f"{args.base}.json") if args.base else None
    if args.cubecobra:  # a Cube Cobra cube (id or short name), custom cards included
        from cubebot.sim.cube import from_cubecobra_json

        cc = cubecobra.fetch_cube(args.cubecobra, force=args.force)
        base = from_cubecobra_json(cc, args.key)
        if not args.name:
            args.name = base.name
    names = custom.read_list(Path(args.list)) if args.list else None
    cards = [c for p in args.custom for c in custom.load_custom_cards(Path(p))]
    carddict = {}
    src = config.CUBE_COBRA_EXPORT_DIR / "carddict.json"
    if names is not None:
        if src.exists():
            carddict = cubecobra_export.load_json(src)
        else:
            print(f"warning: {src} missing (run fetch-cubecobra); listed real cards will have no details")
    remove = custom.read_list(Path(args.remove)) if args.remove else []
    cube, missing = custom.build_cube(args.key, args.name or args.key, base=base, names=names, custom=cards,
                                      carddict=carddict, remove=remove)
    path = CUBES_DIR / f"{args.key}.json"
    cube.save(path)
    n_custom = sum(c.custom for c in cube.cards)
    print(f"{args.key}: {len(cube.cards)} cards ({n_custom} custom) -> {path}")
    if missing:
        print(f"  {len(missing)} listed card(s) not found (kept without details; define them in a custom file):",
              ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
    if len(cube.cards) < 360:
        print(f"  note: an 8-seat 3x15 draft needs 360 cards; use simulate --pack-size {len(cube.cards) // 24}")


def cmd_simulate(args: argparse.Namespace) -> None:
    from cubebot.sim.cube import Cube
    from cubebot.sim.engine import run_draft
    from cubebot.sim.server import CUBES_DIR, builder_for, lineup, save_log, score_decks

    cube = Cube.load(CUBES_DIR / f"{args.cube}.json")
    log = run_draft(cube, lineup(args.bots), seed=args.seed, packs=args.packs, pack_size=args.pack_size,
                    builder=builder_for(cube))
    score_decks(log)
    path = save_log(log, Path(args.out_dir) if args.out_dir else config.DERIVED_DIR / "drafts")
    print(f"{cube.name}: seed {log['seed']}, {len(log['picks'])} picks in {log['elapsed_s']}s -> {path}")
    for d in log["decks"]:
        print(f"  seat {d['seat'] + 1} ({log['seats'][d['seat']]['bot']}): {d['colors'] or 'C'}  "
              f"{len(d['main'])} cards + {sum(d['basics'].values())} basics")
    print("Open it with `python -m cubebot draft-viewer` (or load the file in viewer/index.html).")


def cmd_draft_viewer(args: argparse.Namespace) -> None:
    from cubebot.sim.server import serve

    serve(port=args.port, open_browser=not args.no_open, host=args.host)


def cmd_review_bundle(args: argparse.Namespace) -> None:
    from cubebot.review import bundle

    bundle.export(Path(args.out) if args.out else bundle.OUT)


def cmd_deck_review(args: argparse.Namespace) -> None:
    from cubebot.review import bundle, server

    server.serve(port=args.port, data_dir=Path(args.data) if args.data else bundle.OUT,
                 open_browser=not args.no_open, host=args.host)


def cmd_review_site(args: argparse.Namespace) -> None:
    from cubebot.review import bundle, server

    out = server.build_site(Path(args.out), Path(args.data) if args.data else bundle.OUT, args.vision_url)
    print(f"static deck review site in {out}; try: python -m http.server -d {out} 8768")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cubebot")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in [
        ("download", cmd_download),
        ("count", cmd_count),
        ("fetch-cubes", cmd_fetch_cubes),
        ("overlap", cmd_overlap),
        ("fetch-cubecobra", cmd_fetch_cubecobra),
        ("count-cubecobra", cmd_count_cubecobra),
        ("baseline", cmd_baseline),
        ("build-decks", cmd_build_decks),
        ("make-batch", cmd_make_batch),
        ("score-labels", cmd_score_labels),
        ("sim-cube", cmd_sim_cube),
        ("simulate", cmd_simulate),
        ("draft-viewer", cmd_draft_viewer),
        ("lsv-decks", cmd_lsv_decks),
        ("card-features", cmd_card_features),
        ("lanes", cmd_lanes),
        ("model-data", cmd_model_data),
        ("train-model", cmd_train_model),
        ("card-images", cmd_card_images),
        ("running-eval", cmd_running_eval),
        ("judge-batch", cmd_judge_batch),
        ("theme-checks", cmd_theme_checks),
        ("expert-fetch", cmd_expert_fetch),
        ("label-server", cmd_label_server),
        ("retrain", cmd_retrain),
        ("guide-exp", cmd_guide_exp),
        ("auto-sheets", cmd_auto_sheets),
        ("unseen-cards", cmd_unseen_cards),
        ("model-report", cmd_model_report),
        ("lane-roles", cmd_lane_roles),
        ("train-outcome", cmd_train_outcome),
        ("evaluate-pods", cmd_evaluate_pods),
        ("cube-report", cmd_cube_report),
        ("card-names", cmd_card_names),
        ("forge-trial", cmd_forge_trial),
        ("extract-cube", cmd_extract_cube),
        ("cube-baseline", cmd_cube_baseline),
        ("augment-test", cmd_augment_test),
        ("card-value", cmd_card_value),
        ("review-bundle", cmd_review_bundle),
        ("deck-review", cmd_deck_review),
        ("review-site", cmd_review_site),
    ]:
        sp = sub.add_parser(name)
        sp.add_argument("--force", action="store_true", help="re-download even if cached")
        sp.set_defaults(fn=fn)
        if name == "fetch-cubecobra":
            sp.add_argument("--workers", type=int, default=8, help="parallel batch downloads")
            sp.add_argument("--limit", type=int, default=None, help="scan at most N new pick batches")
            sp.add_argument("--no-picks", action="store_true", help="skip the picks scan")
        if name == "build-decks":
            sp.add_argument("--min-games", type=int, default=6)
        if name == "judge-batch":
            sp.add_argument("batches", nargs="+", help="labeling batch files to add judge blocks to (in place)")
            sp.add_argument("--rebuild-ref", action="store_true", help="rebuild the 60%%+ deck percentile reference")
        if name == "make-batch":
            sp.add_argument("--kind", choices=["known-outcome"], default="known-outcome")
            sp.add_argument("--n", type=int, default=60)
            sp.add_argument("--seed", type=int, default=None, help="default: batch number")
            sp.add_argument("--truth", choices=["final-record", "win-rate"], default="final-record",
                            help="final-record: 6-7 win vs 0-1 win finished runs (default); "
                                 "win-rate: the original 6+ game win-rate gap")
            sp.add_argument("--name", default=None, help="overwrite this batch (e.g. batch_001) instead of adding one")
            sp.add_argument("--within", action="store_true",
                            help="pair decks of the same main lane (or lane class) and add attribute ratings")
            sp.add_argument("--near-share", type=float, default=0.25)
            sp.add_argument("--judge", action="store_true", help="add the deck judge's take to every item")
            sp.add_argument("--from-pods", default=None, help="pods dir: blind pairs of two bots' decks (same seed+seat)")
            sp.add_argument("--pods-plan", default="arena:11,lsv:2,synergy:2", help="cube:pairs,... for --from-pods")
            sp.add_argument("--low-wins", default="0-1", help="win range of the weaker run in clear pairs, e.g. 2-4")
            sp.add_argument("--min-skill", type=float, default=0.0, help="17Lands skill bucket floor, e.g. 0.60")
            sp.add_argument("--min-lands", type=float, default=0.0, help="lands + spell//land shares, e.g. 15")
            sp.add_argument("--max-shortfall", type=float, default=None, help="castability shortfall cap, e.g. 0.15")
        if name == "review-bundle":
            sp.add_argument("--out", default=None, help="default data/derived/review_bundle")
        if name == "deck-review":
            sp.add_argument("--port", type=int, default=8767)
            sp.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to let other machines connect")
            sp.add_argument("--data", default=None, help="review bundle folder")
            sp.add_argument("--no-open", action="store_true")
        if name == "review-site":
            sp.add_argument("--out", required=True)
            sp.add_argument("--data", default=None, help="review bundle folder")
            sp.add_argument("--vision-url", default=None, help="screenshot-reading proxy URL (optional)")
        if name == "augment-test":
            sp.add_argument("--cube", default="vintage")
            sp.add_argument("--max-picks", type=int, default=600000)
            sp.add_argument("--epochs", type=int, default=8)
            sp.add_argument("--dim", type=int, default=128)
        if name == "cube-baseline":
            sp.add_argument("--cube", required=True)
            sp.add_argument("--finetune-epochs", type=int, default=3)
        if name == "extract-cube":
            sp.add_argument("--cube", required=True, help="a key of CUBE_COBRA_TARGET_IDS")
            sp.add_argument("--workers", type=int, default=12)
            sp.add_argument("--max-drafts", type=int, default=None, help="newest batches only, about this many drafts")
        if name == "forge-trial":
            sp.add_argument("--pairs", type=int, default=40)
            sp.add_argument("--flagged", type=int, default=10)
            sp.add_argument("--games", type=int, default=10)
            sp.add_argument("--workers", type=int, default=6)
        if name == "lsv-decks":
            sp.add_argument("--cube", default="lsv", help="a key of CUBE_COBRA_TARGET_IDS (decks_<key>.jsonl)")
        if name == "cube-report":
            sp.add_argument("--cube", default="friend", help="a key of CUBE_COBRA_TARGETS")
        if name == "evaluate-pods":
            sp.add_argument("--pods", type=int, default=100)
            sp.add_argument("--cubes", default="arena,lsv")
            sp.add_argument("--bots", default="ours,cubecobra")
        if name == "model-report":
            sp.add_argument("--final", default="d192_e12", help="eval_<this>.json holds the final model's results")
        if name == "unseen-cards":
            sp.add_argument("--epochs", type=int, default=8)
            sp.add_argument("--dim", type=int, default=128)
            sp.add_argument("--dropout", type=float, default=0.15)
        if name == "guide-exp":
            sp.add_argument("--epochs", type=int, default=12)
            sp.add_argument("--sheet", action="append", help="extra Synergy sheet file to evaluate (repeatable)")
            sp.add_argument("--offset-dropout", type=float, default=0.15)
            sp.add_argument("--aux-weight", type=float, default=0.0, help="sheet belief vs final-deck lanes loss")
            sp.add_argument("--tag", default="", help="suffix for checkpoints, models and results")
            sp.add_argument("--fresh", action="store_true", help="ignore training checkpoints")
        if name == "auto-sheets":
            sp.add_argument("cubes", nargs="*", default=["arena", "lsv", "vintage"])
        if name == "label-server":
            sp.add_argument("--port", type=int, default=8000)
            sp.add_argument("--sync", action="store_true", help="commit + push labels to the 'labels' branch (at most once a minute)")
        if name == "expert-fetch":
            sp.add_argument("user", help="17Lands user id from a shared user_history link")
            sp.add_argument("--start", default="2019-01-01")
            sp.add_argument("--name", default="jonathan", help="data/<name>_17lands/ (gitignored)")
            sp.add_argument("--only", default="Cube - Powered", help="fetch only events with this expansion ('' = every cube event)")
        if name == "retrain":
            sp.add_argument("--rebuild", action="store_true", help="rebuild v2 picks even if they exist")
            sp.add_argument("--fresh", action="store_true", help="ignore v2 training checkpoints")
            sp.add_argument("--promote", action="store_true", help="make the v2 model the deployed one")
        if name == "train-model":
            sp.add_argument("--epochs", type=int, default=4)
            sp.add_argument("--no-ablations", action="store_true", help="train only the full model")
            sp.add_argument("--dim", type=int, default=128, help="card/context vector size")
            sp.add_argument("--resume", action="store_true", help="continue from the per-epoch checkpoints")
            sp.add_argument("--offset-dropout", type=float, default=0.0,
                            help="share of cards scored from content only in each training batch")
        if name == "lanes":
            sp.add_argument("--k", type=int, default=15, help="number of lanes")
            sp.add_argument("--functions", type=int, default=60, help="card-function clusters")
        if name == "card-features":
            sp.add_argument("--no-tags", action="store_true", help="skip Scryfall Tagger tag queries")
            sp.add_argument("--out", help="write here instead of data/derived/card_features.parquet "
                                          "(e.g. for a retrain that must not disturb the deployed model)")
        if name == "score-labels":
            sp.add_argument("files", nargs="+", help="labels_*.json exported from the page")
        if name == "baseline":
            sp.add_argument("--holdout-pct", type=int, default=10, help="share of 17Lands drafts to score")
        if name == "sim-cube":
            sp.add_argument("--cube", default="all", help="lsv, arena, another Cube Cobra target key (e.g. friend), or all")
            sp.add_argument("--key", help="custom cube key (file name); needed with the options below")
            sp.add_argument("--name", help="custom cube display name")
            sp.add_argument("--list", help="cube list: one card name per line (or 'N Name')")
            sp.add_argument("--base", help="start from an existing sim cube, e.g. lsv")
            sp.add_argument("--cubecobra", help="start from a Cube Cobra cube (id or short name), custom cards included")
            sp.add_argument("--custom", action="append", default=[], help="custom cards file (.json or .csv); repeatable")
            sp.add_argument("--remove", help="file of card names to take out of the cube")
        if name == "simulate":
            sp.add_argument("--cube", default="lsv", help="key of a sim-cube file (lsv, arena)")
            sp.add_argument("--bots", default="ours_running", help="bot or bots joined by + (cycled over 8 seats); ours_running (needs lambda 0.5 + running-deck mu 0.1) is the production bot")
            sp.add_argument("--seed", type=int, default=None)
            sp.add_argument("--packs", type=int, default=3)
            sp.add_argument("--pack-size", type=int, default=15)
            sp.add_argument("--out-dir", default=None)
        if name == "draft-viewer":
            sp.add_argument("--port", type=int, default=8766)
            sp.add_argument("--no-open", action="store_true", help="don't open a browser")
            sp.add_argument("--host", default="127.0.0.1",
                            help="0.0.0.0 lets friends on your network join a table")
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
