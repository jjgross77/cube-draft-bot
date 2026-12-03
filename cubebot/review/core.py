"""Deck review engine: rate a 40-card deck on several dimensions and suggest sideboard swaps.

Everything here needs only numpy plus a review bundle (see ``bundle.py``), so the same code runs
on the local server and in the browser under Pyodide. The scorer is the outcome model
(``cubebot.evaluators.outcome``): deck features -> predicted game win rate, trained on 17Lands
Arena Powered Cube runs. Ratings compare a deck's features with the same features over 17Lands
decks, and with what 6-7 win decks do.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass

import numpy as np

from cubebot import cards as cn
from cubebot import deckfeatures as dfx
from cubebot.evaluators import outcome as OC
from cubebot.evaluators.context import CardContext
from cubebot.review.lessons import PRINCIPLE
from cubebot.review.lessons import lessons as lessons_for
from cubebot.review.trees import Forest

BASICS = dict(dfx.BASIC_COLOR)                       # Plains -> W
BASIC_FOR = {c: n for n, c in BASICS.items()}        # W -> Plains
CMC_LABELS = ["1", "2", "3", "4", "5", "6+"]
HIGH_SKILL = OC.HIGH_SKILL
MIN_SWAP_GAIN = 0.002                               # 0.2 points of predicted game win rate

DIMENSIONS = [
    ("quality", "Card quality"),
    ("curve", "Curve"),
    ("mana", "Mana and fixing"),
    ("interaction", "Interaction"),
    ("threats", "Threats and finishers"),
    ("colors", "Color count"),
    ("synergy", "Focus and synergy"),
]


# ---------------------------------------------------------------- deck lists


_LINE = re.compile(r"^\s*(?:(\d+)\s*x?\s+)?(.+?)\s*(?:\(([A-Za-z0-9]{2,6})\)\s*[\w-]*)?\s*$")
_SECTION = {"deck": "main", "main": "main", "maindeck": "main", "main deck": "main", "sideboard": "side",
            "side": "side", "companion": "side", "commander": "main"}


def parse_decklist(text: str) -> tuple[dict[str, int], dict[str, int], list[str]]:
    """Arena export text (or a plain "N Card" list) -> (main, sideboard, lines it could not read).

    Arena's Export button writes ``Deck`` and ``Sideboard`` headers and ``1 Card Name (SET) 123``
    lines. Without headers, a blank line after the main deck starts the sideboard (MTGO style).
    """
    main: dict[str, int] = {}
    side: dict[str, int] = {}
    bad: list[str] = []
    section = "main"
    saw_header = False
    seen_cards = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if seen_cards and not saw_header and section == "main":
                section = "side"
            continue
        low = line.lower().rstrip(":")
        if low in _SECTION:
            section = _SECTION[low]
            saw_header = True
            continue
        if low in ("about",) or low.startswith("name "):
            continue
        m = _LINE.match(line)
        if not m or not m.group(2):
            bad.append(line)
            continue
        n = int(m.group(1) or 1)
        name = m.group(2).strip()
        if not re.search(r"[A-Za-z]", name):
            bad.append(line)
            continue
        target = main if section == "main" else side
        target[name] = target.get(name, 0) + n
        seen_cards = True
    return main, side, bad


def format_decklist(main: dict[str, int], side: dict[str, int]) -> str:
    out = ["Deck"] + [f"{n} {c}" for c, n in main.items()]
    if side:
        out += ["", "Sideboard"] + [f"{n} {c}" for c, n in side.items()]
    return "\n".join(out)


# ---------------------------------------------------------------- bundle loading


@dataclass
class Reviewer:
    ctx: CardContext
    forest: Forest
    feature_names: list[str]
    meta: dict
    images: dict[str, str]
    pickmodel: object = None                  # review.pickmodel.PickModel, when the bundle has one
    arena_names: dict | None = None           # Arena grpId (str) -> card name, for Player.log drafts

    # -- construction

    @staticmethod
    def from_json(cards_json: str, model_json: str, meta_json: str, images_json: str | None = None,
                  pickmodel_json: str | None = None, arena_json: str | None = None) -> Reviewer:
        cards = json.loads(cards_json)["cards"]
        model = json.loads(model_json)
        meta = json.loads(meta_json)
        facts, gih, mp, lane = {}, {}, {}, {}
        for name, c in cards.items():
            facts[name] = dfx.CardFacts(
                name=name, types=c.get("types", []), cmc=float(c.get("cmc", 0)), pips=c.get("pips", {}),
                power=c.get("power"), text=c.get("text", ""), tags=c.get("tags", []), produces=c.get("produces", ""),
                fetches=c.get("fetches", ""), mdfc_land=bool(c.get("mdfc_land", False)))
            if c.get("gih") is not None:
                gih[name] = c["gih"]
            if c.get("mp") is not None:
                mp[name] = c["mp"]
            if c.get("lane") is not None:
                lane[name] = np.asarray(c["lane"], dtype=np.float32)
        ctx = CardContext(
            facts=facts, lane_profile=lane, lane_names=meta["lane_names"],
            lane_class={int(k): v for k, v in meta["lane_class"].items()},
            roles={int(k): v for k, v in meta["roles"].items()},
            enabler_target={int(k): v for k, v in meta["enabler_target"].items()},
            gih=gih, model_power=mp, default_power=meta["default_power"])
        images = json.loads(images_json)["images"] if images_json else {}
        pm = None
        if pickmodel_json:
            from cubebot.review.pickmodel import PickModel

            pm = PickModel(json.loads(pickmodel_json))
        arena = json.loads(arena_json)["names"] if arena_json else None
        return Reviewer(ctx, Forest(model), model["feature_names"], meta, images, pm, arena)

    @staticmethod
    def load(path) -> Reviewer:
        from pathlib import Path

        p = Path(path)
        read = lambda n: (p / n).read_text(encoding="utf-8") if (p / n).exists() else None
        return Reviewer.from_json(read("cards.json"), read("model.json"), read("meta.json"), read("images.json"),
                                  read("pickmodel.json"), read("arena_ids.json"))

    # -- names

    def _name_index(self) -> dict[str, str]:
        idx = getattr(self, "_idx", None)
        if idx is None:
            idx = {}
            has = lambda x: x in self.ctx.gih or x in self.ctx.model_power
            for n in self.ctx.facts:  # "Life" and "Life // Death" share a key: keep the one with win data
                k = cn.normalize(n)
                if k not in idx or (has(n) and not has(idx[k])):
                    idx[k] = n
            self._idx = idx
            self._keys = list(idx)
        return idx

    def resolve(self, name: str, pool: list[str] | None = None) -> tuple[str | None, float]:
        """Card name as written (OCR or export) -> (known card name, confidence 0-1) or (None, 0)."""
        idx = self._name_index()
        k = cn.normalize(name)
        if k in idx:
            return idx[k], 1.0
        if name in BASICS:
            return name, 1.0
        # prefer the cube's own list, then every card in the bundle
        for keys in ([cn.normalize(x) for x in pool] if pool else None, self._keys):
            if not keys:
                continue
            m = difflib.get_close_matches(k, keys, n=1, cutoff=0.82)
            if m:
                r = difflib.SequenceMatcher(None, k, m[0]).ratio()
                return idx.get(m[0], m[0]), round(r, 3)
        return None, 0.0

    def resolve_deck(self, main: dict[str, int], side: dict[str, int], cube: str | None = None) -> dict:
        pool = self.meta.get("cubes", {}).get(cube, {}).get("cards") if cube else None
        out = {"main": {}, "side": {}, "fixed": [], "unknown": []}
        for key, src in (("main", main), ("side", side)):
            for raw, n in src.items():
                name, conf = self.resolve(raw, pool)
                if name is None:
                    out["unknown"].append({"name": raw, "count": n, "where": key})
                    name = raw
                elif name != raw and cn.normalize(name) != cn.normalize(raw):
                    out["fixed"].append({"from": raw, "to": name, "confidence": conf})
                out[key][name] = out[key].get(name, 0) + n
        return out

    # -- scoring

    def features(self, deck: dict[str, int], skill: float = HIGH_SKILL) -> np.ndarray:
        return OC.deck_features(deck, self.ctx, skill)

    def score(self, deck: dict[str, int], skill: float = HIGH_SKILL) -> float:
        return float(self.forest.predict(self.features(deck, skill)[None, :])[0])

    def score_many(self, decks: list[dict[str, int]], skill: float = HIGH_SKILL) -> np.ndarray:
        if not decks:
            return np.zeros(0)
        return self.forest.predict(np.stack([self.features(d, skill) for d in decks]))

    def metrics(self, deck: dict[str, int]) -> dict:
        """Readable deck facts: the outcome model's features plus curve, colors and roles."""
        f = dict(zip(self.feature_names, self.features(deck).tolist()))
        facts = self.ctx.facts
        nonland = [(n, c) for n, c in deck.items() if n not in BASICS and not (n in facts and facts[n].is_land)]
        spells = sum(c for _, c in nonland)
        curve = [f[k] for k in self.feature_names if k.startswith("cmc_")]
        cmcs = [facts[n].cmc for n, c in nonland for _ in range(c) if n in facts and not facts[n].mdfc_land]
        mana = dfx.mana_report(deck, facts)
        lane_vec = [f[k] for k in self.feature_names if k.startswith("lane_") and k[5:].isdigit()]
        main_lane = int(np.argmax(lane_vec)) + 1 if lane_vec else 0
        names = self.ctx.lane_names
        return {
            **f, "spells": spells, "cards": sum(deck.values()), "curve": curve,
            "avg_cmc": round(float(np.mean(cmcs)), 2) if cmcs else 0.0,
            "cheap": sum(1 for x in cmcs if x <= 2),
            "colors": mana.colors, "splash_colors": mana.splash_colors, "sources": mana.sources,
            "needed": {c: round(v, 1) for c, v in mana.needed.items()},
            "main_lane": names[main_lane - 1].split(":")[0].strip() if 0 < main_lane <= len(names) else "",
            "main_lane_class": self.ctx.lane_class.get(main_lane, ""),
            "unknown_cards": [n for n, _ in nonland if n not in facts],
            "no_win_data": [n for n, _ in nonland if n in facts and n not in self.ctx.gih and n not in self.ctx.model_power],
        }

    # -- ratings

    def _pct(self, metric: str, v: float) -> float:
        ref = self.meta["reference"].get(metric)
        if not ref:
            return 0.5
        q = np.asarray(ref["all"], dtype=float)          # 21 quantiles: 0, 5, ..., 100
        return float(np.interp(v, q, np.linspace(0, 1, len(q)), left=0.0, right=1.0)) if q[-1] > q[0] else 0.5

    def _win(self, metric: str, key: str = "win_median") -> float | None:
        ref = self.meta["reference"].get(metric)
        return None if not ref else ref.get(key)

    def curve_distance(self, m: dict) -> float:
        win = np.asarray(self.meta["reference"]["curve_win_share"], dtype=float)
        c = np.asarray(m["curve"], dtype=float)
        share = c / c.sum() if c.sum() else c
        return float(np.abs(share - win).sum())

    def dimensions(self, m: dict) -> dict[str, dict]:
        """Each dimension: score 0-10 (10 = what the best decks look like) and a one-line note."""
        out: dict[str, dict] = {}
        pct = self._pct

        def up_to_winners(metric, v):  # more is better, up to the 6-7 win decks' upper quartile
            top = pct(metric, self._win(metric, "win_p75") or v)
            return min(1.0, pct(metric, v) / max(top, 0.05))

        # card quality
        q = 0.6 * pct("power_mean", m["power_mean"]) + 0.4 * pct("power_top10", m["power_top10"])
        out["quality"] = {"score": q, "note": (
            f"Average card {m['power_mean'] * 100:.1f}% games-in-hand win rate, best ten {m['power_top10'] * 100:.1f}%. "
            f"Higher than {q * 100:.0f}% of 17Lands decks.")}

        # curve
        d = self.curve_distance(m)
        cs = 1.0 - pct("curve_distance", d)
        win_share = self.meta["reference"]["curve_win_share"]
        spells = max(1, sum(m["curve"]))
        diffs = [(CMC_LABELS[i], m["curve"][i] - win_share[i] * spells) for i in range(len(CMC_LABELS))]
        worst = max(diffs, key=lambda t: abs(t[1]))
        hint = (f" Most off: {abs(worst[1]):.0f} {'more' if worst[1] > 0 else 'fewer'} {worst[0]}-drops than winning decks."
                if abs(worst[1]) >= 1.5 else "")
        out["curve"] = {"score": cs, "note": f"Average mana value {m['avg_cmc']}, {m['cheap']} plays at 2 or less.{hint}"}

        # mana and fixing
        short = m["castability_shortfall"]
        ms = 1.0 - pct("castability_shortfall", short)
        lo, hi = self._win("lands", "win_p10") or 15.5, self._win("lands", "win_p90") or 17.5
        lands = m["lands"]
        off = max(0.0, lo - lands, lands - hi)
        ms = max(0.0, ms - 0.15 * off)
        src = ", ".join(f"{c} {m['sources'].get(c, 0):g}/{m['needed'][c]:g}" for c in m["colors"] if c in m["needed"])
        note = f"{lands:g} lands, {m['fixers']:g} fixers. Colored sources vs needed: {src or 'n/a'}."
        if off:
            note += f" Winning decks play {lo:g}-{hi:g} lands."
        if short > 0.05:
            note += f" About {short * 100:.0f}% of spells are short of sources."
        out["mana"] = {"score": ms, "note": note}

        # interaction / threats
        for key, metric, label in (("interaction", "interaction", "interaction spells"),
                                   ("threats", "finishers", "finishers")):
            s = up_to_winners(metric, m[metric])
            wm = self._win(metric)
            out[key] = {"score": s, "note": f"{m[metric]:g} {label}; 6-7 win decks run about {wm:g}." if wm is not None
                        else f"{m[metric]:g} {label}."}
        out["threats"]["note"] += f" {m['creatures']:g} creatures."

        # color count
        ncol = len(m["colors"])
        bucket = f"{ncol}{'+splash' if m['splash_colors'] else ''}"
        wr = self.meta["reference"].get("winrate_by_colors", {})
        if wr and bucket in wr:
            vals = list(wr.values())
            lo_, hi_ = min(vals), max(vals)
            cv = (wr.get(bucket, lo_) - lo_) / (hi_ - lo_) if hi_ > lo_ else 0.5
        else:
            cv = {1: 0.9, 2: 1.0, 3: 0.6}.get(ncol, 0.3)
        cv = max(0.0, cv - 0.5 * max(0.0, short - 0.05))
        label = {0: "Colorless", 1: "Mono-color", 2: "Two colors", 3: "Three colors"}.get(ncol, f"{ncol} colors")
        best = max(wr, key=wr.get) if wr else "2"
        out["colors"] = {"score": cv, "note": (
            f"{label}{' with a ' + m['splash_colors'] + ' splash' if m['splash_colors'] else ''} ({m['colors'] or '-'}). "
            f"17Lands {bucket.replace('+splash', ' + splash')}-color decks win {wr.get(bucket, 0) * 100:.1f}% of games"
            + (f" (best: {best.replace('+splash', ' + splash')}, {wr.get(best, 0) * 100:.1f}%)." if best != bucket else ".")
            if bucket in wr
            else f"{label}{' with a ' + m['splash_colors'] + ' splash' if m['splash_colors'] else ''}. Few 17Lands decks look like this.")}

        # focus and synergy
        fs = pct("lane_focus", m["lane_focus"])
        if m["main_lane_class"] == "synergy":
            fs = 0.5 * fs + 0.5 * m["main_balance_target"]
            note = (f"Main lane: {m['main_lane']} (synergy). {m['main_enablers']:g} enablers, {m['main_payoffs']:g} payoffs; "
                    f"balance {m['main_balance_target'] * 100:.0f}% of what winning decks have.")
        else:
            note = f"Main lane: {m['main_lane'] or 'none'} (good-stuff). Focus higher than {fs * 100:.0f}% of decks."
        out["synergy"] = {"score": fs, "note": note}

        for v in out.values():
            v["score"] = round(10 * float(np.clip(v["score"], 0, 1)), 1)
        return out

    # -- swaps

    def swap_candidates(self, main: dict[str, int], side: dict[str, int]) -> list[tuple[str, str | None, str | None]]:
        """(label, card out, card in): one-for-one swaps, land-count changes and basic changes.

        Kept only when the land count stays within what 6-7 win decks play and an incoming spell is castable
        (each of its colors has at least 75% of the Karsten source target after the swap)."""
        facts = self.ctx.facts
        share = lambda n: 1.0 if n in BASICS else facts[n].land_share if n in facts else 0.0
        outs = [n for n in main if main[n] > 0]
        ins = [n for n in side if side[n] > 0 and n not in BASICS]
        colors = dfx.mana_report(main, facts).colors or "WUBRG"
        basics_in = [BASIC_FOR[c] for c in colors]
        lands = sum(c * share(n) for n, c in main.items())
        lo, hi = self._win("lands", "win_p10") or 15.5, self._win("lands", "win_p90") or 17.5
        lane_mix = self.features(main)[[j for j, k in enumerate(self.feature_names) if k[:5] == "lane_" and k[5:].isdigit()]]

        def off_plan(i):
            """A synergy card (storm, reanimator, ...) whose archetype the deck isn't in: its 17Lands win rate
            comes from the decks built around it, so it would mislead the scorer here."""
            p = self.ctx.lane_profile.get(i)
            if p is None or not len(lane_mix):
                return False
            j = int(np.argmax(p))
            return self.ctx.lane_class.get(j + 1) == "synergy" and float(lane_mix[j]) < 0.15

        def ok(o, i):
            if off_plan(i):
                return False
            after = lands - share(o) + share(i)
            if after != lands and not (lo - 0.01 <= after <= hi + 0.01):
                return False
            f = facts.get(i)
            if f is None or f.is_land or not f.pips:
                return True
            src = dfx.mana_report(self._apply(main, o, i), facts).sources
            return all(src.get(c, 0.0) >= 0.75 * dfx.source_target(p, f.cmc) for c, p in f.pips.items())

        cands = []
        for o in outs:
            for i in ins:
                if ok(o, i):
                    cands.append(("land-" if o in BASICS and share(i) < 1 else "swap", o, i))
            if o not in BASICS and share(o) < 1:
                for b in basics_in:  # one more land
                    if ok(o, b):
                        cands.append(("land+", o, b))
        for b in [n for n in outs if n in BASICS]:
            for b2 in basics_in:
                if b2 != b:
                    cands.append(("basics", b, b2))
        return cands

    @staticmethod
    def _apply(deck: dict[str, int], out: str | None, inn: str | None) -> dict[str, int]:
        d = dict(deck)
        if out:
            d[out] -= 1
            if d[out] <= 0:
                del d[out]
        if inn:
            d[inn] = d.get(inn, 0) + 1
        return d

    def suggest(self, main: dict[str, int], side: dict[str, int], max_swaps: int = 4, top: int = 8) -> dict:
        """Best single swaps by predicted win rate, then a greedy build that applies up to ``max_swaps``."""
        base = self.score(main)
        cands = self.swap_candidates(main, side)
        decks = [self._apply(main, o, i) for _, o, i in cands]
        scores = self.score_many(decks)
        order = np.argsort(-scores)
        singles, used = [], set()
        base_dims = self.dimensions(self.metrics(main))
        for j in order:
            gain = float(scores[j] - base)
            if gain < MIN_SWAP_GAIN or len(singles) >= top:
                break
            kind, o, i = cands[j]
            # one suggestion per incoming card (its best partner), and one basic land per card cut: "Forest for
            # Titania", not the same land swap four times with each basic
            key = ("basic", o) if i in BASICS else i
            if key in used:
                continue
            used.add(key)
            dims = self.dimensions(self.metrics(decks[j]))
            why = [{"dimension": k, "label": dict(DIMENSIONS)[k], "change": round(dims[k]["score"] - base_dims[k]["score"], 1)}
                   for k in dims if abs(dims[k]["score"] - base_dims[k]["score"]) >= 0.3]
            why.sort(key=lambda w: -abs(w["change"]))
            singles.append({"kind": kind, "out": o, "in": i, "gain": round(gain, 4), "why": why})

        # greedy: take the best swap, rescore, repeat (a card goes in at most once)
        deck, sb, steps, cur = dict(main), dict(side), [], base
        for _ in range(max_swaps):
            cands = self.swap_candidates(deck, sb)
            if not cands:
                break
            decks = [self._apply(deck, o, i) for _, o, i in cands]
            sc = self.score_many(decks)
            j = int(np.argmax(sc))
            if sc[j] - cur < MIN_SWAP_GAIN:
                break
            kind, o, i = cands[j]
            steps.append({"kind": kind, "out": o, "in": i, "gain": round(float(sc[j] - cur), 4)})
            deck, cur = decks[j], float(sc[j])
            if i and i not in BASICS:
                sb = self._apply(sb, i, None)
            if o and o not in BASICS:
                sb = self._apply(sb, None, o)
        return {"singles": singles, "build": {"steps": steps, "score": round(cur, 4), "gain": round(cur - base, 4),
                                              "main": deck}}

    # -- the whole review

    def review(self, main: dict[str, int], side: dict[str, int] | None = None, cube: str | None = None,
               suggest: bool = True) -> dict:
        side = side or {}
        res = self.resolve_deck(main, side, cube)
        main_r, side_r = res["main"], res["side"]
        m = self.metrics(main_r)
        score = self.score(main_r)
        dims = self.dimensions(m)
        overall_pct = self._pct("score", score)
        dim_mean = float(np.mean([d["score"] for d in dims.values()])) / 10
        blend = 0.6 * overall_pct + 0.4 * dim_mean
        g = grade(blend)
        caps = []
        if dims["mana"]["score"] < 2.5:
            caps.append("the mana is shaky")
        if len(m["colors"]) >= 4:
            caps.append("it plays four or more colors")
        if caps and blend > 0.30:
            blend, g = min(blend, 0.30), grade(min(blend, 0.30))
        if m["cards"] < 38:
            g = "?"
        out = {
            "deck": {"main": main_r, "side": side_r, "cards": m["cards"], "fixed_names": res["fixed"],
                     "unknown": res["unknown"], "no_win_data": m["no_win_data"]},
            "overall": {"win_rate": round(score, 4), "percentile": round(overall_pct * 100, 1),
                        "grade": g, "rating": None if g == "?" else round(blend * 100, 1), "capped_because": caps,
                        "skill": HIGH_SKILL,
                        "winner_median": self._win("score")},
            "dimensions": [{"key": k, "label": lab, **dims[k]} for k, lab in DIMENSIONS],
            "metrics": {k: m[k] for k in ("spells", "lands", "avg_cmc", "cheap", "curve", "colors", "splash_colors",
                                         "sources", "needed", "interaction", "finishers", "creatures", "fixers",
                                         "main_lane", "main_lane_class")},
            "curve_win_share": self.meta["reference"]["curve_win_share"],
            "cards": self.card_info(list(main_r) + list(side_r)),
            "warnings": warnings(m, main_r),
            "lessons": self.lessons(main_r, side_r),
            "principle": PRINCIPLE,
        }
        if suggest:
            out["suggestions"] = self.suggest(main_r, side_r)
        return out

    def lessons(self, main: dict[str, int], side: dict[str, int]) -> list[dict]:
        try:
            return lessons_for(main, side, self.ctx.facts, self.ctx.power, ctx=self.ctx)
        except Exception:  # noqa: BLE001 - coaching is optional
            return []

    def card_info(self, names: list[str]) -> dict[str, dict]:
        out = {}
        for n in dict.fromkeys(names):
            f = self.ctx.facts.get(n)
            out[n] = {"cmc": f.cmc if f else None, "types": f.types if f else [],
                      "colors": "".join(c for c in "WUBRG" if f and c in f.pips),
                      "land": bool(f and f.is_land) or n in BASICS,
                      "power": round(self.ctx.power(n), 4) if f else None,
                      "image": self.images.get(n)}
        return out


def grade(pct: float) -> str:
    for cut, g in ((0.9, "A"), (0.75, "A-"), (0.6, "B+"), (0.45, "B"), (0.3, "B-"), (0.2, "C+"), (0.1, "C")):
        if pct >= cut:
            return g
    return "D"


def warnings(m: dict, deck: dict[str, int]) -> list[str]:
    w = []
    if m["cards"] < 40:
        w.append(f"The deck has {m['cards']} cards; Arena needs at least 40.")
    elif m["cards"] > 40:
        w.append(f"The deck has {m['cards']} cards. The model was trained on 40-card decks.")
    if m["unknown_cards"]:
        w.append("Not recognized (rated as an average card): " + ", ".join(m["unknown_cards"][:8]))
    if m["no_win_data"]:
        w.append(f"{len(m['no_win_data'])} card(s) have no 17Lands win-rate data yet (newer than the data); "
                 "they count as average cards: " + ", ".join(m["no_win_data"][:6]))
    return w
