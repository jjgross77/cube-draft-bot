"""Deck judge: the bot's take on a deck or a pair of decks (``python -m cubebot judge-batch``).

Reusable on any plain decklist (main incl. basics; sideboard optional). For one deck:

- ``win_rate``: the outcome model's predicted game win rate at a 0.66 pilot;
- ``scores`` 1-5 for mana, curve, interaction, plan and cohesion: each attribute's features (the same
  groups as ``labeling.ATTRIBUTE_FEATURES``) as percentiles among 17Lands decks of 60%+ drafters in
  the same archetype class, averaged and cut into fifths;
- ``flags``: rule checks, bad and good (4+ colors is the one theme that predicts losses beyond the
  outcome model; the rest explain what the scores already price in);
- ``key_cards``: the three best and three worst cards by their ridge win-rate contribution
  (``card_value.json``), with a reason where a rule explains it.

For a pair, ``p_a`` = P(A is the better deck) from the difference in predicted win rate, and the call is
"close" when that is within 0.4-0.6.

Percentile references are built once from finished 17Lands runs (``data/derived/judge_ref.json``).
"""

from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np

from cubebot import config
from cubebot import deckfeatures as dfx

REF_PATH = config.DERIVED_DIR / "judge_ref.json"
ATTRS = {
    "mana": ["castability", "fixers", "no_color_screw", "easy_casts"],
    "curve": ["on_curve", "mana_by_t4"],
    "interaction": ["interaction"],
    "plan": ["finishers", "threats"],
    "cohesion": ["top2_share"],  # then capped by the number of competing plans (see scores)
}
# Extra features for one class: aggro decks need creatures down early, not just cheap spells.
CLASS_ATTRS = {("aggro", "curve"): ["early_threats"]}
EXTRA_FEATS = ["early_threats"]
PAIR_SCALE = 0.03


def deck_class(lane_cls: str, plans: int) -> str:
    """An aggro lane deck spread over 3+ plans plays as midrange ("value"), not aggro: it shouldn't be
    held to aggro's one-drop count (Jonathan, batch_003-007 A: a 3-color deck with bigger plays)."""
    return "value" if lane_cls == "aggro" and plans >= 3 else lane_cls  # win-rate difference giving ~73% P(better): clear-pair AUC of the outcome model
CLOSE = (0.4, 0.6)
GOLDFISH_GAMES = 600
# Cheap hand disruption. In 17Lands decks a first discard spell is worth +2.3 pts more in combo decks than
# in others (t 2.8; the overall negative comes from non-combo decks), and extra copies in combo cost ~1.5
# pts each (t -2.3). Whether it beats no discard in combo isn't clear (t 1.3), and interaction-heavy
# non-combo decks get nothing extra from it (t 0.0), so the judge only stops calling a combo deck's
# single discard spell a mistake and notes its role. "Combo" here = a combo-class lane with 3+ of the deck's
# lane cards (recall 0.70 / precision 0.42 against the NMF lane membership of 17Lands decks).
DISCARD = {"Duress", "Thoughtseize", "Inquisition of Kozilek", "Grief", "Hymn to Tourach", "Kitesail Freebooter",
           "Tidehollow Sculler"}


class Judge:
    def __init__(self, ctx=None, om=None):
        from cubebot.__main__ import _raw_17l
        from cubebot.evaluators.context import load_or_build
        from cubebot.evaluators.outcome import OutcomeModel

        self.ctx = ctx or load_or_build(_raw_17l("game"))
        self.om = om or OutcomeModel.load()
        cv = json.loads((config.DERIVED_DIR / "card_value.json").read_text(encoding="utf-8"))
        self.value = {c["card"]: c["contribution_pts"] for c in cv["all_cards"]}
        self.ci = {c["card"]: c.get("ci90_pts") for c in cv["all_cards"]}
        sk = config.DERIVED_DIR / "card_value_60plus.json"
        self.value_60 = json.loads(sk.read_text(encoding="utf-8"))["cards"] if sk.exists() else {}
        prof = np.array(list(self.ctx.lane_profile.values()))
        self.lane_base = prof.mean(0) if len(prof) else None
        self.needs = json.loads((config.DERIVED_DIR / "needs.json").read_text(encoding="utf-8"))
        self.ref = json.loads(REF_PATH.read_text(encoding="utf-8")) if REF_PATH.exists() else None

    # ------------------------------------------------------------ measurements

    def raw(self, deck: dict[str, int]) -> dict:
        from cubebot.evaluators import goldfish as GF
        from cubebot.evaluators.outcome import HIGH_SKILL, deck_features, feature_names
        from cubebot.needs import _main_lane, deck_counts, lane_class

        ctx = self.ctx
        names = feature_names(len(ctx.lane_names))
        x = deck_features(deck, ctx, HIGH_SKILL)
        f = lambda k: float(x[names.index(k)])  # noqa: E731
        g = GF.goldfish(deck, ctx.facts, GOLDFISH_GAMES)
        mana = dfx.mana_report(deck, ctx.facts)
        lane = _main_lane(deck, ctx)
        cnt = deck_counts(deck, ctx.facts, mana.colors or None, ctx.roles.get(lane, {}))
        threats = sum(k for n, k in deck.items() if n in ctx.facts and not ctx.facts[n].is_land
                      and ("Creature" in ctx.facts[n].types or "Planeswalker" in ctx.facts[n].types))
        pl = self.plans(deck)
        lands = sum(k * (1.0 if n in dfx.BASIC_COLOR else ctx.facts[n].land_share if n in ctx.facts else 0.0) for n, k in deck.items())
        return {
            "castability": -f("castability_shortfall"), "fixers": f("fixers"), "no_color_screw": -g.color_screw,
            "on_curve": g.on_curve, "mana_by_t4": g.mana_by_t4, "interaction": f("interaction"),
            "finishers": f("finishers"), "threats": float(threats), "balance": f("main_balance"),
            "lane_focus": f("lane_focus"), **pl,
            "reanimation": self.reanimation(deck),
            # context, not scored
            "shortfall": mana.shortfall, "colors": mana.colors, "splash": mana.splash_colors, "lands": lands,
            "easy_casts": -mana.hard, "hard_casts": mana.hard, **self.drops(deck),
            "lane": lane, "cls": deck_class(lane_class(lane), pl["plans"]), "synergy": ctx.lane_class.get(lane) == "synergy",
            "counts": dict(cnt), "win_rate": float(self.om.predict(x[None, :])[0]),
        }

    def drops(self, deck: dict[str, int]) -> dict:
        """Proactive 1/2/3-drops (creatures and planeswalkers, X costs excluded) and cheap other spells.
        Swords or Portable Hole cost one but are held for later; mana rocks and Moxen aren't plays."""
        p = Counter()
        cheap = 0
        for n, k in deck.items():
            f = self.ctx.facts.get(n)
            if f is None or f.is_land or f.mdfc_land:
                continue
            if "{X}" in (getattr(f, "cost", "") or ""):
                continue
            if "Creature" in f.types or "Planeswalker" in f.types:
                if f.cmc <= 3:
                    p[int(max(f.cmc, 1))] += k
            elif f.cmc <= 1 and not (f.produces and "Artifact" in f.types):
                cheap += k
        return {"p1": p[1], "p2": p[2], "p3": p[3], "early_threats": float(p[1] + p[2]), "cheap_spells": cheap}

    def plans(self, deck: dict[str, int], lift_min: float = 1.3, plan_min: int = 4) -> dict:
        """Competing game plans: each nonland card goes to the lane it is most characteristic of (lane
        profile / average profile >= ``lift_min``); a plan is a lane with ``plan_min``+ such cards.
        ``top2_share`` = share of those cards in the two biggest plans (a two-color deck usually has two)."""
        ctx = self.ctx
        c: Counter = Counter()
        for n, k in deck.items():
            f = ctx.facts.get(n)
            p = ctx.lane_profile.get(n)
            if f is None or f.is_land or p is None or self.lane_base is None:
                continue
            lift = p / np.maximum(self.lane_base, 1e-9)
            j = int(np.argmax(lift))
            if lift[j] >= lift_min:
                c[j + 1] += k
        tot = sum(c.values())
        top = c.most_common()
        incoherent = []
        plan_ids = {j for j, k in top if k >= plan_min}
        for lane, roles in ctx.roles.items():
            if lane not in plan_ids:  # only packages the deck is actually pursuing
                continue
            rc = dfx.role_counts(deck, roles)
            if (rc["enabler"] >= 2 and rc["payoff"] == 0) or (rc["payoff"] >= 2 and rc["enabler"] == 0):
                incoherent.append(ctx.lane_names[lane - 1].split(":")[0])
        from cubebot.autosheet import LANE_CLASS

        return {"combo_plan": any(LANE_CLASS.get(j) == "combo" and k >= 3 for j, k in top),
                "plans": sum(1 for _, k in top if k >= plan_min),
                "plan_lanes": [ctx.lane_names[j - 1].split(":")[0] for j, k in top if k >= plan_min],
                "top2_share": round(sum(k for _, k in top[:2]) / tot, 3) if tot else 1.0,
                "incoherent": incoherent}

    @staticmethod
    def reanimation_unsupported(re_: dict) -> bool:
        """A reanimation plan with nothing to bring back: 2+ pure reanimation spells and no big target.
        One Reanimate or Animate Dead is a fine support card on incidental targets (Jonathan), so it
        isn't a flaw on its own."""
        return re_["spells"] >= 2 and re_["targets"] == 0

    def reanimation(self, deck: dict[str, int]) -> dict:
        """Pure reanimation spells (non-creature enablers that need a target in the graveyard) and the
        deck's targets: role-list payoffs plus any big creature (mana value 6+ or power 6+)."""
        from cubebot.theme_checks import _reanimation_sets

        spells, payoffs = _reanimation_sets()
        facts = self.ctx.facts
        n_sp = sum(k for n, k in deck.items() if n in spells and n in facts and "Creature" not in facts[n].types)
        n_tg = sum(k for n, k in deck.items() if n in facts and "Creature" in facts[n].types
                   and (n in payoffs or facts[n].cmc >= 6 or (facts[n].power or 0) >= 6))
        return {"spells": n_sp, "targets": n_tg}

    def _pct(self, cls: str, feat: str, v: float) -> float:
        ref = (self.ref or {}).get(cls) or {}
        if len(ref.get(feat) or []) < 100:  # thin class: compare with every skilled deck
            ref = (self.ref or {}).get("all") or {}
        arr = ref.get(feat)
        if not arr:
            return 0.5
        return float(np.searchsorted(np.asarray(arr), v, side="right") / len(arr))

    def scores(self, r: dict) -> dict[str, int]:
        out = {}
        for attr, feats in ATTRS.items():
            feats = feats + CLASS_ATTRS.get((r["cls"], attr), [])
            p = np.mean([self._pct(r["cls"], ft, r[ft]) for ft in feats])
            out[attr] = int(min(5, max(1, math.ceil(p * 5)))) if p > 0 else 1
        # cohesion: a deck spread over 3+ plans can't be cohesive; each half-built synergy package costs a point
        # Plans set the band (1-2 plans: 3-5, 3 plans: 2-3, 4+: 1-2); concentration within the class
        # (top-two share vs skilled decks of the same class) picks the step inside it.
        q = self._pct(r["cls"], "top2_share", r["top2_share"])
        if not r.get("synergy", True):
            # Good-stuff aggro/midrange/control: across 5,462 decks of 60%+ drafters, plan count and
            # concentration add nothing beyond card power (scattered ones lose because their cards are
            # weaker), so only half-built packages move it off neutral.
            out["cohesion"] = max(1, 3 + (q >= 0.75) - len(r["incoherent"])
                                  - (1 if self.reanimation_unsupported(r["reanimation"]) else 0))
            return out
        if r["plans"] <= 2:
            coh = 3 + (q >= 0.5) + (q >= 0.75)
        elif r["plans"] == 3:
            coh = 2 + (q >= 0.5)
        else:
            coh = 1 + (q >= 0.5)
        coh -= len(r["incoherent"]) + (1 if self.reanimation_unsupported(r["reanimation"]) else 0)
        out["cohesion"] = max(1, coh)
        return out

    # ------------------------------------------------------------ the take

    def judge_deck(self, deck: dict[str, int], sideboard: dict[str, int] | None = None) -> dict:
        """``deck``: maindeck name -> count, basics included. ``sideboard`` is accepted for callers that
        have it; the judgment is about the maindeck."""
        from cubebot.theme_checks import checks

        r = self.raw(deck)
        sc = self.scores(r)
        c = r["counts"]
        notes = {
            "mana": f"{r['lands']:.0f} lands, {r['fixers']:.0f} fixers, {len(r['colors'])} colors"
                    + (f", splash {r['splash']}" if r["splash"] else "") + f", shortfall {r['shortfall']:.2f}"
                    + (f", {r['hard_casts']:.0f} hard-to-cast spells" if r["hard_casts"] else ""),
            "curve": f"{r['p1']}/{r['p2']}/{r['p3']} creature/planeswalker 1/2/3-drops"
                     + (f" (+{r['cheap_spells']} cheap spells)" if r["cheap_spells"] else "")
                     + f", on curve {r['on_curve']:.0%} of turns",
            "interaction": f"{r['interaction']:.0f} interaction",
            "plan": f"{r['finishers']:.0f} finishers, {r['threats']:.0f} creatures/planeswalkers",
            "cohesion": f"{r['cls']} deck, {r['plans']} plan(s)"
                        + (f" ({', '.join(r['plan_lanes'][:3])})" if r["plan_lanes"] else "")
                        + f", {r['top2_share']:.0%} of its lane cards in the top two"
                        + (f"; half-built: {', '.join(r['incoherent'])}" if r["incoherent"] else ""),
        }
        flags = self._flags(deck, r, checks(deck, self.ctx.facts))
        return {"win_rate": round(r["win_rate"], 4), "scores": sc, "score_notes": notes, "flags": flags,
                "key_cards": self._key_cards(deck, "combo" if r["combo_plan"] else r["cls"])}

    def _flags(self, deck, r, chk) -> list[dict]:
        tgt = self.needs["targets"].get(r["cls"], {})
        c = r["counts"]
        fl = []
        if len(r["colors"]) >= 4:
            fl.append({"id": "four_plus_colors", "sev": "bad",
                       "text": f"{len(r['colors'])}-color mana base ({r['colors']}): ~2.5 pts worse than its cards suggest"})
        if r["shortfall"] > 0.15:
            fl.append({"id": "castability", "sev": "bad", "text": f"castability shortfall {r['shortfall']:.2f} (too few sources)"})
        dt = ((self.ref or {}).get("_drop_targets") or {}).get(r["cls"])
        for k, label in (("drop1", "one-drops"), ("drop2", "two-drops"), ("drop3", "three-drops")):
            # one-drops matter for aggro only (a midrange deck's Swords isn't a turn-1 play anyway)
            if k == "drop1" and r["cls"] != "aggro":
                continue
            slack = 2 if r["cls"] == "aggro" else 3
            if dt:  # proactive drops (creatures/planeswalkers) against winning decks of the class
                have, t, what = r["p" + k[-1]], dt["p" + k[-1]], f"creature/planeswalker {label}"
            else:
                have, t, what = c.get(k, 0), tgt.get(k), label
            if t and have <= t - slack:
                fl.append({"id": f"curve_gap_{k[-1]}", "sev": "bad",
                           "text": f"only {have} {what} (winning {r['cls']} decks: ~{t:.0f})"})
        if chk["draw7_unsupported"]:
            fl.append({"id": "draw7_unsupported", "sev": "bad", "text": "draw-sevens without enough cheap cards to empty the hand"})
        re_ = r["reanimation"]
        if self.reanimation_unsupported(re_):
            fl.append({"id": "reanimation_no_targets", "sev": "bad",
                       "text": f"{re_['spells']} reanimation spell(s) but {re_['targets']} big target(s)"})
        if r["plans"] >= 3 and r.get("synergy", True):  # costs synergy decks; good stuff can flex
            fl.append({"id": "scattered_plans", "sev": "bad",
                       "text": f"spread over {r['plans']} plans ({', '.join(r['plan_lanes'][:4])})"})
        if r["cls"] == "control" and r["finishers"] == 0:
            fl.append({"id": "control_no_finisher", "sev": "bad", "text": "control deck with no finisher"})
        if r["shortfall"] <= 0.02 and len(r["colors"]) <= 3 and r["no_color_screw"] >= -0.01:
            fl.append({"id": "strong_mana", "sev": "good", "text": "clean mana: every spell castable on curve"})
        if r["synergy"] and c.get("enabler", 0) >= 2 and c.get("payoff", 0) >= 2:
            fl.append({"id": "on_plan_payoffs", "sev": "good",
                       "text": f"on-plan: {c.get('enabler', 0)} enablers and {c.get('payoff', 0)} payoffs"})
        disc = [n for n in deck if n in DISCARD]
        if (r["cls"] == "combo" or r["combo_plan"]) and sum(deck[n] for n in disc) == 1:
            fl.append({"id": "combo_hand_disruption", "sev": "good", "text": f"{disc[0]}: hand disruption for combo"})
        if self._pct(r["cls"], "interaction", r["interaction"]) >= 0.8:
            fl.append({"id": "deep_interaction", "sev": "good", "text": f"lots of interaction ({r['interaction']:.0f})"})
        return fl

    def _key_cards(self, deck: dict[str, int], cls: str | None = None) -> list[dict]:
        from cubebot.theme_checks import DRAW7

        facts = self.ctx.facts
        colors = dfx.mana_report(deck, facts).colors
        # lands' contributions are confounded with greedy multicolor decks: show them only in 4+ color decks
        vals = [(n, self.value[n]) for n in deck if n in self.value and n not in dfx.BASIC_COLOR
                and (len(colors) >= 4 or not (n in facts and facts[n].is_land))]
        vals.sort(key=lambda x: -x[1])
        # a negative key card must be clearly negative in the pooled fit (90% interval excludes 0) and
        # negative among 60%+ drafters too (card_value.skilled_fit), when that fit is available
        lone_combo_discard = cls == "combo" and sum(k for n, k in deck.items() if n in DISCARD) == 1
        sure_neg = lambda n: (not (lone_combo_discard and n in DISCARD)  # noqa: E731
                              and (self.ci.get(n) or [0, 0])[1] < 0
                              and (not self.value_60 or self.value_60.get(n, 0.0) < 0))
        pick = [v for v in vals[:3] if v[1] > 0] + [v for v in vals[::-1] if v[1] < 0 and sure_neg(v[0])][:3]
        out = []
        for n, pts in pick:
            f = self.ctx.facts.get(n)
            why = ""
            if n in DRAW7:
                why = "draw-7s lose in this cube unless the deck empties its hand"
            elif "Talisman" in n or (f and not f.is_land and f.produces and f.cmc == 2 and "Artifact" in f.types):
                why = "2-mana rocks underperform here"
            elif f and f.is_land and pts < 0:
                why = "drafted early, adds little"
            elif pts >= 0.5:
                why = "one of the cube's strongest cards"
            if pts < 0 and n in self.value_60:
                note = f"{self.value_60[n]:+.2f} among 60%+ drafters"
                why = f"{why}; {note}" if why else note
            out.append({"name": n, "pts": round(pts, 2), "why": why})
        return out

    def judge_pair(self, a: dict[str, int], b: dict[str, int], sb_a=None, sb_b=None) -> dict:
        ja, jb = self.judge_deck(a, sb_a), self.judge_deck(b, sb_b)
        d = ja["win_rate"] - jb["win_rate"]
        p_a = 1.0 / (1.0 + math.exp(-d / PAIR_SCALE * 1.0))
        call = "close" if CLOSE[0] <= p_a <= CLOSE[1] else ("A" if p_a > 0.5 else "B")
        better, worse = (ja, jb) if d >= 0 else (jb, ja)
        diffs = sorted(((better["scores"][k] - worse["scores"][k], k) for k in ATTRS), reverse=True)
        reason = ", ".join(k for v, k in diffs if v > 0)[:60]
        bad = [f["text"].split(":")[0].split(" (")[0] for f in worse["flags"] if f["sev"] == "bad"][:1]
        side = "A" if d >= 0 else "B"
        summary = (f"{side} predicted {abs(d) * 100:.1f} pts better" + (f"; better {reason}" if reason else "")
                   + (f"; other deck: {bad[0]}" if bad else ""))
        if call == "close":
            summary = f"within {abs(d) * 100:.1f} pts: " + summary
        return {"call": call, "p_a": round(p_a, 3), "summary": summary, "a": ja, "b": jb}


def build_ref(judge: Judge | None = None, min_skill: float = 0.60, log=print) -> dict:
    """Feature distributions (sorted) per archetype class over 17Lands runs of 60%+ drafters."""
    from cubebot.decks import read_jsonl

    judge = judge or Judge()
    runs = []
    for r in read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl"):
        try:
            if float(r.get("skill") or 0) >= min_skill:
                runs.append(r)
        except ValueError:
            continue
    feats = [f for fs in ATTRS.values() for f in fs] + EXTRA_FEATS
    drops: dict[str, list] = {}
    by_cls: dict[str, dict[str, list]] = {}
    for i, r in enumerate(runs):
        x = judge.raw(r["maindeck"])
        if r.get("run_wins", 0) >= 6:
            drops.setdefault(x["cls"], []).append([x["p1"], x["p2"], x["p3"]])
        for key in (x["cls"], "all"):
            d = by_cls.setdefault(key, {f: [] for f in feats})
            for f in feats:
                d[f].append(round(float(x[f]), 4))
        if i % 500 == 0:
            log(f"  judge reference: {i}/{len(runs)} decks")
    ref = {k: {f: sorted(v) for f, v in d.items()} for k, d in by_cls.items()}
    # proactive drop counts of winning (6+ win) decks per class, for the curve-gap flags
    ref["_drop_targets"] = {c: dict(zip(("p1", "p2", "p3"), np.median(np.asarray(v), axis=0).tolist()))
                            for c, v in drops.items() if len(v) >= 30}
    ref["_meta"] = {"decks": len(runs), "min_skill": min_skill,
                    "per_class": {k: len(next(iter(d.values()))) for k, d in by_cls.items()}}
    REF_PATH.write_text(json.dumps(ref), encoding="utf-8")
    judge.ref = ref
    return ref


def judge_batch(batch: dict, truth: dict, judge: Judge | None = None) -> dict:
    """Add a ``judge`` block to every item of a labeling batch in place (ids and order unchanged).
    Decks come from the truth file's run keys (17Lands finished runs)."""
    from cubebot.decks import read_jsonl

    judge = judge or Judge()
    runs = {r["key"]: r for r in read_jsonl(config.DERIVED_DIR / "runs_17lands.jsonl")}
    for it in batch["items"]:
        t = truth["items"][it["id"]]
        a, b = runs[t["a"]["key"]], runs[t["b"]["key"]]
        it["judge"] = judge.judge_pair(a["maindeck"], b["maindeck"], a.get("sideboard"), b.get("sideboard"))
    return batch
