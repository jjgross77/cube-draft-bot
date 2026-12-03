"""Coaching notes for the deck review: plain-language lessons for players learning cube deckbuilding.

Each lesson names the cards involved, explains why it matters, and says what to try. The checks are the
same rules the bots' deckbuilder follows (Jonathan's deckbuilding notes: evaluators.builder, cohesion,
support), so the review teaches what the bots do. Everything here needs only card facts, so it also runs
in the browser (Pyodide); a check whose module or data is missing is skipped.

Jonathan's principle, shown with the lessons: a coherent gameplan comes first, then reliable execution of it.
Mana and curve only reduce variance. Every card should defend, disrupt the opponent, or advance your plan.
"""

from __future__ import annotations

from cubebot import deckfeatures as dfx

PRINCIPLE = ("A deck needs a coherent gameplan first, then a reliable way to execute it. Mana and curve only reduce "
             "variance. Every card should do one of three jobs: defend you, disrupt the opponent, or advance your plan.")

BASICS = set(dfx.BASIC_COLOR)
# Mana-note thresholds, calibrated on 17Lands decks of 60%+ drafters (400 with 6-7 wins vs 400 with 0-1): being
# below the Karsten source counts doesn't separate them at all (a color 4+ sources short: 51% of winners, 50% of
# losers), so the sources note goes by the castability shortfall instead (> 0.10: 20% of winners vs 26% of
# losers; > 0.20: 2%). Stretched early cards don't separate them either (any: 75% vs 75%), so that note is low
# severity and needs two or more cards.
SHORTFALL_NOTE = 0.10
SHORTFALL_SEVERE = 0.20
STRETCHED_MIN = 2
DISRUPTION_LANDS = ("Strip Mine", "Wasteland")


def _lesson(key: str, severity: str, title: str, cards: list[str], why: str, fix: str) -> dict:
    return {"key": key, "severity": severity, "title": title, "cards": cards, "why": why, "try": fix}


def _spells(deck: dict[str, int], facts) -> list:
    return [facts[n] for n, k in deck.items() for _ in range(k)
            if n not in BASICS and n in facts and not facts[n].is_land]


# Pure reanimation spells (fallback when theme_checks isn't available, as in the browser).
REANIMATION = frozenset({"Reanimate", "Animate Dead", "Necromancy", "Exhume", "Persist", "Unburial Rites",
                         "Dance of the Dead", "Shallow Grave", "Goryo's Vengeance", "Life // Death", "Late to Dinner",
                         "Unearth", "Makeshift Mannequin", "Victimize", "Stitch Together"})


def _cheated(main: dict[str, int], facts) -> set[str]:
    """Cards the deck can put into play without casting them: targets of its cheats (Show and Tell, Natural
    Order, Tinker...) and, with a reanimation spell, its big creatures."""
    try:
        from cubebot.evaluators.cohesion import CHEATS, is_cheat_target
    except Exception:  # noqa: BLE001
        return set()
    kinds = {CHEATS[n] for n in main if n in CHEATS}
    if any(n in REANIMATION for n in main):
        kinds.add("grave")
    out = set()
    for n in main:
        f = facts.get(n)
        if f is not None and not f.is_land and any(is_cheat_target(k, f) for k in kinds):
            out.add(n)
    return out


def lessons(main: dict[str, int], side: dict[str, int], facts, power=None, ctx=None) -> list[dict]:
    """Lessons for a resolved deck (card name -> copies), most important first."""
    out: list[dict] = []
    side = side or {}
    spells = _spells(main, facts)
    mana = dfx.mana_report(main, facts)
    colors = mana.colors
    lands = sum(k for n, k in main.items() if n in BASICS or (n in facts and facts[n].is_land))
    partial = sum(facts[n].land_share * k for n, k in main.items() if n in facts and not facts[n].is_land)

    # 1. cheat enablers with nothing to cheat in
    try:
        from cubebot.evaluators import cohesion

        bad = cohesion.unsupported_cheats(main, facts)
        if bad:
            out.append(_lesson(
                "cheat_no_targets", "high", "Combo pieces with nothing to put into play", bad,
                "Cards like Show and Tell, Tinker, Channel, Entomb and Natural Order are only as good as what they "
                "fetch or cheat in. With no target they are blank cards.",
                "Add the targets (a big creature, an artifact bomb, a reanimation target) or cut the enabler for a "
                "card that works on its own."))
    except Exception:  # noqa: BLE001
        pass

    # 2. cards that need support
    try:
        from cubebot.evaluators import support

        bad = support.unsupported(main, facts, power)
        if bad:
            out.append(_lesson(
                "needs_support", "medium", "Cards missing the cards that make them good", bad,
                "Some cards only shine with help: " + "; ".join(support.describe(n, facts) for n in bad[:4]) +
                ". On their own they underperform a plain good card.",
                "Either add enough support for them or replace them with cards that are strong by themselves."))
    except Exception:  # noqa: BLE001
        pass

    # 3. plan coherence (needs lane data: on the full server)
    if ctx is not None:
        try:
            from cubebot.evaluators import cohesion

            pl = cohesion.plans(main, ctx)
            if pl["top2_share"] < 0.6 and pl["plans"] >= 3:
                out.append(_lesson(
                    "plan", "medium", "Too many plans at once", [],
                    f"Only {pl['top2_share']:.0%} of the deck's synergy cards serve its two main plans. Cards from a "
                    "third or fourth plan rarely find their partners, so they play below their power.",
                    "Decide what the deck is trying to do and cut the cards that don't serve it, even strong ones."))
            if pl.get("incoherent"):
                out.append(_lesson(
                    "half_built", "medium", "A half-built package", [],
                    "Some synergy plans have payoffs without enablers (or the reverse): " + ", ".join(pl["incoherent"][:3]) +
                    ". Half a package is weaker than none.",
                    "Complete the package from the sideboard, or replace it with cards for the main plan."))
        except Exception:  # noqa: BLE001
            pass

    # 4. mana stretched by early double pips and one-drop dorks (three colors or a splash)
    try:
        from cubebot.evaluators.builder import stretched

        if len(colors) >= 3 or mana.splash_colors:
            bad = sorted(set(stretched([n for n in main if n in facts], mana.sources, facts)))
            if len(bad) >= STRETCHED_MIN:
                out.append(_lesson(
                    "stretched", "low", "Early cards your mana can't cast on time", bad,
                    "Cheap cards with two colored pips (or a one-drop mana creature) want many sources of that color. "
                    "In a three-color deck they are often stuck in hand on the turn they matter.",
                    "Prefer single-pip cards in your support colors, or add fixing; keep double-pip cheap cards for "
                    "your main color."))
    except Exception:  # noqa: BLE001
        pass

    # 5. colored sources short of what the spells need. Cards the deck puts into play some other way
    # (reanimation targets, Show and Tell / Natural Order targets) don't need their colors: a reanimator deck
    # with Atraxa isn't short on white.
    cheated = _cheated(main, facts)
    need_mana = dfx.mana_report({n: k for n, k in main.items() if n not in cheated}, facts) if cheated else mana
    short = {c: (mana.sources.get(c, 0.0), need) for c, need in need_mana.needed.items()
             if mana.sources.get(c, 0.0) < need - 1} if need_mana.shortfall > SHORTFALL_NOTE else {}
    if short:
        detail = ", ".join(f"{c}: {have:.0f} of {need:.0f}" for c, (have, need) in short.items())
        # the cards that need the short colors most: most pips of a short color first, then cheapest
        hard = {f.name: (max(f.pips.get(c, 0) for c in short), -f.cmc) for f in spells
                if f.name not in cheated and any(c in short for c in f.pips)}
        needy = sorted(hard, key=lambda n: (-hard[n][0], -hard[n][1], n))
        severe = need_mana.shortfall > SHORTFALL_SEVERE
        out.append(_lesson(
            "sources", "high" if severe else "medium", "Not enough sources of a color", needy[:10],
            f"Your hardest spells want more sources than the deck has ({detail}). Color screw loses more games "
            "than a slightly weaker card ever will.",
            "Add duals or fetches that make that color, rebalance basics, or cut the cards with the heaviest "
            "requirements."))

    # 6. land count against the curve and cheap mana
    try:
        from cubebot.evaluators.builder import land_count

        want = land_count(spells, colors)
        have = lands + partial
        if have >= want + 1.5:
            out.append(_lesson(
                "too_many_lands", "medium", f"Probably one land too many ({lands} lands for a {want}-land deck)", [],
                "A low curve or fast mana (Moxen, Sol Ring, cheap dorks) means you need fewer lands. In 17Lands "
                "Powered Cube data, 17 lands win less often than 16, and aggressive decks with fast mana play 15-16.",
                "Cut a land for a spell. Spell//land cards and landcyclers count as part of a land."))
        elif have <= want - 1.5:
            out.append(_lesson(
                "too_few_lands", "medium", f"Probably short on lands ({lands} lands for a {want}-land deck)", [],
                "A top-heavy curve with little cheap mana needs more lands to cast its spells on time.",
                "Add a land, or lower the curve."))
    except Exception:  # noqa: BLE001
        pass

    # 7. too many 4+ drops
    try:
        top = sum(sum(v for s, v in dfx.slot_weights(f).items() if s >= 4) for f in spells if not f.mdfc_land)
        if top >= 8.5:
            heavy = sorted({f.name for f in spells if max(dfx.slot_weights(f), key=dfx.slot_weights(f).get) >= 4})
            out.append(_lesson(
                "top_heavy", "medium", f"Top-heavy curve ({top:.0f} cards at 4+ mana)", heavy[:10],
                "Winning cube decks rarely run more than 6-7 cards at four mana or more (aggro even fewer). "
                "Too many expensive cards means slow, clunky draws.",
                "Keep your best expensive cards and replace the rest with cheaper interaction or threats."))
    except Exception:  # noqa: BLE001
        pass

    # 8. off-color lands that only have a downside
    off = []
    for n in main:
        f = facts.get(n)
        if f is None or not f.is_land or n in BASICS:
            continue
        src = dfx.mana_sources(f, colors)
        if not any(c in colors for c in src) and not dfx.land_utility(f, colors) and f.produces:
            off.append(n)
    if off:
        out.append(_lesson(
            "off_color_lands", "low", "Lands that don't make your colors", off,
            "A dual that makes none of your colors is a worse basic: it may enter tapped or cost life and adds "
            "nothing.",
            "Play a basic or a utility land (Wasteland, Library of Alexandria, Urza's Saga) instead."))

    # 9. disruption lands left in the sideboard
    left = [n for n in DISRUPTION_LANDS if n in side and n not in main]
    if left:
        out.append(_lesson(
            "disruption_land", "low", f"{' and '.join(left)} in the sideboard", left,
            "Strip Mine and Wasteland are real disruption that cost you almost nothing: they can take a basic's slot, "
            "or even a weak spell's, and punish greedy mana bases and utility lands.",
            "Play it over your weakest basic, or over your weakest spell if the colors are tight."))

    order = {"high": 0, "medium": 1, "low": 2}
    out.sort(key=lambda x: order[x["severity"]])
    return out
