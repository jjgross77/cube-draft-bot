"""Cards whose value depends on the rest of the deck (Jonathan's batch_006 notes), generalizing cohesion.CHEATS.

Each rule: which cards it covers (names, or an oracle-text pattern), what counts as support, and how many
support cards the deck needs. ``unsupported(deck, facts)`` lists the deck's cards whose support is missing;
the builder treats them as bench-level cards and the judge flags them (needs_support). Cheat enablers keep
their own logic (cohesion.CHEATS, builder._fix_cheats).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

FETCH_RE = re.compile(r"sacrifice [^:.]*: search your library for an? [^.]*(?:land|plains|island|swamp|mountain|forest)", re.I)
DRAW7_RE = re.compile(r"draws? seven cards|discards? (?:their|your|his or her) hand,? then draws?|"
                      r"shuffles? (?:their|your) hand and graveyard into (?:their|your) library|each player draws seven", re.I)
RITUAL_RE = re.compile(r"^add \{[WUBRG]\}\{[WUBRG]\}(?:\{[WUBRG]\})?\.?$|add \{[WUBRG]\}\{[WUBRG]\}\{[WUBRG]\}", re.I)
LAND_SAC_RE = re.compile(r"sacrifice an? (?:land|forest|plains|island|swamp|mountain)\b", re.I)
CROP_TARGETS = {"Gaea's Cradle", "Tolarian Academy", "Urza's Saga", "Library of Alexandria", "Mishra's Workshop",
                "Dark Depths", "Strip Mine", "Wasteland", "Field of the Dead", "Yavimaya, Cradle of Growth",
                "Cavern of Souls", "Boseiju, Who Endures", "Otawara, Soaring City", "Urza's Tower", "Glacial Chasm",
                "Maze of Ith", "Karakas", "The Tabernacle at Pendrell Vale", "Bazaar of Baghdad", "Ancient Tomb"}


def _is_land(f) -> bool:
    return f is not None and f.is_land


def _artifacts(deck, facts, me):
    return sum(k for n, k in deck.items() if n != me and n in facts and "Artifact" in facts[n].types and not facts[n].is_land)


def _draw7(deck, facts, me):
    return sum(k for n, k in deck.items() if n != me and n in facts and DRAW7_RE.search(facts[n].text or ""))


def _land_engine(deck, facts, me):
    """Fetch lands, land sacrifice outlets and utility lands (what Titania / Crop Rotation turn into value)."""
    from cubebot import deckfeatures as dfx

    n_ = 0
    for n, k in deck.items():
        f = facts.get(n)
        if n == me or f is None:
            continue
        t = f.text or ""
        if f.is_land and (FETCH_RE.search(t) or dfx.land_utility(f, "WUBRG") and not f.produces):
            n_ += k
        elif not f.is_land and LAND_SAC_RE.search(t):
            n_ += k
    return n_


def _crop_targets(deck, facts, me):
    return sum(k for n, k in deck.items() if n in CROP_TARGETS)


def _cheap_spells(deck, facts, me, max_cmc=1):
    """Spells costing <= max_cmc (Moxen, cantrips, rituals): fuel for storm / Yawgmoth's Will."""
    return sum(k for n, k in deck.items() if n != me and n in facts and not facts[n].is_land
               and (facts[n].cmc <= max_cmc or RITUAL_RE.search(facts[n].text or "")))


def _green_creatures(deck, facts, me):
    return sum(k for n, k in deck.items() if n != me and n in facts and "Creature" in facts[n].types and "G" in facts[n].pips)


def _cheap_instants_sorceries(deck, facts, me, power=None):
    out = 0
    for n, k in deck.items():
        f = facts.get(n)
        if n == me or f is None or f.cmc > 3 or not ({"Instant", "Sorcery"} & set(f.types)):
            continue
        if power is None or power(n) >= 0.555:
            out += k
    return out


def _instants_sorceries(deck, facts, me):
    return sum(k for n, k in deck.items() if n != me and n in facts and {"Instant", "Sorcery"} & set(facts[n].types))


def _fetches(deck, facts, me):
    return sum(k for n, k in deck.items() if n in facts and facts[n].is_land and FETCH_RE.search(facts[n].text or ""))


@dataclass(frozen=True)
class Rule:
    id: str
    support: Callable           # (deck, facts, me) -> count
    need: int
    names: frozenset = frozenset()
    text: re.Pattern | None = None
    what: str = ""

    noncreature_text: bool = False   # the text pattern only covers noncreatures (a Leovold is a fine body anyway)

    def covers(self, f) -> bool:
        if f.name in self.names:
            return True
        if self.text is None or (self.noncreature_text and "Creature" in f.types):
            return False
        return bool(self.text.search(f.text or ""))


RULES = (
    Rule("artifacts", _artifacts, 6, frozenset({"Karn, the Great Creator", "Tezzeret, Agent of Bolas", "Urza, Lord High Artificer",
                                                "Padeem, Consul of Innovation", "Saheeli, Sublime Artificer"}),
         re.compile(r"for each artifact you control|number of artifacts you control|affinity for artifacts|\bmetalcraft\b", re.I),
         "artifacts"),
    Rule("draw7", _draw7, 1, frozenset({"Narset, Parter of Veils", "Notion Thief"}),
         re.compile(r"can't draw more than one card each turn", re.I), "draw-sevens or wheels", noncreature_text=True),
    Rule("land_engine", _land_engine, 3, frozenset({"Titania, Protector of Argoth", "Titania, Voice of Gaea", "Ramunap Excavator"}),
         re.compile(r"whenever (?:a|one or more) lands? (?:card )?(?:you control )?(?:is|are) put into (?:a|your) graveyard from the battlefield", re.I),
         "fetches, land sacrifice or utility lands"),
    Rule("crop_targets", _crop_targets, 1, frozenset({"Crop Rotation"}), None, "a land worth fetching (Cradle, Academy, Saga...)"),
    Rule("storm", lambda d, f, m: _cheap_spells(d, f, m, 1), 8, frozenset({"Brain Freeze", "Tendrils of Agony", "Grapeshot", "Empty the Warrens"}),
         re.compile(r"^storm\b|\bstorm \(", re.I | re.M), "cheap spells and rituals"),
    Rule("green_creatures", _green_creatures, 3, frozenset({"Green Sun's Zenith"}), None, "green creatures to find"),
    Rule("flashback_targets", None, 4, frozenset({"Snapcaster Mage"}), None, "strong cheap instants and sorceries"),
    Rule("graveyard_spells", lambda d, f, m: _cheap_spells(d, f, m, 1), 7, frozenset({"Yawgmoth's Will"}), None,
         "rituals and cheap spells to replay"),
    Rule("fetches", _fetches, 3, frozenset({"Deathrite Shaman"}), None, "fetch lands"),
    Rule("spells_deck", _instants_sorceries, 10, frozenset({"Memory Deluge"}), None, "a deck of instants and sorceries"),
)


def rule_for(f) -> Rule | None:
    if f is None or f.is_land:
        return None
    return next((r for r in RULES if r.covers(f)), None)


def support_count(rule: Rule, deck: dict[str, int], facts, me: str, power=None) -> int:
    if rule.id == "flashback_targets":
        return _cheap_instants_sorceries(deck, facts, me, power)
    return rule.support(deck, facts, me)


def unsupported(deck: dict[str, int], facts, power=None) -> list[str]:
    """Cards in the deck whose support is missing. ``deck`` may include lands (fetches, utility lands count)."""
    out = []
    for n in deck:
        r = rule_for(facts.get(n))
        if r is not None and support_count(r, deck, facts, n, power) < r.need:
            out.append(n)
    return out


def describe(name: str, facts) -> str:
    r = rule_for(facts.get(name))
    return f"{name} without {r.what}" if r else name
