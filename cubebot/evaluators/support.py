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


# ---------------------------------------------------------------- batch_007 rules (Jonathan's notes)

STORM_RE = re.compile(r"^storm\b|\bstorm \(", re.I | re.M)
# Support has to lead to a win, not just make the card function (Jonathan, batch_007: "LED only works with Echo of
# Eons, which isn't a game-winning play in that deck"). A *win route* for a burst of mana or a fresh hand:
# - storm finishers (Tendrils, Brain Freeze, Grapeshot, Empty the Warrens, any storm card);
# - storm engines (Yawgmoth's Will, Past in Flames, Underworld Breach, Doomsday...) only next to a storm finisher;
# - Doomsday / Thassa's Oracle lines when both halves are in the deck;
# - for refills (Echo of Eons, Timetwister, Memory Jar) also draw punishers (Narset, Notion Thief...) combined with a
#   damage payoff (Megrim, Psychosis Crawler, Orcish Bowmasters...).
STORM_FINISHERS = frozenset({"Tendrils of Agony", "Brain Freeze", "Grapeshot", "Empty the Warrens", "Mind's Desire",
                             "Aetherflux Reservoir"})
STORM_ENGINES = frozenset({"Yawgmoth's Will", "Past in Flames", "Underworld Breach", "Doomsday", "Bolas's Citadel",
                           "Sevinne's Reclamation"})
ORACLE_WINS = frozenset({"Thassa's Oracle", "Laboratory Maniac", "Jace, Wielder of Mysteries"})
ORACLE_ENABLERS = frozenset({"Doomsday", "Tainted Pact", "Demonic Consultation"})
DRAW_PUNISHERS = frozenset({"Narset, Parter of Veils", "Notion Thief", "Hullbreacher", "Orcish Bowmasters"})
DAMAGE_PAYOFFS = frozenset({"Megrim", "Psychosis Crawler", "Waste Not", "Orcish Bowmasters", "Sheoldred, the One",
                            "Underworld Dreams"})
# Lion's Eye Diamond is a storm card: it can't discard a reanimation target (the discard is part of the cost, with an
# empty hand), so only win routes without the refill line count. Edit LED_NEED / the sets above to adjust.
LED_NEED = 1


def _win_routes(deck, facts, me, refill: bool) -> int:
    present = [n for n in deck if n != me and n in facts and not facts[n].is_land]
    finishers = [n for n in present if n in STORM_FINISHERS or STORM_RE.search(facts[n].text or "")]
    out = len(finishers)
    if finishers:
        out += sum(1 for n in present if n in STORM_ENGINES)
    if any(n in ORACLE_WINS for n in present) and any(n in ORACLE_ENABLERS for n in present):
        out += 1
    if refill and any(n in DRAW_PUNISHERS for n in present) and any(n in DAMAGE_PAYOFFS for n in present):
        out += 1
    return out


def _led_payoffs(deck, facts, me):
    """Full support: a storm finisher (engines with one), Underworld Breach (Breach + LED loops), an Oracle line."""
    breach = sum(1 for n in deck if n != me and n == "Underworld Breach")
    finisher = any(n != me and n in facts and (n in STORM_FINISHERS or STORM_RE.search(facts[n].text or "")) for n in deck)
    return _win_routes(deck, facts, me, refill=False) + (breach if not finisher else 0)


def _led_partial(deck, facts, me):
    """Draw-sevens alone: LED is a weaker Black Lotus before a wheel, a marginal playable rather than a blank.
    (Discard decks and Upheaval are left to the set model: few, simple hand rules for clear-cut cases.)"""
    return _draw7(deck, facts, me)


def _draw7_payoffs(deck, facts, me):
    return _win_routes(deck, facts, me, refill=True)



# Worth a card-disadvantage tutor (Vampiric Tutor, Imperial Seal...): combo pieces and cheat enablers
# ("I wouldn't run vampiric tutor without any powerful combos to find").
TUTOR_TARGETS = frozenset({"Time Walk", "Ancestral Recall", "Timetwister", "Yawgmoth's Will", "Doomsday", "Necropotence",
                           "Recurring Nightmare", "Survival of the Fittest", "Upheaval", "Armageddon", "Balance",
                           "Underworld Breach", "Thassa's Oracle", "Tainted Pact", "Demonic Consultation", "Mind Twist",
                           "Splinter Twin", "Kiki-Jiki, Mirror Breaker", "Dark Depths", "Painter's Servant",
                           "Grindstone", "Channel", "Reanimate", "Entomb", "Buried Alive", "Animate Dead", "Necromancy",
                           "Exhume", "Tinker", "Natural Order", "Show and Tell", "Sneak Attack", "Oath of Druids",
                           "Flash", "Brain Freeze", "Tendrils of Agony", "Grapeshot", "Bolas's Citadel",
                           "Sevinne's Reclamation", "Past in Flames", "Mind's Desire"})
# Spellseeker finds an instant or sorcery with mana value 2 or less
SPELLSEEKER_TARGETS = frozenset({"Time Walk", "Ancestral Recall", "Demonic Tutor", "Vampiric Tutor", "Imperial Seal",
                                 "Entomb", "Reanimate", "Buried Alive", "Channel", "Flash", "Doomsday", "Exhume",
                                 "Tainted Pact", "Demonic Consultation", "Brainstorm", "Mystical Tutor", "Balance",
                                 "Mind Twist", "Daze", "Lightning Bolt", "Swords to Plowshares", "Hymn to Tourach",
                                 "Personal Tutor", "Stock Up"})


def _tutor_targets(deck, facts, me):
    from cubebot.evaluators.cohesion import CHEATS

    return sum(k for n, k in deck.items() if n != me and (n in TUTOR_TARGETS or n in CHEATS))


def _spellseeker_targets(deck, facts, me):
    return sum(k for n, k in deck.items() if n != me and n in SPELLSEEKER_TARGETS and n in facts and facts[n].cmc <= 2)


ORACLE_SUPPORT = frozenset({"Doomsday", "Tainted Pact", "Demonic Consultation", "Paradigm Shift", "Hermit Druid",
                            "Jace, Wielder of Mysteries", "Laboratory Maniac", "Lim-Dûl's Vault"})


def _named(names):
    return lambda deck, facts, me: sum(k for n, k in deck.items() if n != me and n in names)


EQUIP_RE = re.compile(r"\bequip(?:ped)?\b|\bequip \{", re.I)
_OWN_BODY_RE = re.compile(r"living weapon|for mirrodin!|reconfigure", re.I)


def _is_equipment(f) -> bool:
    return f is not None and not f.is_land and "Artifact" in f.types and "Creature" not in f.types and bool(EQUIP_RE.search(f.text or ""))


# Stoneforge Mystic's targets: equipment that wins games on its own, not a Cori-Steel Cutter
# ("Stoneforge mystic is bad with just cori-steel cutter to fetch").
GOOD_EQUIPMENT = frozenset({"Batterskull", "Umezawa's Jitte", "Kaldra Compleat", "Skullclamp", "Embercleave",
                            "Grafted Wargear", "Sword of Fire and Ice", "Sword of Feast and Famine", "Sword of Body and Mind",
                            "Sword of Light and Shadow", "Sword of War and Peace", "Sword of Truth and Justice",
                            "Sword of Sinew and Steel", "Sword of Hearth and Home", "Sword of the Meek", "Sword of Forge and Frontier",
                            "Lavaspur Boots", "Shadowspear", "Nettlecyst", "Cranial Plating", "Bonesplitter", "Lion Sash"})


def _good_equipment(deck, facts, me):
    return sum(k for n, k in deck.items() if n != me and n in GOOD_EQUIPMENT and _is_equipment(facts.get(n)))


def _creatures(deck, facts, me):
    return sum(k for n, k in deck.items() if n != me and n in facts and "Creature" in facts[n].types and not facts[n].is_land)


_GRAVE_RE = re.compile(r"\b(?:dredge|flashback|escape|unearth|delve|surveil|mill)\b|from your graveyard|discard", re.I)


def _creatures_or_graveyard(deck, facts, me):
    """Barrowgoyf / Unlicensed Hearse: creatures, or graveyard-filling spells counted as half a creature each."""
    grave = sum(k for n, k in deck.items() if n != me and n in facts and not facts[n].is_land
                and "Creature" not in facts[n].types and _GRAVE_RE.search(facts[n].text or ""))
    return _creatures(deck, facts, me) + grave // 2


def _depths(deck, facts, me):
    return sum(k for n, k in deck.items() if n == "Dark Depths")


def _cheats_for(deck, facts, me):
    """Non-graveyard cheats that put this card into play (Emrakul: Sneak Attack, Show and Tell, Channel...)."""
    from cubebot.evaluators.cohesion import CHEATS, is_cheat_target

    f = facts.get(me)
    return sum(k for n, k in deck.items() if n in CHEATS and CHEATS[n] != "grave" and is_cheat_target(CHEATS[n], f))


def _acceleration(deck, facts, me):
    """Cheap mana (rocks and dorks at mana value <= 2, rituals): Upheaval needs to replay its lands' worth."""
    from cubebot import deckfeatures as dfx

    return sum(k for n, k in deck.items() if n != me and n in facts and not facts[n].is_land
               and ((facts[n].produces or dfx.mana_sources(facts[n], "WUBRG")) and facts[n].cmc <= 2
                    or RITUAL_RE.search(facts[n].text or "")))


LAND_PAYOFF_RE = re.compile(r"\blandfall\b|whenever a land (?:you control )?enters|play lands from your graveyard|"
                            r"return (?:target|a|up to \w+) lands? cards? from your graveyard", re.I)
LAND_PAYOFFS = frozenset({"Crucible of Worlds", "Ramunap Excavator", "Life from the Loam", "Titania, Protector of Argoth",
                          "Titania, Voice of Gaea", "Armageddon", "Ravages of War", "Exploration", "Azusa, Lost but Seeking"})


def _land_payoffs(deck, facts, me):
    return sum(k for n, k in deck.items() if n != me and n in facts and not facts[n].is_land
               and (n in LAND_PAYOFFS or LAND_PAYOFF_RE.search(facts[n].text or "")))


SAC_RE = re.compile(r"\bfood\b|whenever (?:a|another) (?:nontoken )?creature (?:you control )?dies|"
                    r"when [^.]* dies, (?:return|create|draw)|sacrifice (?:a|another) (?:creature|artifact)|"
                    r"return [^.]* from your graveyard to the battlefield", re.I)


def _sacrifice_synergy(deck, facts, me):
    return sum(k for n, k in deck.items() if n != me and n in facts and not facts[n].is_land and SAC_RE.search(facts[n].text or ""))


@dataclass(frozen=True)
class Rule:
    id: str
    support: Callable           # (deck, facts, me) -> count
    need: int
    names: frozenset = frozenset()
    text: re.Pattern | None = None
    what: str = ""

    noncreature_text: bool = False   # the text pattern only covers noncreatures (a Leovold is a fine body anyway)
    partial: Callable | None = None  # (deck, facts, me) -> count: support that makes the card a marginal playable

    def covers(self, f) -> bool:
        if f.name in self.names:
            return True
        if self.text is None or (self.noncreature_text and "Creature" in f.types):
            return False
        return bool(self.text.search(f.text or ""))


RULES = (
    Rule("artifacts", _artifacts, 6, frozenset({"Karn, the Great Creator", "Tezzeret, Agent of Bolas", "Urza, Lord High Artificer",
                                                "Padeem, Consul of Innovation", "Saheeli, Sublime Artificer", "Kappa Cannoneer"}),
         re.compile(r"for each artifact you control|number of artifacts you control|affinity for artifacts|\bmetalcraft\b|^improvise\b",
                    re.I | re.M),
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
    # batch_007 (Jonathan's notes)
    Rule("cheat_only", _cheats_for, 1, frozenset(),
         re.compile(r"(?:is|would be) put into a graveyard from anywhere,? [^.]*shuffle", re.I),
         "a cheat that puts it into play (Sneak Attack, Show and Tell, Channel...)"),
    Rule("led", _led_payoffs, LED_NEED, frozenset({"Lion's Eye Diamond"}), None,
         "a storm finisher or Underworld Breach to win with the mana", partial=_led_partial),
    Rule("draw7_payoffs", _draw7_payoffs, 1, frozenset({"Echo of Eons", "Timetwister", "Memory Jar"}),
         None, "a way to win off the refill (storm finisher, Narset plus damage...)"),
    Rule("tutor_targets", _tutor_targets, 2, frozenset({"Vampiric Tutor", "Imperial Seal", "Mystical Tutor",
                                                        "Enlightened Tutor", "Worldly Tutor"}),
         None, "combo pieces worth tutoring for"),
    Rule("spellseeker", _spellseeker_targets, 1, frozenset({"Spellseeker"}), None, "a high-value cheap instant or sorcery"),
    Rule("oracle", _named(ORACLE_SUPPORT), 1, frozenset({"Thassa's Oracle"}), None, "Doomsday, Tainted Pact or Consultation"),
    Rule("equipment", _good_equipment, 1, frozenset({"Stoneforge Mystic"}), None, "good equipment"),
    Rule("depths", _depths, 1, frozenset({"Vampire Hexmage"}), None, "Dark Depths"),
    Rule("creatures_or_graveyard", _creatures_or_graveyard, 12, frozenset({"Barrowgoyf", "Unlicensed Hearse"}), None,
         "enough creatures or a graveyard plan"),
    Rule("creatures", _creatures, 12, frozenset({"Umezawa's Jitte", "Skullclamp"}), None, "enough creatures"),
    Rule("acceleration", _acceleration, 4, frozenset({"Upheaval"}), None, "mana acceleration"),
    Rule("land_payoffs", _land_payoffs, 2, frozenset({"Zuran Orb"}), None, "land recursion or landfall"),
    Rule("sacrifice", _sacrifice_synergy, 3, frozenset({"Witch's Oven"}), None, "sacrifice or death-trigger synergy"),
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
        if r is not None and support_count(r, deck, facts, n, power) < r.need and not (
                r.partial is not None and r.partial(deck, facts, n) >= 1):
            out.append(n)
    return out


def partially_supported(deck: dict[str, int], facts, power=None) -> list[str]:
    """Cards short of full support that have their rule's partial support (LED with draw-sevens but no storm finisher):
    marginal playables, which the builder values at PARTIAL_COST less instead of benching them."""
    out = []
    for n in deck:
        r = rule_for(facts.get(n))
        if r is not None and r.partial is not None and support_count(r, deck, facts, n, power) < r.need                 and r.partial(deck, facts, n) >= 1:
            out.append(n)
    return out


def describe(name: str, facts) -> str:
    r = rule_for(facts.get(name))
    return f"{name} without {r.what}" if r else name


def needs_help(name: str, deck: dict[str, int], facts, power=None) -> bool:
    """Whether ``name`` has a support rule that ``deck`` (which may include it and lands) doesn't meet."""
    r = rule_for(facts.get(name))
    return r is not None and support_count(r, deck, facts, name, power) < r.need
