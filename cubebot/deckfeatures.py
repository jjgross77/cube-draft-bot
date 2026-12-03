"""Functional deck features: interaction, finishers, mana sources and castability.

All per-card judgments are rule-based on Scryfall data (oracle text, type line,
mana cost, power, produced mana) plus Tagger tags, with a few named overrides
for combo kills. They're deliberately simple so the deckbuilder can use the
same functions as a requirement check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

COLORS = "WUBRG"
BASIC_COLOR = {"Plains": "W", "Island": "U", "Swamp": "B", "Mountain": "R", "Forest": "G"}
LAND_TYPE_COLOR = {"plains": "W", "island": "U", "swamp": "B", "mountain": "R", "forest": "G"}

INTERACTION_TAGS = {"removal", "counterspell", "hand-disruption", "board-wipe", "discard"}
_INTERACTION_RE = re.compile(
    r"counter target|destroy target|destroy all|destroy each|exile target (?:creature|permanent|nonland|artifact|enchantment|planeswalker|spell)"
    r"|exile all|deals? (?:\d+|x|that much) damage to (?:any target|target creature|each creature|target player or planeswalker)"
    r"|target (?:player|opponent) (?:discards|reveals their hand)|each opponent discards|target creature gets -\d+/-\d+"
    r"|return target (?:creature|nonland permanent|permanent) to its owner's hand|sacrifices? (?:a|three) creatures?"
    r"|costs? \{\d\} more|can't cast|can't be cast",
    re.I,
)
# Wins on its own once enabled (combo kills / overwhelming effects), even without big stats.
COMBO_KILLS = {
    "Tendrils of Agony", "Brain Freeze", "Thassa's Oracle", "Jace, Wielder of Mysteries", "Grapeshot",
    "Craterhoof Behemoth", "Elemental Eruption", "Grindstone", "Thopter Foundry", "Time Walk", "Time Warp",
    "Witherbloom Apprentice", "Kiki-Jiki, Mirror Breaker", "Splinter Twin", "Painter's Servant",
}
_EVASION = ("flying", "menace", "trample", "can't be blocked", "shadow", "fear", "intimidate", "protection from")


# A spell // land card (e.g. Witch Enchanter // Witch-Blessed Meadow) counts as this much of a land in
# land counts and mana sources; it is left out of the curve's spell count.
MDFC_LAND_SHARE = 0.6
# Landcyclers (Swampcycling, basic landcycling): often cycled for a land early, so part of a land slot
# (Jonathan, batch_006: Troll of Khazad-dum "usually plays as a land").
LANDCYCLE_SHARE = 0.4
_LANDCYCLE = re.compile(r"\b(?:basic )?(?:land|plains|island|swamp|mountain|forest|desert)cycling\b", re.I)


def is_landcycler(c) -> bool:
    return not c.is_land and bool(_LANDCYCLE.search(c.text or ""))


@dataclass
class CardFacts:
    name: str
    types: list[str]
    cmc: float
    pips: dict[str, float] = field(default_factory=dict)   # colored mana symbols in the cost
    power: float | None = None
    text: str = ""
    tags: list[str] = field(default_factory=list)
    produces: str = ""          # colors of mana it can produce (W/U/B/R/G)
    fetches: str = ""           # colors a fetch/tutor land can find
    mdfc_land: bool = False     # spell // land (modal double-faced): a spell that can be played as a land
    cost: str = ""              # front-face mana cost, e.g. "{1}{B/R}{B/R}" (hybrid is resolved per deck)
    # other ways to cast it at a different curve slot (adventure, split half, spell back face, warp, evoke, ...);
    # a tuple so facts pickled before this field existed still read it (class attribute)
    alt_costs: tuple = ()

    @property
    def is_land(self) -> bool:
        return "Land" in self.types and "Creature" not in self.types

    @property
    def land_share(self) -> float:
        """How much of a land slot this card fills: 1 for lands, MDFC_LAND_SHARE for spell // land cards,
        LANDCYCLE_SHARE for landcyclers (Troll of Khazad-dum usually plays as a land)."""
        if self.is_land:
            return 1.0
        if self.mdfc_land:
            return MDFC_LAND_SHARE
        return LANDCYCLE_SHARE if is_landcycler(self) else 0.0


def parse_pips(mana_cost: str) -> dict[str, float]:
    """{W}{W}{2} -> {"W": 2}; hybrid {W/U} counts half to each; phyrexian {G/P} counts 0.5."""
    out: dict[str, float] = {}
    for sym in re.findall(r"\{([^}]+)\}", mana_cost or ""):
        parts = sym.split("/")
        colored = [p for p in parts if p in COLORS]
        if not colored:
            continue
        w = 1.0 / len(parts) if len(parts) > 1 else 1.0
        for c in colored:
            out[c] = out.get(c, 0.0) + w
    return out


def firm_pips(mana_cost: str) -> dict[str, float]:
    """Only the single-color symbols: the colors a card can't be cast without."""
    out: dict[str, float] = {}
    for sym in re.findall(r"\{([^}]+)\}", mana_cost or ""):
        if sym in COLORS:
            out[sym] = out.get(sym, 0.0) + 1.0
    return out


def resolve_pips(f: CardFacts, firm: dict[str, int]) -> dict[str, float]:
    """A card's pips in a deck whose firm colors are ``firm`` (color -> cards needing it).

    Hybrid {B/R} is paid with whichever half the deck already plays, so Carnage Interpreter adds no
    black to a red deck. Phyrexian {G/P} can be paid with life, so it only counts in a deck already
    playing that color. With no cost on record (old caches) the plain pips are used.
    """
    if not f.cost:
        return f.pips
    out: dict[str, float] = {}
    for sym in re.findall(r"\{([^}]+)\}", f.cost):
        parts = sym.split("/")
        colored = [p for p in parts if p in COLORS]
        if not colored:
            continue
        if len(parts) == 1:
            add = {colored[0]: 1.0}
        elif "P" in parts:
            add = {c: 0.5 for c in colored if c in firm}
        elif len(colored) == len(parts):  # {B/R}
            have = [c for c in colored if c in firm]
            add = {max(have, key=lambda c: firm[c]): 1.0} if have else {c: 1.0 / len(colored) for c in colored}
        else:  # {2/W}
            add = {c: 1.0 / len(parts) for c in colored}
        for c, v in add.items():
            out[c] = out.get(c, 0.0) + v
    return out


def fetch_colors(text: str) -> str:
    """Colors a land can fetch: 'search your library for a Plains or Island card' -> 'WU'."""
    t = text.lower()
    if "search your library for" not in t:
        return ""
    found = {c for name, c in LAND_TYPE_COLOR.items() if re.search(rf"\b{name}\b", t)}
    if "basic land" in t and not found:
        found = set(COLORS)  # Evolving Wilds / Terramorphic: any basic in the deck
    return "".join(c for c in COLORS if c in found)


def from_scryfall(name: str, card: dict, tags: list[str] | None = None) -> CardFacts:
    faces = card.get("card_faces") or [card]
    front = faces[0]
    type_line = front.get("type_line") or card.get("type_line", "")
    text = " // ".join(f.get("oracle_text", "") for f in faces)
    power = front.get("power") if front.get("power") is not None else card.get("power")
    try:
        power = float(power) if power is not None else None
    except ValueError:  # '*' or 'X'
        power = None
    produced = "".join(c for c in COLORS if c in (card.get("produced_mana") or []))
    return CardFacts(
        name=name,
        types=[t for t in ("Creature", "Planeswalker", "Instant", "Sorcery", "Artifact", "Enchantment", "Land", "Battle")
               if t in type_line],
        cmc=float(card.get("cmc") or 0),
        pips=parse_pips(front.get("mana_cost") or card.get("mana_cost") or ""),
        cost=front.get("mana_cost") or card.get("mana_cost") or "",
        power=power,
        text=text,
        tags=list(tags or []),
        produces=produced,
        fetches=fetch_colors(text) if "Land" in type_line else "",
        mdfc_land=is_mdfc_land(card),
        alt_costs=alt_costs(card),
    )


@dataclass(frozen=True)
class AltCost:
    """Another way to cast a card, so it fills another curve slot (Bonecrusher Giant's Stomp at 2,
    a warp creature at 3, Fire // Ice at 2 rather than its combined 4)."""
    kind: str        # adventure / split / face / warp / evoke / dash / blitz / prototype / spectacle / emerge / kicker / impending
    cost: str        # mana cost, e.g. "{1}{R}"
    cmc: int
    returns: bool    # the card is still usable afterwards (adventure, warp, dash): it can be cast again at full cost
    proactive: bool  # puts a creature or planeswalker onto the battlefield


_ALT_KEYWORDS = {  # keyword -> (returns, proactive)
    "warp": (True, True), "dash": (True, True), "blitz": (False, True), "prototype": (False, True),
    "spectacle": (False, True), "evoke": (False, False), "emerge": (False, True), "kicker": (False, True),
    "multikicker": (False, True), "bestow": (False, True),
}
_FREE_RE = re.compile(r"rather than pay this spell's mana cost|without paying (?:its|this spell's) mana cost if", re.I)
_ALT_RE = re.compile(r"(?mi)^(Warp|Dash|Blitz|Prototype|Spectacle|Evoke|Emerge|Kicker|Bestow)\s*((?:\{[^}]+\})+)")


def cost_cmc(cost: str) -> int:
    n = 0
    for sym in re.findall(r"\{([^}]+)\}", cost or ""):
        if sym.isdigit():
            n += int(sym)
        elif sym not in ("X", "Y", "Z"):
            n += 1
    return n


def alt_costs(card: dict) -> tuple:
    """Every other cast mode with a different mana value than the printed one, from Scryfall data."""
    faces = card.get("card_faces") or []
    layout = card.get("layout", "")
    front = faces[0] if faces else card
    base = cost_cmc(front.get("mana_cost") or card.get("mana_cost") or "")
    front_types = front.get("type_line") or card.get("type_line") or ""
    if "Land" in front_types.split(" // ")[0]:  # lands have no cast modes (hideaway activations aren't costs)
        return ()
    out: list[AltCost] = []
    if layout == "split" and len(faces) >= 2:  # Fire // Ice: either half on its own (cmc is the combined total)
        for f in faces[1:]:
            c = f.get("mana_cost") or ""
            out.append(AltCost("split", c, cost_cmc(c), False, False))
    elif len(faces) >= 2 and layout in ("adventure", "modal_dfc", "omen", "prepare"):
        for f in faces[1:]:
            tl, c = f.get("type_line") or "", f.get("mana_cost") or ""
            if not c or "Land" in tl:
                continue
            returns = layout != "modal_dfc"  # an adventure/omen leaves the card to cast later
            out.append(AltCost("adventure" if returns else "face", c, cost_cmc(c), returns,
                               "Creature" in tl or "Planeswalker" in tl))
    text = "\n".join(f.get("oracle_text", "") for f in (faces or [card]))
    # free alternative costs (Force of Will, Daze, Snuff Out, Gush, Fury's evoke-free kin): a 0-mana play
    m_free = _FREE_RE.search(text)
    if m_free:
        # "You may pay {1}{B} rather than pay this spell's mana cost" (Baleful Mastery) is a cheaper cost, not free
        sentence = text[: m_free.start()].rsplit(".", 1)[-1].rsplit("\n", 1)[-1]
        paid = "".join(re.findall(r"\{[^}]+\}", sentence))
        out.append(AltCost("alt" if paid else "free", paid, cost_cmc(paid), False, False))
    # evoke by exiling a card (Solitude, Fury, Grief, Subtlety, Endurance): a 0-mana play
    if re.search(r"(?mi)^Evoke\s*[—-]\s*(?!\{)", text):
        out.append(AltCost("evoke", "", 0, False, False))
    # spree (Three Steps Ahead): never cast for the base cost alone
    spree = [cost_cmc(c) for c in re.findall(r"(?m)^\+\s*((?:\{[^}]+\})+)\s*[—-]", text)] if re.search(r"(?m)^Spree\b", text) else []
    if spree:
        spree.sort()
        for k, kind in ((1, "spree1"), (2, "spree2"), (len(spree), "spree_all")):
            m = base + sum(spree[:k])
            if m != base:
                out.append(AltCost(kind, "", m, False, False))
    # impending (Duskmourn Overlords): "Impending 4—{1}{G}{G}", an enchantment now that becomes the creature later
    for c in re.findall(r"(?mi)^Impending\s*\d+\s*[—-]\s*((?:\{[^}]+\})+)", text):
        out.append(AltCost("impending", c, cost_cmc(c), False, True))
    for kw, c in _ALT_RE.findall(text):
        returns, proactive = _ALT_KEYWORDS[kw.lower()]
        m = cost_cmc(c)
        if kw.lower() in ("kicker", "multikicker"):
            m += base  # kicker is paid on top
        proactive = proactive and ("Creature" in front_types or "Planeswalker" in front_types or kw.lower() == "bestow")
        out.append(AltCost(kw.lower(), c, m, returns, proactive))
    seen, res = set(), []
    for a in out:
        if (a.cmc != base or a.kind == "split") and (a.kind, a.cmc) not in seen:
            seen.add((a.kind, a.cmc))
            res.append(a)
    return tuple(res)


# How often each alternative mode is the one played, by kind (an estimate; a card listed in
# CURVE_MODE_OVERRIDES uses its own share). Jonathan: a multi-slot card is not a full card in each slot,
# and most have a usual mode.
ALT_SHARE = {"free": 0.6, "alt": 0.6, "split": 0.5, "adventure": 0.4, "face": 0.4, "warp": 0.4, "dash": 0.3, "evoke": 0.4,
             "blitz": 0.25, "prototype": 0.3, "spectacle": 0.3, "emerge": 0.3, "kicker": 0.3,
             "multikicker": 0.2, "bestow": 0.3,
             "impending": 0.75}  # Jonathan: the Overlords are usually cast for impending
# card name -> share of its alternative mode(s), where the kind default is off (cube play)
CURVE_MODE_OVERRIDES: dict[str, float] = {
    "Valki, God of Lies": 0.1,      # Tibalt at 7 is rarely cast
    "Grief": 0.8,                   # usually evoked
    "Solitude": 0.6, "Fury": 0.5, "Subtlety": 0.5, "Endurance": 0.2,
    "Force of Will": 0.85,          # usually pitched (Jonathan: a 0-drop for curve purposes)
    "Force of Negation": 0.7,
    "Daze": 0.8,
    "Snuff Out": 0.7,
    "Life // Death": 0.8,           # Death (2) is the usual half
    "Burst Lightning": 0.15,        # kicked for 4 now and then
}


# X spells (Jonathan): never cast for X=0; how big X usually is depends on the card. Pest Infestation wants a
# big X, while Walking Ballista or a scaling creature is fine small. Values: X -> share of casts.
X_DEFAULT_SCALING = {1: 0.25, 2: 0.3, 3: 0.25, 4: 0.2}   # one X on a permanent: flexible
X_DEFAULT_SPELL = {1: 0.15, 2: 0.3, 3: 0.3, 4: 0.25}     # one X on an instant/sorcery (Fireball, Mind Spring)
X_DEFAULT_DOUBLE = {2: 0.3, 3: 0.4, 4: 0.3}              # XX costs (Pest Infestation, Hangarback-style excepted)
X_OVERRIDES: dict[str, dict[int, float]] = {
    "Pest Infestation": {2: 0.5, 3: 0.35, 4: 0.15},
    "Prismatic Ending": {1: 0.6, 2: 0.4},                     # X = colors spent
    "Green Sun's Zenith": {1: 0.35, 2: 0.3, 3: 0.2, 4: 0.15},  # usually a dork or a 2-3 drop
    "Finale of Devastation": {1: 0.2, 2: 0.3, 3: 0.3, 4: 0.2},
    "Engineered Explosives": {0: 0.3, 1: 0.3, 2: 0.3, 3: 0.1},
    "Unexpectedly Absent": {0: 0.6, 1: 0.2, 2: 0.2},           # X=0 puts it on top
    "Conflagrate": {1: 0.45, 2: 0.4, 3: 0.15},
    "Marketback Walker": {1: 0.4, 2: 0.4, 3: 0.2},
    "Walking Ballista": {1: 0.3, 2: 0.35, 3: 0.2, 4: 0.15},
    "Hangarback Walker": {1: 0.45, 2: 0.4, 3: 0.15},
    "Stonecoil Serpent": {1: 0.2, 2: 0.35, 3: 0.3, 4: 0.15},
    "Hydroid Krasis": {2: 0.15, 3: 0.3, 4: 0.3, 5: 0.25},   # X=1 draws nothing
    "Mawloc": {0: 0.3, 1: 0.25, 2: 0.25, 3: 0.2},            # X=0 is a real play (Jonathan)
}


def x_weights(f: "CardFacts") -> dict[int, float]:
    """Curve slots of an X spell: printed mana value plus (number of X) * X for its usual values of X."""
    cost = getattr(f, "cost", "") or ""
    nx = cost.count("{X}")
    if not nx or f.is_land:
        return {}
    xs = X_OVERRIDES.get(f.name)
    if xs is None:
        perm = any(t in f.types for t in ("Creature", "Artifact", "Planeswalker", "Enchantment"))
        xs = X_DEFAULT_DOUBLE if nx >= 2 else X_DEFAULT_SCALING if perm else X_DEFAULT_SPELL
    if not xs:
        return {}
    base = cost_cmc(cost)
    out: dict[int, float] = {}
    for x, w in xs.items():
        out[base + nx * x] = out.get(base + nx * x, 0.0) + w
    return out


def slot_weights(f: "CardFacts") -> dict[int, float]:
    """How much of each curve slot a card fills; the weights sum to 1. A card with no other cast mode fills
    its printed mana value; Bonecrusher Giant is mostly a 3-drop and partly a 2-mana play; Fire // Ice is
    half of each 2. Spell // land cards are handled by ``land_share`` and not here."""
    xw = x_weights(f)
    if xw:
        return xw
    alts = [a for a in f.alt_costs]
    if not alts:
        return {int(max(f.cmc, 0)): 1.0}
    if any(a.kind.startswith("spree") for a in alts):  # never just the base cost
        share = {"spree1": 0.75, "spree2": 0.2, "spree_all": 0.05}
        out: dict[int, float] = {}
        for a in alts:
            if a.kind in share:
                out[int(a.cmc)] = out.get(int(a.cmc), 0.0) + share[a.kind]
        tot = sum(out.values())
        return {k: v / tot for k, v in out.items()}
    split = any(a.kind == "split" for a in alts)
    main = cost_cmc(f.cost) if (split and f.cost) else int(f.cmc)
    share = CURVE_MODE_OVERRIDES.get(f.name)
    if share is None:
        share = 1 - 1 / (len(alts) + 1) if split else max(ALT_SHARE.get(a.kind, 0.3) for a in alts)
    out = {main: 1 - share}
    for a in alts:
        out[int(a.cmc)] = out.get(int(a.cmc), 0.0) + share / len(alts)
    return out



def is_mdfc_land(card: dict) -> bool:
    """Spell on the front, land on a back face (modal DFCs like the Zendikar Rising pathway spells)."""
    faces = card.get("card_faces") or []
    return (len(faces) >= 2 and "Land" not in (faces[0].get("type_line") or "")
            and any("Land" in (f.get("type_line") or "") for f in faces[1:]))


def is_interaction(c: CardFacts) -> bool:
    if c.is_land:
        return False
    return bool(INTERACTION_TAGS & set(c.tags)) or bool(_INTERACTION_RE.search(c.text))


def is_finisher(c: CardFacts) -> bool:
    """Can end the game: big or evasive threats, planeswalkers that make threats, combo kills."""
    if c.name in COMBO_KILLS:
        return True
    t = c.text.lower()
    if "Creature" in c.types and c.power is not None:
        if c.power >= 4:
            return True
        if c.power >= 3 and any(k in t for k in _EVASION):
            return True
    if "Planeswalker" in c.types and c.cmc >= 4:
        return True
    if "Creature" not in c.types and re.search(r"create (?:a|two|three|four|x) \d+/\d+|creatures? you control get \+", t) and c.cmc >= 4:
        return True
    return False


# Engine win conditions: cards that close games through repeated damage, drain, scaling or an alternate win,
# not through a big body. Synergy-heavy cubes (e.g. Caleb Gannon's Powered Synergy Cube) have few
# "is_finisher" threats by design; their games end through these. Kept narrow on purpose.
_ENGINE_PATTERNS = [
    r"you win the game",
    r"whenever [^.]*, (?:each|target) (?:opponent|player) loses \d+ life",
    r"whenever [^.]*, [^.]*deals? \d+ damage to each opponent",
    r"sacrifice (?:a|an|another) [^:]*: [^.]*deals? \d+ damage to any target",
    r"remove a \+1/\+1 counter from [^:]*: [^.]*deals? \d+ damage to any target",
    r"deals? 50 damage",
    r"(?:equipped|enchanted) creature gets \+\d+/\+\d+ for each",
]
_ENGINE_RE = re.compile("|".join(_ENGINE_PATTERNS), re.I)


def is_engine_finisher(c: CardFacts) -> bool:
    """Closes games as an engine (repeat drain or damage, counter/equipment scaling, alternate win)."""
    return not c.is_land and bool(_ENGINE_RE.search(c.text or ""))


def wins_game(c: CardFacts, extra: set[str] | frozenset = frozenset()) -> bool:
    """A plan to close the game: a threat (``is_finisher``), an engine win condition, or a card the cube's
    written guide names as an archetype payoff (``extra``). Used by the judge, needs and pod health; the
    outcome model keeps ``is_finisher`` (its features were fitted with it)."""
    return is_finisher(c) or is_engine_finisher(c) or c.name in extra


_MANA_ONLY = re.compile(r"^\s*(\{T\}(?:, Pay \d+ life)?: Add [^.]*\.|\(\{T\}: Add [^)]*\)|[^.]*enters (?:the battlefield )?tapped[^.]*\.|"
                        r"As [^.]* enters[^.]*\.|[^.]*you may pay \d+ life[^.]*\.|If you don't, it enters tapped\.|"
                        r"This land enters tapped unless[^.]*\.|This land is the chosen type\.|Activate only if you control an? \w+ or an? \w+\.|[^.]*deals 1 damage to you\.?|When [^.]* enters, (?:surveil|scry) 1\.)\s*$", re.I)


def land_utility(c: CardFacts, deck_colors: str) -> bool:
    """A land that does something beyond making mana (Wasteland, Library, creature lands, Urza's Saga) and whose
    abilities the deck can pay for. Restless Cottage in a deck without green has none; Stomping Ground has none."""
    lines = [ln for ln in re.split(r"\n| // ", c.text or "") if ln.strip()]
    sentences = [x for ln in lines for x in re.split(r"(?<=[.)])\s+(?=[A-Z({])", ln.strip()) if x.strip()]
    extra = [x for x in sentences if not _MANA_ONLY.match(x) and not x.lower().startswith(("({t}", "{t}: add"))]
    if not extra:
        return False
    need = {sym for x in extra for sym in re.findall(r"\{([WUBRG])\}", x)}
    return need <= set(deck_colors)


# Lands that become a basic type or pick a color as they enter (Multiversal Passage, Thran Portal, Unclaimed
# Territory): a source of any one deck color, though Scryfall lists no produced mana for them.
_CHOOSE_COLOR = re.compile(r"choose a (?:basic land type|color)", re.I)


def chosen_color_land(c: CardFacts) -> bool:
    return c.is_land and not c.produces and bool(_CHOOSE_COLOR.search(c.text or ""))


def mana_sources(c: CardFacts, deck_colors: str) -> dict[str, float]:
    """Colored sources this card provides to a deck of ``deck_colors``.

    Lands and fetches count 1 per color they make or find; cheap (<= 2 mana)
    rocks and mana creatures count 0.5 per color (they die or come late)."""
    out: dict[str, float] = {}
    if c.is_land:
        if chosen_color_land(c):
            return {col: 1.0 for col in deck_colors}
        for col in set(c.produces) | set(c.fetches if c.fetches != COLORS else deck_colors):
            out[col] = 1.0
        return out
    if getattr(c, "mdfc_land", False):  # the land face's colors, at a partial land's weight
        for col in c.produces:
            out[col] = MDFC_LAND_SHARE
        return out
    if c.produces and c.cmc <= 2 and re.search(r"add \{|add one mana|add two mana|mana of any", c.text, re.I):
        for col in c.produces:
            out[col] = 0.5
    return out


# Karsten-style colored-source targets for 40-card decks: (pips of one color, turn) -> sources.
# Approximation of Frank Karsten's limited tables (about 90% to cast on curve).
KARSTEN_40 = {
    1: {1: 9, 2: 8, 3: 7, 4: 7, 5: 6, 6: 6},
    2: {2: 14, 3: 12, 4: 11, 5: 10, 6: 9},
    3: {3: 16, 4: 14, 5: 13, 6: 12},
}


def source_target(pips: float, cmc: float) -> float:
    if pips <= 0:
        return 0.0
    k = min(3, max(1, round(pips)))
    turn = int(min(6, max(cmc, k)))
    row = KARSTEN_40[k]
    return float(row.get(turn, row[min(row)] if turn < min(row) else row[max(row)]))


@dataclass
class ManaReport:
    colors: str                        # colors with >= 1 nonland spell needing them
    sources: dict[str, float]
    needed: dict[str, float]           # hardest requirement per color (Karsten target)
    shortfall: float                   # mean over spells of the worst color's missing fraction
    splash_colors: str                 # colors needed by <= 3 spells
    fixers: float                      # dual/fetch lands + cheap any-color rocks/dorks
    hard: float = 0.0                  # spell copies missing over a quarter of their colored sources


def _without_offcolor_cheats(spells: list, deck: dict[str, int], facts) -> list:
    """Drop cheat targets the deck never casts (batch_007: Atraxa under Natural Order or Flash in a two-color deck):
    a card the deck's cheats put into play (evaluators.cohesion.cheated) that needs a color no other spell uses
    doesn't count toward the deck's colors or castability."""
    if not any(f.name not in BASIC_COLOR and f.cmc >= 5 for f, _ in spells):
        return spells
    from cubebot.evaluators.cohesion import cheated

    ch = cheated(deck, facts)
    if not ch:
        return spells
    used = {c for f, _ in spells if f.name not in ch for c in (firm_pips(f.cost) if f.cost else f.pips)}
    return [(f, n) for f, n in spells
            if not (f.name in ch and any(c not in used for c in (firm_pips(f.cost) if f.cost else f.pips)))]


def mana_report(deck: dict[str, int], facts: dict[str, CardFacts]) -> ManaReport:
    spells, lands_and_rocks = [], []
    color_count: dict[str, int] = {}
    for name, n in deck.items():
        if name in BASIC_COLOR:
            continue
        f = facts.get(name)
        if f is None:
            continue
        if f.is_land:
            lands_and_rocks.append((f, n))
            continue
        spells.append((f, n))
        lands_and_rocks.append((f, n))
    spells = _without_offcolor_cheats(spells, deck, facts)
    firm: dict[str, int] = {}
    for f, n in spells:
        for col in (firm_pips(f.cost) if f.cost else f.pips):
            firm[col] = firm.get(col, 0) + n
    pips = {f.name: resolve_pips(f, firm) for f, _ in spells}
    for f, n in spells:
        for col in pips[f.name]:
            color_count[col] = color_count.get(col, 0) + n
    colors = "".join(c for c in COLORS if color_count.get(c))
    sources = {c: 0.0 for c in COLORS}
    fixers = 0.0
    for name, n in deck.items():
        if name in BASIC_COLOR:
            sources[BASIC_COLOR[name]] += n
    for f, n in lands_and_rocks:
        src = mana_sources(f, colors)
        for col, v in src.items():
            sources[col] += v * n
        if len([c for c in src if c in colors]) >= 2:
            fixers += n * (1.0 if f.is_land else MDFC_LAND_SHARE if getattr(f, "mdfc_land", False) else 0.5)
    needed = {c: 0.0 for c in colors}
    miss = []
    for f, n in spells:
        worst = 0.0
        for col, p in pips[f.name].items():
            t = source_target(p, f.cmc)
            needed[col] = max(needed.get(col, 0.0), t)
            if t:
                worst = max(worst, max(0.0, t - sources.get(col, 0.0)) / t)
        miss += [worst] * n
    shortfall = sum(miss) / len(miss) if miss else 0.0
    splash = "".join(c for c in colors if color_count[c] <= 3)
    return ManaReport(colors, {c: round(v, 1) for c, v in sources.items() if v}, needed, shortfall, splash, fixers,
                      hard=float(sum(m > 0.25 for m in miss)))


def is_fixing_land(f: CardFacts) -> bool:
    return f.is_land and (len(f.produces) >= 2 or len(f.fetches) >= 2)


# ---------------------------------------------------------------- lane roles


def role_counts(deck: dict[str, int], roles: dict[str, str]) -> dict[str, int]:
    out = {"enabler": 0, "payoff": 0, "glue": 0}
    for name, n in deck.items():
        r = roles.get(name)
        if r in out:
            out[r] += n
    return out


def balance(e: int, p: int, target: float | None = None) -> float:
    """1 = ideal mix, 0 = one side missing.

    Without a target: min(e, p) / max(e, p). With a target enabler share t
    (e.g. learned from winning decks): 1 - |e/(e+p) - t| / max(t, 1 - t).
    """
    if e + p == 0:
        return 0.0
    if target is None:
        return min(e, p) / max(e, p)
    share = e / (e + p)
    return max(0.0, 1.0 - abs(share - target) / max(target, 1 - target))
