"""Cards that fill more than one curve slot (Jonathan): adventure, split, warp, kicker, spell // land."""
import random

from cubebot import deckfeatures as dfx
from cubebot.evaluators import goldfish as gf

BONECRUSHER = {"name": "Bonecrusher Giant", "layout": "adventure", "cmc": 3, "mana_cost": "{2}{R} // {1}{R}",
               "type_line": "Creature — Giant // Instant — Adventure",
               "card_faces": [{"name": "Bonecrusher Giant", "mana_cost": "{2}{R}", "type_line": "Creature — Giant",
                               "oracle_text": "Whenever this becomes the target of a spell, it deals 2 damage to that spell's controller.", "power": "4"},
                              {"name": "Stomp", "mana_cost": "{1}{R}", "type_line": "Instant — Adventure",
                               "oracle_text": "Damage can't be prevented this turn. Stomp deals 2 damage to any target."}]}
FIRE_ICE = {"name": "Fire // Ice", "layout": "split", "cmc": 4, "mana_cost": "{1}{R} // {1}{U}",
            "type_line": "Instant // Instant",
            "card_faces": [{"name": "Fire", "mana_cost": "{1}{R}", "type_line": "Instant", "oracle_text": "Fire deals 2 damage divided as you choose."},
                           {"name": "Ice", "mana_cost": "{1}{U}", "type_line": "Instant", "oracle_text": "Tap target permanent. Draw a card."}]}
WARP = {"name": "Warp Dragon", "layout": "normal", "cmc": 5, "mana_cost": "{3}{R}{R}", "type_line": "Creature — Dragon",
        "oracle_text": "Flying, haste\nWarp {2}{R}", "power": "5"}
KICKER = {"name": "Kicked Spell", "layout": "normal", "cmc": 2, "mana_cost": "{1}{U}", "type_line": "Sorcery",
          "oracle_text": "Kicker {3}\nDraw a card."}
ENCHANTER = {"name": "Witch Enchanter", "layout": "modal_dfc", "cmc": 4, "mana_cost": "{3}{W}",
             "type_line": "Creature // Land",
             "card_faces": [{"name": "Witch Enchanter", "mana_cost": "{3}{W}", "type_line": "Creature — Human Warlock", "oracle_text": ""},
                            {"name": "Witch-Blessed Meadow", "mana_cost": "", "type_line": "Land", "oracle_text": "{T}: Add {W}."}]}


def facts(card):
    return dfx.from_scryfall(card["name"], card)


def test_alt_costs_parsed():
    b = facts(BONECRUSHER)
    assert [(a.kind, a.cmc, a.returns) for a in b.alt_costs] == [("adventure", 2, True)]
    assert [(a.kind, a.cmc, a.proactive) for a in facts(WARP).alt_costs] == [("warp", 3, True)]
    assert [(a.kind, a.cmc) for a in facts(KICKER).alt_costs] == [("kicker", 5)]
    assert [(a.kind, a.cmc) for a in facts(FIRE_ICE).alt_costs] == [("split", 2)]
    assert facts(ENCHANTER).alt_costs == ()  # its land face is land_share, not a curve slot


def test_slot_weights_not_a_full_card_each():
    w = dfx.slot_weights(facts(BONECRUSHER))
    assert set(w) == {2, 3} and w[3] > w[2] and abs(sum(w.values()) - 1) < 1e-9
    assert dfx.slot_weights(facts(FIRE_ICE)) == {2: 1.0}  # both halves are 2s, not a 4
    assert dfx.slot_weights(facts(KICKER))[2] > 0.5
    dfx.CURVE_MODE_OVERRIDES["Warp Dragon"] = 0.8
    try:
        assert abs(dfx.slot_weights(facts(WARP))[3] - 0.8) < 1e-9
    finally:
        del dfx.CURVE_MODE_OVERRIDES["Warp Dragon"]


def test_old_pickled_facts_have_no_alts():
    f = dfx.CardFacts(name="x", types=["Creature"], cmc=2)
    del f.__dict__["alt_costs"]  # as unpickled from a cache made before the field existed
    assert f.alt_costs == () and dfx.slot_weights(f) == {2: 1.0}


def test_goldfish_uses_stomp_on_turn_two():
    fx = {"Bonecrusher Giant": facts(BONECRUSHER)}
    deck = {"Bonecrusher Giant": 4, "Mountain": 3}
    cards = gf.to_gcards(deck, fx)
    curved = 0
    for seed in range(50):
        # land-heavy hand with Giants: turn 2 should Stomp (2 spent), turn 3 cast the Giant
        _, on_curve, spent = gf.play_game(cards, random.Random(seed), turns=3)
        curved += on_curve
    no_alts = [gf.GCard(c.name, c.land, c.cmc, c.pips, c.makes, c.source) for c in cards]
    base = sum(gf.play_game(no_alts, random.Random(s), turns=3)[1] for s in range(50))
    assert curved > base


def test_x_spells_never_x_zero():
    pest = dfx.CardFacts("Pest Infestation", ["Sorcery"], 1, {"G": 1}, cost="{X}{X}{G}")
    w = dfx.slot_weights(pest)
    assert min(w) == 5 and abs(sum(w.values()) - 1) < 1e-9  # X >= 2
    ballista = dfx.CardFacts("Walking Ballista", ["Artifact", "Creature"], 0, cost="{X}{X}")
    assert min(dfx.slot_weights(ballista)) == 2
    fireball = dfx.CardFacts("Fireball", ["Sorcery"], 1, {"R": 1}, cost="{X}{R}")
    assert set(dfx.slot_weights(fireball)) == {2, 3, 4, 5}
    g = gf.to_gcards({"Pest Infestation": 1}, {"Pest Infestation": pest})[0]
    assert g.cmc == 5 and {a[0] for a in g.alts} == {7, 9}


def test_force_of_will_is_mostly_a_zero_drop():
    fow = {"name": "Force of Will", "layout": "normal", "cmc": 5, "mana_cost": "{3}{U}{U}", "type_line": "Instant",
           "oracle_text": "You may pay 1 life and exile a blue card from your hand rather than pay this spell's mana cost.\\nCounter target spell."}
    w = dfx.slot_weights(facts(fow))
    assert w[0] > 0.8 and abs(sum(w.values()) - 1) < 1e-9


def test_spree_evoke_and_paid_alt_costs():
    tsa = {"name": "Three Steps Ahead", "layout": "normal", "cmc": 1, "mana_cost": "{U}", "type_line": "Instant",
           "oracle_text": "Spree (Choose one or more additional costs.)\n+ {1}{U} — Counter target spell.\n"
                          "+ {3} — Create a token that's a copy of target artifact or creature you control.\n"
                          "+ {2} — Draw two cards, then discard a card."}
    w = dfx.slot_weights(facts(tsa))
    assert 1 not in w and max(w, key=w.get) == 3
    grief = {"name": "Grief", "layout": "normal", "cmc": 4, "mana_cost": "{2}{B}{B}", "type_line": "Creature — Elemental Incarnation",
             "oracle_text": "Menace\nWhen Grief enters, target opponent reveals their hand.\nEvoke—Exile a black card from your hand.", "power": "3"}
    assert dfx.slot_weights(facts(grief))[0] >= 0.8
    baleful = {"name": "Baleful Mastery", "layout": "normal", "cmc": 4, "mana_cost": "{3}{B}", "type_line": "Instant",
               "oracle_text": "You may pay {1}{B} rather than pay this spell's mana cost.\nExile target creature or planeswalker."}
    assert [(a.kind, a.cmc) for a in facts(baleful).alt_costs] == [("alt", 2)]


def test_needs_use_usual_slot():
    from cubebot import needs
    tsa = dfx.CardFacts("Three Steps Ahead", ["Instant"], 1, {"U": 1}, cost="{U}",
                        alt_costs=(dfx.AltCost("spree1", "", 3, False, False), dfx.AltCost("spree2", "", 5, False, False)))
    tags = needs.card_needs(tsa.name, tsa, "U", {})
    assert "drop1" not in tags and "drop3" in tags


def test_lands_have_no_alt_modes():
    shelldock = {"name": "Shelldock Isle", "layout": "normal", "cmc": 0, "mana_cost": "", "type_line": "Land",
                 "oracle_text": "Hideaway 4\nThis land enters tapped.\n{T}: Add {U}.\n{U}, {T}: You may play the exiled card without paying its mana cost if a library has twenty or fewer cards in it."}
    assert facts(shelldock).alt_costs == ()


def test_impending_overlords():
    # Jonathan: the Duskmourn Overlords are usually cast for impending
    hauntwoods = {"name": "Overlord of the Hauntwoods", "layout": "normal", "cmc": 5, "mana_cost": "{3}{G}{G}",
                  "type_line": "Enchantment Creature — Avatar Horror",
                  "oracle_text": "Impending 4—{1}{G}{G} (If you cast this spell for its impending cost, it enters with four "
                                 "time counters and isn't a creature until the last is removed.)\nWhenever this enters or attacks, "
                                 "create a tapped colorless land token named Everywhere."}
    mistmoors = {**hauntwoods, "name": "Overlord of the Mistmoors", "cmc": 7, "mana_cost": "{5}{W}{W}",
                 "oracle_text": "Impending 4—{2}{W}{W}\nWhenever this enters or attacks, create two 2/1 white Insect creature tokens with flying."}
    assert [(a.kind, a.cmc, a.proactive) for a in facts(hauntwoods).alt_costs] == [("impending", 3, True)]
    w = dfx.slot_weights(facts(mistmoors))
    assert set(w) == {4, 7} and w[4] >= 0.7
