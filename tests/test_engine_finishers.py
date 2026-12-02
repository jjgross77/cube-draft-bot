from cubebot.deckfeatures import CardFacts, is_engine_finisher, is_finisher, wins_game


def _f(name, text, types=("Artifact",), cmc=2, power=None):
    return CardFacts(name, list(types), cmc, {}, power=power, text=text)


def test_engine_patterns_catch_engines_not_value_cards():
    assert is_engine_finisher(_f("Goblin Bombardment", "Sacrifice a creature: Goblin Bombardment deals 1 damage to any target.", ("Enchantment",)))
    assert is_engine_finisher(_f("Blood Artist", "Whenever Blood Artist or another creature dies, target player loses 1 life and you gain 1 life.", ("Creature",), power=0))
    assert is_engine_finisher(_f("Aetherflux Reservoir", "Pay 50 life: Aetherflux Reservoir deals 50 damage to any target."))
    assert is_engine_finisher(_f("Walking Ballista", "Remove a +1/+1 counter from Walking Ballista: It deals 1 damage to any target.", ("Creature",), power=0))
    assert not is_engine_finisher(_f("Mind Stone", "{T}: Add {C}. {1}, {T}, Sacrifice Mind Stone: Draw a card."))
    assert not is_engine_finisher(_f("Young Pyromancer", "Whenever you cast an instant or sorcery spell, create a 1/1 red Elemental creature token.", ("Creature",), power=2))


def test_wins_game_adds_guide_payoffs_but_is_finisher_is_unchanged():
    sword = _f("Sword of the Meek", "Equipped creature gets +1/+2.")
    assert not is_finisher(sword) and not wins_game(sword)
    assert wins_game(sword, frozenset({"Sword of the Meek"}))
