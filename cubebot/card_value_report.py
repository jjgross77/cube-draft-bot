"""Markdown sections for docs/guide_findings.md from data/derived/card_value.json."""

from __future__ import annotations

MARK = "<!-- card-value sections -->"


def _ci(r: dict) -> str:
    lo, hi = r["ci90_pts"]
    return f"{r['contribution_pts']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def _pct(x) -> str:
    return "–" if x is None else f"{x * 100:.0f}%"


def _pts(x) -> str:
    return "–" if x is None else f"{x:+.1f}"


def sections(r: dict) -> str:
    L = [MARK, ""]
    w = L.append
    m = r["method"]
    w("## Card value vs. pick priority (Arena)")
    w("")
    w(f"**Contribution** is a card's effect on its deck's game win rate, in points. It comes from one ridge regression of "
      f"game win rate on every card in the maindeck at once, plus drafter skill and number of colors "
      f"({m['decks']:,} finished runs, {m['cards']} cards in 30+ decks, weighted by games). "
      "Because all cards are fitted together, each number is what the card adds over the rest of the deck. "
      f"The ridge penalty (alpha {m['ridge_alpha']:g}, chosen by held-out fit) shrinks cards with little data toward 0. "
      f"Brackets are 90% bootstrap intervals ({m['bootstrap']} resamples of decks). "
      "**Take rate** = how often 0.60+ drafters took the card when it was in their pack. "
      "**ATA** = its average pick number within the pack when taken (1-15). "
      "Caveat: contribution measures win rate in the decks it ended up in. A card that pulls drafters into a weak deck, "
      "or that only gets played in bad decks, looks worse than it is in a good deck.")
    w("")
    w("### First-pick tier list by contribution (top 40)")
    w("")
    w("| # | Card | Contribution, pts [90% CI] | Take rate (0.60+) | ATA | Decks |")
    w("|---|---|---|---|---|---|")
    for i, x in enumerate(r["tier_list"], 1):
        w(f"| {i} | {x['card']}{' ★' if x['iconic'] else ''} | {_ci(x)} | {_pct(x['take_rate'])} | {x['ata'] or '–'} | {x['decks']:,} |")
    w("")
    w("★ = iconic card (Power, Jitte, Skullclamp, Jace, etc.).")
    w("")
    w("### Iconic cards: where they land")
    w("")
    w("| Card | Contribution, pts [90% CI] | Take rate | ATA | Decks |")
    w("|---|---|---|---|---|")
    for x in r["iconic"]:
        w(f"| {x['card']} | {_ci(x)} | {_pct(x['take_rate'])} | {x['ata'] or '–'} | {x['decks']:,} |")
    w("")
    for key, title, note in (
        ("overrated", "Overrated: taken often by strong drafters, low contribution (25)",
         "Ranked by priority percentile minus contribution percentile."),
        ("underrated", "Underrated: rarely taken, positive contribution (25)",
         "Many are late picks for specific decks (green ramp, lands); a positive number means the decks that played them did better than expected."),
    ):
        w(f"### {title}")
        w("")
        w(note)
        w("")
        w("| Card | Contribution, pts [90% CI] | Take rate | ATA | Priority pct | Contribution pct |")
        w("|---|---|---|---|---|---|")
        for x in r[key]:
            w(f"| {x['card']}{' ★' if x['iconic'] else ''} | {_ci(x)} | {_pct(x['take_rate'])} | {x['ata']} | "
              f"{x['priority_pct']:.2f} | {x['contribution_pct']:.2f} |")
        w("")
    p = r["power"]
    w("## Power cards")
    w("")
    w(f"Mean contribution: Power and fast mana {p['mean_contribution_power']:+.2f} pts; the 25 cards 0.60+ drafters take most "
      f"often first-pick-first-pack {p['mean_contribution_top25_first_picks']:+.2f}; all cards {p['mean_contribution_all_cards']:+.2f}.")
    w("")
    w("| Power / fast mana | Contribution, pts [90% CI] | Take rate | Decks |")
    w("|---|---|---|---|")
    for x in sorted(p["power_cards"], key=lambda x: -x["contribution_pts"]):
        w(f"| {x['card']} | {_ci(x)} | {_pct(x['take_rate'])} | {x['decks']:,} |")
    w("")
    w("Does Power help regardless of deck type? Win rate vs expected from the rest of the deck, skill and colors, "
      "with the Power cards' own coefficients left out (so the gap between rows is what Power adds):")
    w("")
    w("| Lane class of the deck | Power cards in deck | Decks | vs expected, pts |")
    w("|---|---|---|---|")
    for x in p["by_lane_class"]:
        w(f"| {x['lane_class']} | {x['power_cards']} | {x['decks']:,} | {_pts(x['resid_pts'])} ± {x['se_pts']} |")
    w("")
    w("Moxen on-color vs off-color (deck's main colors), same residual with that Mox's own coefficient left out:")
    w("")
    w("| Mox | Coefficient | On-color decks | vs expected | Off-color decks | vs expected | Decks without it |")
    w("|---|---|---|---|---|---|---|")
    for x in p["moxen_on_vs_off_color"]:
        w(f"| {x['mox']} | {x['coefficient_pts']:+.2f} | {x['on_color_decks']:,} | {_pts(x['on_color_pts'])} | "
          f"{x['off_color_decks']:,} | {_pts(x['off_color_pts'])} | {_pts(x['without_pts'])} |")
    w("")
    w("## Traps")
    w("")
    w("### (a) Combo enablers with negative contribution")
    w("")
    w("Hand-tagged enablers in synergy lanes, lowest contribution first. The last two columns split the decks that played "
      "the enabler by how many of that lane's payoffs they also ran (games-weighted, vs expected from all card contributions, "
      "skill and colors; – = under 30 decks).")
    w("")
    w("| Lane | Enabler | Contribution, pts [90% CI] | Take rate | Decks with 2+ payoffs: n, vs exp | 0-1 payoffs: n, vs exp |")
    w("|---|---|---|---|---|---|")
    for x in r["trap_enablers"][:25]:
        w(f"| {x['lane']} | {x['card']} | {_ci(x)} | {_pct(x['take_rate'])} | {x['decks_with_2plus_payoffs']}, "
          f"{_pts(x['resid_pts_with_2plus_payoffs'])} | {x['decks_with_0_1_payoffs']}, {_pts(x['resid_pts_with_0_1_payoffs'])} |")
    w("")
    w("Enablers with the best contribution:")
    w("")
    w("| Lane | Enabler | Contribution, pts [90% CI] |")
    w("|---|---|---|")
    for x in r["trap_enablers"][-12:][::-1]:
        w(f"| {x['lane']} | {x['card']} | {_ci(x)} |")
    w("")
    w("### (b) Look strong, drag decks down (top-quartile pick priority, negative contribution)")
    w("")
    w("| Card | Contribution, pts [90% CI] | Take rate | ATA | Decks |")
    w("|---|---|---|---|---|")
    for x in r["looks_strong_drags_down"]:
        w(f"| {x['card']}{' ★' if x['iconic'] else ''} | {_ci(x)} | {_pct(x['take_rate'])} | {x['ata']} | {x['decks']:,} |")
    w("")
    w("### (c) Deck-level pitfalls (from the lane-roles analysis)")
    w("")
    w("| Pitfall | Decks | vs expected, pts |")
    w("|---|---|---|")
    for x in r["deck_pitfalls"]:
        w(f"| {x['pitfall']} | {x['decks']:,} | {_pts(x['vs_expected_pts'])} ± {x['se_pts']} |")
    w("")
    w("Small samples: intervals wider than about ±0.3 pts, and residual groups under a few hundred decks, should be read as "
      "directional only. Fetch lands' negative numbers likely reflect the multi-color decks that take them rather than the "
      "lands themselves.")
    return "\n".join(L)


def append_to(md: str, r: dict) -> str:
    if MARK in md:
        md = md[:md.index(MARK)].rstrip() + "\n"
    return md.rstrip() + "\n\n" + sections(r) + "\n"
