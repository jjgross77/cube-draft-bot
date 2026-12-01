"""HTML section for the lanes report and the markdown findings for the draft guide,
both from data/derived/lane_roles.json (+ lanes.json, draft model eval)."""

from __future__ import annotations

import html

from cubebot.resources import roles_source as RS


def _e(s) -> str:
    return html.escape(str(s))


def _pct(x, d=1) -> str:
    return "–" if x is None else f"{x * 100:.{d}f}%"


def _vs(r: dict) -> str:
    v, se = r.get("vs_expected_pts"), r.get("se_pts")
    if v is None:
        return "–"
    cls = "up" if v > 2 * se else "down" if v < -2 * se else ""
    return f'<span class="{cls}">{v:+.1f} ± {se:.1f}</span>'


def _bin_table(rows: list[dict], key: str = "bin", label: str = "Bin") -> str:
    body = "".join(f"<tr><td>{_e(r[key])}</td><td class=num>{r['decks']:,}</td>"
                   f"<td class=num>{_pct(r.get('game_win_rate'))}</td><td class=num>{_vs(r)}</td></tr>" for r in rows)
    return (f"<table><tr><th>{_e(label)}</th><th class=num>Decks</th><th class=num>Game WR</th>"
            f"<th class=num>vs expected (pts)</th></tr>{body}</table>")


def _coef(model: dict, keys: list[str]) -> str:
    rows = "".join(f"<tr><td>{_e(k)}</td><td class=num>{model['coef'][k]['beta'] * 100:+.2f}</td>"
                   f"<td class=num>{model['coef'][k]['se'] * 100:.2f}</td><td class=num>{model['coef'][k]['t']}</td></tr>"
                   for k in keys if k in model["coef"])
    return ("<table><tr><th>Term (per 1 SD)</th><th class=num>Win rate pts</th><th class=num>SE</th>"
            f"<th class=num>t</th></tr>{rows}</table>")


def section(r: dict) -> str:
    fb = r["focus_and_balance_model"]
    lanes_html = []
    for name, v in r["per_lane"].items():
        mc = v["model"]["coef"]
        head = (f"<tr><td>{_e(name)}</td><td>{_e(v['class'])}</td><td class=num>{v['decks']:,}</td>"
                f"<td class=num>{_pct(v['game_win_rate'])}</td>"
                f"<td class=num>{mc['focus_z']['beta'] * 100:+.2f} (t {mc['focus_z']['t']})</td>"
                f"<td class=num>{(f'{mc['balance_z']['beta'] * 100:+.2f} (t {mc['balance_z']['t']})') if 'balance_z' in mc else '–'}</td></tr>")
        lanes_html.append(head)
    mixes = []
    for name, v in r["per_lane"].items():
        if "by_mix" not in v:
            continue
        rows = "".join(f"<tr><td>{_e(g)}</td><td class=num>{x['decks']:,}</td><td class=num>{_pct(x['game_win_rate'])}</td>"
                       f"<td class=num>{_vs(x)}</td></tr>" for g, x in v["by_mix"].items())
        tgt = v.get("winning_enabler_share")
        mixes.append(f"<div><h4>{_e(name)}</h4><p class=muted style='font-size:12.5px'>Median deck: "
                     f"{v['median_enablers']:.0f} enablers, {v['median_payoffs']:.0f} payoffs"
                     f"{f'; 6-7 win decks run {tgt:.0%} enablers' if tgt is not None else ''}</p>"
                     f"<table><tr><th>Mix</th><th class=num>Decks</th><th class=num>Game WR</th>"
                     f"<th class=num>vs expected</th></tr>{rows}</table></div>")
    blends = r["blends"]
    blend_rows = "".join(f"<tr><td>{_e(b['pair'])}</td><td class=num>{b['decks']:,}</td>"
                         f"<td class=num>{_pct(b['share_of_winning_decks'])}</td><td class=num>{_pct(b['share_of_losing_decks'])}</td>"
                         f"<td class=num>{b['win_lose_ratio']}×</td></tr>" for b in blends[:8] + blends[-6:])
    fx = r["fixing_draft"]
    timing = "".join(
        f"<tr><td>{_e(b)}</td><td class=num>{_pct(fx['take_rate_when_offered']['high'][b]['took_a_fixer'])}</td>"
        f"<td class=num>{_pct(fx['take_rate_when_offered']['low'][b]['took_a_fixer'])}</td>"
        f"<td class=num>{_pct(fx['model_vs_high_skill'][b]['model_took_fixer'])}</td></tr>"
        for b in ("1-5", "6-10", "11+"))
    inter = r["interaction"]
    return f"""
<h2>Roles, balance, interaction and mana</h2>
<section class="panel">
<p>Synergy lanes (stay in lane, balance enablers and payoffs): {_e(', '.join(n for n, v in r['per_lane'].items() if v['class'] == 'synergy'))}.
Good-stuff lanes (expected to flex): the rest. Enabler/payoff roles were tagged by hand from rules text
(<code>cubebot/resources/card_roles.json</code>). All effects control for card power, drafter skill and number of colors;
"vs expected" is a deck group's win rate minus what those controls predict.</p>
<div class="grid"><div><h4>Focus and balance, all decks</h4>{_coef(fb, ['synergy_lane', 'focus_z_in_synergy_lanes', 'focus_z_in_good_stuff_lanes', 'balance_z_in_synergy_lanes'])}</div>
<div><h4>Per lane (decks whose main lane it is)</h4><div class=scroll><table><tr><th>Lane</th><th>Class</th><th class=num>Decks</th>
<th class=num>Game WR</th><th class=num>Focus, pts/SD</th><th class=num>Balance, pts/SD</th></tr>{''.join(lanes_html)}</table></div></div></div>
<h4>Enabler/payoff mix in synergy lanes</h4><div class="grid">{''.join(mixes)}</div>
<h4>Lane blends: share of 6-7 win decks vs 0-1 win decks (both lanes ≥ 15% of the deck)</h4>
<div class=scroll><table><tr><th>Pair</th><th class=num>Decks</th><th class=num>Winning</th><th class=num>Losing</th><th class=num>Ratio</th></tr>{blend_rows}</table></div>
<div class="grid">
<div><h4>Interaction count (median {inter['median']:.0f}; winners {inter['median_winning_decks']:.0f})</h4>{_bin_table(inter['by_count'], label='Interactive cards')}</div>
<div><h4>Finishers in control decks</h4>{_bin_table(r['finishers_control']['by_count'], label='Finishers')}</div>
<div><h4>Castability shortfall</h4>{_bin_table(r['mana']['shortfall_by_bin'], label='Shortfall')}</div>
<div><h4>Splash sources (one splash color)</h4>{_bin_table(r['mana']['splash'], key='splash_sources', label='Sources')}</div>
<div><h4>Colors with spells</h4>{_bin_table(r['mana']['spell_colors'], label='Colors')}</div>
<div><h4>Taking a fixing land when one is in the pack</h4><table><tr><th>Pick</th><th class=num>.60+ drafters</th>
<th class=num>below .52</th><th class=num>Our model</th></tr>{timing}</table></div>
</div>
</section>"""


def inject(report_html: str, r: dict) -> str:
    marker = "<h2>Method</h2>"
    sec = section(r)
    if "<h2>Roles, balance, interaction and mana</h2>" in report_html:
        start = report_html.index("<h2>Roles, balance, interaction and mana</h2>")
        report_html = report_html[:start] + report_html[report_html.index(marker, start):]
    return report_html.replace(marker, sec + "\n" + marker, 1)


# ---------------------------------------------------------------- guide findings (markdown)


def _mdpct(x, d=1) -> str:
    return "–" if x is None else f"{x * 100:.{d}f}%"


def _mdvs(x: dict) -> str:
    v = x.get("vs_expected_pts")
    return "–" if v is None else f"{v:+.1f} ± {x['se_pts']:.1f}"


def guide_findings(roles: dict, lanes_json: dict, model_md: str | None) -> str:
    L = []
    w = L.append
    names = roles["lane_names"]
    w("# Draft guide findings: Arena Powered Cube and LSVCube")
    w("")
    w("Numbers for the archetypes and draft guide. Sources: 29,260 finished 17Lands Arena Powered Cube "
      "PremierDraft runs (2025-10-30 to 2025-11-19) and 6,168 built LSVCube decks from the Cube Cobra export. "
      "Win-rate effects control for card power (cross-fitted 17Lands GIH win rate), drafter skill and number of colors. "
      "\"vs expected\" = game win rate minus what those controls predict, in percentage points (± 1 standard error). "
      "LSVCube has no match results, so outcome numbers are Arena-only; card lists and shares cover both cubes. "
      "Lane names are provisional.")
    w("")
    w(f"Baseline Arena game win rate: {_mdpct(roles['baseline_game_win_rate'])}.")
    w("")
    # lanes per cube
    w("## Lanes in each cube")
    w("")
    w("| # | Lane | Class | Arena share | LSV share | Arena WR (main lane) | vs expected | Key cards in both cubes |")
    w("|---|---|---|---|---|---|---|---|")
    for i, l in enumerate(lanes_json["lanes"], 1):
        res = l["results_17lands_top_lane"]
        cls = RS.LANE_CLASS.get(i, "?")
        vs = res.get("vs_expected_pts")
        w(f"| {i} | {l['name'].replace(' (provisional)', '')} | {cls} | {_mdpct(l['share']['arena_17lands'])} | "
          f"{_mdpct(l['share']['lsvcube'])} | {_mdpct(res.get('game_win_rate'))} | "
          f"{'–' if vs is None else f'{vs:+.1f} ± {res['vs_expected_se_pts']:.1f}'} | "
          f"{', '.join(l.get('shared_top_cards', [])[:6]) or '–'} |")
    w("")
    for i, l in enumerate(lanes_json["lanes"], 1):
        w(f"### {i}. {l['name'].replace(' (provisional)', '')}")
        w("")
        for cube, label in (("arena_17lands", "Arena"), ("lsvcube", "LSVCube")):
            top = ", ".join(f"{c['card']} ({c['lift']:.1f}×)" for c in l["top_cards"][cube][:10])
            cols = ", ".join(f"{k} {_mdpct(v, 0)}" for k, v in list(l["colors"][cube].items())[:5])
            w(f"- {label}: top cards by lift: {top or '–'}. Colors: {cols}.")
        if i in RS.ROLES:
            items = RS.ROLES[i]
            for role in ("enabler", "payoff", "glue"):
                cards = [n for n, r_, _ in items if r_ == role]
                w(f"- {role.capitalize()}s ({len(cards)}): {', '.join(cards)}")
        pl = roles["per_lane"].get(names[i - 1])
        if pl and "by_mix" in pl:
            tgt = pl.get("winning_enabler_share")
            w(f"- Median deck in this lane: {pl['median_enablers']:.0f} enablers, {pl['median_payoffs']:.0f} payoffs"
              + (f"; 6-7 win decks run {tgt:.0%} enablers among enablers+payoffs." if tgt is not None else "."))
            w("")
            w("| Mix | Decks | Game WR | vs expected |")
            w("|---|---|---|---|")
            for g, x in pl["by_mix"].items():
                w(f"| {g} | {x['decks']:,} | {_mdpct(x['game_win_rate'])} | {_mdvs(x)} |")
        w("")
    # stay vs flex
    fb = roles["focus_and_balance_model"]["coef"]
    w("## Stay in lane vs flex")
    w("")
    w("All decks, one regression (per 1 SD, win-rate points):")
    w("")
    for k in ("focus_z_in_synergy_lanes", "focus_z_in_good_stuff_lanes", "balance_z_in_synergy_lanes"):
        w(f"- {k}: {fb[k]['beta'] * 100:+.2f} (t = {fb[k]['t']})")
    w("")
    w("Per lane (decks whose main lane it is):")
    w("")
    w("| Lane | Class | Decks | Focus pts/SD (t) | Balance pts/SD (t) |")
    w("|---|---|---|---|---|")
    for n, v in roles["per_lane"].items():
        mc = v["model"]["coef"]
        bal = f"{mc['balance_z']['beta'] * 100:+.2f} ({mc['balance_z']['t']})" if "balance_z" in mc else "–"
        w(f"| {n} | {v['class']} | {v['decks']:,} | {mc['focus_z']['beta'] * 100:+.2f} ({mc['focus_z']['t']}) | {bal} |")
    w("")
    w("## Lane blends in winning vs losing decks")
    w("")
    w("Both lanes at least 15% of the deck. Ratio = share of 6-7 win decks / share of 0-1 win decks.")
    w("")
    w("| Pair | Decks | Winning | Losing | Ratio |")
    w("|---|---|---|---|---|")
    for b in roles["blends"][:10] + roles["blends"][-8:]:
        w(f"| {b['pair']} | {b['decks']:,} | {_mdpct(b['share_of_winning_decks'])} | {_mdpct(b['share_of_losing_decks'])} | {b['win_lose_ratio']}× |")
    w("")
    w("## Deck requirements")
    w("")
    it = roles["interaction"]
    w(f"### Interaction (removal, counters, discard, taxing effects). Median deck {it['median']:.0f}, 6-7 win decks {it['median_winning_decks']:.0f}.")
    w("")
    w("| Interactive cards | Decks | Game WR | vs expected |")
    w("|---|---|---|---|")
    for x in it["by_count"]:
        w(f"| {x['bin']} | {x['decks']:,} | {_mdpct(x['game_win_rate'])} | {_mdvs(x)} |")
    w("")
    fc = roles["finishers_control"]
    w(f"### Finishers in control decks ({', '.join(fc['control_lanes'])}; {fc['decks']:,} decks; 6-7 win decks median {fc['median_winning_decks']:.0f})")
    w("")
    w("| Finishers | Decks | Game WR | vs expected |")
    w("|---|---|---|---|")
    for x in fc["by_count"]:
        w(f"| {x['bin']} | {x['decks']:,} | {_mdpct(x['game_win_rate'])} | {_mdvs(x)} |")
    w("")
    w("### Mana")
    w("")
    mc = roles["mana"]["model"]["coef"]
    w(f"Castability shortfall (mean share of each spell's Karsten source target not met): "
      f"{mc['castability_shortfall_z']['beta'] * 100:+.2f} pts per SD (t = {mc['castability_shortfall_z']['t']}). "
      f"Fixer count: {mc['fixers_z']['beta'] * 100:+.2f} pts per SD (t = {mc['fixers_z']['t']}).")
    w("")
    for key, label, col in (("shortfall_by_bin", "Shortfall", "bin"), ("spell_colors", "Colors with spells", "bin"),
                            ("splash", "Sources for a single splash color", "splash_sources"),
                            ("fixers_in_3plus_color_decks", "Fixers in 3+ color decks", "bin")):
        w(f"| {label} | Decks | Game WR | vs expected |")
        w("|---|---|---|---|")
        for x in roles["mana"][key]:
            w(f"| {x[col]} | {x['decks']:,} | {_mdpct(x['game_win_rate'])} | {_mdvs(x)} |")
        w("")
    w("Source targets used (40-card decks, about 90% to cast on curve; Karsten-style approximation):")
    w("")
    w("| Pips of one color | Turn 1 | 2 | 3 | 4 | 5 | 6 |")
    w("|---|---|---|---|---|---|---|")
    for k, row in roles["mana"]["source_targets_karsten_40"].items():
        w(f"| {k.split('_')[0]} | " + " | ".join(str(row.get(str(t), row.get(t, '–'))) for t in range(1, 7)) + " |")
    w("")
    fx = roles["fixing_draft"]
    w("## Fixing in the draft")
    w("")
    w(f"{fx['fixing_lands_in_cube']} fixing lands (produce or fetch 2+ colors). Share of picks that took a fixing land "
      "when the pack had one:")
    w("")
    w("| Pick in pack | 0.60+ drafters | below 0.52 | Our model (as a 0.60+ drafter) |")
    w("|---|---|---|---|")
    for b in ("1-5", "6-10", "11+"):
        w(f"| {b} | {_mdpct(fx['take_rate_when_offered']['high'][b]['took_a_fixer'])} | "
          f"{_mdpct(fx['take_rate_when_offered']['low'][b]['took_a_fixer'])} | "
          f"{_mdpct(fx['model_vs_high_skill'][b]['model_took_fixer'])} |")
    w("")
    w("Early fixing (fixing lands taken in pack 1, picks 1-8) and results of 3+ color decks:")
    w("")
    w("| Fixers taken early | Decks | vs expected |")
    w("|---|---|---|")
    for x in fx["early_fixing_3plus_colors"]:
        w(f"| {x['fixers_taken_pack1_picks1-8']} | {x['decks']:,} | {_mdvs(x)} |")
    w("")
    w("## Where our model and strong drafters disagree")
    w("")
    d = fx["card_disagreements"]
    w(f"Held-out picks by 0.60+ drafters ({d['n_picks']:,}). Take rate = share of packs containing the card where it was taken.")
    w("")
    w("| Model takes more than strong drafters | Strong drafters | Model |")
    w("|---|---|---|")
    for x in d["model_takes_more"][:12]:
        w(f"| {x['card']} | {_mdpct(x['strong_humans_take'])} | {_mdpct(x['model_takes'])} |")
    w("")
    w("| Model takes less than strong drafters | Strong drafters | Model |")
    w("|---|---|---|")
    for x in d["model_takes_less"][:12]:
        w(f"| {x['card']} | {_mdpct(x['strong_humans_take'])} | {_mdpct(x['model_takes'])} |")
    w("")
    if model_md:
        w("## Draft model vs Cube Cobra (pick agreement)")
        w("")
        w(model_md)
    w("")
    w("## Caveats")
    w("")
    w("- 17Lands' skill bucket is partly computed from these same games, so the skill control is slightly optimistic.")
    w("- Interaction and finisher flags are rule-based (rules text + Scryfall Tagger tags); roles are hand-tagged.")
    w("- Effects are associations in observational data, not experiments.")
    return "\n".join(L)
