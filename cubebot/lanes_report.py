"""Static HTML report for lanes.json (no external assets except Scryfall card links)."""

from __future__ import annotations

import html
import urllib.parse
from pathlib import Path

CSS = """
:root{--bg:#f7f6f3;--panel:#fff;--ink:#1d1d1f;--muted:#66666d;--line:#e3e1dc;--accent:#2f5fd0;--bar:#9db4e8;--good:#15803d;--bad:#b91c1c}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--panel:#1e1e21;--ink:#ececef;--muted:#9a9aa2;--line:#333338;--accent:#8fb0ff;--bar:#3d5a9e;--good:#4ade80;--bad:#f87171}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14.5px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 80px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 10px}
.muted{color:var(--muted)}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin:12px 0}
.lane h3{margin:0;font-size:16px}.pill{display:inline-block;font-size:12px;border:1px solid var(--line);border-radius:999px;padding:1px 9px;margin-left:6px;color:var(--muted)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:760px){.grid{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:3px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.bars{display:flex;gap:3px;align-items:flex-end;height:46px}.bars div{flex:1;background:var(--bar);border-radius:3px 3px 0 0;position:relative;min-height:1px}
.bars span{position:absolute;bottom:-17px;left:0;right:0;text-align:center;font-size:10.5px;color:var(--muted)}
.curve{padding-bottom:18px}a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
.desc{font-size:12.5px;color:var(--muted);margin:6px 0 8px}.scroll{overflow-x:auto}
.kv{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px}.kv b{font-variant-numeric:tabular-nums}
.up{color:var(--good)}.down{color:var(--bad)}
"""


def _e(s) -> str:
    return html.escape(str(s))


def _card(name: str) -> str:
    url = "https://scryfall.com/search?q=" + urllib.parse.quote(f'!"{name}"')
    return f'<a href="{url}" target="_blank" rel="noopener">{_e(name)}</a>'


def _pct(x, d=1) -> str:
    return "–" if x is None else f"{x * 100:.{d}f}%"


def _curve(c: dict) -> str:
    mx = max(c.values()) or 1
    bars = "".join(f'<div style="height:{v / mx * 100:.0f}%" title="{_e(k)}: {v}"><span>{_e(k[3:])}</span></div>'
                   for k, v in c.items())
    return f'<div class="curve"><div class="bars">{bars}</div></div>'


def _cards_table(rows: list[dict]) -> str:
    if not rows:
        return '<p class="muted">Too few decks.</p>'
    body = "".join(f"<tr><td>{_card(r['card'])}</td><td class=num>{r['lift']:.1f}×</td>"
                   f"<td class=num>{_pct(r['in_lane_rate'], 0)}</td><td class=num>{_pct(r['base_rate'], 0)}</td></tr>"
                   for r in rows[:12])
    return ("<table><tr><th>Card</th><th class=num>Lift</th><th class=num>In lane</th><th class=num>All decks</th></tr>"
            f"{body}</table>")


def _colors(h: dict) -> str:
    return ", ".join(f"{_e(k)} {_pct(v, 0)}" for k, v in list(h.items())[:6])


def _lane(lane: dict, base: dict) -> str:
    s = lane["share"]
    res = lane["results_17lands_top_lane"]
    wr = res.get("game_win_rate")
    delta = "" if wr is None else (
        f' <span class="{"up" if wr >= base["game_win_rate"] else "down"}">'
        f'({(wr - base["game_win_rate"]) * 100:+.1f} pts vs all)</span>')
    skill = "".join(f"<tr><td>{_e(g)}</td><td class=num>{v['decks']}</td><td class=num>{_pct(v['game_win_rate'])}</td>"
                    f"<td class=num>{v['mean_run_wins']:.2f}</td></tr>" for g, v in (res.get("by_skill") or {}).items())
    skill_tbl = ("<table><tr><th>Drafter win rate</th><th class=num>Decks</th><th class=num>Game WR</th>"
                 f"<th class=num>Avg wins</th></tr>{skill}</table>") if skill else ""
    shared = ", ".join(_card(c) for c in lane.get("shared_top_cards", [])[:8]) or "none in both top-15 lists"
    return f"""
<section class="panel lane" id="lane-{lane['rank']}">
  <h3>{lane['rank']}. {_e(lane['name'])}<span class="pill">{_e(lane['cube_presence'])}</span></h3>
  <div class="desc">Defined by: {_e('; '.join(lane['descriptors'][:6]))}</div>
  <div class="kv">
    <span>Share of Arena decks <b>{_pct(s['arena_17lands'])}</b></span>
    <span>Share of LSVCube decks <b>{_pct(s['lsvcube'])}</b></span>
    <span>Strongest lane of: Arena <b>{lane['top_lane_decks']['arena_17lands']}</b>,
      LSV <b>{lane['top_lane_decks']['lsvcube']}</b> decks</span>
    <span>≥40% of the deck: Arena <b>{lane['high_membership_decks']['arena_17lands']}</b>,
      LSV <b>{lane['high_membership_decks']['lsvcube']}</b></span>
  </div>
  <p style="margin:8px 0 4px">Key cards in both cubes: {shared}</p>
  <div class="grid">
    <div><h4>Arena Powered Cube (17Lands)</h4>{_cards_table(lane['top_cards']['arena_17lands'])}
      <p class="muted" style="font-size:12.5px">Colors: {_colors(lane['colors']['arena_17lands'])}</p>
      <div class="muted" style="font-size:12px">Nonland cards per mana value</div>{_curve(lane['curve']['arena_17lands'])}</div>
    <div><h4>LSVCube (Cube Cobra)</h4>{_cards_table(lane['top_cards']['lsvcube'])}
      <p class="muted" style="font-size:12.5px">Colors: {_colors(lane['colors']['lsvcube'])}</p>
      <div class="muted" style="font-size:12px">Nonland cards per mana value</div>{_curve(lane['curve']['lsvcube'])}</div>
  </div>
  <h4 style="margin-bottom:4px">17Lands results for decks whose strongest lane is this one</h4>
  <div class="kv"><span>Decks <b>{res.get('decks', 0)}</b></span><span>Game win rate <b>{_pct(wr)}</b>{delta}</span>
    <span>vs expected from card power + skill <b>{_vs(res)}</b></span>
    <span>Avg wins per run <b>{res.get('mean_run_wins', '–')}</b></span><span>Trophy (7 wins) <b>{_pct(res.get('trophy_rate'))}</b></span></div>
  <div class="scroll" style="margin-top:6px">{skill_tbl}</div>
</section>"""


def _vs(res: dict) -> str:
    if res.get("vs_expected_pts") is None:
        return "–"
    v, se = res["vs_expected_pts"], res["vs_expected_se_pts"]
    cls = "up" if v > 2 * se else "down" if v < -2 * se else ""
    return f'<span class="{cls}">{v:+.1f} ± {se:.1f} pts</span>'


def _ols_table(model: dict) -> str:
    rows = "".join(f"<tr><td>{_e(k)}</td><td class=num>{v['beta']:+.4f}</td><td class=num>{v['se']:.4f}</td>"
                   f"<td class=num>{v['t']}</td></tr>" for k, v in model["coef"].items())
    return (f"<table><tr><th>Term</th><th class=num>Coef.</th><th class=num>Robust SE</th><th class=num>t</th></tr>{rows}</table>"
            f'<p class="muted" style="font-size:12.5px">n = {model["n"]}, R² = {model["r2"]}</p>')


def _terciles(rows: list[dict]) -> str:
    head = "<tr><th>Card power</th><th class=num>Spread</th><th class=num>Mixed</th><th class=num>Focused</th></tr>"
    body = "".join("<tr><td>" + _e(r["power"]) + "</td>" + "".join(
        f"<td class=num>{_pct(r[c]['mean'])} <span class=muted>({r[c]['n']})</span></td>" for c in ("spread", "mixed", "focused"))
        + "</tr>" for r in rows)
    return f"<table>{head}{body}</table>"


def render(result: dict) -> str:
    m = result["method"]
    f = result["lane_focus_vs_card_power"]
    base = result["baseline_17lands"]
    lanes_ = result["lanes"]
    for i, lane in enumerate(lanes_, 1):
        lane["rank"] = i
    toc = "".join(f'<li><a href="#lane-{l["rank"]}">{_e(l["name"])}</a> <span class="muted">'
                  f'({_pct(l["share"]["arena_17lands"])} Arena / {_pct(l["share"]["lsvcube"])} LSV)</span></li>'
                  for l in lanes_)
    one = result["only_in_one_cube"]
    one_html = ("<p>No lane is specific to one cube: every lane's share is within a factor of two between the cubes. "
                "Listed here are lanes below 2% in either cube.</p><ul>" + "".join(f"<li>{_e(o['name'])}: {_e(o['presence'])} "
                                 f"({_pct(o['share']['arena_17lands'])} Arena, {_pct(o['share']['lsvcube'])} LSV)</li>"
                                 for o in one) + "</ul>") if one else \
        "<p>Every lane holds at least 2% of decks in both cubes. Some are much more common in one cube; compare the shares above.</p>"
    st = m["stability_bootstrap_ari"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Cube Lanes</title><style>{CSS}</style></head>
<body><main>
<h1>Cube lanes: Arena Powered Cube and LSVCube</h1>
<p class="muted">{m['fit_decks']['arena_17lands_sample']:,} sampled 17Lands Powered Cube runs + {m['fit_decks']['lsvcube']:,} LSVCube decks,
described only by what their cards do (no colors, no card names). Lane names are provisional, generated from each lane's
tags and top cards.</p>

<section class="panel">
<h2 style="margin-top:0">Does lane focus beat a pile of good cards?</h2>
<p>{_e(f['summary'])}</p>
<div class="grid"><div><h4>Game win rate model</h4>{_ols_table(f['game_win_rate_model'])}</div>
<div><h4>Game win rate by card power and lane focus</h4>{_terciles(f['terciles_game_win_rate'])}
<p class="muted" style="font-size:12.5px">Card power and concentration correlate at r = {f['correlation_power_concentration']}.
Card power: {_e(f['card_power'])}. Concentration: {_e(f['concentration'])}.</p></div></div>
</section>

<h2>Lanes</h2>
<ol>{toc}</ol>
<h2>Lanes found mainly in one cube</h2>
{one_html}
{''.join(_lane(l, base) for l in lanes_)}

<h2>Method</h2>
<section class="panel" style="font-size:13.5px">
<p>Each of {m['cards']} cards gets a color-neutral sentence embedding of its rules text (name and colored mana symbols removed),
which is clustered into {m['card_functions']} card functions. Decks are counts of those functions plus Scryfall Tagger tags,
card types and mana values over their nonland cards. {_e(m['model'])}, k = {m['k']}.</p>
<p>Stability (bootstrap adjusted Rand index of hard assignments): NMF {st['nmf']}, k-means {st['kmeans']},
NMF vs k-means agreement {st['nmf_vs_kmeans_agreement']}. NMF stays stable up to k ≈ 16 and drops sharply from k = 18,
so the report uses k = {m['k']}.</p>
<p>All 17Lands decks: game win rate {_pct(base['game_win_rate'])}, average {base['mean_run_wins']} wins per run.</p>
</section>
</main></body></html>"""


def write_report(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(result), encoding="utf-8")
