"""Phase 1 parts 1b-3: Jonathan's lane calibration, flexibility, splash."""
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize

from cubebot import config, expert, deckfeatures as dfx
from cubebot.decks import read_jsonl
from cubebot.draftmodel.data import FrozenPicks, ARENA
from cubebot.draftmodel.run import OUT
from cubebot.evaluators.context import load_or_build
from cubebot.expert_report import _kind, score_picks
from cubebot.needs import _main_lane
from cubebot.__main__ import _raw_17l

ctx = load_or_build(_raw_17l('game')); F = ctx.facts
cal = json.load(open(config.DERIVED_DIR / 'running_deck_lane_calibration.json'))
temps = {int(k): v for k, v in cal['temperature_by_pick'].items()}


def softmax(x, T_=1.0):
    e = np.exp((x - x.max()) / T_); return e / e.sum()


def skill_of(r):
    try:
        return float(r['skill'])
    except (TypeError, ValueError):
        return None


res = {}
# ---------- 1b. Jonathan: calibrated bot lane belief vs his final lane (lane-profile main lane of his deck)
D = [d for d in expert.load() if _kind(d['expansion']) == 'powered' and d['picks'] and d['decks']]
sc = score_picks(D, lambda *a: None)
runs = read_jsonl(config.DERIVED_DIR / 'runs_17lands.jsonl'); runs_by = {r['draft_id']: r for r in runs}
hits = defaultdict(lambda: [0, 0, 0, 0])
for d, pk, s, known, pack, lp in sc['rows']:
    fl = _main_lane(d['decks'][0]['maindeck'], ctx) - 1
    if fl < 0:
        continue
    k = len(pk['pool'])
    pc = softmax(np.log(np.maximum(lp, 1e-12)), temps.get(k + 1, 0.4))
    order = np.argsort(-pc); h = hits[k]
    h[0] += fl == order[0]; h[1] += fl in order[:2]; h[2] += fl in order[:3]; h[3] += 1
res['jonathan_lane_hits_top123'] = {k + 1: [round(h[i] / h[3], 3) for i in range(3)] for k, h in sorted(hits.items())
                                    if k + 1 in (1, 2, 3, 5, 8, 10, 15, 20, 30, 45)}

# ---------- 2. flexibility in early picks
names = json.loads((OUT / 'vocab.json').read_text(encoding='utf-8'))
prof = dict(ctx.lane_profile)
base = np.mean(list(prof.values()), axis=0)


def breadth(n):
    p = prof.get(n)
    if p is None:
        return np.nan
    q = p / base; q = q / q.sum(); return float(np.exp(-(q * np.log(q + 1e-12)).sum()))


powers = np.array([ctx.power(n) for n in ctx.gih]); top_tier = float(np.percentile(powers, 90))
res['top_tier_gih_threshold'] = round(top_tier, 4)
fp = FrozenPicks.load(OUT / 'picks.npz')
rng = np.random.default_rng(0)


def choice_fit(packs):
    def nll(beta):
        tot = 0.0
        for X, y in packs:
            u = X @ beta; u = u - u.max(); tot -= u[y] - np.log(np.exp(u).sum())
        return tot / len(packs)
    r = minimize(nll, np.zeros(2), method='BFGS'); se = np.sqrt(np.diag(r.hess_inv) / len(packs))
    return r.x, se


def build_packs(rows):
    out = []
    for pack, picked in rows:
        if picked not in pack:
            continue
        pw = np.array([ctx.power(n) for n in pack]); fx = np.array([breadth(n) for n in pack])
        if np.isnan(fx).any() or pw.max() >= top_tier or len(pack) < 5:
            continue
        X = np.column_stack([(pw - 0.55) / 0.03, (fx - 6.0) / 1.0])  # per 3 GIH pts; per 1 effective lane
        out.append((X, pack.index(picked)))
    return out


sel = np.flatnonzero((fp.cube == ARENA) & (fp.t < 5) & (fp.skill >= 5)); sel = rng.choice(sel, min(20000, len(sel)), replace=False)
p17 = build_packs([([names[c] for c in fp.pack(i)], names[fp.picked[i]]) for i in sel]); b17, s17 = choice_fit(p17)
pJ = build_packs([(pk['pack'], pk['picked']) for d in D for pk in d['picks'] if len(pk['pool']) < 5]); bJ, sJ = choice_fit(pJ)
res['flex_choice'] = {'units': 'logit per +3 GIH points of power, per +1 effective lane of breadth; picks 1-5, no top-tier card in pack',
                      '60plus': {'packs': len(p17), 'power': round(b17[0], 3), 'power_se': round(s17[0], 3), 'breadth': round(b17[1], 3), 'breadth_se': round(s17[1], 3)},
                      'jonathan': {'packs': len(pJ), 'power': round(bJ[0], 3), 'power_se': round(sJ[0], 3), 'breadth': round(bJ[1], 3), 'breadth_se': round(sJ[1], 3)}}
dk = [str(k)[4:] for k in fp.draft_keys]
first = defaultdict(list)
for i in np.flatnonzero((fp.cube == ARENA) & (fp.t < 5)):
    first[fp.draft[i]].append(names[fp.picked[i]])
X, y, w, sk = [], [], [], []
for d, cards in first.items():
    r = runs_by.get(dk[d])
    s_ = skill_of(r) if r else None
    if r is None or s_ is None or len(cards) < 4:
        continue
    br = [breadth(n) for n in cards]
    if np.isnan(br).any():
        continue
    X.append([1.0, np.mean(br), np.mean([ctx.power(n) for n in cards]), s_]); y.append(r['wins'] / r['games']); w.append(r['games']); sk.append(s_)
X, y, w, sk = np.array(X), np.array(y), np.array(w, float), np.array(sk)


def wls(Xm, yv, wv):
    W = np.sqrt(wv)[:, None]; b, *_ = np.linalg.lstsq(Xm * W, yv * W[:, 0], rcond=None)
    r_ = yv * W[:, 0] - (Xm * W) @ b; s2 = r_ @ r_ / (len(yv) - Xm.shape[1]); cov = s2 * np.linalg.pinv((Xm * W).T @ (Xm * W))
    return b, np.sqrt(np.diag(cov))


pay = {}
for g, m in (('all', np.ones(len(y), bool)), ('60plus', sk >= 0.60)):
    b, se = wls(X[m], y[m], w[m])
    pay[g] = {'runs': int(m.sum()), 'pts_per_lane_of_breadth': round(b[1] * 100, 2),
              'ci90': [round((b[1] - 1.645 * se[1]) * 100, 2), round((b[1] + 1.645 * se[1]) * 100, 2)],
              'breadth_sd': round(float(X[m][:, 1].std()), 2)}
res['flex_payoff'] = pay

# ---------- 3. splash
def splash_sources(r):
    m = dfx.mana_report(r['maindeck'], F); sp = set(r.get('splash_colors') or '') - set(r.get('main_colors') or '')
    return min((m.sources.get(c, 0.0) for c in sp), default=None)


bins = [(0, 2.5, '0-2'), (2.5, 3.5, '3'), (3.5, 4.5, '4'), (4.5, 5.5, '5'), (5.5, 99, '6+')]
spl = {}
for g, f_ in (('all', lambda r: True), ('60plus', lambda r: (skill_of(r) or 0) >= 0.6)):
    pool = [r for r in runs if r.get('games') and f_(r)]
    nos = [r for r in pool if not r.get('splash_colors')]
    tab = []
    for a, b_, lab in bins:
        sub = [r for r in pool if r.get('splash_colors') and (s := splash_sources(r)) is not None and a <= s < b_]
        if sub:
            tab.append({'sources': lab, 'decks': len(sub), 'game_wr': round(float(np.average([r['wins'] / r['games'] for r in sub], weights=[r['games'] for r in sub])), 4)})
    spl[g] = {'no_splash_wr': round(float(np.average([r['wins'] / r['games'] for r in nos], weights=[r['games'] for r in nos])), 4),
              'no_splash_decks': len(nos), 'by_sources': tab}
res['splash_by_sources'] = spl
fate = Counter()
for i in np.flatnonzero((fp.cube == ARENA) & (fp.t < 8)):
    n = names[fp.picked[i]]
    if n not in F or F[n].is_land or not F[n].pips or ctx.power(n) < top_tier:
        continue
    r = runs_by.get(dk[fp.draft[i]])
    if r is None:
        continue
    cs = set(F[n].pips); main = set(r.get('main_colors') or ''); sp = set(r.get('splash_colors') or '')
    if cs <= main:
        fate['in a main color'] += 1
    elif n in r['maindeck']:
        fate['played as splash' if cs & sp else 'played (other)'] += 1
    else:
        fate['not played'] += 1
res['early_top_tier_picks_1_8_fate'] = dict(fate)
duals = {n for n, f in F.items() if f.is_land and len(set(f.produces) & set('WUBRG')) >= 2}
seen_p, taken_p, n_p = Counter(), Counter(), Counter()
for i in rng.choice(np.flatnonzero(fp.cube == ARENA), 300000, replace=False):
    r = runs_by.get(dk[fp.draft[i]])
    if r is None or len(r.get('main_colors') or '') != 2:
        continue
    main = set(r['main_colors']); pk_ = int(fp.pick_no[i])
    on = [names[c] for c in fp.pack(i) if names[c] in duals and len(set(F[names[c]].produces) & main) >= 2]
    n_p[pk_] += 1; seen_p[pk_] += bool(on); taken_p[pk_] += names[fp.picked[i]] in on
res['on_color_duals_by_pick'] = {p: {'packs_with_one': round(seen_p[p] / n_p[p], 3), 'taken': round(taken_p[p] / n_p[p], 3)}
                                 for p in sorted(n_p) if n_p[p] > 500}
json.dump(res, open(config.DERIVED_DIR / 'running_deck_phase1.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
