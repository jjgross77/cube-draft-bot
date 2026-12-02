"""Head-to-head report: ours_needs vs Cube Cobra pods (data/derived/evaluators/pods_h2h) -> docs/h2h_cubecobra.md."""
import json, numpy as np
from collections import Counter
from cubebot.evaluators import cohesion
from cubebot.evaluators.context import load_or_build
from cubebot.__main__ import _raw_17l
ctx = load_or_build(_raw_17l('game'))
E = str(__import__('cubebot.config', fromlist=['x']).DERIVED_DIR / 'evaluators' / 'pods_h2h') + '/'
def load(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
M = [('castability > 0.15', lambda s: s['health']['shortfall'] > 0.15), ('4+ colors', lambda s: s['health']['colors'] >= 4),
     ('half-built (synergy decks)', lambda s: s['health'].get('half_built', 0) > 0), ('no finisher', lambda s: s['health']['finisher'] == 0),
     ('interaction < 5', lambda s: s['health']['interaction'] < 5), ('goldfish gate fail', lambda s: not s['gate_pass'])]
def diff_ci(a, b):  # per-pod paired values -> mean diff, 90% CI
    d = np.array(a) - np.array(b); m = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d)); return m, m - 1.645 * se, m + 1.645 * se
out = ['# Head-to-head: our bot (ours_needs, lambda 0.5) vs Cube Cobra\'s bot', '',
       'Pods of 8, 300 seeds per cube. Both bots\' pools are built by our deck builder, so this isolates drafting.',
       '"Full tables": 8 x ours vs 8 x Cube Cobra on the same seeds (same opening packs per seat). "Mixed": the two bots',
       'alternate seats at one table. Rates are per deck; differences are per-pod paired (ours - Cube Cobra) with 90% CIs.',
       'Predicted win rate comes from our outcome model (17Lands-trained), which is also the deck builder\'s value source:',
       'treat it as favouring our own notion of a good deck.', '']
builder_issue = Counter()
for cube in ('arena', 'lsv', 'synergy'):
    for mode in ('full', 'mixed'):
        if mode == 'full':
            A = {r['seed']: r['seats'] for r in load(E + f'{cube}_ours_needs.jsonl')}
            B = {r['seed']: r['seats'] for r in load(E + f'{cube}_cubecobra.jsonl')}
            seeds = sorted(A.keys() & B.keys()); get = lambda sd: (A[sd], B[sd])
        else:
            R = {r['seed']: r['seats'] for r in load(E + f'{cube}_ours_needs+cubecobra.jsonl')}
            seeds = sorted(R); get = lambda sd: ([s for s in R[sd] if s['bot'] == 'ours_needs'], [s for s in R[sd] if s['bot'] == 'cubecobra'])
        out += [f'## {cube} - {"full tables" if mode == "full" else "mixed tables"} ({len(seeds)} pods)', '',
                '| metric | ours | Cube Cobra | ours - CC (90% CI) |', '|---|---|---|---|']
        pa = [np.mean([s['score'] for s in get(sd)[0]]) for sd in seeds]; pb = [np.mean([s['score'] for s in get(sd)[1]]) for sd in seeds]
        m, lo, hi = diff_ci(pa, pb)
        out.append(f'| predicted win rate | {np.mean(pa):.4f} | {np.mean(pb):.4f} | {m*100:+.2f} pts [{lo*100:+.2f}, {hi*100:+.2f}] |')
        for name, f in M:
            ra = [np.mean([f(s) for s in get(sd)[0]]) for sd in seeds]; rb = [np.mean([f(s) for s in get(sd)[1]]) for sd in seeds]
            m, lo, hi = diff_ci(ra, rb)
            out.append(f'| {name} | {np.mean(ra):.1%} | {np.mean(rb):.1%} | {m*100:+.1f} pp [{lo*100:+.1f}, {hi*100:+.1f}] |')
        out.append('')
        for side, bot in ((0, 'ours_needs'), (1, 'cubecobra')):
            for sd in seeds:
                for s in get(sd)[side]:
                    if s['health'].get('half_built', 0) > 0 and s.get('pool'):
                        pool = Counter(s['pool'])
                        fixable = cohesion.half_built(dict(pool), ctx) < s['health']['half_built']
                        builder_issue[(cube, bot, 'pool has the missing piece' if fixable else 'pool lacks it too')] += 1
out += ['## Where half-built decks come from', '', 'For each half-built deck: is the drafted pool itself still half-built (a drafting gap), or does the pool hold the missing piece (the builder left it out)?', '',
        '| cube | bot | pool has the missing piece | pool lacks it too |', '|---|---|---|---|']
for cube in ('arena', 'lsv', 'synergy'):
    for bot in ('ours_needs', 'cubecobra'):
        out.append(f'| {cube} | {bot} | {builder_issue[(cube, bot, "pool has the missing piece")]} | {builder_issue[(cube, bot, "pool lacks it too")]} |')
open('docs/h2h_cubecobra.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print('\n'.join(out))
