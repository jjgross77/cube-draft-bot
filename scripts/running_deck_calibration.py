"""Phase 1, part 1: lane-belief calibration."""
import json, numpy as np, torch
from collections import defaultdict
from cubebot import config
from cubebot.draftmodel import train as T
from cubebot.draftmodel.bot import load_model
from cubebot.draftmodel.data import FrozenPicks, SPLIT_TEST, ARENA
from cubebot.draftmodel.run import OUT, HIGH_SKILL_BIN
from cubebot.evaluators.context import load_or_build
from cubebot.__main__ import _raw_17l
ctx = load_or_build(_raw_17l('game'))
model, ids, _, device = load_model(OUT)
fp = FrozenPicks.load(OUT / 'picks.npz'); names = json.loads((OUT / 'vocab.json').read_text(encoding='utf-8'))
z = np.load(config.DERIVED_DIR / 'lane_membership.npz')
final = {}
for k, v in zip(z['arena_keys'], z['arena']):
    d = str(k).split(':')[0]
    if v.sum() > 0 and d not in final: final[d] = int(np.argmax(v))
K = z['arena'].shape[1]
prof = np.zeros((len(names), K))
for i, n in enumerate(names):
    p = ctx.lane_profile.get(n)
    if p is not None and not (n in ctx.facts and ctx.facts[n].is_land): prof[i] = p
base = prof[prof.sum(1) > 0].mean(0)
dk = np.array([str(k)[4:] for k in fp.draft_keys])
sel_d = [d for d in range(len(dk)) if dk[d] in final]
rng = np.random.default_rng(0)
ix = T.build_index(fp)
mask = (fp.cube == ARENA) & (fp.split == SPLIT_TEST) & np.isin(fp.draft, np.array([d for d in sel_d], dtype=fp.draft.dtype))
drafts = np.unique(fp.draft[mask]); drafts = rng.choice(drafts, min(3000, len(drafts)), replace=False)
sel = np.flatnonzero(np.isin(fp.draft, drafts) & (fp.cube == ARENA))
lp_all, logits_all = [], []
model.eval()
with torch.no_grad():
    for s in range(0, len(sel), 4096):
        part = sel[s:s + 4096]; b = T.collate(fp, ix, part, device, skill_override=HIGH_SKILL_BIN)
        _, ll = model(b); logits_all.append(ll.float().cpu().numpy())
L = np.concatenate(logits_all)
t = fp.t[sel]; fl = np.array([final[dk[d]] for d in fp.draft[sel]]); skill = fp.skill[sel]
# pool-based lane pointer: summed lift of pool cards
pool_vec = np.zeros((len(sel), K))
for r, i in enumerate(sel):
    pc = fp.pool_cards[ix.pool_lo[i]:ix.pool_lo[i] + ix.pool_n[i]]
    if len(pc): pool_vec[r] = (prof[pc] / np.maximum(base, 1e-9)).sum(0)
def topk_hit(scores, k): return np.mean([fl[r] in np.argsort(-scores[r])[:k] for r in range(len(fl))]) if len(fl) else np.nan
def softmax(x, T_=1.0):
    e = np.exp((x - x.max(1, keepdims=True)) / T_); return e / e.sum(1, keepdims=True)
out = {'drafts': int(len(drafts)), 'picks': int(len(sel)), 'by_pick': {}}
P = softmax(L)
for grp, gm in (('all', np.ones(len(sel), bool)), ('60+', skill >= 5)):
    rows = []
    for k in range(45):
        m = gm & (t == k)
        if m.sum() < 50: continue
        sc_pool = pool_vec[m]; sc_bot = P[m]; f = fl[m]
        hp = [np.mean([f[r] in np.argsort(-sc_pool[r])[:kk] for r in range(len(f))]) if k > 0 else np.nan for kk in (1, 2, 3)]
        hb = [np.mean([f[r] in np.argsort(-sc_bot[r])[:kk] for r in range(len(f))]) for kk in (1, 2, 3)]
        pf = sc_bot[np.arange(len(f)), f]
        rows.append({'pick': k + 1, 'n': int(m.sum()), 'pool_top1': round(hp[0], 3), 'pool_top2': round(hp[1], 3), 'pool_top3': round(hp[2], 3),
                     'bot_top1': round(hb[0], 3), 'bot_top2': round(hb[1], 3), 'bot_top3': round(hb[2], 3), 'bot_p_final_mean': round(float(pf.mean()), 3)})
    out['by_pick'][grp] = rows
# calibration (reliability) over all picks, 10 bins, and per-pick temperature
pr = P.ravel(); hit = (np.arange(K)[None, :] == fl[:, None]).ravel()
bins = np.linspace(0, 1, 11); rel = []
for a, b_ in zip(bins[:-1], bins[1:]):
    m = (pr >= a) & (pr < b_)
    if m.sum(): rel.append({'bin': f'{a:.1f}-{b_:.1f}', 'n': int(m.sum()), 'predicted': round(float(pr[m].mean()), 3), 'observed': round(float(hit[m].mean()), 3)})
out['reliability'] = rel
temps = {}
for k in range(45):
    m = t == k
    if m.sum() < 100: continue
    best = min(np.linspace(0.3, 3.0, 28), key=lambda T_: -np.log(softmax(L[m], T_)[np.arange(m.sum()), fl[m]] + 1e-12).mean())
    temps[k + 1] = round(float(best), 2)
out['temperature_by_pick'] = temps
m5 = t == 4; out['surprise_switch_rate_pick5'] = round(float((P[m5][np.arange(m5.sum()), fl[m5]] < 0.1).mean()), 3)
m5h = (t == 4) & (skill >= 5); out['surprise_switch_rate_pick5_60plus'] = round(float((P[m5h][np.arange(m5h.sum()), fl[m5h]] < 0.1).mean()), 3)
json.dump(out, open(config.DERIVED_DIR / 'running_deck_lane_calibration.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('drafts', 'picks', 'surprise_switch_rate_pick5', 'surprise_switch_rate_pick5_60plus', 'temperature_by_pick')}))
for grp in ('all', '60+'):
    for r in out['by_pick'][grp]:
        if r['pick'] in (1, 2, 3, 5, 8, 10, 15, 16, 20, 25, 30, 35, 45): print(grp, r)
print(out['reliability'])
np.savez(config.DERIVED_DIR / 'rd_lane_logits.npz', L=L, t=t, fl=fl, skill=skill, pool_vec=pool_vec)
# calibrated with per-pick temperature
Pc = np.zeros_like(P)
for k in range(45):
    m = t == k
    if m.any(): Pc[m] = softmax(L[m], temps.get(k + 1, 0.4))
pr = Pc.ravel(); rel = []
for a, b_ in zip(bins[:-1], bins[1:]):
    m = (pr >= a) & (pr < b_)
    if m.sum(): rel.append((f'{a:.1f}-{b_:.1f}', int(m.sum()), round(float(pr[m].mean()), 3), round(float(hit[m].mean()), 3)))
print('calibrated reliability', rel)
for kk in (5, 10, 15):
    m = t == kk - 1; pf = Pc[m][np.arange(m.sum()), fl[m]]
    print(f'calibrated: pick {kk} P(final) mean {pf.mean():.3f}; final lane had P<0.1: {np.mean(pf < 0.1):.3f}; P<0.05: {np.mean(pf < 0.05):.3f}')
