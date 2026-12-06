"""#317 RCA: per tied adduct set -> groups/rows, trial1 vs trial2 flips, and the H3 cell bound for the v1 run."""
import json, numpy as np, pandas as pd
from collections import Counter, defaultdict
sm = pd.read_parquet('tc/spec/cache/spec_meta.parquet', columns=['mode', 'adduct_ix'])
a = pd.read_parquet('../lg/trial1/out/rows_0_p000_meta.parquet'); b = pd.read_parquet('t2/out/rows_0_p000_meta.parquet')
z = np.load('../lg/trial1/out/rows_0_p000.npz', allow_pickle=True); X = z['X']; g = z['g']; F = [str(f) for f in z['features']]
DEP = [f for f in F if f.startswith(('fz', 'fp_', 'el_')) and f not in ('fz_single', 'fz_single_gap', 'fp_bits')] + \
      ['lib_x_fz', 'ap_x_fz', 'agree_lib', 'agree_ap', 'fr_x_fz', 'gen_rank_fz']
di = [F.index(f) for f in DEP]
mode = sm['mode'].values; adi = sm['adduct_ix'].values
flip = np.abs(a.fzmax.values - b.fzmax.values) > 0
sets = defaultdict(lambda: dict(groups=[], rows=0, flipped_t2=0, nz_cells=0))
for i, r in enumerate(a.itertuples()):
    q = list(r.qidx)[:16]; key = []
    for md in (1, -1):
        al = [int(adi[j]) for j in q if mode[j] == md]
        if not al: continue
        c = Counter(al); best = max(c.values()); tied = sorted(k for k, v in c.items() if v == best)
        if len(tied) > 1: key.append((md, tuple(tied)))
    if not key: continue
    k = str(key); s = sets[k]; s['groups'].append(int(r.gid)); s['rows'] += int(r.n_cand); s['flipped_t2'] += int(flip[i])
    s['nz_cells'] += int((np.abs(X[g == r.gid][:, di]) > 1e-5).sum())
out = dict(n_dep_cols=len(DEP), dep_cols=DEP, max_cells_all_tied=int(sum(s['nz_cells'] for s in sets.values())),
           hard_bound=int(sum(s['rows'] for s in sets.values()) * len(DEP)), sets=dict(sets))
print(json.dumps(out, indent=1))
