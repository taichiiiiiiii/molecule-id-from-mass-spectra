"""#317 RCA: which trial-1 queries have a tied adduct count inside a polarity group (engine.py line 356
`max(set(adducts), key=adducts.count)` -> winner depends on PYTHONHASHSEED)."""
import json, sys, numpy as np, pandas as pd
from collections import Counter
sm = pd.read_parquet('tc/spec/cache/spec_meta.parquet', columns=['sid', 'mode', 'adduct_ix'])
meta = pd.read_parquet(sys.argv[1])
z = np.load(sys.argv[2], allow_pickle=True)
g = z['g']
rows_per_g = Counter(g.tolist())
mode = sm['mode'].values; adi = sm['adduct_ix'].values; ssid = sm['sid'].values
out = []
for r in meta.itertuples():
    q = list(r.qidx)[:16]
    assert all(ssid[i] == r.sid for i in q)
    tied_modes = []; ways = []
    for md in (1, -1):
        a = [int(adi[i]) for i in q if mode[i] == md]
        if not a:
            continue
        c = Counter(a); best = max(c.values()); w = sum(1 for v in c.values() if v == best)
        if w > 1:
            tied_modes.append(md); ways.append(w)
    out.append(dict(gid=r.gid, n_cand=r.n_cand, rows=rows_per_g[r.gid], n_query=r.n_query, tied=bool(tied_modes), ways=ways))
d = pd.DataFrame(out)
assert (d.n_cand == d.rows).all()
t = d[d.tied]
# expected #groups whose winner differs between two independent hash seeds: 1 - prod(1/w) per mode... approx sum(1-1/w)
p_diff = t.ways.apply(lambda ws: 1 - np.prod([1 / w for w in ws]))
res = dict(n_groups=len(d), n_rows=int(d.rows.sum()), n_tied_groups=int(len(t)), n_tied_rows=int(t.rows.sum()),
           ways=Counter(tuple(w) for w in t.ways).most_common(), n_query_of_tied=Counter(t.n_query).most_common(),
           expected_diff_groups=float(p_diff.sum()), expected_diff_rows=float((p_diff * t.rows).sum()),
           n_query_dist=Counter(d.n_query).most_common())
print(json.dumps(res, default=str, indent=1))
d.to_csv('tie_groups_trial1.csv', index=False)
