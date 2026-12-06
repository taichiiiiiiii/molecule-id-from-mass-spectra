"""#317 RCA: trial1 vs trial2 shard-0 meta (two independent processes, same args). Pre-stated prediction (H3):
fzmax differs only in groups with a tied merged-adduct count; lib_max/top_sim identical everywhere."""
import json, numpy as np, pandas as pd
a = pd.read_parquet('../lg/trial1/out/rows_0_p000_meta.parquet'); b = pd.read_parquet('t2/out/rows_0_p000_meta.parquet')
t = pd.read_csv('tie_groups_trial1.csv')
assert len(a) == len(b) == len(t)
for c in ['gid', 'sid', 'regime', 'qlib', 'n_query', 'n_cand', 'has_truth', 'truth_gen', 'n_gen']:
    assert (a[c].astype(str).values == b[c].astype(str).values).all(), c
assert [list(x) for x in a.qidx] == [list(x) for x in b.qidx]
res = {}
for c in ['fzmax', 'lib_max', 'top_sim']:
    d = np.abs(a[c].values - b[c].values); bad = d > 1e-5 + 1e-4 * np.abs(a[c].values)
    res[c] = dict(n_diff=int(bad.sum()), n_bitdiff=int((a[c].values != b[c].values).sum()), max_abs=float(d.max()),
                  diff_in_tied=int((bad & t.tied.values).sum()), diff_in_untied=int((bad & ~t.tied.values).sum()))
res['n_tied'] = int(t.tied.sum())
bad = np.abs(a.fzmax.values - b.fzmax.values) > 1e-5 + 1e-4 * np.abs(a.fzmax.values)
res['rows_in_diff_groups'] = int(t.rows.values[bad].sum())
res['untied_fzmax_max_abs'] = float(np.abs(a.fzmax.values - b.fzmax.values)[~t.tied.values].max())
print(json.dumps(res, indent=1))
