"""#347: label-free count of what the sanpier-kit scorer's softmax denominator contains.

For the fold-k scorer (kit `train.py`, `train_stage`, holdout stage) every training query sees
  * in-batch columns: the other (batch_size - 1) positives of a uniform batch of training identities
  * hard negatives: `hard_negatives` draws from `hard_pools(..., negative_pool)` (same formula first,
    then nearest neutral mass; only training identities).
This script counts, on a fixed random sample of training queries, how many of those columns lie in the
query's +-ppm neutral-mass window (the competition's candidate definition) and how many share its formula.
It also counts the size of the +-ppm window inside the training identities.  No holdout truth, no model,
no score is read: it only describes the training-time negatives (lesson L3: check the mechanism before
the design).

The hard-pool construction is a line-for-line copy of kit `hard_pools` for the sampled queries (the kit
function builds pools for every allowed identity; the copy restricts the loop to the sample and is
checked against the kit function on a small allowed set in the self-test).
"""
import argparse
import collections
import hashlib
import json
import sys

import numpy as np
import pandas as pd


def kit_pool(i, groups, formulas, mass_values, order, masses, count):
    """Body of kit hard_pools for one identity i (same code, same tie-break)."""
    same = [j for j in groups[formulas[i]] if j != i]
    pos = int(np.searchsorted(masses, mass_values[i]))
    nearby = order[max(0, pos - count):min(len(order), pos + count + 1)].tolist()
    nearby.sort(key=lambda j: (abs(mass_values[j] - mass_values[i]), j))
    seen = {int(i)}
    out = []
    for j in same + nearby:
        if j not in seen:
            seen.add(j)
            out.append(j)
        if len(out) >= count:
            break
    return np.asarray(out, np.int64)


def prepare(mol, allowed):
    allowed = np.asarray(allowed)
    groups = collections.defaultdict(list)
    formulas = mol.formula.values
    mass_values = mol.mass.values
    for i in allowed:
        groups[formulas[i]].append(int(i))
    order = allowed[np.argsort(mass_values[allowed], kind='stable')]
    return groups, formulas, mass_values, order, mass_values[order]


def count(mol, allowed, queries, cfg, ppm, seed):
    groups, formulas, mass_values, order, masses = prepare(mol, allowed)
    rng = np.random.default_rng(seed)
    B, H, P = cfg['batch_size'], cfg['hard_negatives'], cfg['negative_pool']
    rows = []
    for i in queries:
        m = mass_values[i]
        tol = m * ppm * 1e-6
        lo = np.searchsorted(masses, m - tol, 'left')
        hi = np.searchsorted(masses, m + tol, 'right')
        win = hi - lo - 1  # training identities in the window, excluding the query itself
        pool = kit_pool(i, groups, formulas, mass_values, order, masses, P)
        pool_in = np.abs(mass_values[pool] - m) <= tol
        pool_sf = formulas[pool] == formulas[i]
        others = rng.choice(allowed[allowed != i], B - 1, replace=False)
        ib_in = np.abs(mass_values[others] - m) <= tol
        hard = rng.choice(pool, H, replace=len(pool) < H)
        hard_in = np.abs(mass_values[hard] - m) <= tol
        rows.append((win, len(pool), pool_in.sum(), pool_sf.sum(), ib_in.sum(), hard_in.sum()))
    a = np.asarray(rows, np.float64)
    q = lambda x: [float(np.percentile(x, p)) for p in (10, 25, 50, 75, 90)]
    return dict(
        n_queries=len(queries), ppm=ppm, seed=seed,
        window_train_identities_pct10_25_50_75_90=q(a[:, 0]),
        share_window_ge_pool=float((a[:, 0] >= P).mean()),
        pool_size_median=float(np.median(a[:, 1])),
        pool_in_window_mean=float(a[:, 2].mean()), pool_in_window_pct10_50_90=[q(a[:, 2])[i] for i in (0, 2, 4)],
        pool_same_formula_mean=float(a[:, 3].mean()),
        inbatch_negatives_per_query=B - 1, inbatch_in_window_mean=float(a[:, 4].mean()),
        inbatch_in_window_share=float(a[:, 4].sum() / ((B - 1) * len(queries))),
        hard_negatives_per_query=H, hard_in_window_mean=float(a[:, 5].mean()),
        denominator_columns=B - 1 + H,
        denominator_in_window_share=float((a[:, 4].sum() + a[:, 5].sum()) / ((B - 1 + H) * len(queries))),
    )


def self_test(mol):
    sys.path.insert(0, ARGS.kit)
    import train as kit  # kit train.py (imports torch; only hard_pools is used)
    allowed = np.sort(np.random.default_rng(0).choice(len(mol), 3000, replace=False))
    ref = kit.hard_pools(mol, allowed, 128)
    groups, formulas, mass_values, order, masses = prepare(mol, allowed)
    for i in allowed[:300]:
        got = kit_pool(i, groups, formulas, mass_values, order, masses, 128)
        assert np.array_equal(got, ref[int(i)]), i
    return 'ok (300 pools equal to kit hard_pools)'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True, help='kit work dir with molecules.parquet')
    ap.add_argument('--key-folds', required=True, help='models/fold<k>/key_folds.parquet')
    ap.add_argument('--config', required=True, help='models/fold<k>/config_used.json')
    ap.add_argument('--kit', required=True, help='dir with kit train.py (self-test)')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--n', type=int, default=5000)
    ap.add_argument('--ppm', type=float, default=10.0)
    ap.add_argument('--out', required=True)
    ARGS = ap.parse_args()
    mol = pd.read_parquet(f'{ARGS.cache}/molecules.parquet')
    kf = pd.read_parquet(ARGS.key_folds)
    fmap = dict(zip(kf.key, kf.fold_identity))
    fv = np.array([fmap[k] for k in mol.key.values])
    cfg = json.load(open(ARGS.config))
    # kit internal split restricted to kept identities (same rule as scorer_own/train_fold.py)
    keep = np.where(fv != ARGS.fold)[0]
    keys = mol.key.values
    order = sorted(keep, key=lambda i: hashlib.sha256((str(cfg['seed']) + keys[i]).encode()).hexdigest())
    nv = max(2, int(len(keep) * cfg['val_fraction']))
    train_ids = np.sort(np.asarray(order[nv:]))
    queries = np.random.default_rng(0).choice(train_ids, ARGS.n, replace=False)
    res = dict(fold=ARGS.fold, train_identities=int(len(train_ids)),
               config={k: cfg[k] for k in ('batch_size', 'hard_negatives', 'negative_pool', 'temperature')},
               self_test=self_test(mol), counts=count(mol, train_ids, queries, cfg, ARGS.ppm, seed=1))
    json.dump(res, open(ARGS.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))
