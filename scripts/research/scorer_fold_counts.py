"""#347: count which scorer fold each v3 holdout truth belongs to (no scores are read).

The truth SMILES of each set goes through the kit's own identity function (`features.structure`:
RemoveStereochemistry -> TautomerEnumerator().Canonicalize -> InChIKey[:14], rdkit 2026.03.3 as in the kit)
and is looked up in the fold model's `key_folds.parquet` (scorer key -> fold_identity).  A truth whose key is
missing from key_folds is not a scorer training identity at all (the fold model never trained on it).
"""
import argparse
import json
import sys

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--rdkit', required=True, help='site dir with rdkit 2026.03.3 (the kit asserts this version)')
ap.add_argument('--kit', required=True, help='dir with kit features.py')
ap.add_argument('--key-folds', required=True)
ap.add_argument('--holdouts', default='outputs/holdouts')
ap.add_argument('--sets', default='v3_c1,v3_c2,v3_c2n,enveda_v1,rk_f1_c1')
ap.add_argument('--out', required=True)
a = ap.parse_args()
sys.path.insert(0, a.rdkit)
import rdkit  # noqa: E402
assert rdkit.__version__ == '2026.03.3', rdkit.__version__
sys.path.insert(0, a.kit)
from features import structure  # noqa: E402

kf = pd.read_parquet(a.key_folds)
kmap = dict(zip(kf.key, kf.fold_identity))
out = dict(rdkit=rdkit.__version__, key_folds_rows=len(kf), sets={})
for s in a.sets.split(','):
    t = pd.read_csv(f'{a.holdouts}/{s}/truth.csv')
    c = dict(n=len(t), by_fold={}, not_a_training_identity=0)
    for smi in t.smiles:
        f = kmap.get(structure(smi)[0])
        if f is None:
            c['not_a_training_identity'] += 1
        else:
            c['by_fold'][str(int(f))] = c['by_fold'].get(str(int(f)), 0) + 1
    out['sets'][s] = c
    print(s, c, flush=True)
json.dump(out, open(a.out, 'w'), indent=1)
