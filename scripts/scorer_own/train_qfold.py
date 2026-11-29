"""Issue #352: the query-fold-safe own scorer (one model). Copy of #314 train_fold.py (sha256 030ec63b…, kept in
workspace/casmi_daily/backup_314_wt_scorer) with ONE added mode, `--fold q`, and an `audit` command; every other line
is unchanged (the full diff is in docs/research/s3-ownscorer-prereg.md; tests/test_ownsc_family.py pins the kit patches).

  * --fold q: kit molecules whose key is in ownsc_family.query_exclusion_keys(TC split, structures) -- the structures of
    TC split folds np, nplib, syn, plusk, twin (= FPNet A' --holdout) with raw and canonical keys plus aliases -- are
    removed from training, internal validation and refit (same rule as --fold k).
  * audit --fold q: build the Data object only, write fold_audit.json / key_folds.parquet / excluded_keys.txt, no training.

Original #314 docstring:
Own training of the sanpier/casmi-spectrum-model-v1 scorer (popwenman scorer-train-v80 recipe) as fold models.

Recipe = popwenman/casmi26-scorer-train-v80: kit config.json verbatim, epochs 80, patience 4, holdout/refit
budgets that never bind, prepare.py alias fix (normalized_smiles). Structural changes (pre-declared, Issue):
  * --fold k (0-4): identities of fold_identity == k (dmitriigluzdov/casmi26-identity-disjoint-validation-folds,
    mapped through scorer_key) are removed from training, internal validation and refit. Internal early-stopping
    validation = the kit's own 10 % hash split, drawn from the remaining identities only.
  * --fold full: the kit default (all identities; 10 % internal val; refit on all) = plain v80 rebuild.
  * device MPS instead of CUDA (fp32; the kit's AMP is CUDA-only).
The kit's train.py is copied and patched in exactly two lines (refit ids / validation decoy ids restricted to
train+val instead of np.arange(len(mol))); with --fold full this is a no-op.
Steps: `prepare` (once, shared cache) then `train --fold k`.
"""
import argparse, hashlib, json, os, shutil, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('SCORER_ROOT', '/Users/taichi/work/molecule-id-dev/outputs/local_eval/own_scorer_qfold'))
KIT = ROOT / 'src/sanpier/casmi_spectrum_model_v1'
STAGE = ROOT / 'kit_staged'
CACHE = ROOT / 'cache_v80'
FOLDS = ROOT / 'folds/structures.parquet'
TC_SPLIT = ROOT / 'folds/tc_split.parquet'   # TC 04_make_split.py output (data/ext/lineage_audit/split.parquet)
TC_SPLIT_SHA256 = 'd05a2f9f71cffd480b92581c458547f7aeb782436b07af4fbf8f696f96649656'   # = TC work/split.parquet
STRUCTS_SHA256 = '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'    # identity-disjoint folds
TRAIN = Path('/Users/taichi/work/molecule-id-dev/data/train.parquet')


def stage_kit():
    STAGE.mkdir(parents=True, exist_ok=True)
    for f in ('prepare.py', 'features.py', 'model.py', 'train.py', 'config.json'):
        shutil.copy2(KIT / f, STAGE / f)
    p = STAGE / 'prepare.py'; s = p.read_text()
    old, new = "'smiles':['smiles','canonical_smiles']", "'smiles':['smiles','canonical_smiles','normalized_smiles']"
    assert old in s; p.write_text(s.replace(old, new))
    t = STAGE / 'train.py'; s = t.read_text()
    reps = [("ids=np.arange(len(data.mol)) if refit else data.train", "ids=np.r_[data.train,data.val] if refit else data.train"),
            ("all_ids=np.arange(len(data.mol));pools=", "all_ids=np.sort(np.r_[data.train,data.val]);pools="),
            ("device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
             "device=torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))"),
            ("if cfg['require_gpu'] and device.type!='cuda'", "if cfg['require_gpu'] and device.type not in ('cuda','mps')")]
    for a, b in reps:
        assert s.count(a) == 1, a; s = s.replace(a, b)
    t.write_text(s)
    sys.path.insert(0, str(STAGE))


def base_cfg(n_rows=None):
    cfg = json.loads((KIT / 'config.json').read_text())
    cfg.update(train_path=str(TRAIN), work=str(CACHE), epochs=80, holdout_hours=48.0, refit_hours=48.0, external_paths=[])
    return cfg


def cmd_prepare(a):
    stage_kit()
    from rdkit import rdBase
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    import prepare
    cfg = base_cfg()
    if a.max_rows:  # smoke: first N rows only
        import pyarrow.parquet as pq
        sub = ROOT / f'smoke_train_{a.max_rows}.parquet'
        if not sub.exists():
            pf = pq.ParquetFile(TRAIN); parts = []; n = 0
            for b in pf.iter_batches(batch_size=8192):
                parts.append(b); n += b.num_rows
                if n >= a.max_rows: break
            import pyarrow as pa; pq.write_table(pa.Table.from_batches(parts), sub)
        cfg.update(train_path=str(sub), work=str(ROOT / f'cache_smoke_{a.max_rows}'))
    t0 = time.time(); prepare.prepare(cfg); print('PREP_DONE', round(time.time() - t0), 's', flush=True)


def fold_map(keys):
    st = pd.read_parquet(FOLDS, columns=['inchikey14', 'scorer_key', 'fold_identity'])
    g = st.groupby('scorer_key').fold_identity.nunique(); assert (g == 1).all(), 'scorer_key spans folds'
    m = st.drop_duplicates('scorer_key').set_index('scorer_key').fold_identity
    m2 = st.drop_duplicates('inchikey14').set_index('inchikey14').fold_identity
    f = pd.Series(keys).map(m); miss = f.isna(); f[miss] = pd.Series(keys)[miss].map(m2)
    return f.values, int(miss.sum()), int(f.isna().sum())


def cmd_train(a):
    stage_kit()
    import torch, train
    cfg = base_cfg()
    work = Path(a.work) if a.work else CACHE
    cfg['work'] = str(work)
    out = ROOT / 'models' / (a.tag or f'fold{a.fold}'); cfg['output'] = str(out)
    if a.epochs: cfg['epochs'] = a.epochs
    if a.steps: cfg['steps_per_epoch'] = a.steps
    fold = None if a.fold == 'full' else ('q' if a.fold == 'q' else int(a.fold))

    class FoldData(train.Data):
        def __init__(self, cfg):
            super().__init__(cfg)
            if fold is None: return
            keys = self.mol.key.values
            if fold == 'q':
                self._split_q(cfg, keys); return
            fv, n_alias, n_miss = fold_map(keys)
            if n_miss:  # identities absent from the fold table: deterministic hash fold (documented in audit)
                miss = pd.isna(fv)
                fv[miss] = [int(hashlib.sha256(k.encode()).hexdigest(), 16) % 5 for k in keys[miss]]
            fv = fv.astype(int)
            keep = np.where(fv != fold)[0]
            # kit rule for internal validation, restricted to the kept identities
            order = sorted(keep, key=lambda i: hashlib.sha256((str(cfg['seed']) + keys[i]).encode()).hexdigest())
            nv = max(2, int(len(keep) * cfg['val_fraction']))
            self.val = np.sort(np.asarray(order[:nv])); self.train = np.sort(np.asarray(order[nv:]))
            assert not set(self.train) & set(self.val) and not (fv[self.train] == fold).any() and not (fv[self.val] == fold).any()
            audit = dict(fold=fold, molecules=len(keys), heldout=int((fv == fold).sum()), train=len(self.train), val=len(self.val),
                         keys_mapped_via_inchikey14=n_alias, keys_hash_assigned=n_miss)
            out.mkdir(parents=True, exist_ok=True); (out / 'fold_audit.json').write_text(json.dumps(audit, indent=2))
            pd.DataFrame({'key': keys, 'fold_identity': fv}).to_parquet(out / 'key_folds.parquet', index=False)
            print('FOLD_AUDIT', audit, flush=True)

        def _split_q(self, cfg, keys):
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
            import ownsc_family
            assert hashlib.sha256(TC_SPLIT.read_bytes()).hexdigest() == TC_SPLIT_SHA256, 'TC split differs'
            assert hashlib.sha256(FOLDS.read_bytes()).hexdigest() == STRUCTS_SHA256, 'structures.parquet differs'
            sp = pd.read_parquet(TC_SPLIT, columns=['key', 'inchikey14', 'fold'])
            st = pd.read_parquet(FOLDS, columns=['inchikey14', 'scorer_key'])
            ex = ownsc_family.query_exclusion_keys(sp, st)
            hold = pd.Series(keys).isin(ex).values
            keep = np.where(~hold)[0]
            order = sorted(keep, key=lambda i: hashlib.sha256((str(cfg['seed']) + keys[i]).encode()).hexdigest())
            nv = max(2, int(len(keep) * cfg['val_fraction']))
            self.val = np.sort(np.asarray(order[:nv])); self.train = np.sort(np.asarray(order[nv:]))
            assert not set(self.train) & set(self.val) and not hold[self.train].any() and not hold[self.val].any()
            audit = dict(fold='q', query_folds=list(ownsc_family.QUERY_FOLDS_EXCLUDED), molecules=len(keys),
                         excluded_keys=len(ex), heldout=int(hold.sum()), train=len(self.train), val=len(self.val),
                         tc_split_sha256=hashlib.sha256(TC_SPLIT.read_bytes()).hexdigest())
            out.mkdir(parents=True, exist_ok=True); (out / 'fold_audit.json').write_text(json.dumps(audit, indent=2))
            pd.DataFrame({'key': keys, 'heldout_q': hold}).to_parquet(out / 'key_folds.parquet', index=False)
            (out / 'excluded_keys.txt').write_text('\n'.join(sorted(ex)) + '\n')
            print('FOLD_AUDIT', audit, flush=True)

    train.Data = FoldData
    if a.cmd == 'audit':
        FoldData(cfg); print('AUDIT_DONE', flush=True); return
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '0')
    t0 = time.time(); res = train.run(cfg)
    res['wall_seconds'] = round(time.time() - t0); res['fold'] = a.fold
    (out / 'training_result.json').write_text(json.dumps(res, indent=2))
    (out / 'config_used.json').write_text(json.dumps(cfg, indent=2))
    for f in ('model.py', 'features.py', 'config.json'): shutil.copy2(KIT / f, out / f)
    print('TRAIN_RESULT', json.dumps(res), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('prepare'); p.add_argument('--max-rows', type=int, default=0)
    t = sp.add_parser('train'); t.add_argument('--fold', required=True); t.add_argument('--work'); t.add_argument('--tag')
    t.add_argument('--epochs', type=int); t.add_argument('--steps', type=int)
    u = sp.add_parser('audit'); u.add_argument('--fold', required=True); u.add_argument('--work'); u.add_argument('--tag')
    u.add_argument('--epochs', type=int); u.add_argument('--steps', type=int)
    a = ap.parse_args(); {'prepare': cmd_prepare, 'train': cmd_train, 'audit': cmd_train}[a.cmd](a)
