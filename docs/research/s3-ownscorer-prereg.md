# 事前登録: 自前スコアラーの点を版 1 の段 3（v4b）の族 `ownsc` に入れる変種（#352）

Issue #352（親 #314）。計画 2026-11-30 朝の項目 3（カード t_71ed1b1c）。**学習・測定の前に固定した**。
事前登録の本文（挿入の確認 (a)〜(c)、fold の対応の表、設計の決定、採否・L13・検出力・使い道・日付）は #352 の本文が正本で、
ここには要点と、コードの置き場所・学習の写しの差分を置く。

## 固定したこと（要点）
- 変える 1 点: 版 1 の段 3（#339 の s3full、`--only` の 160 列）に族 `ownsc` の 3 列を足す（163 列）。比べる相手は同じカーネルの中の版 1 そのもの
- 族の定義: `scripts/train/ownsc_family.py`（`family_block`。`ownsc_gap`・`ownsc_rank`・`ownsc_z`、群 = 照会の候補の全部、NaN を許す）
- スコアラー: 照会 fold の構造（TC split の np・nplib・syn・plusk・twin、FPNet A′ の `--holdout` と同じ）を学習から外した **1 本**。CV の行も提出も同じ 1 本（カード本文の「4 本、提出は 4 本の z の平均」から、測る前に変えた。理由は #352 本文）
- L13: 偽物の `ownsc_z` で「見た構造」と「見ていない構造」の AUC ≥ 0.60 なら止める（`l13_gate`）。族の npz を作るとき（CV の前）に数える
- 採否: 組 c1・c2・c3 の 3 つすべてで下限 ≥ −0.02、かつ 1 つ以上で下限 > 0、組の照会が 50 未満なら reject（`verdict3`）。区間は `ranker_query_fold_cv.py compare`（構造単位の paired bootstrap、2,000 回、seed 0）。型 4 つは記録だけ
- 検出力: `scripts/research/s3_ownsc_power.py` → `docs/research/s3-ownscorer-power.json`（ρ = 1・sd は dev の版 A の代わりの値で、δ = 0 のとき 4.85%、+0.01 で 100%、+0.02 で 100%。sd を最大にしても +0.01 で 88.3%）
- 出口: 採 → 版 1 の提出の後に診断提出の候補（帯は提出の前に固定、実行時間の実測の関門も通す）。不採 → 入れない。12/09 までに CV が回らなければ出さない
- v3 では測らない（照会 fold のスコアラーは v3 の正解を学習に含む）

## 学習（`scripts/scorer_own/train_qfold.py`）
- #314 の `train_fold.py`（sha256 `030ec63b…`、`workspace/casmi_daily/backup_314_wt_scorer` に保存）の写しに、`--fold q` と `audit` を足しただけ。kit のパッチ・既定のハイパラ（config.json のまま、epochs 80・patience 4、holdout/refit の時間の上限 48 h）・内部検証の規則（seed＋鍵の sha256 順の 10%）・refit（train＋val）は同じ
- 外す鍵: `ownsc_family.query_exclusion_keys`（split の key と inchikey14、structures.parquet の同じ鍵の行の scorer_key と inchikey14）。split（`d05a2f9f…`）と structures.parquet（`7c16c496…`）の sha256 を学習の中で assert する
- 手元の監査（`audit --fold q`、学習はしない）: 分子 273,833、外す鍵 5,598、外した分子 5,337、学習 241,647、内部検証 26,849
- 実行の置き場所: `outputs/local_eval/own_scorer_qfold/`（実フォルダ。コードの写し `code/`、kit `src/`、準備済みの cache `cache_v80/`、rdkit 2026.03.3、folds。入力 1,039 ファイルの sha256 は scratch の元と一致、`SHA256SUMS_inputs.txt`）

### 学習の写しの差分（#314 → #352）

```diff
--- train_fold.py (#314, sha256 030ec63b...)
+++ scripts/scorer_own/train_qfold.py (#352)
@@ -1,4 +1,14 @@
-"""Own training of the sanpier/casmi-spectrum-model-v1 scorer (popwenman scorer-train-v80 recipe) as fold models.
+"""Issue #352: the query-fold-safe own scorer (one model). Copy of #314 train_fold.py (sha256 030ec63b…, kept in
+workspace/casmi_daily/backup_314_wt_scorer) with ONE added mode, `--fold q`, and an `audit` command; every other line
+is unchanged (the full diff is in docs/research/s3-ownscorer-prereg.md; tests/test_ownsc_family.py pins the kit patches).
+
+  * --fold q: kit molecules whose key is in ownsc_family.query_exclusion_keys(TC split, structures) -- the structures of
+    TC split folds np, nplib, syn, plusk, twin (= FPNet A' --holdout) with raw and canonical keys plus aliases -- are
+    removed from training, internal validation and refit (same rule as --fold k).
+  * audit --fold q: build the Data object only, write fold_audit.json / key_folds.parquet / excluded_keys.txt, no training.
+
+Original #314 docstring:
+Own training of the sanpier/casmi-spectrum-model-v1 scorer (popwenman scorer-train-v80 recipe) as fold models.
 
 Recipe = popwenman/casmi26-scorer-train-v80: kit config.json verbatim, epochs 80, patience 4, holdout/refit
 budgets that never bind, prepare.py alias fix (normalized_smiles). Structural changes (pre-declared, Issue):
@@ -17,11 +27,14 @@
 import numpy as np
 import pandas as pd
 
-ROOT = Path(os.environ.get('SCORER_ROOT', '/Users/taichi/.hermes/profiles/massspec/cache/scratch/scorer_train'))
+ROOT = Path(os.environ.get('SCORER_ROOT', '/Users/taichi/work/molecule-id-dev/outputs/local_eval/own_scorer_qfold'))
 KIT = ROOT / 'src/sanpier/casmi_spectrum_model_v1'
 STAGE = ROOT / 'kit_staged'
 CACHE = ROOT / 'cache_v80'
 FOLDS = ROOT / 'folds/structures.parquet'
+TC_SPLIT = ROOT / 'folds/tc_split.parquet'   # TC 04_make_split.py output (data/ext/lineage_audit/split.parquet)
+TC_SPLIT_SHA256 = 'd05a2f9f71cffd480b92581c458547f7aeb782436b07af4fbf8f696f96649656'   # = TC work/split.parquet
+STRUCTS_SHA256 = '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'    # identity-disjoint folds
 TRAIN = Path('/Users/taichi/work/molecule-id-dev/data/train.parquet')
 
 
@@ -87,13 +100,15 @@
     out = ROOT / 'models' / (a.tag or f'fold{a.fold}'); cfg['output'] = str(out)
     if a.epochs: cfg['epochs'] = a.epochs
     if a.steps: cfg['steps_per_epoch'] = a.steps
-    fold = None if a.fold == 'full' else int(a.fold)
+    fold = None if a.fold == 'full' else ('q' if a.fold == 'q' else int(a.fold))
 
     class FoldData(train.Data):
         def __init__(self, cfg):
             super().__init__(cfg)
             if fold is None: return
             keys = self.mol.key.values
+            if fold == 'q':
+                self._split_q(cfg, keys); return
             fv, n_alias, n_miss = fold_map(keys)
             if n_miss:  # identities absent from the fold table: deterministic hash fold (documented in audit)
                 miss = pd.isna(fv)
@@ -111,7 +126,31 @@
             pd.DataFrame({'key': keys, 'fold_identity': fv}).to_parquet(out / 'key_folds.parquet', index=False)
             print('FOLD_AUDIT', audit, flush=True)
 
+        def _split_q(self, cfg, keys):
+            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
+            import ownsc_family
+            assert hashlib.sha256(TC_SPLIT.read_bytes()).hexdigest() == TC_SPLIT_SHA256, 'TC split differs'
+            assert hashlib.sha256(FOLDS.read_bytes()).hexdigest() == STRUCTS_SHA256, 'structures.parquet differs'
+            sp = pd.read_parquet(TC_SPLIT, columns=['key', 'inchikey14', 'fold'])
+            st = pd.read_parquet(FOLDS, columns=['inchikey14', 'scorer_key'])
+            ex = ownsc_family.query_exclusion_keys(sp, st)
+            hold = pd.Series(keys).isin(ex).values
+            keep = np.where(~hold)[0]
+            order = sorted(keep, key=lambda i: hashlib.sha256((str(cfg['seed']) + keys[i]).encode()).hexdigest())
+            nv = max(2, int(len(keep) * cfg['val_fraction']))
+            self.val = np.sort(np.asarray(order[:nv])); self.train = np.sort(np.asarray(order[nv:]))
+            assert not set(self.train) & set(self.val) and not hold[self.train].any() and not hold[self.val].any()
+            audit = dict(fold='q', query_folds=list(ownsc_family.QUERY_FOLDS_EXCLUDED), molecules=len(keys),
+                         excluded_keys=len(ex), heldout=int(hold.sum()), train=len(self.train), val=len(self.val),
+                         tc_split_sha256=hashlib.sha256(TC_SPLIT.read_bytes()).hexdigest())
+            out.mkdir(parents=True, exist_ok=True); (out / 'fold_audit.json').write_text(json.dumps(audit, indent=2))
+            pd.DataFrame({'key': keys, 'heldout_q': hold}).to_parquet(out / 'key_folds.parquet', index=False)
+            (out / 'excluded_keys.txt').write_text('\n'.join(sorted(ex)) + '\n')
+            print('FOLD_AUDIT', audit, flush=True)
+
     train.Data = FoldData
+    if a.cmd == 'audit':
+        FoldData(cfg); print('AUDIT_DONE', flush=True); return
     os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '0')
     t0 = time.time(); res = train.run(cfg)
     res['wall_seconds'] = round(time.time() - t0); res['fold'] = a.fold
@@ -126,4 +165,6 @@
     p = sp.add_parser('prepare'); p.add_argument('--max-rows', type=int, default=0)
     t = sp.add_parser('train'); t.add_argument('--fold', required=True); t.add_argument('--work'); t.add_argument('--tag')
     t.add_argument('--epochs', type=int); t.add_argument('--steps', type=int)
-    a = ap.parse_args(); {'prepare': cmd_prepare, 'train': cmd_train}[a.cmd](a)
+    u = sp.add_parser('audit'); u.add_argument('--fold', required=True); u.add_argument('--work'); u.add_argument('--tag')
+    u.add_argument('--epochs', type=int); u.add_argument('--steps', type=int)
+    a = ap.parse_args(); {'prepare': cmd_prepare, 'train': cmd_train, 'audit': cmd_train}[a.cmd](a)
```
