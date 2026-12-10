# baseline → ownfp-lgbm の差分

- 外側で変わったセル: [0, 4]（セル 4 の FROZEN_B64 と FROZEN_SHA256 だけ。セル 0 は COMMIT_MODE の 1 行だけ: 'fast' → 'smoke'）
- commit run の範囲 visible400: 凍結の内側で変わる行（採点の再実行の値は同じ）:
  - セル 30: `SMOKE_N = 12` → `SMOKE_N = 12 if IS_RERUN else 400`
  - セル 30: `    ICE_BUDGET = 300` → `    ICE_BUDGET = 5400`
  - セル 41: `N1_BUDGET = 1200.0 if IS_RERUN else 600.0` → `N1_BUDGET = 1200.0 if IS_RERUN else 1200.0`
- FROZEN_SHA256: d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88 → ba1ce76d3237e9db8f93a295434222867277a61209f2b259e938466b951be7bd
- 版 1a: 差し替えるのはエンジンのバンク（自前 `taichiiiii/casmi26-fpnet06-aprime-fp16/out/fpnet_aprime.pt`）とランカー（自前 `taichiiiii/casmi26-v1-ranker-local/ranker_v4b.pkl`）だけ。model views fe_A/B/D は作者のまま
- ランカーの入力元: local-ds（dataset `taichiiiii/casmi26-v1-ranker-local`）
- fpnet sha256: b078997018e573cc99dfc527432e656ce8d9d30f12dc4398e8248915bd9da0b8
- ranker sha256: 9327b58082a5a282834fd6190a51cea46dd37a566f4c154784b71c47f2383722
- 凍結パイプラインのセル 37 の差分:

```diff
--- frozen/cell37 (baseline)
+++ frozen/cell37 (ownfp-lgbm)
@@ -12,16 +12,48 @@
 torch.backends.cudnn.benchmark = False
 L = _external_reference_library(_EXTERNAL_REFERENCE_STATE); P = Pool('work')
 tfp = np.load('work/train_fp_sel.npy')
-_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m
-bank = fpnet.ModelBank([_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)
-print('engine FP bank:', _FULL[0] if _FULL else 'fpnet_0 (A) FALLBACK', flush=True)
+def _own_fpnet():
+    import hashlib as _h
+    if 'b078997018e573cc99dfc527432e656ce8d9d30f12dc4398e8248915bd9da0b8'.startswith('PENDING'):
+        raise RuntimeError('OWN_FPNET sha256 is PENDING: rebuild the notebook with the real sha256')
+    p = '/kaggle/input/notebooks/taichiiiii/casmi26-fpnet06-aprime-fp16/out/fpnet_aprime.pt'
+    route = 'explicit'
+    if not os.path.exists(p):
+        hits = glob.glob('/kaggle/input/**/casmi26-fpnet06-aprime-fp16/**/fpnet_aprime.pt', recursive=True)
+        assert len(hits) == 1, ('OWN_FPNET glob', hits)
+        p, route = hits[0], 'glob'
+    s = _h.sha256(open(p, 'rb').read()).hexdigest()
+    assert s == 'b078997018e573cc99dfc527432e656ce8d9d30f12dc4398e8248915bd9da0b8', ('OWN_FPNET sha256 mismatch', p, s)
+    print('OWN_FPNET path', p, 'route=' + route, flush=True)
+    print('OWN_FPNET ok', s, flush=True)
+    return p
+_OWNFP = _own_fpnet()
+bank = fpnet.ModelBank([_OWNFP], device=dev)
+assert len(bank.models) == 1 and bank.nbits == 10226, (len(bank.models), bank.nbits)
+print('engine FP bank:', _OWNFP, flush=True)
 L, E = _external_reference_engine(_EXTERNAL_REFERENCE_STATE, L, P, tfp, bank)
 V = v1engine.V1FE(E, [os.path.join(V4MOD, m['file']) for m in MAN['fe_models']], MAN['families'], device=dev)
 if 'derivation' in MAN['families']:
     n_bad = V.mods['derivation'].self_test()
     print('derivation prior self-test mismatches:', n_bad)
     assert n_bad == 0, 'RDKit build differs from the one the derivation priors were built with'
-RK = pickle.load(open(os.path.join(V4MOD, MAN['ranker']['file']), 'rb'))
+def _own_ranker():
+    import hashlib as _h
+    if '9327b58082a5a282834fd6190a51cea46dd37a566f4c154784b71c47f2383722'.startswith('PENDING'):
+        raise RuntimeError('OWN_RANKER sha256 is PENDING: rebuild the notebook with the real sha256')
+    p = '/kaggle/input/datasets/taichiiiii/casmi26-v1-ranker-local/ranker_v4b.pkl'
+    route = 'explicit'
+    if not os.path.exists(p):
+        hits = glob.glob('/kaggle/input/**/casmi26-v1-ranker-local/**/ranker_v4b.pkl', recursive=True)
+        assert len(hits) == 1, ('OWN_RANKER glob', hits)
+        p, route = hits[0], 'glob'
+    s = _h.sha256(open(p, 'rb').read()).hexdigest()
+    assert s == '9327b58082a5a282834fd6190a51cea46dd37a566f4c154784b71c47f2383722', ('OWN_RANKER sha256 mismatch', p, s)
+    print('OWN_RANKER path', p, 'route=' + route, flush=True)
+    print('OWN_RANKER ok', s, flush=True)
+    return p
+RK = pickle.load(open(_own_ranker(), 'rb'))
+assert len(RK['features']) == 160 and len(RK['boosters']) == 4, (len(RK['features']), len(RK['boosters']))
 RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]
 def rank_score(X, names):
     pos = {n: i for i, n in enumerate(names)}
```
