#!/usr/bin/env python3
"""Engine 1 ランカー ranker_v4b.pkl を作者の手順（TC README §2.3）で作り直すカーネルを作る（版 1 = 配線）。

    python scripts/train/make_v4b_retrain_ownfp_kernel.py \
        --spec-readme <casmi26-spec-cache の docs/README.md> \
        --v4g-manifest <casmi26-attributed-v4g-reproduction-assets の MANIFEST.json> \
        --v4b-manifest <casmi26-v4b-models の MANIFEST.json> [--mode wiring|sim|train]

出力: kernels/casmi26-v4b-retrain-ownfp/{notebook.ipynb, kernel-metadata.json}

- mode wiring（版 1、GPU 約 40 分）: 作者と同じエンジンのバンク（FPNet A = v4b fe_A.pt）で段 1 をシャード 0 の 40 構造だけ回し、
  #88 の試走 1（taichiiiii/casmi26-v4b-sim1-trial v1、作者のクエリ 200 件と一致）の rows と比べる。続けて段 2（6 族）・
  段 3（作者の引数）をその切片で通し、出来たランカーが配布の ranker_v4b.pkl と同じ形式・同じ 160 特徴の並びかを確かめる。
  あわせて、自前の fpnet_final.pt を fpnet.ModelBank（推論の読み方）と fpnet6.ModelBank（段 1 の読み方）で読み、
  T4 fp16 のロジットの差が PARITY_TOL（1e-3）以下かを確かめる（実測値を記録）。
- 配線 v2（#317 issuecomment-7248063565 §4）: v1 の wiring_mismatch は TC v1 エンジン engine.py 356 行の
  付加イオンの同点の解き方（PYTHONHASHSEED 依存、H3）で一部説明できる。v2 は (a) 段 1 の rows を out/ に写す、
  (b) 段 1 と同じ env の子プロセスの PYTHONHASHSEED と hash_randomization を記録、(c) 同点の 27 群（TIED_GIDS）を
  カーネル内で数え直して違えば tie_list_mismatch、(d) v4b_retrain.compare_rows_v2 と判定 1〜4 で status を決める、
  (e) 段 1 の環境は v1 と同じ。
- 案 Y（本番）: 段 1 のバンク = 自前 A′、推論のバンク = 自前 full1′。どちらも TC 06_train_fpnet.py そのもので学習する
  （A′ = 既定 --holdout np,nplib,syn,plusk,twin --steps 40000、np の検証で最良の EMA 重み。full1′ = --holdout "" --val_every 40000）。
- mode sim / train（本番）: 段 1 のエンジンのバンクは「段 1 のクエリの fold を学習から外した自前の FPNet」でなければ止まる
  （v4b_retrain.engine_bank_gate、L13）。版 1 の時点でその重みは無いので、本番は status=blocked で終わる。
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import make_sim1_trial_kernel as base  # noqa: E402

KDIR = ROOT / "kernels" / "casmi26-v4b-retrain-ownfp"
SLUG = "taichiiiii/casmi26-v4b-retrain-ownfp"
OWN_FPNET = dict(kernel="taichiiiii/casmi26-fpnet-full-train-s2", file="fpnet_final.pt",
                 sha256="3b653e76c457885af6824b4ea2f5f0a225ca608f840259807c68f45066aee332", holdout_folds=None)
TRIAL1 = dict(kernel="taichiiiii/casmi26-v4b-sim1-trial", version=1,
              meta_sha256="253c729adfcc27817a027398872dd59dd3cf183f65300ec181d2734b90bcb51c")
PARITY_TOL = 1e-3   # fpnet / fpnet6 の読み方の差（T4 fp16）。実測値は bank_parity_check に残す（レビュー F3）
# 本番の段 1 のバンク: 段 1 のクエリの fold を学習から外した自前の FPNet。版 1 の時点では無い（None）
OWN_SIM_BANK = None

STAGE = r'''    # 5. 版 1（配線）。本番の mode は v4b_retrain.engine_bank_gate を通らなければ止まる
    REPORT['mode'] = MODE
    REPORT['wiring_version'] = 2   # #317 配線 v2（rows を残す・同点の群で分けて比べる）
    if MODE != 'wiring':
        ok, why = (False, 'OWN_SIM_BANK 未設定') if OWN_SIM_BANK is None else engine_bank_gate(OWN_SIM_BANK)
        REPORT['engine_bank_gate'] = dict(ok=ok, reason=why)
        if not ok:
            REPORT['status'] = 'blocked_engine_bank'
            return
        raise NotImplementedError('本番の段は版 2 で書く（自前の held-out FPNet ができてから）')
    import numpy as np, pandas as pd, pickle
    inp = Path('/kaggle/input')
    def one(pattern, must=None):
        hits = [p for p in inp.rglob(pattern) if must is None or must(p)]
        assert len(hits) == 1, (pattern, [str(h) for h in hits])
        return hits[0]
    # 5-0. 参照の表（試走 1）を段 1 の前に探し、meta の sha256 を固定値と照合（レビュー F1）
    ref_npz = one('rows_0_p000.npz', lambda p: 'casmi26-v4b-sim1-trial' in str(p) and 'trial2' not in str(p))
    ref_meta = ref_npz.parent / 'rows_0_p000_meta.parquet'
    REPORT['trial1_ref'] = dict(npz=str(ref_npz), meta_sha256=sha256_file(ref_meta), expected_meta_sha256=TRIAL1['meta_sha256'])
    REPORT['trial1_ref']['ok'] = REPORT['trial1_ref']['meta_sha256'] == TRIAL1['meta_sha256']
    step('trial1_ref', ok=REPORT['trial1_ref']['ok'])
    assert REPORT['trial1_ref']['ok'], ('trial1 ref meta sha256 mismatch', REPORT['trial1_ref'])
    # 5-0b. 配線 v2 (c): 同点の群を試走 1 の meta と spec_meta から数え、固定の一覧（TIED_GIDS）と照合。違えば段 1 を回さない
    _ref_meta_df = pd.read_parquet(ref_meta)
    _sm = pd.read_parquet(SPEC / 'spec_meta.parquet', columns=['sid', 'mode', 'adduct_ix'])
    TIED = tied_merged_adduct_groups(_ref_meta_df, _sm)
    del _sm
    _n_tied_rows = int(_ref_meta_df[_ref_meta_df.gid.isin(list(TIED))].n_cand.sum())
    REPORT['tie_list'] = dict(expected=list(TIED_GIDS), counted=sorted(TIED), sets=TIED, n_groups=len(TIED),
                              n_rows=_n_tied_rows, max_query_spectra=MAX_QUERY_SPECTRA,
                              ok=sorted(TIED) == list(TIED_GIDS))
    step('tie_list', ok=REPORT['tie_list']['ok'], n_groups=len(TIED), n_rows=_n_tied_rows)
    if not REPORT['tie_list']['ok']:
        REPORT['status'] = 'tie_list_mismatch'
        return
    # 5a. 段 2 の資源（v4b code/fe_v4/res）と族のコードの照合（TC の fams を v4b MANIFEST と）
    _res = R / 'work/analysis/fe_v4/res'
    if _res.is_symlink() or _res.is_file():
        _res.unlink()
    elif _res.exists():
        shutil.rmtree(_res)
    os.symlink(V4B / 'code' / 'fe_v4' / 'res', _res)
    fam_bad = {}
    for k, s in m_v4b['files'].items():
        if k.startswith('code/fe_v4/fams/') and k.endswith('.py'):
            got = sha256_file(R / 'work/analysis/fe_v4' / k[len('code/fe_v4/'):])
            if got != s:
                fam_bad[k] = [s, got]
    REPORT['fams_code_mismatch'] = fam_bad
    step('fams_verify', n_bad=len(fam_bad))
    if fam_bad:
        REPORT['status'] = 'stopped_fams_mismatch'
        return

    # 5b. 自前 FPNet の読み方の一致（fpnet.ModelBank = 推論 v4n、fpnet6.ModelBank = 段 1 の --engine_models）
    own = Path('/kaggle/input/notebooks/taichiiiii/casmi26-fpnet-full-train-s2/fpnet_final.pt')
    if not own.exists():
        own = one('fpnet_final.pt', lambda p: 'casmi26-fpnet-full-train-s2' in str(p))
    REPORT['own_fpnet'] = dict(path=str(own), sha256=sha256_file(own), expected=OWN_FPNET['sha256'])
    assert REPORT['own_fpnet']['sha256'] == OWN_FPNET['sha256'], 'own fpnet sha256 mismatch'
    (R / 'work/fpnet_own.pt').symlink_to(own)
    par = R / 'parity.py'
    par.write_text(PARITY_SRC)
    o = sh(f'cd {R} && CUDA_VISIBLE_DEVICES=1 {PY} {par} work/fpnet_own.pt work/fpnet_a.pt', timeout=900)
    try:
        REPORT['bank_parity'] = json.loads(o.strip().splitlines()[-1])
    except Exception:
        REPORT['bank_parity'] = dict(error=o[-3000:])
    step('bank_parity', **{k: v for k, v in REPORT['bank_parity'].items() if k != 'error'})

    # 5c. 段 1（作者と同じバンク = FPNet A、シャード 0 の 40 構造）。環境は v1 と同じ（v2 (e): PYTHONHASHSEED を決めない）
    env = dict(os.environ, **TC_ENV, CUDA_VISIBLE_DEVICES='0')
    cmd = [sys.executable, 'work/analysis/fe_v4/simulate_v1ctx.py'] + TC_ARGS + TRIAL_ARGS
    # v2 (b): 段 1 と同じ env・同じ python で子プロセスを起こし、PYTHONHASHSEED と hash_randomization を記録する
    # （どちらも env と起動の仕方だけで決まる値。段 1 の起動そのものは変えない）
    _hp = subprocess.run([sys.executable, '-c', HASH_PROBE_SRC], cwd=str(R), env=env, capture_output=True, text=True,
                         timeout=120)
    try:
        REPORT['stage1_hash_env'] = json.loads(_hp.stdout.strip().splitlines()[-1])
    except Exception:
        REPORT['stage1_hash_env'] = dict(error=(_hp.stdout + _hp.stderr)[-2000:])
    REPORT['stage1_hash_env']['parent'] = dict(PYTHONHASHSEED=os.environ.get('PYTHONHASHSEED'),
                                               hash_randomization=int(sys.flags.hash_randomization))
    REPORT['stage1_hash_env']['env_has_PYTHONHASHSEED'] = 'PYTHONHASHSEED' in env
    step('stage1_hash_env', **{k: v for k, v in REPORT['stage1_hash_env'].items() if k != 'error'})
    t1 = time.time()
    p = subprocess.run(cmd, cwd=str(R), env=env, capture_output=True, text=True, timeout=STAGE1_TIMEOUT_S)
    (OUT / 'sim1_stdout.log').write_text(p.stdout + p.stderr)
    REPORT['stage1'] = dict(rc=p.returncode, wall_s=round(time.time() - t1, 1), tail=(p.stdout + p.stderr)[-3000:])
    step('stage1', rc=p.returncode, wall_s=REPORT['stage1']['wall_s'])
    assert p.returncode == 0, 'stage 1 failed'
    sim = R / 'work/analysis/v1fe/sim1x'
    # v2 (a): 段 1 の rows を out/ に写す（次からは手元で行単位に比べられる）
    for _n in ('rows_0_p000.npz', 'rows_0_p000_meta.parquet'):
        shutil.copy2(sim / _n, OUT / _n)
    REPORT['stage1_rows_out'] = {_n: dict(bytes=(OUT / _n).stat().st_size, sha256=sha256_file(OUT / _n))
                                 for _n in ('rows_0_p000.npz', 'rows_0_p000_meta.parquet')}
    def load_rows(npz, meta):
        with np.load(npz, allow_pickle=True) as z:
            d = dict(X=z['X'], y=z['y'], g=z['g'], features=[str(x) for x in z['features']])
        d['meta'] = pd.read_parquet(meta)
        return d
    new = load_rows(sim / 'rows_0_p000.npz', sim / 'rows_0_p000_meta.parquet')
    # v2 (d): 同点の無い群・同点の群に分けて比べる（判定 2〜4）
    cmp = compare_rows_v2(load_rows(ref_npz, ref_meta), new, TIED)
    REPORT['wiring_rows_vs_trial1_v2'] = cmp
    step('rows_vs_trial1_v2', ok=cmp['ok'], judge=cmp['judge'], max_abs=cmp.get('X_max_abs_diff'),
         untied_bit=(cmp.get('untied') or {}).get('bit_identical'))

    # 5d. 段 2（6 族、作者の build_sim1x_loop.sh の最終パスと同じ --procs 3）
    fe_env = dict(os.environ, PYTHONIOENCODING='utf-8', NUMBA_NUM_THREADS='2', OMP_NUM_THREADS='2',
                  FE_SIM=str(sim / 'rows'), FE_CTX=str(sim / 'ctx'), FE_FEATS=str(sim / 'feats'))
    fe_env.pop('FE_EXTRA', None)
    time.sleep(65)   # build_feats は書いてから 60 秒以内の ctx を飛ばす
    t2 = time.time()
    p = subprocess.run([sys.executable, 'work/analysis/fe_v4/build_feats.py', '--fams', STAGE2_FAMS, '--procs', '3'],
                       cwd=str(R), env=fe_env, capture_output=True, text=True, timeout=STAGE2_TIMEOUT_S)
    (OUT / 'stage2_stdout.log').write_text(p.stdout + p.stderr)
    REPORT['stage2'] = dict(rc=p.returncode, wall_s=round(time.time() - t2, 1), tail=(p.stdout + p.stderr)[-3000:],
                            feats={str(f.relative_to(sim / 'feats')): f.stat().st_size for f in sorted((sim / 'feats').rglob('*.npz'))})
    step('stage2', rc=p.returncode, wall_s=REPORT['stage2']['wall_s'])
    assert p.returncode == 0, 'stage 2 failed'
    # ctx の z_s が A,B,D の 3 本か（D が抜けると fzD_* 3 列が黙って落ちる、#88）
    with open(sorted((sim / 'ctx').glob('ctx_s0_c*.pkl'))[0], 'rb') as fh:
        recs = pickle.load(fh)
    REPORT['ctx_zs_models'] = sorted({int(np.asarray(r['z_s']).shape[0]) for r in recs if 'z_s' in r})

    # 5e. 段 3（README §2.3 の引数そのまま）
    only = (R / 'work/analysis/fe_v4/v4b_only.txt').read_text().strip()
    outp = sim / 'ranker_v4b.pkl'
    t3 = time.time()
    p = subprocess.run([sys.executable, 'work/analysis/fe_v4/train_v4_ranker.py', '--no_lock', '--fams', STAGE3_FAMS,
                        '--only', only] + STAGE3_ARGS + ['--out', str(outp)],
                       cwd=str(R), env=fe_env, capture_output=True, text=True, timeout=STAGE3_TIMEOUT_S)
    (OUT / 'stage3_stdout.log').write_text(p.stdout + p.stderr)
    REPORT['stage3'] = dict(rc=p.returncode, wall_s=round(time.time() - t3, 1), tail=(p.stdout + p.stderr)[-3000:])
    step('stage3', rc=p.returncode, wall_s=REPORT['stage3']['wall_s'])
    if p.returncode != 0:
        REPORT['stage3']['failure_kind'] = classify_stage3_failure(p.stdout + p.stderr)
        step('stage3_failure', kind=REPORT['stage3']['failure_kind'])
    assert p.returncode == 0, 'stage 3 failed'
    ref_json = json.loads((R / 'work/analysis/fe_v4/ranker_v4b.json').read_text())
    with open(V4B / 'ranker_v4b.pkl', 'rb') as fh:
        ref_pkl = pickle.load(fh)
    with open(outp, 'rb') as fh:
        own_pkl = pickle.load(fh)
    chk = check_ranker(own_pkl, ref_json['features'], ref_pkl)
    REPORT['ranker_format'] = chk
    shutil.copy2(outp, OUT / 'ranker_v4b_wiring_slice.pkl')
    shutil.copy2(str(outp).replace('.pkl', '.json'), OUT / 'ranker_v4b_wiring_slice.json')
    # 配布のランカーを切片の行で採点（記録だけ。合否には使わない）
    sys.path.insert(0, str(R / 'work/analysis/fe_v4'))
    os.environ.update({k: fe_env[k] for k in ('FE_SIM', 'FE_CTX', 'FE_FEATS')})
    try:
        import lightgbm as lgb
        import ctxlib
        from evalfe import load_family
        meta = ctxlib.load_meta_all(); baser = ctxlib.BaseRows()
        FD = {f: load_family(f) for f in STAGE3_FAMS.split(',')}
        names_all = list(baser.features)
        Xs, ys, gs = [], [], []
        for u in meta[meta.has_truth > 0].ug.values:
            X, y = baser.get(u)
            cols = {n: X[:, i] for i, n in enumerate(names_all)}
            for f, (d, nm) in FD.items():
                for j, n in enumerate(nm):
                    cols[f'{f}__{n}'] = d[int(u)][:, j]
            Xs.append(np.stack([cols[n] for n in ref_pkl['features']], 1)); ys.append(y); gs.append(np.full(len(y), u))
        X = np.concatenate(Xs).astype(np.float32); y = np.concatenate(ys); g = np.concatenate(gs)
        sc = np.mean([lgb.Booster(model_str=s).predict(X, num_threads=4) for s in ref_pkl['boosters']], 0)
        REPORT['distributed_ranker_on_slice'] = group_mrr(sc, y, g)
    except Exception as e:
        import traceback
        REPORT['distributed_ranker_on_slice'] = dict(error=traceback.format_exc()[-2000:])
    _pd = REPORT['bank_parity'].get('own_max_abs_diff')
    REPORT['bank_parity_check'] = dict(own_max_abs_diff=_pd, tol=PARITY_TOL,
                                       ok=_pd is not None and float(_pd) <= PARITY_TOL)
    # 配線 v2 の判定（#317 issuecomment-7248063565 §4、結果の前に固定）。4 つすべてで ok
    j1 = bool(REPORT['trial1_ref']['ok'] and chk['ok'] and REPORT['ctx_zs_models'] == [3]
              and REPORT['bank_parity_check']['ok'])
    REPORT['judge_v2'] = dict(j1_other_checks=j1, **cmp['judge'])
    ok = bool(j1 and cmp['ok'] and all(REPORT['judge_v2'].values()))
    REPORT['status'] = 'ok' if ok else 'wiring_mismatch'
    step('summary', status=REPORT['status'], judge=REPORT['judge_v2'])

try:
    main()
except Exception as e:
    import traceback
    REPORT['status'] = 'error'
    REPORT['error'] = traceback.format_exc()[-4000:]
    log(REPORT['error'])
finally:
    save()
    log('V4B_RETRAIN', REPORT.get('mode'), REPORT['status'], el(), 's')
    log(dumps({k: REPORT.get(k) for k in ('status', 'judge_v2', 'tie_list', 'stage1_hash_env', 'stage1_rows_out',
                                          'wiring_rows_vs_trial1_v2', 'ranker_format', 'bank_parity',
                                          'bank_parity_check', 'trial1_ref',
                                          'ctx_zs_models', 'distributed_ranker_on_slice', 'mismatch', 'engine_bank_gate')}))
'''

# 配線 v2 (b): 段 1 と同じ env で起こした子プロセスのハッシュの設定
HASH_PROBE_SRC = r'''import os, sys, json
print(json.dumps(dict(PYTHONHASHSEED=os.environ.get('PYTHONHASHSEED'), hash_randomization=int(sys.flags.hash_randomization),
                      executable=sys.executable, version=sys.version.split()[0])))
'''

# 配線 v2 (c): 試走 1（シャード 0、200 群）で merged ビューの付加イオンが同点になる 27 群（2,626 行）。
# #317 issuecomment-7248063565 §4 で結果の前に固定。カーネルが数えた一覧と違えば status tie_list_mismatch
TIED_GIDS = (11, 13, 21, 23, 25, 27, 29, 30, 32, 34, 36, 38, 81, 83, 101, 103, 115, 117, 119, 120, 122, 124,
             146, 148, 150, 152, 154)
assert len(TIED_GIDS) == 27 and list(TIED_GIDS) == sorted(set(TIED_GIDS))

# fpnet.ModelBank と fpnet6.ModelBank（T4、fp16 autocast = simulate_v1ctx.py と同じ置き換え）で同じロジットか
PARITY_SRC = r'''import sys, json, numpy as np, torch
sys.path.insert(0, 'work/analysis/v1fe/code')
from casmi import fpnet, fpnet6
for mod in (fpnet, fpnet6):
    _o = mod.autocast_dtype
    mod.autocast_dtype = (lambda o: (lambda device='cuda': (lambda d: d if d == torch.float32 else torch.float16)(o(device))))(_o)
rng = np.random.default_rng(0); items = []
for i in range(64):
    n = int(rng.integers(5, 80)); mz = np.sort(rng.uniform(50, 600, n)); it = rng.uniform(0, 1, n)
    m, v = fpnet.prep_peaks(mz, it, 620.0)
    items.append(dict(mz=m, it=v, prec=620.0, adduct_ix=int(rng.integers(0, 5)), ce=float(rng.uniform(10, 60)),
                      ce_known=1.0, n_merged=int(rng.integers(1, 4)), mode=int(rng.integers(0, 2))))
out = {}
for tag, p in (('own', sys.argv[1]), ('a', sys.argv[2])):
    b1 = fpnet.ModelBank([p], device='cuda'); b2 = fpnet6.ModelBank([p], device='cuda')
    z1 = b1.logits(items); z2 = b2.logits(items)
    out[f'{tag}_max_abs_diff'] = float(np.abs(z1 - z2).max()); out[f'{tag}_dtype'] = [str(b1.dtype), str(b2.dtype)]
    out[f'{tag}_logit_mean'] = float(z1.mean()); out[f'{tag}_frac_pos'] = float((z1 > 0).mean())
    del b1, b2; torch.cuda.empty_cache()
print(json.dumps(out))
'''


def build(spec_readme, v4g_manifest, v4b_manifest, mode="wiring"):
    import sim1_trial as st
    exp_data = st.expected_inputs(spec_readme.read_text(), json.loads(v4g_manifest.read_text()),
                                  json.loads(v4b_manifest.read_text()))
    exp_code = st.expected_code(json.loads(v4b_manifest.read_text()))
    assert all(e["sha256"] and len(e["sha256"]) == 64 for e in exp_data.values())
    sources = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in (
        ("casmi26-spec-cache/docs/README.md", spec_readme),
        ("casmi26-attributed-v4g-reproduction-assets/MANIFEST.json", v4g_manifest),
        ("casmi26-v4b-models/MANIFEST.json", v4b_manifest))}
    head = base.RUNNER.split(base._STAGE1_MARK)[0]
    old_h = "# ---- Issue #88: TC 段 1 (simulate_v1ctx.py) の T4 試走。ノート全体 25 分で打ち切り ----"
    assert head.count(old_h) == 1 and head.count("BUDGET = 25 * 60\n") == 1
    head = head.replace(old_h, "# ---- Engine 1 ランカーの作り直し（版 1 = 配線）。TC 段 1→2→3 を切片で通す ----")
    head = head.replace("BUDGET = 25 * 60\n", "BUDGET = 90 * 60\n")
    consts = "\n".join([
        "# ---- 定数（scripts/train/make_v4b_retrain_ownfp_kernel.py が埋め込む） ----",
        f"SLUG = {SLUG!r}",
        f"MODE = {mode!r}",
        f"TC_ARGS = {base.TC_ARGS!r}",
        f"TRIAL_ARGS = {base.TRIAL_ARGS!r}",
        f"TC_ENV = {base.TC_ENV!r}",
        f"PIP = {base.PIP!r}",
        f"EXP_DATA = json.loads({json.dumps(exp_data, ensure_ascii=False)!r})",
        f"EXP_CODE = json.loads({json.dumps(exp_code)!r})",
        f"EMBED_SOURCES = {sources!r}",
        f"OWN_FPNET = {OWN_FPNET!r}",
        f"OWN_SIM_BANK = {OWN_SIM_BANK!r}",
        f"TRIAL1 = {TRIAL1!r}",
        f"PARITY_TOL = {PARITY_TOL!r}",
        f"TIED_GIDS = {TIED_GIDS!r}",
        f"HASH_PROBE_SRC = {HASH_PROBE_SRC!r}",
        "STAGE1_TIMEOUT_S = 40 * 60",
        "STAGE2_TIMEOUT_S = 25 * 60",
        "STAGE3_TIMEOUT_S = 10 * 60",
        f"PARITY_SRC = {PARITY_SRC!r}",
    ])
    md = ("# casmi26 v4b ランカーの作り直し（版 1 = 配線）\n\n"
          "TC `ahmedberatozer/casmi26-training-code` の段 1 `simulate_v1ctx.py` → 段 2 `build_feats.py` → 段 3 "
          "`train_v4_ranker.py` を、作者の引数のまま（README §2.3）シャード 0 の 40 構造の切片で通す。段 1 は作者と同じ "
          "FPNet A のバンクで回し、#88 の試走 1 の rows と比べる。段 3 の出力が配布の `ranker_v4b.pkl` と同じ形式・同じ "
          "160 特徴の並びかを確かめる。自前の `fpnet_final.pt` は読み方の一致（fpnet / fpnet6）だけを確かめ、段 1 の"
          "バンクには使わない（全 train で学習しているため、L13）。結果は `/kaggle/working/out/trial_report.json`。"
          "配線 v2（#317 issuecomment-7248063565 §4）: 段 1 の rows を out/ に残し、merged ビューの付加イオンが同点の "
          "27 群とそれ以外の 173 群に分けて比べる（判定 1〜4、結果の前に固定）。段 1 の環境は v1 と同じ（PYTHONHASHSEED を決めない）。"
          "生成: `scripts/train/make_v4b_retrain_ownfp_kernel.py`。")
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    cells = [{"cell_type": "markdown", "metadata": {}, "source": md}, code(base.module_source()),
             code(base.module_source("v4b_retrain.py")), code(consts), code(head.lstrip("\n") + STAGE)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    meta = {"id": SLUG, "title": "casmi26 v4b retrain ownfp", "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "keywords": ["gpu", "chemistry"], "dataset_sources": base.DATASETS,
            "kernel_sources": ["taichiiiii/casmi26-fpnet-full-train-s2", f"{TRIAL1['kernel']}/{TRIAL1['version']}"],
            "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    return nb, meta


def source_bytes(nb):
    """kernels push が送る大きさ（出力を空に、source を結合、json.dumps 既定）。"""
    nb2 = json.loads(json.dumps(nb))
    for c in nb2["cells"]:
        if isinstance(c["source"], list):
            c["source"] = "".join(c["source"])
    return len(json.dumps(nb2).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-readme", type=Path, required=True)
    ap.add_argument("--v4g-manifest", type=Path, required=True)
    ap.add_argument("--v4b-manifest", type=Path, required=True)
    ap.add_argument("--mode", default="wiring", choices=["wiring", "sim", "train"])
    ap.add_argument("--out", type=Path, default=KDIR)
    a = ap.parse_args()
    nb, meta = build(a.spec_readme, a.v4g_manifest, a.v4b_manifest, a.mode)
    n = base.check(nb)
    nbytes = source_bytes(nb)
    assert nbytes < 1_000_000, nbytes
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", a.out, "code cells", n, "source bytes", nbytes)


if __name__ == "__main__":
    main()
