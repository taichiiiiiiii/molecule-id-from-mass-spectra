#!/usr/bin/env python3
"""#317 版 1a の本番: 段 1〜3（A′ のバンクで rows を作り、v4b の LightGBM 4 本を学び直す）のカーネルを作る（push しない）。

    python scripts/train/make_v4b_stage1_full_kernel.py \\
        --spec-readme <casmi26-spec-cache の docs/README.md> \\
        --v4g-manifest <casmi26-attributed-v4g-reproduction-assets の MANIFEST.json> \\
        --v4b-manifest <casmi26-v4b-models の MANIFEST.json> [--aprime-sha256 <A′ の fpnet_aprime.pt の sha256>]

出力（4 つ）:
  kernels/casmi26-v4b-s1full-k{0,1,2}/  GPU（T4×2）。段 1（シャード 2k・2k+1 を GPU 0・1 で同時）→ 段 2（そのシャードの ctx）
  kernels/casmi26-v4b-s3full/            CPU。3 つの出力（rows・族）を kernel_sources で読み、段 3 → 照会 fold の CV（#333）
段 3 は全シャードの rows が要るので、シャードを分けた GPU カーネルの中では回せない。GPU を使わない段 3・CV は CPU のカーネルに
分けた（計画の「3 つの notebook」から 1 つ増える理由。#317 issuecomment-7250613655）。

配線のカーネル（PR #318、commit 99734ee の `make_v4b_retrain_ownfp_kernel.py`、`taichiiiii/casmi26-v4b-retrain-ownfp` v2 で
status=ok）との差は次の 6 つに分ける。生成のたびに、配線のノートの指紋（`docs/research/v4b/wiring_99734ee_fingerprint.json`）と
比べ、**構造の差**（定数の名前と値・head の行・段の step・TC を起こす行・metadata）がすべて下の区分のどれかに入ることを
assert する（`diff_vs_wiring`）。段の本文の論理の差は指紋では見えないので、`BODY_NOTES` に手で書き、同じ diff json に残す
（レビューで 1 行ずつ確かめる）:
  structs_full         構造は全量（--max_structs を外す）。打ち切りの時間を全量に合わせる
  aprime_input         段 1 のバンク = A′（kernel_sources `taichiiiii/casmi26-fpnet06-aprime-fp16`、glob がちょうど 1 回、sha256 照合）
  shard_plan           3 カーネル × 2 シャード（段 3・CV は 4 つ目の CPU カーネル）
  hashseed             段 1 の env に PYTHONHASHSEED=0
  cv_after_stage3      段 3 の後に照会 fold のランカー CV（scripts/train/ranker_query_fold_cv.py をそのまま埋め込む）
  drop_wiring_compare  配線だけに要る試走 1 との比べ（TIED_GIDS・judge_v2・trial1 の参照）を外す
ハイパラ（TC の段 1〜3 の引数、v4b の params・rounds・seeds）は 1 つも変えない。

A′ の sha256 が決まるまでは `PENDING` を埋め込み、カーネルは段 1 の前に status=blocked_aprime_sha256_pending で止まる。
push の前に `--aprime-sha256` を付けて作り直す（変わるのは APRIME の 1 行だけ。テストで確かめる）。
"""
import argparse
import ast
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import make_sim1_trial_kernel as base  # noqa: E402
import v4b_stage1_full as vf  # noqa: E402

OWNER = "taichiiiii"
S1_SLUGS = tuple(f"{OWNER}/casmi26-v4b-s1full-k{k}" for k in range(len(vf.SHARD_PLAN)))
S3_SLUG = f"{OWNER}/casmi26-v4b-s3full"
S1_DIRS = tuple(ROOT / "kernels" / s.split("/")[1] for s in S1_SLUGS)
S3_DIR = ROOT / "kernels" / S3_SLUG.split("/")[1]
APRIME_KERNEL = f"{OWNER}/casmi26-fpnet06-aprime-fp16"
FOLDS_DATASET = "dmitriigluzdov/casmi26-identity-disjoint-validation-folds"
FOLDS_SHA256 = "7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8"   # structures.parquet（手元の写しで計算）
CV_PY = ROOT / "scripts" / "train" / "ranker_query_fold_cv.py"
CV_DOCS = ("docs/research/fpnet-v2-required-sets.json", "docs/research/v4b/ranker_v4b.json")
FINGERPRINT = ROOT / "docs" / "research" / "v4b" / "wiring_99734ee_fingerprint.json"
DIFF_OUT = ROOT / "docs" / "research" / "v4b" / "stage1_full_diff_vs_wiring.json"
PENDING = "PENDING"
PARITY_TOL = 1e-3   # 配線と同じ（fpnet / fpnet6 の読み方の差、T4 fp16）

# 配線の生成器（99734ee）が base.RUNNER の頭に入れた置き換え。指紋の head の sha256 をこれで作り直して確かめる
WIRING_HEADER = "# ---- Engine 1 ランカーの作り直し（版 1 = 配線）。TC 段 1→2→3 を切片で通す ----"
WIRING_BUDGET = "BUDGET = 90 * 60\n"
BASE_HEADER = "# ---- Issue #88: TC 段 1 (simulate_v1ctx.py) の T4 試走。ノート全体 25 分で打ち切り ----"
BASE_BUDGET = "BUDGET = 25 * 60\n"
S1_HEADER = "# ---- #317 版 1a の本番: 段 1（2 シャード同時）→ 段 2。A′ のバンク、全構造 ----"
S3_HEADER = "# ---- #317 版 1a の本番: 段 3（全シャード）→ 照会 fold のランカー CV ----"
BUDGET_1A = "BUDGET = int(11.5 * 3600)\n"

# 段 1 の引数: TC 既定（base.TC_ARGS）のバンクだけを A′ に（作者の model views fe_A/B/D は MODELS_FE のまま）
_ENG = ["--engine_models", "work/fpnet_a.pt"]
assert sum(base.TC_ARGS[i:i + 2] == _ENG for i in range(len(base.TC_ARGS) - 1)) == 1
TC_ARGS_1A = [("work/fpnet_aprime.pt" if (i > 0 and base.TC_ARGS[i - 1] == "--engine_models") else a)
              for i, a in enumerate(base.TC_ARGS)]
TRIAL_ARGS_1A = []   # 全量（配線の --shard 0 --nshard 6 --max_structs 40 を外す。シャードは shard_args で足す）

# 配線と同じ fpnet.ModelBank / fpnet6.ModelBank の読み方の一致（中身は 99734ee の PARITY_SRC と同じ文字列）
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

HASH_PROBE_SRC = r'''import os, sys, json
print(json.dumps(dict(PYTHONHASHSEED=os.environ.get('PYTHONHASHSEED'), hash_randomization=int(sys.flags.hash_randomization),
                      executable=sys.executable, version=sys.version.split()[0])))
'''

# ------------------------------------------------------------------ 段 1 ＋ 段 2 の GPU カーネル
S1_STAGE = r'''    # 5. 版 1a の本番（段 1 ＋ 段 2）。カーネル KERNEL_INDEX はシャード KERNEL_SHARDS を GPU 0・1 で同時に回す
    REPORT['issue'] = 317
    REPORT['mode'] = 'v1a_stage1'
    REPORT['kernel_index'] = KERNEL_INDEX
    REPORT['kernel_shards'] = list(KERNEL_SHARDS)
    import numpy as np, pandas as pd, pickle
    inp = Path('/kaggle/input')
    def one(pattern, must=None):
        hits = [p for p in inp.rglob(pattern) if must is None or must(p)]
        assert len(hits) == 1, (pattern, [str(h) for h in hits])
        return hits[0]
    # 5-0. 割り振り: split から照会の構造を数え直し、6 シャードが全構造をちょうど 1 回ずつ覆うこと・作者の構造数と同じこと
    _split = pd.read_parquet(R / 'work/split.parquet', columns=['sid', 'fold'])
    SIDS = np.sort(_split[_split.fold.isin(list(SIM_FOLDS))].sid.values)
    REPORT['split_folds'] = {str(k): int(v) for k, v in _split.fold.value_counts().items()}
    del _split
    cov = check_cover(SIDS)
    REPORT['cover'] = cov
    step('cover', ok=cov['ok'], per_shard=cov['per_shard'])
    assert cov['ok'] and tuple(cov['per_shard'][s] for s in range(NSHARD)) == EXPECTED_SHARD_STRUCTS, cov
    # 5a. 段 2 の資源（v4b code/fe_v4/res）と族のコードの照合（TC の fams を v4b MANIFEST と）。配線と同じ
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

    # 5b. A′（kernel_sources taichiiiii/casmi26-fpnet06-aprime-fp16 の fpnet_aprime.pt、glob がちょうど 1 回、sha256 照合）
    ap = one(APRIME['file'], lambda p: APRIME['kernel'].split('/')[1] in str(p))
    REPORT['aprime'] = dict(path=str(ap), bytes=ap.stat().st_size, sha256=sha256_file(ap), expected=APRIME['sha256'])
    step('aprime', sha256=REPORT['aprime']['sha256'], expected=APRIME['sha256'])
    if APRIME['sha256'] == 'PENDING':
        REPORT['status'] = 'blocked_aprime_sha256_pending'
        return
    assert REPORT['aprime']['sha256'] == APRIME['sha256'], 'aprime sha256 mismatch'
    # A′ のカーネル自身の記録（同じ out/ の aprime_report.json）: status ok・重みの sha256・学習から外した fold を読み、
    # 外した fold は定数ではなくこの記録から engine_bank_gate に渡す（レビュー minor 4）
    _ar = ap.parent / 'aprime_report.json'
    try:
        _arj = json.loads(_ar.read_text())
        _ta = list(_arj.get('train_args') or [])
        _hold = _ta[_ta.index('--holdout') + 1].split(',') if '--holdout' in _ta else None
        _w = ((_arj.get('weights') or {}).get(APRIME['file']) or {}).get('sha256')
        REPORT['aprime_report'] = dict(path=str(_ar), status=_arj.get('status'), holdout=_hold, weights_sha256=_w,
                                       best_val=_arj.get('best_val'))
    except Exception as e:
        REPORT['aprime_report'] = dict(path=str(_ar), error=repr(e))
    _a = REPORT['aprime_report']
    _a['ok'] = bool(_a.get('status') == 'ok' and _a.get('weights_sha256') == APRIME['sha256']
                    and _a.get('holdout') == list(APRIME['holdout_folds']))
    step('aprime_report', ok=_a['ok'], holdout=_a.get('holdout'))
    if not _a['ok']:
        REPORT['status'] = 'blocked_aprime_report'
        return
    ok, why = engine_bank_gate(dict(APRIME, holdout_folds=_a['holdout']))
    REPORT['engine_bank_gate'] = dict(ok=ok, reason=why)
    if not ok:
        REPORT['status'] = 'blocked_engine_bank'
        return
    (R / 'work/fpnet_aprime.pt').symlink_to(ap)
    # fpnet.ModelBank（推論 v4n の読み方）と fpnet6.ModelBank（段 1 の --engine_models の読み方）で同じロジットか
    par = R / 'parity.py'
    par.write_text(PARITY_SRC)
    o = sh(f'cd {R} && CUDA_VISIBLE_DEVICES=1 {PY} {par} work/fpnet_aprime.pt work/fpnet_a.pt', timeout=900)
    try:
        REPORT['bank_parity'] = json.loads(o.strip().splitlines()[-1])
    except Exception:
        REPORT['bank_parity'] = dict(error=o[-3000:])
    step('bank_parity', **{k: v for k, v in REPORT['bank_parity'].items() if k != 'error'})
    _pd = REPORT['bank_parity'].get('own_max_abs_diff')
    REPORT['bank_parity_check'] = dict(own_max_abs_diff=_pd, tol=PARITY_TOL,
                                       ok=_pd is not None and float(_pd) <= PARITY_TOL)
    if not REPORT['bank_parity_check']['ok']:
        REPORT['status'] = 'stopped_bank_parity'
        return

    # 5c. 段 1（2 シャード同時。env = TC_ENV ＋ GPU 1 枚 ＋ PYTHONHASHSEED=0）
    sim = R / 'work/analysis/v1fe/sim1x'
    envs = {s: stage1_env(os.environ, TC_ENV, gpu) for s, gpu in zip(KERNEL_SHARDS, SHARD_GPU)}
    REPORT['stage1_hash_env'] = {}
    for s, env in envs.items():
        _hp = subprocess.run([sys.executable, '-c', HASH_PROBE_SRC], cwd=str(R), env=env, capture_output=True, text=True,
                             timeout=120)
        try:
            REPORT['stage1_hash_env'][str(s)] = json.loads(_hp.stdout.strip().splitlines()[-1])
        except Exception:
            REPORT['stage1_hash_env'][str(s)] = dict(error=(_hp.stdout + _hp.stderr)[-2000:])
        REPORT['stage1_hash_env'][str(s)]['CUDA_VISIBLE_DEVICES'] = env['CUDA_VISIBLE_DEVICES']
    step('stage1_hash_env', **{s: v.get('PYTHONHASHSEED') for s, v in REPORT['stage1_hash_env'].items()})
    assert all(v.get('PYTHONHASHSEED') == STAGE1_HASHSEED for v in REPORT['stage1_hash_env'].values()), REPORT['stage1_hash_env']
    procs, logs, cmds = {}, {}, {}
    t1 = time.time()
    for s in KERNEL_SHARDS:
        cmd = [sys.executable, 'work/analysis/fe_v4/simulate_v1ctx.py'] + TC_ARGS + TRIAL_ARGS + shard_args(s)
        cmds[str(s)] = cmd
        logs[s] = open(OUT / f'sim1_stdout_s{s}.log', 'w')
        procs[s] = subprocess.Popen(cmd, cwd=str(R), env=envs[s], stdout=logs[s], stderr=subprocess.STDOUT,
                                    start_new_session=True)
    REPORT['stage1_cmds'] = cmds
    step('stage1_started', shards=list(KERNEL_SHARDS))
    tmo = int(min(STAGE1_TIMEOUT_S, BUDGET - (time.time() - T0) - STAGE2_TIMEOUT_S - 900))
    REPORT['stage1_timeout_s'] = tmo
    def progress():
        out = {}
        for s in KERNEL_SHARDS:
            try:
                ln = [l for l in open(OUT / f'sim1_stdout_s{s}.log', errors='replace').read().splitlines() if 'structs' in l]
                out[str(s)] = ln[-1].strip() if ln else ''
            except Exception as e:
                out[str(s)] = repr(e)
        return out
    def monitor():
        while any(p.poll() is None for p in procs.values()):
            log('S1PROG ' + json.dumps(dict(t=el(), progress=progress()), ensure_ascii=False))
            time.sleep(600)
    threading.Thread(target=monitor, daemon=True).start()
    res = {}
    for s, p in procs.items():
        left = max(1.0, t1 + tmo - time.time())
        try:
            res[s] = (p.wait(timeout=left), False)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                res[s] = (p.wait(timeout=30), True)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                res[s] = (p.wait(), True)
    for fh in logs.values():
        fh.close()
    REPORT['stage1'] = {str(s): dict(rc=rc, timed_out=to) for s, (rc, to) in res.items()}
    REPORT['stage1_wall_s'] = round(time.time() - t1, 1)
    REPORT['stage1_progress_last'] = progress()
    step('stage1', **{f'rc{s}': rc for s, (rc, _) in res.items()}, wall_s=REPORT['stage1_wall_s'],
         timed_out=[s for s, (_, to) in res.items() if to])

    # 5d. 段 1 の出力を out/sim1x/ に写す（rows は併合した rows_<s>.npz・_meta.parquet・done、ctx はすべて）
    dst = OUT / 'sim1x'
    (dst / 'ctx').mkdir(parents=True, exist_ok=True)
    ok1 = all(rc == 0 and not to for rc, to in res.values())
    REPORT['stage1_rows_out'] = {}
    REPORT['stage1_check'] = {}
    for s in KERNEL_SHARDS:
        names = [f'rows_{s}.npz', f'rows_{s}_meta.parquet', f'rows_{s}_done_sids.txt']
        if not ok1:   # 途中で止まったら、続きから回せるように部分も残す
            names += sorted(p.name for p in sim.glob(f'rows_{s}_p[0-9][0-9][0-9]*'))
        for n in names:
            if (sim / n).exists():
                shutil.copy2(sim / n, dst / n)
                REPORT['stage1_rows_out'][n] = dict(bytes=(dst / n).stat().st_size, sha256=sha256_file(dst / n))
        for c in sorted((sim / 'ctx').glob(f'ctx_s{s}_c*.pkl')):
            shutil.copy2(c, dst / 'ctx' / c.name)
        if ok1:
            m = pd.read_parquet(sim / f'rows_{s}_meta.parquet')
            done = open(sim / f'rows_{s}_done_sids.txt').read().split()
            chk = check_shard_output(m, done, shard_sids(SIDS, s), s)
            with np.load(sim / f'rows_{s}.npz', allow_pickle=True) as z:
                chk['n_rows'] = int(z['X'].shape[0])
                chk['n_cols'] = int(z['X'].shape[1])
                chk['all_finite'] = bool(np.isfinite(z['X']).all())
                chk['g_matches_meta'] = bool(np.array_equal(np.unique(z['g']), np.sort(m.gid.values)))
                chk['rows_equal_n_cand'] = int(z['X'].shape[0]) == int(m.n_cand.sum())
            chk['n_ctx_files'] = len(list((dst / 'ctx').glob(f'ctx_s{s}_c*.pkl')))
            chk['ok'] = bool(chk['ok'] and chk['all_finite'] and chk['g_matches_meta'] and chk['rows_equal_n_cand']
                             and chk['n_cols'] == 94 and chk['n_ctx_files'] > 0)
            REPORT['stage1_check'][str(s)] = chk
    REPORT['stage1_ctx_bytes'] = int(sum(f.stat().st_size for f in (dst / 'ctx').glob('*.pkl')))
    step('stage1_outputs', ok1=ok1, checks={s: c.get('ok') for s, c in REPORT['stage1_check'].items()},
         ctx_bytes=REPORT['stage1_ctx_bytes'])
    if not ok1:
        REPORT['status'] = 'stage1_failed'
        return
    if not all(c['ok'] for c in REPORT['stage1_check'].values()):
        REPORT['status'] = 'stage1_check_failed'
        return

    # 5e. 段 2（6 族、作者の build_sim1x_loop.sh の最終パスと同じ --procs 3）。配線と同じ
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
    with open(sorted((sim / 'ctx').glob('ctx_s*_c*.pkl'))[0], 'rb') as fh:
        recs = pickle.load(fh)
    REPORT['ctx_zs_models'] = sorted({int(np.asarray(r['z_s']).shape[0]) for r in recs if 'z_s' in r})
    shutil.copytree(sim / 'feats', dst / 'feats', ignore=shutil.ignore_patterns('.slot*'))
    REPORT['stage2_feats_out'] = {str(f.relative_to(dst / 'feats')): sha256_file(f) for f in sorted((dst / 'feats').rglob('*.npz'))}
    nfam = {f: len(list((dst / 'feats' / f).glob('*.npz'))) for f in STAGE2_FAMS.split(',')}
    nctx = len(list((dst / 'ctx').glob('*.pkl')))
    REPORT['stage2_cover'] = dict(n_ctx=nctx, per_family=nfam, ok=all(v == nctx for v in nfam.values()))
    ok = bool(REPORT['ctx_zs_models'] == [3] and REPORT['stage2_cover']['ok'])
    REPORT['status'] = 'ok' if ok else 'stage2_check_failed'
    step('summary', status=REPORT['status'])

try:
    main()
except Exception as e:
    import traceback
    REPORT['status'] = 'error'
    REPORT['error'] = traceback.format_exc()[-4000:]
    log(REPORT['error'])
finally:
    save()
    try:
        shutil.copy2(OUT / 'trial_report.json', OUT / 'stage1_report.json')
    except Exception:
        pass
    log('V4B_1A_STAGE1', KERNEL_INDEX, REPORT['status'], el(), 's')
    log(dumps({k: REPORT.get(k) for k in ('status', 'cover', 'aprime', 'engine_bank_gate', 'bank_parity_check',
                                          'stage1_hash_env', 'stage1', 'stage1_wall_s', 'stage1_check', 'stage2',
                                          'ctx_zs_models', 'stage2_cover', 'mismatch')}))
'''

# ------------------------------------------------------------------ 段 3 ＋ CV の CPU カーネル
S3_STAGE = r'''    # 5. 版 1a の本番（段 3 ＋ 照会 fold の CV）。段 1・2 は 3 つの GPU カーネル（kernel_sources）の出力を読む
    REPORT['issue'] = 317
    REPORT['mode'] = 'v1a_stage3'
    import numpy as np, pandas as pd, pickle
    inp = Path('/kaggle/input')
    def one(pattern, must=None):
        hits = [p for p in inp.rglob(pattern) if must is None or must(p)]
        assert len(hits) == 1, (pattern, [str(h) for h in hits])
        return hits[0]
    # 5a. 段 2 の資源（v4b code/fe_v4/res）と族のコードの照合。配線と同じ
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

    # 5b. 3 つの段 1 のカーネルの出力: report が ok、A′ の sha256 が同じ、シャードが割り振りどおり、rows の sha256 が report と同じ
    sim = R / 'work/analysis/v1fe/sim1x'
    (sim / 'feats').mkdir(parents=True, exist_ok=True)
    REPORT['inputs_1a'] = {}
    rows_files = []
    for k, slug in enumerate(S1_SLUGS):
        name = slug.split('/')[1]
        rp = one('stage1_report.json', lambda p: name in str(p))
        r1 = json.loads(rp.read_text())
        kdir = rp.parent
        got = dict(report=str(rp), status=r1.get('status'), kernel_index=r1.get('kernel_index'),
                   shards=r1.get('kernel_shards'), aprime_sha256=(r1.get('aprime') or {}).get('sha256'),
                   hashseed={s: v.get('PYTHONHASHSEED') for s, v in (r1.get('stage1_hash_env') or {}).items()})
        got['ok'] = bool(got['status'] == 'ok' and got['kernel_index'] == k and got['shards'] == list(SHARD_PLAN[k])
                         and got['aprime_sha256'] == APRIME['sha256'] and APRIME['sha256'] != 'PENDING'
                         and all(v == STAGE1_HASHSEED for v in got['hashseed'].values()) and len(got['hashseed']) == 2)
        bad_sha = []
        for s in SHARD_PLAN[k]:
            for n in (f'rows_{s}.npz', f'rows_{s}_meta.parquet'):
                f = kdir / 'sim1x' / n
                if sha256_file(f) != r1['stage1_rows_out'][n]['sha256']:
                    bad_sha.append(n)
                os.symlink(f, sim / n)
            rows_files.append(str(sim / f'rows_{s}.npz'))
        for f in sorted((kdir / 'sim1x' / 'feats').rglob('*.npz')):
            rel = f.relative_to(kdir / 'sim1x' / 'feats')
            (sim / 'feats' / rel).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(f, sim / 'feats' / rel)
        got['rows_sha256_mismatch'] = bad_sha
        got['ok'] = bool(got['ok'] and not bad_sha)
        REPORT['inputs_1a'][name] = got
    step('inputs_1a', ok={n: v['ok'] for n, v in REPORT['inputs_1a'].items()})
    if not all(v['ok'] for v in REPORT['inputs_1a'].values()):
        REPORT['status'] = 'stopped_inputs_1a'
        return
    # 5c. すべての群が 6 族にあるか（train_v4_ranker.py は積集合に無い群を黙って落とす）
    metas = pd.concat([pd.read_parquet(f.replace('.npz', '_meta.parquet')) for f in rows_files], ignore_index=True)
    ugs = metas.shard.values.astype(np.int64) * 10_000_000 + metas.gid.values
    fam_ugs = {}
    for f in STAGE2_FAMS.split(','):
        us = set()
        for z in sorted((sim / 'feats' / f).glob('*.npz')):
            with np.load(z, allow_pickle=True) as d:
                us |= set(int(u) for u in d['ug'])
        fam_ugs[f] = us
    REPORT['family_cover'] = check_family_cover(ugs, fam_ugs)
    REPORT['rows_summary'] = dict(n_queries=int(len(metas)), n_structs=int(metas.sid.nunique()),
                                  shards=sorted(int(s) for s in metas.shard.unique()),
                                  regime={str(a): int(b) for a, b in metas.regime.value_counts().items()},
                                  fold={str(a): int(b) for a, b in metas.fold.value_counts().items()},
                                  has_truth=int(metas.has_truth.sum()))
    step('family_cover', ok=REPORT['family_cover']['ok'], n_groups=REPORT['family_cover']['n_groups'])
    if not REPORT['family_cover']['ok']:
        REPORT['status'] = 'stopped_family_cover'
        return
    fe_env = dict(os.environ, PYTHONIOENCODING='utf-8', NUMBA_NUM_THREADS='2', OMP_NUM_THREADS='2',
                  FE_SIM=str(sim / 'rows'), FE_CTX=str(sim / 'ctx'), FE_FEATS=str(sim / 'feats'))
    fe_env.pop('FE_EXTRA', None)

    # 5d. 段 3（README §2.3 の引数そのまま）。配線と同じ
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
    # 名前は配布と同じ（#317 §5）。差し替えノートは /kaggle/input/notebooks/<slug>/ranker_v4b.pkl を sha256 固定で読む
    shutil.copy2(outp, Path('/kaggle/working') / 'ranker_v4b.pkl')
    shutil.copy2(str(outp).replace('.pkl', '.json'), Path('/kaggle/working') / 'ranker_v4b.json')
    REPORT['ranker_out'] = dict(sha256=sha256_file(Path('/kaggle/working') / 'ranker_v4b.pkl'),
                                json_sha256=sha256_file(Path('/kaggle/working') / 'ranker_v4b.json'))

    # 5e. 照会 fold で分けたランカー CV（scripts/train/ranker_query_fold_cv.py をそのまま。ハイパラは v4b の json と assert）
    Q = Path('/tmp/Q')
    if Q.exists():
        shutil.rmtree(Q)
    (Q / 'scripts/train').mkdir(parents=True)
    (Q / 'scripts/train/ranker_query_fold_cv.py').write_bytes(CV_SRC.encode('utf-8'))
    assert sha256_file(Q / 'scripts/train/ranker_query_fold_cv.py') == CV_SRC_SHA256
    for rel, txt in CV_DOCS.items():
        (Q / rel).parent.mkdir(parents=True, exist_ok=True)
        (Q / rel).write_bytes(txt.encode('utf-8'))
    _ts = Q / 'data/ext/v4g/casmi26-v2-pool/train_structs.parquet'
    _ts.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(POOL / 'train_structs.parquet', _ts)
    _fo = one('structures.parquet', lambda p: FOLDS_DATASET.split('/')[1] in str(p))
    REPORT['cv_folds_file'] = dict(path=str(_fo), sha256=sha256_file(_fo), expected=FOLDS_SHA256)
    assert REPORT['cv_folds_file']['sha256'] == FOLDS_SHA256, 'folds sha256 mismatch'
    _fd = Q / 'data/ext/panel' / FOLDS_DATASET.split('/')[1] / 'structures.parquet'
    _fd.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(_fo, _fd)
    (R / 'v4b_only_cv.txt').write_text(only)
    cv_out = OUT / 'cv_v1a'
    cv_cmd = [sys.executable, str(Q / 'scripts/train/ranker_query_fold_cv.py'), 'cv', '--rows'] + rows_files + [
        '--out', str(cv_out), '--family-dir', str(sim / 'feats'), '--fams', STAGE3_FAMS,
        '--only', str(R / 'v4b_only_cv.txt'), '--label', 'v1a']
    REPORT['cv_cmd'] = cv_cmd
    t4 = time.time()
    p = subprocess.run(cv_cmd, cwd=str(Q), capture_output=True, text=True, timeout=CV_TIMEOUT_S)
    (OUT / 'cv_stdout.log').write_text(p.stdout + p.stderr)
    REPORT['cv_run'] = dict(rc=p.returncode, wall_s=round(time.time() - t4, 1), tail=(p.stdout + p.stderr)[-3000:])
    try:
        rep = json.loads((cv_out / 'report.json').read_text())
        REPORT['cv'] = {k: rep.get(k) for k in ('status', 'missing_sets', 'overall', 'per_fold', 'per_set',
                                                'l13_truth_lib_max', 'folds_log', 'n_rows', 'n_features',
                                                'per_query_sha256', 'v4b_json_sha256', 'scope_note')}
    except Exception as e:
        REPORT['cv'] = dict(error=repr(e))
    step('cv', rc=p.returncode, status=(REPORT.get('cv') or {}).get('status'), wall_s=REPORT['cv_run']['wall_s'])
    ok = bool(chk['ok'] and p.returncode == 0 and (REPORT.get('cv') or {}).get('status') in ('complete', 'incomplete'))
    REPORT['status'] = 'ok' if ok else 'stage3_or_cv_failed'
    step('summary', status=REPORT['status'], cv_status=(REPORT.get('cv') or {}).get('status'))

try:
    main()
except Exception as e:
    import traceback
    REPORT['status'] = 'error'
    REPORT['error'] = traceback.format_exc()[-4000:]
    log(REPORT['error'])
finally:
    save()
    log('V4B_1A_STAGE3', REPORT['status'], el(), 's')
    log(dumps({k: REPORT.get(k) for k in ('status', 'inputs_1a', 'family_cover', 'rows_summary', 'stage3',
                                          'ranker_format', 'ranker_out', 'cv_run', 'cv', 'mismatch')}))
'''


# ------------------------------------------------------------------ 組み立て
def _head(header):
    assert base.RUNNER.count(base._STAGE1_MARK) == 1
    head = base.RUNNER.split(base._STAGE1_MARK)[0]
    assert head.count(BASE_HEADER) == 1 and head.count(BASE_BUDGET) == 1
    return head.replace(BASE_HEADER, header).replace(BASE_BUDGET, BUDGET_1A)


def wiring_head():
    """配線（99734ee）の生成器と同じ置き換えで作った head（指紋の head_sha256 と照合する）。"""
    head = base.RUNNER.split(base._STAGE1_MARK)[0]
    return head.replace(BASE_HEADER, WIRING_HEADER).replace(BASE_BUDGET, WIRING_BUDGET).lstrip("\n")


def _expected(spec_readme, v4g_manifest, v4b_manifest):
    import sim1_trial as st
    exp_data = st.expected_inputs(spec_readme.read_text(), json.loads(v4g_manifest.read_text()),
                                  json.loads(v4b_manifest.read_text()))
    exp_code = st.expected_code(json.loads(v4b_manifest.read_text()))
    assert all(e["sha256"] and len(e["sha256"]) == 64 for e in exp_data.values())
    sources = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in (
        ("casmi26-spec-cache/docs/README.md", spec_readme),
        ("casmi26-attributed-v4g-reproduction-assets/MANIFEST.json", v4g_manifest),
        ("casmi26-v4b-models/MANIFEST.json", v4b_manifest))}
    return exp_data, exp_code, sources


def aprime_bank(sha256):
    return dict(name="A′", kernel=APRIME_KERNEL, file="fpnet_aprime.pt", sha256=sha256 or PENDING,
                holdout_folds=list(vf.A_HOLDOUT_FOLDS))


def _consts(kind, slug, exp, aprime_sha256, k=None):
    exp_data, exp_code, sources = exp
    lines = [
        "# ---- 定数（scripts/train/make_v4b_stage1_full_kernel.py が埋め込む） ----",
        f"SLUG = {slug!r}",
        f"MODE = {('v1a_stage1' if kind == 's1' else 'v1a_stage3')!r}",
        f"TC_ARGS = {TC_ARGS_1A!r}",
        f"TRIAL_ARGS = {TRIAL_ARGS_1A!r}",
        f"TC_ENV = {base.TC_ENV!r}",
        f"PIP = {base.PIP!r}",
        f"EXP_DATA = json.loads({json.dumps(exp_data, ensure_ascii=False)!r})",
        f"EXP_CODE = json.loads({json.dumps(exp_code)!r})",
        f"EMBED_SOURCES = {sources!r}",
        f"APRIME = {aprime_bank(aprime_sha256)!r}",
        f"PARITY_TOL = {PARITY_TOL!r}",
        f"S1_SLUGS = {S1_SLUGS!r}",
    ]
    if kind == "s1":
        lines += [
            f"KERNEL_INDEX = {k!r}",
            f"KERNEL_SHARDS = {vf.SHARD_PLAN[k]!r}",
            f"HASH_PROBE_SRC = {HASH_PROBE_SRC!r}",
            "STAGE1_TIMEOUT_S = int(9.5 * 3600)",
            "STAGE2_TIMEOUT_S = int(1.5 * 3600)",
            f"PARITY_SRC = {PARITY_SRC!r}",
        ]
    else:
        # バイトのまま（read_text は CRLF を LF にするので、ranker_v4b.json の sha256 照合が外れる）
        cv_src = CV_PY.read_bytes().decode("utf-8")
        docs = {rel: (ROOT / rel).read_bytes().decode("utf-8") for rel in CV_DOCS}
        lines += [
            "STAGE3_TIMEOUT_S = int(3 * 3600)",
            "CV_TIMEOUT_S = int(7 * 3600)",
            f"FOLDS_DATASET = {FOLDS_DATASET!r}",
            f"FOLDS_SHA256 = {FOLDS_SHA256!r}",
            f"CV_SRC = {cv_src!r}",
            f"CV_SRC_SHA256 = {hashlib.sha256(cv_src.encode()).hexdigest()!r}",
            f"CV_DOCS = {docs!r}",
        ]
    return "\n".join(lines)


def _nb(md, cells_src):
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    cells = [{"cell_type": "markdown", "metadata": {}, "source": md}] + [code(s) for s in cells_src]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def _meta(slug, title, gpu, kernel_sources, extra_datasets=()):
    m = {"id": slug, "title": title, "code_file": "notebook.ipynb", "language": "python",
         "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
         "enable_internet": True, "keywords": (["gpu", "chemistry"] if gpu else ["chemistry"]),
         "dataset_sources": list(base.DATASETS) + list(extra_datasets),
         "kernel_sources": list(kernel_sources), "competition_sources": [], "model_sources": []}
    if gpu:
        m["machine_shape"] = "NvidiaTeslaT4"
    return m


def build_s1(k, exp, aprime_sha256=None):
    slug = S1_SLUGS[k]
    md = (f"# casmi26 v4b 版 1a 本番 段 1＋段 2（カーネル {k}: シャード {vf.SHARD_PLAN[k][0]}・{vf.SHARD_PLAN[k][1]}）\n\n"
          "TC `ahmedberatozer/casmi26-training-code` の段 1 `simulate_v1ctx.py` を作者の引数のまま（README §2.3）全構造で回す。"
          "変えるのはエンジンのバンクだけ（自前 A′ = TC 06 既定、`taichiiiii/casmi26-fpnet06-aprime-fp16` の `fpnet_aprime.pt`、"
          "sha256 固定）。2 シャードを GPU 0・1 で同時に回し、env に `PYTHONHASHSEED=0`（#317 issuecomment-7250613655）。"
          "続けて段 2 `build_feats.py`（6 族）をそのシャードの ctx で回す。rows・ctx・族は `/kaggle/working/out/sim1x/`、"
          "記録は `out/stage1_report.json`。段 3 と照会 fold の CV は `taichiiiii/casmi26-v4b-s3full`（CPU）。"
          "生成: `scripts/train/make_v4b_stage1_full_kernel.py`。")
    src = [base.module_source(), base.module_source("v4b_stage1_full.py"), _consts("s1", slug, exp, aprime_sha256, k),
           _head(S1_HEADER).lstrip("\n") + S1_STAGE]
    return _nb(md, src), _meta(slug, f"casmi26 v4b s1full k{k}", True, [APRIME_KERNEL])


def build_s3(exp, aprime_sha256=None):
    md = ("# casmi26 v4b 版 1a 本番 段 3＋照会 fold のランカー CV（CPU）\n\n"
          "`taichiiiii/casmi26-v4b-s1full-k0〜k2` の出力（6 シャードの rows と 6 族）を読み、TC の段 3 `train_v4_ranker.py` を"
          "作者の引数のまま回して `ranker_v4b.pkl`（配布と同じ形式・同じ 160 特徴）を作る。続けて "
          "`scripts/train/ranker_query_fold_cv.py`（#333）で照会構造の fold（fold_identity）の外の MRR@25 を、型 4"
          "（np, nplib, syn, plusk）と組 3（c1, c2, c3）ごとに `out/cv_v1a/report.json` に書く（判定は版 2 との compare で、"
          "ここではしない）。生成: `scripts/train/make_v4b_stage1_full_kernel.py`。")
    src = [base.module_source(), base.module_source("v4b_stage1_full.py"), _consts("s3", S3_SLUG, exp, aprime_sha256),
           _head(S3_HEADER).lstrip("\n") + S3_STAGE]
    return _nb(md, src), _meta(S3_SLUG, "casmi26 v4b s3full", False, S1_SLUGS, [FOLDS_DATASET])


def build_all(spec_readme, v4g_manifest, v4b_manifest, aprime_sha256=None):
    exp = _expected(spec_readme, v4g_manifest, v4b_manifest)
    out = {S1_SLUGS[k]: build_s1(k, exp, aprime_sha256) for k in range(len(vf.SHARD_PLAN))}
    out[S3_SLUG] = build_s3(exp, aprime_sha256)
    return out


# ------------------------------------------------------------------ 配線のノートとの差（指紋）
_CMD_PAT = ("simulate_v1ctx.py", "build_feats.py", "train_v4_ranker.py", "'--only', only]", "fe_env = dict(",
            "FE_SIM=str(", "fe_env.pop(")
_STAGE_MARK = re.compile(r"^    # 5\. ", re.M)


def _src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def fingerprint(nb, meta):
    """ノートの指紋: 埋め込みモジュールの sha256、定数（名前 → 値のソースの sha256）、head の sha256、段の step の並び、
    TC の段 2・3 を起こす行、metadata。"""
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 4, len(cells)
    mod1, mod2, consts, runner = (_src(c) for c in cells)
    tree = ast.parse(consts)
    cv = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            seg = ast.get_source_segment(consts, node.value)
            cv[node.targets[0].id] = hashlib.sha256(seg.encode()).hexdigest()
    m = _STAGE_MARK.search(runner)
    assert m, "stage mark not found"
    head, stage = runner[:m.start()], runner[m.start():]
    steps = re.findall(r"step\('([a-z0-9_]+)'", stage)
    cmd_lines = [ln.strip() for ln in stage.splitlines()
                 if any(p in ln for p in _CMD_PAT) and not ln.strip().startswith("#")]
    return dict(module_sim1_trial_sha256=hashlib.sha256(mod1.encode()).hexdigest(),
                module2_first_line=mod2.splitlines()[0], consts=cv,
                head_sha256=hashlib.sha256(head.encode()).hexdigest(), head_lines=len(head.splitlines()),
                steps=steps, cmd_lines=cmd_lines, metadata=meta)


# 差の区分（カード t_bfea2e84 手順 3 の 6 つ）。ここに無い差が出たら生成を止める
ALLOWED = {
    "consts_removed": {"OWN_FPNET": "aprime_input", "OWN_SIM_BANK": "aprime_input", "TRIAL1": "drop_wiring_compare",
                       "TIED_GIDS": "drop_wiring_compare",
                       # 段を別のカーネルへ移したので、そのカーネルで使わない定数（シャードの割り振り）
                       "HASH_PROBE_SRC": "shard_plan", "PARITY_SRC": "shard_plan", "STAGE1_TIMEOUT_S": "shard_plan",
                       "STAGE2_TIMEOUT_S": "shard_plan", "STAGE3_TIMEOUT_S": "shard_plan"},
    "consts_changed": {"SLUG": "shard_plan", "MODE": "shard_plan", "TC_ARGS": "aprime_input",
                       "TRIAL_ARGS": "structs_full", "STAGE1_TIMEOUT_S": "structs_full",
                       "STAGE2_TIMEOUT_S": "structs_full", "STAGE3_TIMEOUT_S": "structs_full"},
    "consts_added": {"APRIME": "aprime_input", "S1_SLUGS": "shard_plan", "KERNEL_INDEX": "shard_plan",
                     "KERNEL_SHARDS": "shard_plan", "CV_TIMEOUT_S": "cv_after_stage3", "FOLDS_DATASET": "cv_after_stage3",
                     "FOLDS_SHA256": "cv_after_stage3", "CV_SRC": "cv_after_stage3", "CV_SRC_SHA256": "cv_after_stage3",
                     "CV_DOCS": "cv_after_stage3"},
    "steps_removed": {"trial1_ref": "drop_wiring_compare", "tie_list": "drop_wiring_compare",
                      "rows_vs_trial1_v2": "drop_wiring_compare",
                      # 段 3 は s3 のカーネルへ、段 1・2 は s1 のカーネルへ（シャードの割り振り）
                      "stage3": "shard_plan", "stage3_failure": "shard_plan", "bank_parity": "shard_plan",
                      "stage1_hash_env": "shard_plan", "stage1": "shard_plan", "stage2": "shard_plan"},
    "steps_added": {"cover": "shard_plan", "aprime": "aprime_input", "aprime_report": "aprime_input", "stage1_started": "shard_plan",
                    "stage1_outputs": "shard_plan", "inputs_1a": "shard_plan", "family_cover": "shard_plan",
                    "cv": "cv_after_stage3"},
    "cmd_lines": {
        "cmd = [sys.executable, 'work/analysis/fe_v4/simulate_v1ctx.py'] + TC_ARGS + TRIAL_ARGS":
            ("cmd = [sys.executable, 'work/analysis/fe_v4/simulate_v1ctx.py'] + TC_ARGS + TRIAL_ARGS + shard_args(s)",
             "shard_plan"),
    },
    "metadata": {"id": "shard_plan", "title": "shard_plan", "kernel_sources": "aprime_input",
                 "enable_gpu": "shard_plan", "keywords": "shard_plan", "machine_shape": "shard_plan",
                 "dataset_sources": "cv_after_stage3"},
    "head_lines": {WIRING_HEADER: "shard_plan", WIRING_BUDGET.strip(): "structs_full"},
}
CATEGORIES = ("structs_full", "aprime_input", "shard_plan", "hashseed", "cv_after_stage3", "drop_wiring_compare")


# kernel_sources の差: s1 は A′ の入力（配線の full-train-s2・試走 1 を外す）、s3 は 3 つの段 1 のカーネル
META_BY_KIND = {"s1": {"kernel_sources": "aprime_input"}, "s3": {"kernel_sources": "shard_plan"}}


def diff_vs_wiring(fp_new, fp_wiring, head_new, head_wiring, kind="s1"):
    """差をすべて区分に当てる。区分の無い差があれば AssertionError。戻り値: 差の一覧（区分つき）。"""
    out = []
    assert fp_new["module_sim1_trial_sha256"] == fp_wiring["module_sim1_trial_sha256"], "sim1_trial.py differs"
    out.append(dict(kind="module2", old=fp_wiring["module2_first_line"], new=fp_new["module2_first_line"],
                    category="drop_wiring_compare",
                    note="v4b_retrain.py（配線の比べの関数を含む）→ v4b_stage1_full.py（99734ee から写した関数 ＋ 割り振り・env・見込み）"))
    cw, cn = fp_wiring["consts"], fp_new["consts"]
    for n in sorted(set(cw) - set(cn)):
        cat = ALLOWED["consts_removed"].get(n)
        assert cat, f"unexpected removed const {n}"
        out.append(dict(kind="const_removed", name=n, category=cat))
    for n in sorted(set(cn) - set(cw)):
        cat = ALLOWED["consts_added"].get(n)
        assert cat, f"unexpected added const {n}"
        out.append(dict(kind="const_added", name=n, category=cat))
    for n in sorted(set(cn) & set(cw)):
        if cn[n] != cw[n]:
            cat = ALLOWED["consts_changed"].get(n)
            assert cat, f"unexpected changed const {n}"
            out.append(dict(kind="const_changed", name=n, category=cat))
    # head: 置き換えた 2 行だけ
    dl = [l for l in difflib.ndiff(head_wiring.splitlines(), head_new.splitlines()) if l[:2] in ("- ", "+ ")]
    for l in dl:
        if l.startswith("- "):
            cat = ALLOWED["head_lines"].get(l[2:].strip())
            assert cat, f"unexpected head line removed: {l}"
            out.append(dict(kind="head_line", old=l[2:], category=cat))
    assert sum(l.startswith("+ ") for l in dl) == sum(l.startswith("- ") for l in dl) == 2, dl
    sw, sn = fp_wiring["steps"], fp_new["steps"]
    for n in sorted(set(sw) - set(sn)):
        cat = ALLOWED["steps_removed"].get(n)
        assert cat, f"unexpected removed step {n}"
        out.append(dict(kind="step_removed", name=n, category=cat))
    for n in sorted(set(sn) - set(sw)):
        cat = ALLOWED["steps_added"].get(n)
        assert cat, f"unexpected added step {n}"
        out.append(dict(kind="step_added", name=n, category=cat))
    # 共通の step は配線と同じ順
    common = [s for s in sn if s in sw]
    assert common == [s for s in sw if s in common], (common, sw)
    # TC を起こす行: 配線にある行は、新しいノートにある限り同じ文字列（段 1 の行だけはシャードの引数を足す）
    for ln in fp_new["cmd_lines"]:
        if ln in fp_wiring["cmd_lines"]:
            continue
        hit = [(o, n) for o, (n, _) in ALLOWED["cmd_lines"].items() if n == ln]
        assert hit and hit[0][0] in fp_wiring["cmd_lines"], f"unexpected command line: {ln}"
        out.append(dict(kind="cmd_line", old=hit[0][0], new=ln, category=ALLOWED["cmd_lines"][hit[0][0]][1]))
    mw, mn = fp_wiring["metadata"], fp_new["metadata"]
    for kk in sorted(set(mw) | set(mn)):
        if mw.get(kk) != mn.get(kk):
            cat = META_BY_KIND[kind].get(kk) or ALLOWED["metadata"].get(kk)
            assert cat, f"unexpected metadata diff {kk}"
            out.append(dict(kind="metadata", name=kk, old=mw.get(kk), new=mn.get(kk), category=cat))
    assert all(d["category"] in CATEGORIES for d in out)
    return out


# 指紋では見えない段の本文の差（手で書く。レビューで本文と照らす）
BODY_NOTES = {
    "s1": [
        dict(kind="body", category="aprime_input",
             note="parity の相手を自前 fpnet_final（配線）から A′ に替え、tol（1e-3）を越えたら段 1 の前に止める"
                  "（配線では判定 1 の一部として記録だけ）"),
        dict(kind="body", category="aprime_input",
             note="A′ の aprime_report.json（status ok・重みの sha256・--holdout）を読み、外した fold は記録の値で engine_bank_gate に渡す"),
        dict(kind="body", category="shard_plan",
             note="段 1 は subprocess.run 1 本 → Popen 2 本（ログはファイル直書き、10 分おきに S1PROG を出す）。打ち切りは "
                  "min(STAGE1_TIMEOUT_S, BUDGET − 経過 − STAGE2_TIMEOUT_S − 900 s)。途中で止まれば parts も out に残す"),
        dict(kind="body", category="shard_plan",
             note="段 1 の出力の点検（check_shard_output: done = そのシャードの全構造、94 列、有限、行 = n_cand、ctx がある）と、"
                  "段 2 の族のファイル数 = ctx の数。rows・ctx・族を out/sim1x/ に写し、trial_report.json を stage1_report.json にも写す"),
        dict(kind="body", category="drop_wiring_compare",
             note="段 3・配布のランカーの切片での採点（distributed_ranker_on_slice）は s1 では回さない（段 3 は s3 へ）"),
    ],
    "s3": [
        dict(kind="body", category="shard_plan",
             note="段 1・2 を回さず、3 つの s1 の stage1_report.json（status ok・kernel_index・シャード・A′ の sha256・"
                  "PYTHONHASHSEED '0'）と rows の sha256 を照合し、rows と族を symlink で 1 つの sim1x に集める"),
        dict(kind="body", category="shard_plan",
             note="段 3 の前に check_family_cover（全群が 6 族にある）。train_v4_ranker.py が積集合に無い群を黙って落とすため"),
        dict(kind="body", category="shard_plan",
             note="ランカーの出力先を out/ranker_v4b_wiring_slice.pkl（配線）から /kaggle/working/ranker_v4b.pkl・.json "
                  "（配布と同じ名前、#317 §5）に替えた"),
        dict(kind="body", category="drop_wiring_compare",
             note="配布のランカーでの採点（distributed_ranker_on_slice、配布のランカーは同じ構造で学習しているので記録だけだった）をやめ、"
                  "照会 fold の CV に置き換えた"),
        dict(kind="body", category="cv_after_stage3",
             note="段 3 の後に ranker_query_fold_cv.py cv を /tmp/Q に置いて回す（ROOT 相対のパスに train_structs・fold 表を symlink、"
                  "docs の json はバイトのまま）"),
    ],
}


def check_hashseed_in_stage1(nb):
    """T3: 段 1 の子プロセスの env が stage1_env（PYTHONHASHSEED=STAGE1_HASHSEED を入れる）で作られていること。"""
    runner = _src([c for c in nb["cells"] if c["cell_type"] == "code"][-1])
    return ("envs = {s: stage1_env(os.environ, TC_ENV, gpu)" in runner and "env=envs[s]" in runner
            and "assert all(v.get('PYTHONHASHSEED') == STAGE1_HASHSEED" in runner)


def source_bytes(nb):
    """kernels push が送る大きさ（出力を空に、source を結合、json.dumps 既定）。"""
    nb2 = json.loads(json.dumps(nb))
    for c in nb2["cells"]:
        if isinstance(c["source"], list):
            c["source"] = "".join(c["source"])
    return len(json.dumps(nb2).encode())


def write_all(built, check_wiring=True):
    fp_w = json.loads(FINGERPRINT.read_text()) if check_wiring else None
    diffs = {}
    for slug, (nb, meta) in built.items():
        n = base.check(nb)
        nbytes = source_bytes(nb)
        assert nbytes < 1_000_000, (slug, nbytes)
        if fp_w is not None:
            assert hashlib.sha256(wiring_head().encode()).hexdigest() == fp_w["head_sha256"], "wiring head changed"
            runner = _src(nb["cells"][-1])
            head_new = runner[:_STAGE_MARK.search(runner).start()]
            kind = "s3" if slug == S3_SLUG else "s1"
            diffs[slug] = diff_vs_wiring(fingerprint(nb, meta), fp_w, head_new, wiring_head(), kind)
            diffs[slug] += BODY_NOTES[kind]
            if kind == "s1":
                assert check_hashseed_in_stage1(nb), slug
                diffs[slug].append(dict(kind="stage1_env", new="stage1_env(os.environ, TC_ENV, gpu)（PYTHONHASHSEED=0）",
                                        category="hashseed"))
        d = ROOT / "kernels" / slug.split("/")[1]
        d.mkdir(parents=True, exist_ok=True)
        (d / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("wrote", d, "code cells", n, "source bytes", nbytes)
    return diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-readme", type=Path, required=True)
    ap.add_argument("--v4g-manifest", type=Path, required=True)
    ap.add_argument("--v4b-manifest", type=Path, required=True)
    ap.add_argument("--aprime-sha256", default=None)
    a = ap.parse_args()
    if a.aprime_sha256 is not None:
        assert re.fullmatch(r"[0-9a-f]{64}", a.aprime_sha256), a.aprime_sha256
    built = build_all(a.spec_readme, a.v4g_manifest, a.v4b_manifest, a.aprime_sha256)
    diffs = write_all(built)
    est = vf.plan_estimate()
    assert est["all_within_limit"], est
    DIFF_OUT.write_text(json.dumps(dict(wiring_fingerprint=str(FINGERPRINT.relative_to(ROOT)), categories=CATEGORIES,
                                        diffs=diffs, estimate=est), ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(est, indent=1))


if __name__ == "__main__":
    main()
