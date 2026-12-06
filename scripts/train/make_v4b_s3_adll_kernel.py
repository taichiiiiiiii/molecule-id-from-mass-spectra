#!/usr/bin/env python3
"""#187 (a): 版 1a の段 3（CPU の s3）に付加イオンの族 `adll` を 7 番目の族として足す変種のカーネルを作る（push しない）。

    python scripts/train/make_v4b_s3_adll_kernel.py --base-notebook <#339 の kernels/casmi26-v4b-s3full/notebook.ipynb>

元: #339（`make_v4b_stage1_full_kernel.py`、877086f からバイトのまま写した。テストで sha256 を固定）の `build_s3`。
変種は元のノートを作り直し（`--base-notebook` とバイトが同じことを確かめる）、そこに次の決まった置き換えだけを加える。
置き換えはどれも当たる回数を assert する（EDITS）:
  E1   段 1 のカーネルの ctx も sim/ctx に symlink する（族を作るのに候補の鍵・SMILES が要る）
  E2   対照（版 1a そのもの: 段 3 ＋ cv_v1a）の後に 5f を足す: 予測器 → 族 → L13 の関門 → 変種の CV → compare → 変種の段 3。
       最後の status に 5f の status（compared / stopped_l13）を入れる
  E4   最後のログに adll を足す
  E5a  REPORT の issue・mode
  E5b  記録の名前（trial_report.json → adll_report.json）
  E6   最後のログの見出し
さらに、モジュールのセル（adduct_ll_queryfold.py（#344 48266b8 から写したもの）と adll_family.py を書いて import し、
5f の本体 `adll_stage` を定義する）を 1 つ、定数のセルの後に挿む。metadata は slug・title・competition_sources だけ変える。
ハイパラ（v4b の params・rounds・seeds、予測器の LightGBM の既定）は 1 つも変えない。
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import make_v4b_stage1_full_kernel as mk  # noqa: E402
import adll_family as AF  # noqa: E402

SLUG = f"{mk.OWNER}/casmi26-v4b-s3full-adll"
KDIR = ROOT / "kernels" / SLUG.split("/")[1]
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
AQ_PY = ROOT / "scripts" / "research" / "adduct_ll_queryfold.py"
AF_PY = ROOT / "scripts" / "train" / "adll_family.py"
# 写したファイルの sha256（元の PR の head の blob と同じ。テストで照合）
COPIED_SHA256 = {
    "scripts/train/make_v4b_stage1_full_kernel.py": "35b8dd044884ad0c953214f80220408e32372b85d897b4a05ec3ef8838bc7732",   # #339 877086f
    "scripts/train/v4b_stage1_full.py": "b12e25d2455b964ab61d70140308105245b38ea441e5f90853a588a2ac6ba745",               # #339 877086f
    "scripts/research/adduct_ll_queryfold.py": "0d989af59511b99e8f5fc5a845b3740f26c5b8f8d9b45151779537696b0bea08",       # #344 48266b8
}
BASE_NOTEBOOK_SHA256 = "4ce7cdc51cb15a9e102ee87fdd94c503c1244b9f288832275b35d963f5d13455"   # #339 877086f の s3full のノート
REPORT_NAME = "adll_report.json"

# ------------------------------------------------------------------ 置き換え（old, new, 当たる回数）
E1_OLD = "        got['rows_sha256_mismatch'] = bad_sha\n"
E1_NEW = ("        for c in sorted((kdir / 'sim1x' / 'ctx').glob('ctx_s*_c*.pkl')):   # #187 adll: 族に候補の鍵・SMILES が要る\n"
          "            (sim / 'ctx').mkdir(parents=True, exist_ok=True)\n"
          "            os.symlink(c, sim / 'ctx' / c.name)\n" + E1_OLD)
E2_OLD = "    REPORT['status'] = 'ok' if ok else 'stage3_or_cv_failed'\n"
E2_NEW = ("    # 5f. #187 付加イオンの族 adll（7 番目の族、scripts/train/adll_family.py）。対照（上の cv_v1a）と同じ rows・fold で比べる\n"
          "    REPORT['adll'] = dict(status='started')   # adll_stage が途中まで書く（落ちても REPORT に残る）\n"
          "    if ok:\n"
          "        adll_stage(REPORT['adll'], R, OUT, sim, POOL, Q, one, metas, rows_files, only, fe_env, cv_out, ref_json, step)\n"
          "    else:\n"
          "        REPORT['adll']['status'] = 'skipped_control_failed'\n"
          "    step('adll', status=REPORT['adll'].get('status'), decision=REPORT['adll'].get('decision'))\n"
          "    ok_ctrl = ok\n"
          "    ok = bool(ok and REPORT['adll'].get('status') in ADLL_DONE)\n" + E2_OLD +
          "    if ok_ctrl and not ok:   # 対照は通り、5f が別の出口で終わった（stopped_time など）。対照の失敗と分ける\n"
          "        REPORT['status'] = 'adll_' + str(REPORT['adll'].get('status'))\n")
E4_OLD = "                                          'ranker_format', 'ranker_out', 'cv_run', 'cv', 'mismatch')}))\n"
E4_NEW = "                                          'ranker_format', 'ranker_out', 'cv_run', 'cv', 'adll', 'mismatch')}))\n"
E5a_OLD = "    REPORT['issue'] = 317\n    REPORT['mode'] = 'v1a_stage3'\n"
E5a_NEW = "    REPORT['issue'] = [317, 187]\n    REPORT['mode'] = 'v1a_stage3_adll'\n"
E5b_OLD = "    (OUT / 'trial_report.json').write_text(dumps(REPORT))\n"
E5b_NEW = f"    (OUT / {REPORT_NAME!r}).write_text(dumps(REPORT))\n"
E6_OLD = "    log('V4B_1A_STAGE3', REPORT['status'], el(), 's')\n"
E6_NEW = "    log('V4B_1A_STAGE3_ADLL', REPORT['status'], el(), 's')\n"
EDITS = [("E1", E1_OLD, E1_NEW, 1), ("E2", E2_OLD, E2_NEW, 1), ("E4", E4_OLD, E4_NEW, 1),
         ("E5a", E5a_OLD, E5a_NEW, 1), ("E5b", E5b_OLD, E5b_NEW, 1), ("E6", E6_OLD, E6_NEW, 1)]

# ------------------------------------------------------------------ 足すセル（モジュール ＋ 5f の本体）
ADLL_CELL = r'''# ---- #187 adll: モジュール（adduct_ll_queryfold.py = #344 48266b8、adll_family.py）と 5f の本体 ----
import hashlib as _hl, os as _os, sys as _sys
from pathlib import Path as _P
_ADLL = _P('/tmp/adll')
for _rel, _src, _sha in ADLL_MODULES:
    _f = _ADLL / _rel
    _f.parent.mkdir(parents=True, exist_ok=True)
    _f.write_bytes(_src.encode('utf-8'))
    assert _hl.sha256(_f.read_bytes()).hexdigest() == _sha, _rel
_sys.path.insert(0, str(_ADLL / 'scripts' / 'research')); _sys.path.insert(0, str(_ADLL / 'scripts' / 'train'))
ADLL_DONE = ('compared', 'stopped_l13')


def adll_stage(rep, R, OUT, sim, POOL, Q, one, metas, rows_files, only, fe_env, cv_a, ref_json, step):
    import ast, pickle, shutil, subprocess, time
    import numpy as np, pandas as pd
    import adduct_ll_queryfold as AQ
    import adll_family as AF
    rep.update(status='started', design=dict(labels=list(AF.LABELS), cols=list(AF.COLS), enveda_libs=list(AF.ENVEDA_LIBS),
                                             p_clip=AF.P_CLIP, n_pred_folds=AF.N_PRED_FOLDS, lgb_params=AQ.LGB_PARAMS,
                                             num_rounds=AQ.NUM_ROUNDS, hold_folds=list(AQ.HOLD_FOLDS)))
    t0 = time.time()
    nproc = max(1, (_os.cpu_count() or 2))
    # (a) 照合: TC の LIBS・ADDUCT_LIST・split、ラベルの並び
    libs_src = (R / 'src/casmi/build.py').read_text()
    libs = [ast.literal_eval(n.value) for n in ast.parse(libs_src).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'LIBS'][0]
    assert tuple(libs) == AF.TC_LIBS, libs
    assert tuple(AQ.LABELS) == AF.LABELS
    _sys.path.insert(0, str(R / 'src'))
    from casmi import chem
    alist = list(chem.ADDUCT_LIST)
    assert all(a in alist for a in AF.LABELS)
    split_p = R / 'work/split.parquet'
    assert AQ.sha256(split_p) == AQ.SPLIT_SHA, 'split.parquet sha256'
    import rdkit, lightgbm
    rep['versions'] = dict(rdkit=rdkit.__version__, lightgbm=lightgbm.__version__, numpy=np.__version__, pandas=pd.__version__)
    # (b) 照会の付加イオン（spec_meta の行 = TC の Library の行）
    sm = pd.read_parquet(R / 'work/spec_meta.parquet', columns=['sid', 'lib', 'adduct_ix'])
    s_sid, s_lib, s_aix = sm.sid.to_numpy(), sm.lib.to_numpy(), sm.adduct_ix.to_numpy()
    qy, qenv = {}, {}
    mug = metas.shard.values.astype(np.int64) * 10_000_000 + metas.gid.values.astype(np.int64)
    for ug, sid, qlib, qidx in zip(mug, metas.sid.values, metas.qlib.values, metas.qidx.values):
        qi = np.asarray(list(qidx), np.int64)
        assert (s_sid[qi] == sid).all() and (s_lib[qi] == qlib).all(), ('qidx', ug)
        qy[int(ug)] = AF.query_labels([alist[int(a)] for a in s_aix[qi]])
        qenv[int(ug)] = int(qlib) in AF.ENVEDA_LIBS
    rep['queries'] = dict(n=len(qy), enveda=int(sum(qenv.values())))
    step('adll_queries', **rep['queries'])
    # (c) 予測器（#344 の作り方、照会 fold の構造を学習に入れない、予測の fold 5 × 4 ラベル）
    tp = one('train.parquet', lambda p: p.parent.name.lower() == COMP.lower())
    rows = AQ.read_enveda_rows(tp, libs=(AF.TRAIN_LIB,))
    lab = AQ.labels_from_rows(rows)
    smi = AQ.first_smiles(rows)
    st = pd.read_parquet(POOL / 'train_structs.parquet', columns=['sid', 'inchikey14', 'key', 'rawkey'])
    sp = pd.read_parquet(split_p, columns=['sid', 'fold'])
    st = st.merge(sp, on='sid', how='left', validate='one_to_one')
    st['fold'] = st.fold.fillna('train')
    tr, tkeys, cnt = AF.training_set(st, lab.index, AQ.exclusion, AQ.HOLD_FOLDS)
    train_keyset = set(tkeys)
    qkeys = set(st.set_index('sid').key.reindex(metas.sid.unique()).dropna())
    rep['query_truth_keys_in_predictor_train'] = len(qkeys & train_keyset)
    assert rep['query_truth_keys_in_predictor_train'] == 0
    Xtr, oktr = AQ.featurize(smi.loc[tr].tolist(), workers=nproc)
    Y = lab.loc[tr, list(AF.LABELS)].to_numpy()
    models, tk, pf = AF.fit_predictors(Xtr, Y, tkeys, AQ.LGB_PARAMS, AQ.NUM_ROUNDS)
    rep['predictor'] = dict(exclusion=cnt, train_parse_fail=int((~oktr).sum()), n_train=int(len(tr)),
                            pos={a: int(Y[:, j].sum()) for j, a in enumerate(AF.LABELS)},
                            fold_sizes=[int((pf == k).sum()) for k in range(AF.N_PRED_FOLDS)], seconds=round(time.time() - t0, 1))
    del Xtr
    # 予測器 20 本を残す（提出でも同じ 20 本を pred_fold の規則で使う。事前登録 §2。全データの模型は作らない）
    rep['predictors_out'] = AF.save_predictors(Path('/kaggle/working') / 'adll_predictors.pkl', models, tk)
    step('adll_predictor', n_train=rep['predictor']['n_train'], seconds=rep['predictor']['seconds'])
    # (d) 候補（ctx の pid → プールの key・smiles、生成の候補は key_gen・smiles_gen）
    pm = pd.read_parquet(POOL / 'pool_meta.parquet', columns=['key', 'smiles', 'pid', 'src'])
    assert (pm.pid.to_numpy() == np.arange(len(pm))).all()
    pkey, psmi, psrc = pm.key.to_numpy().astype(object), pm.smiles.to_numpy().astype(object), pm.src.to_numpy()
    ctx_files = sorted((sim / 'ctx').glob('ctx_s*_c*.pkl'))
    recs_by_file = {}
    smiles_of = {}
    for f in ctx_files:
        with open(f, 'rb') as fh:
            recs = pickle.load(fh)
        lst = []
        for r in recs:
            pid = np.asarray(r['pid'], np.int64)
            keys = [None] * len(pid); gi = 0
            for j, p in enumerate(pid):
                if p >= 0:
                    k, s = pkey[p], psmi[p]
                else:
                    k, s = r['key_gen'][gi], r['smiles_gen'][gi]; gi += 1
                k = k if isinstance(k, str) and k else None
                keys[j] = k
                # 鍵ごとの SMILES: プールの候補のものを優先し、無ければ最初に出た生成の候補のもの（ファイル名の順で決定的）
                if k is not None and (p >= 0 or k not in smiles_of):
                    smiles_of[k] = s
            lst.append((int(r['shard']) * 10_000_000 + int(r['gid']), keys, [AF.src_class(int(p), psrc) for p in pid]))
        recs_by_file[f.name] = lst
    ukeys = sorted(smiles_of)
    rep['oof_check'] = AF.check_oof(ukeys, tk)
    P = {}
    CH = 50_000
    nfail = 0
    for i in range(0, len(ukeys), CH):
        kk = ukeys[i:i + CH]
        X, okc = AQ.featurize([smiles_of[k] for k in kk], workers=nproc)
        Pk = AF.predict(models, kk, X, okc)
        nfail += int((~okc).sum())
        for k, row in zip(kk, Pk):
            P[k] = row
    rep['candidates'] = dict(n_unique_keys=len(ukeys), parse_fail=nfail, seconds=round(time.time() - t0, 1))
    step('adll_candidates', **rep['candidates'])
    # (e) 族のファイル（feats/adll/<ctx の名前>.npz）と L13 の表
    ytab = {}
    for rf in rows_files:
        with np.load(rf, allow_pickle=True) as z:
            g = z['g'].astype(np.int64); yv = z['y']
        shard = int(pd.read_parquet(str(rf).replace('.npz', '_meta.parquet'), columns=['shard']).shard.iloc[0])
        u, stt, cn = np.unique(g, return_index=True, return_counts=True)
        for a, b, c in zip(u, stt, cn):
            ytab[shard * 10_000_000 + int(a)] = yv[b:b + c]
    mq = metas.assign(_ug=metas.shard.values.astype(np.int64) * 10_000_000 + metas.gid.values).set_index('_ug')
    fd = sim / 'feats' / AF.FAMILY
    fd.mkdir(parents=True, exist_ok=True)
    nan = np.full(len(AF.LABELS), np.nan)
    l13 = []; fin_env = [0, 0]; seen = set()
    for name, lst in recs_by_file.items():
        ugs, blocks = [], []
        for ug, keys, srcs in lst:
            Pm = np.stack([P.get(k, nan) if k is not None else nan for k in keys]) if keys else np.zeros((0, 4))
            F = AF.family_block(qy[ug], Pm, qenv[ug])
            assert len(F) == int(mq.n_cand.loc[ug]) == len(ytab[ug]), ('n_cand', ug)
            ugs.append(ug); blocks.append(F); seen.add(ug)
            if qenv[ug]:
                fin = np.isfinite(F[:, 0])
                fin_env[0] += int(fin.sum()); fin_env[1] += len(fin)
                if int(mq.has_truth.loc[ug]) > 0:
                    l13.append(pd.DataFrame(dict(ug=ug, fold=mq.fold.loc[ug], regime=mq.regime.loc[ug], y=ytab[ug], finite=fin,
                                                 in_pred_train=[k in train_keyset for k in keys], src=srcs,
                                                 adll=F[:, AF.COLS.index('adll')],
                                                 adll_rank=F[:, AF.COLS.index('adll_rank')])))
            else:
                assert np.isnan(F).all()
        AF.write_family_npz(fd / name.replace('.pkl', '.npz'), ugs, blocks)
    shutil.copytree(fd, OUT / 'feats_adll')   # stopped_time の続き（事前登録 §3）が kernel_sources で読む
    allug = set(int(u) for u in mq.index)
    rep['family_cover'] = dict(n_written=len(seen), n_rows_groups=len(allug), ok=seen == allug)
    assert rep['family_cover']['ok'], 'adll の族が rows の群を覆わない'
    l13df = pd.concat(l13, ignore_index=True) if l13 else pd.DataFrame(columns=['ug', 'fold', 'regime', 'y', 'finite', 'in_pred_train', 'src', 'adll', 'adll_rank'])
    rep['l13_counts'] = AF.l13_counts(l13df)
    rep['finite_frac_enveda'] = fin_env[0] / max(fin_env[1], 1)
    rep['l13_gate'] = AF.l13_gate(rep['l13_counts'], rep['finite_frac_enveda'])
    prov = AF.l13_provenance(l13df) if len(l13df) else {}
    (OUT / 'adll_l13.json').write_text(AF.dumps(dict(counts=rep['l13_counts'], gate=rep['l13_gate'], provenance_record_only=prov,
                                                    finite_frac_enveda=rep['finite_frac_enveda'])))
    step('adll_l13', ok=rep['l13_gate']['ok'], reasons=rep['l13_gate']['reasons'])
    if not rep['l13_gate']['ok']:
        rep['status'] = 'stopped_l13'; rep['decision'] = 'reject'
        rep['note'] = 'L13 の関門で止めた（事前登録: 止めたら不採用。同じカーネルで族を直して回し直さない）'
        return rep
    # 残り時間の関門（事前登録 §3）: 変種の CV ＋ 段 3 の見込み = 対照の実測の 1.5 倍。足りなければ判定せずに止める
    need = 1.5 * (float(REPORT['cv_run']['wall_s']) + float(REPORT['stage3']['wall_s']))
    left = BUDGET - el()
    rep['time_gate'] = dict(need_s=round(need, 1), left_s=round(left, 1), ok=bool(left >= need))
    step('adll_time_gate', **rep['time_gate'])
    if not rep['time_gate']['ok']:
        rep['status'] = 'stopped_time'; rep['decision'] = None
        rep['note'] = '残り時間が足りないので判定しない（事前登録 §3: 族と対照の出力を kernel_sources で読む CV だけのカーネルで続ける）'
        return rep
    # (f) 変種の CV（同じ道具・同じ rows・同じ fold。族を足すだけ）と compare（b − a）
    only_adll = only + ',' + ','.join(AF.ONLY)
    (R / 'v4b_only_cv_adll.txt').write_text(only_adll)
    fams_adll = STAGE3_FAMS + ',' + AF.FAMILY
    cv_b = OUT / 'cv_v1a_adll'
    cv_py = Q / 'scripts/train/ranker_query_fold_cv.py'
    cmd = [_sys.executable, str(cv_py), 'cv', '--rows'] + rows_files + [
        '--out', str(cv_b), '--family-dir', str(sim / 'feats'), '--fams', fams_adll,
        '--only', str(R / 'v4b_only_cv_adll.txt'), '--label', 'v1a_adll', '--allow-non-v4b-features']
    rep['cv_cmd'] = cmd
    t4 = time.time()
    p = subprocess.run(cmd, cwd=str(Q), capture_output=True, text=True, timeout=CV_TIMEOUT_S)
    (OUT / 'cv_adll_stdout.log').write_text(p.stdout + p.stderr)
    rep['cv_run'] = dict(rc=p.returncode, wall_s=round(time.time() - t4, 1), tail=(p.stdout + p.stderr)[-3000:])
    assert p.returncode == 0, 'adll CV failed'
    cvb = json.loads((cv_b / 'report.json').read_text())
    rep['cv'] = {k: cvb.get(k) for k in ('status', 'missing_sets', 'overall', 'per_fold', 'per_set', 'n_features', 'per_query_sha256')}
    assert cvb['n_features'] == len(ref_json['features']) + len(AF.COLS), cvb['n_features']
    cmp_out = OUT / 'compare_v1a_vs_adll.json'
    p = subprocess.run([_sys.executable, str(cv_py), 'compare', '--a', str(cv_a / 'per_query.csv'), '--b', str(cv_b / 'per_query.csv'),
                        '--out', str(cmp_out)], cwd=str(Q), capture_output=True, text=True, timeout=3600)
    rep['compare_run'] = dict(rc=p.returncode, tail=(p.stdout + p.stderr)[-2000:])
    assert p.returncode == 0, 'compare failed'
    cmpj = json.loads(cmp_out.read_text())
    rep['compare'] = dict(per_set=cmpj['per_set'], verdict=cmpj['verdict'])
    pa_, pb_ = pd.read_csv(cv_a / 'per_query.csv'), pd.read_csv(cv_b / 'per_query.csv')
    d_ = pb_.set_index('ug').rr - pa_.set_index('ug').rr
    rep['per_cv_fold_delta_record_only'] = {int(k): float(v) for k, v in d_.groupby(pa_.set_index('ug').cv_fold).mean().items()}
    rep['decision'] = cmpj['verdict'].get('decision') or 'reject'
    step('adll_compare', decision=rep['decision'], verdict=cmpj['verdict'])
    # (g) 変種の段 3（全 rows、作者の引数のまま ＋ 族 adll）。採否に関わらず作って残す（使うのは adopt のときだけ）
    outp = sim / 'ranker_v4b_adll.pkl'
    rep['status'] = 'compared'
    try:
        p = subprocess.run([_sys.executable, 'work/analysis/fe_v4/train_v4_ranker.py', '--no_lock', '--fams', fams_adll,
                            '--only', only_adll] + STAGE3_ARGS + ['--out', str(outp)],
                           cwd=str(R), env=fe_env, capture_output=True, text=True, timeout=STAGE3_TIMEOUT_S)
    except Exception as e:   # 打ち切りなど。判定（compare）はそのまま確定（事前登録 §3）
        rep['stage3'] = dict(error=repr(e)); rep['status'] = 'compared_stage3_failed'
        return rep
    (OUT / 'stage3_adll_stdout.log').write_text(p.stdout + p.stderr)
    rep['stage3'] = dict(rc=p.returncode, tail=(p.stdout + p.stderr)[-3000:])
    if p.returncode != 0:
        rep['status'] = 'compared_stage3_failed'
        return rep
    oj = json.loads(Path(str(outp).replace('.pkl', '.json')).read_text())
    rep['stage3']['layout_ok'] = AF.feature_layout_ok(oj['features'], ref_json['features'])
    assert rep['stage3']['layout_ok'], 'adll ranker layout'
    shutil.copy2(outp, Path('/kaggle/working') / 'ranker_v4b_adll.pkl')
    shutil.copy2(str(outp).replace('.pkl', '.json'), Path('/kaggle/working') / 'ranker_v4b_adll.json')
    rep['ranker_out'] = dict(sha256=AQ.sha256(Path('/kaggle/working') / 'ranker_v4b_adll.pkl'))
    rep['seconds'] = round(time.time() - t0, 1)
    return rep
'''


def modules_const():
    mods = []
    for p in (AQ_PY, AF_PY):
        src = p.read_bytes().decode("utf-8")
        rel = str(p.relative_to(ROOT))
        mods.append((rel, src, hashlib.sha256(src.encode("utf-8")).hexdigest()))
    return "# ---- #187 adll の定数（scripts/train/make_v4b_s3_adll_kernel.py が埋め込む） ----\n" + \
        f"COMP = {COMP!r}\nADLL_MODULES = {mods!r}\n"


def apply_edits(runner: str) -> str:
    out = runner
    for name, old, new, count in EDITS:
        n = out.count(old)
        assert n == count, (name, n, count)
        out = out.replace(old, new)
    return out


def derive(base_nb, base_meta):
    """#339 の s3full のノートから変種を作る（セル: md, 2 モジュール, 定数, 定数 adll ＋ 本体 adll, runner）。"""
    nb = json.loads(json.dumps(base_nb))
    cells = nb["cells"]
    assert len(cells) == 5 and cells[0]["cell_type"] == "markdown"
    runner = mk._src(cells[4])
    cells[0]["source"] = (
        "# casmi26 v4b 版 1a 段 3 ＋ 付加イオンの族 adll（#187 (a)、CPU）\n\n"
        "#339 の `taichiiiii/casmi26-v4b-s3full` と同じ段 3・照会 fold の CV（対照 = 版 1a そのもの、`out/cv_v1a`）を回した後に、"
        "付加イオンの族 `adll`（予測器の出力と照会の付加イオンの組の対数尤度。enveda 以外の照会では NaN。"
        "定義は `scripts/train/adll_family.py`）を作り、L13 の関門 → 族を足した CV（`out/cv_v1a_adll`）→ "
        "`ranker_query_fold_cv.py compare`（b − a、必要な集合の規則）→ 族を足した段 3（`ranker_v4b_adll.pkl`）。"
        "事前登録は #187。生成: `scripts/train/make_v4b_s3_adll_kernel.py`。")
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    new_cells = cells[:4] + [code(modules_const() + ADLL_CELL), code(apply_edits(runner))]
    nb["cells"] = new_cells
    meta = dict(base_meta)
    meta["id"] = SLUG
    meta["title"] = "casmi26 v4b s3full adll"
    meta["competition_sources"] = [COMP]
    return nb, meta


def exp_from(nb):
    g = {"json": json}
    exec(mk._src(nb["cells"][3]), g)
    return g["EXP_DATA"], g["EXP_CODE"], g["EMBED_SOURCES"]


def build(exp):
    return derive(*mk.build_s3(exp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-notebook", type=Path, required=True, help="#339 の kernels/casmi26-v4b-s3full/notebook.ipynb")
    a = ap.parse_args()
    for rel, sha in COPIED_SHA256.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == sha, rel
    raw = a.base_notebook.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BASE_NOTEBOOK_SHA256, "base notebook is not #339 877086f"
    base_nb = json.loads(raw)
    exp = exp_from(base_nb)
    b_nb, b_meta = mk.build_s3(exp)
    assert b_nb == base_nb, "copied generator does not rebuild the #339 notebook"
    nb, meta = derive(b_nb, b_meta)
    n = mk.base.check(nb)
    nbytes = mk.source_bytes(nb)
    assert nbytes < 1_000_000, nbytes
    KDIR.mkdir(parents=True, exist_ok=True)
    (KDIR / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", KDIR, "code cells", n, "source bytes", nbytes)


if __name__ == "__main__":
    main()
