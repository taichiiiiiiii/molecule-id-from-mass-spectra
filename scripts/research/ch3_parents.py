#!/usr/bin/env python3
"""Issue #392 候補源 CH3（M0∪M2 の近傍から親を足す）: 事前登録 issuecomment-7440651645 §1 の 2 関数と、§3.4 の n_new の数え。

規則（§1〜§5）はこのファイルで変えない。新しい定数は作らない（6・0.3・100・200 Da・60・150 は EngineCfg / SearchCfg と
#369 3b の既存の値。下の EXISTING に出どころを書き、テストで値を照合する）。

  部品（データを読まない純粋な関数。tests/test_ch3_parents.py）
    rec_view(rec)                       : 生成関数に渡す rec の写し（an_sid・an_sim・key_gen だけ。#369 3f (5)）
    parents_of(rv, cfg)                 : P0 = an_sim ≥ gen_min_sim の先頭 gen_n_analog（engine.py 178 行と同じ）
    interleave(a, b, n)                 : c3_select_half_count.py（main、ee1ff3c4…）75〜88 行の写し（M0 が先、重複を飛ばす）
    extra_parents(an_sid, m2, n_p0, cfg): 枠の残り gen_n_analog − |P0| を、interleave(an_sid, M2, n_analog) に入った M2 由来
                                          （an_sid に無い）構造で併合の順に埋める（§1 の親の規則 2）
    struct_set(...)                     : 「並べる構造の集合」（Engine.analogs 139〜151・157 行と同じマスクと極性）
    m2_list_and_gen_sim(qspec, spectra, target, exclude, exclude_sid, exclude_lib, alias, an_sid, X)
                                        : M2 の一覧（上位 n_analog）と、足しうる親（M2 由来の先頭 gen_n_analog）の gen_sim
                                          （Engine.analogs 130〜136・153〜169 行と同じ計算をその構造の代表だけに当てた最大）。
                                          正解のラベルは引数に無い（§1 の漏れの扱い）
    gen_ch3(rv, m2, extra_sim, target, drop_pid, P, cfg, ch2, L, train_fp, chem, fragmod, derive_fn)
                                        : 変種で足す候補 (i) 足した親の既存の生成・(ii) 足した親の CH2 の編集。
                                          対照の CH2 の産物も同じ関数の中で作り（seen と上限に使う）、正解のラベルは引数に無い
    truth_flags(...)                    : 記録用の別の関数（n_new の判定だけ。生成関数の出力を変えない）

  モード
    count : 選ぶ半分の c3（1,766 照会）で M2 の一覧 → 足した親の derive と CH2 の編集を回し、§3.4 の n_sel・n_new と §1 の記録だけの数を
            書く。正解は「候補の key に正解の canonical key があるか」だけに使い、順位・rr は計算しない。
            モデルを読む前に、CV の全照会（c1・c2・c3）の正解の鍵（raw と canonical）が foldq の excluded_keys.txt にあることを assert
            （欠ければ CH3 の段は実行せず、欠けた鍵の数を書いて終える = 不採）

  PYTHONHASHSEED=0 PYTHONPATH=<pollers>/s1local/rdkit202603 .venv/bin/python scripts/research/ch3_parents.py count
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REC_FIELDS = ('an_sid', 'an_sim', 'key_gen')                   # #369 3b: 生成関数が読む rec の欄はこの 3 つだけ
LABEL_ARGS = ('truth_key', 'truth_pid', 'raw_truth', 'tkey', 'truth', 'y', 'label', 'skey', 'sid', 'alias_of_truth')
CH2_EDIT_SHA256 = 'd687d0678743afa110e2c0957e4e4fe8edf020cda22a54c6bdf0921c3aa376c5'   # #369 3b: 変えない
# 既存の値（新しい定数ではない）。gen_* と n_analog・analog_win は cfg から読み、ここでは照合用に出どころを書くだけ
EXISTING = dict(
    gen_n_analog=6,          # engine.py 43 行
    gen_min_sim=0.3,         # engine.py 44 行
    gen_max_per_parent=60,   # engine.py 45 行 = #369 3b の CH2 の親あたり 60
    gen_max_total=150,       # engine.py 46 行 = #369 3b の CH2 の照会あたり 150
    n_analog=100,            # engine.py 36 行
    analog_win=200.0,        # library.py 23 行（SearchCfg.analog_win）
    derive_max_steps=2,      # engine.py 185 行の max_steps=2
)
CAP_PARENT, CAP_TOTAL = EXISTING['gen_max_per_parent'], EXISTING['gen_max_total']   # #369 3b（stage3_ch2.py 56 行と同じ）
DERIVE_MAX_STEPS = EXISTING['derive_max_steps']


# ------------------------------------------------------------------------------------------------ 親の規則
def rec_view(rec):
    """生成関数に渡す rec の写し。欄は an_sid・an_sim・key_gen だけ（stage3_ch2.py 109〜111 行と同じ）。"""
    return {k: rec[k] for k in REC_FIELDS}


def parents_of(rv, cfg):
    """P0: an_sim ≥ gen_min_sim の先頭 gen_n_analog（engine.py 178 行、stage3_ch2.py 114〜121 行と同じ）。"""
    out = []
    for s, v in zip(rv['an_sid'], rv['an_sim']):
        if v >= cfg.gen_min_sim:
            out.append(int(s))
            if len(out) == cfg.gen_n_analog:
                break
    return out


def interleave(a, b, n):
    """M0 ∪ Mx: a と b を 1 件ずつ交互に（a が先）、重複を飛ばして n 件まで（c3_select_half_count.py〈main〉75〜88 行の写し）。"""
    out, seen = [], set()
    ia = ib = 0
    turn = 0
    while len(out) < n and (ia < len(a) or ib < len(b)):
        if (turn == 0 and ia < len(a)) or ib >= len(b):
            x = int(a[ia]); ia += 1
        else:
            x = int(b[ib]); ib += 1
        turn ^= 1
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def extra_parents(an_sid, m2, n_p0, cfg):
    """§1 の親の規則 2: 枠の残り gen_n_analog − n_p0 を、interleave(an_sid, M2, n_analog) に入った構造のうち
    an_sid（M0 の 100 件）に無いもので、併合の順に先頭から埋める。M2 の点には閾値を当てない。"""
    an_set = {int(s) for s in an_sid}
    merged = interleave([int(s) for s in an_sid], [int(s) for s in m2], cfg.n_analog)
    return [s for s in merged if s not in an_set][:max(0, cfg.gen_n_analog - n_p0)]


# ------------------------------------------------------------------------------------------------ M2 の一覧と gen_sim
def struct_set(rep, target, exclude, exclude_sid, exclude_lib, modes, analog_win):
    """Engine.analogs 139〜151 行（窓・マスク）と 157 行（照会と同じ極性）を代表に当てる。
    戻り値 (残る代表の idx, mass, mode, sid)。構造の集合は np.unique(sid)。"""
    lo = np.searchsorted(rep['mass'], target - analog_win, 'left')
    hi = np.searchsorted(rep['mass'], target + analog_win, 'right')
    ridx = rep['idx'][lo:hi]; rmass = rep['mass'][lo:hi]; rmode = rep['mode'][lo:hi]
    rsid = rep['sid'][lo:hi]; rlib = rep['lib'][lo:hi]
    keep = np.ones(len(ridx), bool)
    if exclude_sid >= 0:
        if exclude_lib >= 0:
            keep &= ~((rsid == exclude_sid) & (rlib == exclude_lib))
        else:
            keep &= rsid != exclude_sid
    if exclude is not None:
        keep &= ~exclude[ridx]
    keep &= np.isin(rmode, np.array(sorted(modes), dtype=rmode.dtype))
    return ridx[keep], rmass[keep], rmode[keep], rsid[keep]


def m2_list_and_gen_sim(qspec, spectra, target, exclude, exclude_sid, exclude_lib, alias, an_sid, X):
    """M2 の一覧（照会のスペクトルの埋め込みの平均と構造の埋め込みの内積、上位 n_analog、同点は sid の昇順）と、
    足しうる親（extra_parents(an_sid, M2, 0) = M2 由来の先頭 gen_n_analog）の gen_sim。

    qspec  : foldq の入力の形の照会のスペクトル（X.embed が埋め込みの平均を返す。使えるスペクトルが無ければ None）
    spectra: engine に渡す照会のスペクトル（simulate_v1ctx.Ctx.spectra の出力。極性と gen_sim の計算に使う）
    exclude・exclude_sid・exclude_lib: simulate_v1ctx.Ctx.args の出力そのまま（regime の模擬のマスク）
    alias  : c3 だけの別名の sid の集合（c1・c2 は空）。M2 から除く
    an_sid : ctx の M0（併合の順を決めるだけ）
    X      : 照会に依らない道具（cfg, rep, L, spmod, merge_spectra, embed, emb, have）
    正解のラベルは引数に無い。戻り値 (m2, gen_sim {sid: float}, info)。"""
    cfg = X.cfg
    assert cfg.analog_query == 'merged'
    sp = spectra[:cfg.max_query_spectra]                       # engine.py 243 行
    modes = {int(s['mode']) for s in sp}
    ridx, rmass, rmode, rsid = struct_set(X.rep, target, exclude, exclude_sid, exclude_lib, modes, cfg.search.analog_win)
    allowed = np.unique(rsid)
    zbar = X.embed(qspec)
    info = dict(n_allowed=int(len(allowed)), no_usable_spectrum=zbar is None, gen_sim_none=0, gen_sim_none_sids=[])
    if zbar is None or len(allowed) == 0:
        m2 = []
    else:
        ws = allowed[X.have[allowed] & ~np.isin(allowed, np.fromiter((int(s) for s in alias), np.int64, len(alias)))]
        s2 = X.emb(ws) @ zbar
        o2 = np.lexsort((ws, -s2))[:cfg.n_analog]
        m2 = [int(s) for s in ws[o2]]
    head = extra_parents(an_sid, m2, 0, cfg)
    gsim = {}
    if head:
        aq = []                                                 # engine.py 130〜136 行（merged）と 154 行の L.prep
        for md in (1, -1):
            grp = [(s['mz'], s['it']) for s in sp if s['mode'] == md]
            if grp:
                mm, ii = X.merge_spectra(grp)
                qm, qp = X.L.prep(mm, ii, cfg.search)
                if len(qm):
                    aq.append((qm, qp, md))
        sc_cfg = cfg.search
        for s in head:
            best = None
            for qm, qp, md in aq:                               # engine.py 157〜169 行（その構造の代表だけ）
                sel = (rmode == md) & (rsid == s)
                if not sel.any():
                    continue
                shift = (target - rmass[sel]).astype(np.float64)
                sc = X.spmod.search_shift(qm, qp, ridx[sel], shift, X.L.off, X.L.mz, X.L.it, sc_cfg.tol, sc_cfg.ppm_tol,
                                          sc_cfg.floor, sc_cfg.topk, sc_cfg.power, sc_cfg.ent_weight)
                v = float(np.max(sc))
                if best is None or v > best:
                    best = v
            if best is None:                                    # 点が計算できない（同じ極性の前処理済みの照会が無い）
                info['gen_sim_none'] += 1; info['gen_sim_none_sids'].append(s)
                best = 0.0                                      # 窓の候補の gen_sim と同じ 0（記録して開示する）
            gsim[s] = best
    return m2, gsim, info


# ------------------------------------------------------------------------------------------------ 生成関数
def exclude_parts(rv, target, drop_pid, P, cfg):
    """stage3_ch2.py 124〜129 行と同じ: 窓の key（engine.run 248〜251 行: ppm_win、fallback なし、drop_pid を外す）、
    既存の生成の key、ppm_win の窓が空か。"""
    win0 = P.window(target, cfg.ppm_win)
    win = win0[win0 != drop_pid] if drop_pid >= 0 else win0
    return set(P.key[c] for c in win), set(rv['key_gen']), bool(len(win0) == 0)


def ch2_from_parents(pars, psims, target, P, cfg, ch2, L, train_fp, chem, fragmod, seen, cap_total):
    """stage3_ch2.gen_ch2 145〜170 行の本体（親・親の点・seen・照会あたりの上限を引数にしただけ。受け入れの順と親あたり 60 は同じ）。"""
    tol = max(cfg.gen_tol_da, target * cfg.ppm_win * 1e-6)
    seen = set(seen)
    out = []; n_prod = 0
    for psid, psim in zip(pars, psims):
        pfp = np.unpackbits(train_fp[psid])[:P.nbits].astype(np.float32)
        n_par = 0
        for kind, s in ch2.ch2_edits(L.struct_smiles[psid]):
            n_prod += 1
            std = chem.standardize_smiles(s)
            if std is None:
                continue
            k = chem.score_key(std)
            if k is None:
                continue
            p = chem.mol_props(std)
            if p is None or abs(p[1] - target) > tol:
                continue
            if k in seen or n_par >= CAP_PARENT or len(out) >= cap_total:
                continue
            fp = chem.raw_fingerprint(std)
            if fp is None:
                continue
            fp = fp[P.bits].astype(np.float32)
            inter = float((fp * pfp).sum()); tan = inter / (fp.sum() + pfp.sum() - inter + 1e-9)
            seen.add(k); n_par += 1
            out.append(dict(smiles=std, key=k, formula=p[0], mass=p[1], n_heavy=p[2], fp=fp,
                            frags=fragmod.fragments_for_smiles(std), sim=float(psim), steps=1, tan=tan, parent=int(psid),
                            kind=kind, combo=None, raw=None))
    return out, n_prod


def derived_from_parents(pars, psims, target, P, cfg, L, train_fp, chem, fragmod, derive_fn, seen, room):
    """Engine.generate 180〜207 行（= hooks_v1.generate_rec 64〜96 行）の受け入れの順。derive_fn(psmi, delta, tol) は
    [(product smiles, combo)] を返す（hooks_v1.derive_rec と _COMBO）。足せるのは room 件まで。"""
    out = []
    if room <= 0:
        return out
    seen = set(seen)
    tol = max(cfg.gen_tol_da, target * cfg.ppm_win * 1e-6)
    for sid, sim in zip(pars, psims):
        psmi = L.struct_smiles[sid]
        pfp = np.unpackbits(train_fp[sid])[:P.nbits].astype(np.float32)
        delta = target - float(L.struct_mass[sid])
        try:
            prods = derive_fn(psmi, delta, tol)
        except Exception:
            prods = []
        for s, combo in prods:
            std = chem.standardize_smiles(s)
            if std is None:
                continue
            k = chem.score_key(std)
            if k is None or k in seen:
                continue
            p = chem.mol_props(std)
            if p is None or abs(p[1] - target) > tol:
                continue
            fp = chem.raw_fingerprint(std)
            if fp is None:
                continue
            fp = fp[P.bits].astype(np.float32)
            inter = float((fp * pfp).sum()); tan = inter / (fp.sum() + pfp.sum() - inter + 1e-9)
            seen.add(k)
            out.append(dict(smiles=std, key=k, formula=p[0], mass=p[1], n_heavy=p[2], fp=fp,
                            frags=fragmod.fragments_for_smiles(std), sim=float(sim), steps=1, tan=tan, parent=int(sid),
                            kind='der', combo=combo, raw=s))
            if len(out) >= room:
                return out
    return out


def gen_ch3(rv, m2, extra_sim, target, drop_pid, P, cfg, ch2, L, train_fp, chem, fragmod, derive_fn):
    """§1 の変種で足す候補。並び: 対照の候補（既存の生成 key_gen → 対照の親 P0 の CH2 の産物）の後ろに
    (i) 足した親の既存の生成（上限 gen_max_total − |key_gen|）→ (ii) 足した親の CH2 の編集（親あたり 60、照会あたり 150 を
    対照の CH2 の産物と合わせて数える）。重複除去: (i) の seen = 窓の key ∪ key_gen ∪ 対照の CH2 の key、(ii) はさらに (i) の key。
    正解のラベルは引数に無い。drop_pid は模擬の条件（simulate_v1ctx.Ctx.args の出力そのまま）。
    戻り値 (out, info)。out = dict(p0, extra, control_ch2, add_i, add_ii)。"""
    assert set(rv) == set(REC_FIELDS), sorted(rv)             # #369 3f (5)
    an_sid = [int(s) for s in rv['an_sid']]
    p0 = parents_of(rv, cfg)
    extra = extra_parents(an_sid, m2, len(p0), cfg)
    assert all(s in extra_sim for s in extra), 'gen_sim of an added parent is missing'
    wk, gk, fb = exclude_parts(rv, target, drop_pid, P, cfg)
    p0_sims = [float(rv['an_sim'][an_sid.index(s)]) for s in p0]
    ctrl, n_prod_c = ch2_from_parents(p0, p0_sims, target, P, cfg, ch2, L, train_fp, chem, fragmod, wk | gk, CAP_TOTAL)
    seen1 = wk | gk | {x['key'] for x in ctrl}
    esims = [float(extra_sim[s]) for s in extra]
    add_i = derived_from_parents(extra, esims, target, P, cfg, L, train_fp, chem, fragmod, derive_fn, seen1,
                                 cfg.gen_max_total - len(rv['key_gen']))
    for x in add_i:
        x['raw'] = None                                         # #369 3b の新しい候補の欄（raw_gen = None）
    seen2 = seen1 | {x['key'] for x in add_i}
    add_ii, n_prod_e = ch2_from_parents(extra, esims, target, P, cfg, ch2, L, train_fp, chem, fragmod, seen2,
                                        CAP_TOTAL - len(ctrl))
    info = dict(n_p0=len(p0), n_extra=len(extra), n_control_ch2=len(ctrl), n_add_i=len(add_i), n_add_ii=len(add_ii),
                n_prod_control_ch2=n_prod_c, n_prod_extra_ch2=n_prod_e, win_empty_fallback=fb)
    return dict(p0=p0, extra=extra, control_ch2=ctrl, add_i=add_i, add_ii=add_ii), info


def control_window_keys(target, drop_pid, P, cfg):
    """対照の窓（Engine.candidates 212〜216 行: ppm_win、空なら ppm_fallback、drop_pid を外す）の key。"""
    cand = P.window(target, cfg.ppm_win)
    if len(cand) == 0:
        cand = P.window(target, cfg.ppm_fallback)
    if drop_pid >= 0:
        cand = cand[cand != drop_pid]
    return set(P.key[c] for c in cand)


def truth_flags(out, rv, ctrl_win_keys, truth_key):
    """記録用（生成関数の出力を変えない）: §3.4 の n_new の判定。対照の候補 = 窓（fallback 込み）∪ key_gen ∪ 対照の CH2、
    変種で足した候補 = (i) ∪ (ii)。順位は計算しない。"""
    ctrl = ctrl_win_keys | set(rv['key_gen']) | {x['key'] for x in out['control_ch2']}
    added = {x['key'] for x in out['add_i']} | {x['key'] for x in out['add_ii']}
    in_ctrl = truth_key in ctrl
    in_added = truth_key in added
    return dict(in_control=bool(in_ctrl), in_added=bool(in_added), new=bool(in_added and not in_ctrl))


def cand_bytes(cands):
    """足す候補の比較用（key・smiles・fp のバイト・親・gen_sim・gen_tan・combo・kind、順も含む）。"""
    return [(x['key'], x['smiles'], np.asarray(x['fp'], np.float32).tobytes(), x['parent'], repr(x['sim']), repr(x['tan']),
             repr(x['combo']), x['kind']) for x in cands]


def missing_excluded(keys, excluded: set) -> list:
    return sorted({str(k) for k in keys if str(k) not in excluded})


def no_new_number_literals(fn, allowed=(0, 1, -1, 1e-6, 1e-9)):
    """関数の本体に、許した値（0・±1・単位換算の 1e-6・engine と同じ 1e-9）以外の数の定数が無いこと（テスト用）。"""
    import ast
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    idx = {id(n.slice) for n in ast.walk(tree) if isinstance(n, ast.Subscript)}   # p[2] のような添字は値ではない
    bad = []
    for node in ast.walk(tree):
        if id(node) in idx:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if node.value not in allowed:
                bad.append(node.value)
    return bad


# ================================================================================================ count（データを読む）
POLL = Path.home() / '.hermes/profiles/massspec/workspace/casmi_daily/pollers'
S1A = POLL / 's1local/a'
CODE = S1A / 'work/analysis/v1fe/code/casmi'
FE4 = S1A / 'work/analysis/fe_v4'
CLONE = HERE.parents[1]
C3SEL_DIR = CLONE / 'outputs/local_eval/c3select'
OUT_DEFAULT = CLONE / 'outputs/local_eval/ch3_nnew_sel'
PINNED = {
    CODE / 'engine.py': 'd914bf9d5eb56cfff434b5d53a4d55881b97697aa834a627d9932a4f8c650d27',
    CODE / 'derive.py': '7c1e8c3afb4c17a3ae58fbc6c36fd4cfc552da97b9129c9b46cca3cdc6ee4892',
    CODE / 'chem.py': '99474f23d8a67040b0c0f8c70e73592a6f7f656f50103e350ca473451e2169f1',
    CODE / 'library.py': '21ee24dee9f39123da518fb17802a394e6dc46b147d5dbdf276210b60185f831',
    CODE / 'pool.py': '279444f6c03834adbbfc0fad321e24187585d7cd5afdc363eff083dc263a0286',
    FE4 / 'simulate_v1ctx.py': '11948e1145d8691abf04a20c48ca87defe30a1678e9db8e02f8c16a297dfb030',
    HERE / 'ch2_edit.py': CH2_EDIT_SHA256,
}
FE4_PINNED_EXTRA = ('hooks_v1.py',)        # sha256 は走りの記録に書く（hooks_v1 の derive_rec と _COMBO を使う）


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def load_sel_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location('c3sel', HERE / 'c3_select_half_count.py')
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    return S


def shard_specs():
    """stage3_ch2.SHARDS と同じ ctx と meta（4 シャード）。"""
    base = CLONE / 'outputs/local_eval'
    return [
        (0, base / 's1full_k0/rows/out/sim1x/rows_0_meta.parquet', str(base / 's1full_k0/ctx/out/sim1x/ctx/ctx_s0_c*.pkl')),
        (1, base / 's1full_k0/rows/out/sim1x/rows_1_meta.parquet', str(base / 's1full_k0/ctx/out/sim1x/ctx/ctx_s1_c*.pkl')),
        (2, base / 's1full_k1/out/sim1x/rows_2_meta.parquet', str(base / 's1full_k1/out/sim1x/ctx/ctx_s2_c*.pkl')),
        (3, base / 's1full_k1/out/sim1x/rows_3_meta.parquet', str(base / 's1full_k1/out/sim1x/ctx/ctx_s3_c*.pkl')),
    ]


def excluded_keys_check(S, st):
    """§1: CV の全照会（c1・c2・c3、4 シャードの meta 10,469 行）の正解の鍵（raw と canonical）が excluded_keys.txt にあるか。"""
    import pandas as pd
    sids = []
    by_reg = {}
    for _, meta_p, _ in shard_specs():
        m = pd.read_parquet(meta_p, columns=['sid', 'regime'])
        sids.extend(int(s) for s in m.sid)
        for r, n in m.regime.value_counts().items():
            by_reg[str(r)] = by_reg.get(str(r), 0) + int(n)
    excluded = set(open(S.FOLDQ / 'excluded_keys.txt').read().split())
    keys = st.key.values; raw = st.rawkey.values
    tk = [keys[s] for s in sids] + [raw[s] for s in sids]
    miss = missing_excluded(tk, excluded)
    return dict(n_cv_queries=len(sids), by_regime=by_reg, n_truth_keys_checked=len(set(tk)), excluded_keys_n=len(excluded),
                n_missing=len(miss), missing_sample=miss[:20])


class M2Tools:
    """照会に依らない道具（モデル・構造の埋め込み・代表の表）。正解のラベルは持たない。"""

    def __init__(self, S, st, E, L, cfg, spmod, merge_spectra, lazy=False):
        import torch
        import types
        import importlib.util
        torch.set_num_threads(4)
        assert sha256_file(S.FOLDQ / 'final_model.pt') == S.FOLDQ_SHA256
        assert json.loads((S.FOLDQ / 'fold_audit.json').read_text())['fold'] == 'q'
        pkg = '_ch3_foldq'; p = types.ModuleType(pkg); p.__path__ = [str(S.FOLDQ)]; sys.modules[pkg] = p
        for name in ('features', 'model'):                     # c3_select_half_count.py〈main〉478〜486 行と同じ読み方
            spec = importlib.util.spec_from_file_location(f'{pkg}.{name}', S.FOLDQ / f'{name}.py')
            mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
        self.feat = sys.modules[f'{pkg}.features']
        self.mcfg = json.loads((S.FOLDQ / 'config.json').read_text())
        model = sys.modules[f'{pkg}.model'].SpectrumCandidateModel(self.mcfg)
        ck = torch.load(S.FOLDQ / 'final_model.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(ck['state_dict']); model.eval()
        self.model = model; self.torch = torch
        # 構造の指紋（kit の cache、無いものは c3select の kitfp の出力）→ 埋め込み（c3_select_half_count.py〈main〉488〜532 行と同じ）
        rows = S.kit_rows(st)
        kfp = np.load(S.KIT_CACHE / 'fingerprints.npy', mmap_mode='r')
        mz_ = np.load(C3SEL_DIR / 'kitfp_missing.npz')
        assert np.array_equal(mz_['sid'], np.flatnonzero(rows < 0))
        have = np.ones(len(st), bool)
        miss_pos = {int(s): i for i, s in enumerate(mz_['sid'])}
        for s, i in miss_pos.items():
            if not mz_['ok'][i]:
                have[s] = False

        def fp_of(idx):
            out = np.zeros((len(idx), 2048), np.uint8)
            kr = rows[idx]
            m = kr >= 0
            if m.any():
                srt = np.argsort(kr[m]); kk = kr[m][srt]
                blk = np.asarray(kfp[kk]); tmp = np.empty_like(blk); tmp[srt] = blk
                out[m] = tmp
            for j in np.flatnonzero(~m):
                out[j] = mz_['fp'][miss_pos[int(idx[j])]]
            return out
        self.have = have
        self.cfg = cfg; self.rep = E.rep; self.L = L; self.spmod = spmod; self.merge_spectra = merge_spectra
        self._fp_of = fp_of; self._cache = {}
        self.Em = None
        if not lazy:                                             # 本番: 全構造を質量の順に 8,192 ずつ（数えのスクリプトと同じかたまり）
            mass = st.mass.values
            mord = np.argsort(mass, kind='mergesort')
            Em = np.zeros((len(st), self.mcfg['embedding']), np.float32)
            with torch.inference_mode():
                for s0 in range(0, len(st), 8192):
                    sl = mord[s0:s0 + 8192]
                    Em[sl] = model.encode_molecules(torch.from_numpy(fp_of(sl).astype(np.float32))).numpy()
            self.Em = Em

    def emb(self, sids):
        sids = np.asarray(sids, np.int64)
        if self.Em is not None:
            return self.Em[sids]
        need = np.array(sorted({int(s) for s in sids} - set(self._cache)), np.int64)   # テスト用（少数の照会だけ）
        if len(need):
            with self.torch.inference_mode():
                for s0 in range(0, len(need), 8192):
                    sl = need[s0:s0 + 8192]
                    e = self.model.encode_molecules(self.torch.from_numpy(self._fp_of(sl).astype(np.float32))).numpy()
                    self._cache.update({int(s): v for s, v in zip(sl, e)})
        return np.stack([self._cache[int(s)] for s in sids]) if len(sids) else np.zeros((0, self.mcfg['embedding']), np.float32)

    def qspec_of(self, qrows, qidx):
        """照会のスペクトル（train.parquet の qidx の行）を foldq の入力に（c3_select_half_count.py〈main〉542〜551 行と同じ）。"""
        recs = []
        for row in qrows.loc[list(qidx)].itertuples(index=False):
            try:
                pk, n = self.feat.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz, self.mcfg['max_peaks'])
                if n < self.mcfg['min_peaks']:
                    continue
                mm, ad = self.feat.metadata(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev)
                recs.append((pk, n, mm, ad))
            except (ValueError, TypeError):
                continue
        return recs

    def embed(self, recs):
        if not recs:
            return None
        torch = self.torch
        with torch.inference_mode():
            x = torch.tensor(np.stack([v[0] for v in recs])); ln = torch.tensor([v[1] for v in recs], dtype=torch.long)
            me = torch.tensor(np.stack([v[2] for v in recs])); ad = torch.tensor([v[3] for v in recs], dtype=torch.long)
            Z, _ = self.model.encode_spectra(x, ln, me, ad)
            return Z.mean(0).numpy().astype(np.float32)


def setup_engine():
    """v1 の Library・Pool（frags なし）・EngineCfg(generate=True)・Engine（モデルなし、代表の表だけ）と simulate_v1ctx.Ctx。"""
    for p, h in PINNED.items():
        got = sha256_file(p)
        assert got == h, (str(p), got)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(FE4))
    import simulate_v1ctx as SV           # chdir(S1A)、v1 のコードを sys.path の先頭に置く
    import rdkit
    assert rdkit.__version__ == '2026.03.3', rdkit.__version__
    assert os.environ.get('PYTHONHASHSEED') == '0'
    from casmi import chem, frag as fragmod, spectra as spmod
    from casmi.spectra import merge_spectra
    from casmi.engine import Engine, EngineCfg
    from casmi.library import Library
    from casmi.pool import Pool
    import hooks_v1 as H
    import ch2_edit
    assert os.path.abspath(ch2_edit.__file__) == str(HERE / 'ch2_edit.py')
    L = Library('work', verbose=False)
    P = Pool('work', load_frag=False)
    tfp = np.load('work/train_fp_sel.npy', mmap_mode='r')
    cfg = EngineCfg(generate=True)                               # == simulate_v1ctx.py 141 行
    for k in ('gen_n_analog', 'gen_min_sim', 'gen_max_per_parent', 'gen_max_total', 'n_analog'):
        assert getattr(cfg, k) == EXISTING[k], k
    assert cfg.search.analog_win == EXISTING['analog_win']
    E = Engine(L, P, tfp, cfg, None, verbose=False)
    ctx = SV.Ctx(L, P)

    def derive_fn(psmi, delta, tol):
        res = H.derive_rec(psmi, delta, tol=tol, max_steps=DERIVE_MAX_STEPS, max_per_analog=cfg.gen_max_per_parent)
        return [(s, H._COMBO.get((psmi, s))) for s in res]
    return dict(SV=SV, chem=chem, fragmod=fragmod, spmod=spmod, merge_spectra=merge_spectra, E=E, L=L, P=P, tfp=tfp,
                cfg=cfg, ctx=ctx, H=H, ch2=ch2_edit, derive_fn=derive_fn)


def assert_sid_space(st, L):
    """§1: M2 の sid は engine.py の L.struct_* と同じ構造の番号（SMILES・質量の一致）。"""
    assert len(st) == len(L.struct_smiles) == len(L.struct_mass)
    assert (st.sid.values == np.arange(len(st))).all()
    assert all(a == b for a, b in zip(st.smiles.values, L.struct_smiles)), 'struct smiles differ'
    assert np.array_equal(st.mass.values.astype(np.float64), L.struct_mass), 'struct mass differs'


def cmd_count(a):
    import glob
    import pickle
    import resource
    import pandas as pd
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = load_sel_module()
    C = S.load_c3(); st = S.structs(C)
    rec = dict(script_sha256=sha256_file(__file__), c3_select_half_count_sha256=sha256_file(HERE / 'c3_select_half_count.py'))
    ek = excluded_keys_check(S, st)                              # モデルを読む前に
    rec['excluded_keys_check'] = ek
    if ek['n_missing']:
        rec['status'] = 'reject_excluded_keys_missing'
        (out / 'count_report.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        raise SystemExit(f"[stop] CV の照会の正解の鍵 {ek['n_missing']} 個が excluded_keys に無い → CH3 は不採（§1）")
    R = setup_engine()
    rec['hooks_v1_sha256'] = sha256_file(FE4 / 'hooks_v1.py')
    L, P, cfg, ctx = R['L'], R['P'], R['cfg'], R['ctx']
    assert_sid_space(st, L)
    keys = st.key.values
    amap = S.alias_sets(keys)
    X = M2Tools(S, st, R['E'], L, cfg, R['spmod'], R['merge_spectra'])
    t_setup = time.time() - t0
    # 選ぶ半分の c3（1,766）: 照会の一覧・ctx の記録・meta・照会のスペクトルの行
    sel = S.load_sel()                                           # main の load_sel は選ぶ半分に固定（引数なし）
    assert len(sel) == S.N_SEL and (sel.sid.map(S.half) == 'sel').all()
    want = set(zip(sel.shard.astype(int), sel.gid.astype(int)))
    meta, recs = {}, {}
    for shard, meta_p, glob_p in shard_specs():
        m = pd.read_parquet(meta_p)
        for r in m.itertuples(index=False):
            k = (int(r.shard), int(r.gid))
            if k in want:
                assert r.regime == 'c3'
                meta[k] = r
        for f in sorted(glob.glob(glob_p)):
            with open(f, 'rb') as fh:
                rs = pickle.load(fh)
            for x in rs:
                k = (int(x['shard']), int(x['gid']))
                if k in want:
                    recs[k] = x
            del rs
    assert set(meta) == want and set(recs) == want
    qrows = pd.read_parquet(C3SEL_DIR / 'sel_query_rows.parquet').set_index('row', drop=False)
    approx = json.loads((C3SEL_DIR / 'm23_lists.json').read_text())['M2']
    prep = pd.read_csv(C3SEL_DIR / 'prep_per_query.csv').set_index(['shard', 'gid'])
    per = []
    t1 = time.time()
    for i, r in enumerate(sel.itertuples(index=False)):
        if a.smoke and i >= a.smoke:
            break
        k = (int(r.shard), int(r.gid)); m = meta[k]; x = recs[k]
        R['H']._COMBO.clear()                                    # hooks_v1.reset と同じ（照会ごと）
        sid = int(m.sid)
        q = dict(sid=sid, regime=str(m.regime), qlib=int(m.qlib), truth_pid=int(P.key2pid[ctx.skey[sid]]))
        args = ctx.args(q); drop = args['drop_pid']
        assert drop == q['truth_pid']
        qidx = np.asarray(m.qidx, np.int64)
        spectra = ctx.spectra(qidx)
        alias = amap[keys[sid]]                                  # c3 だけの別名の sid の集合（正解を含む）
        qspec = X.qspec_of(qrows, qidx)
        m2, gsim, minfo = m2_list_and_gen_sim(qspec, spectra, float(m.target), args['exclude'], args['exclude_sid'],
                                              args['exclude_lib'], alias, x['an_sid'], X)
        rv = rec_view(x)
        res, info = gen_ch3(rv, m2, gsim, float(m.target), drop, P, cfg, R['ch2'], L, R['tfp'], R['chem'], R['fragmod'],
                            R['derive_fn'])
        # ---- 以下は記録だけ（正解は候補の key の有無だけに使う）
        leak = any(int(s) in alias for s in x['an_sid'])
        assert int(leak) == int(prep.loc[k].leak_an > 0), k
        tkey = ctx.skey[sid]
        fl = (dict(in_control=False, in_added=False, new=False) if a.smoke else    # 試しでは正解を見ない
              truth_flags(res, rv, control_window_keys(float(m.target), drop, P, cfg), tkey))
        added = res['add_i'] + res['add_ii']
        per.append(dict(shard=k[0], gid=k[1], fold=str(r.fold), leak=int(leak), n_p0=info['n_p0'], n_extra=info['n_extra'],
                        n_add_i=info['n_add_i'], n_add_ii=info['n_add_ii'], n_control_ch2=info['n_control_ch2'],
                        n_key_gen=len(rv['key_gen']), n_m2=len(m2), no_usable_spectrum=int(minfo['no_usable_spectrum']),
                        gen_sim_none_head=minfo['gen_sim_none'],
                        gen_sim_none_added=sum(1 for s_ in res['extra'] if s_ in minfo['gen_sim_none_sids']),
                        extra_gen_sim=[round(float(gsim[s]), 6) for s in res['extra']],
                        n_added_gen_sim_lt_min=sum(1 for c in added if c['sim'] < cfg.gen_min_sim),
                        n_add_i_combo_none=sum(1 for c in res['add_i'] if c['combo'] is None),
                        mask_list_equals_approx=int(m2 == [int(s) for s in approx[f'{k[0]}_{k[1]}']]),
                        in_control=int(fl['in_control']), in_added=int(fl['in_added']), new=int(fl['new']),
                        skey_equals_struct_key=int(tkey == keys[sid])))
        if (i + 1) % 200 == 0:
            print(f'[count] {i + 1} queries {time.time() - t1:.0f}s maxrss '
                  f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GiB', flush=True)
    df = pd.DataFrame(per)
    if a.smoke:                                                  # 試し: 秒・peak・件数だけ（正解の判定は計算していない）
        sm = dict(status='smoke', n_queries=int(len(df)), seconds_setup=round(t_setup, 1),
                  seconds_loop=round(time.time() - t1, 1), max_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, 3),
                  n_extra_queries=int((df.n_extra > 0).sum()), n_add_i=int(df.n_add_i.sum()), n_add_ii=int(df.n_add_ii.sum()),
                  script_sha256=rec['script_sha256'])
        (out / 'smoke_report.json').write_text(json.dumps(sm, indent=1))
        print(json.dumps(sm, indent=1))
        return
    df.to_csv(out / 'count_per_query.csv', index=False)
    nl = df[df.leak == 0]
    n_sel = int(len(nl)); n_new = int(nl.new.sum())
    value = n_new * 0.877 / n_sel if n_sel else 0.0              # §3.4 の式（0.877・0.0238 は事前登録で固定した値）
    rec.update(
        status='counted', half='sel', regime='c3', n_queries=int(len(df)), n_leak=int(df.leak.sum()),
        n_sel=n_sel, n_new=n_new, formula_value=value, threshold=0.0238, go=bool(value >= 0.0238),
        record_only=dict(
            queries_with_free_slot=int((df.n_p0 < cfg.gen_n_analog).sum()),
            queries_with_free_slot_no_leak=int((nl.n_p0 < cfg.gen_n_analog).sum()),
            queries_with_added_parent=int((df.n_extra > 0).sum()),
            queries_with_added_parent_no_leak=int((nl.n_extra > 0).sum()),
            added_candidates_i=int(df.n_add_i.sum()), added_candidates_ii=int(df.n_add_ii.sum()),
            added_candidates_gen_sim_lt_0_3=int(df.n_added_gen_sim_lt_min.sum()),
            add_i_combo_none=int(df.n_add_i_combo_none.sum()),
            mask_list_equals_approx=int(df.mask_list_equals_approx.sum()),
            no_usable_spectrum=int(df.no_usable_spectrum.sum()),
            gen_sim_not_computable_added_parents=int(df.gen_sim_none_added.sum()),
            gen_sim_not_computable_head_structures=int(df.gen_sim_none_head.sum()),
            truth_in_control_no_leak=int(nl.in_control.sum()), truth_in_added_no_leak=int(nl.in_added.sum()),
            new_by_fold_no_leak={f: int(nl[nl.fold == f].new.sum()) for f in S.FOLDS},
            skey_equals_struct_key=int(df.skey_equals_struct_key.sum())),
        seconds_setup=round(t_setup, 1), seconds_loop=round(time.time() - t1, 1), seconds_total=round(time.time() - t0, 1),
        max_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, 3),
        inputs_sha256={str(p.relative_to(CLONE)): sha256_file(p) for p in
                       (C3SEL_DIR / 'sel_query_rows.parquet', C3SEL_DIR / 'kitfp_missing.npz', C3SEL_DIR / 'm23_lists.json',
                        C3SEL_DIR / 'prep_per_query.csv', C3SEL_DIR / 'sel_queries.csv')},
        note='正解は n_new の判定（候補の key の有無）だけに使い、順位・rr は計算していない')
    (out / 'count_report.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(json.dumps(rec, indent=1, ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('count'); p.add_argument('--out', default=str(OUT_DEFAULT))
    p.add_argument('--smoke', type=int, default=0, help='試し: 先頭 N 照会だけ、正解の判定をせず秒・peak・件数だけ（既定の出力先には書かない）')
    a = ap.parse_args(argv)
    if a.cmd == 'count':
        if a.smoke < 0:
            raise SystemExit('--smoke は 0 以上')
        if a.smoke and Path(a.out).resolve() == OUT_DEFAULT.resolve():
            raise SystemExit('試しは既定の出力先に書かない')
        if Path(a.out).resolve() == OUT_DEFAULT.resolve():
            if (OUT_DEFAULT / 'count_report.json').exists():
                raise SystemExit('n_new は 1 回だけ数える（既に count_report.json がある）')
        cmd_count(a)


if __name__ == '__main__':
    main()
