#!/usr/bin/env python3
"""
族 jointmol（Issue #399、事前登録 = docs/research/ms-agg-derived-features.md §3、拘束の記録 #399 issuecomment-7439592452）。

候補ごとに、候補の 10,226 bit の指紋と Tanimoto で近い train の構造（正準の鍵の単位、隠す規則の後に参照の行が 1 本以上
残る構造）の上位 K = 20（MS-AGG `neighborhoods.py:189`・`:197` の topk(20)）を取り（選び方は neighbour_ref.topk_neighbours
をそのまま k = 20 で使う。同点は構造の番号〈鍵の名前順〉の小さい順。候補自身も近傍に入りうる）、構造 m ごとに
  sim_m = m の残った代表スペクトル（engine の _reps: 構造 × 極性 × ライブラリで 1 本）のうち問い合わせと同じ極性のものと、
          問い合わせ（極性ごとに merge = analog_query 'merged'）の spectra.search_shift（shift = target − m の質量、
          engine.py 160-162 行と同じ引数）の最大。同じ極性の代表が無ければ 0
を求め、w_m = Tanimoto、j_m = w_m·sim_m として
  joint_mol_max   = max j_m
  joint_mol_top3  = j_m の上位 3 の平均（3 未満ならある分）
  joint_mol_wmean = Σ w·j / Σ w（Σ w = 0 なら 0）
  s_anchor_max    = max sim_m
  s_anchor_posw   = Σ w·max(sim, 0) / Σ w（Σ w = 0 なら 0）
近傍 0 件、または問い合わせのスペクトル（prep の後に峰が残るもの）が無い照会の候補は 5 列とも NaN。

隠す規則（§3.2）: simulate_v1ctx.py（sha256 11948e11…）Ctx.args 106-113 行の exclude（c1: 正解の sid の照会のライブラリの行、
c2・c3: 正解の sid の全行）に、正解と raw の inchikey14 か正準の鍵が同じ別名の sid の行を同じ条件で足す。v3 の集合は
c3stage3/v3_ch2.py set_inputs（#369 3c'）と同じ（v3_c1: drop_keys の構造〈別名込み〉の lib 0・9 の行、v3_c2: 全行）。
特徴を計算する関数は正解のラベルを受け取らない（隠す行の mask だけを受け取る）。正解は隠す行を作る関数と assert だけが読む。

出力は族の形式 feats/jointmol/<ctx>.npz（ug (q,), n (q,), F (rows, 5) float32 NaN 可, names 昇順）と <ctx>.json（秒・peak の
材料・NaN の数・列の分布の要約。正解を使った値〈MRR・順位〉は作らない）。

    .venv/bin/python scripts/features/jointmol.py --mode cv \\
        --ctx <run2>/variant/ctx/ctx_s0_c000.pkl --meta-glob '<run2>/variant/rows/rows_?_meta.parquet' \\
        --work <pollers>/s1local/a/work --out <dir>/feats/jointmol
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from neighbour_ref import topk_neighbours  # noqa: E402  （近傍の選び方は N1 と同じ関数）

K = 20                       # MS-AGG topk(20)（§3.1。値を見て変えない）
K_EXTRA = 8                  # 共通の上位 (K + K_EXTRA) を取ってから照会ごとに隠す構造を落とす。足りなければ厳密に取り直す
NBITS = 10226
FAMILY = "jointmol"
NAMES = ("joint_mol_max", "joint_mol_top3", "joint_mol_wmean", "s_anchor_max", "s_anchor_posw")   # 昇順
assert list(NAMES) == sorted(NAMES)
ENVEDA_LIB_CODES = (0, 9)    # casmi/build.py LIBS: 0 enveda-180, 9 enveda-np-examples（v3_ch2.py と同じ）
TRUTH_WORDS = ("truth", "label", "sid", "regime", "y", "answer")


# ================================================================ 隠す規則（正解を読むのはここと assert だけ）
def ctx_args_exclude(L_sid: np.ndarray, L_lib: np.ndarray, sid: int, regime: str, qlib: int) -> np.ndarray:
    """simulate_v1ctx.py Ctx.args（106-113 行）の exclude の写し。"""
    if regime == "c1":
        return (L_sid == sid) & (L_lib == qlib)
    return L_sid == sid


def alias_sids(sid: int, struct_key: np.ndarray, struct_raw: np.ndarray) -> np.ndarray:
    """正解の sid と raw の inchikey14 か正準の鍵が同じ sid（自分を含む）。"""
    return np.flatnonzero((struct_key == struct_key[sid]) | (struct_raw == struct_raw[sid]))


def cv_hidden_rows(L_sid, L_lib, struct_key, struct_raw, sid: int, regime: str, qlib: int):
    """照会 fold CV の隠す行（Ctx.args の exclude ＋ 別名を同じ条件で）と隠す鍵（raw・canonical）の集合。"""
    hs = alias_sids(sid, struct_key, struct_raw)
    hid = np.isin(L_sid, hs)
    if regime == "c1":
        hid &= L_lib == qlib
    keys = set(struct_key[hs].tolist()) | set(struct_raw[hs].tolist())
    return hid, keys


def v3_hidden_rows(L_sid, L_lib, struct_key, struct_raw, drop: set, rule: str):
    """v3 の集合の隠す行（c3stage3/v3_ch2.py set_inputs と同じ: drop_keys の構造と別名、enveda_libs なら lib 0・9 だけ）。"""
    dkeys = set(struct_key[np.isin(struct_raw, list(drop))].tolist())
    hs = np.flatnonzero(np.isin(struct_raw, list(drop)) | np.isin(struct_key, list(dkeys)))
    hid = np.isin(L_sid, hs)
    if rule == "enveda_libs":
        hid &= np.isin(L_lib, ENVEDA_LIB_CODES)
    elif rule != "all":
        raise ValueError(rule)
    return hid, set(struct_key[hs].tolist()) | set(struct_raw[hs].tolist())


# ================================================================ 構造（鍵）と代表スペクトル
def engine_reps(L_sid, L_mode, L_lib, L_n_clean, L_smass):
    """engine.py Engine._reps（114-125 行）と同じ: 構造 × 極性 × ライブラリで峰の多い 1 本。質量の順。"""
    grp = (L_sid.astype(np.int64) * 2 + (L_mode > 0)) * 16 + L_lib.astype(np.int64)
    order = np.lexsort((-L_n_clean, grp))
    g = grp[order]
    first = np.ones(len(order), bool)
    first[1:] = g[1:] != g[:-1]
    rep = order[first]
    m = L_smass[rep]
    o = np.argsort(m, kind="mergesort")
    return rep[o]


def key_tables(struct_key: np.ndarray, rep_rows: np.ndarray, L_sid: np.ndarray):
    """鍵（名前順）・sid → 鍵の番号・鍵ごとの代表スペクトルの行（CSR）。"""
    skeys, kidx_of_sid = np.unique(struct_key.astype(str), return_inverse=True)
    rk = kidx_of_sid[L_sid[rep_rows]]
    o = np.argsort(rk, kind="mergesort")
    rep_by_key = rep_rows[o]
    off = np.searchsorted(rk[o], np.arange(len(skeys) + 1))
    return skeys, kidx_of_sid.astype(np.int64), rep_by_key, off


def build_tabs(L_sid, L_mode, L_lib, L_n_clean, L_smass, struct_key):
    """照会ごとの計算に要る表（鍵・代表・参照のある鍵）。"""
    rep = engine_reps(L_sid, L_mode, L_lib, L_n_clean, L_smass)
    skeys, kidx_of_sid, rep_by_key, rep_off = key_tables(struct_key, rep, L_sid)
    has_rep_row = np.zeros(len(L_sid), bool)
    has_rep_row[rep] = True
    avail_all = np.zeros(len(skeys), bool)
    avail_all[np.unique(kidx_of_sid[L_sid[rep]])] = True
    tabs = dict(kidx_of_row=kidx_of_sid[L_sid], n_keys=len(skeys), has_rep_row=has_rep_row, rep_by_key=rep_by_key,
                rep_off=rep_off, L_mode=L_mode, L_smass=L_smass, avail_all=avail_all)
    return skeys, kidx_of_sid, tabs


# ================================================================ 近傍
def neighbours_for_query(gidx: np.ndarray, gtani: np.ndarray, avail_q: np.ndarray, k: int = K):
    """共通の上位（avail = 参照のある鍵の全部で topk_neighbours(k + K_EXTRA) を取ったもの）から、この照会で使えない鍵を落として
    上位 k を返す。落とした後に k 未満で、共通の上位が満杯だった（それより先に候補があり得る）行は ok = False を返す
    （呼び手が topk_neighbours(cand, ref, avail_q, k) で取り直す）。"""
    n, kx = gidx.shape
    idx = np.full((n, k), -1, np.int64)
    tani = np.full((n, k), np.nan)
    ok = np.ones(n, bool)
    for i in range(n):
        g = gidx[i]
        use = (g >= 0) & avail_q[np.clip(g, 0, None)]
        js = np.flatnonzero(use)[:k]
        idx[i, :len(js)] = g[js]
        tani[i, :len(js)] = gtani[i, js]
        if len(js) < k and (g >= 0).all():
            ok[i] = False
    return idx, tani, ok


# ================================================================ 照合と 5 列
def merged_queries(spectra, merge_fn, prep_fn):
    """engine.analogs（128-135 行）の 'merged': 先頭 16 本を極性ごとに merge → prep。峰が残る極性だけ。[(極性, qm, qp)]。"""
    spectra = list(spectra)[:16]
    out = []
    for md in (1, -1):
        grp = [(s["mz"], s["it"]) for s in spectra if s["mode"] == md]
        if grp:
            mm, ii = merge_fn(grp)
            qm, qp = prep_fn(mm, ii)
            if len(qm):
                out.append((md, qm, qp))
    return out


def key_sims(keys: np.ndarray, aq, target: float, rep_by_key, rep_off, L_mode, L_smass, keep_rows, score_fn):
    """鍵ごとの sim_m（同じ極性の残った代表スペクトルとの score_fn の最大、無ければ 0）と、使った行。
    score_fn(qm, qp, rows, shifts) -> 点の配列（実データでは spectra.search_shift）。"""
    sims = np.zeros(len(keys), np.float64)
    used = []
    rows_l, kpos_l = [], []
    for t, kk in enumerate(keys):
        r = rep_by_key[rep_off[kk]:rep_off[kk + 1]]
        r = r[keep_rows[r]]
        rows_l.append(r)
        kpos_l.append(np.full(len(r), t, np.int64))
    rows = np.concatenate(rows_l) if rows_l else np.zeros(0, np.int64)
    kpos = np.concatenate(kpos_l) if kpos_l else np.zeros(0, np.int64)
    for md, qm, qp in aq:
        sel = L_mode[rows] == md
        if not sel.any():
            continue
        rr = rows[sel]
        sc = np.asarray(score_fn(qm, qp, rr, (target - L_smass[rr]).astype(np.float64)), np.float64)
        np.maximum.at(sims, kpos[sel], sc)
        used.append(rr)
    return sims, (np.concatenate(used) if used else np.zeros(0, np.int64))


def five_columns(idx: np.ndarray, tani: np.ndarray, sim_of: dict, has_query: bool) -> np.ndarray:
    """候補 (n, k) の近傍と鍵 → sim の辞書から (n, 5) float32（列は NAMES の順）。"""
    n = len(idx)
    F = np.full((n, 5), np.nan, np.float32)
    if not has_query:
        return F
    for i in range(n):
        m = idx[i] >= 0
        if not m.any():
            continue
        w = tani[i, m].astype(np.float64)
        s = np.array([sim_of[int(j)] for j in idx[i, m]], np.float64)
        j = w * s
        sw = w.sum()
        top = np.sort(j)[::-1][:3]
        F[i, 0] = j.max()
        F[i, 1] = top.mean()
        F[i, 2] = (w * j).sum() / sw if sw > 0 else 0.0
        F[i, 3] = s.max()
        F[i, 4] = (w * np.maximum(s, 0.0)).sum() / sw if sw > 0 else 0.0
    return F


def avail_for_query(keep_rows: np.ndarray, tabs: dict) -> np.ndarray:
    """この照会で参照（代表スペクトル）が 1 本以上残る鍵。全部の鍵の表 tabs['avail_all'] から、隠す行を持つ鍵だけを調べ直す
    （代表は構造 × 極性 × ライブラリの組ごとに 1 本で、隠す規則は sid〈× lib〉の単位なので、組の行が全部隠れる時だけ代表が隠れる）。"""
    avail_q = tabs["avail_all"].copy()
    hr = np.flatnonzero(~keep_rows & tabs["has_rep_row"])
    for kk in np.unique(tabs["kidx_of_row"][hr]):
        r = tabs["rep_by_key"][tabs["rep_off"][kk]:tabs["rep_off"][kk + 1]]
        avail_q[kk] = bool(keep_rows[r].any())
    return avail_q


def compute_query(cand_rows: np.ndarray, gidx: np.ndarray, gtani: np.ndarray, keep_rows: np.ndarray, aq, target: float,
                  tabs: dict, score_fn, exact_fn) -> tuple:
    """1 照会の 5 列。正解のラベルは受け取らない（隠す行 keep_rows = ~hidden だけ）。
    cand_rows: 照会の候補 → 共通の近傍表の行。exact_fn(cand_rows_needing, avail_q) → (idx, tani) の厳密な取り直し。
    返り値 (F, 近傍の idx, 使った代表の行, 取り直した候補の数)。"""
    avail_q = avail_for_query(keep_rows, tabs)
    idx, tani, ok = neighbours_for_query(gidx[cand_rows], gtani[cand_rows], avail_q)
    n_redo = int((~ok).sum())
    if n_redo:
        ri, rt = exact_fn(cand_rows[~ok], avail_q)
        idx[~ok], tani[~ok] = ri, rt
    keys = np.unique(idx[idx >= 0])
    if len(aq) == 0 or len(keys) == 0:
        return five_columns(idx, tani, {}, len(aq) > 0), idx, np.zeros(0, np.int64), n_redo
    sims, used = key_sims(keys, aq, target, tabs["rep_by_key"], tabs["rep_off"], tabs["L_mode"], tabs["L_smass"],
                          keep_rows, score_fn)
    return five_columns(idx, tani, dict(zip(keys.tolist(), sims.tolist())), True), idx, used, n_redo


def write_family_npz(path, ugs, blocks) -> None:
    """TC build_feats.py と同じ形式（ug, n, F, names）。NaN を許す（ownsc_family.write_family_npz と同じ形）。"""
    F = np.concatenate(blocks, 0).astype(np.float32) if blocks else np.zeros((0, 5), np.float32)
    np.savez(path, ug=np.asarray(ugs, np.int64), n=np.array([len(b) for b in blocks], np.int64), F=F, names=np.array(NAMES))


# ================================================================ 実データ
def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def peak_rss_mib() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)   # macOS: bytes


def load_resources(work: str, code: str):
    import pandas as pd
    sys.path.insert(0, code)
    import casmi
    assert os.path.abspath(casmi.__file__).startswith(os.path.abspath(code)), casmi.__file__
    from casmi import spectra as spmod
    from casmi.library import SearchCfg
    T = {}
    t0 = time.time()
    sm = pd.read_parquet(f"{work}/spec_meta.parquet", columns=["sid", "lib", "mode", "n_clean"])
    st = pd.read_parquet(f"{work}/train_structs.parquet", columns=["sid", "inchikey14", "key", "mass"])
    assert (st.sid.values == np.arange(len(st))).all()
    L_sid = sm.sid.values.astype(np.int64)
    L_lib = sm.lib.values.astype(np.int8)
    L_mode = sm["mode"].values.astype(np.int8)
    L_n_clean = sm.n_clean.values.astype(np.int32)
    smass = st.mass.values.astype(np.float64)
    L_smass = smass[L_sid]
    struct_key = st.key.values.astype(str)
    struct_raw = st.inchikey14.values.astype(str)
    off = np.load(f"{work}/spec_off.npy")
    mz = np.load(f"{work}/spec_mz.npy", mmap_mode="r")
    it = np.load(f"{work}/spec_it.npy", mmap_mode="r")
    skeys, kidx_of_sid, tabs = build_tabs(L_sid, L_mode, L_lib, L_n_clean, L_smass, struct_key)
    T["load_library"] = round(time.time() - t0, 1)
    t1 = time.time()
    pm = pd.read_parquet(f"{work}/pool_meta.parquet", columns=["key"])
    prow = dict(zip(pm.key.values, range(len(pm))))
    rows = np.array([prow[k] for k in skeys])
    pool_fp = np.load(f"{work}/pool_fp.npy", mmap_mode="r")
    srt = np.argsort(rows)
    ref_packed = np.empty((len(rows), pool_fp.shape[1]), np.uint8)
    ref_packed[srt] = np.asarray(pool_fp[rows[srt]])
    assert ref_packed.shape[1] * 8 >= NBITS
    T["load_ref_fp"] = round(time.time() - t1, 1)
    cfg = SearchCfg()

    def prep_fn(m_, i_):
        return spmod.prep_query(np.asarray(m_, np.float64), np.asarray(i_, np.float64), cfg.floor, cfg.topk, cfg.power,
                                cfg.ent_weight)

    def score_fn(qm, qp, rr, shifts):
        return spmod.search_shift(qm, qp, rr.astype(np.int64), shifts, off, mz, it, cfg.tol, cfg.ppm_tol, cfg.floor,
                                  cfg.topk, cfg.power, cfg.ent_weight)

    return dict(T=T, L_sid=L_sid, L_lib=L_lib, L_mode=L_mode, off=off, mz=mz, it=it, struct_key=struct_key,
                struct_raw=struct_raw, skeys=skeys, kidx_of_sid=kidx_of_sid, ref_packed=ref_packed, tabs=tabs,
                prep_fn=prep_fn, score_fn=score_fn, merge_fn=spmod.merge_spectra, pool_key=pm.key.values.astype(str),
                pool_fp=pool_fp)


def lib_spectra(R, qidx):
    """simulate_v1ctx.py Ctx.spectra と同じ照会のスペクトル（mz・it・mode。merge に要る分だけ）。"""
    return [dict(mz=np.asarray(R["mz"][R["off"][i]:R["off"][i + 1]], np.float64),
                 it=np.asarray(R["it"][R["off"][i]:R["off"][i + 1]], np.float64), mode=int(R["L_mode"][i])) for i in qidx]


def cand_fps(rec, pool_fp):
    """ctxlib.view_from_record と同じ候補の指紋（プール: pool_fp[pid]、生成・CH2: fp_gen の行）。packbits のまま。"""
    pid = rec["pid"].astype(np.int64)
    out = np.zeros((len(pid), pool_fp.shape[1]), np.uint8)
    pi = np.flatnonzero(pid >= 0)
    gi = np.flatnonzero(pid < 0)
    if len(pi):
        o = np.argsort(pid[pi])
        out[pi[o]] = np.asarray(pool_fp[pid[pi][o]])
    if len(gi):
        assert rec["fp_gen"].shape == (len(gi), pool_fp.shape[1]), rec["fp_gen"].shape
        out[gi] = rec["fp_gen"]
    return out


def cand_keys(rec, pool_key):
    pid = rec["pid"].astype(np.int64)
    gi = np.flatnonzero(pid < 0)
    keys = [None] * len(pid)
    for j in np.flatnonzero(pid >= 0):
        keys[j] = pool_key[pid[j]]
    for t, j in enumerate(gi):
        keys[j] = rec["key_gen"][t]
    return keys


def run_ctx(mode: str, ctx_file: str, meta_glob: str, work: str, code: str, out_dir: str, holdouts: str = "") -> dict:
    import pandas as pd
    t00 = time.time()
    R = load_resources(work, code)
    T = dict(R["T"])
    t0 = time.time()
    with open(ctx_file, "rb") as fh:
        recs = pickle.load(fh)
    meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(meta_glob))], ignore_index=True)
    qmap = {(int(r.shard), int(r.gid)): r for r in meta.itertuples(index=False)}
    T["load_ctx"] = round(time.time() - t0, 1)
    v3 = {}
    if mode == "v3":
        for h in ("v3_c1", "v3_c2"):
            d = f"{holdouts}/{h}"
            rule = json.load(open(f"{d}/hide_rule.json"))
            drop = set(open(f"{d}/drop_keys.txt").read().split())
            v3[h] = v3_hidden_rows(R["L_sid"], R["L_lib"], R["struct_key"], R["struct_raw"], drop, rule["rule"])
        # assert 1・4 用の正解の鍵（v3_c2 だけ: 正解の参照を全部隠す集合。v3_c1 は enveda 以外の参照が残ってよい）
        tc = pd.read_csv(Path(holdouts).resolve().parents[1] / "outputs/holdouts/v3_c2/truth.csv")
        r2c = dict(zip(R["struct_raw"], R["struct_key"]))
        v3_truth = {str(m_): (raw, r2c[raw]) for m_, raw in zip(tc.molecule_id, tc.inchikey14)}
    # 候補の指紋（ctx の中で重複を除く）→ 共通の近傍表
    t1 = time.time()
    fps = [cand_fps(r, R["pool_fp"]) for r in recs]
    allfp = np.concatenate(fps) if fps else np.zeros((0, R["ref_packed"].shape[1]), np.uint8)
    ufp, inv = np.unique(allfp, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    T["cand_fp"] = round(time.time() - t1, 1)
    t2 = time.time()
    ucand = np.unpackbits(ufp, axis=1)[:, :NBITS]
    gidx, gtani = topk_neighbours(ucand, R["ref_packed"], R["tabs"]["avail_all"], k=K + K_EXTRA)
    T["topk_common"] = round(time.time() - t2, 1)

    def exact_fn(rows_u, avail_q):
        return topk_neighbours(ucand[rows_u], R["ref_packed"], avail_q, k=K)

    t3 = time.time()
    ugs, blocks, stats = [], [], dict(n_queries=0, n_rows=0, n_redo=0, n_no_query=0, n_assert1=0, n_assert2=0,
                                      n_assert4=0, n_used_rep_rows=0)
    pos = 0
    for r in recs:
        ug = int(r["shard"]) * 10_000_000 + int(r["gid"])
        q = qmap[(int(r["shard"]), int(r["gid"]))]
        n = len(r["pid"])
        crow = inv[pos:pos + n]
        pos += n
        # ---- 隠す行（正解を読むのはここと下の assert だけ）
        if mode == "cv":
            hid, hkeys = cv_hidden_rows(R["L_sid"], R["L_lib"], R["struct_key"], R["struct_raw"], int(q.sid), q.regime,
                                        int(q.qlib))
            ex = ctx_args_exclude(R["L_sid"], R["L_lib"], int(q.sid), q.regime, int(q.qlib))
            assert not (ex & ~hid).any(), ("assert 2: 隠す行が Ctx.args の exclude を含まない", ug)
            tsid = int(q.sid)
            tk_raw, tk_can = R["struct_raw"][tsid], R["struct_key"][tsid]
            strict = q.regime in ("c2", "c3")
            spectra = lib_spectra(R, list(q.qidx))
        else:
            hid, hkeys = v3[q.regime]
            strict = q.regime == "v3_c2"
            tk_raw, tk_can = v3_truth[str(q.molecule_id)] if strict else (None, None)
            spectra = r["_v3_spectra"]
        if strict and tk_can is not None:
            assert tk_raw in hkeys and tk_can in hkeys, ("assert 1: 正解の鍵が隠す鍵に無い", ug)
            stats["n_assert1"] += 1
        keep = ~hid
        aq = merged_queries(spectra, R["merge_fn"], R["prep_fn"])
        F, idx, used, n_redo = compute_query(crow, gidx, gtani, keep, aq, float(q.target), R["tabs"], R["score_fn"], exact_fn)
        assert not hid[used].any(), ("assert 2: 照合に隠す行を使った", ug)
        stats["n_assert2"] += 1
        if strict and tk_can is not None:
            tki = int(np.searchsorted(R["skeys"], tk_can))
            assert R["skeys"][tki] == tk_can
            assert not (idx == tki).any(), ("assert 4: 近傍に正解の構造が入った", ug)
            stats["n_assert4"] += 1
        stats["n_queries"] += 1
        stats["n_rows"] += n
        stats["n_redo"] += n_redo
        stats["n_no_query"] += int(len(aq) == 0)
        stats["n_used_rep_rows"] += int(len(used))
        ugs.append(ug)
        blocks.append(F)
    assert pos == len(allfp)
    T["queries"] = round(time.time() - t3, 1)
    os.makedirs(out_dir, exist_ok=True)
    bn = os.path.basename(ctx_file).replace(".pkl", "")
    path = f"{out_dir}/{bn}.npz"
    tmp = f"{out_dir}/{bn}.tmp.npz"
    write_family_npz(tmp, ugs, blocks)
    os.replace(tmp, path)
    Fall = np.concatenate(blocks) if blocks else np.zeros((0, 5), np.float32)
    summ = {}
    for j, nm in enumerate(NAMES):
        c = Fall[:, j]
        f = c[np.isfinite(c)]
        summ[nm] = dict(nan=int((~np.isfinite(c)).sum()), nan_frac=round(float((~np.isfinite(c)).mean()), 4) if len(c) else None,
                        **({k: round(float(v), 4) for k, v in zip(("min", "p25", "p50", "p75", "max"),
                                                                    np.quantile(f, [0, .25, .5, .75, 1]))} if len(f) else {}),
                        mean=round(float(f.mean()), 4) if len(f) else None)
    rec = dict(mode=mode, ctx=ctx_file, ctx_sha256=sha256_file(ctx_file), out=path, out_sha256=sha256_file(path),
               script_sha256=sha256_file(__file__), k=K, k_extra=K_EXTRA, n_unique_cand=int(len(ufp)), stats=stats,
               columns=summ, secs=T, secs_total=round(time.time() - t00, 1), ru_maxrss_mib=round(peak_rss_mib(), 1))
    with open(f"{out_dir}/{bn}.tmp.json", "w") as fh:          # 書きかけの json を再開の印にしない
        json.dump(rec, fh, ensure_ascii=False, indent=1)
    os.replace(f"{out_dir}/{bn}.tmp.json", f"{out_dir}/{bn}.json")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cv", "v3"], required=True)
    ap.add_argument("--ctx", required=True)
    ap.add_argument("--meta-glob", required=True)
    ap.add_argument("--work", required=True, help="s1local の work（spec_*・train_structs・pool_*）")
    ap.add_argument("--code", default="", help="v1 engine の casmi のあるディレクトリ（既定 <work>/analysis/v1fe/code）")
    ap.add_argument("--holdouts", default=str(HERE.parents[1] / "data/holdouts"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rec = run_ctx(a.mode, a.ctx, a.meta_glob, a.work, a.code or f"{a.work}/analysis/v1fe/code", a.out, a.holdouts)
    print(json.dumps(dict(secs=rec["secs"], secs_total=rec["secs_total"], ru_maxrss_mib=rec["ru_maxrss_mib"],
                          stats=rec["stats"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
