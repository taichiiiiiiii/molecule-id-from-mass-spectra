"""scripts/features/jointmol.py の単体テスト（Issue #399、§3 の 5 式と §3.2 の assert 1〜4）。合成データだけ（casmi・実データを読まない）。"""
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/features"))
import jointmol as J  # noqa: E402
import neighbour_ref as NR  # noqa: E402

NB = J.NBITS


# ---------------------------------------------------------------- 合成の library
def synth(seed=0, n_struct=60, n_alias=2):
    """構造 n_struct（最後の n_alias 本は sid 0 と同じ正準の鍵の別名）、構造ごとに 1〜4 行（極性・ライブラリはランダム）。"""
    rng = np.random.default_rng(seed)
    struct_key = np.array([f"K{i:03d}" for i in range(n_struct)], object)
    struct_raw = np.array([f"R{i:03d}" for i in range(n_struct)], object)
    for a in range(n_alias):
        struct_key[n_struct - 1 - a] = struct_key[0]
    smass = rng.uniform(100, 500, n_struct)
    L_sid, L_lib, L_mode, L_nc = [], [], [], []
    for s in range(n_struct):
        for _ in range(rng.integers(1, 5)):
            L_sid.append(s); L_lib.append(int(rng.integers(0, 4))); L_mode.append(int(rng.choice([1, -1])))
            L_nc.append(int(rng.integers(1, 50)))
    L_sid = np.array(L_sid, np.int64); L_lib = np.array(L_lib, np.int8); L_mode = np.array(L_mode, np.int8)
    L_nc = np.array(L_nc, np.int32)
    L_smass = smass[L_sid]
    skeys, kidx, tabs = J.build_tabs(L_sid, L_mode, L_lib, L_nc, L_smass, struct_key.astype(str))
    ref = rng.random((len(skeys), NB)) < 0.02
    ref_packed = np.packbits(ref.astype(np.uint8), axis=1)
    # 行ごとの「スペクトル」は 1 つの数。score = 1 − |q − r|（shift は無視）
    spec_val = rng.random(len(L_sid))
    return dict(rng=rng, struct_key=struct_key.astype(str), struct_raw=struct_raw.astype(str), L_sid=L_sid, L_lib=L_lib,
                L_mode=L_mode, L_smass=L_smass, skeys=skeys, kidx=kidx, tabs=tabs, ref=ref, ref_packed=ref_packed,
                spec_val=spec_val)


def score_fn_of(S):
    def f(qm, qp, rows, shifts):
        return 1.0 - np.abs(float(qm[0]) - S["spec_val"][rows])
    return f


def aq_pos(v=0.5):
    return [(1, np.array([v]), np.array([1.0]))]


# ---------------------------------------------------------------- 近傍: topk_neighbours(k=20) とバイト一致
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_neighbours_byte_identical_to_topk_k20(seed):
    S = synth(seed, n_struct=80)
    rng = S["rng"]
    cand = (rng.random((15, NB)) < 0.02).astype(np.uint8)
    cand[3] = np.unpackbits(S["ref_packed"][5])[:NB]          # 候補が構造そのもの（Tanimoto 1）
    gidx, gtani = NR.topk_neighbours(cand, S["ref_packed"], S["tabs"]["avail_all"], k=J.K + J.K_EXTRA)
    for drop_n in (0, 3, 15, 60):                              # 15・60 は共通の上位から足りなくなり、取り直しの道を通る
        avail_q = S["tabs"]["avail_all"].copy()
        avail_q[rng.choice(len(avail_q), drop_n, replace=False)] = False
        idx, tani, ok = J.neighbours_for_query(gidx, gtani, avail_q)
        if (~ok).any():
            ri, rt = NR.topk_neighbours(cand[~ok], S["ref_packed"], avail_q, k=J.K)
            idx[~ok], tani[~ok] = ri, rt
        e_idx, e_tani = NR.topk_neighbours(cand, S["ref_packed"], avail_q, k=J.K)
        assert idx.tobytes() == e_idx.tobytes()
        assert tani.tobytes() == e_tani.tobytes()
        if drop_n == 60:
            assert (~ok).any()


def test_k_is_20():
    assert J.K == 20


# ---------------------------------------------------------------- 5 式
def test_five_columns_formulas():
    idx = np.array([[0, 1, 2, 3, -1], [-1, -1, -1, -1, -1], [4, -1, -1, -1, -1]])
    tani = np.array([[0.9, 0.5, 0.4, 0.1, np.nan], [np.nan] * 5, [0.0, np.nan, np.nan, np.nan, np.nan]])
    sim = {0: 0.2, 1: 0.8, 2: 0.5, 3: 1.0, 4: 0.7}
    F = J.five_columns(idx, tani, sim, True)
    w = np.array([0.9, 0.5, 0.4, 0.1]); s = np.array([0.2, 0.8, 0.5, 1.0]); j = w * s
    np.testing.assert_allclose(F[0], np.array([j.max(), np.sort(j)[::-1][:3].mean(), (w * j).sum() / w.sum(), s.max(),
                                               (w * s).sum() / w.sum()], np.float32))
    assert np.isnan(F[1]).all()                                  # 近傍 0 件
    np.testing.assert_allclose(F[2], [0.0, 0.0, 0.0, 0.7, 0.0])  # Σw = 0 → wmean・posw は 0
    assert np.isnan(J.five_columns(idx, tani, sim, False)).all()  # 問い合わせが無い
    assert list(J.NAMES) == sorted(J.NAMES) and len(J.NAMES) == 5


def test_top3_fewer_than_three():
    F = J.five_columns(np.array([[0, 1]]), np.array([[0.5, 0.5]]), {0: 0.4, 1: 0.6}, True)
    assert F[0, 1] == pytest.approx(0.25)


# ---------------------------------------------------------------- 照合: 同じ極性・隠す行を使わない
def test_key_sims_polarity_and_hidden():
    S = synth(3)
    t = S["tabs"]
    keys = np.arange(len(S["skeys"]))
    keep = np.ones(len(S["L_sid"]), bool)
    keep[::3] = False
    sims, used = J.key_sims(keys, aq_pos(0.3), 300.0, t["rep_by_key"], t["rep_off"], t["L_mode"], t["L_smass"], keep,
                            score_fn_of(S))
    assert keep[used].all() and (S["L_mode"][used] == 1).all() and t["has_rep_row"][used].all()
    for kk in keys:
        r = t["rep_by_key"][t["rep_off"][kk]:t["rep_off"][kk + 1]]
        r = r[keep[r] & (S["L_mode"][r] == 1)]
        want = (1 - np.abs(0.3 - S["spec_val"][r])).max() if len(r) else 0.0
        assert sims[kk] == pytest.approx(want)


def test_engine_reps_one_per_group_most_peaks():
    S = synth(4)
    rep = J.engine_reps(S["L_sid"], S["L_mode"], S["L_lib"], np.arange(len(S["L_sid"]), dtype=np.int32) % 7, S["L_smass"])
    nc = np.arange(len(S["L_sid"])) % 7
    grp = (S["L_sid"] * 2 + (S["L_mode"] > 0)) * 16 + S["L_lib"].astype(np.int64)
    assert len(rep) == len(np.unique(grp))
    for r in rep:
        assert nc[r] == nc[grp == grp[r]].max()
    assert (np.diff(S["L_smass"][rep]) >= 0).all()


# ---------------------------------------------------------------- 隠す規則（assert 1・2）
@pytest.mark.parametrize("regime", ["c1", "c2", "c3"])
def test_cv_hidden_rows_contains_ctx_args_and_aliases(regime):
    S = synth(5)
    qlib = int(S["L_lib"][S["L_sid"] == 0][0])
    hid, hkeys = J.cv_hidden_rows(S["L_sid"], S["L_lib"], S["struct_key"], S["struct_raw"], 0, regime, qlib)
    ex = J.ctx_args_exclude(S["L_sid"], S["L_lib"], 0, regime, qlib)
    assert not (ex & ~hid).any()                                # 隠す行 ⊇ Ctx.args の exclude
    alias = np.flatnonzero(S["struct_key"] == S["struct_key"][0])
    assert len(alias) == 3
    in_alias = np.isin(S["L_sid"], alias)
    want = in_alias & (S["L_lib"] == qlib) if regime == "c1" else in_alias
    assert (hid == want).all()
    assert S["struct_raw"][0] in hkeys and S["struct_key"][0] in hkeys   # assert 1（raw・canonical）


def test_ctx_args_exclude_matches_simulate_v1ctx():
    """simulate_v1ctx.py 106-113 行の写しであることを、ファイルの行と照らす（ファイルがあるときだけ）。"""
    p = ROOT / "data/s1local/tc/fe_v4/simulate_v1ctx.py"
    if not p.is_file():
        pytest.skip("simulate_v1ctx.py が無い（CI）")
    src = p.read_bytes().decode().replace("\r", "").splitlines()
    body = "\n".join(src[105:113])
    assert "exclude = (L.sid == sid) & (L.lib == q['qlib'])" in body and "exclude = L.sid == sid" in body


def test_v3_hidden_rows():
    S = synth(6)
    drop = {S["struct_raw"][0]}
    for rule in ("enveda_libs", "all"):
        hid, hkeys = J.v3_hidden_rows(S["L_sid"], S["L_lib"], S["struct_key"], S["struct_raw"], drop, rule)
        alias = np.isin(S["L_sid"], np.flatnonzero(S["struct_key"] == S["struct_key"][0]))
        want = alias & np.isin(S["L_lib"], J.ENVEDA_LIB_CODES) if rule == "enveda_libs" else alias
        assert (hid == want).all() and S["struct_key"][0] in hkeys


# ---------------------------------------------------------------- assert 3: ラベルを受け取らない・ラベルだけ変えてもバイトが同じ
def test_signatures_have_no_truth_label():
    for f in (J.compute_query, J.five_columns, J.key_sims, J.neighbours_for_query, J.merged_queries, J.avail_for_query):
        for p in inspect.signature(f).parameters:
            assert not any(w == p or p.startswith(w + "_") or p.endswith("_" + w) for w in J.TRUTH_WORDS), (f.__name__, p)


def _one_query(S, truth_sid, regime, qlib, cand):
    hid, _ = J.cv_hidden_rows(S["L_sid"], S["L_lib"], S["struct_key"], S["struct_raw"], truth_sid, regime, qlib)
    gidx, gtani = NR.topk_neighbours(cand, S["ref_packed"], S["tabs"]["avail_all"], k=J.K + J.K_EXTRA)

    def exact(rows, avail_q):
        return NR.topk_neighbours(cand[rows], S["ref_packed"], avail_q, k=J.K)

    return hid, J.compute_query(np.arange(len(cand)), gidx, gtani, ~hid, aq_pos(0.4), 300.0, S["tabs"], score_fn_of(S), exact)


@pytest.mark.parametrize("regime", ["c2", "c3"])
def test_label_change_with_fixed_hidden_set_gives_same_bytes(regime):
    """sid 0 と別名の sid（同じ正準の鍵）は隠す行の集合が同じ。正解のラベルだけが違っても 5 列のバイトが同じ。"""
    S = synth(7)
    rng = S["rng"]
    cand = (rng.random((12, NB)) < 0.02).astype(np.uint8)
    alias = int(np.flatnonzero(S["struct_key"] == S["struct_key"][0])[-1])
    h0, (F0, *_r0) = _one_query(S, 0, regime, -1, cand)
    h1, (F1, *_r1) = _one_query(S, alias, regime, -1, cand)
    assert (h0 == h1).all() and alias != 0
    assert F0.tobytes() == F1.tobytes()
    assert np.isfinite(F0).any()


# ---------------------------------------------------------------- assert 4: 候補が正解のとき近傍に正解の構造が入らない
@pytest.mark.parametrize("regime", ["c2", "c3"])
def test_truth_candidate_never_neighbours_truth(regime):
    S = synth(8)
    tk = int(np.searchsorted(S["skeys"], S["struct_key"][0]))
    cand = np.unpackbits(S["ref_packed"][[tk, tk, 1]], axis=1)[:, :NB]          # 候補 0・1 = 正解の構造（Tanimoto 1）
    _h, (F, idx, used, _n) = _one_query(S, 0, regime, -1, cand)
    assert not (idx == tk).any()
    assert not np.isin(S["L_sid"][used], np.flatnonzero(S["struct_key"] == S["struct_key"][0])).any()
    # 隠さなければ正解の構造が先頭に来る（試しが意味を持つことの確かめ）
    gidx, _ = NR.topk_neighbours(cand, S["ref_packed"], S["tabs"]["avail_all"], k=J.K)
    assert gidx[0, 0] == tk


def test_c1_truth_kept_from_other_libraries():
    """c1 は照会のライブラリの行だけを隠すので、正解の構造は他のライブラリの参照が残れば近傍に入りうる。"""
    S = synth(9)
    libs = np.unique(S["L_lib"][np.isin(S["L_sid"], np.flatnonzero(S["struct_key"] == S["struct_key"][0]))])
    if len(libs) < 2:
        pytest.skip("合成データで正解のライブラリが 1 つ")
    tk = int(np.searchsorted(S["skeys"], S["struct_key"][0]))
    cand = np.unpackbits(S["ref_packed"][[tk]], axis=1)[:, :NB]
    hid, (F, idx, used, _n) = _one_query(S, 0, "c1", int(libs[0]), cand)
    assert idx[0, 0] == tk
    assert not hid[used].any()


def test_merged_queries_drop_empty_polarity():
    def merge(grp):
        return np.concatenate([g[0] for g in grp]), np.concatenate([g[1] for g in grp])

    def prep(m, i):
        k = i > 0
        return m[k], i[k]
    sp = [dict(mz=np.array([1.0]), it=np.array([1.0]), mode=1), dict(mz=np.array([2.0]), it=np.array([0.0]), mode=-1)]
    aq = J.merged_queries(sp, merge, prep)
    assert [a[0] for a in aq] == [1]
    assert J.merged_queries([], merge, prep) == []


def test_write_family_npz(tmp_path):
    p = tmp_path / "x.npz"
    J.write_family_npz(p, [7, 9], [np.zeros((2, 5), np.float32), np.full((3, 5), np.nan, np.float32)])
    z = np.load(p)
    assert z["ug"].tolist() == [7, 9] and z["n"].tolist() == [2, 3] and z["F"].shape == (5, 5)
    assert [str(x) for x in z["names"]] == list(J.NAMES)
