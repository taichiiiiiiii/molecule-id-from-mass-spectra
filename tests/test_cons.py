"""scripts/features/cons.py・run_cons.py の単体テスト（#413、docs/research/cons-prereg.md §2・§4）。合成データだけ。"""
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/features"))
import cons  # noqa: E402
import run_cons  # noqa: E402

J = {n: j for j, n in enumerate(cons.NAMES)}


def gaps_from_scores(S):
    """経路ごとの点（行 × 7）から「値 − 群の最大」を作る（1 群）。"""
    S = np.asarray(S, float)
    return S - S.max(0)


def one(S):
    G = gaps_from_scores(S)
    return cons.cons_features(G, np.array([0]), np.array([len(G)]))


def test_names_inputs_fixed():
    assert cons.FAMILY == "cons"
    assert cons.INPUTS == ("lib_gap", "fz_gap", "ap_gap", "fr_gap", "sf_gap", "xs_gap", "fragnet__fn_gap")
    assert cons.NAMES == tuple(sorted(("votes", "mean_rank", "worst_rank", "n_active", "vote_margin")))


def test_hand_example():
    # 3 候補、7 経路。経路 0〜2 は有効、3〜6 は全部同じ値（無効）
    S = np.zeros((3, 7))
    S[:, 0] = [3, 2, 1]        # 候補 0 が 1 位
    S[:, 1] = [1, 3, 2]        # 候補 1 が 1 位
    S[:, 2] = [5, 1, 5]        # 候補 0・2 が同点の 1 位（平均の順位 1.5 → r = 0.25）
    F = one(S)
    assert F[:, J["n_active"]].tolist() == [3, 3, 3]
    assert F[:, J["votes"]].tolist() == [2, 1, 1]
    assert F[:, J["vote_margin"]].tolist() == [1, -1, -1]
    r0 = np.array([[0, 1, 0.25], [0.5, 0, 1], [1, 0.5, 0.25]])
    np.testing.assert_allclose(F[:, J["mean_rank"]], r0.mean(1), rtol=1e-6)
    np.testing.assert_allclose(F[:, J["worst_rank"]], r0.max(1), rtol=1e-6)


def test_ties_use_average_rank():
    r = cons.avg_rank_desc(np.array([1.0, 3.0, 3.0, 2.0, 3.0]))
    assert r.tolist() == [5.0, 2.0, 2.0, 4.0, 2.0]


def test_all_same_route_is_inactive_and_no_active_gives_nan():
    S = np.ones((4, 7))                       # 全経路が全候補で同じ値
    F = one(S)
    assert (F[:, J["n_active"]] == 0).all() and (F[:, J["votes"]] == 0).all()
    assert np.isnan(F[:, J["mean_rank"]]).all() and np.isnan(F[:, J["worst_rank"]]).all()
    assert (F[:, J["vote_margin"]] == 0).all()   # 候補が 2 つ以上なら NaN ではない


def test_single_candidate_group():
    G = np.zeros((1, 7))
    F = cons.cons_features(G, np.array([0]), np.array([1]))
    assert F[0, J["votes"]] == 0 and F[0, J["n_active"]] == 0
    assert np.isnan(F[0, J["mean_rank"]]) and np.isnan(F[0, J["worst_rank"]]) and np.isnan(F[0, J["vote_margin"]])


def test_group_boundaries_independent():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 7)); B = rng.normal(size=(3, 7)); B[:, 4] = 0.7
    GA, GB = gaps_from_scores(A), gaps_from_scores(B)
    F = cons.cons_features(np.vstack([GA, GB]), np.array([0, 5]), np.array([5, 8]))
    np.testing.assert_array_equal(F[:5], one(A))
    np.testing.assert_array_equal(F[5:], one(B))
    assert F[5:, J["n_active"]].tolist() == [6, 6, 6]
    with pytest.raises(AssertionError):
        cons.cons_features(np.vstack([GA, GB]), np.array([0, 4]), np.array([5, 8]))   # 境が連続でない


# ---------------------------------------------------------------- 漏れの assert（§4）
def test_leak1_run_cons_ignores_y(tmp_path):
    """(1) rows の y を別の並べ方にしても、run_cons の 5 列はバイトで同じ。"""
    arm = make_arm(tmp_path / "a", seed=3, y_seed=0)
    arm2 = make_arm(tmp_path / "b", seed=3, y_seed=99)
    rc1, _ = run_cons.run(arm, tmp_path / "o1"); rc2, _ = run_cons.run(arm2, tmp_path / "o2")
    assert rc1 == rc2 == 0
    for f in sorted((tmp_path / "o1").glob("*.npz")):
        a, b = np.load(f), np.load(tmp_path / "o2" / f.name)
        assert a["F"].tobytes() == b["F"].tobytes() and np.array_equal(a["ug"], b["ug"])


def test_leak2_n_active_constant_in_group():
    rng = np.random.default_rng(2)
    G = np.vstack([gaps_from_scores(rng.normal(size=(m, 7)).round(1)) for m in (4, 7, 2)])
    F = cons.cons_features(G, np.array([0, 4, 11]), np.array([4, 11, 13]))
    for a, b in ((0, 4), (4, 11), (11, 13)):
        assert len(set(F[a:b, J["n_active"]].tolist())) == 1


def test_leak3_signature_has_no_labels():
    assert list(inspect.signature(cons.cons_features).parameters) == ["gaps", "st", "en"]


def test_leak4_nan_only_where_defined():
    rng = np.random.default_rng(4)
    G = np.vstack([gaps_from_scores(rng.normal(size=(m, 7))) for m in (3, 1, 5)])
    G[4:, :] = 0                                     # 3 つめの群（行 4〜8）は全経路が無効
    F = cons.cons_features(G, np.array([0, 3, 4]), np.array([3, 4, 9]))
    nan = np.isnan(F)
    assert not nan[:, J["votes"]].any() and not nan[:, J["n_active"]].any()
    assert nan[:, J["vote_margin"]].tolist() == [False] * 3 + [True] + [False] * 5
    assert nan[:, J["mean_rank"]].tolist() == [False] * 3 + [True] * 6
    assert nan[:, J["worst_rank"]].tolist() == nan[:, J["mean_rank"]].tolist()
    with pytest.raises(AssertionError):
        G2 = G.copy(); G2[0, 0] = np.nan
        cons.cons_features(G2, np.array([0, 3, 4]), np.array([3, 4, 9]))


# ---------------------------------------------------------------- run_cons（族の形式・群の最大の点検）
def make_arm(d: Path, seed=0, y_seed=0, bad_max=False):
    rng = np.random.default_rng(seed)
    ry = np.random.default_rng(y_seed)
    base = ["lib_gap", "x1", "fz_gap", "ap_gap", "fr_gap", "sf_gap", "xs_gap", "x2"]
    (d / "rows").mkdir(parents=True); (d / "feats/fragnet").mkdir(parents=True)
    sizes = {0: [3, 1, 4], 1: [2, 5]}
    for shard, ns in sizes.items():
        Xs, gs = [], []
        for gid, m in enumerate(ns):
            S = rng.normal(size=(m, len(base))).round(1)
            X = S - S.max(0)
            if bad_max and shard == 1 and gid == 0:
                X[:, 0] += 0.5
            Xs.append(X); gs.append(np.full(m, gid))
        X = np.vstack(Xs).astype(np.float32); g = np.concatenate(gs)
        y = (ry.random(len(g)) < 0.3).astype(np.float32)
        np.savez(d / "rows" / f"rows_{shard}.npz", X=X, y=y, g=g, features=np.array(base))
        pd.DataFrame(dict(gid=np.arange(len(ns)), shard=shard, n_cand=ns)).to_parquet(d / "rows" / f"rows_{shard}_meta.parquet")
    # fragnet の族: 2 つの ctx に群を分ける
    for c, groups in enumerate(([(0, 0), (1, 1)], [(0, 1), (0, 2), (1, 0)])):
        ugs = [sh * 10_000_000 + gid for sh, gid in groups]
        ns = [sizes[sh][gid] for sh, gid in groups]
        F = []
        for m in ns:
            s = rng.normal(size=m).round(1)
            F.append(np.column_stack([s - s.max(), s]))
        np.savez(d / "feats/fragnet" / f"ctx_s0_c{c:03d}.npz", ug=np.array(ugs), n=np.array(ns), F=np.vstack(F),
                 names=np.array(["fn_gap", "fn_score"]))
    return d


def test_run_cons_matches_pure_function(tmp_path):
    arm = make_arm(tmp_path / "arm")
    rc, summ = run_cons.run(arm, tmp_path / "out")
    assert rc == 0 and len(summ) == 2
    for cf in sorted((arm / "feats/fragnet").glob("*.npz")):
        z = np.load(cf); o = np.load(tmp_path / "out" / cf.name)
        assert [str(x) for x in o["names"]] == list(cons.NAMES)
        assert np.array_equal(o["ug"], z["ug"]) and np.array_equal(o["n"], z["n"]) and o["F"].dtype == np.float32
        off = np.r_[0, np.cumsum(z["n"])]
        for i, u in enumerate(z["ug"]):
            sh, gid = divmod(int(u), 10_000_000)
            r = np.load(arm / "rows" / f"rows_{sh}.npz")
            nm = [str(x) for x in r["features"]]
            Xg = r["X"][r["g"] == gid][:, [nm.index(c) for c in cons.INPUTS[:6]]]
            G7 = np.column_stack([Xg, z["F"][off[i]:off[i + 1], 0]])
            exp = cons.cons_features(G7, np.array([0]), np.array([len(G7)]))
            np.testing.assert_array_equal(o["F"][off[i]:off[i + 1]], exp)
        rec = json.loads((tmp_path / "out" / f"{cf.stem}.json").read_text())
        assert rec["groups_cols_max_not_zero"] == 0


def test_run_cons_stops_when_gap_is_not_value_minus_group_max(tmp_path):
    arm = make_arm(tmp_path / "arm", bad_max=True)
    rc, _ = run_cons.run(arm, tmp_path / "out")
    assert rc == 4


def test_run_cons_only_ctx(tmp_path):
    arm = make_arm(tmp_path / "arm")
    rc, summ = run_cons.run(arm, tmp_path / "out", ["ctx_s0_c001"])
    assert rc == 0 and [s["ctx"] for s in summ] == ["ctx_s0_c001"]


# ---------------------------------------------------------------- 試しの止める規則 (ii)（cons_trial.compare）
def test_trial_compare_stop_rule_ii():
    import cons_trial
    rng = np.random.default_rng(5)
    F = rng.normal(size=(50, 5)).astype(np.float32)
    F[:3, cons.NAMES.index("mean_rank")] = np.nan
    ex = {"a": rng.normal(size=50).astype(np.float32), "const": np.ones(50, np.float32)}
    res, gmax, byte_eq, stop = cons_trial.compare(F, ex)
    assert not stop and byte_eq == [] and abs(gmax["r"]) < 0.99
    assert any(z.startswith("const") for z in res["votes"]["zero_var"])        # 分散 0 は相関を出さず記録
    assert abs(res["mean_rank"]["nan_frac"] - 3 / 50) < 1e-9
    ex["copy"] = F[:, cons.NAMES.index("votes")].copy()                         # バイト一致
    assert cons_trial.compare(F, ex)[3] and ["votes", "copy"] in cons_trial.compare(F, ex)[2]
    ex2 = {"near": (F[:, 0] * 2 + 1e-4 * rng.normal(size=50)).astype(np.float32)}  # |r| ≥ 0.99（NaN の行は除く）
    r = cons_trial.compare(F, ex2)
    assert r[3] and r[1]["cons"] == cons.NAMES[0] and r[1]["other"] == "near"


def test_run_cons_stops_when_input_column_missing(tmp_path):
    arm = make_arm(tmp_path / "arm")
    z = dict(np.load(arm / "rows/rows_0.npz"))
    z["features"] = np.array([("lib_gapX" if n == "lib_gap" else n) for n in z["features"]])
    np.savez(arm / "rows/rows_0.npz", **z)
    assert run_cons.run(arm, tmp_path / "out")[0] == 4
    arm2 = make_arm(tmp_path / "arm2")
    for f in (arm2 / "feats/fragnet").glob("*.npz"):
        z = dict(np.load(f)); z["names"] = np.array(["fn_gapX", "fn_score"]); np.savez(f, **z)
    assert run_cons.run(arm2, tmp_path / "out2")[0] == 4
