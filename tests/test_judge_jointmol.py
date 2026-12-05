"""scripts/features/judge_jointmol.py の単体テスト（#399、#400 §3.3）。合成データで、規則の判定関数が §3.3 の式どおりであること、
v3 の正解と同じ canonical key の照会を学習から除くこと、params が既定から変わらないこと（num_threads だけ）、族ごとの dir の読み込みが
R.load_rows と同じ値になること、子の段を通した judge_report.json の項目を確かめる。"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/features"))
sys.path.insert(0, str(ROOT / "scripts/train"))
import judge_jointmol as JJ  # noqa: E402
import ranker_query_fold_cv as R  # noqa: E402


def ps(lo, hi=None, status="ok"):
    return dict(status=status, lo=lo, hi=hi if hi is not None else lo + 0.01, delta=lo + 0.005)


def v3(lo1, t_ctrl, t_var):
    return {"v3_c1": dict(lo=lo1, hi=lo1 + 0.01), "v3_c2": dict(top25_control=t_ctrl, top25_variant=t_var)}


# ---------------------------------------------------------------- 規則（§3.3）
@pytest.mark.parametrize("per,v,expect", [
    (dict(c1=ps(-0.01), c2=ps(0.001), c3=ps(-0.02)), v3(-0.02, 7, 7), "adopt"),      # 境界: −0.02 は ≥ を満たす、C2 は同数で可
    (dict(c1=ps(-0.0201), c2=ps(0.01), c3=ps(0.0)), v3(0.0, 7, 8), "reject"),         # 1 型の下限 < −0.02
    (dict(c1=ps(0.0), c2=ps(0.0), c3=ps(-0.01)), v3(0.0, 7, 8), "reject"),            # 下限 > 0 が 1 つも無い（0 は > 0 でない）
    (dict(c1=ps(0.0), c2=ps(0.001), c3=ps(0.0)), v3(-0.0201, 7, 8), "reject"),        # C1 の下限 < −0.02
    (dict(c1=ps(0.0), c2=ps(0.001), c3=ps(0.0)), v3(0.0, 8, 7), "reject"),            # C2: 変種 < 対照
    (dict(c1=ps(0.0), c2=ps(0.001), c3=dict(status="absent")), v3(0.0, 7, 8), "reject"),  # 型が欠けた
    (dict(c1=ps(0.0), c2=ps(0.001), c3=ps(0.0)), None, "reject"),                     # C1・C2 が計算できない
])
def test_decide_rule(per, v, expect):
    d = JJ.decide(per, v)
    assert d["decision"] == expect
    if expect == "adopt":
        assert d["ok_all"] and d["any_pos"] and d["C1"] and d["C2"]


def test_decide_ignores_type_sets_other_than_c123():
    per = dict(c1=ps(0.0), c2=ps(0.001), c3=ps(0.0), np=ps(-0.5), syn=dict(status="absent"))
    assert JJ.decide(per, v3(0.0, 7, 7))["decision"] == "adopt"


def test_verdict_line_wording():
    per = dict(c1=ps(0.0), c2=ps(0.001), c3=ps(0.0))
    s = JJ.verdict_line(per, v3(-0.01, 7, 8), JJ.decide(per, v3(-0.01, 7, 8)))
    assert "型すべて下限 ≥ −0.02 かつ 1 つ以上で下限 > 0" in s and "C1: v3_c1 の差の下限" in s and "C2: v3_c2 の上位 25 の数 変種 8 ≥ 対照 7" in s
    assert s.endswith("adopt")


# ---------------------------------------------------------------- ハイパラ
def test_params_unchanged_except_threads():
    params, run_params, rounds, seeds = JJ.hparams()
    assert params == R.V4B_PARAMS and rounds == 500 and seeds == (0, 1, 2, 3)
    diff = {k for k in set(params) | set(run_params) if params.get(k) != run_params.get(k)}
    assert diff == {"num_threads"} and run_params["num_threads"] == 4
    assert JJ.params_sha256(params, rounds, seeds) == JJ.params_sha256(dict(R.V4B_PARAMS), 500, (0, 1, 2, 3))
    assert JJ.params_sha256(dict(params, learning_rate=0.05), rounds, seeds) != JJ.params_sha256(params, rounds, seeds)


def test_jm_names_match_family():
    import jointmol
    assert JJ.JM_NAMES == jointmol.NAMES and JJ.JM == jointmol.FAMILY


# ---------------------------------------------------------------- fold の境・v3 の正解の除外
def test_fold_split_rejects_key_on_both_sides():
    gfold = np.array([0, 0, 1, 1]); gsid = np.array([1, 2, 3, 4]); ht = np.ones(4, bool)
    tr, te = JJ.fold_split(gfold, gsid, np.array(["a", "b", "c", "d"]), ht, 0)
    assert tr.tolist() == [False, False, True, True] and te.tolist() == [True, True, False, False]
    with pytest.raises(AssertionError):
        JJ.fold_split(gfold, gsid, np.array(["a", "b", "a", "d"]), ht, 0)


def test_v3_train_groups():
    gkey = np.array(["k1", "k2", "k3", "k1", "k4"])
    ht = np.array([True, True, True, True, False])
    keep, n = JJ.v3_train_groups(gkey, ht, {"k1", "k4"})
    assert keep.tolist() == [False, True, True, False, False] and n == 2


def test_v3_truth_keys_maps_aliases(tmp_path):
    st = pd.DataFrame(dict(sid=[0, 1, 2], inchikey14=["IKA", "IKB", "IKC"], key=["K1", "K1", "K2"]))
    st.to_parquet(tmp_path / "s.parquet")
    for h, iks in (("v3_c1", ["IKA"]), ("v3_c2", ["IKC"])):
        (tmp_path / h).mkdir()
        pd.DataFrame(dict(molecule_id=[f"{h}_0"], inchikey14=iks)).to_csv(tmp_path / h / "truth.csv", index=False)
    keys, per = JJ.v3_truth_keys(tmp_path / "s.parquet", tmp_path)
    assert keys == {"K1", "K2"} and per == {"v3_c1": 1, "v3_c2": 1}
    # 別名（IKB は key K1）の照会も除かれる
    keep, n = JJ.v3_train_groups(np.array(["K1", "K1", "K3"]), np.ones(3, bool), keys)
    assert keep.tolist() == [False, False, True] and n == 2


def test_v3_compare_counts_and_changed():
    tid = {"v3_c1": ["a", "b", "c", "d"], "v3_c2": ["e", "f"]}
    pa = pd.DataFrame(dict(molecule_id=["a", "b", "c", "e"], regime=["v3_c1"] * 3 + ["v3_c2"], rr=[1.0, 0.5, 0.0, 0.0]))
    pb = pd.DataFrame(dict(molecule_id=["a", "b", "c", "e"], regime=["v3_c1"] * 3 + ["v3_c2"], rr=[1.0, 1.0, 0.2, 0.0]))
    r = JJ.v3_compare(pa, pb, tid, reps=200)
    assert r["v3_c1"]["n"] == 4 and r["v3_c1"]["top25_control"] == 2 and r["v3_c1"]["top25_variant"] == 3
    assert r["v3_c1"]["n_missing_zero_cand"] == [1, 1] and r["v3_c1"]["delta"] == pytest.approx((0.5 + 0.2) / 4)
    assert [x["molecule_id"] for x in r["v3_c1"]["rank_changed"]] == ["b", "c"]
    assert r["v3_c2"]["top25_control"] == r["v3_c2"]["top25_variant"] == 0 and r["v3_c2"]["n_rank_changed"] == 0


# ---------------------------------------------------------------- 合成の腕（読み込み・子の段・judge_report）
BASE = ["lib_max", "b1"]
FAM = "famA"
FNAMES = ["fa1", "fa2"]
TYPES4 = ["np", "nplib", "syn", "plusk"]


def write_fam(d, ug_list, ncand, names, rng, fname):
    d.mkdir(parents=True, exist_ok=True)
    F = rng.random((int(sum(ncand)), len(names))).astype(np.float32)
    np.savez(d / fname, ug=np.array(ug_list, np.int64), n=np.array(ncand, np.int64), F=F, names=np.array(names))


def make_world(tmp, n_struct_per_fold=10, n_cand=6, seed=0):
    rng = np.random.default_rng(seed)
    cv = tmp / "cv"; v3d = tmp / "v3"; jcv = tmp / "jm_cv"; jv3 = tmp / "jm_v3"
    (cv / "rows").mkdir(parents=True); (v3d / "rows").mkdir(parents=True)
    structs, folds = [], []
    per = {0: dict(X=[], y=[], g=[], meta=[]), 1: dict(X=[], y=[], g=[], meta=[])}   # 2 シャード（構造の sid の偶奇）
    gid = {0: 0, 1: 0}
    sid = 0
    for k in range(5):
        for s in range(n_struct_per_fold):
            ik = f"IK{sid:04d}"; key = f"K{sid:04d}"
            structs.append(dict(sid=sid, inchikey14=ik, key=key)); folds.append(dict(inchikey14=ik, fold_identity=k))
            sh = sid % 2
            for r in ("c1", "c2", "c3"):
                xx = rng.random((n_cand, len(BASE))).astype(np.float32)
                yy = np.zeros(n_cand, np.float32)
                if r != "c3" or sid % 4 < 2:
                    t = int(rng.integers(n_cand)); yy[t] = 1; xx[t, 0] += 0.5
                d = per[sh]
                d["X"].append(xx); d["y"].append(yy); d["g"].append(np.full(n_cand, gid[sh], np.int32))
                d["meta"].append(dict(gid=gid[sh], shard=sh, sid=sid, fold=TYPES4[sid % 4], regime=r, qlib=0, n_cand=n_cand,
                                      has_truth=int(yy.sum() > 0)))
                gid[sh] += 1
            sid += 1
    for sh, d in per.items():   # 群の順を逆にして書く（読み込みの並べ替えを通す）。族は ctx 2 本に分ける
        o = list(range(len(d["X"])))[::-1]
        np.savez(cv / f"rows/rows_{sh}.npz", X=np.concatenate([d["X"][i] for i in o]), y=np.concatenate([d["y"][i] for i in o]),
                 g=np.concatenate([d["g"][i] for i in o]), features=np.array(BASE))
        pd.DataFrame(d["meta"]).to_parquet(cv / f"rows/rows_{sh}_meta.parquet", index=False)
        ug = [sh * 10_000_000 + i for i in range(gid[sh])]
        half = len(ug) // 2
        for c, part in enumerate((ug[:half], ug[half:])):
            write_fam(cv / "feats" / FAM, part, [n_cand] * len(part), FNAMES, rng, f"ctx_s{sh}_c{c:03d}.npz")
            write_fam(jcv, part[::-1], [n_cand] * len(part), list(JJ.JM_NAMES), rng, f"ctx_s{sh}_c{c:03d}.npz")
    # v3: 2 set × 4 分子。v3 の正解の 3 構造は CV の構造と同じ canonical key（学習から除く対象）
    truth = {"v3_c1": [], "v3_c2": []}
    for h, shard in JJ.V3_SETS.items():
        Xv, yv, gv, mv = [], [], [], []
        for i in range(4):
            xx = rng.random((n_cand, len(BASE))).astype(np.float32); yy = np.zeros(n_cand, np.float32); yy[i % n_cand] = 1
            Xv.append(xx); yv.append(yy); gv.append(np.full(n_cand, i, np.int32))
            mv.append(dict(gid=i, shard=shard, molecule_id=f"{h}_{i}", sid=-1, regime=h, n_cand=n_cand, has_truth=1))
            truth[h].append(dict(molecule_id=f"{h}_{i}", inchikey14=f"IK{(i * 7 + shard) % (5 * n_struct_per_fold):04d}"))
        np.savez(v3d / f"rows/rows_{shard}.npz", X=np.concatenate(Xv), y=np.concatenate(yv), g=np.concatenate(gv), features=np.array(BASE))
        pd.DataFrame(mv).to_parquet(v3d / f"rows/rows_{shard}_meta.parquet", index=False)
        ugv = [shard * 10_000_000 + i for i in range(4)]
        write_fam(v3d / "feats" / FAM, ugv, [n_cand] * 4, FNAMES, rng, f"ctx_s{shard}_c000.npz")
        write_fam(jv3, ugv, [n_cand] * 4, list(JJ.JM_NAMES), rng, f"ctx_s{shard}_c000.npz")
    pd.DataFrame(structs).to_parquet(tmp / "structs.parquet")
    pd.DataFrame(folds).to_parquet(tmp / "folds.parquet")
    for h, rows in truth.items():
        (tmp / "truth" / h).mkdir(parents=True)
        pd.DataFrame(rows).to_csv(tmp / "truth" / h / "truth.csv", index=False)
    spec = ([FAM], [f"{FAM}:{n}" for n in FNAMES], BASE + [f"{FAM}__{n}" for n in FNAMES])
    a = argparse.Namespace(cv_arm=str(cv), v3_arm=str(v3d), jm_cv=str(jcv), jm_v3=str(jv3), out=str(tmp / "out"), threads=1,
                           structs=str(tmp / "structs.parquet"), folds=str(tmp / "folds.parquet"), truth_dir=str(tmp / "truth"),
                           required_sets=str(R.REQUIRED_SETS), v4b_json=None, smoke=True, label="variant", k=0, fold_list=None,
                           _spec=spec)
    return a, structs, truth


def test_load_arm_equals_R_load_rows(tmp_path):
    a, _, _ = make_world(tmp_path)
    fams, only, expect = a._spec
    assert len(JJ.cv_rows(a.cv_arm)) == 2
    X0, y0, u0, n0, m0 = R.load_rows([a.cv_arm + "/rows"], a.cv_arm + "/feats", fams, only)
    dirs, f1, o1, e1 = JJ.arm_layout("control", Path(a.cv_arm) / "feats", a.jm_cv, a._spec)
    X1, y1, u1, n1, m1 = JJ.load_arm(JJ.cv_rows(a.cv_arm), dirs, f1, o1)
    assert n0 == n1 == expect and np.array_equal(X0, X1) and np.array_equal(y0, y1) and np.array_equal(u0, u1)
    assert m0.equals(m1)
    dirs, f2, o2, e2 = JJ.arm_layout("variant", Path(a.cv_arm) / "feats", a.jm_cv, a._spec)
    X2, y2, u2, n2, _ = JJ.load_arm(JJ.cv_rows(a.cv_arm), dirs, f2, o2)
    assert n2 == e2 == expect + [f"jointmol__{n}" for n in JJ.JM_NAMES]
    assert np.array_equal(X2[:, :len(expect)], X1) and X2.shape[1] == len(expect) + 5
    # 全 165 相当の列: jointmol を族として同じ dir に置いた R.load_rows と同じ値
    import shutil
    shutil.copytree(a.jm_cv, Path(a.cv_arm) / "feats" / "jointmol")
    X3, y3, u3, n3, _ = R.load_rows([a.cv_arm + "/rows"], a.cv_arm + "/feats", fams + ["jointmol"], o2)
    assert n3 == n2 and np.array_equal(X3, X2) and np.array_equal(u3, u2)


def test_family_files_rejects_tmp_and_duplicates(tmp_path):
    rng = np.random.default_rng(1)
    d = tmp_path / "fam"
    write_fam(d, [0, 1], [2, 2], FNAMES, rng, "ctx_s0_c000.npz")
    write_fam(d, [1], [2], FNAMES, rng, "ctx_s0_c001.npz")
    with pytest.raises(AssertionError):
        JJ.load_family_once(d)                   # 同じ ug が 2 本に
    (d / "ctx_s0_c001.npz").unlink()
    write_fam(d, [2], [2], FNAMES, rng, "ctx_s0_c001.tmp.npz")
    with pytest.raises(AssertionError):
        JJ.family_files(d)                       # 書きかけの tmp


def test_smoke_refuses_real_data():
    a = argparse.Namespace(cv_arm=str(JJ.DEFAULTS["cv_arm"]), v3_arm="/x", jm_cv="/x", jm_v3="/x", out="/x")
    with pytest.raises(AssertionError):
        JJ.guard_smoke(a)


def test_v3_compare_rejects_unknown_molecule():
    tid = {"v3_c1": ["a", "b"], "v3_c2": ["e"]}
    pa = pd.DataFrame(dict(molecule_id=["a", "zz"], regime=["v3_c1"] * 2, rr=[1.0, 0.5]))
    with pytest.raises(AssertionError):
        JJ.v3_compare(pa, pa, tid, reps=10)


def test_children_and_report(tmp_path, monkeypatch):
    a, structs, truth = make_world(tmp_path)
    seen = []
    orig_fit = R.fit_bag

    def fit_rec(X, y, g, params, rounds, seeds, names):
        seen.append(dict(groups=set(int(u) for u in np.unique(g)), params=dict(params), rounds=rounds, seeds=tuple(seeds), names=list(names)))
        return orig_fit(X, y, g, params, rounds, seeds, names)
    monkeypatch.setattr(R, "fit_bag", fit_rec)
    folds = JJ.cv_folds(a)
    assert folds == [0, 1, 2, 3, 4]
    for label in ("control", "variant"):
        for k in folds:
            JJ.child_fold(argparse.Namespace(**{**vars(a), "label": label, "k": k}))
        JJ.child_assemble(argparse.Namespace(**{**vars(a), "label": label, "fold_list": ",".join(map(str, folds))}))
    for label in ("control", "variant"):
        JJ.child_v3rank(argparse.Namespace(**{**vars(a), "label": label}))
    # 学習は fold の外だけ（CV）、v3 は v3 の正解の鍵の照会を除く
    meta = pd.concat([pd.read_parquet(p) for p in sorted(Path(a.cv_arm).glob("rows/rows_*_meta.parquet"))])
    ugof = lambda r: int(r.shard) * 10_000_000 + int(r.gid)
    sid2fold = {s["sid"]: s["sid"] // 10 for s in structs}
    g2fold = {ugof(r): sid2fold[int(r.sid)] for r in meta.itertuples()}
    for i, rec in enumerate(seen[:5]):
        assert all(g2fold[u] != i for u in rec["groups"])
    v3k = {f"K{ik[2:]}" for h in truth for ik in (x["inchikey14"] for x in truth[h])}
    sid_key = {s["sid"]: s["key"] for s in structs}
    g2key = {ugof(r): sid_key[int(r.sid)] for r in meta.itertuples()}
    for rec in (seen[10], seen[11]):
        assert rec["groups"] and not ({g2key[u] for u in rec["groups"]} & v3k)
    expect_excl = sum(1 for r in meta.itertuples() if g2key[ugof(r)] in v3k and r.has_truth)
    rr = json.load(open(Path(a.out) / "v3/variant/rank_report.json"))
    assert rr["n_excluded_v3_key_groups"] == expect_excl > 0
    # params は両腕・全段で同じ（num_threads だけ実行用）
    assert all(r["params"] == seen[0]["params"] for r in seen) and {r["rounds"] for r in seen} == {JJ.SMOKE_ROUNDS}
    assert seen[0]["names"] == a._spec[2] and seen[5]["names"] == a._spec[2] + [f"jointmol__{n}" for n in JJ.JM_NAMES]
    rep = JJ.finalize(a, dict(children=[]))
    for k in ("types", "C1", "C2", "v3_sets", "rank_changed_cv", "importance", "params_sha256", "decision", "verdict_line",
              "control_config", "includes_ch2_rows"):
        assert k in rep, k
    assert set(rep["types"]) == {"c1", "c2", "c3"} and all("lo" in rep["types"][c] and "hi" in rep["types"][c] for c in rep["types"])
    assert {"lo", "hi"} <= set(rep["C1"]) and {"top25_control", "top25_variant"} <= set(rep["C2"])
    assert len({rep["params_sha256"][k] for k in ("control", "variant", "v3_control", "v3_variant")}) == 1
    assert [x["name"] for x in rep["importance"]["cv_variant"]["jointmol"]] == [f"jointmol__{n}" for n in JJ.JM_NAMES]
    assert rep["decision"]["decision"] in ("adopt", "reject")
    assert rep["decision"] == JJ.decide(rep["compare_cv"]["per_set"], rep["v3_sets"])
    inp = JJ.check_inputs(a, smoke=True)
    assert inp["npz_counts"]["cv"]["jointmol"] == 4 and inp["npz_counts"]["v3"]["jointmol"] == 2
