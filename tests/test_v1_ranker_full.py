"""scripts/train/v1_ranker_full.py の単体テスト（#317 版 1 の段 3 全行学習）。

- load_family_once が ranker_query_fold_cv.load_family と同じ値を返す（合成の npz、NaN を含む）
- train_full が「has_truth の群だけを R.fit_bag に渡す」のと同じ booster 文字列を返す（合成の行）
- 保存の形（TC RankerBag.save と同じ dict）が提出ノートと同じ読み方（pickle → Booster(model_str)）で読める
- main() を合成の rows・族で端から端まで回し、160 列・4 本・読み戻し・予測が有限・報告の行数
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/train"))
import ranker_query_fold_cv as R  # noqa: E402
import v1_ranker_full as V  # noqa: E402

lgb = pytest.importorskip("lightgbm")

SMALL = dict(R.V4B_PARAMS, num_threads=1, min_data_in_leaf=2, num_leaves=7)


def write_family(d: Path, groups, ncol, seed, names=None):
    """TC evalfe 形式の npz を 2 ファイルに分けて書く（names, n, ug, F）。"""
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    names = names or [f"c{j}" for j in range(ncol)]
    half = len(groups) // 2
    for k, part in enumerate((groups[:half], groups[half:])):
        ug = np.array([u for u, _ in part], np.int64)
        n = np.array([m for _, m in part], np.int64)
        F = rng.normal(size=(int(n.sum()), len(names))).astype(np.float32)
        F[::7, 0] = np.nan
        np.savez_compressed(d / f"ctx_s0_c{k:03d}.npz", ug=ug, n=n, F=F, names=np.array(names))
    return names


def synth_rows(n_groups=40, n_cand=6, nbase=3, seed=0, no_truth_every=4):
    rng = np.random.default_rng(seed)
    X, y, ug = [], [], []
    for u in range(n_groups):
        x = rng.normal(size=(n_cand, nbase)).astype(np.float32)
        t = np.zeros(n_cand, np.float32)
        if u % no_truth_every:
            t[rng.integers(n_cand)] = 1
            x[t > 0, 0] += 1.5
        X.append(x); y.append(t); ug.append(np.full(n_cand, u, np.int64))
    return np.concatenate(X), np.concatenate(y), np.concatenate(ug)


def test_load_family_once_equals_original(tmp_path):
    groups = [(u, 3 + u % 4) for u in range(10)]
    write_family(tmp_path / "fam", groups, 4, seed=1)
    a = R.load_family(str(tmp_path / "fam"))
    b = V.load_family_once(str(tmp_path / "fam"))
    assert V.same_family(a, b)
    assert sorted(b[0]) == list(range(10)) and b[1] == ["c0", "c1", "c2", "c3"]


def test_train_full_equals_fit_bag_on_truth_groups():
    X, y, ug = synth_rows()
    names = [f"f{j}" for j in range(X.shape[1])]
    bag, tr, n_groups, n_truth = V.train_full(X, y, ug, names, SMALL, 10, (0, 1))
    gu, st, en = R.group_bounds(ug)
    ht = np.array([y[s:e].max() > 0 for s, e in zip(st, en)])
    tr_ref = np.repeat(ht, en - st)
    assert np.array_equal(tr, tr_ref) and n_groups == 40 and n_truth == int(ht.sum()) == 30
    ref = R.fit_bag(X[tr_ref], y[tr_ref], ug[tr_ref], SMALL, 10, (0, 1), names)
    assert [b.model_to_string() for b in bag] == [b.model_to_string() for b in ref]


def test_saved_dict_reads_like_notebook(tmp_path):
    X, y, ug = synth_rows(nbase=160, n_groups=24)
    names = [f"f{j}" for j in range(160)]
    bag, tr, *_ = V.train_full(X, y, ug, names, SMALL, 5, (0, 1, 2, 3))
    d = V.bag_dict(bag, names, SMALL, 5)
    assert set(d) == {"features", "params", "rounds", "boosters"} and all(isinstance(s, str) for s in d["boosters"])
    p = tmp_path / "ranker_v4b.pkl"
    pickle.dump(d, open(p, "wb"))
    feats, bs = V.load_like_notebook(p)
    assert feats == names and len(bs) == 4
    s_nb = np.mean([b.predict(X) for b in bs], axis=0)
    s_ref = R.predict_bag(bag, X, 1)
    assert np.isfinite(s_nb).all() and np.allclose(s_nb, s_ref)


def test_main_end_to_end_synthetic(tmp_path, monkeypatch):
    nbase = 4
    base = [f"b{j}" for j in range(nbase)]
    rows_paths = []
    all_groups = []
    for shard in (0, 1):
        X, y, g = synth_rows(n_groups=20, n_cand=5, nbase=nbase, seed=shard)
        p = tmp_path / f"rows_{shard}.npz"
        np.savez(p, X=X, y=y, g=g, features=np.array(base))
        gid = np.unique(g)
        pd.DataFrame(dict(gid=gid, shard=shard, n_cand=5)).to_parquet(str(p).replace(".npz", "_meta.parquet"))
        rows_paths.append(str(p))
        all_groups += [(shard * 10_000_000 + int(u), 5) for u in gid]
    fams, only, feats = ["famA", "famB"], [], list(base)
    for i, fam in enumerate(fams):
        nm = write_family(tmp_path / "fd" / fam, all_groups, 0, seed=10 + i, names=["x", "y", "z"])
        only += [f"{fam}:x", f"{fam}:z"]
        feats += [f"{fam}__x", f"{fam}__z"]
        assert nm == ["x", "y", "z"]
    # 160 列の assert（load_like_notebook）は本番の形。ここでは列の数だけ合成に合わせる
    vj = tmp_path / "ranker_v4b.json"
    vj.write_text(json.dumps(dict(fams=fams, only=",".join(only), features=feats, params=R.V4B_PARAMS, rounds=3,
                                  seeds="0,1,2,3")))
    monkeypatch.setattr(R, "V4B_JSON", vj)
    monkeypatch.setattr(R, "load_v4b_hparams", lambda: (dict(SMALL), 3, (0, 1, 2, 3)))
    seen = {}

    def fake_load(p):
        RK = pickle.load(open(p, "rb"))
        seen["RK"] = RK
        return list(RK["features"]), [lgb.Booster(model_str=s) for s in RK["boosters"]]

    monkeypatch.setattr(V, "load_like_notebook", fake_load)
    out = tmp_path / "out"
    V.main(["--rows", *rows_paths, "--family-dir", str(tmp_path / "fd"), "--out", str(out), "--n-ctx", "2"])
    rep = json.load(open(out / "v1_ranker_full_report.json"))
    assert rep["status"] == "ok" and rep["n_rows"] == 200 and rep["n_groups"] == 40
    assert rep["n_groups_has_truth"] == 30 and rep["train_rows"] == 150
    assert rep["predict_shard0_finite"] and rep["predict_shard0_rows"] == 100
    assert all(v["equal"] for v in rep["load_family_equal_check"].values())
    assert rep["params_run"]["num_threads"] == 4
    RK = seen["RK"]
    assert RK["features"] == feats and len(RK["boosters"]) == 4 and RK["rounds"] == 3
    # 対照の hashes を渡すと一致を assert する（違えば落ちる）
    with pytest.raises(AssertionError):
        V.main(["--rows", *rows_paths, "--family-dir", str(tmp_path / "fd"), "--out", str(out), "--n-ctx", "2",
                "--expect-load-hashes", json.dumps(dict(rep["load_hashes"], X="bad"))])
    V.main(["--rows", *rows_paths, "--family-dir", str(tmp_path / "fd"), "--out", str(out), "--n-ctx", "2",
            "--expect-load-hashes", json.dumps(rep["load_hashes"])])
    assert json.load(open(out / "v1_ranker_full_report.json"))["load_hashes_equal_control"] is True
