"""scripts/train/ranker_query_fold_cv.py の単体テスト（#333）。合成の 3 fold の表で、手計算の MRR・fold の外の予測だけを
使うこと・必要な集合の欠けで incomplete になること・ハイパラが v4b の json と一致することを確かめる。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/train"))
import ranker_query_fold_cv as Q  # noqa: E402

SPEC = Q.load_required()


def synth(types=("np", "nplib", "syn", "plusk"), regimes=("c1", "c2", "c3"), n_struct_per_fold=4, n_cand=5):
    """3 fold × 構造 × 組の照会。正解の位置（score = X[:,0] の順位）は群ごとに決まっている。"""
    rows_X, rows_y, ug, meta = [], [], [], []
    u = 0
    sid = 0
    expect_rr = {}
    for k in range(3):
        for s in range(n_struct_per_fold):
            t = types[(k * n_struct_per_fold + s) % len(types)]
            for r in regimes:
                pos = (sid + len(r)) % n_cand  # 正解の順位 = pos + 1
                x0 = np.arange(n_cand, 0, -1, dtype=np.float32)  # 降順の点 → 行 i の順位は i+1
                y = np.zeros(n_cand, np.float32)
                y[pos] = 1
                rows_X.append(np.c_[x0, np.zeros(n_cand, np.float32) + (0.995 if r == "c1" else 0.3)])
                rows_y.append(y)
                ug.append(np.full(n_cand, u, np.int64))
                meta.append(dict(ug=u, sid=sid, fold=t, regime=r, qlib=0, n_cand=n_cand, has_truth=1, cv_fold=k,
                                 canon_key=f"K{sid}"))
                expect_rr[u] = 1.0 / (pos + 1)
                u += 1
            sid += 1
    X = np.concatenate(rows_X); y = np.concatenate(rows_y); ug = np.concatenate(ug)
    meta = pd.DataFrame(meta).set_index("ug")
    return X, y, ug, ["score", "lib_max"], meta, expect_rr


def make_fake(record):
    def fit(X, y, g, params, rounds, seeds, names):
        record.append(set(int(x) for x in np.unique(g)))
        return "bag"

    def predict(bag, X, threads):
        return X[:, 0].astype(float)
    return fit, predict


def test_rr_hand_computed_and_ties():
    s = np.array([3.0, 2.0, 1.0, 5.0, 5.0, 1.0])
    y = np.array([0, 1, 0, 1, 0, 0], float)
    rr = Q.rr_groups(s, y, np.array([0, 3]), np.array([3, 6]))
    assert rr[0] == pytest.approx(1 / 2)
    assert rr[1] == pytest.approx(1 / 1.5)  # 同点 2 つ → 中央の順位 1.5（TC evalfe と同じ）
    s2 = np.arange(30, 0, -1).astype(float); y2 = np.zeros(30); y2[26] = 1
    assert Q.rr_groups(s2, y2, np.array([0]), np.array([30]))[0] == 0.0  # 27 位 → 0
    assert Q.rr_groups(s2, np.zeros(30), np.array([0]), np.array([30]))[0] == 0.0  # 正解なし → 0


def test_cv_uses_only_out_of_fold_models_and_matches_hand_mrr():
    X, y, ug, names, meta, expect = synth()
    rec = []
    fit, pred = make_fake(rec)
    pq, log, score = Q.run_cv(X, y, ug, names, meta, Q.V4B_PARAMS, 1, (0,), fit=fit, predict=pred)
    assert len(rec) == 3
    for k, train_groups in enumerate(rec):
        assert all(meta.loc[g, "cv_fold"] != k for g in train_groups)  # fold k の照会は学習に入らない
        assert train_groups == set(meta.index[meta.cv_fold != k])
    got = dict(zip(pq.ug, pq.rr))
    assert got == pytest.approx(expect)
    rep = Q.summarize(pq, SPEC)
    assert rep["status"] == "complete" and rep["missing_sets"] == []
    for name in SPEC["required"]:
        col = "fold" if name in SPEC["types"] else "regime"
        m = meta[meta[col] == name]
        assert rep["per_set"][name]["mrr"] == pytest.approx(np.mean([expect[u] for u in m.index]))
        assert rep["per_set"][name]["n_queries"] == len(m)
    for k in range(3):
        assert rep["per_fold"][k]["mrr"] == pytest.approx(np.mean([expect[u] for u in meta.index[meta.cv_fold == k]]))
    # L13: c1 の正解は lib_max 0.995（≥ 0.99）、ほかは 0.3
    assert rep["l13_truth_lib_max"]["c1"]["frac_ge_0_99"] == 1.0
    assert rep["l13_truth_lib_max"]["c2"]["frac_ge_0_99"] == 0.0


def test_cv_rejects_shared_canonical_key_across_folds():
    X, y, ug, names, meta, _ = synth()
    meta = meta.copy()
    meta.loc[meta.sid == 0, "canon_key"] = "SHARED"
    meta.loc[meta.sid == meta.sid.max(), "canon_key"] = "SHARED"
    fit, pred = make_fake([])
    with pytest.raises(AssertionError, match="canonical key"):
        Q.run_cv(X, y, ug, names, meta, Q.V4B_PARAMS, 1, (0,), fit=fit, predict=pred)


def test_missing_set_gives_incomplete_and_no_decision():
    X, y, ug, names, meta, _ = synth(types=("np", "nplib", "plusk"))  # syn が無い
    fit, pred = make_fake([])
    pq, _, _ = Q.run_cv(X, y, ug, names, meta, Q.V4B_PARAMS, 1, (0,), fit=fit, predict=pred)
    rep = Q.summarize(pq, SPEC)
    assert rep["status"] == "incomplete" and rep["missing_sets"] == ["syn"]
    assert rep["per_set"]["syn"]["status"] == "absent" and "syn" in rep["per_set"]["syn"]["reason"]
    res = Q.paired_bootstrap(pq, pq.assign(rr=pq.rr + 0.1), SPEC, reps=200)
    assert res["verdict"]["status"] == "incomplete" and res["verdict"]["decision"] is None


def test_paired_bootstrap_decision():
    X, y, ug, names, meta, _ = synth()
    fit, pred = make_fake([])
    pq, _, _ = Q.run_cv(X, y, ug, names, meta, Q.V4B_PARAMS, 1, (0,), fit=fit, predict=pred)
    up = Q.paired_bootstrap(pq, pq.assign(rr=pq.rr + 0.05), SPEC, reps=200)
    assert up["verdict"] == {"status": "complete", "decision": "adopt", "missing_sets": []}
    assert all(v["lo"] == pytest.approx(0.05) for v in up["per_set"].values())
    same = Q.paired_bootstrap(pq, pq, SPEC, reps=200)
    assert same["verdict"]["decision"] == "reject"  # 下限 > 0 の集合が無い
    down = Q.paired_bootstrap(pq, pq.assign(rr=pq.rr - 0.05), SPEC, reps=200)
    assert down["verdict"]["decision"] == "reject"
    with pytest.raises(AssertionError):
        Q.paired_bootstrap(pq, pq.iloc[1:], SPEC, reps=10)


def test_hparams_match_v4b_json(tmp_path):
    params, rounds, seeds = Q.load_v4b_hparams()
    assert params == Q.V4B_PARAMS and rounds == 500 and seeds == (0, 1, 2, 3)
    assert params["label_gain"] == [0, 1] and params["lambdarank_truncation_level"] == 30 and params["learning_rate"] == 0.03
    j = json.load(open(Q.V4B_JSON))
    j["params"]["num_leaves"] = 31
    p = tmp_path / "v4b.json"
    json.dump(j, open(p, "w"))
    with pytest.raises(AssertionError):
        Q.load_v4b_hparams(p)  # sha256 が違う
    with pytest.raises(AssertionError, match="params differ"):
        Q.load_v4b_hparams(p, expect_sha256="")


def test_real_lightgbm_path_runs_on_synth():
    pytest.importorskip("lightgbm")
    X, y, ug, names, meta, _ = synth(n_struct_per_fold=6, n_cand=8)
    rng = np.random.default_rng(0)
    X = np.c_[X, rng.random(len(y)).astype(np.float32)]
    names = names + ["noise"]
    params = dict(Q.V4B_PARAMS, num_threads=1, min_data_in_leaf=2)
    pq, log, score = Q.run_cv(X, y, ug, names, meta, params, 5, (0, 1))
    assert len(log) == 3 and np.isfinite(score).all() and len(pq) == len(meta)
    assert ((pq.rr >= 0) & (pq.rr <= 1)).all()


def test_load_rows_roundtrip(tmp_path):
    X, y, ug, names, meta, _ = synth()
    m = meta.reset_index().rename(columns={"ug": "gid"})
    m["shard"] = 0
    np.savez(tmp_path / "rows_0_p000.npz", X=X, y=y.astype(np.int8), g=ug.astype(np.int32), features=np.array(names))
    m.drop(columns=["cv_fold", "canon_key"]).to_parquet(tmp_path / "rows_0_p000_meta.parquet")
    X2, y2, ug2, n2, meta2 = Q.load_rows([tmp_path])
    assert np.array_equal(X2, X) and np.array_equal(y2, y) and np.array_equal(ug2, ug) and n2 == names
    assert list(meta2.index) == list(meta.index)


def test_family_columns_only_and_multishard(tmp_path):
    X, y, ug, names, meta, _ = synth()
    for shard in (0, 1):
        sel = meta.index.values % 2 == shard
        gids = meta.index.values[sel]
        rows = np.isin(ug, gids)
        m = meta[sel].reset_index().rename(columns={"ug": "gid"})
        m["shard"] = shard
        np.savez(tmp_path / f"rows_{shard}_p000.npz", X=X[rows], y=y[rows].astype(np.int8), g=ug[rows].astype(np.int32),
                 features=np.array(names))
        m.drop(columns=["cv_fold", "canon_key"]).to_parquet(tmp_path / f"rows_{shard}_p000_meta.parquet")
    fam = tmp_path / "fams" / "famx"
    fam.mkdir(parents=True)
    gu, st, en = Q.group_bounds(ug)
    ugs = [(gid % 2) * 10_000_000 + gid for gid in gu]
    F = np.concatenate([np.c_[np.full(b - a, u, np.float32), np.full(b - a, -u, np.float32), np.arange(b - a, dtype=np.float32)]
                        for u, a, b in zip(ugs, st, en)])
    np.savez(fam / "part0.npz", names=np.array(["a", "b", "c"]), n=en - st, ug=np.array(ugs), F=F)
    X2, y2, ug2, n2, meta2 = Q.load_rows([tmp_path], tmp_path / "fams", ["famx"], only=["famx:c", "a"])
    assert n2 == names + ["famx__a", "famx__c"]
    assert sorted(ug2.tolist()) == ug2.tolist()
    assert set(np.unique(ug2)) == set(ugs)
    for u in np.unique(ug2):
        r = ug2 == u
        assert (X2[r, 2] == u).all()  # 族の列 a は自分の群の値
        assert np.array_equal(X2[r, 3], np.arange(r.sum()))
    assert list(meta2.index) == sorted(ugs)
