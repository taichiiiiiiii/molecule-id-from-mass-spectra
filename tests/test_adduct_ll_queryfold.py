import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/research"))
import adduct_ll_queryfold as aq  # noqa: E402


def _rows():
    # 構造 A: 5 行（多量体 1 行は語彙の外）、B: 2 行、C: 1 行（語彙の外だけ）、N: np-examples の 3 行
    return pd.DataFrame({
        "row": [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12],
        "lib": ["enveda-180"] * 8 + ["enveda-np-examples"] * 3,
        "inchikey14": ["A", "A", "A", "A", "A", "B", "B", "C", "N", "N", "N"],
        "smiles": ["CCO"] * 5 + ["CC(=O)O"] * 2 + ["c1ccccc1"] + ["OC1CCCCC1"] * 3,
        "adduct": ["[M+H]+", "[M-H]-", "[2M+Na]+", "[M+H]+", "[M+Na]+", "[M+H]+", "[M+CH2O2-H]-",
                   "[2M+H]+", "[M+H]+", "[M-H]-", "[M+H]+"],
    })


def test_constants_pinned():
    assert aq.LABELS == ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")
    assert aq.HOLD_FOLDS == ("np", "nplib", "syn", "plusk", "twin")
    assert aq.TYPES == ("np", "nplib", "syn", "plusk")
    assert aq.V3_SETS == ("v3_c1", "v3_c2", "enveda_v1", "v3_c2n")
    assert aq.SPLIT_SHA.startswith("d05a2f9f") and aq.SPLIT_SHA.endswith("649656")
    assert aq.LGB_PARAMS == {"objective": "binary", "seed": 0, "verbose": -1, "num_threads": 6}
    assert aq.NUM_ROUNDS == 100 and aq.B_BOOT == 2000 and (aq.MORGAN_RADIUS, aq.MORGAN_BITS) == (2, 1024)
    assert aq.EVAL_LIBS == ("enveda-180", "enveda-np-examples") and aq.LIB == "enveda-180"


def test_visible_vocab_matches_saved_counts():
    d = json.loads((ROOT / "docs/research/adduct-set-counts.json").read_text())
    assert tuple(d["visible_vocab"]) == aq.VISIBLE_VOCAB


def test_labels_from_rows():
    L = aq.labels_from_rows(_rows())
    assert list(L.index) == ["A", "B", "C", "N"]
    assert L.loc["A"].tolist() == [1, 1, 0, 1]
    assert L.loc["B"].tolist() == [1, 0, 1, 0]
    assert L.loc["C"].tolist() == [0, 0, 0, 0]
    assert L.loc["N"].tolist() == [1, 1, 0, 0]


def test_thin_rows_deterministic_and_half():
    r = _rows()
    t1, t2 = aq.thin_rows(r), aq.thin_rows(r.sample(frac=1.0, random_state=3))
    pd.testing.assert_frame_equal(t1, t2)           # 入力の行の順に依らない（(inchikey14, row) で並べる）
    n = t1.groupby("inchikey14").size().to_dict()
    # A は語彙の内 4 行 → 2、B は 2 → 1、C は語彙の内 0 行で消える、N は 3 → 2
    assert n == {"A": 2, "B": 1, "N": 2}
    assert t1.adduct.isin(list(aq.VISIBLE_VOCAB)).all()
    big = pd.DataFrame({"row": range(1000), "lib": "enveda-180", "inchikey14": [f"K{i // 7}" for i in range(1000)],
                        "smiles": "C", "adduct": "[M+H]+"})
    a, b = aq.thin_rows(big), aq.thin_rows(big)
    pd.testing.assert_frame_equal(a, b)
    g = big.groupby("inchikey14").size()
    assert (a.groupby("inchikey14").size() == np.ceil(g / 2).astype(int)).all()


def _st():
    # q1・q2 が照会 fold。t1 は q1 と同じ key（別名）、t2 は v3 の鍵に rawkey が当たる、t3 は v3 の鍵に key が当たる
    return pd.DataFrame({
        "sid": range(7),
        "inchikey14": ["q1", "q2", "t1", "t2", "t3", "t4", "t5"],
        "key": ["K1", "K2", "K1", "K4", "V3B", "K6", "K7"],
        "rawkey": ["q1", "q2", "t1", "V3A", "t3", "t4", "t5"],
        "fold": ["np", "twin", "train", "train", "train", "train", "train"],
    })


def test_exclusion_counts():
    st = _st()
    ex, c = aq.exclusion(st, {"V3A", "V3B"})
    assert ex.tolist() == [True, True, True, True, True, False, False]
    assert c["structures_query_folds"] == 2
    assert c["hit_raw_inchikey14"] == 2 and c["hit_scorer_key"] == 4      # q1(K1)・q2(K2)・t1(K1)・t3(V3B) は key で当たる
    assert c["hit_scorer_key_not_raw"] == 2 and c["hit_rawkey_only"] == 1    # t1・t3 / t2
    assert c["alias_added"] == 0 and c["excluded"] == 5 and c["excluded_outside_query_folds"] == 3


def test_exclusion_alias_expansion():
    st = _st()
    st.loc[5, "key"] = "V3B"          # t4 は t3 と同じ key: key で直接当たる
    st.loc[6, "key"] = "K4"           # t5 は t2 と同じ key（t2 は rawkey で当たる）: 別名として外す
    ex, c = aq.exclusion(st, {"V3A", "V3B"})
    assert ex.all() and c["alias_added"] == 1


def test_build_sets_no_leak_and_types():
    st = _st()
    tr_idx = pd.Index(["q1", "t1", "t2", "t4", "t5"])
    ev_idx = pd.Index(["q1", "q2", "t5"])
    s = aq.build_sets(tr_idx, ev_idx, st, {"V3A", "V3B"})
    assert list(s["train"]) == ["t4", "t5"]
    assert s["eval"].to_dict() == {"q1": "np"}                # twin は評価しない、t5 は照会 fold ではない
    assert s["counts"]["leak_check"] == {"raw": 0, "key": 0, "rawkey": 0, "eval_in_train": 0}
    assert s["counts"]["enveda_excluded"] == 3


def test_auc_and_bootstrap():
    y = np.array([0, 0, 1, 1])
    assert aq.auc(y, np.array([0.1, 0.4, 0.35, 0.8])) == 0.75
    assert aq.auc(y, np.array([1, 1, 1, 1])) == 0.5
    assert math.isnan(aq.auc(np.array([1, 1]), np.array([0.1, 0.2])))
    rng = np.random.default_rng(1)
    yy = rng.integers(0, 2, 200)
    ss = yy + rng.normal(0, 1, 200)
    c1, c2 = aq.boot_ci(yy, ss, B=200), aq.boot_ci(yy, ss, B=200)
    assert c1 == c2 and c1["lo"] < aq.auc(yy, ss) < c1["hi"]


def test_hanley_mcneil():
    # 陽性 95・陰性 155（割合 0.38、250 分子）、AUC 0.8 で約 ±0.06
    assert aq.hanley_mcneil_halfwidth(0.8, 95, 155) == pytest.approx(0.0596, abs=0.002)
    assert aq.hanley_mcneil_halfwidth(0.8, 0, 10) is None


def test_decide_rule():
    t = [dict(view="test_like", type="np", label="[M+H]+", ci_lo=0.49),
         dict(view="full", type="np", label="[M-H]-", ci_lo=0.9),
         dict(view="test_like", type="syn", label="[M-H]-", ci_lo=0.9)]
    assert aq.decide(t)["verdict"] == "do_not_add"
    t.append(dict(view="test_like", type="np", label="[M+Na]+", ci_lo=0.51))
    d = aq.decide(t)
    assert d["verdict"] == "draft_ranker_feature_prereg" and d["labels_passing"] == ["[M+Na]+"]


def test_featurize_shapes_and_nan():
    X, ok = aq.featurize(["CCO", "not_a_smiles", "c1ccccc1O"], workers=1)
    assert X.shape == (3, len(aq.feature_names())) and len(aq.feature_names()) > aq.MORGAN_BITS
    assert X.dtype == np.float32 and ok.tolist() == [True, False, True]
    assert np.isnan(X[1]).all() and np.isfinite(X[0, :aq.MORGAN_BITS]).all()


def test_read_enveda_rows_filters_libs(tmp_path):
    d = pd.DataFrame({"ingest_lib": ["gnps", "enveda-180", "enveda-np-examples", "enveda-180"],
                      "inchikey14": ["X", "A", "N", "B"], "normalized_smiles": ["C", "CC", "CCC", "CCCC"],
                      "adduct": ["[M+H]+", None, "[M-H]-", "[M+Na]+"]})
    p = tmp_path / "t.parquet"
    d.to_parquet(p, row_group_size=2)
    r = aq.read_enveda_rows(p, batch=2)
    assert r.row.tolist() == [1, 2, 3] and r.lib.tolist() == ["enveda-180", "enveda-np-examples", "enveda-180"]
    assert r.adduct.tolist() == ["", "[M-H]-", "[M+Na]+"] and r.smiles.tolist() == ["CC", "CCC", "CCCC"]
