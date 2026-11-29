"""scripts/ranker/error_analysis.py の単体テスト（#257）: 20 件の抜き出しが決まった順で再現する。"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ranker"))
import error_analysis as EA  # noqa: E402


def _per(seed=0, n=12):
    rng = np.random.default_rng(seed)
    rows = []
    for t in EA.TYPES:
        for i in range(n):
            rows.append(dict(set=f"s_{t}", molecule_id=f"m{t}_{i:03d}", type=t,
                             rank_exp=float(rng.integers(1, 6)),
                             rank_ctrl=float(rng.integers(1, 6)) if t in "abd" else np.inf,
                             rank_q=float(rng.integers(1, 6)) if t in "ce" else np.inf,
                             top_row=i, truth_row=i))
    return pd.DataFrame(rows)


def test_selection_is_deterministic_and_sha1_ordered():
    per = _per()
    sel = EA.select_cases(per)
    # 入力の行の順を変えても同じ件が同じ順で出る
    for s in range(5):
        shuf = per.sample(frac=1.0, random_state=s).reset_index(drop=True)
        sel2 = EA.select_cases(shuf)
        assert sel2["molecule_id"].tolist() == sel["molecule_id"].tolist()
    # 期待: 型ごとに、基準（a・b・d は ctrl、c・e は q）より下がった分子を sha1 昇順で先頭 4 件
    exp = []
    for t in EA.TYPES:
        g = per[per.type == t]
        base = g["rank_ctrl"] if t in "abd" else g["rank_q"]
        down = g[g["rank_exp"] > base]
        ids = sorted(down["molecule_id"], key=lambda m: hashlib.sha1(m.encode()).hexdigest())[:4]
        exp += ids
    assert sel["molecule_id"].tolist() == exp
    assert len(sel) <= 20 and all((sel.groupby("type").size() <= 4).values)
    # 3 つの数の合計 = 型の分子数（両方 ∞ は「変わらない」）
    c = EA.count_by_type(per, "ctrl")
    assert all(v["down"] + v["up"] + v["same"] == v["n"] == 12 for v in c.values())
    assert c["c"]["up"] == 12 and c["e"]["up"] == 12   # 対照に居ない正解が候補にあれば「上がった」


def test_truth_ranks_dedup_and_missing():
    df = pd.DataFrame(dict(
        set="s", molecule_id=["m1"] * 4 + ["m2"] * 2, type="a", row=range(6),
        score=[0.9, 0.8, 0.7, 0.1, 0.5, 0.4], cand_key=["K1", "K1", "K2", "K3", "A", "B"],
        label=[0, 0, 1, 0, 0, 0], ctrl_rank=[1, 61, 2, 3, 1, 2], q_rank=[61, 1, 61, 61, 61, 61]))
    per = EA.truth_ranks(df).set_index("molecule_id")
    assert per.loc["m1", "rank_exp"] == 2.0 and per.loc["m1", "rank_ctrl"] == 2.0 and per.loc["m1", "top_row"] == 0
    assert np.isinf(per.loc["m2", "rank_exp"]) and np.isinf(per.loc["m2", "rank_ctrl"])
    assert list(EA.classify([3, 1, np.inf], [2, 2, np.inf])) == ["down", "up", "same"]


# ---- #324: 2 実験の rr の比べ ----
def _per_rr(seed=0, n=12):
    rng = np.random.default_rng(seed)
    rows = []
    vals = [0.0, 0.2, 0.5, 1.0]
    for t in EA.TYPES:
        for i in range(n):
            rows.append(dict(set=f"s_{t}", molecule_id=f"m{t}_{i:03d}", type=t,
                             rr_new=float(rng.choice(vals)), rr_base=float(rng.choice(vals))))
    return pd.DataFrame(rows)


def test_select_cases_rr_sha256_order_and_type_order():
    per = _per_rr()
    sel = EA.select_cases_rr(per)
    for s in range(5):
        assert EA.select_cases_rr(per.sample(frac=1.0, random_state=s))["molecule_id"].tolist() == \
            sel["molecule_id"].tolist()
    exp = []
    for t in EA.TYPES:
        g = per[per.type == t]
        down = g[g.rr_new < g.rr_base]["molecule_id"]
        exp += sorted(down, key=lambda m: hashlib.sha256(m.encode()).hexdigest())[:4]
    assert sel["molecule_id"].tolist() == exp
    assert list(dict.fromkeys(sel["type"])) == [t for t in EA.TYPES if t in set(sel["type"])]
    # 足りない型は他から補わない
    per2 = per.copy()
    per2.loc[per2.type == "a", "rr_new"] = 1.0
    per2.loc[per2.type == "a", "rr_base"] = 0.0
    assert (EA.select_cases_rr(per2)["type"] == "a").sum() == 0
    dup = pd.concat([per, per.iloc[:1]])
    try:
        EA.select_cases_rr(dup)
        raise AssertionError("重複を拒まない")
    except ValueError:
        pass
    assert list(EA.classify_rr([0.5, 1.0, 0.0], [1.0, 0.5, 0.0])) == ["down", "up", "same"]


def test_sign_and_state():
    assert EA.sign_of(0.5, 0.2) == "+" and EA.sign_of(0.1, 0.2) == "-" and EA.sign_of(0.2, 0.2) == "0"
    assert EA.sign_of(np.nan, 0.2) == "na" and EA.sign_of(0.2, np.nan) == "na"
    assert EA.top1_state(False, False, None, None) == "truth_absent"
    assert EA.top1_state(True, True, None, None) == "top1_is_truth"
    assert EA.top1_state(True, False, "C6H6", "C6H6") == "same_formula"
    assert EA.top1_state(True, False, "C6H6", "C7H8") == "diff_formula"
    assert EA.top1_state(True, False, None, "C7H8") == "formula_na"


def test_shape_rows_and_counts():
    # 表: 行 0〜5。分子 m1: top = 行 0（偽物、層）、正解 = 行 1（プール）。m2: top = 正解（行 2）。m3: 正解なし（行 3）
    tab = pd.DataFrame(dict(
        is_tier=[1, 0, 0, 1, 0, 0], cand_smiles=["X", "Y", "Z", "W", "V", "U"],
        gl_cos_mean=[0.9, 0.5, 0.1, np.nan, 0.0, 0.0], gl_ent_mean=[np.nan, 0.5, 0.1, 0.1, 0.0, 0.0],
        nbr_ms_mean=[0.1, 0.4, 0.1, 0.1, 0.0, 0.0], nbr_tani_mean=[0.3, 0.3, 0.1, 0.1, 0.0, 0.0]))
    per = pd.DataFrame(dict(molecule_id=["m1", "m2", "m3", "m4"], rank_exp=[2.0, 1.0, np.inf, 3.0],
                            top_row=[0, 2, 3, 4], truth_row=[1, 2, -1, 5]))
    fm = {"X": "C6H6", "Y": "C6H6", "Z": "C1", "W": "C2", "V": None, "U": "C3"}
    sh = EA.shape_rows(per, tab, formula_fn=fm.get)
    assert sh["state"].tolist() == ["same_formula", "top1_is_truth", "truth_absent", "formula_na"]
    assert sh["src_top"].tolist() == ["Q", "L", "Q", "L"]
    assert sh["src_truth"].tolist()[:2] == ["L", "L"] and sh["src_truth"].isna().tolist() == [False, False, True, False]
    r = sh.iloc[0]
    assert (r.sign_gl_cos_mean, r.sign_gl_ent_mean, r.sign_nbr_ms_mean, r.sign_nbr_tani_mean) == ("+", "na", "-", "0")
    assert pd.isna(sh.iloc[1]["sign_gl_cos_mean"]) and pd.isna(sh.iloc[2]["sign_gl_cos_mean"])
    c = EA.count_shapes(sh)
    assert c["n"] == 4 and c["n_top1_wrong"] == 2
    assert c["top1_state"] == dict(truth_absent=1, top1_is_truth=1, same_formula=1, diff_formula=0, formula_na=1)
    assert c["src_top"] == dict(L=2, Q=2) and c["src_truth"] == dict(L=3, Q=0, absent=1)
    assert c["sign_top_minus_truth"]["gl_cos_mean"] == {"+": 1, "-": 0, "0": 1, "na": 0}
    assert c["sign_top_minus_truth"]["gl_ent_mean"] == {"+": 0, "-": 0, "0": 1, "na": 1}
