import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/research"))
import adduct_set_counts as asc  # noqa: E402


def _df():
    return pd.DataFrame({
        "molecule_id": ["a", "a", "a", "b", "c", "c", "c", "c"],
        "adduct": ["[M+H]+", "[M+H]+", "[M-H]-", "[M+H]+", "[M+H]+", "[2M+Na]+", "[M+CH2O2-H]-", "[M+Na]+"],
        "instrument_type": ["timsTOF"] * 7 + ["Orbitrap"],
    })


def test_summarize_counts():
    s = asc.summarize(_df())
    assert s["n_molecules"] == 3 and s["n_spectra"] == 8
    assert s["n_adduct_types"] == {"1": 1, "2": 1, "3+": 1}
    assert s["ge2_frac"] == round(2 / 3, 4)
    assert dict(map(tuple, s["top_sets"]))["[M+H]+ [M-H]-"] == 1
    pats = dict(map(tuple, s["obs_patterns"]))
    assert pats == {"1100": 1, "1000": 1, "1011": 1}
    assert s["polarity"] == {"+": 1, "+-": 2}
    assert s["has_multimer_frac"] == round(1 / 3, 4)
    assert s["all_timstof_frac"] == round(2 / 3, 4)
    assert s["spectra_timstof_frac"] == round(7 / 8, 4)


def test_obs_pattern_order_and_polarity():
    assert asc.OBS == ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")
    assert asc.obs_pattern({"[M-H]-", "[2M-H]-"}) == "0100"
    assert asc.polarity("[M+NH4]+") == "+" and asc.polarity("[M+Cl]-") == "-" and asc.polarity("x") == "?"


def test_same_formula_pairs():
    frm = {"k1": "C6H6", "k2": "C6H6", "k3": "C6H6", "k4": "C2H6O"}
    pat = {"k1": "1000", "k2": "1000", "k3": "1100", "k4": "1000"}
    r = asc.same_formula_pairs(frm, pat)
    assert r["formula_groups_ge2"] == 1 and r["formula_groups_with_ge2_patterns"] == 1
    assert r["pairs"] == 3 and r["pairs_diff_pattern"] == 2 and r["pairs_diff_frac"] == round(2 / 3, 4)


def test_main_end_to_end(tmp_path):
    hd = tmp_path / "holdouts"
    for h in asc.HOLDOUTS:
        (hd / h).mkdir(parents=True)
        d = pd.concat([_df(), pd.DataFrame({"molecule_id": ["z"], "adduct": ["[2M+Na]+"],
                                            "instrument_type": ["timsTOF"]})], ignore_index=True)
        d.to_parquet(hd / h / "test.parquet")
    vis = _df().iloc[:4]
    vis.to_parquet(tmp_path / "test.parquet")
    out = tmp_path / "o.json"
    asc.main(["--holdout-dir", str(hd), "--test", str(tmp_path / "test.parquet"), "--out", str(out)])
    d = json.loads(out.read_text())
    assert set(d["sets"]) == set(asc.HOLDOUTS) | {"visible_test"}
    assert d["visible_vocab"] == ["[M+H]+", "[M-H]-"]
    v = d["sets_visible_vocab"]["v3_c1"]
    # c は [M+H]+ だけが残り、a は 2 種、b は 1 種。z は語彙の外の [2M+Na]+ しか無いので消えて数えられる
    assert d["sets"]["v3_c1"]["n_molecules"] == 4
    assert v["n_molecules"] == 3 and v["n_adduct_types"] == {"1": 2, "2": 1, "3+": 0}
    assert v["molecules_dropped_no_vocab_spectra"] == 1


def test_tc_queries_rule():
    import numpy as np
    al = ["[M+H]+", "[M-H]-", "[2M+Na]+", "<unk>"]
    # sid 0: enveda-np-examples(9) と gnps(3) → lib 9 が先頭。sid 1: enveda-180(0) だけ。sid 2: 未知の付加イオンだけ。
    # sid 3: 照会 fold ではない。sid 4: プールに無い
    sm = pd.DataFrame({
        "sid": [0, 0, 0, 1, 1, 2, 3, 4],
        "lib": [9, 9, 3, 0, 0, 3, 0, 0],
        "adduct_ix": [0, 1, 2, 0, 0, 3, 0, 0],
        "ce_mean": [10.0, 20.0, np.nan, 10.0, 10.0, 5.0, 1.0, 1.0],
    })
    fold_of = {0: "np", 1: "syn", 2: "nplib", 3: "train", 4: "plusk"}
    in_pool = {0: True, 1: True, 2: True, 3: True, 4: False}
    qs = asc.tc_queries(sm, fold_of, in_pool, al, seed=0)
    by = {(q[0], q[2], q[3]) for q in qs}
    # sid 0: c1・c2 は 2 ライブラリずつ、c3 は lib 9 だけ。sid 1: ライブラリ 1 つなので c1 無し。sid 2: 未知で全部捨てる
    assert by == {(0, "c1", 9), (0, "c1", 3), (0, "c2", 9), (0, "c2", 3), (0, "c3", 9), (1, "c2", 0), (1, "c3", 0)}
    assert qs == asc.tc_queries(sm, fold_of, in_pool, al, seed=0)      # 決定的
    s = asc.summarize_queries(qs)
    assert s["all"]["n_queries"] == 7 and s["enveda_lib"]["n_queries"] == 5 and s["other_lib"]["n_queries"] == 2
    assert s["np|enveda_lib"]["by_qlib"] == {"enveda-np-examples": 3}
    assert s["np"]["by_qlib"] == {"gnps": 2, "enveda-np-examples": 3}


def test_tc_pick_prefers_distinct_keys():
    import numpy as np
    idx = np.arange(6)
    aix = np.array([0, 0, 0, 1, 1, 2])
    ce = np.array([10.0] * 6)
    q = asc._tc_pick(np.random.default_rng(0), idx, aix, ce, 3)
    assert sorted(aix[q].tolist()) == [0, 1, 2]
