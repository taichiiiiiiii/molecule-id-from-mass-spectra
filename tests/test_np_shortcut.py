"""#310 F2-0 np_score の近道の点検の単体テスト（合成の分子だけ。実データの表は読まない）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/research"))
sys.path.insert(0, str(ROOT / "scripts/features"))

import np_shortcut as NS  # noqa: E402
import relativize as RZ  # noqa: E402


def synth(seed: int = 0):
    """分子 4 個: m0 普通、m1 正解が has_np = 0、m2 偽物がすべて has_np = 0、m3 正解なし。"""
    rng = np.random.default_rng(seed)
    rows, y = [], []
    spec = {
        "m0": dict(n=6, pos=[0, 3], has0=[4]),
        "m1": dict(n=5, pos=[1], has0=[1, 2]),
        "m2": dict(n=4, pos=[0], has0=[1, 2, 3]),
        "m3": dict(n=4, pos=[], has0=[]),
    }
    for mid, s in spec.items():
        for i in range(s["n"]):
            has = 0 if i in s["has0"] else 1
            rows.append(dict(set="b8_f1_a", type="a", molecule_id=mid, query_fold=1, cand_key=f"{mid}k{i}",
                             cand_smiles="C", np_score=float(rng.normal()) if has else 0.0, has_np=has,
                             fz=float(rng.normal())))
            y.append(1 if i in s["pos"] else 0)
    df = pd.DataFrame(rows)
    df = RZ.add_relative(df, ["set", "molecule_id"], ["np_score"])
    return df, np.array(y)


def test_recompute_reproduces_table():
    df, _ = synth()
    re = NS.recompute_relative(df)
    for c in NS.REL:
        assert np.allclose(re[c], df[c], atol=1e-12, rtol=0)


def test_replace_only_truth_rows_with_decoy_q90():
    df, y = synth()
    cf, cnt = NS.replace_truth_np(df, y)
    v0, v1 = df["np_score"].to_numpy(), cf["np_score"].to_numpy()
    # m0: 正解 2 行が has_np = 1 の偽物（行 1, 2, 5）の 90% 点に
    m0 = (df.molecule_id == "m0").to_numpy()
    neg = m0 & (y == 0) & (df.has_np.to_numpy() == 1)
    q = np.quantile(v0[neg], 0.9)
    assert np.all(v1[m0 & (y == 1)] == q)
    # 偽物の行の np_score は変わらない。正解でない行は変わらない
    assert np.array_equal(v0[y == 0], v1[y == 0])
    # m1（正解は has_np = 0）・m2（has_np = 1 の偽物なし）・m3（正解なし）は分子ごと変わらない
    for mid in ("m1", "m2", "m3"):
        m = (df.molecule_id == mid).to_numpy()
        for c in ("np_score",) + NS.REL:
            assert np.array_equal(df[c].to_numpy()[m], cf[c].to_numpy()[m]), (mid, c)
    # has_np とほかの列は変わらない
    for c in ("has_np", "fz", "cand_key", "type", "query_fold"):
        assert df[c].equals(cf[c])
    c = cnt["a"]
    assert c["n_truth_rows"] == 4 and c["n_truth_rows_replaced"] == 2
    assert c["n_truth_rows_has_np0"] == 1 and c["n_molecules_without_np_decoy"] == 1
    assert c["n_molecules_with_truth"] == 3
    assert c["n_rows_up"] + c["n_rows_down"] + c["n_rows_equal"] == 2


def test_relative_recomputed_in_changed_molecule():
    df, y = synth()
    cf, _ = NS.replace_truth_np(df, y)
    m0 = (df.molecule_id == "m0").to_numpy()
    r = RZ.relativize(cf["np_score"].to_numpy()[m0])
    for s in RZ.SUFFIXES:
        assert np.allclose(cf[f"np_score_{s}"].to_numpy()[m0], r[s], atol=1e-12, rtol=0)
    # 群の全部の行（has_np = 0 の 0 を含む）から作るので、偽物の行の相対の列も変わる
    assert not np.allclose(cf["np_score_dmean"].to_numpy()[m0], df["np_score_dmean"].to_numpy()[m0])


def test_distribution_uses_has_np1_only():
    df, y = synth()
    d = NS.distribution(df, y)["a"]
    v, has = df.np_score.to_numpy(), df.has_np.to_numpy() == 1
    assert d["truth"]["n_rows_has_np1"] == int(((y == 1) & has).sum())
    assert d["truth"]["n_rows_has_np0"] == 1
    assert d["decoy"]["median"] == pytest.approx(float(np.median(v[(y == 0) & has])))
    assert d["decoy_q90_per_molecule"]["n_molecules"] == 3   # m0, m1, m3（m2 は has_np = 1 の偽物なし）


def _b(drops):
    return {t: {"all": {"top1": {"delta_mean": drops.get(t, 0.0)}}} for t in NS.TYPES}


def _c(deltas):
    return {t: {"delta": deltas.get(t, 0.0)} for t in NS.TYPES}


def test_decide_rules():
    assert NS.decide(_b({}), _c({}))["action"] == "keep"
    # 型 b の落ちは読み方に使わない
    assert NS.decide(_b({"b": -0.2}), _c({}))["action"] == "keep"
    assert NS.decide(_b({"a": -0.05}), _c({"b": -0.02}))["action"] == "drop"
    assert NS.decide(_b({"e": -0.06}), _c({"c": -0.0201}))["action"] == "keep_record_risk"
    assert NS.decide(_b({"a": -0.0499}), _c({"c": -0.5}))["action"] == "keep"
    assert NS.decide(_b({}), _c({"b": -0.01}))["type_b_ablation_negative"] is True


def test_summarize_b_top1_and_mrr():
    mol_type = {(f"s{t}", str(i)): t for t in NS.TYPES for i in range(4)}
    rr0 = {m: 1.0 for m in mol_type}
    rr1 = dict(rr0)
    rr1[("sa", "0")] = 0.5      # 型 a: 1 分子が 1 位から 2 位へ
    per_seed = [dict(rr0=rr0, rr1=rr1)] * 3
    r = NS.summarize_b(per_seed, mol_type, set(mol_type))
    assert r["a"]["all"]["top1"]["delta_mean"] == pytest.approx(-0.25)
    assert r["a"]["all"]["mrr"]["delta_mean"] == pytest.approx(-0.125)
    assert r["a"]["all"]["n_top1_lost_by_seed"] == [1, 1, 1]
    assert r["c"]["all"]["top1"]["delta_mean"] == 0.0
