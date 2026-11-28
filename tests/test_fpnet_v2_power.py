"""#315: FPNet 版 2 の検出力の計算（scripts/research/fpnet_v2_power.py）と、必要な集合の固定ファイル。"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/research"))
import fpnet_v2_power as P  # noqa: E402

SD = {"c1": 0.15, "c2": 0.09, "c3": 0.24}


def _per(n_each=100):
    """型ごとに n_each 構造、syn は c1 なし（1 ライブラリ）。各構造 c1 2・c2 2・c3 1 照会。"""
    per, sid = [], 0
    for t in P.TYPES:
        for _ in range(n_each):
            per.append([sid, t, 0 if t == "syn" else 2, 2, 1])
            sid += 1
    return per


def test_rho1_se_matches_hand_formula():
    per = _per(100)
    W = P.weights_rho1(per, SD)
    se = np.sqrt((W ** 2).sum(1))
    # 組 c3: 400 構造 × 1 照会、sd 0.24 → se = 0.24 / √400
    assert math.isclose(se[P.SETS.index("c3")], 0.24 / 20, rel_tol=1e-12)
    # 型 np: 構造ごとの重み = (2·0.15 + 2·0.09 + 0.24) / 5、100 構造 → se = その値 / √100
    w = (2 * 0.15 + 2 * 0.09 + 0.24) / 5
    assert math.isclose(se[P.SETS.index("np")], w / 10, rel_tol=1e-12)


def test_rho0_single_cell_se():
    per = _per(100)
    W = P.weights_rho0(per, SD)
    se = np.sqrt((W ** 2).sum(1))
    assert math.isclose(se[P.SETS.index("c3")], 0.24 / 20, rel_tol=1e-12)   # 400 照会
    assert math.isclose(se[P.SETS.index("c1")], 0.15 / math.sqrt(600), rel_tol=1e-12)  # syn 以外 3 型 × 100 × 2


def test_power_extremes():
    per = _per(2000)
    W = P.weights_rho1(per, SD)
    assert P.power(W, 0.05, n_mc=2000)["p_adopt_mc"] == 1.0
    # δ = −0.05 なら下限 ≥ −0.02 を満たせない
    assert P.power(W, -0.05, n_mc=2000)["p_adopt_mc"] == 0.0


def test_sd_from_judge():
    j = {"sets": [{"set": "a", "lo": -0.01, "hi": 0.03, "n": 400}]}
    assert math.isclose(P.sd_from_judge(j)["a"], 0.04 / (2 * P.Z) * 20, rel_tol=1e-12)


def test_required_sets_file_matches_script():
    d = json.loads((ROOT / "docs/research/fpnet-v2-required-sets.json").read_text())
    assert d["required_sets"] == list(P.SETS)
    assert d["types"]["values"] == list(P.TYPES)
    assert list(d["answer_source_x_reference"]["values"]) == list(P.REGIMES)
    assert d["rule"]["gate_lower_bound_all"] == P.GATE
