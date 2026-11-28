#!/usr/bin/env python3
"""FPNet 版 2 の判定規則の検出力（Issue #315 (g)、教訓 L4）。採点はしない。

規則（オーナー 11/26、#228・#177、実装 #249 judge_holdout.py。ここでは変えない）:
  必要な集合すべてで (版 2 − 版 1a) の 95% 区間の下限 ≥ −0.02、かつ 1 つ以上で下限 > 0 → 採用（診断提出へ）。
必要な集合（結果の前に固定、docs/research/fpnet-v2-prereg.md (g)、docs/research/fpnet-v2-required-sets.json）:
  型 4 = np, nplib, syn, plusk（TC simulate_v1ctx.py の --folds 既定。twin は照会に入らない）
  組 3 = c1（プールにあり参照あり）, c2（プールにあり参照なし、enveda_v1 型）, c3（外部の候補だけ）
前提（この 1 つだけ）: 真の効果が 7 集合すべてで一様に δ（主 +0.02）。
計算の形:
  - 区間は正規近似 L = 平均の差 − 1.96·se（bootstrap の代わり）。集合の値 = 照会ごとの rr の平均
  - 1 照会あたりの Δrr の sd は組ごとに dev の版 A（judge_dryrun_dev_1128/judge.json）の 95% 区間の幅から逆算:
    sd = (hi − lo)/(2·1.96)·√n。c1 ← dev 型 a（≒C1）、c2 ← dev 型 d（プールにあり参照なし）、c3 ← dev 型 c と e の
    大きい方（正解が外部の層だけ）。版 1a と版 2 の差ではない（その差はまだ無い）ので代わりの値
  - 構造の中の照会の相関 ρ は未知なので両端を出す:
      ρ 1（主、保守側）: 1 つの構造の照会はすべて同じ z_s で動く（Δ_{s,r} = δ + sd_r·z_s、z_s ~ N(0,1) 独立）。
        型と組は同じ構造を共有するので、どの集合の推定も同じ z から作る（集合の間の独立を仮定しない）
      ρ 0: 照会ごとに独立。（型 × 組）のセルは照会を分けるので独立に引き、集合はセルの重み付き平均
  - モンテカルロ 20,000 回、seed 0。感度: sd をすべての組で dev の最小・最大にした場合も並べる

    .venv/bin/python scripts/research/fpnet_v2_power.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

TYPES = ("np", "nplib", "syn", "plusk")
REGIMES = ("c1", "c2", "c3")
SETS = TYPES + REGIMES
GATE = -0.02
Z = 1.959963984540054
DEV_MAP = {"c1": ("a",), "c2": ("d",), "c3": ("c", "e")}


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def sd_from_judge(judge: dict) -> dict[str, float]:
    return {s["set"]: (s["hi"] - s["lo"]) / (2 * Z) * math.sqrt(s["n"]) for s in judge["sets"]}


def weights_rho1(per_struct: list, sd: dict) -> np.ndarray:
    """(集合, 構造) の重み W: 集合の推定 = δ + W @ z。per_struct = [sid, fold, q_c1, q_c2, q_c3]。"""
    q = np.array([[r[2], r[3], r[4]] for r in per_struct], float)
    fold = np.array([r[1] for r in per_struct])
    sdv = np.array([sd[r] for r in REGIMES])
    W = np.zeros((len(SETS), len(per_struct)))
    for i, name in enumerate(SETS):
        if name in TYPES:
            qq = q * (fold == name)[:, None]
        else:
            qq = np.zeros_like(q)
            j = REGIMES.index(name)
            qq[:, j] = q[:, j]
        W[i] = (qq * sdv).sum(1) / qq.sum()
    return W


def weights_rho0(per_struct: list, sd: dict) -> np.ndarray:
    """照会ごとに独立。（型 × 組）のセルにまとめた等価な形: 集合の推定 = δ + W @ e、e ~ N(0,1) はセルごと。"""
    cells = [(t, r) for t in TYPES for r in REGIMES]
    n = {c: 0 for c in cells}
    for _, f, a, b, c in per_struct:
        n[(f, "c1")] += a
        n[(f, "c2")] += b
        n[(f, "c3")] += c
    W = np.zeros((len(SETS), len(cells)))
    for i, name in enumerate(SETS):
        mem = [c for c in cells if name in c and n[c] > 0]
        tot = sum(n[c] for c in mem)
        for c in mem:
            W[i, cells.index(c)] = n[c] / tot * sd[c[1]] / math.sqrt(n[c])
    return W


def power(W: np.ndarray, delta: float, n_mc: int = 20_000, seed: int = 0, chunk: int = 2000) -> dict:
    se = np.sqrt((W ** 2).sum(1))
    rng = np.random.default_rng(seed)
    acc = done = 0
    while done < n_mc:
        k = min(chunk, n_mc - done)
        est = delta + rng.standard_normal((k, W.shape[1])) @ W.T
        lo = est - Z * se
        acc += int((np.all(lo >= GATE, 1) & np.any(lo > 0, 1)).sum())
        done += k
    sets = {name: dict(se=float(se[i]), p_lo_ge_gate=phi((delta - GATE) / se[i] - Z),
                       p_lo_gt_0=phi(delta / se[i] - Z)) for i, name in enumerate(SETS)}
    return dict(delta=delta, p_adopt_mc=acc / n_mc, sets=sets)


def set_sizes(per_struct: list) -> tuple[dict, dict]:
    nq = {s: 0 for s in SETS}
    ns = {s: 0 for s in SETS}
    for _, f, *q in per_struct:
        nq[f] += sum(q)
        ns[f] += 1
        for r, x in zip(REGIMES, q):
            nq[r] += x
            ns[r] += int(x > 0)
    return nq, ns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default="outputs/local_eval/fpnet_v2_counts.json")
    ap.add_argument("--judge", default="outputs/local_eval/judge_dryrun_dev_1128/judge.json")
    ap.add_argument("--out", default="outputs/local_eval/fpnet_v2_power.json")
    ap.add_argument("--n_mc", type=int, default=20_000)
    a = ap.parse_args()
    per = json.loads(Path(a.counts).read_text())["per_structure_queries_hi"]
    dsd = sd_from_judge(json.loads(Path(a.judge).read_text()))
    sd_main = {r: max(dsd[k] for k in DEV_MAP[r]) for r in REGIMES}
    lo, hi = min(dsd.values()), max(dsd.values())
    scen = {"main": sd_main, "all_min": {r: lo for r in REGIMES}, "all_max": {r: hi for r in REGIMES}}
    nq, ns = set_sizes(per)
    res = dict(rule="all 7 sets: L>=-0.02 and any L>0 (owner 11/26)", dev_sd=dsd, sd_scenarios=scen,
               n_queries=nq, n_structures=ns, results=[])
    for rho, fn in ((1, weights_rho1), (0, weights_rho0)):
        for sname, sd in scen.items():
            W = fn(per, sd)
            for delta in (0.0, 0.01, 0.02, 0.03, 0.05):
                r = power(W, delta, a.n_mc)
                r.update(rho=rho, sd_scenario=sname)
                res["results"].append(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("n_queries", nq)
    print("n_structures", ns)
    for r in res["results"]:
        print(f"rho={r['rho']} sd={r['sd_scenario']:8s} delta={r['delta']:+.3f} P(adopt)={r['p_adopt_mc']:.4f}  "
              + " ".join(f"{k}:{v['se']:.4f}" for k, v in r["sets"].items()))


if __name__ == "__main__":
    main()
