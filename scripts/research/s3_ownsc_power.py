#!/usr/bin/env python3
"""#352 の採否の規則（組 c1・c2・c3 の 3 つすべてで下限 ≥ −0.02、かつ 1 つ以上で下限 > 0）の検出力。採点はしない。

#315 の scripts/research/fpnet_v2_power.py の関数をそのまま使い、集合を組 3 つに絞るだけ（型 4 つは #352 では記録だけ）。
sd・照会の数・ρ の両端・モンテカルロ（20,000 回、seed 0）は fpnet_v2_power.py と同じ。

    .venv/bin/python scripts/research/s3_ownsc_power.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/research"))
import fpnet_v2_power as P  # noqa: E402

ALL_SETS = P.SETS             # set_sizes は型 4 つも数えるので、元の 7 集合で呼ぶ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default=str(ROOT / "outputs/local_eval/fpnet_v2_counts.json"))
    ap.add_argument("--judge", default=str(ROOT / "outputs/local_eval/judge_dryrun_dev_1128/judge.json"))
    ap.add_argument("--out", default=str(ROOT / "docs/research/s3-ownscorer-power.json"))
    ap.add_argument("--n_mc", type=int, default=20_000)
    a = ap.parse_args()
    per = json.loads(Path(a.counts).read_text())["per_structure_queries_hi"]
    dsd = P.sd_from_judge(json.loads(Path(a.judge).read_text()))
    sd_main = {r: max(dsd[k] for k in P.DEV_MAP[r]) for r in P.REGIMES}
    lo, hi = min(dsd.values()), max(dsd.values())
    scen = {"main": sd_main, "all_min": {r: lo for r in P.REGIMES}, "all_max": {r: hi for r in P.REGIMES}}
    nq, ns = P.set_sizes(per)
    P.SETS = P.REGIMES        # ここから先（weights_rho1 / weights_rho0 / power）は組 3 つだけ
    res = dict(rule="#352: regimes c1,c2,c3 all L>=-0.02 and any L>0", dev_sd=dsd, sd_scenarios=scen,
               n_queries={r: nq[r] for r in P.REGIMES}, n_structures={r: ns[r] for r in P.REGIMES}, results=[])
    for rho, fn in ((1, P.weights_rho1), (0, P.weights_rho0)):
        for sname, sd in scen.items():
            W = fn(per, sd)
            for delta in (0.0, 0.01, 0.02):
                r = P.power(W, delta, a.n_mc)
                r.update(rho=rho, sd_scenario=sname)
                res["results"].append(r)
                print(f"rho={rho} sd={sname:8s} delta={delta:+.3f} P(adopt)={r['p_adopt_mc']:.4f}")
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
