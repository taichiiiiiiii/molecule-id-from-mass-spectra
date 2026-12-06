#!/usr/bin/env python3
"""族 cons（#413）の 1 ctx の試し（docs/research/cons-prereg.md §6.1）。正解を使う値（MRR・順位・y）は作らない・読まない。

    .venv/bin/python scripts/features/cons_trial.py --arm <run2/variant> --ctx ctx_s0_c000 --out <dir>

- run_cons.run で 1 ctx の 5 列を作り（秒）、同じ行の既存の 160 列（ranker_v4b.json の features: rows の基本の列 ＋ 5 族）を読む
- 書くもの（<out>/trial_report.json）: 秒、peak footprint（proc_pid_rusage の ri_lifetime_max_phys_footprint）、5 列ごとの NaN の割合・
  min/p50/max（NaN を除く）、止める規則 (ii): 5 列 × 160 列のバイト一致と |Pearson 相関|（NaN はその組の行だけ除く。分散 0 の列は
  相関を出さず zero_var に記録）の最大とその相手、判定（stop / pass）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import cons  # noqa: E402
import run_cons  # noqa: E402

V4B = ROOT / "docs/research/v4b/ranker_v4b.json"
STOP_R = 0.99


def lifetime_max_footprint():
    import ctypes
    import os
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    buf = (ctypes.c_uint64 * 64)()
    r = lib.proc_pid_rusage(ctypes.c_int(os.getpid()), ctypes.c_int(4), ctypes.byref(buf))
    return int(buf[2 + 28]) if r == 0 else None


def existing_160(arm: Path, ctx: str, ugs, ns):
    """ctx の群の行（ug の並び、群の中は rows の順）の既存の 160 列。y は読まない。"""
    v4b = json.load(open(V4B))
    feats = list(v4b["features"])
    only = {x.strip() for x in v4b["only"].split(",") if x.strip()}
    assert len(feats) == 160
    cols = {}
    # rows の基本の列
    ug_all, X_all, names = [], [], None
    import pandas as pd
    for f in sorted((arm / "rows").glob("rows_*.npz")):
        z = np.load(f, allow_pickle=True)
        nm = [str(x) for x in z["features"]]
        names = names or nm
        assert nm == names, f
        shard = int(pd.read_parquet(str(f).replace(".npz", "_meta.parquet"), columns=["shard"])["shard"].iloc[0])
        ug_all.append(shard * 10_000_000 + z["g"].astype(np.int64)); X_all.append(z["X"])
    ug_all = np.concatenate(ug_all); X_all = np.concatenate(X_all)
    o = np.argsort(ug_all, kind="mergesort"); ug_all = ug_all[o]
    gu, st, en = cons.group_bounds(ug_all)
    pos = {int(u): (int(a), int(b)) for u, a, b in zip(gu, st, en)}
    idx = np.concatenate([o[pos[int(u)][0]:pos[int(u)][1]] for u in ugs])
    assert len(idx) == int(np.sum(ns))
    Xb = X_all[idx]
    for j, n in enumerate(names):
        if n in feats:
            cols[n] = Xb[:, j].astype(np.float32)
    for fam in json.load(open(V4B))["fams"]:
        z = np.load(arm / "feats" / fam / f"{ctx}.npz", allow_pickle=True)
        assert np.array_equal(z["ug"], ugs) and np.array_equal(z["n"], ns), fam
        nm = [str(x) for x in z["names"]]
        for j, n in enumerate(nm):
            if f"{fam}:{n}" in only or n in only:
                cols[f"{fam}__{n}"] = z["F"][:, j].astype(np.float32)
    assert set(cols) == set(feats), (sorted(set(feats) - set(cols))[:5], sorted(set(cols) - set(feats))[:5])
    return {n: cols[n] for n in feats}


def compare(Fc, ex):
    """止める規則 (ii)。"""
    res = {}
    gmax = dict(r=0.0, cons=None, other=None)
    byte_eq = []
    for j, cn in enumerate(cons.NAMES):
        a = Fc[:, j].astype(np.float32)
        best = dict(r=None, other=None)
        zero_var = []
        for n, b in ex.items():
            if a.tobytes() == b.tobytes():
                byte_eq.append([cn, n])
            m = ~(np.isnan(a) | np.isnan(b))
            x = a[m].astype(np.float64); y = b[m].astype(np.float64)
            if len(x) < 2 or x.std() == 0 or y.std() == 0:
                zero_var.append(n if len(x) >= 2 and x.std() > 0 else f"{n} (cons 側または行 < 2)")
                continue
            r = float(np.corrcoef(x, y)[0, 1])
            if best["r"] is None or abs(r) > abs(best["r"]):
                best = dict(r=r, other=n, n_rows=int(m.sum()))
        nan = np.isnan(a)
        v = a[~nan]
        res[cn] = dict(nan_frac=float(nan.mean()), min=float(v.min()) if len(v) else None,
                       p50=float(np.median(v)) if len(v) else None, max=float(v.max()) if len(v) else None,
                       max_abs_r=best, zero_var=zero_var)
        if best["r"] is not None and abs(best["r"]) > abs(gmax["r"]):
            gmax = dict(r=best["r"], cons=cn, other=best["other"])
    stop = bool(byte_eq) or abs(gmax["r"]) >= STOP_R
    return res, gmax, byte_eq, stop


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--ctx", default="ctx_s0_c000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", default=None, help="試しを回したコミット（記録だけ）")
    a = ap.parse_args(argv)
    arm, out = Path(a.arm), Path(a.out)
    t0 = time.time()
    rc, summ = run_cons.run(arm, out / "feats_cons", [a.ctx])
    t_cons = time.time() - t0
    rep = dict(issue=413, ctx=a.ctx, arm=str(arm), head=a.head, run_cons_rc=rc, run_cons=summ,
               secs_run_cons=round(t_cons, 2),
               cons_py_sha256=hashlib.sha256((HERE / "cons.py").read_bytes()).hexdigest(),
               run_cons_py_sha256=hashlib.sha256((HERE / "run_cons.py").read_bytes()).hexdigest())
    if rc != 0:
        rep.update(decision="stop (i)")
    else:
        z = np.load(out / "feats_cons" / f"{a.ctx}.npz")
        t1 = time.time()
        ex = existing_160(arm, a.ctx, z["ug"], z["n"])
        res, gmax, byte_eq, stop = compare(z["F"], ex)
        rep.update(n_rows=int(len(z["F"])), n_groups=int(len(z["ug"])), n_existing=len(ex), per_column=res,
                   max_abs_r=gmax, byte_equal=byte_eq, secs_compare=round(time.time() - t1, 2),
                   decision="stop (ii)" if stop else "pass (ii)",
                   n_active_hist={str(int(k)): int(v) for k, v in zip(*np.unique(z["F"][:, cons.NAMES.index("n_active")],
                                                                                  return_counts=True))})
    rep["secs_total"] = round(time.time() - t0, 2)
    rep["peak_footprint_bytes"] = lifetime_max_footprint()
    out.mkdir(parents=True, exist_ok=True)
    (out / "trial_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: rep[k] for k in ("decision", "secs_total", "peak_footprint_bytes") if k in rep}, ensure_ascii=False))
    return 0 if rc == 0 else rc


if __name__ == "__main__":
    sys.exit(main())
