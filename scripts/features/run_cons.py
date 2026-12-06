#!/usr/bin/env python3
"""族 cons（#413）の計算: 1 つの腕（rows ＋ feats/fragnet）の ctx ごとに 5 列を作り、族の形式で書く。

    .venv/bin/python scripts/features/run_cons.py --arm <run2/variant> --out <dir> [--ctx ctx_s0_c000]

- 入力: <arm>/rows/rows_*.npz の X から 6 列（lib_gap・fz_gap・ap_gap・fr_gap・sf_gap・xs_gap）と g、_meta.parquet の shard だけ、
  <arm>/feats/fragnet/<ctx>.npz の fn_gap と ug・n。**y は読まない**（npz の y の配列に触れない）
- 群 ug = shard × 10,000,000 + g（ranker_query_fold_cv.load_rows と同じ）。群の中の行の順は rows の順のまま（load_rows の
  mergesort と同じ）。fragnet の族の npz と同じ ug の並び・同じ行の数（n）で書く（他の族と同じ結合の形）
- 出力: <out>/<ctx>.npz（ug・n・F〈float32、NAMES の順〉・names）と <out>/<ctx>.json（秒・行の数・入力の sha256）
- 点検（値は見ない・正解は使わない）: 7 列が有限、各群で各列の最大がちょうど 0（「値 − 群の最大」。違えば止める規則 (i)、exit 4）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cons  # noqa: E402

BASE6 = cons.INPUTS[:6]
FN = "fn_gap"


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class MissingInput(Exception):
    """7 つの差の列のどれかが rows / feats に無い（止める規則 (i)）。"""


def load_base(arm: Path):
    """rows の 6 列を ug で整列して返す: (ug, G6, files)。y は読まない。"""
    files = sorted(f for f in (arm / "rows").glob("rows_*.npz"))
    assert files, arm
    us, Gs = [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        nm = [str(x) for x in z["features"]]
        miss = [c for c in BASE6 if c not in nm]
        if miss:
            raise MissingInput(f"{f.name} に {miss} が無い")
        idx = [nm.index(c) for c in BASE6]
        m = pd.read_parquet(str(f).replace(".npz", "_meta.parquet"), columns=["shard"])
        shard = int(m["shard"].iloc[0])
        assert (m["shard"] == shard).all()
        g = z["g"].astype(np.int64)
        us.append(shard * 10_000_000 + g)
        Gs.append(z["X"][:, idx].astype(np.float64))
    ug = np.concatenate(us)
    G = np.concatenate(Gs)
    o = np.argsort(ug, kind="mergesort")
    return ug[o], G[o], files


def max_is_zero(G, st, en):
    """各群・各列で最大がちょうど 0 でない (群, 列) の数。"""
    bad = 0
    for a, b in zip(st, en):
        bad += int((G[a:b].max(0) != 0).sum())
    return bad


def run(arm: Path, out: Path, only_ctx=None):
    t0 = time.time()
    try:
        ug, G6, files = load_base(arm)
    except MissingInput as e:
        print(f"STOP rule (i): {e}", flush=True)
        return 4, []
    gu, st, en = cons.group_bounds(ug)
    pos = {int(u): (int(a), int(b)) for u, a, b in zip(gu, st, en)}
    fdir = arm / "feats" / "fragnet"
    ctxs = sorted(fdir.glob("ctx_*.npz"))
    if only_ctx:
        ctxs = [c for c in ctxs if c.stem in set(only_ctx)]
        assert len(ctxs) == len(set(only_ctx)), only_ctx
    out.mkdir(parents=True, exist_ok=True)
    summ = []
    for cf in ctxs:
        t1 = time.time()
        z = np.load(cf, allow_pickle=True)
        names = [str(x) for x in z["names"]]
        if FN not in names:
            print(f"STOP rule (i): {cf.name} に {FN} が無い", flush=True)
            return 4, summ
        fcol = names.index(FN)
        ugs = z["ug"].astype(np.int64); ns = z["n"].astype(np.int64)
        Ffn = z["F"][:, fcol].astype(np.float64)
        off = np.r_[0, np.cumsum(ns)]
        blocks = []
        for i, u in enumerate(ugs):
            a, b = pos[int(u)]
            assert b - a == ns[i], (cf.name, int(u), b - a, int(ns[i]))
            blocks.append(np.column_stack([G6[a:b], Ffn[off[i]:off[i + 1]]]))
        G7 = np.concatenate(blocks) if blocks else np.zeros((0, 7))
        cst, cen = off[:-1], off[1:]
        n_bad_max = max_is_zero(G7, cst, cen)
        if not np.isfinite(G7).all() or n_bad_max:
            print(f"STOP rule (i): {cf.name} finite={bool(np.isfinite(G7).all())} groups×cols with max != 0: {n_bad_max}",
                  flush=True)
            return 4, summ
        F = cons.cons_features(G7, cst, cen)
        tmp = out / f"{cf.stem}.tmp{os.getpid()}.npz"
        np.savez(tmp, ug=ugs, n=ns, F=F, names=np.array(cons.NAMES))
        os.replace(tmp, out / f"{cf.stem}.npz")
        rec = dict(ctx=cf.stem, n_groups=int(len(ugs)), n_rows=int(len(F)), secs=round(time.time() - t1, 3),
                   fragnet_sha256=sha256_file(cf), groups_cols_max_not_zero=n_bad_max,
                   nan_cells=int(np.isnan(F).sum()))
        (out / f"{cf.stem}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        summ.append(rec)
    print(json.dumps(dict(arm=str(arm), n_ctx=len(summ), secs=round(time.time() - t0, 2),
                          rows_sha256={f.name: sha256_file(f) for f in files}), ensure_ascii=False), flush=True)
    return 0, summ


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", action="append", help="この ctx だけ（繰り返せる）")
    a = ap.parse_args(argv)
    rc, _ = run(Path(a.arm), Path(a.out), a.ctx)
    return rc


if __name__ == "__main__":
    sys.exit(main())
