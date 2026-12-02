#!/usr/bin/env python3
"""#361: 照会 fold の構造（照会の正解の構造 = meta.sid の split.parquet の鍵）と、上位 25（段 1 の fz の順）の候補が、
MassSpecGym（1.0 ∪ 1.5）の train ∪ val に入っているかを数える（GLACIER / ICEBERG の学習側との重なりの監査）。

鍵: 生の InChIKey14 と、正規化キー（split.parquet / pool_meta の key 列）。MSG 側の鍵は、MSG の InChIKey14 が
split.parquet（train の構造）に現れるとき、その key 列の値にも広げる（pool_meta では広げない）（スキルの pitfall: 外の鍵も
canonical に広げる）。照会の構造の重なりは「どの照会が学習側の構造か」という構造の素性で、ランカーの結果は見ない。

    .venv/bin/python msg_audit.py --out msg_audit.json
"""
from __future__ import annotations

import argparse
import glob
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

C = Path("/Users/taichi/work/molecule-id-dev")
SPLIT = C / "data/ext/lineage_audit/split.parquet"
POOL_META = C / "data/ext/v4g/casmi26-v2-pool/pool_meta.parquet"
MSG = [C / "data/ext/msg/MassSpecGym.tsv", C / "data/ext/msg/MassSpecGym1.5.tsv"]
SETS = [("k0", C / "outputs/local_eval/s1full_k0/ctx/out/sim1x/ctx", C / "outputs/local_eval/s1full_k0/rows/out/sim1x", (0, 1)),
        ("k1", C / "outputs/local_eval/s1full_k1/out/sim1x/ctx", C / "outputs/local_eval/s1full_k1/out/sim1x", (2, 3))]
UG = 10_000_000
K = 25


def msg_keys():
    tv, allk = set(), set()
    for p in MSG:
        for ch in pd.read_csv(p, sep="\t", usecols=["inchikey", "fold"], chunksize=100_000, dtype=str):
            ik = ch["inchikey"].astype(str).str[:14]
            allk.update(ik)
            tv.update(ik[ch["fold"].isin(["train", "val"])])
    return tv, allk


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    t0 = time.time()
    tv, allk = msg_keys()
    sp = pd.read_parquet(SPLIT)
    pm = pd.read_parquet(POOL_META, columns=["key"])
    # 正規化キーへの広げ: split（ik14 → key）
    ik2key = dict(zip(sp.inchikey14.astype(str), sp.key.astype(str)))
    tv_ext = set(tv) | {ik2key[k] for k in tv if k in ik2key}
    all_ext = set(allk) | {ik2key[k] for k in allk if k in ik2key}
    sid_ik = dict(zip(sp.sid.astype(int), sp.inchikey14.astype(str)))
    sid_key = dict(zip(sp.sid.astype(int), sp.key.astype(str)))
    pool_key = pm.key.astype(str).to_numpy(object)
    recs_q, cand = [], {}
    for name, ctx_dir, rows_dir, shards in SETS:
        meta = pd.concat([pd.read_parquet(rows_dir / f"rows_{s}_meta.parquet") for s in shards], ignore_index=True)
        for sid, fold, reg in zip(meta.sid.astype(int), meta.fold, meta.regime):
            ik, key = sid_ik[sid], sid_key[sid]
            recs_q.append(dict(set=name, sid=sid, fold=fold, regime=reg,
                               in_tv=bool(ik in tv_ext or key in tv_ext), in_all=bool(ik in all_ext or key in all_ext)))
        mug = meta.assign(ug=meta["shard"].astype(np.int64) * UG + meta["gid"].astype(np.int64)).set_index("ug")
        fzs = {}
        for s in shards:
            z = np.load(rows_dir / f"rows_{s}.npz", allow_pickle=True)
            f = [str(x) for x in z["features"]]
            fzs[s] = (z["g"], z["X"][:, f.index("fz")].astype(np.float64))
        for fp in sorted(glob.glob(str(ctx_dir / "ctx_s*_c*.pkl"))):
            for rec in pickle.load(open(fp, "rb")):
                ug = int(rec["shard"]) * UG + int(rec["gid"])
                m = mug.loc[ug]
                g, fz = fzs[int(rec["shard"])]
                lo, hi = np.searchsorted(g, [int(rec["gid"]), int(rec["gid"]) + 1])
                pid = np.asarray(rec["pid"], np.int64)
                assert hi - lo == len(pid)
                keys = [None] * len(pid)
                gi = np.flatnonzero(pid < 0)
                assert len(gi) == len(rec["key_gen"])
                for j in np.flatnonzero(pid >= 0):
                    keys[j] = pool_key[pid[j]]
                for t, j in enumerate(gi):
                    keys[j] = str(rec["key_gen"][t])
                top = np.argsort(-fz[lo:hi], kind="stable")[:K]
                d = cand.setdefault(str(m["regime"]), dict(n=0, in_tv=0, in_all=0, gen=0, gen_in_tv=0))
                for j in top:
                    k = keys[j]
                    d["n"] += 1
                    d["in_tv"] += int(k in tv_ext)
                    d["in_all"] += int(k in all_ext)
                    if pid[j] < 0:
                        d["gen"] += 1
                        d["gen_in_tv"] += int(k in tv_ext)
    q = pd.DataFrame(recs_q)
    res = dict(n_msg_ik14_train_val=len(tv), n_msg_ik14_all=len(allk), n_queries=len(q),
               note="候補の鍵: pool は pool_meta.key（正規化キー）、生成は key_gen。MSG 側は ik14 ∪ split で広げた key",
               queries={}, top25_candidates={})
    for by in ("fold", "regime"):
        for v, sub in q.groupby(by):
            res["queries"][f"{by}={v}"] = dict(n=int(len(sub)), share_in_msg_train_val=round(float(sub.in_tv.mean()), 4),
                                              share_in_msg_all=round(float(sub.in_all.mean()), 4),
                                              n_struct=int(sub.sid.nunique()),
                                              n_struct_in_tv=int(sub[sub.in_tv].sid.nunique()))
    res["queries"]["all"] = dict(n=int(len(q)), share_in_msg_train_val=round(float(q.in_tv.mean()), 4),
                                 share_in_msg_all=round(float(q.in_all.mean()), 4))
    for r, d in cand.items():
        res["top25_candidates"][r] = dict(d, share_in_tv=round(d["in_tv"] / d["n"], 4), share_in_all=round(d["in_all"] / d["n"], 4))
    res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
