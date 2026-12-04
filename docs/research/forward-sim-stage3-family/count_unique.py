#!/usr/bin/env python3
"""#361: 予測の本数の重複除去後の数。上位 25（段 1 の fz の順）の中の大きさ 2 以上の同じ組成式の群の候補について、
(候補の鍵, 区分) の組を k0・k1 の全照会で重複除去して数える（GLACIER は canonical 形ごとに 1 回予測する作りなので、
照会をまたいで同じ候補・同じ区分は 1 本で済む）。区分は count_groups.py と同じ（GL_H、H1N1 の代理、ICE）。"""
import glob
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import count_groups as CG  # noqa: E402

C = CG.C
SETS = [("k0", C / "outputs/local_eval/s1full_k0/ctx/out/sim1x/ctx", C / "outputs/local_eval/s1full_k0/rows/out/sim1x", (0, 1)),
        ("k1", C / "outputs/local_eval/s1full_k1/out/sim1x/ctx", C / "outputs/local_eval/s1full_k1/out/sim1x", (2, 3))]
UG = CG.UG_MULT


def main(out):
    pm = pd.read_parquet(CG.POOL_META, columns=["key", "formula"])
    pkey, pform = pm.key.astype(str).to_numpy(object), pm.formula.to_numpy(object)
    sm = pd.read_parquet(CG.SPEC_META, columns=["sid", "adduct", "mode", "instr", "ce_mean"])
    uniq = {"gl_h1n1": set(), "ice": set()}
    tot = Counter()
    for name, ctx_dir, rows_dir, shards in SETS:
        meta = pd.concat([pd.read_parquet(rows_dir / f"rows_{s}_meta.parquet") for s in shards], ignore_index=True)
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
                gi = np.flatnonzero(pid < 0)
                keys, forms = [None] * len(pid), [None] * len(pid)
                for j in np.flatnonzero(pid >= 0):
                    keys[j], forms[j] = pkey[pid[j]], pform[pid[j]]
                for t, j in enumerate(gi):
                    keys[j], forms[j] = str(rec["key_gen"][t]), rec["formula_gen"][t]
                top = np.argsort(-fz[lo:hi], kind="stable")[:CG.K_MAIN]
                cnt = Counter(forms[j] for j in top)
                need = [j for j in top if cnt[forms[j]] >= 2]
                qr = sm.iloc[np.asarray(list(m["qidx"]), np.int64)]
                c_h = CG.categories(qr, ("[M+H]+",))
                c_gl = c_h if c_h else CG.categories(qr, ("[M+NH4]+", "[M-H2O+H]+"))
                c_gl = {("[M+H]+",) + c[1:] for c in c_gl}        # 代理は [M+H]+ に付け替えて予測する
                c_ice = CG.categories(qr, ("[M+H]+", "[M+Na]+"))
                for j in need:
                    for c in c_gl:
                        uniq["gl_h1n1"].add((keys[j], c)); tot["gl_h1n1"] += 1
                    for c in c_ice:
                        uniq["ice"].add((keys[j], c)); tot["ice"] += 1
    res = {k: dict(jobs=int(tot[k]), unique_key_category=len(v), ratio=round(len(v) / max(tot[k], 1), 4)) for k, v in uniq.items()}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
