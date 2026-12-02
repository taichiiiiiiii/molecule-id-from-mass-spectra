#!/usr/bin/env python3
"""#361: 段 1（casmi26-v4b-s1full-k0・k1）の ctx から、照会ごとの上位 K（段 1 の fz の順）の中の同じ組成式の群の
大きさと、順方向予測（GLACIER / ICEBERG）の要る候補の数・予測の本数を数える。正解（y・has_truth）は読まない。

    .venv/bin/python count_groups.py --out counts.json \
        --set k0:outputs/local_eval/s1full_k0/ctx/out/sim1x/ctx:outputs/local_eval/s1full_k0/rows/out/sim1x:0,1 \
        --set k1:outputs/local_eval/s1full_k1/out/sim1x/ctx:outputs/local_eval/s1full_k1/out/sim1x:2,3

定義（数える前に固定）:
- 候補の順: rows_<shard>.npz の X の列 `fz`（段 1 の FPNet の点）の降順、同点は候補の元の順（安定）。上位 K = 25（本命）。
  参考に K = 全候補（照会の候補を全部）も数える
- 組成式: pid ≥ 0 は pool_meta.formula[pid]、pid < 0 は ctx の formula_gen を pid < 0 の位置の順に（ownsc_build と同じ対応）
- 群: 上位 K の中で組成式が同じ候補の集まり。「予測の要る候補」= 大きさ 2 以上の群の候補（exp355 の rerank_multi が
  並べ替えうるのは大きさ 2 以上の群だけ、gl_fuse.rerank_multi で確認。fuse.ice_candidates の本体は読んでいない）
- 照会のスペクトル: meta の qidx → spec_meta の行。被覆（gl_runner の COV と同じ規則、glacier_counts.spectrum_jobs）:
  GL_H = 正イオンの [M+H]+ だけ（exp355 公開版 H1N1 の第 1 段）、GL_PROXY = [M+H]+ が無い照会の [M+NH4]+・[M-H2O+H]+
  （H1N1 の代理）、ICE = 正イオンの [M+H]+・[M+Na]+（exp355 の ICEBERG）
- 予測の 1 本 = (候補, 付加イオン, 装置の印, CE の 5 eV の区切り) の 1 組。装置の印は spec_meta.instr == 1（Orbitrap/FT）
  なら Orbitrap、それ以外 QTOF。CE は spec_meta.ce_mean を使う（NaN なら 20・40・60 の 3 本）。gl_runner は units が NCE の
  とき collision_energy_orig の数を使うので、区切りの値は近似（本数が変わるのは同じ照会の別スペクトルとの重なりだけ）
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import pickle
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

C = Path("/Users/taichi/work/molecule-id-dev")
POOL_META = C / "data/ext/v4g/casmi26-v2-pool/pool_meta.parquet"
SPEC_META = C / "data/casmi26-spec-cache/cache/spec_meta.parquet"
POOL_META_SHA256 = "82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0"
SPEC_META_SHA256 = "4f968592dc75b9bf2b6256dda394be42bad3cd07fd243ff0078101e066a44376"
UG_MULT = 10_000_000
SUM_CE = (20.0, 40.0, 60.0)
K_MAIN = 25


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ce_bucket(ce: float) -> float:
    if not np.isfinite(ce):
        return float("nan")
    b = float(np.round(ce / 5.0) * 5.0)
    return 5.0 if b < 5 else b


def categories(rows: pd.DataFrame, adducts) -> set:
    out = set()
    for ad, mode, ins, ce in zip(rows["adduct"], rows["mode"], rows["instr"], rows["ce_mean"]):
        if mode != 1 or ad not in adducts:
            continue
        tok = "Orbitrap" if int(ins) == 1 else "QTOF"
        b = ce_bucket(float(ce))
        if np.isfinite(b):
            out.add((ad, tok, b))
        else:
            out.update((ad, tok, c) for c in SUM_CE)
    return out


def candidate_formulas(rec: dict, pool_formula) -> list:
    pid = np.asarray(rec["pid"], np.int64)
    gen_i = np.flatnonzero(pid < 0)
    assert len(gen_i) == len(rec["formula_gen"]), (len(gen_i), len(rec["formula_gen"]))
    out = [None] * len(pid)
    for j in np.flatnonzero(pid >= 0):
        out[j] = pool_formula[pid[j]]
    for t, j in enumerate(gen_i):
        out[j] = rec["formula_gen"][t]
    return out


def group_stats(forms_ordered: list) -> tuple:
    """順に並んだ組成式 → (群の大きさの一覧〈大きさ ≥ 2〉, 予測の要る候補の数)。"""
    cnt = Counter(forms_ordered)
    sizes = [v for v in cnt.values() if v >= 2]
    return sizes, int(sum(sizes))


def summarize(vals) -> dict:
    a = np.asarray(vals, np.float64)
    if len(a) == 0:
        return dict(n=0)
    q = np.percentile(a, [10, 25, 50, 75, 90, 99])
    return dict(n=int(len(a)), mean=round(float(a.mean()), 3), sum=round(float(a.sum()), 1), p10=float(q[0]),
                p25=float(q[1]), median=float(q[2]), p75=float(q[3]), p90=float(q[4]), p99=float(q[5]),
                max=float(a.max()), share_zero=round(float((a == 0).mean()), 4))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="name:ctx_dir:rows_dir:shard,shard")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    assert sha256_file(POOL_META) == POOL_META_SHA256
    assert sha256_file(SPEC_META) == SPEC_META_SHA256
    pool_formula = pd.read_parquet(POOL_META, columns=["formula"]).formula.to_numpy(object)
    sm = pd.read_parquet(SPEC_META, columns=["sid", "adduct", "mode", "instr", "ce_mean"])
    per = []      # 照会ごとの記録
    inputs = {}
    for spec in args.set:
        name, ctx_dir, rows_dir, shards = spec.split(":")
        shards = [int(s) for s in shards.split(",")]
        meta = pd.concat([pd.read_parquet(Path(rows_dir) / f"rows_{s}_meta.parquet") for s in shards], ignore_index=True)
        meta["ug"] = meta["shard"].astype(np.int64) * UG_MULT + meta["gid"].astype(np.int64)
        assert meta["ug"].is_unique
        mug = meta.set_index("ug")
        fz_by_shard = {}
        for s in shards:
            p = Path(rows_dir) / f"rows_{s}.npz"
            z = np.load(p, allow_pickle=True)
            feats = [str(x) for x in z["features"]]
            g = z["g"]
            assert (np.diff(g) >= 0).all()
            fz_by_shard[s] = (g, z["X"][:, feats.index("fz")].astype(np.float64))
            inputs[str(p)] = sha256_file(p)
        files = sorted(glob.glob(str(Path(ctx_dir) / "ctx_s*_c*.pkl")))
        for f in files:
            inputs[f] = None      # 大きいので sha256 は取らない（名前と数だけ）
            with open(f, "rb") as fh:
                recs = pickle.load(fh)
            for rec in recs:
                ug = int(rec["shard"]) * UG_MULT + int(rec["gid"])
                m = mug.loc[ug]
                g, fz = fz_by_shard[int(rec["shard"])]
                a, b = np.searchsorted(g, [int(rec["gid"]), int(rec["gid"]) + 1])
                n = int(rec["n_cand"])
                assert b - a == n == int(m["n_cand"]) == len(rec["pid"]), (ug, b - a, n, m["n_cand"])
                forms = candidate_formulas(rec, pool_formula)
                order = np.argsort(-fz[a:b], kind="stable")
                q = np.asarray(list(m["qidx"]), np.int64)
                assert (sm.sid.to_numpy()[q] == m["sid"]).all()
                qr = sm.iloc[q]
                c_h = categories(qr, ("[M+H]+",))
                c_px = categories(qr, ("[M+NH4]+", "[M-H2O+H]+")) if not c_h else set()
                c_ice = categories(qr, ("[M+H]+", "[M+Na]+"))
                r = dict(set=name, ug=ug, regime=str(m["regime"]), fold=str(m["fold"]), n_cand=n,
                         n_cat_gl_h=len(c_h), n_cat_gl_proxy=len(c_px), n_cat_ice=len(c_ice), n_spec=len(q))
                for K, tag in ((K_MAIN, "k25"), (n, "kall")):
                    top = [forms[i] for i in order[:K]]
                    sizes, need = group_stats(top)
                    r[f"{tag}_n"] = len(top)
                    r[f"{tag}_n_groups"] = len(sizes)
                    r[f"{tag}_max_group"] = max(sizes) if sizes else 1
                    r[f"{tag}_need"] = need
                    r[f"{tag}_sizes"] = sizes
                per.append(r)
            del recs
        print(f"{name}: {len(files)} ctx, queries so far {len(per)}, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(per)
    res = dict(definition=__doc__.split("定義（数える前に固定）:")[1].strip(), n_queries=len(df),
               pool_meta_sha256=POOL_META_SHA256, spec_meta_sha256=SPEC_META_SHA256,
               rows_sha256={k: v for k, v in inputs.items() if v}, n_ctx_files=sum(1 for v in inputs.values() if v is None),
               by={})
    for key, sub in [("all", df)] + [(f"regime_{r}", df[df.regime == r]) for r in sorted(df.regime.unique())] + \
            [(f"set_{s}", df[df.set == s]) for s in sorted(df.set.unique())]:
        d = {}
        for tag in ("k25", "kall"):
            sizes = [x for L in sub[f"{tag}_sizes"] for x in L]
            d[tag] = dict(
                n_list=summarize(sub[f"{tag}_n"]), n_groups=summarize(sub[f"{tag}_n_groups"]),
                max_group=summarize(sub[f"{tag}_max_group"]), group_size=summarize(sizes),
                need=summarize(sub[f"{tag}_need"]),
                share_queries_with_group=round(float((sub[f"{tag}_n_groups"] > 0).mean()), 4),
                pred_gl_h=summarize(sub[f"{tag}_need"] * sub["n_cat_gl_h"]),
                pred_gl_h1n1=summarize(sub[f"{tag}_need"] * (sub["n_cat_gl_h"] + sub["n_cat_gl_proxy"])),
                pred_ice=summarize(sub[f"{tag}_need"] * sub["n_cat_ice"]))
        d["n_cand"] = summarize(sub["n_cand"])
        d["cov"] = dict(share_gl_h=round(float((sub.n_cat_gl_h > 0).mean()), 4),
                        share_gl_h1n1=round(float(((sub.n_cat_gl_h + sub.n_cat_gl_proxy) > 0).mean()), 4),
                        share_ice=round(float((sub.n_cat_ice > 0).mean()), 4),
                        n_cat_gl_h=summarize(sub.n_cat_gl_h), n_cat_ice=summarize(sub.n_cat_ice))
        d["n_queries"] = int(len(sub))
        res["by"][key] = d
    res["seconds"] = round(time.time() - t0, 1)
    res["maxrss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    df.drop(columns=["k25_sizes", "kall_sizes"]).to_csv(Path(args.out).with_suffix(".per_query.csv.gz"), index=False)
    print(json.dumps(res["by"]["all"]["k25"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
