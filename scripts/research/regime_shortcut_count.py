#!/usr/bin/env python3
"""#382: 照会の型（regime）と正解の出どころの近道（ディスカッション 764763）を、TC の照会 fold CV の保存済み OOF で数える。

入力（読むだけ。新しい学習はしない。#369 の判定の走り out/run2 の出力は開かない）:
- --oof-dir: 12/02 #352 の対照の OOF（fold_0..4.npz の te_rows・score、per_query.csv）
- --rows: k0・k1 の 4 シャードの rows_*.npz（隣に _meta.parquet）。X からは is_gen と lib_nspec の 2 列だけを取り出す
行の並びは s3ownsc_judge.load_rows_lean と同じ（4 ファイルを連結し ug = shard*1e7 + g で mergesort）。
その並びが対照の OOF と同じことを、y・ug の sha256（report.json の y_ug_sha256）と per_query.csv の rr の一致で確かめる。

数えるもの（regime c1・c2・c3 ごと。正解のある照会だけ。照会数つき）:
 (a) 正解の行・偽物の行の is_gen=1 の率と lib_nspec>0 の率（行の単位）
 (b) OOF の 1 位の候補（score 最大。同点は群の中の先頭の行、同点の照会数も数える）の is_gen=1 と lib_nspec>0 の率、1 位が正解の率
 (c) 正解の is_gen と 1 位の is_gen が違う照会の数（向き別）、lib_nspec>0 の違いも同じ形で
 (d) 記録だけ（採否に使わない）: 正解の lib_nspec>0・is_gen の値で照会を分けたセルごとの MRR と 1 位が正解の率（照会数つき）
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rr_groups(score, y, st, en, topk=25):   # scripts/train/ranker_query_fold_cv.rr_groups と同じ式
    out = np.zeros(len(st))
    for i, (a, b) in enumerate(zip(st, en)):
        ys = y[a:b]
        if len(ys) == 0 or ys.max() <= 0:
            continue
        ss = score[a:b]
        ts = ss[ys > 0].max()
        r = 1 + (ss > ts).sum() + 0.5 * ((ss == ts).sum() - 1)
        out[i] = 1.0 / r if r <= topk else 0.0
    return out


def rate(num, den):
    return None if den == 0 else round(num / den, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-dir", required=True)
    ap.add_argument("--rows", nargs=4, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    oof = Path(a.oof_dir)
    rep = json.load(open(oof / "report.json"))

    ys, us, gen, nsp, metas, inputs = [], [], [], [], [], {}
    for f in a.rows:
        f = Path(f)
        mp = Path(str(f).replace(".npz", "_meta.parquet"))
        inputs[str(f)] = sha256_file(f); inputs[str(mp)] = sha256_file(mp)
        z = np.load(f, allow_pickle=True)
        names = [str(x) for x in z["features"]]
        j_gen, j_nsp = names.index("is_gen"), names.index("lib_nspec")
        X = z["X"]
        gen.append(X[:, j_gen].astype(np.float32)); nsp.append(X[:, j_nsp].astype(np.float32))
        del X
        m = pd.read_parquet(mp, columns=["gid", "shard", "sid", "regime", "has_truth", "n_cand", "truth_gen"])
        shard = int(m["shard"].iloc[0])
        g = z["g"].astype(np.int64)
        us.append(shard * 10_000_000 + g); ys.append(z["y"])
        m = m.copy(); m["ug"] = shard * 10_000_000 + m["gid"].astype(np.int64)
        metas.append(m)
    y = np.concatenate(ys).astype(np.float32); ug = np.concatenate(us)
    o = np.argsort(ug, kind="mergesort")
    y, ug = y[o], ug[o]
    is_gen = np.concatenate(gen)[o]; nspec = np.concatenate(nsp)[o]
    del gen, nsp, ys, us
    hy = hashlib.sha256(np.ascontiguousarray(y).tobytes() + np.ascontiguousarray(ug).tobytes()).hexdigest()
    assert hy == rep["y_ug_sha256"], "行の並びが対照の OOF と違う（y_ug_sha256）"
    assert set(np.unique(is_gen).tolist()) <= {0.0, 1.0}, "is_gen が 0/1 でない"
    assert np.isfinite(nspec).all() and (nspec >= 0).all(), "lib_nspec に負か非有限"

    st = np.flatnonzero(np.r_[True, ug[1:] != ug[:-1]]); en = np.r_[st[1:], len(ug)]; gu = ug[st]
    meta = pd.concat(metas, ignore_index=True).set_index("ug").sort_index()
    assert np.array_equal(meta.index.values, gu) and np.array_equal(meta.n_cand.values, en - st)

    score = np.full(len(y), np.nan)
    for k in range(5):
        z = np.load(oof / f"fold_{k}.npz")
        assert np.isnan(score[z["te_rows"]]).all()
        score[z["te_rows"]] = z["score"]
    assert np.isfinite(score).all(), "OOF の点の無い行がある"

    pq = pd.read_csv(oof / "per_query.csv")
    assert np.array_equal(pq.ug.values, gu)
    rr = rr_groups(score, y, st, en)
    assert np.array_equal(pq.rr.values, rr), "per_query.csv の rr と再計算が違う"
    assert (pq.regime.values == meta.regime.values).all()

    rows = []
    for i, (s0, e0) in enumerate(zip(st, en)):
        ss = score[s0:e0]; yy = y[s0:e0]
        top = int(np.argmax(ss))
        ties = int((ss == ss[top]).sum()) - 1
        has = yy.max() > 0
        tr = int(np.argmax(yy)) if has else -1   # 正解の行（各群 1 行のはず。数を確かめる）
        rows.append((i, has, int((yy > 0).sum()), top, ties,
                     int(is_gen[s0 + top]), int(nspec[s0 + top] > 0),
                     int(is_gen[s0 + tr]) if has else -1, int(nspec[s0 + tr] > 0) if has else -1,
                     int(top == tr) if has else 0))
    q = pd.DataFrame(rows, columns=["i", "has_truth", "n_pos", "top", "top_ties", "top_gen", "top_nspec",
                                    "truth_gen", "truth_nspec", "top_is_truth"])
    q["regime"] = meta.regime.values
    assert (q.has_truth.astype(int).values == meta.has_truth.values).all()
    tg = meta.truth_gen.values
    assert ((q.truth_gen.values == tg) | ~q.has_truth.values).all(), "meta の truth_gen と rows の is_gen が違う"

    row_reg = np.repeat(meta.regime.values, en - st)
    row_has = np.repeat(q.has_truth.values, en - st)
    res = {}
    for reg in ["c1", "c2", "c3"]:
        qm = (q.regime == reg).values
        qq = q[qm & q.has_truth.values]
        rm = (row_reg == reg) & row_has
        pos = rm & (y > 0); neg = rm & (y <= 0)
        d = dict(
            n_queries_all=int(qm.sum()), n_queries_with_truth=int(len(qq)),
            n_queries_multi_pos=int((qq.n_pos > 1).sum()),
            a=dict(n_truth_rows=int(pos.sum()), n_decoy_rows=int(neg.sum()),
                   truth_is_gen=rate(int(is_gen[pos].sum()), int(pos.sum())),
                   decoy_is_gen=rate(int(is_gen[neg].sum()), int(neg.sum())),
                   truth_nspec_pos=rate(int((nspec[pos] > 0).sum()), int(pos.sum())),
                   decoy_nspec_pos=rate(int((nspec[neg] > 0).sum()), int(neg.sum()))),
            b=dict(n=int(len(qq)), top1_is_gen=rate(int(qq.top_gen.sum()), len(qq)),
                   top1_nspec_pos=rate(int(qq.top_nspec.sum()), len(qq)),
                   top1_is_truth=rate(int(qq.top_is_truth.sum()), len(qq)),
                   n_top1_tied=int((qq.top_ties > 0).sum())),
            c=dict(n=int(len(qq)),
                   gen_mismatch=int((qq.truth_gen != qq.top_gen).sum()),
                   truth_pool_top1_gen=int(((qq.truth_gen == 0) & (qq.top_gen == 1)).sum()),
                   truth_gen_top1_pool=int(((qq.truth_gen == 1) & (qq.top_gen == 0)).sum()),
                   nspec_mismatch=int((qq.truth_nspec != qq.top_nspec).sum()),
                   truth_ref_top1_noref=int(((qq.truth_nspec == 1) & (qq.top_nspec == 0)).sum()),
                   truth_noref_top1_ref=int(((qq.truth_nspec == 0) & (qq.top_nspec == 1)).sum())),
            mrr_check=round(float(pq.rr.values[qm].mean()), 6),
        )
        # (d) 記録だけ（採否に使わない）: 正解の出どころの「型の多数派と逆のセル」の照会の rr。照会数つき
        rrq = pq.rr.values[qm & q.has_truth.values]
        cells = {}
        for col in ["truth_nspec", "truth_gen"]:
            for v in (0, 1):
                sel = (qq[col].values == v)
                cells[f"{col}={v}"] = dict(n=int(sel.sum()),
                                          mrr=None if sel.sum() == 0 else round(float(rrq[sel].mean()), 6),
                                          top1_is_truth=rate(int(qq.top_is_truth.values[sel].sum()), int(sel.sum())))
        d["d_cells"] = cells
        res[reg] = d
    out = dict(issue=382, script_sha256=sha256_file(__file__), oof_dir=str(oof),
               oof_inputs={f"fold_{k}.npz": sha256_file(oof / f"fold_{k}.npz") for k in range(5)} | {
                   "per_query.csv": sha256_file(oof / "per_query.csv"), "report.json": sha256_file(oof / "report.json")},
               rows_inputs=inputs, y_ug_sha256=hy, rr_matches_per_query=True,
               n_rows=int(len(y)), n_queries=int(len(gu)),
               top1_rule="argmax of OOF score within query; ties -> first row in group order (n_top1_tied reported)",
               per_regime=res, secs=round(time.time() - t0, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    os.replace(tmp, a.out)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
