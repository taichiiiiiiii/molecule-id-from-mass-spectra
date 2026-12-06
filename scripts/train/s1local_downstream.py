#!/usr/bin/env python3
"""#317 段 1 のローカルのずれの下流への影響: 作者のランカーの 1 位の一致（12/02 昼 項目 1）。

規則は測る前に #317 issuecomment-7332736664 に書いたもの。

  python scripts/train/s1local_downstream.py \
      --ref-rows <k0 rows_0.npz> --ref-meta <k0 rows_0_meta.parquet> --ref-feats <段 2 の feats/> --ref-ctx <k0 ctx_s0_c00N.pkl> \
      --new-rows <ローカル rows_0.npz> --new-meta <…meta.parquet> --new-feats <feats/> --new-ctx <ローカル ctx_s0_c00N.pkl> \
      --ranker <ranker_v4b.pkl> --tc <TC のコードの根（casmi/ranker.py がある所）> --spec-meta <spec_meta.parquet> \
      --label weak|decisive --out <json>

比べる群: 両側の ctx にある群（gid）の共通部分。照会ごとに作者のランカー（学習しない）で点をつけ、
  合格の線: 候補 2 件以上の照会全部で、1 位の候補の一致率 ≥ 95%。最高点が同点の候補が複数あれば、
            両側の最高点の候補キーの集合が重なれば一致（同点のあった照会の数も記録）
  記録だけ: 上位 25 の重なり |∩|/min(25, n) の平均、Kendall τ-b（共通の候補の点）。全体・付加イオンが同点の群・同点でない群
label が weak（既に見た構造）のときは判定を書かない（記録だけ）。
numpy・pandas は関数の中で import する。
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1local_judge as J  # noqa: E402

TOP1_MIN = 0.95
TOPK = 25


# ---------------------------------------------------------------- 比べ（純粋な関数、テストの対象）
def top_set(keys, scores):
    """最高点の候補キーの集合（同点はすべて）。"""
    import numpy as np
    s = np.asarray(scores, np.float64)
    mx = s.max()
    return {k for k, v in zip(keys, s) if v == mx}


def topk_keys(keys, scores, k=TOPK):
    """点の降順（同点は元の並び）で上位 k のキー。"""
    import numpy as np
    order = np.argsort(-np.asarray(scores, np.float64), kind="stable")[:k]
    return [keys[i] for i in order]


def kendall_tau_b(a, b):
    """τ-b（同点の補正つき）。定義できない（n < 2、片側が全部同点）ときは None。"""
    import numpy as np
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    n = len(a)
    if n < 2:
        return None
    i, j = np.triu_indices(n, 1)
    da = np.sign(a[i] - a[j]); db = np.sign(b[i] - b[j])
    nc_nd = float((da * db).sum())
    n0 = len(i)
    t_a = float((da == 0).sum()); t_b = float((db == 0).sum())
    den = np.sqrt((n0 - t_a) * (n0 - t_b))
    if den == 0:
        return None
    return nc_nd / den


def compare_group(ref_keys, ref_scores, new_keys, new_scores, k=TOPK):
    """1 群（照会）の比べ。キーで突き合わせる（並びが違っても良い）。"""
    rt = top_set(ref_keys, ref_scores); nt = top_set(new_keys, new_scores)
    n = len(ref_keys)
    rk = topk_keys(ref_keys, ref_scores, k); nk = topk_keys(new_keys, new_scores, k)
    common = [x for x in ref_keys if x in set(new_keys)]
    rpos = {x: i for i, x in enumerate(ref_keys)}; npos = {x: i for i, x in enumerate(new_keys)}
    rc = [ref_scores[rpos[x]] for x in common]; nc = [new_scores[npos[x]] for x in common]
    tau = kendall_tau_b(rc, nc)
    dmax = max((abs(float(u) - float(v)) for u, v in zip(rc, nc)), default=None)
    return dict(score_absdiff_max=dmax, n=n, n_new=len(new_keys), keyset_equal=set(ref_keys) == set(new_keys),
                order_equal=list(ref_keys) == list(new_keys),
                top1_agree=bool(rt & nt), top_tie=bool(len(rt) > 1 or len(nt) > 1),
                overlap25=len(set(rk) & set(nk)) / min(k, n) if n else None, tau=tau)


def summarize(per, tied_gids):
    """群ごとの結果 {gid: compare_group の dict} → 全体・同点の群・同点でない群の集計。"""
    import numpy as np

    def agg(gids):
        rows = [per[g] for g in gids]
        elig = [r for r in rows if r["n"] >= 2]
        taus = [r["tau"] for r in elig if r["tau"] is not None]
        ov = [r["overlap25"] for r in elig if r["overlap25"] is not None]
        n_ag = sum(r["top1_agree"] for r in elig)
        return dict(n_groups=len(rows), n_eligible=len(elig), n_single=len(rows) - len(elig),
                    n_top1_agree=int(n_ag), top1_rate=(n_ag / len(elig)) if elig else None,
                    n_top_tie=int(sum(r["top_tie"] for r in elig)),
                    n_keyset_mismatch=int(sum(not r["keyset_equal"] for r in rows)),
                    n_order_mismatch=int(sum(not r["order_equal"] for r in rows)),
                    overlap25_mean=float(np.mean(ov)) if ov else None,
                    tau_mean=float(np.mean(taus)) if taus else None, tau_median=float(np.median(taus)) if taus else None,
                    tau_min=float(np.min(taus)) if taus else None, n_tau=len(taus),
                    score_absdiff_max=max((r["score_absdiff_max"] for r in rows if r["score_absdiff_max"] is not None), default=None))
    gids = sorted(per)
    tied = [g for g in gids if g in tied_gids]
    untied = [g for g in gids if g not in tied_gids]
    return dict(all=agg(gids), tied_adduct=agg(tied), untied=agg(untied))


def verdict(summary, label):
    """label=decisive のときだけ判定（全体の一致率 ≥ 95%）。weak は記録だけ。"""
    rate = summary["all"]["top1_rate"]
    if label != "decisive":
        return dict(label=label, judged=False, note="既に見た構造での比べ。弱い証拠・記録だけで判定に使わない")
    ok = rate is not None and rate >= TOP1_MIN
    return dict(label=label, judged=True, top1_rate=rate, line=TOP1_MIN, pass_=bool(ok),
                next="k2 の段 1 をローカルで回す（次の回で項目にする）" if ok else
                "(A) k0・k1 の 4 シャードだけで版 1 の段 3 を推奨、事前登録の変更として #317・#352 でレビューに出す")


# ---------------------------------------------------------------- 入力の組み立て
def load_family_dir(feats_dir, fam):
    """feats/<fam>/*.npz → ({ug: F}, names)。evalfe.load_family と同じ読み方。"""
    import numpy as np
    d, names = {}, None
    for f in sorted(Path(feats_dir, fam).glob("*.npz")):
        with np.load(f, allow_pickle=True) as z:
            nm = [str(x) for x in z["names"]]
            if names is None:
                names = nm
            assert nm == names, (fam, f)
            off = np.r_[0, np.cumsum(z["n"])]
            F = z["F"]
            for i, u in enumerate(z["ug"]):
                d[int(u)] = F[off[i]:off[i + 1]]
    return d, names or []


def build_matrix(features, base_names, Xbase, fam_data, ug):
    """ランカーの特徴の並び（'col' または 'fam__feat'）で 1 群の行列を作る。足りない列があれば止める。"""
    import numpy as np
    bpos = {n: i for i, n in enumerate(base_names)}
    cols = []
    for f in features:
        if "__" in f:
            fam, n = f.split("__", 1)
            d, names = fam_data[fam]
            assert ug in d, ("群が族に無い", fam, ug)
            cols.append(d[ug][:, names.index(n)])
        else:
            cols.append(Xbase[:, bpos[f]])
    X = np.stack(cols, 1).astype(np.float32)
    assert X.shape == (Xbase.shape[0], len(features))
    return X


def load_side(rows_npz, feats_dir, ctx_paths, features, shard=0):
    """1 側 → {gid: dict(keys, X)}。対象の群は ctx にある群。rows の行の順 = ctx の候補の順。"""
    import numpy as np
    ctx = J.load_ctx([str(p) for p in ctx_paths])
    with np.load(rows_npz, allow_pickle=True) as z:
        Xall, g = z["X"], z["g"]; base_names = [str(f) for f in z["features"]]
    fams = sorted({f.split("__", 1)[0] for f in features if "__" in f})
    fam_data = {f: load_family_dir(feats_dir, f) for f in fams}
    out = {}
    for gid, c in ctx.items():
        m = g == gid
        assert m.sum() == len(c["keys"]), ("rows と ctx の候補数が違う", gid, int(m.sum()), len(c["keys"]))
        X = build_matrix(features, base_names, Xall[m], fam_data, shard * 10_000_000 + gid)
        assert np.isfinite(X).all(), ("非有限", gid)
        out[gid] = dict(keys=c["keys"], X=X)
    return out


def load_ranker(tc_root, pkl):
    sys.path.insert(0, str(tc_root))
    from casmi.ranker import RankerBag
    return RankerBag.load(str(pkl))


def main(argv=None):
    import hashlib
    import pandas as pd
    ap = argparse.ArgumentParser()
    for s in ("ref", "new"):
        ap.add_argument(f"--{s}-rows", required=True); ap.add_argument(f"--{s}-meta", required=True)
        ap.add_argument(f"--{s}-feats", required=True); ap.add_argument(f"--{s}-ctx", required=True, nargs="+")
    ap.add_argument("--ranker", required=True); ap.add_argument("--tc", required=True)
    ap.add_argument("--spec-meta", required=True)
    ap.add_argument("--label", choices=("weak", "decisive"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rb = load_ranker(a.tc, a.ranker)
    ref = load_side(a.ref_rows, a.ref_feats, a.ref_ctx, rb.features)
    new = load_side(a.new_rows, a.new_feats, a.new_ctx, rb.features)
    gids = sorted(set(ref) & set(new))
    meta = pd.read_parquet(a.ref_meta)
    meta = meta[meta.gid.isin(gids)]
    spec = pd.read_parquet(a.spec_meta, columns=["sid", "mode", "adduct_ix"])
    tied = J.tied_merged_adduct_groups(meta, spec)
    per = {}
    for gid in gids:
        rs = rb.predict(ref[gid]["X"]); ns = rb.predict(new[gid]["X"])
        per[gid] = compare_group(ref[gid]["keys"], list(rs), new[gid]["keys"], list(ns))
    summ = summarize(per, set(tied))
    rep = dict(label=a.label, rule="#317 issuecomment-7332736664", ranker_sha256=hashlib.sha256(Path(a.ranker).read_bytes()).hexdigest(),
               n_features=len(rb.features), gids=[gids[0], gids[-1]] if gids else None,
               n_ref_only=len(set(ref) - set(new)), n_new_only=len(set(new) - set(ref)),
               n_tied_adduct_groups=len(tied), summary=summ, verdict=verdict(summ, a.label),
               disagree=[dict(gid=g, **per[g]) for g in gids if per[g]["n"] >= 2 and not per[g]["top1_agree"]],
               inputs={k: v for k, v in vars(a).items()})
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(dict(summary=summ, verdict=rep["verdict"]), ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
