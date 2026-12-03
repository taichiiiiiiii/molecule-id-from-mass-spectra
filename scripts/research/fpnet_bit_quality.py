#!/usr/bin/env python3
"""FPNet の指紋予測の質を、ビットの種類・分子の型ごとに測る（docs/research/fpnet-training-analysis.md §3）。

入力（読むだけ）: outputs/holdout_eval/<set>_fold<k>/pc_logits.npz（fold-safe FPNet の logits、10,226 ビット）、
outputs/holdouts/<set>/truth.csv、data/ext/foldsafe/fp_bits.npy、data/ext/v4g/casmi26-v2-pool/pool_meta.parquet。
正解の指紋は casmi.chem.raw_fingerprint（公開コード）で SMILES から作り、fp_bits で選ぶ。

指標（分子ごと）: BCE（全ビット平均）、予測 p>0.5 と正解の Tanimoto、正解で立つビットの再現率、
ブロック（ecfp4/ecfp6/fcfp4/rdk6/ap/tt/maccs）ごとの Tanimoto。NP 判定: 正解の key が pool の src 2/3（COCONUT）にあるか。

    .venv/bin/python scripts/research/fpnet_bit_quality.py --out outputs/local_eval/fpnet_bitq/bitq.json
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SETS = ["v3_c1_fold0", "enveda_v1_fold0", "np_v2_fold0"] + [f"rk_f{k}_{c}_fold{k}" for k in (1, 2, 3, 4) for c in ("c1", "c2")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(ROOT)); ap.add_argument("--out", required=True)
    a = ap.parse_args(); R = Path(a.root)
    sys.path.insert(0, str(R / "data/casmi26-fpnet-code"))
    from casmi import chem
    bits = np.load(R / "data/ext/foldsafe/fp_bits.npy")
    edges = np.cumsum([0] + [n for _, n in chem.FP_BLOCKS]); names = [n for n, _ in chem.FP_BLOCKS]
    blk = np.searchsorted(edges, bits, side="right") - 1
    pool = pd.read_parquet(R / "data/ext/v4g/casmi26-v2-pool/pool_meta.parquet", columns=["key", "src", "np_likeness"])
    coco = set(pool.key[pool.src.isin([2, 3])]); npl = dict(zip(pool.key, pool.np_likeness))
    rows = []
    for s in SETS:
        f = R / f"outputs/holdout_eval/{s}/pc_logits.npz"; h = s.rsplit("_fold", 1)[0]
        t = R / f"outputs/holdouts/{h}/truth.csv"
        if not f.exists() or not t.exists():
            continue
        z = np.load(f, allow_pickle=True); tr = pd.read_csv(t)
        for _, r in tr.iterrows():
            k = f"{r.molecule_id}"
            if k not in z.files:
                continue
            fp = chem.raw_fingerprint(r.smiles)
            if fp is None:
                continue
            y = fp[bits].astype(np.float64); x = z[k].astype(np.float64)
            p = 1 / (1 + np.exp(-x)); yh = p > 0.5
            bce = float(np.mean(np.logaddexp(0, x) - y * x))
            def tani(m):
                i = np.sum(yh[m] & (y[m] > 0)); u = np.sum(yh[m] | (y[m] > 0)); return float(i / u) if u else np.nan
            d = dict(set=h, mid=k, np=int(r.inchikey14 in coco), npl=npl.get(r.inchikey14, np.nan), bce=bce,
                     tani=tani(np.ones_like(y, bool)), recall=float(yh[y > 0].mean()) if y.sum() else np.nan,
                     npos=int(y.sum()))
            def auc(m):
                yy = y[m]; xx = x[m]; npos = yy.sum(); nneg = len(yy) - npos
                if npos == 0 or nneg == 0:
                    return np.nan
                rk = pd.Series(xx).rank().values
                return float((rk[yy > 0].sum() - npos * (npos + 1) / 2) / (npos * nneg))
            d["auc"] = auc(np.ones_like(y, bool)); d["mean_p"] = float(p.mean()); d["mean_y"] = float(y.mean())
            for b, n in enumerate(names):
                d[f"t_{n}"] = tani(blk == b); d[f"a_{n}"] = auc(blk == b)
            rows.append(d)
    df = pd.DataFrame(rows); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    cols = ["bce", "tani", "recall", "npos", "auc", "mean_p", "mean_y"] + [f"t_{n}" for n in names] + [f"a_{n}" for n in names]
    res = dict(n=len(df), by_set=df.groupby("set")[cols].mean().round(4).to_dict("index"),
               by_np=df.groupby("np")[cols].mean().round(4).to_dict("index"),
               n_by_np=df.np.value_counts().to_dict(),
               by_set_np=df.groupby(["set", "np"]).tani.agg(["mean", "count"]).round(4).reset_index().to_dict("records"),
               bits_per_block={n: int((blk == b).sum()) for b, n in enumerate(names)})
    big = df.npos > df.npos.median()
    res["tani_by_size"] = {"npos<=median": round(float(df.tani[~big].mean()), 4), "npos>median": round(float(df.tani[big].mean()), 4)}
    json.dump(res, open(out, "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
