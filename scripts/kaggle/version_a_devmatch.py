#!/usr/bin/env python3
"""
Issue #308: 版 A のノートの GLACIER・N1 の段（scripts/kaggle/version_a.py の関数）が、dev の表
`dev_b8_cc_gl2_n1.parquet` と同じ 17 列の値を出すかを、dev の集合の数分子で突き合わせる（手元の CPU、提出しない）。

- 入力の行 = dev_b8_cc.parquet の、その集合の先頭 N 分子の全部の行（表の順）。これに version_a の
  build_gl_jobs → GLACIER の予測（device cpu、dev と同じランナー）→ add_gl_columns → add_n1_columns を当てる
- 比べる相手 = dev_b8_cc_gl2_n1.parquet の同じ行（鍵 set・molecule_id・cand_key の順が一致すること）
- 予測の行も、dev の glacier_l60/jobs.parquet・glacier_tier/jobs.parquet の同じ分子の行と (smiles, adduct, instr, ce)
  の集合で比べる
- 突き合わせは 2 通り（11/29 の 1 回目の後に分けた。経緯は #308 のコメント）:
  (A) 配線: GLACIER の予測に dev が保存した予測（glacier_l60・glacier_tier の shard の同じ行）を使い、version_a の
      add_gl_columns を通す。15 列が dev の表と |差| ≤ 1e-12（NaN の位置も同じ）なら一致。N1 の 2 列・64 列・予測の行も
      一致を求める。all_match はこの (A) だけで決める
  (B) 予測の再現（記録だけ。合否にしない）: 同じ行を version_a と同じランナーで新しく CPU で予測し、dev の保存した予測と
      スペクトルごとに比べた数（完全一致の数）と、それで作った 15 列の dev との最大の差を書く。GLACIER の CPU の推論は
      torch のスレッドの数で float の下の桁が変わり（8 と 12 で 360 本中 8 本が違った）、上位 100 本のピークの選び方が
      変わることがあるので、完全一致は求めない（Kaggle では cuda なのでどのみち同じにならない）
- 値は特徴の値だけで、正解のラベル・MRR は読まない

    .venv/bin/python scripts/kaggle/version_a_devmatch.py --set b8_f1_a_t10 --n-mol 2 \\
        --gl-pkg outputs/local_eval/glacier_l60/env/pkg --gl-site outputs/local_eval/glacier_l60/env/site \\
        --work <scratch>/va_devmatch --out docs/experiments/runs_2026-11-29_night/version_a_devmatch_308.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/kaggle"))

import version_a as VA  # noqa: E402

DEV_IN = "outputs/local_eval/features/dev_b8_cc.parquet"
DEV_REF = "outputs/local_eval/features/dev_b8_cc_gl2_n1.parquet"
DEV_JOBS = {"pool": "outputs/local_eval/glacier_l60/jobs.parquet", "tier": "outputs/local_eval/glacier_tier/jobs.parquet"}
ATOL, RTOL = 1e-12, 0.0           # (A) 配線の一致（dev が保存した予測を使うので float の揺れは numba の下の桁だけ）
DEV_SHARDS = {"pool": "outputs/local_eval/glacier_l60", "tier": "outputs/local_eval/glacier_tier"}
KEY = ["set", "molecule_id", "cand_key"]


def compare(a, b, atol: float = ATOL, rtol: float = RTOL) -> dict:
    """a（新）と b（dev）の 1 列。NaN の位置が同じ、かつ NaN でない所の差が許容の内か。"""
    import numpy as np
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    na, nb = np.isnan(a), np.isnan(b)
    same_nan = bool((na == nb).all())
    m = ~na & ~nb
    d = np.abs(a[m] - b[m])
    ok = same_nan and bool((d <= atol + rtol * np.abs(b[m])).all())
    return dict(ok=ok, same_nan=same_nan, n=int(len(a)), n_nan=int(nb.sum()), max_abs_diff=float(d.max()) if d.size else 0.0,
                n_exact=int((d == 0).sum()), n_compared=int(m.sum()))


def dev_preds_as_shards(gl_root: Path, jobs: dict, mids: list, set_name: str) -> dict:
    """(A) dev の保存した予測を、新しい予測の行（jobs[part]['jobs'] の順）に並べ直して gl_root/<part>/ に shard の形で書く。"""
    import numpy as np
    import pandas as pd
    import glacier_l60 as GL
    rec = {}
    for part, d in jobs.items():
        nj = d["jobs"]
        dd = ROOT / DEV_SHARDS[part]
        dj = pd.read_parquet(dd / "jobs.parquet", filters=[("set", "==", set_name)])
        dj = dj[dj.molecule_id.astype(str).isin(mids)]
        row_of = {(str(r.molecule_id), r.smiles, r.adduct, r.instr, float(r.ce)): int(r.row) for r in dj.itertuples()}
        cache: dict = {}
        preds, fail = [], np.zeros(len(nj), np.int8)
        for n, r in enumerate(nj.itertuples()):
            row = row_of[(str(r.molecule_id), r.smiles, r.adduct, r.instr, float(r.ce))]
            i = row // GL.SHARD_SIZE
            if i not in cache:
                cache[i] = dict(np.load(dd / "shards" / f"shard_{i:05d}.npz"))
            z = cache[i]
            k = int(np.flatnonzero(z["row"] == row)[0])
            if z["ok"][k]:
                o = z["offsets"]
                preds.append((z["mz"][o[k]:o[k + 1]], z["it"][o[k]:o[k + 1]]))
            else:
                preds.append(None)
                fail[n] = z["fail"][k]
        od = gl_root / part
        od.mkdir(parents=True, exist_ok=True)
        nj.to_parquet(od / "jobs.parquet", index=False)
        GL.write_shard(od, 0, 0, len(nj), GL.pack(nj["row"].values, preds, fail), dict(source="dev shards"))
        rec[part] = dict(n=int(len(nj)), n_ok=int(sum(p is not None for p in preds)))
    return rec


def spectra_diff(a_root: Path, b_root: Path) -> dict:
    """(B) 2 つの shard（同じ行の順）のスペクトルごとの完全一致の数。"""
    import numpy as np
    out = {}
    for part in ("pool", "tier"):
        za = np.load(a_root / part / "shards" / "shard_00000.npz")
        zb = np.load(b_root / part / "shards" / "shard_00000.npz")
        oa, ob = za["offsets"], zb["offsets"]
        n = len(oa) - 1
        same = sum(np.array_equal(za["mz"][oa[j]:oa[j + 1]], zb["mz"][ob[j]:ob[j + 1]])
                   and np.array_equal(za["it"][oa[j]:oa[j + 1]], zb["it"][ob[j]:ob[j + 1]]) for j in range(n))
        out[part] = dict(n=int(n), n_identical=int(same))
    return out


def main(argv=None) -> int:
    import numpy as np
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--n-mol", type=int, default=2)
    ap.add_argument("--gl-pkg", type=Path, required=True)
    ap.add_argument("--gl-site", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    a.work.mkdir(parents=True, exist_ok=True)
    base = pd.read_parquet(ROOT / DEV_IN, filters=[("set", "==", a.set)])
    base["molecule_id"] = base.molecule_id.astype(str)
    mids = list(dict.fromkeys(base.molecule_id))[:a.n_mol]
    base = base[base.molecule_id.isin(mids)].reset_index(drop=True)
    ref = pd.read_parquet(ROOT / DEV_REF, filters=[("set", "==", a.set)])
    ref["molecule_id"] = ref.molecule_id.astype(str)
    ref = ref[ref.molecule_id.isin(mids)].reset_index(drop=True)
    for c in KEY:
        assert (base[c].astype(str).to_numpy() == ref[c].astype(str).to_numpy()).all(), f"行の順が違う: {c}"
    tp = a.work / "table.parquet"
    base.to_parquet(tp, index=False)
    # 予測の行（dev の jobs と同じ集合か）
    jobs = VA.build_gl_jobs(base[VA.TAB_COLS])
    jcheck = {}
    for part, rel in DEV_JOBS.items():
        dj = pd.read_parquet(ROOT / rel, columns=["set", "molecule_id", "smiles", "adduct", "instr", "ce"],
                             filters=[("set", "==", a.set)])
        dj = dj[dj.molecule_id.astype(str).isin(mids)]
        nj = jobs[part]["jobs"]
        s_dev = set(zip(dj.molecule_id.astype(str), dj.smiles, dj.adduct, dj.instr, dj.ce.astype(float)))
        s_new = set(zip(nj.molecule_id.astype(str), nj.smiles, nj.adduct, nj.instr, nj.ce.astype(float)))
        jcheck[part] = dict(n_dev=int(len(dj)), n_new=int(len(nj)), same=bool(s_dev == s_new and len(dj) == len(nj)))
    import glacier_l60 as GL

    def log(*x):
        print(time.strftime("%H:%M:%S"), *x, flush=True)
    # (A) 配線: dev の保存した予測
    dev_root = a.work / "glacier_devpreds"
    drec = dev_preds_as_shards(dev_root, jobs, mids, a.set)
    tab, mrec = VA.add_gl_columns(base, a.set, dev_root, a.work / "A")
    tab, nrec = VA.add_n1_columns(tab, a.set, tp, a.work / "A")
    cols = {c: compare(tab[c], ref[c]) for c in VA.GL_COLS + VA.N1_COLS}
    # (B) 予測の再現（記録だけ）
    fn = GL.make_predict_fn(a.gl_pkg.resolve(), a.gl_site.resolve(), os.cpu_count() or 1, log, device="cpu")
    gl_root = a.work / "glacier"
    prec = VA.predict_parts(gl_root, jobs, fn, log)
    tab_b, _ = VA.add_gl_columns(base, a.set, gl_root, a.work / "B")
    fresh = dict(threads=os.cpu_count(), spectra=spectra_diff(gl_root, dev_root),
                 columns={c: compare(tab_b[c], ref[c], atol=0.0, rtol=0.0) for c in VA.GL_COLS},
                 note="記録だけ（合否にしない）。CPU の推論のスレッドの数で float の下の桁が変わる")
    # 64 列（入力のまま）が変わっていないこと
    feats = json.loads((ROOT / "outputs/local_eval/ranker/lambdarank/exp016/meta.json").read_text())["features"]
    base64 = [f for f in feats if f not in VA.GL_COLS and f not in VA.N1_COLS]
    same64 = bool(np.array_equal(tab[base64].to_numpy(np.float64), ref[base64].to_numpy(np.float64), equal_nan=True))
    va_sha = hashlib.sha256((ROOT / "scripts/kaggle/version_a.py").read_bytes()).hexdigest()
    rep = dict(issue=308, set=a.set, molecules=mids, n_rows=int(len(tab)), jobs=jcheck, dev_preds=drec, predict=prec,
               fresh_predictions=fresh,
               match={k: mrec.get(k) for k in ("n_has_gl1", "n_has_gl0", "n_pairs", "n_pairs_tier")},
               n1=dict(secs_total=nrec["secs_total"], n_nan=nrec["n_nan"]), columns=cols, same_base64=same64,
               n_features_checked=len(cols) + len(base64), atol=ATOL, rtol=RTOL,
               all_match=bool(all(v["ok"] for v in cols.values()) and same64 and all(v["same"] for v in jcheck.values())),
               version_a_sha256=va_sha, dev_ref_sha256=VA.sha256_file(ROOT / DEV_REF),
               secs=round(time.time() - t0, 1), maxrss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
               note="値は特徴だけ。正解のラベル・MRR は読まない")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k != "columns"}, ensure_ascii=False, indent=1))
    print("columns ok (A):", {k: (v["ok"], v["max_abs_diff"]) for k, v in cols.items()})
    print("fresh (B):", fresh["spectra"], {k: v["max_abs_diff"] for k, v in fresh["columns"].items()})
    return 0 if rep["all_match"] else 1


if __name__ == "__main__":
    sys.exit(main())
