#!/usr/bin/env python3
"""Issue #417: 段 3 の 160 列のうち、同じ分子式の候補どうしで値が変わる列を数える（読むだけ。学習・採否はしない）。

計画 2026-12-07 朝 項目 4（カード t_dc769704）。測り方は値を見る前に Issue #417 で固定した:

入力（CV の腕 = 版 1 ＋ CH2、#399 の対照と同じ rows・5 族）:
  --arm      pollers/c3stage3/out/run2/variant（rows/rows_[0-9].npz の 4 本だけ。v3 の rows_1xx は読まない）
  --v4b      ranker_v4b.json（fams・only・features 160 列。列の名前と順がこれと一致しなければ止める）
  --pool     pool_meta.parquet（pid → smiles・formula）
  --control  #399 の対照の CV の点（judge_out/control: per_query.csv と fold_k.npz）
  --jm164    #399 の 164 照会の一覧（c399_jm164 の jm164_per_query.csv。ug・_pid_t・_pid_p）

候補の分子式: feats/ids の pid から構造を引き、RDKit の CalcMolFormula で計算する（pid ≥ 0 は pool の smiles、
pid < 0〈生成〉は ctx/<ctx>.pkl の smiles_gen を、群の中の pid < 0 の順に対応させる）。RDKit で読めない構造は
"PARSE_FAIL:<pid>" として 1 候補だけの式にする（同じ式の群に入れない）。数は出力に書く。
参考として pool の formula 列・ctx の formula_gen との一致数も書く（判定には使わない）。

(a) 全照会: 照会ごとに同じ分子式の候補が 2 つ以上ある群（= 式の群）を作り、160 列それぞれで
    「群の中で一定でない群の数 / 式の群の数」。一定 = 群の全行が同じ値（float32 の == 、NaN どうしは同じ値）。
    正解（y）は使わない。
(b) #399 の 164 照会: 対照のランカーの 1 位（対照の点が群で最大の行。同点は行の順で最初）と正解（正解の行が
    複数なら対照の点が最大の行、同点は最初）について、両者の分子式が同じ照会で、列ごとに両者が同じ値の照会の数。
    1 位・正解の pid は jm164_per_query.csv の _pid_p・_pid_t と一致することを assert する。

結論は数だけ（列の選び・族の定義には使わない）。

    .venv/bin/python scripts/research/isomer_cols.py --arm <run2/variant> --v4b <ranker_v4b.json> --pool <pool_meta.parquet> \
        --control <judge_out/control> --jm164 <jm164_per_query.csv> --out <out.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train"))
import ranker_query_fold_cv as R  # noqa: E402

LOW_RATE = 0.01


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def same_value(a, b) -> bool:
    """float の == 、NaN どうしは同じ値。"""
    return bool(a == b) or (np.isnan(a) and np.isnan(b))


def nonconstant_cols(B: np.ndarray) -> np.ndarray:
    """B（群の行 × 列）で、列ごとに群の中で一定でないか（NaN どうしは同じ値）。"""
    nan = np.isnan(B)
    alln = nan.all(0)
    anyn = nan.any(0)
    mx = np.where(alln, 0, np.nanmax(np.where(nan, -np.inf, B), 0))
    mn = np.where(alln, 0, np.nanmin(np.where(nan, np.inf, B), 0))
    return (anyn & ~alln) | (mx != mn)


def load_family_lean(fdir):
    """R.load_family と同じ値。ただし F をファイルごとに 1 回だけ読み、群ごとにコピーする。
    （R.load_family は群ごとに z["F"] を読み直し、各スライスがファイル全体の配列を握るので、run2 の CV の腕では
    peak footprint が 44.6 GB になった〈#417 の 1 回目の走り〉。）"""
    d, names = {}, None
    for f in sorted(Path(fdir).glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        nm = [str(x) for x in z["names"]]
        names = names or nm
        assert nm == names, f
        off = np.r_[0, np.cumsum(z["n"])]
        F = z["F"]
        for i, u in enumerate(z["ug"]):
            assert int(u) not in d, (f, int(u))
            d[int(u)] = np.array(F[off[i]:off[i + 1]], copy=True)
        del F
    return d, names or []


def load_rows_lean(rows, family_dir, fams, only):
    """R.load_rows(rows, family_dir, fams, only) と同じ (X, y, ug, names, meta)。族は load_family_lean で読む。"""
    Xs, ys, us, metas, names = [], [], [], [], None
    for f in rows:
        z = np.load(f, allow_pickle=True)
        nm = [str(x) for x in z["features"]]
        names = names or nm
        assert nm == names, f
        m = pd.read_parquet(str(f).replace(".npz", "_meta.parquet"))
        shard = int(m["shard"].iloc[0]) if "shard" in m else 0
        g = z["g"].astype(np.int64)
        Xs.append(z["X"]); ys.append(z["y"]); us.append(shard * 10_000_000 + g)
        m = m.copy(); m["ug"] = shard * 10_000_000 + m["gid"].astype(np.int64)
        metas.append(m)
    X = np.concatenate(Xs).astype(np.float32); y = np.concatenate(ys).astype(np.float32); ug = np.concatenate(us)
    del Xs
    meta = pd.concat(metas, ignore_index=True)
    assert meta.ug.is_unique
    o = np.argsort(ug, kind="mergesort"); X, y, ug = X[o], y[o], ug[o]
    gu, st, en = R.group_bounds(ug)
    onl = set(only or ())
    blocks = []
    for fam in fams:
        d, nm = load_family_lean(Path(family_dir) / fam)
        sel = [j for j, n in enumerate(nm) if not onl or f"{fam}:{n}" in onl or n in onl]
        missing = [int(u) for u in gu if int(u) not in d]
        assert not missing, f"family {fam} lacks {len(missing)} groups"
        B = np.empty((len(ug), len(sel)), np.float32)
        for u, a0, b0 in zip(gu, st, en):
            blk = d[int(u)]
            assert blk.shape[0] == b0 - a0, (fam, int(u))
            B[a0:b0] = blk[:, sel]
        blocks.append(B)
        names = names + [f"{fam}__{nm[j]}" for j in sel]
        del d
    X = np.concatenate([X] + blocks, 1)
    meta = meta.set_index("ug").sort_index()
    assert np.array_equal(gu, meta.index.values), "meta / rows groups differ"
    assert np.array_equal(en - st, meta.n_cand.values), "n_cand differs from rows"
    return X, y, ug, names, meta


def lifetime_max_footprint():
    """macOS proc_pid_rusage(RUSAGE_INFO_V4) の ri_lifetime_max_phys_footprint（/usr/bin/time -l の peak memory footprint）。"""
    try:
        import ctypes
        import os
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        buf = (ctypes.c_uint64 * 64)()
        r = lib.proc_pid_rusage(ctypes.c_int(os.getpid()), ctypes.c_int(4), ctypes.byref(buf))
        return int(buf[2 + 28]) if r == 0 else None
    except OSError:
        return None


def formulas_for(pids, gen_smiles, pool_smiles, cache):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    gen_i = np.flatnonzero(pids < 0)
    assert len(gen_i) == len(gen_smiles), (len(gen_i), len(gen_smiles))
    gmap = {int(j): gen_smiles[k] for k, j in enumerate(gen_i)}
    out, fails = [], 0
    for j, p in enumerate(pids):
        smi = pool_smiles[p] if p >= 0 else gmap[j]
        key = ("p", int(p)) if p >= 0 else ("g", smi)
        if key not in cache:
            m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
            cache[key] = CalcMolFormula(m) if m is not None else None
        f = cache[key]
        if f is None:
            fails += 1
            f = f"PARSE_FAIL:{int(p)}:{j}"
        out.append(f)
    return out, fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("arm", "v4b", "pool", "control", "jm164", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    arm = Path(a.arm)
    v4b = json.load(open(a.v4b))
    fams = list(v4b["fams"])
    only = [x.strip() for x in v4b["only"].split(",") if x.strip()]
    expect = list(v4b["features"])
    if len(expect) != 160:
        raise SystemExit(f"ranker_v4b.json の features が 160 列でない: {len(expect)}")
    rows = sorted((arm / "rows").glob("rows_[0-9].npz"))
    assert [p.name for p in rows] == [f"rows_{i}.npz" for i in range(4)], rows   # v3 の rows_1xx は読まない
    X, y, ug, names, meta = load_rows_lean(rows, arm / "feats", fams, only)
    if names != expect:
        raise SystemExit(f"列の名前・順が ranker_v4b.json と違う（{len(names)} 列）")
    gu, st, en = R.group_bounds(ug)
    print(f"{time.strftime('%T')} loaded X {X.shape} groups {len(gu)}", flush=True)

    # 候補の pid（feats/ids）と ctx のファイル
    ids = {}
    for f in sorted((arm / "feats/ids").glob("ctx_s*_c*.npz")):
        w = np.load(f, allow_pickle=True)
        off = np.r_[0, np.cumsum(w["n"])]
        F0 = w["F"][:, 0].astype(np.int64)   # 1 回だけ読む（群ごとに w["F"] を読み直さない）
        for i, u in enumerate(w["ug"]):
            assert int(u) not in ids
            ids[int(u)] = (f.name.replace(".npz", ".pkl"), F0[off[i]:off[i + 1]])
    assert all(int(u) in ids for u in gu)
    pool = pd.read_parquet(a.pool, columns=["smiles", "formula", "pid"])
    assert (pool["pid"].to_numpy() == np.arange(len(pool))).all()
    psmi, pform = pool["smiles"].to_numpy(), pool["formula"].to_numpy()

    # 対照の点（#399 jm164.py と同じ戻し方）
    ctrl = Path(a.control)
    pq = pd.read_csv(ctrl / "per_query.csv")
    assert np.array_equal(pq["ug"].to_numpy(), gu)
    gfold = pq["cv_fold"].to_numpy()
    row_fold = np.repeat(gfold, en - st)
    score = np.full(len(y), np.nan)
    for k in sorted(int(v) for v in np.unique(gfold)):
        z = np.load(ctrl / f"fold_{k}.npz", allow_pickle=True)
        te = row_fold == k
        assert np.array_equal(z["te_rows"], np.flatnonzero(te)) and len(z["names"]) == 160
        score[te] = z["score"]
    assert np.isfinite(score).all()
    assert np.array_equal(R.rr_groups(score, y, st, en), pq["rr"].to_numpy()), "対照の点の rr が per_query.csv と違う"

    jm = pd.read_csv(a.jm164)
    assert len(jm) == 164 and jm["ug"].is_unique
    jm_set = {int(u): (int(t), int(p)) for u, t, p in zip(jm["ug"], jm["_pid_t"], jm["_pid_p"])}
    gidx = {int(u): i for i, u in enumerate(gu)}

    by_ctx = {}
    for i, u in enumerate(gu):
        by_ctx.setdefault(ids[int(u)][0], []).append(i)
    ncol = X.shape[1]
    noncon = np.zeros(ncol, np.int64)
    n_fgroups = 0
    n_fgroup_rows = 0
    q_with_fgroup = 0
    fg_by_regime = Counter()
    size_hist = Counter()
    parse_fail = 0
    pool_form_mismatch = gen_form_mismatch = 0
    n_pool_cand = n_gen_cand = 0
    cache = {}
    b_rows = []
    for cf, gis in sorted(by_ctx.items()):
        with open(arm / "ctx" / cf, "rb") as fh:
            recs = pickle.load(fh)
        byug = {int(r["shard"]) * 10_000_000 + int(r["gid"]): r for r in recs}
        for i in gis:
            u = int(gu[i]); s, e = st[i], en[i]
            pids = ids[u][1]
            assert len(pids) == e - s
            rec = byug[u]
            assert np.array_equal(np.asarray(rec["pid"], np.int64), pids), u
            gsmi = list(rec["smiles_gen"]) if (pids < 0).any() else []
            forms, nf = formulas_for(pids, gsmi, psmi, cache)
            parse_fail += nf
            # 参考: pool の formula 列・ctx の formula_gen との一致（判定には使わない）
            gen_i = np.flatnonzero(pids < 0)
            for j, p in enumerate(pids):
                if p >= 0:
                    n_pool_cand += 1
                    pool_form_mismatch += int(forms[j] != pform[p])
                else:
                    n_gen_cand += 1
                    fg = rec["formula_gen"][int(np.flatnonzero(gen_i == j)[0])]
                    gen_form_mismatch += int(forms[j] != fg)
            codes, inv, cnt = np.unique(np.asarray(forms, dtype=object).astype(str), return_inverse=True, return_counts=True)
            multi = np.flatnonzero(cnt >= 2)
            if len(multi):
                q_with_fgroup += 1
            Xq = X[s:e]
            for c in multi:
                rr_ = np.flatnonzero(inv == c)
                noncon += nonconstant_cols(Xq[rr_])
                n_fgroups += 1
                n_fgroup_rows += len(rr_)
                size_hist[min(int(len(rr_)), 26)] += 1
                fg_by_regime[str(meta.loc[u, "regime"])] += 1
            if u in jm_set:
                ss, ys = score[s:e], y[s:e]
                tr = np.flatnonzero(ys > 0)
                t = int(tr[np.argmax(ss[tr])])
                p = int(np.argmax(ss))
                assert ys[p] <= 0
                assert (int(pids[t]), int(pids[p])) == jm_set[u], ("pid が jm164 と違う", u)
                b_rows.append(dict(ug=u, same_formula=forms[t] == forms[p],
                                   eq=[same_value(Xq[t, c], Xq[p, c]) for c in range(ncol)]))
        del recs, byug
        print(f"{time.strftime('%T')} {cf} done fgroups={n_fgroups}", flush=True)
    assert len(b_rows) == 164 and {d["ug"] for d in b_rows} == set(jm_set)

    rate = noncon / max(n_fgroups, 1)
    samef = [d for d in b_rows if d["same_formula"]]
    eq_counts = np.sum([d["eq"] for d in samef], axis=0) if samef else np.zeros(ncol, int)
    cols = [dict(col=names[c], noncon_groups=int(noncon[c]), noncon_rate=float(rate[c]),
                 b_equal_in_samef=int(eq_counts[c])) for c in range(ncol)]
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "scripts"], capture_output=True,
                           text=True).stdout.strip()
    res = dict(
        issue=417, head=head, scripts_dirty=bool(dirty), script_sha256=sha(__file__),
        inputs=dict(arm=str(arm), rows_sha256={p.name: sha(p) for p in rows}, v4b=str(a.v4b), v4b_sha256=sha(a.v4b),
                    pool=str(a.pool), pool_sha256=sha(a.pool), control=str(ctrl),
                    control_per_query_sha256=sha(ctrl / "per_query.csv"),
                    control_fold_sha256={f"fold_{k}.npz": sha(ctrl / f"fold_{k}.npz") for k in sorted(set(gfold.tolist()))},
                    jm164=str(a.jm164), jm164_sha256=sha(a.jm164)),
        n_queries=int(len(gu)), n_rows=int(len(y)), n_cols=int(ncol),
        formula=dict(parse_fail=int(parse_fail), n_pool_cand=int(n_pool_cand), n_gen_cand=int(n_gen_cand),
                     pool_formula_col_mismatch=int(pool_form_mismatch), gen_formula_col_mismatch=int(gen_form_mismatch)),
        a=dict(n_formula_groups=int(n_fgroups), n_rows_in_formula_groups=int(n_fgroup_rows),
               n_queries_with_formula_group=int(q_with_fgroup), groups_by_regime=dict(sorted(fg_by_regime.items())),
               group_size_hist={str(k) if k < 26 else "26+": int(v) for k, v in sorted(size_hist.items())},
               n_cols_rate_lt_1pct=int((rate < LOW_RATE).sum()),
               cols_rate_lt_1pct=[names[c] for c in range(ncol) if rate[c] < LOW_RATE],
               n_cols_rate_eq_0=int((noncon == 0).sum())),
        b=dict(n_queries=len(b_rows), n_same_formula=len(samef),
               n_cols_equal_in_all_samef=int((eq_counts == len(samef)).sum()) if samef else 0,
               n_cols_equal_in_none=int((eq_counts == 0).sum()) if samef else 0),
        columns=cols,
        seconds=round(time.time() - t0, 1),
        peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        peak_footprint_bytes=lifetime_max_footprint(),
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("columns", "inputs")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
