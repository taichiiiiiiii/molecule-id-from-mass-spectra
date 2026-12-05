#!/usr/bin/env python3
"""族 jointmol（#399）の採否の判定の走り（#400 §3.3 の測り方・§3.4 の順〈実装 → レビュー → 計算〉）。

変える 1 点: 段 3 の入力に族 jointmol の 5 列を足す（160 → 165 列）。それ以外（段 1・段 2 の rows と族、ranker_v4b.json の
params・rounds 500・seeds 0〜3）は変えない。

腕（どちらも同じ rows・同じ fold）:
  - 対照 control = 測る時点で採用が決まっている段 3 の構成 = 版 1 ＋ CH2（#369 の判定で adopt。c3stage3 の run2 の variant 腕の
    rows・5 族、160 列 = ranker_v4b.json の features）。CH2 の行を含む（report の control_config に書く）
  - 変種 variant = 対照の 160 列 ＋ 族 jointmol の 5 列（`jointmol__<名前>`、165 列。--allow-non-v4b-features に相当）

段（重い段は子プロセスで 1 本ずつ。#352 s3ownsc_judge.py・#369 judge_ch2.py と同じ形）:
  fold      : 照会 fold CV の fold k（fold k の外の正解のある群で学習 → fold k の照会だけを点数づけ）。点と gain を npz に保存
  assemble  : 全 fold の点を 1 回ずつ戻し（scored_by == fold の assert）、R.rr_groups → per_query.csv・R.summarize
  v3rank    : 腕ごとに 1 回だけ、CV の全行から「正解の canonical key が v3_c1・v3_c2 の正解と同じ照会」を除いた行で学習し、
              v3 の 2 set（shard 100 = v3_c1、101 = v3_c2）を点数づけ → v3/per_molecule.csv
  judge（親）: 上の子を順に回し、R.paired_bootstrap（構造 sid 単位、2,000 回、seed 0）・v3 の C1/C2・規則の判定 → judge_report.json
  trial     : 1 fold（既定 variant の fold 0）だけを本番と同じ rounds・seeds で回し、秒と peak footprint だけを書く（rr は計算しない）

採否の規則（§3.3、いま固定）: 型 c1・c2・c3 すべてで下限 ≥ −0.02、かつ 1 つ以上で下限 > 0、かつ
  C1: v3_c1 の rr の差（変種 − 対照、分子単位、2,000 回、seed 0）の 95% 区間の下限 ≥ −0.02、
  C2: v3_c2 で正解が上位 25 に入る分子の数 変種 ≥ 対照。
  どれかが計算できなければ不採。測り直し・別の set・保留の出口は無い。C1・C2 は「同じ模型を使う 2 腕の間の害の点検」としてだけ読む。

流用したもの（PR に書く）:
  - 子の形・lean な読み込み・footprint の記録: pollers/s3ownsc/s3ownsc_judge.py（#352、レビュー PASS）の load_rows_lean・
    load_family_once・done_line・lifetime_max_footprint・write_json。族ごとに別の dir を取れるようにだけ変えた
  - fold・assemble の手順: pollers/c3stage3/judge_ch2.py（#369）の child_fold・child_assemble（gain の保存を含む）
  - v3 の学習と C1/C2: pollers/c3stage3/v3_ch2.py（#369）の mode_rank・mode_report
  - #369 と違うところ: 両腕は rows・5 族が同じ（列だけ違う）。c3 の漏れ 78 照会の除外（#369 の CH2 固有）はしない（§3.3 に無い）。
    v3 の rows は段 1・段 2 を作り直さず run2 の v3 の variant 腕をそのまま使う（対照の構成そのもの）

ハイパラ: R.load_v4b_hparams（ranker_v4b.json の sha256 と定数を assert）の値を両腕に同じく使う。変えるのは num_threads 12 → 4
（資源の決まり、両腕に同じ。#352・#369 と同じ）だけ。params の sha256 を腕ごとに記録し、同じであることを assert する。

  .venv/bin/python scripts/features/judge_jointmol.py judge --out <dir>          （本番）
  .venv/bin/python scripts/features/judge_jointmol.py trial --out <dir> [--label variant --k 0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/train"))
import ranker_query_fold_cv as R  # noqa: E402

POLL = Path("/Users/taichi/.hermes/profiles/massspec/workspace/casmi_daily/pollers")
RUN2 = POLL / "c3stage3/out/run2"
DEFAULTS = dict(cv_arm=RUN2 / "variant", v3_arm=RUN2 / "v3/variant",
                jm_cv=POLL / "jointmol/full/variant/feats/jointmol", jm_v3=POLL / "jointmol/full/v3/variant/feats/jointmol")
STRUCTS = ROOT / "data/ext/v4g/casmi26-v2-pool/train_structs.parquet"
FOLDS = ROOT / "data/ext/panel/casmi26-identity-disjoint-validation-folds/structures.parquet"
TRUTH_DIR = ROOT / "outputs/holdouts"

FAMS5 = ("derivation", "frag2", "analog_struct", "model_views", "fragnet")
JM = "jointmol"
JM_NAMES = ("joint_mol_max", "joint_mol_top3", "joint_mol_wmean", "s_anchor_max", "s_anchor_posw")   # jointmol.NAMES（昇順）
CV_SHARDS = (0, 1, 2, 3)
N_CTX_CV = 92
V3_SETS = {"v3_c1": 100, "v3_c2": 101}
EXPECT_REGIME = dict(c1=2251, c2=4691, c3=3527)   # run2 の rows（#369 judge_ch2.py の assert と同じ）
TYPES = ("c1", "c2", "c3")
GATE_LO = -0.02
CHILD_TIMEOUT = 3600
SMOKE_ROUNDS = 2
CONTROL_CONFIG = ("版 1 ＋ CH2（#369 の判定で adopt、issuecomment-7414410136）: pollers/c3stage3/out/run2 の variant 腕の rows・5 族"
                  "（ranker_v4b.json の 160 列）。CH2 の候補の行を含む")


# ---------------------------------------------------------------- 小さな道具（s3ownsc_judge.py から）
def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, p)


def lifetime_max_footprint(pid=None):
    """macOS proc_pid_rusage(RUSAGE_INFO_V4) の ri_lifetime_max_phys_footprint（/usr/bin/time -l の peak memory footprint）。"""
    try:
        import ctypes
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    except OSError:
        return None
    buf = (ctypes.c_uint64 * 64)()
    r = lib.proc_pid_rusage(ctypes.c_int(pid or os.getpid()), ctypes.c_int(4), ctypes.byref(buf))
    return int(buf[2 + 28]) if r == 0 else None


def done_line(tag, out=None, name=None, **kw):
    lmf = lifetime_max_footprint()
    if out is not None:
        write_json(Path(out) / "mem" / f"{name}.json", dict(name=name, peak_footprint_bytes=lmf, pid=os.getpid()))
    kw["peak_footprint"] = lmf
    print(f"{time.strftime('%T')} {tag} " + json.dumps(dict(kw, maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                                                       ensure_ascii=False), flush=True)


def guard_smoke(a):
    """--smoke（rounds 2）は合成データの試験用。実データ（pollers の下）を指していたら止める（本番より先に値を見ない）。"""
    for p in (a.cv_arm, a.v3_arm, a.jm_cv, a.jm_v3, a.out):
        assert not Path(p).resolve().is_relative_to(POLL.resolve()), f"--smoke は実データ {p} に使わない"


# ---------------------------------------------------------------- 列の並び・ハイパラ
def spec_cols(v4b_json=None):
    """ranker_v4b.json の fams・only・features（160 列）。"""
    v4b = json.load(open(v4b_json or R.V4B_JSON))
    only = [x.strip() for x in v4b["only"].split(",") if x.strip()]
    assert tuple(v4b["fams"]) == FAMS5 and len(v4b["features"]) == 160
    return list(v4b["fams"]), only, list(v4b["features"])


def arm_layout(label, feat_dir, jm_dir, spec=None):
    """腕の (族の名前 → dir, 族の並び, only, 期待する列の名前)。変種は対照の後ろに jointmol の 5 列を足すだけ。"""
    fams, only, expect = spec or spec_cols()
    dirs = {f: str(Path(feat_dir) / f) for f in fams}
    if label == "control":
        return dirs, list(fams), list(only), list(expect)
    assert label == "variant", label
    dirs[JM] = str(jm_dir)
    return (dirs, list(fams) + [JM], list(only) + [f"{JM}:{n}" for n in JM_NAMES],
            list(expect) + [f"{JM}__{n}" for n in JM_NAMES])


def params_sha256(params, rounds, seeds) -> str:
    return hashlib.sha256(json.dumps(dict(params=params, rounds=int(rounds), seeds=[int(s) for s in seeds]),
                                     sort_keys=True).encode()).hexdigest()


def hparams(smoke=False, threads=4, v4b_json=None):
    """R.load_v4b_hparams の値（sha256・定数の assert つき）と、実行用の num_threads だけ替えた params。"""
    params, rounds, seeds = R.load_v4b_hparams(v4b_json)
    run_params = dict(params)
    run_params["num_threads"] = threads
    if smoke:
        rounds, seeds = SMOKE_ROUNDS, tuple(seeds[:1])
    return params, run_params, rounds, tuple(seeds)


# ---------------------------------------------------------------- 読み込み（s3ownsc_judge.load_rows_lean を族ごとの dir に）
CTX_RE = re.compile(r"^ctx_s\d+_c\d+\.npz$")


def family_files(fdir):
    """族の dir の npz（ctx_s<shard>_c<n>.npz だけ）。それ以外の npz（書きかけの .tmp.npz など）があれば止める。"""
    allf = sorted(Path(fdir).glob("*.npz"))
    bad = [f.name for f in allf if not CTX_RE.match(f.name)]
    assert not bad, f"{fdir}: ctx の形でない npz がある {bad[:3]}"
    return allf


def load_family_once(fdir):
    """R.load_family と同じ形式・同じ値（F をファイルごとに 1 回だけ読む）。同じ ug が 2 回出たら止める。"""
    import numpy as np
    d, names = {}, None
    for f in family_files(fdir):
        z = np.load(f, allow_pickle=True)
        nm = [str(x) for x in z["names"]]
        names = names or nm
        assert nm == names, f
        off = np.r_[0, np.cumsum(z["n"])]
        F = z["F"]
        for i, u in enumerate(z["ug"]):
            assert int(u) not in d, (f, int(u))
            d[int(u)] = F[off[i]:off[i + 1]]
    return d, names or []


def load_arm(rows_files, fam_dirs, fams, only):
    """rows_*.npz（+ _meta.parquet）と族の npz を読み、R.load_rows と同じ (X, y, ug, names, meta) を返す（族ごとに別の dir）。"""
    import numpy as np
    import pandas as pd
    files = sorted(Path(f) for f in rows_files)
    assert files, "no rows files"
    us, ys, metas, names, nrow = [], [], [], None, []
    for f in files:
        z = np.load(f, allow_pickle=True)
        nm = [str(x) for x in z["features"]]
        names = names or nm
        assert nm == names, f
        m = pd.read_parquet(str(f).replace(".npz", "_meta.parquet"))
        shard = int(m["shard"].iloc[0]) if "shard" in m else 0
        g = z["g"].astype(np.int64)
        us.append(shard * 10_000_000 + g); ys.append(z["y"]); nrow.append(len(g))
        m = m.copy(); m["ug"] = shard * 10_000_000 + m["gid"].astype(np.int64)
        metas.append(m)
    y = np.concatenate(ys).astype(np.float32); ug = np.concatenate(us)
    meta = pd.concat(metas, ignore_index=True)
    assert meta.ug.is_unique
    o = np.argsort(ug, kind="mergesort"); y, ug = y[o], ug[o]
    pos = np.empty(len(o), np.int64); pos[o] = np.arange(len(o))
    gu, st, en = R.group_bounds(ug)
    onl = set(only or ())
    fam_sel = []
    for fam in fams:
        allf = family_files(fam_dirs[fam])
        assert allf, f"family {fam}: no npz in {fam_dirs[fam]}"
        nm = [str(x) for x in np.load(allf[0], allow_pickle=True)["names"]]
        sel = [j for j, n in enumerate(nm) if not onl or f"{fam}:{n}" in onl or n in onl]
        fam_sel.append((fam, nm, sel))
    width = len(names) + sum(len(sel) for _, _, sel in fam_sel)
    X = np.empty((len(ug), width), np.float32)
    off = 0
    for f, n in zip(files, nrow):
        X[pos[off:off + n], :len(names)] = np.load(f, allow_pickle=True)["X"].astype(np.float32)
        off += n
    del pos
    col = len(names)
    out_names = list(names)
    for fam, nm0, sel in fam_sel:
        d, nm = load_family_once(fam_dirs[fam])
        assert nm == nm0, fam
        missing = [int(u) for u in gu if int(u) not in d]
        assert not missing, f"family {fam} lacks {len(missing)} groups"
        for u, a0, b0 in zip(gu, st, en):
            blk = d[int(u)][:, sel]
            assert blk.shape[0] == b0 - a0, (fam, int(u))
            X[a0:b0, col:col + len(sel)] = blk.astype(np.float32)
        col += len(sel)
        out_names += [f"{fam}__{nm[j]}" for j in sel]
        del d
    assert col == width
    meta = meta.set_index("ug").sort_index()
    assert np.array_equal(gu, meta.index.values), "meta / rows groups differ"
    assert np.array_equal(en - st, meta.n_cand.values), "n_cand differs from rows"
    return X, y, ug, out_names, meta


def cv_rows(arm):
    fs = sorted(Path(arm, "rows").glob("rows_[0-9].npz"))
    return fs


def v3_rows(arm):
    return sorted(Path(arm, "rows").glob("rows_1[0-9][0-9].npz"))


def load_cv(a, label, spec=None):
    dirs, fams, only, expect = arm_layout(label, Path(a.cv_arm) / "feats", a.jm_cv, spec)
    X, y, ug, names, meta = load_arm(cv_rows(a.cv_arm), dirs, fams, only)
    assert names == expect, f"{label}: 列の名前・順が期待と違う"
    meta = R.attach_folds(meta, structs_path=a.structs, folds_path=a.folds)
    return X, y, ug, names, meta


def load_v3(a, label, spec=None):
    dirs, fams, only, expect = arm_layout(label, Path(a.v3_arm) / "feats", a.jm_v3, spec)
    X, y, ug, names, meta = load_arm(v3_rows(a.v3_arm), dirs, fams, only)
    assert names == expect, f"{label}: v3 の列の名前・順が期待と違う"
    return X, y, ug, names, meta


# ---------------------------------------------------------------- 規則・漏れの点検の部品（単体テストの対象）
def fold_split(gfold, gsid, gkey, has_truth, k):
    """fold k の学習の群（fold の外・正解あり）と試験の群。構造・canonical key が両側に無いことを assert。"""
    import numpy as np
    tr_g = (gfold != k) & has_truth
    te_g = gfold == k
    assert not (set(gsid[tr_g]) & set(gsid[te_g])), "a structure is on both sides"
    assert not (set(gkey[tr_g]) & set(gkey[te_g])), "a canonical key is on both sides"
    assert tr_g.any() and te_g.any(), k
    return tr_g, te_g


def v3_truth_keys(structs_path=STRUCTS, truth_dir=TRUTH_DIR, sets=tuple(V3_SETS)):
    """v3_c1・v3_c2 の正解の canonical key の集合（v3_ch2.mode_rank と同じ: truth.csv の inchikey14 → train_structs の key）。"""
    import pandas as pd
    st = pd.read_parquet(structs_path, columns=["inchikey14", "key"])
    keys, per = set(), {}
    for h in sets:
        tr = pd.read_csv(Path(truth_dir) / h / "truth.csv")
        k = set(st.key[st.inchikey14.isin(set(tr.inchikey14))])
        per[h] = len(k)
        keys |= k
    return keys, per


def v3_train_groups(gkey, has_truth, v3keys):
    """v3 の点数づけ用の学習の群: 正解があり、canonical key が v3 の正解の鍵に無い群（3c' / §3.3）。"""
    import numpy as np
    bad = np.array([k in v3keys for k in gkey], bool)
    keep = has_truth & ~bad
    assert not (set(np.asarray(gkey)[keep]) & set(v3keys))
    return keep, int((has_truth & bad).sum())


def v3_compare(pa, pb, truth_ids, reps=2000, seed=0, expect_n=None):
    """v3_ch2.mode_report と同じ: set ごとに 200 分子（候補 0 は rr 0）、分子単位の bootstrap（set ごとに seed 0 から）、
    上位 25 の数。あわせて順位（rr）の変わった分子を記録する。"""
    import numpy as np
    res = {}
    for h, allm in truth_ids.items():
        allm = sorted(str(x) for x in allm)
        assert len(set(allm)) == len(allm) and (expect_n is None or len(allm) == expect_n), (h, len(allm))
        sa = pa[pa.regime == h].assign(molecule_id=lambda d: d.molecule_id.astype(str)).set_index("molecule_id")
        sb = pb[pb.regime == h].assign(molecule_id=lambda d: d.molecule_id.astype(str)).set_index("molecule_id")
        for s_ in (sa, sb):
            assert s_.index.is_unique and set(s_.index) <= set(allm), (h, "per_molecule の分子が truth と合わない")
        n_missing = (len(allm) - len(sa), len(allm) - len(sb))
        sa = sa.reindex(allm).fillna({"rr": 0.0}); sb = sb.reindex(allm).fillna({"rr": 0.0})
        assert len(sa) == len(sb) == len(allm)
        d = (sb.rr - sa.rr).values
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(d), size=(reps, len(d)))
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        ch = [dict(molecule_id=m, rr_control=float(x), rr_variant=float(z)) for m, x, z in zip(allm, sa.rr.values, sb.rr.values)
              if x != z]
        res[h] = dict(n=int(len(d)), mrr_control=float(sa.rr.mean()), mrr_variant=float(sb.rr.mean()), delta=float(d.mean()),
                      lo=float(lo), hi=float(hi), top25_control=int((sa.rr > 0).sum()), top25_variant=int((sb.rr > 0).sum()),
                      n_missing_zero_cand=list(n_missing), n_rank_changed=len(ch), rank_changed=ch)
    return res


def decide(per_set, v3):
    """§3.3 の規則。per_set は paired_bootstrap の per_set（c1・c2・c3）、v3 は v3_compare の結果（無ければ不採）。"""
    per = {c: per_set.get(c, {}) for c in TYPES}
    if any(per[c].get("status") != "ok" for c in TYPES):
        return dict(decision="reject", reason="型が欠けた（不採）", ok_all=None, any_pos=None, C1=None, C2=None)
    ok_all = all(per[c]["lo"] >= GATE_LO for c in TYPES)
    any_pos = any(per[c]["lo"] > 0 for c in TYPES)
    if not v3 or any(h not in v3 for h in V3_SETS):
        return dict(decision="reject", reason="C1・C2 が計算できなかった（不採）", ok_all=ok_all, any_pos=any_pos, C1=None, C2=None)
    c1 = v3["v3_c1"]["lo"] >= GATE_LO
    c2 = v3["v3_c2"]["top25_variant"] >= v3["v3_c2"]["top25_control"]
    ok = ok_all and any_pos and c1 and c2
    return dict(decision="adopt" if ok else "reject", ok_all=ok_all, any_pos=any_pos, C1=c1, C2=c2,
                reason=None if ok else "規則を満たさない")


def verdict_line(per_set, v3, dec):
    f = lambda c: f"{c} [{per_set[c]['lo']:+.4f}, {per_set[c]['hi']:+.4f}]" if per_set.get(c, {}).get("status") == "ok" else f"{c} 欠け"
    s = "型すべて下限 ≥ −0.02 かつ 1 つ以上で下限 > 0（" + "、".join(f(c) for c in TYPES) + "）"
    if v3:
        s += (f"、かつ C1: v3_c1 の差の下限 {v3['v3_c1']['lo']:+.4f} ≥ −0.02、C2: v3_c2 の上位 25 の数 変種 "
              f"{v3['v3_c2']['top25_variant']} ≥ 対照 {v3['v3_c2']['top25_control']}")
    return s + f" → {dec['decision']}"


def rr_changed_counts(pa, pb):
    """記録だけ: 型ごとに rr が変わった照会の数（上がった・下がった）。"""
    m = pa[["ug", "regime", "rr"]].merge(pb[["ug", "rr"]], on="ug", suffixes=("_a", "_b"), validate="1:1")
    out = {}
    for r, d in m.groupby("regime"):
        out[str(r)] = dict(n=int(len(d)), up=int((d.rr_b > d.rr_a).sum()), down=int((d.rr_b < d.rr_a).sum()))
    return out


def importance(names, gain, top=20):
    import numpy as np
    g = np.asarray(gain, float)
    order = np.argsort(-g, kind="mergesort")
    rank = {names[j]: int(i + 1) for i, j in enumerate(order)}
    tot = float(g.sum()) or 1.0
    return dict(top=[dict(name=names[j], gain=float(g[j]), share=float(g[j] / tot)) for j in order[:top]],
                jointmol=[dict(name=n, gain=float(g[names.index(n)]), share=float(g[names.index(n)] / tot), rank=rank[n])
                          for n in names if n.startswith(JM + "__")],
                n_features=len(names))


# ---------------------------------------------------------------- 子
def _a_spec(a):
    return getattr(a, "_spec", None)


def child_fold(a):
    import numpy as np
    if a.smoke:
        guard_smoke(a)
    t0 = time.time()
    params, run_params, rounds, seeds = hparams(a.smoke, a.threads, a.v4b_json)
    X, y, ug, names, meta = load_cv(a, a.label, _a_spec(a))
    t_load = time.time() - t0
    gu, st, en = R.group_bounds(ug)
    gfold = meta.loc[gu, "cv_fold"].values
    gsid = meta.loc[gu, "sid"].values
    gkey = meta.loc[gu, "canon_key"].values
    has_truth = np.array([y[s:e].max() > 0 for s, e in zip(st, en)])
    k = a.k
    assert k in set(gfold.tolist()), k
    tr_g, te_g = fold_split(gfold, gsid, gkey, has_truth, k)
    row_fold = np.repeat(gfold, en - st)
    tr = np.repeat(tr_g, en - st); te = row_fold == k
    assert not (tr & te).any() and tr.any()
    t1 = time.time()
    Xtr, Xte = X[tr], X[te]
    del X
    bag = R.fit_bag(Xtr, y[tr], ug[tr], run_params, rounds, seeds, names)
    t_fit = time.time() - t1
    del Xtr
    s = R.predict_bag(bag, Xte, run_params["num_threads"])
    assert np.isfinite(s).all()
    gain = np.mean([b.feature_importance(importance_type="gain") for b in bag], axis=0)
    log = dict(fold=int(k), n_train_groups=int(tr_g.sum()), n_test_groups=int(te_g.sum()))
    d = Path(a.out) / a.label
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"fold_{k}.tmp{os.getpid()}.npz"
    np.savez(tmp, te_rows=np.flatnonzero(te), score=s, k=np.int64(k), rounds=np.int64(rounds), n_seeds=np.int64(len(seeds)),
             gain=gain, names=np.array(names), log=np.array(json.dumps(log)),
             params_sha256=np.array(params_sha256(params, rounds, seeds)), secs=np.array([t_load, t_fit, time.time() - t0]))
    os.replace(tmp, d / f"fold_{k}.npz")
    done_line(f"child {a.label} fold {k} done", out=a.out, name=f"{a.label}_fold{k}", load_s=round(t_load, 1), fit_s=round(t_fit, 1))
    return 0


def child_assemble(a):
    import numpy as np
    out = Path(a.out)
    params, run_params, rounds, seeds = hparams(a.smoke, a.threads, a.v4b_json)
    spec = R.load_required(a.required_sets)
    folds = [int(x) for x in a.fold_list.split(",")]
    X, y, ug, names, meta = load_cv(a, a.label, _a_spec(a))
    gu, st, en = R.group_bounds(ug)
    gfold = meta.loc[gu, "cv_fold"].values
    row_fold = np.repeat(gfold, en - st)
    assert sorted(int(x) for x in np.unique(gfold)) == folds
    score = np.full(len(y), np.nan); scored_by = np.full(len(gu), -1); log = []; gains = []; psh = set()
    for k in folds:
        z = np.load(out / a.label / f"fold_{k}.npz")
        assert int(z["k"]) == k and int(z["rounds"]) == rounds and int(z["n_seeds"]) == len(seeds)
        assert [str(x) for x in z["names"]] == names
        te = row_fold == k
        assert np.array_equal(z["te_rows"], np.flatnonzero(te)) and np.isnan(score[te]).all()
        score[te] = z["score"]; scored_by[gfold == k] = k
        log.append(json.loads(str(z["log"]))); gains.append(z["gain"]); psh.add(str(z["params_sha256"]))
    assert np.isfinite(score).all() and np.array_equal(scored_by, gfold), "each query must be scored only by the model that excluded its fold"
    assert psh == {params_sha256(params, rounds, seeds)}, psh
    rr = R.rr_groups(score, y, st, en)
    pq = meta.loc[gu, ["sid", "fold", "regime", "qlib", "cv_fold", "has_truth", "n_cand"]].copy()
    pq.insert(0, "ug", gu)
    pq["rr"] = rr
    pq["truth_lib_max"] = R.truth_lib_max(X, y, st, en, names)
    nbase = len(arm_layout("control", Path(a.cv_arm) / "feats", a.jm_cv, _a_spec(a))[3])   # 対照の列の数（160）
    d = out / a.label
    pq.to_csv(d / "per_query.csv", index=False)
    summ = R.summarize(pq, spec)
    summ.update(label=a.label, folds_log=log, n_rows=int(len(y)), n_features=len(names), params_sha256=sorted(psh)[0],
                per_query_sha256=sha256_file(d / "per_query.csv"),
                ug_sha256=hashlib.sha256(np.ascontiguousarray(gu).tobytes()).hexdigest(),
                y_sha256=hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest(),
                n_base=nbase, base_sha256=hashlib.sha256(np.ascontiguousarray(X[:, :nbase]).tobytes()).hexdigest())
    write_json(d / "gain_cv.json", dict(names=names, gain_mean_over_folds=[float(x) for x in np.mean(gains, axis=0)]))
    write_json(d / "report.json", summ)
    done_line(f"child assemble {a.label} done", out=a.out, name=f"{a.label}_assemble")
    return 0


def child_v3rank(a):
    import numpy as np
    params, run_params, rounds, seeds = hparams(a.smoke, a.threads, a.v4b_json)
    X, y, ug, names, meta = load_cv(a, a.label, _a_spec(a))
    v3k, per_set_keys = v3_truth_keys(a.structs, a.truth_dir)
    gu, st, en = R.group_bounds(ug)
    has_truth = np.array([y[s:e].max() > 0 for s, e in zip(st, en)])
    keep_g, n_excl = v3_train_groups(meta.loc[gu, "canon_key"].values, has_truth, v3k)
    tr = np.repeat(keep_g, en - st)
    bag = R.fit_bag(X[tr], y[tr], ug[tr], run_params, rounds, seeds, names)
    del X
    Xv, yv, ugv, nv, mv = load_v3(a, a.label, _a_spec(a))
    assert nv == names
    s = R.predict_bag(bag, Xv, run_params["num_threads"])
    assert np.isfinite(s).all()
    gv, sv, ev = R.group_bounds(ugv)
    nbase = len(arm_layout("control", Path(a.v3_arm) / "feats", a.jm_v3, _a_spec(a))[3])
    v3_hash = dict(ug=hashlib.sha256(np.ascontiguousarray(ugv).tobytes()).hexdigest(),
                   y=hashlib.sha256(np.ascontiguousarray(yv).tobytes()).hexdigest(),
                   base=hashlib.sha256(np.ascontiguousarray(Xv[:, :nbase]).tobytes()).hexdigest(), n_base=nbase)
    rr = R.rr_groups(s, yv, sv, ev)
    pm = mv.loc[gv, ["molecule_id", "regime", "has_truth", "n_cand"]].copy(); pm["rr"] = rr; pm["ug"] = gv
    d = Path(a.out) / "v3" / a.label
    d.mkdir(parents=True, exist_ok=True)
    pm.to_csv(d / "per_molecule.csv", index=False)
    gain = np.mean([b.feature_importance(importance_type="gain") for b in bag], axis=0)
    write_json(d / "rank_report.json", dict(label=a.label, n_train_groups=int(keep_g.sum()), n_excluded_v3_key_groups=n_excl,
                                            n_v3_truth_keys=len(v3k), v3_truth_keys_per_set=per_set_keys, rounds=rounds,
                                            seeds=list(seeds), threads=a.threads, params_sha256=params_sha256(params, rounds, seeds),
                                            per_molecule_sha256=sha256_file(d / "per_molecule.csv"), v3_rows_hash=v3_hash,
                                            run_params_sha256=hashlib.sha256(json.dumps(run_params, sort_keys=True).encode()).hexdigest(),
                                            names=names, gain=[float(x) for x in gain]))
    done_line(f"child v3rank {a.label} done", out=a.out, name=f"v3rank_{a.label}")
    return 0


# ---------------------------------------------------------------- 入力の点検（親）
def check_inputs(a, smoke=False, need_v3=True):
    """rows・族・jointmol の npz の数と sha256、NaN の数、照会の数。"""
    import numpy as np
    import pandas as pd
    rep = dict(cv={}, v3={}, npz_counts={})
    rf = cv_rows(a.cv_arm); vf = v3_rows(a.v3_arm)
    if not smoke:
        assert [int(f.name[5]) for f in rf] == list(CV_SHARDS), rf
        assert sorted(int(f.name[5:8]) for f in vf) == sorted(V3_SETS.values()), vf
    else:
        guard_smoke(a)
    for tag, arm, jm, rows, nexp in (("cv", a.cv_arm, a.jm_cv, rf, N_CTX_CV), ("v3", a.v3_arm, a.jm_v3, vf, len(V3_SETS))):
        ins = {str(p): sha256_file(p) for p in rows}
        cnt = {}
        for fam in list(FAMS5) + [JM]:
            fd = Path(jm) if fam == JM else Path(arm) / "feats" / fam
            fl = family_files(fd) if fd.is_dir() else []
            cnt[fam] = len(fl)
            if not smoke and (tag == "cv" or need_v3):
                assert len(fl) == nexp, (tag, fam, len(fl), nexp)
            ins.update({f"{fam}/{p.name}": sha256_file(p) for p in fl})
        nan = 0
        for p in (family_files(jm) if Path(jm).is_dir() else []):
            F = np.load(p, allow_pickle=True)["F"]
            nan += int(np.isnan(F).sum())
        rep[tag] = dict(inputs=ins, jointmol_nan_cells=nan)
        rep["npz_counts"][tag] = cnt
    m = pd.concat([pd.read_parquet(str(p).replace(".npz", "_meta.parquet")) for p in rf])
    rep["regime_counts"] = {r: int((m.regime == r).sum()) for r in TYPES}
    if not smoke:
        assert rep["regime_counts"] == EXPECT_REGIME, rep["regime_counts"]
    return rep


# ---------------------------------------------------------------- 親
def common_args(a):
    return ["--cv-arm", str(a.cv_arm), "--v3-arm", str(a.v3_arm), "--jm-cv", str(a.jm_cv), "--jm-v3", str(a.jm_v3),
            "--out", str(a.out), "--threads", str(a.threads), "--structs", str(a.structs), "--folds", str(a.folds),
            "--truth-dir", str(a.truth_dir), "--required-sets", str(a.required_sets)] + \
        (["--v4b-json", str(a.v4b_json)] if a.v4b_json else []) + (["--smoke"] if a.smoke else [])


class Runner:
    def __init__(self, a, rep):
        self.a, self.rep, self.cur = a, rep, None
        signal.signal(signal.SIGTERM, self.on_term)

    def on_term(self, signum, frame):
        pr = self.cur
        if pr is not None and pr.poll() is None:
            pr.terminate()
            try:
                pr.wait(5)
            except Exception:
                pr.kill()
        os._exit(128 + signum)

    def child(self, name, extra):
        t1 = time.time()
        memf = Path(self.a.out) / "mem" / f"{name}.json"
        if memf.exists():
            memf.unlink()
        cmd = [sys.executable, os.path.abspath(__file__), *extra, *common_args(self.a)]
        pr = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
        self.cur = pr
        while pr.poll() is None:
            if time.time() - t1 > CHILD_TIMEOUT:
                pr.kill(); pr.wait()
                raise AssertionError(f"child {name} timeout")
            time.sleep(2)
        self.cur = None
        assert pr.returncode == 0, f"child {name} rc={pr.returncode}"
        cmax = json.load(open(memf))["peak_footprint_bytes"]
        self.rep["children"].append(dict(name=name, secs=round(time.time() - t1, 2), footprint_max_bytes=cmax))
        self.rep["children_footprint_max_bytes"] = max(self.rep.get("children_footprint_max_bytes") or 0, cmax or 0)


def cv_folds(a):
    import pandas as pd
    m = pd.concat([pd.read_parquet(str(p).replace(".npz", "_meta.parquet")) for p in cv_rows(a.cv_arm)], ignore_index=True)
    return sorted(int(x) for x in R.attach_folds(m, structs_path=a.structs, folds_path=a.folds).cv_fold.unique())


def finalize(a, rep):
    """子の出力から判定の記録を作る（親の後半。テストからも呼ぶ）。"""
    import pandas as pd
    out = Path(a.out)
    params, run_params, rounds, seeds = hparams(a.smoke, a.threads, a.v4b_json)
    spec = R.load_required(a.required_sets)
    sa = json.load(open(out / "control/report.json")); sb = json.load(open(out / "variant/report.json"))
    assert sa["ug_sha256"] == sb["ug_sha256"] and sa["y_sha256"] == sb["y_sha256"], "two arms hold different rows"
    assert sa["n_base"] == sb["n_base"] == sa["n_features"] and sa["base_sha256"] == sb["base_sha256"], \
        "variant's first columns differ from control"
    assert sa["n_features"] + len(JM_NAMES) == sb["n_features"]
    psh = params_sha256(params, rounds, seeds)
    ra = json.load(open(out / "v3/control/rank_report.json")); rb = json.load(open(out / "v3/variant/rank_report.json"))
    assert sa["params_sha256"] == sb["params_sha256"] == ra["params_sha256"] == rb["params_sha256"] == psh, "params differ"
    assert ra["n_train_groups"] == rb["n_train_groups"] and ra["n_excluded_v3_key_groups"] == rb["n_excluded_v3_key_groups"]
    assert ra["v3_rows_hash"] == rb["v3_rows_hash"], "two arms scored different v3 rows"
    assert ra["run_params_sha256"] == rb["run_params_sha256"]
    pa = pd.read_csv(out / "control/per_query.csv"); pb = pd.read_csv(out / "variant/per_query.csv")
    assert sha256_file(out / "control/per_query.csv") == sa["per_query_sha256"]
    assert sha256_file(out / "variant/per_query.csv") == sb["per_query_sha256"]
    cmp_cv = R.paired_bootstrap(pa, pb, spec, reps=2000, seed=0)
    va = pd.read_csv(out / "v3/control/per_molecule.csv"); vb = pd.read_csv(out / "v3/variant/per_molecule.csv")
    truth_ids = {h: pd.read_csv(Path(a.truth_dir) / h / "truth.csv").molecule_id.astype(str).tolist() for h in V3_SETS}
    v3 = v3_compare(va, vb, truth_ids, reps=2000, seed=0, expect_n=None if a.smoke else 200)
    dec = decide(cmp_cv["per_set"], v3)
    gcv_a = json.load(open(out / "control/gain_cv.json")); gcv_b = json.load(open(out / "variant/gain_cv.json"))
    per_set = cmp_cv["per_set"]
    rep.update(
        status="ok", control_config=CONTROL_CONFIG, includes_ch2_rows=True,
        types={c: per_set[c] for c in TYPES},
        compare_cv=cmp_cv, note_compare_cv="compare_cv.verdict は ranker_query_fold_cv の 7 集合の規則（記録だけ）。採否は decision（§3.3、型 c1・c2・c3）",
        C1=dict(lo=v3["v3_c1"]["lo"], hi=v3["v3_c1"]["hi"], delta=v3["v3_c1"]["delta"], rule="v3_c1 の下限 ≥ −0.02"),
        C2=dict(top25_control=v3["v3_c2"]["top25_control"], top25_variant=v3["v3_c2"]["top25_variant"],
                rule="v3_c2 の上位 25 の数 変種 ≥ 対照"),
        v3_sets=v3, v3_rank=dict(control={k: v for k, v in ra.items() if k not in ("names", "gain")},
                                 variant={k: v for k, v in rb.items() if k not in ("names", "gain")}),
        c1c2_reading="A′ の FPNet などの模型が v3 の正解を学習で見ているので、C1・C2 は同じ模型を使う 2 腕の間の害の点検としてだけ読む（伸びの根拠にしない）",
        rank_changed_cv=rr_changed_counts(pa, pb),
        importance=dict(cv_control=importance(gcv_a["names"], gcv_a["gain_mean_over_folds"]),
                        cv_variant=importance(gcv_b["names"], gcv_b["gain_mean_over_folds"]),
                        v3_control=importance(ra["names"], ra["gain"]), v3_variant=importance(rb["names"], rb["gain"])),
        params_sha256=dict(control=sa["params_sha256"], variant=sb["params_sha256"], v3_control=ra["params_sha256"],
                           v3_variant=rb["params_sha256"], same=True),
        ranker_v4b_json_sha256=sha256_file(a.v4b_json or R.V4B_JSON), run_num_threads=a.threads,
        run_params_sha256=ra["run_params_sha256"],
        note_params="params_sha256 は ranker_v4b.json の params・rounds・seeds から（既定のまま）。実行で変えたのは num_threads 12 → 4 だけで、その値の sha は run_params_sha256（両腕で同じ）",
        per_query_sha256=dict(control=sa["per_query_sha256"], variant=sb["per_query_sha256"]),
        decision=dec, verdict_line=verdict_line(per_set, v3, dec), finished=time.strftime("%F %T"))
    write_json(out / "judge_report.json", rep)
    return rep


def parent(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "judge_report.json").exists(), "結果が出た後の再実行はしない（§3.3: 測り直しの出口は無い）"
    rep = dict(issue=399, prereg="docs/research/ms-agg-derived-features.md §3.3", started=time.strftime("%F %T"), pid=os.getpid(),
               smoke=bool(a.smoke), judge_sha256=sha256_file(__file__),
               ranker_query_fold_cv_sha256=sha256_file(R.__file__), children=[])
    T0 = time.time()
    rep["inputs"] = check_inputs(a, a.smoke)
    rep["npz_counts"] = rep["inputs"]["npz_counts"]
    folds = cv_folds(a)
    rep["cv_folds"] = folds
    run = Runner(a, rep)
    for label in ("control", "variant"):
        for k in folds:
            run.child(f"{label}_fold{k}", ["fold", "--label", label, "--k", str(k)])
        run.child(f"{label}_assemble", ["assemble", "--label", label, "--fold-list", ",".join(map(str, folds))])
    for label in ("control", "variant"):
        run.child(f"v3rank_{label}", ["v3rank", "--label", label])
    rep["wall_s"] = round(time.time() - T0, 1)
    rep = finalize(a, rep)
    print("JUDGE_JOINTMOL_DONE", json.dumps(dict(decision=rep["decision"]["decision"]), ensure_ascii=False), flush=True)
    return 0


def trial(a):
    """1 fold だけ（本番と同じ rounds・seeds）。秒と peak footprint を trial_report.json に。rr は計算しない。"""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = dict(issue=399, kind="trial (1 fold, no rr)", judge_sha256=sha256_file(__file__), children=[],
               started=time.strftime("%F %T"))
    rep["inputs"] = check_inputs(a, a.smoke, need_v3=False)
    rep["npz_counts"] = rep["inputs"]["npz_counts"]
    T0 = time.time()
    Runner(a, rep).child(f"{a.label}_fold{a.k}", ["fold", "--label", a.label, "--k", str(a.k)])
    rep["wall_s"] = round(time.time() - T0, 1)
    write_json(out / "trial_report.json", rep)
    print("TRIAL_DONE", json.dumps(rep["children"], ensure_ascii=False), flush=True)
    return 0


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["judge", "trial", "fold", "assemble", "v3rank"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cv-arm", default=str(DEFAULTS["cv_arm"]))
    ap.add_argument("--v3-arm", default=str(DEFAULTS["v3_arm"]))
    ap.add_argument("--jm-cv", default=str(DEFAULTS["jm_cv"]))
    ap.add_argument("--jm-v3", default=str(DEFAULTS["jm_v3"]))
    ap.add_argument("--structs", default=str(STRUCTS))
    ap.add_argument("--folds", default=str(FOLDS))
    ap.add_argument("--truth-dir", default=str(TRUTH_DIR))
    ap.add_argument("--required-sets", default=str(R.REQUIRED_SETS))
    ap.add_argument("--v4b-json", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="rounds 2・seed 1 本・入力の数を確かめない（試験用）")
    ap.add_argument("--label", choices=["control", "variant"], default="variant")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--fold-list")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    assert a.threads == 4 or a.smoke
    if a.smoke:
        guard_smoke(a)
    return dict(judge=parent, trial=trial, fold=child_fold, assemble=child_assemble, v3rank=child_v3rank)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
