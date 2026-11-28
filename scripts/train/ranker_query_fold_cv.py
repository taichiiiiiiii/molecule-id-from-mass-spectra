"""照会構造の fold で分けたランカー CV（#333、#315 指摘 1）。

v4b の LightGBM（lambdarank）を、TC 段 1 の rows（`rows_*.npz` + `_meta.parquet`）と任意の段 2 の族で学び直し、
照会構造の fold（`fold_identity`、rk_f* と同じ割り方）の外の MRR@25 で測る。

  cv:      python scripts/train/ranker_query_fold_cv.py cv --rows <dir or rows_*.npz ...> --out <dir>
           [--family-dir <fe_v4 の族の親 dir> --fams derivation,frag2,... --only docs/.../v4b_only.txt]
  compare: python scripts/train/ranker_query_fold_cv.py compare --a <cv_a>/per_query.csv --b <cv_b>/per_query.csv --out <json>

決まり（変えない）:
- ハイパラは v4b の `ranker_v4b.json`（TC fe_v4/train_v4_ranker.py が書いた記録、sha256 固定）から読むだけ。
  コードの定数と一致することを assert する。
- rr の定義は TC `fe_v4/evalfe.py` の `rr_groups` と同じ（同点は中央の順位、25 位より下は 0、正解の無い群は 0）。
- 学習は TC と同じく正解のある群だけ。群の中の行は seed 0 で混ぜてから学習（RankerBag.fit と同じ）。
- fold k の照会は、fold k を外して学習したモデルでだけ採点する（assert）。
- 型と組の一覧は `docs/research/fpnet-v2-required-sets.json` から読む。1 つでも件数 0 なら status=incomplete で判定しない。
- L13 の点検（正解の行の lib_max の分布、≥ 0.99 の割合）は記録だけ。値で列を選ばない。
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V4B_JSON = ROOT / "docs/research/v4b/ranker_v4b.json"
V4B_JSON_SHA256 = "739825276686cf4d40937f3704e37dd5742f17f871fdf06f71b21afd6e2ea9ef"
REQUIRED_SETS = ROOT / "docs/research/fpnet-v2-required-sets.json"
STRUCTS = ROOT / "data/ext/v4g/casmi26-v2-pool/train_structs.parquet"
FOLDS = ROOT / "data/ext/panel/casmi26-identity-disjoint-validation-folds/structures.parquet"

# TC fe_v4/train_v4_ranker.py の params（--lr 0.03 --threads 12 で起動したときの値）。ranker_v4b.json と一致すること。
V4B_PARAMS = {'objective': 'lambdarank', 'metric': 'None', 'learning_rate': 0.03, 'num_leaves': 63, 'min_data_in_leaf': 40,
              'feature_fraction': 0.7, 'bagging_fraction': 0.8, 'bagging_freq': 1, 'lambda_l2': 1.0, 'max_depth': -1,
              'lambdarank_truncation_level': 30, 'label_gain': [0, 1], 'verbose': -1, 'num_threads': 12}
V4B_ROUNDS = 500
V4B_SEEDS = (0, 1, 2, 3)
TOPK = 25
LIB_EXACT = 0.99


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- hyperparameters
def load_v4b_hparams(path=None, expect_sha256=None):
    """ranker_v4b.json の params・rounds・seeds を読み、コードの定数と一致することを assert して返す。"""
    path = Path(path) if path is not None else V4B_JSON
    expect = V4B_JSON_SHA256 if expect_sha256 is None else expect_sha256
    if expect:
        got = sha256_file(path)
        assert got == expect, f"ranker_v4b.json sha256 {got} != {expect}"
    j = json.load(open(path))
    params, rounds = dict(j["params"]), int(j["rounds"])
    seeds = tuple(int(s) for s in str(j["seeds"]).split(","))
    assert params == V4B_PARAMS, f"params differ from v4b: {params} vs {V4B_PARAMS}"
    assert rounds == V4B_ROUNDS, rounds
    assert seeds == V4B_SEEDS, seeds
    return params, rounds, seeds


# ---------------------------------------------------------------- metric
def rr_groups(score, y, starts, ends, topk=TOPK):
    """TC evalfe.rr_groups と同じ: 同点は中央の順位、topk より下は 0、正解の無い群は 0。"""
    out = np.zeros(len(starts))
    for i, (a, b) in enumerate(zip(starts, ends)):
        ys = y[a:b]
        if len(ys) == 0 or ys.max() <= 0:
            continue
        ss = score[a:b]
        ts = ss[ys > 0].max()
        r = 1 + (ss > ts).sum() + 0.5 * ((ss == ts).sum() - 1)
        out[i] = 1.0 / r if r <= topk else 0.0
    return out


def group_bounds(g):
    g = np.asarray(g)
    assert np.all(g[1:] >= g[:-1]), "rows must be sorted by group"
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)]
    return g[starts], starts, ends


def shuffle_within_groups(g, seed=0):
    """TC engine_v6 casmi.ranker.shuffle_within_groups と同じ（g が昇順のとき）。"""
    rng = np.random.default_rng(seed)
    return np.lexsort((rng.random(len(g)), g))


# ---------------------------------------------------------------- data
def load_rows(paths, family_dir=None, fams=(), only=None):
    """rows_*.npz（+ _meta.parquet）を読み、ug = shard*10_000_000 + gid で並べた (X, y, ug, names, meta) を返す。"""
    files = []
    for p in paths:
        p = Path(p)
        files += sorted(p.glob("rows_*_p[0-9][0-9][0-9].npz")) + sorted(p.glob("rows_[0-9]*.npz")) if p.is_dir() else [p]
    files = sorted(set(f for f in files if not str(f).endswith("_meta.parquet")))
    assert files, f"no rows files in {paths}"
    Xs, ys, us, metas, names = [], [], [], [], None
    for f in files:
        z = np.load(f, allow_pickle=True)
        nm = [str(x) for x in z["features"]]
        names = names or nm
        assert nm == names, f
        m = pd.read_parquet(str(f).replace(".npz", "_meta.parquet"))
        shard = int(m["shard"].iloc[0]) if "shard" in m else 0
        g = z["g"].astype(np.int64)
        u = shard * 10_000_000 + g
        Xs.append(z["X"]); ys.append(z["y"]); us.append(u)
        m = m.copy(); m["ug"] = shard * 10_000_000 + m["gid"].astype(np.int64)
        metas.append(m)
    X = np.concatenate(Xs).astype(np.float32); y = np.concatenate(ys).astype(np.float32); ug = np.concatenate(us)
    meta = pd.concat(metas, ignore_index=True)
    assert meta.ug.is_unique
    o = np.argsort(ug, kind="mergesort"); X, y, ug = X[o], y[o], ug[o]
    if fams:
        cols, fn = family_columns(ug, family_dir, fams, only)
        X = np.concatenate([X, cols], 1); names = names + fn
    meta = meta.set_index("ug").sort_index()
    gu, st, en = group_bounds(ug)
    assert np.array_equal(gu, meta.index.values), "meta / rows groups differ"
    assert np.array_equal(en - st, meta.n_cand.values), "n_cand differs from rows"
    return X, y, ug, names, meta


def load_family(fdir):
    """TC evalfe.load_family と同じ形式（npz: names, n, ug, F）。"""
    d, names = {}, None
    for f in sorted(glob.glob(f"{fdir}/*.npz")):
        z = np.load(f, allow_pickle=True)
        nm = [str(x) for x in z["names"]]
        names = names or nm
        assert nm == names, f
        off = np.r_[0, np.cumsum(z["n"])]
        for i, u in enumerate(z["ug"]):
            d[int(u)] = z["F"][off[i]:off[i + 1]]
    return d, names or []


def family_columns(ug, family_dir, fams, only=None):
    """TC train_v4_ranker.py と同じ列の選び方（--only は 'fam:feat' か 'feat'）と名前 '<fam>__<feat>'。"""
    only = set(only or ())
    gu, st, en = group_bounds(ug)
    blocks, names = [], []
    for f in fams:
        d, nm = load_family(os.path.join(family_dir, f))
        sel = [j for j, n in enumerate(nm) if not only or f"{f}:{n}" in only or n in only]
        missing = [int(u) for u in gu if int(u) not in d]
        assert not missing, f"family {f} lacks {len(missing)} groups"
        blocks.append(np.concatenate([d[int(u)][:, sel] for u in gu]).astype(np.float32))
        names += [f"{f}__{nm[j]}" for j in sel]
    return np.concatenate(blocks, 1), names


def attach_folds(meta, structs_path=STRUCTS, folds_path=FOLDS):
    """sid → train_structs.inchikey14 → structures.parquet の fold_identity（inchikey14 で重複を除いてから）。"""
    st = pd.read_parquet(structs_path, columns=["sid", "inchikey14", "key"])
    fo = pd.read_parquet(folds_path, columns=["inchikey14", "fold_identity"])
    per = fo.groupby("inchikey14").fold_identity.nunique()
    assert (per == 1).all(), "an inchikey14 has two folds"
    fo = fo.drop_duplicates("inchikey14").set_index("inchikey14").fold_identity
    s2k = st.set_index("sid").inchikey14
    s2c = st.set_index("sid").key
    m = meta.copy()
    m["inchikey14"] = m.sid.map(s2k)
    m["canon_key"] = m.sid.map(s2c)
    m["cv_fold"] = m.inchikey14.map(fo)
    assert m.cv_fold.notna().all(), f"{int(m.cv_fold.isna().sum())} queries without fold_identity"
    m["cv_fold"] = m.cv_fold.astype(int)
    # 同じ正準の鍵の構造が 2 つの fold にまたがらないこと（またがると fold の外の学習に正解の別名が入る）
    kk = m.groupby("canon_key").cv_fold.nunique()
    assert (kk == 1).all(), f"canonical key spans folds: {list(kk[kk > 1].index[:5])}"
    return m


# ---------------------------------------------------------------- CV
def fit_bag(X, y, g, params, rounds, seeds, names):
    import lightgbm as lgb
    o = shuffle_within_groups(g, 0)
    X, y, g = X[o], y[o], g[o]
    _, st, en = group_bounds(g)
    boosters = []
    for s in seeds:
        p = dict(params); p["seed"] = s; p["bagging_seed"] = s; p["feature_fraction_seed"] = s
        ds = lgb.Dataset(X, label=y, group=en - st, feature_name=list(names), free_raw_data=False)
        boosters.append(lgb.train(p, ds, num_boost_round=rounds))
    return boosters


def predict_bag(boosters, X, threads):
    return np.mean([b.predict(X, num_threads=threads) for b in boosters], axis=0)


def run_cv(X, y, ug, names, meta, params, rounds, seeds, fit=fit_bag, predict=predict_bag):
    """fold ごとに fold の外の構造だけで学習し、fold の中の照会を採点する。照会ごとの表と記録を返す。"""
    gu, st, en = group_bounds(ug)
    gfold = meta.loc[gu, "cv_fold"].values
    gsid = meta.loc[gu, "sid"].values
    has_truth = np.array([y[a:b].max() > 0 for a, b in zip(st, en)])
    row_fold = np.repeat(gfold, en - st)
    score = np.full(len(y), np.nan)
    scored_by = np.full(len(gu), -1)
    log = []
    for k in sorted(np.unique(gfold)):
        tr_g = (gfold != k) & has_truth
        te_g = gfold == k
        train_sids = set(gsid[tr_g]); test_sids = set(gsid[te_g])
        assert not (train_sids & test_sids), "a structure is on both sides"
        tr_keys = set(meta.loc[gu[tr_g], "canon_key"]); te_keys = set(meta.loc[gu[te_g], "canon_key"])
        assert not (tr_keys & te_keys), "a canonical key is on both sides"
        tr = np.repeat(tr_g, en - st); te = row_fold == k
        assert not (tr & te).any()
        assert tr.any(), f"fold {k}: no training groups"
        bag = fit(X[tr], y[tr], ug[tr], params, rounds, seeds, names)
        assert np.isnan(score[te]).all(), "query scored twice"
        score[te] = predict(bag, X[te], params.get("num_threads", 6))
        scored_by[te_g] = k
        log.append(dict(fold=int(k), n_train_groups=int(tr_g.sum()), n_train_structs=len(train_sids),
                        n_test_groups=int(te_g.sum()), n_test_structs=len(test_sids)))
    assert np.isfinite(score).all(), "every row must get an out-of-fold score"
    assert np.array_equal(scored_by, gfold), "each query must be scored only by the model that excluded its fold"
    rr = rr_groups(score, y, st, en)
    pq = meta.loc[gu, ["sid", "fold", "regime", "qlib", "cv_fold", "has_truth", "n_cand"]].copy()
    pq.insert(0, "ug", gu)
    pq["rr"] = rr
    pq["truth_lib_max"] = truth_lib_max(X, y, st, en, names)
    return pq, log, score


def truth_lib_max(X, y, st, en, names, col="lib_max"):
    if col not in names:
        return np.full(len(st), np.nan)
    j = names.index(col)
    out = np.full(len(st), np.nan)
    for i, (a, b) in enumerate(zip(st, en)):
        t = y[a:b] > 0
        if t.any():
            out[i] = float(X[a:b][t, j].max())
    return out


def load_required(path=REQUIRED_SETS):
    j = json.load(open(path))
    types = list(j["types"]["values"]); combos = list(j["answer_source_x_reference"]["values"])
    req = list(j["required_sets"])
    assert set(req) == set(types) | set(combos), "required_sets must be types + combos"
    return dict(types=types, combos=combos, required=req, type_col=j["types"]["column"],
                combo_col=j["answer_source_x_reference"]["column"], rule=j["rule"])


def set_masks(pq, spec):
    """必要な集合ごとの照会の mask。型は fold 列、組は regime 列。"""
    out = {}
    for t in spec["types"]:
        out[t] = (pq[spec["type_col"]] == t).values
    for c in spec["combos"]:
        out[c] = (pq[spec["combo_col"]] == c).values
    return out


def lib_exact_summary(pq, masks):
    res = {}
    for name, mk in [("all", np.ones(len(pq), bool))] + list(masks.items()):
        v = pq.loc[mk, "truth_lib_max"].dropna().values
        if len(v) == 0:
            res[name] = dict(n_truth=0)
            continue
        res[name] = dict(n_truth=int(len(v)), frac_ge_0_99=float((v >= LIB_EXACT).mean()), n_ge_0_99=int((v >= LIB_EXACT).sum()),
                         quantiles={q: float(np.quantile(v, q)) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)})
    return res


def summarize(pq, spec):
    masks = set_masks(pq, spec)
    sets = {}
    for name in spec["required"]:
        mk = masks[name]
        if mk.sum() == 0:
            sets[name] = dict(n_queries=0, n_structs=0, mrr=None, status="absent",
                              reason=f"rows に {name} の照会が無い（列 {spec['type_col'] if name in spec['types'] else spec['combo_col']}）")
        else:
            sets[name] = dict(n_queries=int(mk.sum()), n_structs=int(pq.loc[mk, "sid"].nunique()), mrr=float(pq.loc[mk, "rr"].mean()),
                              status="ok")
    folds = {int(k): dict(n_queries=int(len(d)), n_structs=int(d.sid.nunique()), mrr=float(d.rr.mean()))
             for k, d in pq.groupby("cv_fold")}
    missing = [n for n in spec["required"] if sets[n]["n_queries"] == 0]
    return dict(status="incomplete" if missing else "complete", missing_sets=missing,
                overall=dict(n_queries=int(len(pq)), n_structs=int(pq.sid.nunique()), mrr=float(pq.rr.mean())),
                per_fold=folds, per_set=sets, l13_truth_lib_max=lib_exact_summary(pq, masks),
                l13_note="記録だけ。値で列を選ばない。見える test は 400/400 が完全一致（#311）",
                scope_note="fold の外なのはランカーの段だけ。段 1・2 の特徴を作るモデル（FPNet のバンク、model views）の学習の分け方は rows の作り方で決まる")


# ---------------------------------------------------------------- compare (paired bootstrap)
def paired_bootstrap(pa, pb, spec, reps=2000, seed=0):
    """Δ = b − a の照会ごとの rr を構造（sid）単位で復元抽出。必要な集合ごとの 95% 区間と判定。"""
    key = ["ug", "sid", "regime", "qlib"]
    a = pa.set_index(key).sort_index(); b = pb.set_index(key).sort_index()
    assert a.index.equals(b.index), "the two tables must hold the same queries"
    assert (a.fold.values == b.fold.values).all() and (a.cv_fold.values == b.cv_fold.values).all()
    d = a.reset_index()[["sid", "fold", "regime"]].copy()
    d["delta"] = b.rr.values - a.rr.values
    masks = set_masks(d, spec)
    rng = np.random.default_rng(seed)
    res = {}
    for name in spec["required"]:
        mk = masks[name]
        if mk.sum() == 0:
            res[name] = dict(n_queries=0, status="absent")
            continue
        sub = d[mk]
        per = sub.groupby("sid").delta.agg(["sum", "count"])
        s, c = per["sum"].values, per["count"].values
        n = len(per)
        idx = rng.integers(0, n, size=(reps, n))
        boot = s[idx].sum(1) / c[idx].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res[name] = dict(n_queries=int(mk.sum()), n_structs=int(n), delta=float(sub.delta.mean()), lo=float(lo), hi=float(hi),
                         status="ok")
    missing = [n for n in spec["required"] if res[n]["status"] != "ok"]
    rule = spec["rule"]
    if missing:
        verdict = dict(status="incomplete", decision=None, missing_sets=missing, note="必要な集合が欠けているので判定しない（不採用扱い）")
    else:
        ok_all = all(res[n]["lo"] >= rule["gate_lower_bound_all"] for n in spec["required"])
        any_pos = any(res[n]["lo"] > rule["require_any_lower_bound_gt"] for n in spec["required"])
        verdict = dict(status="complete", decision="adopt" if (ok_all and any_pos) else "reject", missing_sets=[])
    return dict(per_set=res, verdict=verdict, reps=reps, seed=seed)


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cv")
    c.add_argument("--rows", nargs="+", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--family-dir", default=None)
    c.add_argument("--fams", default="")
    c.add_argument("--only", default=None, help="v4b_only.txt のような 'fam:feat' のカンマ区切りのファイル")
    c.add_argument("--required-sets", default=str(REQUIRED_SETS))
    c.add_argument("--v4b-json", default=str(V4B_JSON))
    c.add_argument("--label", default="")
    c.add_argument("--allow-non-v4b-features", action="store_true", help="族ありで v4b の 160 列と違う並びを許す（記録用）")
    k = sub.add_parser("compare")
    k.add_argument("--a", required=True); k.add_argument("--b", required=True); k.add_argument("--out", required=True)
    k.add_argument("--required-sets", default=str(REQUIRED_SETS))
    a = ap.parse_args(argv)
    spec = load_required(a.required_sets)
    if a.cmd == "compare":
        pa, pb = pd.read_csv(a.a), pd.read_csv(a.b)
        res = paired_bootstrap(pa, pb, spec, reps=2000, seed=0)
        res.update(a=a.a, b=a.b, a_sha256=sha256_file(a.a), b_sha256=sha256_file(a.b))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
        print(json.dumps(res["verdict"], ensure_ascii=False))
        return res
    params, rounds, seeds = load_v4b_hparams(a.v4b_json)
    fams = [f for f in a.fams.split(",") if f]
    only = None
    if a.only:
        only = [x.strip() for x in Path(a.only).read_text().replace("\n", ",").split(",") if x.strip()]
    X, y, ug, names, meta = load_rows(a.rows, a.family_dir, fams, only)
    if fams and not a.allow_non_v4b_features:
        v4b_features = json.load(open(a.v4b_json))["features"]
        assert names == v4b_features, "feature layout differs from ranker_v4b.json features (pass the v4b --fams/--only)"
    meta = attach_folds(meta)
    pq, log, _ = run_cv(X, y, ug, names, meta, params, rounds, seeds)
    rep = summarize(pq, spec)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pq.to_csv(out / "per_query.csv", index=False)
    rows_files = sorted(set(str(p) for p in a.rows))
    rep.update(label=a.label, folds_log=log, n_rows=int(len(y)), n_features=len(names), fams=fams,
               params=params, rounds=rounds, seeds=list(seeds), v4b_json_sha256=sha256_file(a.v4b_json),
               rows_inputs=rows_files, per_query_sha256=sha256_file(out / "per_query.csv"))
    json.dump(rep, open(out / "report.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(dict(status=rep["status"], missing=rep["missing_sets"], overall=rep["overall"]), ensure_ascii=False))
    return rep


if __name__ == "__main__":
    main()
