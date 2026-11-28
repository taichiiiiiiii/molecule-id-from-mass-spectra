#!/usr/bin/env python3
"""F2-0: 版 A の np 群 7 列の「天然物らしい＝偽物」の近道の点検（Issue #310、計画 2026-11-29 夜の項目 3）。

定義は #310 の本文（計算の前に固定）のとおり。この結果でしきい値・列の選び方を変えない。

- 表 = exp016〜018 の表（dev_b8_cc_gl2_n1、rows all）、評価の分子 = meta の eval_molecules（msg0_eval、3,373 分子）
- (a) 型ごとに、正解の行・偽物の行の np_score の中央値と 90% 点（has_np = 1 の行だけ、numpy の既定の線形補間）、
  分子ごとの偽物の 90% 点の分子をまたいだ中央値、has_np = 0 の行の数
- (b) 正解の行（ラベル 1）のうち has_np = 1 の行の np_score を、同じ分子の has_np = 1 の偽物の行の np_score の
  90% 点に置き換える。has_np は変えない。has_np = 0 の正解の行・has_np = 1 の偽物の無い分子は置き換えない（数を記録）。
  置き換えた分子では相対の 5 列を relativize.py の式で群 (set, molecule_id) の全部の行から作り直す。
  exp016〜018 の各 fold のモデル（OOF の組）で点を付け直し、型ごとの top-1（rr = 1 の割合）と MRR@25 の前後
- (c) np 群 7 列を抜いた exp025〜027 と exp016〜018 の 3 seed 平均の差（feature_groups.seed_mean_compare）
- 読み方・扱い（decide）: 型 a・c・d・e のどれかで (b) の top-1 の 3 seed 平均の変化 ≤ −0.05 → 近道あり。
  近道あり かつ (c) が 5 型すべてで ≥ −0.02 → 抜く。近道あり かつ どれかが < −0.02 → 抜かずリスクとして記録。
  近道なし → 残す

    python scripts/research/np_shortcut.py --part b --out outputs/local_eval/np_shortcut/counterfactual.json
    python scripts/research/np_shortcut.py --part c --b-json outputs/local_eval/np_shortcut/counterfactual.json \\
        --out outputs/local_eval/np_shortcut/np_shortcut.json
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/validate"))
sys.path.insert(0, str(ROOT / "scripts/ranker"))
sys.path.insert(0, str(ROOT / "scripts/features"))
import relativize as RZ  # noqa: E402
from lambdarank_oof import FOLDS, ID_COLS, group_ids, load_truth, make_labels, read_molecule_list  # noqa: E402

NP = "np_score"
HAS = "has_np"
REL = tuple(f"{NP}_{s}" for s in RZ.SUFFIXES)
NP_GROUP = (NP, HAS) + REL          # 抜く 7 列（(c)）
Q = 0.9
TYPES = ("a", "b", "c", "d", "e")
READ_TYPES = ("a", "c", "d", "e")   # 読み方に使う型
SHORTCUT_DROP = -0.05               # (b) の top-1 の 3 seed 平均の変化がこれ以下なら近道あり
ABLATION_GATE = -0.02               # (c) の差の点推定がすべてこれ以上なら抜く
LAMBDA = ROOT / "outputs/local_eval/ranker/lambdarank"
EXPS_A = ("exp016", "exp017", "exp018")
EXPS_C = ("exp025", "exp026", "exp027")
TOL = 1e-9


def recompute_relative(df: pd.DataFrame, mask_groups: np.ndarray | None = None) -> pd.DataFrame:
    """np_score の相対の 5 列を群 (set, molecule_id) ごとに作り直した写し。mask_groups（行の bool）の行を含む群だけ。"""
    out = df.copy()
    g = group_ids(df)
    vals = df[NP].to_numpy(np.float64)
    cols = {c: out[c].to_numpy(np.float64).copy() for c in REL}
    targets = set(g[mask_groups]) if mask_groups is not None else None
    for gid, idx in pd.Series(np.arange(len(df))).groupby(g, sort=False).indices.items():
        if targets is not None and gid not in targets:
            continue
        r = RZ.relativize(vals[idx])
        for s in RZ.SUFFIXES:
            cols[f"{NP}_{s}"][idx] = r[s]
    for c, v in cols.items():
        out[c] = v
    return out


def replace_truth_np(df: pd.DataFrame, y: np.ndarray, q: float = Q):
    """正解の行（has_np = 1）の np_score を同じ分子の has_np = 1 の偽物の行の q 分位に置き換え、相対の列を作り直した写し。
    戻り値: (写し, 型ごとの数の dict)。"""
    g = group_ids(df)
    has = df[HAS].to_numpy() == 1
    typ = df["type"].astype(str).to_numpy()
    vals = df[NP].to_numpy(np.float64).copy()
    changed = np.zeros(len(df), bool)
    cnt = {t: dict(n_truth_rows=0, n_truth_rows_has_np0=0, n_truth_rows_replaced=0, n_molecules_with_truth=0,
                   n_molecules_without_np_decoy=0, n_rows_up=0, n_rows_down=0, n_rows_equal=0) for t in TYPES}
    for gid, idx in pd.Series(np.arange(len(df))).groupby(g, sort=False).indices.items():
        pos = idx[y[idx] == 1]
        if len(pos) == 0:
            continue
        c = cnt[typ[idx[0]]]
        c["n_molecules_with_truth"] += 1
        c["n_truth_rows"] += len(pos)
        pos_np = pos[has[pos]]
        c["n_truth_rows_has_np0"] += len(pos) - len(pos_np)
        if len(pos_np) == 0:
            continue
        neg = idx[(y[idx] == 0) & has[idx]]
        if len(neg) == 0:
            c["n_molecules_without_np_decoy"] += 1
            continue
        v = float(np.quantile(vals[neg], q))
        old = vals[pos_np]
        c["n_rows_up"] += int((v > old).sum())
        c["n_rows_down"] += int((v < old).sum())
        c["n_rows_equal"] += int((v == old).sum())
        vals[pos_np] = v
        changed[pos_np] = True
        c["n_truth_rows_replaced"] += len(pos_np)
    out = df.copy()
    out[NP] = vals
    out = recompute_relative(out, changed) if changed.any() else out
    return out, cnt


def distribution(df: pd.DataFrame, y: np.ndarray, q: float = Q) -> dict:
    """(a): 型ごとの正解・偽物の np_score の中央値と q 分位（has_np = 1 の行）と、分子ごとの偽物の q 分位の中央値。"""
    has = df[HAS].to_numpy() == 1
    typ = df["type"].astype(str).to_numpy()
    v = df[NP].to_numpy(np.float64)
    g = group_ids(df)
    out = {}
    for t in TYPES:
        m = typ == t
        r = {}
        for name, sel in (("truth", m & (y == 1)), ("decoy", m & (y == 0))):
            s = sel & has
            r[name] = dict(n_rows_has_np1=int(s.sum()), n_rows_has_np0=int((sel & ~has).sum()),
                           median=float(np.median(v[s])) if s.any() else None,
                           q90=float(np.quantile(v[s], q)) if s.any() else None)
        sel = m & (y == 0) & has
        per = pd.Series(v[sel]).groupby(g[sel]).quantile(q) if sel.any() else pd.Series(dtype=float)
        r["decoy_q90_per_molecule"] = dict(n_molecules=int(len(per)),
                                           median_across_molecules=float(per.median()) if len(per) else None)
        out[t] = r
    return out


def predict_by_fold(df: pd.DataFrame, models: dict, features) -> np.ndarray:
    X = df[list(features)].to_numpy(dtype=np.float64)
    qf = df["query_fold"].to_numpy()
    s = np.full(len(df), np.nan)
    for k, bst in models.items():
        m = qf == k
        if m.any():
            s[m] = bst.predict(X[m])
    if not np.isfinite(s).all():
        raise RuntimeError("点の無い行・有限でない点がある")
    return s


def rr_by_molecule(df: pd.DataFrame, score: np.ndarray, truth: dict) -> dict:
    from evaluate import per_molecule_rr, ranked_lists
    oof = df[["set", "molecule_id", "cand_key", "cand_smiles"]].copy()
    oof["row"] = np.arange(len(df))
    oof["score"] = score
    lists = ranked_lists(oof)
    tt = {(s, m): truth[f"{s}\t{m}"] for s, m in lists}
    return per_molecule_rr(lists, tt)


def summarize_b(per_seed: list[dict], mol_type: dict, with_truth: set) -> dict:
    """per_seed: [{'rr0': {mol: rr}, 'rr1': {...}}] → 型ごとの top-1・MRR の前後（seed ごと・平均）と変化の区間。"""
    from evaluate import paired_bootstrap
    mols = sorted(mol_type)
    out = {}
    for t in TYPES:
        for denom, ms in (("all", [m for m in mols if mol_type[m] == t]),
                          ("with_truth_row", [m for m in mols if mol_type[m] == t and m in with_truth])):
            if not ms:
                raise RuntimeError(f"型 {t} の分子が無い（{denom}）")
            r = {"n": len(ms)}
            for met, f in (("top1", lambda x: float(x == 1.0)), ("mrr", float)):
                b = np.array([[f(s["rr0"][m]) for m in ms] for s in per_seed])   # (seed, n)
                a = np.array([[f(s["rr1"][m]) for m in ms] for s in per_seed])
                lo, hi = paired_bootstrap(a.mean(axis=0), b.mean(axis=0))
                r[met] = dict(before_by_seed=b.mean(axis=1).tolist(), after_by_seed=a.mean(axis=1).tolist(),
                              before_mean=float(b.mean()), after_mean=float(a.mean()),
                              delta_mean=float(a.mean() - b.mean()), lo=lo, hi=hi)
            r["n_top1_lost_by_seed"] = [int(sum(s["rr0"][m] == 1.0 and s["rr1"][m] != 1.0 for m in ms)) for s in per_seed]
            r["n_top1_gained_by_seed"] = [int(sum(s["rr0"][m] != 1.0 and s["rr1"][m] == 1.0 for m in ms)) for s in per_seed]
            out.setdefault(t, {})[denom] = r
    return out


def decide(b_types: dict, c_types: dict) -> dict:
    """#310 の読み方と扱い。b_types: 型 → {'all': {'top1': {'delta_mean'}}}、c_types: 型 → {'delta'}（丸める前）。"""
    drops = {t: float(b_types[t]["all"]["top1"]["delta_mean"]) for t in READ_TYPES}
    shortcut = any(d <= SHORTCUT_DROP for d in drops.values())
    c_delta = {t: float(c_types[t]["delta"]) for t in TYPES}
    c_ok = all(d >= ABLATION_GATE for d in c_delta.values())
    if shortcut and c_ok:
        action = "drop"            # np 群を版 A から抜く
    elif shortcut:
        action = "keep_record_risk"   # 抜かず、リスクとして #195・12/5 の規則の下書きに
    else:
        action = "keep"
    return dict(shortcut=shortcut, top1_delta_read_types=drops, shortcut_threshold=SHORTCUT_DROP,
                ablation_delta=c_delta, ablation_gate=ABLATION_GATE, ablation_all_ge_gate=c_ok, action=action,
                type_b_ablation_negative=c_delta["b"] < 0)


def run_b(eval_root: Path) -> dict:
    import lightgbm as lgb
    metas = [json.loads((LAMBDA / e / "meta.json").read_text()) for e in EXPS_A]
    m0 = metas[0]
    for m in metas:
        for k in ("table", "table_sha256", "features_sha256", "rows"):
            if m[k] != m0[k]:
                raise RuntimeError(f"{k} が 3 本で違う")
        if m["eval_molecules"]["sha256"] != m0["eval_molecules"]["sha256"]:
            raise RuntimeError("評価の一覧が 3 本で違う")
    feats = m0["features"] if isinstance(m0["features"], list) else ast.literal_eval(m0["features"])
    if not set(NP_GROUP) <= set(feats):
        raise RuntimeError("np 群の列が特徴に無い")
    from lambdarank_oof import sha256_file
    if m0["rows"] != "all" or sha256_file(Path(m0["table"])) != m0["table_sha256"]:
        raise RuntimeError("表が当てはめの時と違う、または rows all でない")
    df = pd.read_parquet(m0["table"], columns=list(dict.fromkeys(list(ID_COLS) + list(feats))))
    if len(df) != m0["n_rows"]:
        raise RuntimeError("行数が meta と違う")
    eval_ids, rec = read_molecule_list(Path(m0["eval_molecules"]["path"]))
    if rec["sha256"] != m0["eval_molecules"]["sha256"]:
        raise RuntimeError("評価の一覧が当てはめの時と違う")
    g_all = group_ids(df)
    in_eval = pd.Series(g_all).isin(eval_ids).to_numpy()
    rows_eval = np.flatnonzero(in_eval)
    sub = df.iloc[rows_eval].reset_index(drop=True)
    truth_all = load_truth(df, eval_root)
    truth = {k: v for k, v in truth_all.items() if k in eval_ids}
    y = make_labels(sub, truth)
    # 元の値のまま作り直した相対の列が表の列と一致すること
    re0 = recompute_relative(sub)
    rel_maxdiff = {c: float(np.max(np.abs(re0[c].to_numpy(np.float64) - sub[c].to_numpy(np.float64)))) for c in REL}
    if max(rel_maxdiff.values()) > TOL:
        raise RuntimeError(f"相対の列が表と一致しない: {rel_maxdiff}")
    cf, counts = replace_truth_np(sub, y)
    other = [c for c in sub.columns if c not in (NP,) + REL]
    for c in other:
        if not sub[c].equals(cf[c]):
            raise RuntimeError(f"変えないはずの列が変わった: {c}")
    np_changed = sub[NP].to_numpy() != cf[NP].to_numpy()
    if (np_changed & (y != 1)).any():
        raise RuntimeError("正解でない行の np_score が変わった")
    g = group_ids(sub)
    mol_type = {tuple(k.split("\t")): t for k, t in zip(g, sub["type"].astype(str))}
    if len(mol_type) != len(eval_ids):
        raise RuntimeError(f"評価の分子 {len(eval_ids)} と行のある分子 {len(mol_type)} が違う")
    with_truth = {tuple(k.split("\t")) for k in pd.unique(g[y == 1])}
    per_seed, oof_ok = [], {}
    for e, m in zip(EXPS_A, metas):
        d = LAMBDA / e
        models = {k: lgb.Booster(model_file=str(d / f"model_fold{k}.txt")) for k in FOLDS}
        for k, b in models.items():
            if list(b.feature_name()) != list(feats):
                raise RuntimeError(f"{e} fold {k}: モデルの特徴の一覧が meta と違う")
        s0 = predict_by_fold(sub, models, feats)
        oof = pd.read_parquet(d / "oof.parquet", columns=["row", "set", "molecule_id", "score"])
        o = oof.iloc[rows_eval]
        if not ((o["set"].to_numpy() == sub["set"].to_numpy()).all()
                and (o["molecule_id"].astype(str).to_numpy() == sub["molecule_id"].astype(str).to_numpy()).all()):
            raise RuntimeError(f"{e}: oof.parquet の行の並びが表と違う")
        diff = float(np.max(np.abs(o["score"].to_numpy() - s0)))
        if diff > TOL:
            raise RuntimeError(f"{e}: 出し直した点が oof.parquet と一致しない（{diff}）")
        oof_ok[e] = diff
        s1 = predict_by_fold(cf, models, feats)
        per_seed.append(dict(rr0=rr_by_molecule(sub, s0, truth), rr1=rr_by_molecule(cf, s1, truth)))
    return dict(issue=310, part="b", table=m0["table"], table_sha256=m0["table_sha256"],
                features_sha256=m0["features_sha256"], exps=list(EXPS_A), eval_molecules=rec, q=Q,
                oof_reproduced_maxdiff=oof_ok, relative_reproduced_maxdiff=rel_maxdiff, n_eval_rows=int(len(sub)),
                n_pos_rows=int(y.sum()), distribution_a=distribution(sub, y), replace_counts=counts,
                counterfactual=summarize_b(per_seed, mol_type, with_truth),
                note="定義は #310 の本文（計算の前に固定）。holdout は読んでいない")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("b", "c"), required=True)
    ap.add_argument("--eval-root", default=str(ROOT / "outputs/local_eval"))
    ap.add_argument("--b-json", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.part == "b":
        res = run_b(Path(a.eval_root))
    else:
        from feature_groups import seed_mean_compare
        b = json.loads(Path(a.b_json).read_text())
        c = seed_mean_compare([LAMBDA / e for e in EXPS_C], [LAMBDA / e for e in EXPS_A])
        for e in EXPS_C:
            m = json.loads((LAMBDA / e / "meta.json").read_text())
            if sorted(set(m["exclude_features"]) - {"prior_unverified_pop"}) != sorted(NP_GROUP):
                raise RuntimeError(f"{e}: 外した列が np 群 7 列でない")
        res = dict(issue=310, part="b+c", b=b, c_ablation=c, decision=decide(b["counterfactual"], c["types"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res.get("decision", res.get("counterfactual")), indent=1, ensure_ascii=False)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
