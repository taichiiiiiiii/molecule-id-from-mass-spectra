#!/usr/bin/env python3
"""Issue #352: 版 1 の段 3（v4b LightGBM）の 7 番目の族 `ownsc`（自前スコアラーの点）の定義の 1 か所。

事前登録（#352 本文、学習・測定の前）の定義をここに固定する。純粋な関数だけ（torch・rdkit を import しない）。

- s = kit の neural_score（照会のスペクトルごとの cos/temperature + fp_score_weight·fp の平均）。モデルは照会 fold の
  構造（TC split の np・nplib・syn・plusk・twin）を学習から外したスコアラー 1 本。CV の行も提出も同じ 1 本
- 群 = 照会の候補の全部（rows の 1 群 = 提出の V.run の 1 回の C）
- ownsc_z = (s − 群の平均) / 群の母標準偏差（0 なら 0）、ownsc_rank = 群の中の順位（1 が最大、同点は最小の順位）、
  ownsc_gap = s − 群の最大。z・順位・差は有限の候補だけで取り、NaN の候補は 3 列とも NaN
- 名前は TC build_feats と同じ昇順（ranker の列は `ownsc__<name>`、160 + 3 = 163 列）
- L13 の点検: 偽物の z で「モデルが学習で見た構造」と「見ていない構造」を分ける AUC ≥ 0.60 なら止める（reject）
- 採否: 組 c1・c2・c3 の 3 つすべてで下限 ≥ −0.02、かつ 1 つ以上で下限 > 0。組の照会が 50 未満なら判定しない（reject）
"""
from __future__ import annotations

import json

import numpy as np

NAMES = ("ownsc_gap", "ownsc_rank", "ownsc_z")          # 昇順（build_feats と同じ）
FAMILY = "ownsc"
L13_AUC_STOP = 0.60
REGIMES = ("c1", "c2", "c3")
TYPES = ("np", "nplib", "syn", "plusk")
GATE_LOWER = -0.02
MIN_QUERIES = 50
QUERY_FOLDS_EXCLUDED = ("np", "nplib", "syn", "plusk", "twin")   # FPNet A′ の --holdout と同じ


def family_block(s) -> np.ndarray:
    """1 群の点 s（候補ごと、NaN 可）→ (候補, 3) float32。列は NAMES の順（gap, rank, z）。"""
    s = np.asarray(s, np.float64)
    out = np.full((len(s), 3), np.nan, np.float32)
    ok = np.isfinite(s)
    if not ok.any():
        return out
    v = s[ok]
    sd = v.std()
    z = np.zeros(len(v)) if sd == 0 else (v - v.mean()) / sd
    # 順位: 1 が最大、同点は最小の順位（= 自分より大きい値の数 + 1）
    srt = np.sort(v)
    rank = len(v) - np.searchsorted(srt, v, side="right") + 1
    out[ok, 0] = (v - v.max()).astype(np.float32)
    out[ok, 1] = rank.astype(np.float32)
    out[ok, 2] = z.astype(np.float32)
    return out


def auc_seen_vs_unseen(z, seen) -> float | None:
    """P(z_seen > z_unseen) + 0.5·P(同点)（Mann–Whitney）。どちらかが空なら None。NaN の z は除く。"""
    z = np.asarray(z, np.float64)
    seen = np.asarray(seen, bool)
    ok = np.isfinite(z)
    a, b = z[ok & seen], z[ok & ~seen]
    if len(a) == 0 or len(b) == 0:
        return None
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), np.float64)
    sv = allv[order]
    i = 0
    while i < len(sv):                     # 同点は平均の順位
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_a = ranks[:len(a)].sum()
    return float((r_a - len(a) * (len(a) + 1) / 2.0) / (len(a) * len(b)))


def l13_gate(auc_all_decoys: float | None) -> dict:
    """止める規則は 1 つだけ: 全照会の偽物でまとめた AUC ≥ 0.60 → stopped_l13（reject）。AUC が取れなければ止める。"""
    if auc_all_decoys is None:
        return dict(stop=True, reason="AUC が取れない（見た／見ていない偽物のどちらかが 0 件）")
    if auc_all_decoys >= L13_AUC_STOP:
        return dict(stop=True, reason=f"AUC {auc_all_decoys:.4f} ≥ {L13_AUC_STOP}")
    return dict(stop=False, reason=f"AUC {auc_all_decoys:.4f} < {L13_AUC_STOP}")


def verdict3(per_set: dict) -> dict:
    """ranker_query_fold_cv.py compare の per_set（集合 → n_queries, lo, status）から 3 組の規則で判定する。
    型 4 つは記録だけ。どれかの組が 50 照会未満・欠け・status が ok でない → reject（判定しない）。"""
    rec = {}
    for r in REGIMES:
        x = per_set.get(r)
        if not x or x.get("status") != "ok" or int(x.get("n_queries", 0)) < MIN_QUERIES:
            return dict(decision="reject", reason=f"組 {r} が無いか {MIN_QUERIES} 照会未満（判定しない）",
                        regimes={k: per_set.get(k) for k in REGIMES})
        rec[r] = x
    ok_all = all(rec[r]["lo"] >= GATE_LOWER for r in REGIMES)
    any_pos = any(rec[r]["lo"] > 0 for r in REGIMES)
    return dict(decision="adopt" if (ok_all and any_pos) else "reject", ok_all=ok_all, any_pos=any_pos,
                regimes=rec, types_record_only={t: per_set.get(t) for t in TYPES})


def write_family_npz(path, ugs, blocks) -> None:
    """TC build_feats.py と同じ形式（ug (q,), n (q,), F (rows, 3) float32, names (3,)）。NaN を許す。"""
    F = np.concatenate(blocks, 0).astype(np.float32) if blocks else np.zeros((0, 3), np.float32)
    np.savez(path, ug=np.asarray(ugs, np.int64), n=np.array([len(b) for b in blocks], np.int64), F=F,
             names=np.array(NAMES))


def query_exclusion_keys(split, structs, folds=QUERY_FOLDS_EXCLUDED) -> set:
    """学習から外す鍵: split（TC 04_make_split.py の出力。列 key・inchikey14・fold）の fold ∈ folds の構造の
    key と inchikey14（raw と canonical）に、structs（identity-disjoint の structures.parquet。列 inchikey14・scorer_key）で
    同じ鍵を持つ行の scorer_key・inchikey14（別名）を足す。別名を足すのは 1 段（足した鍵からもう一度は広げない）。"""
    q = split[split["fold"].isin(list(folds))]
    keys = set(q["key"].astype(str)) | set(q["inchikey14"].astype(str))
    al = structs[structs["scorer_key"].isin(keys) | structs["inchikey14"].isin(keys)]
    return keys | set(al["scorer_key"].astype(str)) | set(al["inchikey14"].astype(str))


def dumps(x) -> str:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    return json.dumps(x, ensure_ascii=False, indent=1, default=conv)
