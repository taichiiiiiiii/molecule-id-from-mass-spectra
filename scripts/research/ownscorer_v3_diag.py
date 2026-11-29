#!/usr/bin/env python3
"""
Issue #350: 段 scorer の不採（enveda_v1 で区間の上限 < 0）の原因分析。判定の後の記録で、判定は変えない。

    .venv/bin/python scripts/research/ownscorer_v3_diag.py [--out outputs/local_eval/ownscorer_v3_diag.json]

数えるもの（集合ごと、対照の最終の並び = 深い順位の先頭 min(60, 行数) の上で）:
- 正解を使わない比べ
  - spearman: 対照の順位とスコアラーの点の順位相関（分子ごと、その中央値）
  - top1_agree: スコアラー単独の 1 位が対照の 1 位と同じ分子の割合
  - seen: 候補が fold 0 のモデルの学習の構造（key_folds.parquet で fold ≠ 0）である割合と、
    seen と unseen でのスコアラーの z の平均（分子の中の z。正解は使わない）
- 正解を使う比べ（対称に数える）
  - 正解が並びにある分子での、対照・スコアラー単独・混ぜた後の MRR（並びの中の順位で 1/順位、上位 25 で切る）
  - 正解の位置での、スコアラーの z（正解は fold 0 = unseen）
  - 変種で 1 位が正解から別の候補に変わった分子のうち、新しい 1 位が seen の割合と、並び全体の seen の割合
  - 逆向き: 変種で正解が 1 位に上がった分子のうち、追い出された対照の 1 位が seen の数と、
    基準として正解が 2 位以下の分子で対照の 1 位が seen の数
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for q in ("scripts/local_eval", "scripts/validate"):
    sys.path.insert(0, str(ROOT / q))
import ownscorer as OS  # noqa: E402

K, TOPN = 25, 60


def rankdata(x):
    return pd.Series(x).rank(method="average").to_numpy()


def spearman(a, b) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def rr_at(pos: int | None) -> float:
    return 0.0 if pos is None or pos >= K else 1.0 / (pos + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/local_eval/ownscorer_v3_diag.json"))
    args = ap.parse_args()
    import mrr25
    import run as R
    pool = R.load_pool()
    kf = pd.read_parquet(OS.DEFAULT_BUNDLE / "key_folds.parquet")
    seen_keys = set(kf.key[kf.fold_identity != 0])
    out = {}
    for h in OS.HOLDOUTS:
        d = ROOT / f"outputs/local_eval/{h}"
        deep = OS.read_deep(d / "ownscorer_ctrl_ranks.csv")
        sc = OS.load_scores(d / OS.NPZ_NAME)
        truth = mrr25.read_truth(R.truth_path(h))
        sp, agree, z_seen, z_unseen, n_seen, n_all = [], 0, [], [], 0, 0
        rr_c, rr_s, rr_m, z_truth = [], [], [], []
        moved_off, moved_seen, n_mol = 0, 0, 0
        gained, gained_ousted_seen, below, below_top1_seen = 0, 0, 0, 0
        for mid, rows in deep.items():
            head = OS.head_of_deep(rows, TOPN)
            if len(head) < 2:
                continue
            n_mol += 1
            s = np.array([sc[mid][i] for i in head])
            z = OS.zscore(s)
            sp.append(spearman(-np.arange(len(head)), s))
            order_s = list(np.argsort(-s, kind="stable"))
            agree += int(order_s[0] == 0)
            seen = np.array([pool.key[i] in seen_keys for i in head])
            n_seen += int(seen.sum()); n_all += len(head)
            z_seen += z[seen].tolist(); z_unseen += z[~seen].tolist()
            mixed, _ = OS.scorer_mix([(0.0, i) for i in head], sc[mid])
            mixed = [i for _, i in mixed]
            tk = mrr25.to_key(truth[mid])
            keys = [mrr25.to_key(pool.smiles[i]) for i in head]
            pos = next((j for j, k in enumerate(keys) if k == tk), None)
            if pos is not None:
                rr_c.append(rr_at(pos))
                rr_s.append(rr_at(order_s.index(pos)))
                rr_m.append(rr_at(mixed.index(head[pos])))
                z_truth.append(float(z[pos]))
                if pos == 0 and mixed[0] != head[0]:
                    moved_off += 1
                    moved_seen += int(pool.key[mixed[0]] in seen_keys)
                if pos > 0:
                    below += 1
                    below_top1_seen += int(pool.key[head[0]] in seen_keys)
                    if mixed[0] == head[pos]:
                        gained += 1
                        gained_ousted_seen += int(pool.key[head[0]] in seen_keys)
        out[h] = dict(
            n_molecules=n_mol,
            label_free=dict(spearman_median=round(float(np.nanmedian(sp)), 3), scorer_top1_agrees_ctrl=round(agree / n_mol, 3),
                            share_seen=round(n_seen / n_all, 3), z_mean_seen=round(float(np.mean(z_seen)), 3),
                            z_mean_unseen=round(float(np.mean(z_unseen)), 3) if z_unseen else None),
            with_truth=dict(n_truth_in_list=len(rr_c), mrr_ctrl=round(float(np.mean(rr_c)), 4) if rr_c else None,
                            mrr_scorer_alone=round(float(np.mean(rr_s)), 4) if rr_s else None,
                            mrr_mixed=round(float(np.mean(rr_m)), 4) if rr_m else None,
                            z_truth_mean=round(float(np.mean(z_truth)), 3) if z_truth else None,
                            top1_truth_lost=moved_off, top1_truth_lost_to_seen=moved_seen,
                            top1_truth_gained=gained, top1_truth_gained_ousted_seen=gained_ousted_seen,
                            truth_below_top1=below, truth_below_top1_ctrl_top1_seen=below_top1_seen))
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
