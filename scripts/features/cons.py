#!/usr/bin/env python3
"""族 cons（#413）: 証拠の経路の合意の 5 列。事前登録 docs/research/cons-prereg.md §2（値を見る前に固定）。

入力は同じ照会（LambdaRank の群 g）の既存の 7 つの差の列だけ（INPUTS の順）。どれも「その候補の値 − 群の最大」で、0 がその経路の 1 位
（engine.py 303・329・378・409・429・441 行、fragnet.py 906 行）。正解・y・正解の key・fold は引数に取らない（漏れの assert (3)）。

- 経路 c が群で「有効」= 群の中の gap_c の最小 < 0（全候補が同じ値の経路は票を出さない）
- r_c(i) = gap_c の降順の順位（1 始まり、同点は平均の順位）− 1 を (群の候補数 − 1) で割ったもの。0 が 1 位
- votes      = 有効な経路のうち gap_c(i) == 0 の数
- mean_rank  = 有効な経路の r_c(i) の平均（有効な経路が 0 なら NaN）
- worst_rank = 有効な経路の r_c(i) の最大（有効な経路が 0 なら NaN）
- n_active   = 群の有効な経路の数（群の中で一定）
- vote_margin= votes(i) − 群の他の候補の votes の最大（候補が 1 つなら NaN）
- 群の候補が 1 つのとき: r_c は NaN、有効な経路は 0（votes 0、n_active 0、mean_rank・worst_rank・vote_margin は NaN）

列の名前は族の形式で `cons__<名前>`（NAMES は昇順）。
"""
from __future__ import annotations

import numpy as np

FAMILY = "cons"
INPUTS = ("lib_gap", "fz_gap", "ap_gap", "fr_gap", "sf_gap", "xs_gap", "fragnet__fn_gap")
NAMES = ("mean_rank", "n_active", "vote_margin", "votes", "worst_rank")   # 昇順（族の npz の names）


def avg_rank_desc(x: np.ndarray) -> np.ndarray:
    """x の降順の順位（1 始まり）。同点は平均の順位。"""
    x = np.asarray(x, np.float64)
    n = len(x)
    o = np.argsort(-x, kind="mergesort")
    xs = -x[o]
    start = np.r_[True, xs[1:] != xs[:-1]]
    bid = np.cumsum(start) - 1                      # 同点の塊の番号
    first = np.flatnonzero(start)
    last = np.r_[first[1:], n] - 1
    avg = (first + last) / 2.0 + 1.0                # 塊の平均の順位（1 始まり）
    r = np.empty(n)
    r[o] = avg[bid]
    return r


def cons_features(gaps: np.ndarray, st: np.ndarray, en: np.ndarray) -> np.ndarray:
    """gaps: (行, 7) の差の列（INPUTS の順）、st・en: 群の境（行は群ごとに連続、st[0] = 0、en[-1] = 行の数）。
    返り値: (行, 5) float32（NAMES の順）。"""
    gaps = np.asarray(gaps, np.float64)
    st = np.asarray(st, np.int64)
    en = np.asarray(en, np.int64)
    n_rows = gaps.shape[0]
    assert gaps.ndim == 2 and gaps.shape[1] == len(INPUTS), gaps.shape
    assert np.isfinite(gaps).all(), "差の列に非有限の値がある（NaN は定義の場合だけ、漏れの assert (4)）"
    assert len(st) == len(en) and len(st) > 0 or n_rows == 0
    if n_rows == 0:
        return np.zeros((0, len(NAMES)), np.float32)
    assert st[0] == 0 and en[-1] == n_rows and (en > st).all() and np.array_equal(st[1:], en[:-1]), "群の境が連続でない"
    out = np.empty((n_rows, len(NAMES)), np.float64)
    J = {n: j for j, n in enumerate(NAMES)}
    for a, b in zip(st, en):
        m = b - a
        if m == 1:
            out[a:b, J["votes"]] = 0.0
            out[a:b, J["n_active"]] = 0.0
            out[a:b, J["mean_rank"]] = np.nan
            out[a:b, J["worst_rank"]] = np.nan
            out[a:b, J["vote_margin"]] = np.nan
            continue
        G = gaps[a:b]
        active = G.min(0) < 0                       # (7,)
        k = int(active.sum())
        votes = (G[:, active] == 0).sum(1).astype(np.float64)
        if k:
            R = np.column_stack([(avg_rank_desc(G[:, c]) - 1.0) / (m - 1) for c in np.flatnonzero(active)])
            mean_r, worst_r = R.mean(1), R.max(1)
        else:
            mean_r = worst_r = np.full(m, np.nan)
        # 他の候補の votes の最大: 1 位と 2 位の値から（自分が唯一の最大なら 2 位、そうでなければ最大）
        srt = np.sort(votes)
        top, second = srt[-1], srt[-2]
        other_max = np.where((votes == top) & (np.sum(votes == top) == 1), second, top)
        out[a:b, J["votes"]] = votes
        out[a:b, J["n_active"]] = float(k)
        out[a:b, J["mean_rank"]] = mean_r
        out[a:b, J["worst_rank"]] = worst_r
        out[a:b, J["vote_margin"]] = votes - other_max
    return out.astype(np.float32)


def group_bounds(ug: np.ndarray):
    """整列済みの群の番号から (群, st, en)。"""
    ug = np.asarray(ug)
    if len(ug) == 0:
        return ug[:0], np.zeros(0, np.int64), np.zeros(0, np.int64)
    assert (np.diff(ug) >= 0).all(), "ug が整列していない"
    b = np.flatnonzero(np.r_[True, ug[1:] != ug[:-1]])
    return ug[b], b.astype(np.int64), np.r_[b[1:], len(ug)].astype(np.int64)
