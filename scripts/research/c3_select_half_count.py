#!/usr/bin/env python3
"""Issue #392: c3 の親を近傍 100 件の外からも探す指標を、**選ぶ半分**だけで数える（docs/research/analog-search-metric.md §3.1・§3.2 の 1・§4）。

定義（文書のとおり、数える前に固定。ここで新しい定数は作らない）:
- 照会: TC の照会 fold の c3 照会 3,527（outputs/local_eval/c3reach/c3_decompose_per_query.csv）。`sha256(str(sid))` の偶数 = 選ぶ半分
  1,766。奇数（確かめる半分 1,761）は行数を数えるだけで、ctx・スペクトル・近い構造は一切計算しない
- 近い構造: 正解と同じ Murcko 骨格 かつ Tanimoto ≥ 0.85（train_fp_sel 先頭 10,226 ビット）。#369 の c3_decompose.py（sha256 6c5902e9…）
  の tanimoto_packed と TAN_MIN を import して使う。正解と別名（同じ canonical key）は近い構造に数えず、全部の指標の一覧からも除く
- 天井: C_win = 窓（target ± 200 Da、構造の質量）の中で照会と同じ極性の代表を持つ構造に近い構造がある、C_all = ライブラリ全体にある
- 指標（上位 k = 100 と 6）:
  M0 ctx の an_sid（今の Engine.analogs）から正解・別名を除いた順。埋め直しはできない（ctx は 100 件で固定）
  M1 窓なしの open エントロピー類似度（casmi.spectra.search kind=0、Engine.analogs と同じ照会の併合・代表・上位 4·100 本 → 構造の最大）
  M2 foldq の埋め込みの cos（照会のスペクトルごとの Z·M の平均）、窓 ±200 Da・同じ極性の構造を並べる
  M3 foldq の fp_head のロジットのスペクトル平均の sigmoid と、構造の Morgan 2,048 ビットの連続 Tanimoto、窓は M2 と同じ
  M0∪M2・M0∪M3: M0 と Mx を 1 件ずつ交互に、重複を飛ばして 100 件（M0 が先）
- M2・M3 の前に、選ぶ半分の正解の鍵（raw と canonical）が foldq の excluded_keys.txt にすべてあることを assert（無ければ M2・M3 は測らない）
- 選び（report が計算するだけ。#392 に書くのは独立レビュー PASS の後）: M0 に対する McNemar の正確検定（片側 5%、R_100）で有意なもののうち
  R_100 が最大のもの。どれも有意でなければ「候補源は作らない」。§3.2 の 3: C_win − R_100(M0) と C_all − R_100(M0) がどちらも 0 なら出口

  PY=.venv/bin/python   # cwd はクローン
  $PY scripts/research/c3_select_half_count.py prep            # 照会の一覧・近い構造・天井・M0
  PYTHONPATH=outputs/local_eval/own_scorer_qfold/rdkit202603 $PY scripts/research/c3_select_half_count.py kitfp   # 不足の 363 構造の指紋
  $PY scripts/research/c3_select_half_count.py m1 --limit 20   # 20 照会で秒を測る（§4）→ 全体は --limit 0
  $PY scripts/research/c3_select_half_count.py m23
  $PY scripts/research/c3_select_half_count.py report

確かめる半分（#392 事前登録 issuecomment-7440651645 §2。1 回だけ・判定には使わない）:
  --half ver を全段に付ける（段の名前の前: `c3_select_half_count.py --half ver prep`。既定は sel で、出力・項目は従来どおり）。出力は outputs/local_eval/c3select_ver に分ける。
  `report --half ver` は R_parent（§1 の親の規則〈P0 ＋ 枠の残り〉の親に近い構造がある照会の数）を、同じ 1 回の中で
  両方の半分について数える（選ぶ半分は既定の置き場所の出力を読むだけ）。`--half sel` の走りは R_parent を数えず、
  確かめる半分の照会を一切読まない。--out は選ぶ半分の回し直しを既存の出力と別の置き場所に書くためのもの。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CLONE = Path('/Users/taichi/work/molecule-id-dev')
ORIG = Path('/Users/taichi/コンペティション/Kaggle/Molecule ID From Mass Spectra')
POLLERS = Path.home() / '.hermes/profiles/massspec/workspace/casmi_daily/pollers'
C3_DECOMPOSE = POLLERS / 'c3reach/c3_decompose.py'
C3_DECOMPOSE_SHA256 = '6c5902e90059302c886aed3a7acbdbd2eb013a000e3d0c0aed19281e1c124bc6'
V1CODE = POLLERS / 's1local/a/work/analysis/v1fe/code'
PERQ = CLONE / 'outputs/local_eval/c3reach/c3_decompose_per_query.csv'
SPEC = CLONE / 'data/casmi26-spec-cache/cache'
TRAIN = CLONE / 'data/train.parquet'
FOLDQ = CLONE / 'outputs/local_eval/own_scorer_qfold/models/foldq'
FOLDQ_SHA256 = '641bba0ec497747b5b8fa9c549874bd7ebd870516ff2f50713796615bcadffdf'   # final_model.pt（#352 ownsc_build と同じ）
KIT_CACHE = CLONE / 'outputs/local_eval/own_scorer_qfold/cache_v80'
KIT_STRUCTS = CLONE / 'outputs/local_eval/own_scorer_qfold/folds/structures.parquet'
OUT_BY_HALF = {'sel': CLONE / 'outputs/local_eval/c3select', 'ver': CLONE / 'outputs/local_eval/c3select_ver'}
OUT = OUT_BY_HALF['sel']    # main() が --half・--out で置き換える
HALF = 'sel'

N_ALL, N_SEL, N_VER = 3527, 1766, 1761
FOLDS = ('np', 'nplib', 'syn', 'plusk')
ANALOG_WIN = 200.0          # SearchCfg.analog_win
K_TOP = (100, 6)            # EngineCfg.n_analog、gen_n_analog
METRICS = ('M0', 'M1', 'M2', 'M3', 'M0uM2', 'M0uM3')
CANDIDATES = ('M1', 'M2', 'M3', 'M0uM2', 'M0uM3')
ALPHA = 0.05
RSS_LIMIT = 3 * 1024 ** 3   # peak < 3 GiB（越えたら自分で止まる）
GEN_MIN_SIM, GEN_N_ANALOG = 0.3, 6   # engine.py 43〜44 行（EngineCfg.gen_min_sim・gen_n_analog）。新しい定数ではない


# ---------------------------------------------------------------- 純粋な関数（tests/test_c3_select_half_count.py）
def half(sid) -> str:
    """#380 np_deltas.half と同じ: sha256(str(sid)) の整数が偶数 → 'sel'、奇数 → 'ver'。"""
    return 'sel' if int(hashlib.sha256(str(int(sid)).encode()).hexdigest(), 16) % 2 == 0 else 'ver'


def drop_alias(lst, alias: set) -> list:
    """一覧から正解と別名（alias = 正解と同じ canonical key の sid の集合、正解を含む）を除く。順序は保つ。"""
    return [int(s) for s in lst if int(s) not in alias]


def interleave(a, b, n=100) -> list:
    """M0 ∪ Mx: a と b を 1 件ずつ交互に（a が先）、重複を飛ばして n 件まで。"""
    out, seen = [], set()
    ia = ib = 0
    turn = 0
    while len(out) < n and (ia < len(a) or ib < len(b)):
        if (turn == 0 and ia < len(a)) or ib >= len(b):
            x = int(a[ia]); ia += 1
        else:
            x = int(b[ib]); ib += 1
        turn ^= 1
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def reached(lst, near: set, k: int) -> bool:
    return any(int(s) in near for s in lst[:k])


def first_rank(lst, near: set):
    for i, s in enumerate(lst):
        if int(s) in near:
            return i + 1
    return None


def top_structures(sc, sids, n_struct=100, n_spec=400):
    """Engine.analogs の 164〜170 行と同じ: 点の上位 n_spec 本 → 構造ごとの最大 → 上位 n_struct 構造（点の降順）。"""
    sc = np.asarray(sc); sids = np.asarray(sids)
    ntop = min(n_spec, len(sc))
    if ntop == 0:
        return {}
    topj = np.argpartition(-sc, ntop - 1)[:ntop] if ntop < len(sc) else np.arange(len(sc))
    best = {}
    for j in topj:
        s = int(sids[j]); v = float(sc[j])
        if v > best.get(s, -1.0):
            best[s] = v
    return best


def rank_desc(best: dict, n=100) -> list:
    return [s for s, _ in sorted(best.items(), key=lambda x: (-x[1], x[0]))[:n]]


def cont_tanimoto(q, B):
    """連続 Tanimoto: q（確率、(d,)）と B（0/1、(n, d)）→ q·b / (Σq + Σb − q·b)。"""
    q = np.asarray(q, np.float64); B = np.asarray(B, np.float64)
    inter = B @ q
    den = q.sum() + B.sum(1) - inter
    return np.where(den > 0, inter / np.where(den > 0, den, 1), 0.0)


def mcnemar_greater(only_x: int, only_0: int) -> float:
    """McNemar の正確検定（片側、Mx が多い向き）: P(X ≥ only_x | n = only_x + only_0, p = 0.5)。n = 0 なら 1.0。"""
    from math import comb
    n = only_x + only_0
    if n == 0:
        return 1.0
    return float(sum(comb(n, i) for i in range(only_x, n + 1)) / 2 ** n)


def choose(stats: dict, alpha=ALPHA) -> dict:
    """stats: 指標 → dict(R100, only_x, only_0, p)。有意（p < alpha）なもののうち R100 最大（同点は CANDIDATES の順）。無ければ None。"""
    sig = [m for m in CANDIDATES if m in stats and stats[m]['p'] < alpha]
    if not sig:
        return dict(chosen=None, significant=[])
    best = max(sig, key=lambda m: (stats[m]['R100'], -CANDIDATES.index(m)))
    return dict(chosen=best, significant=sig)


def ceiling_exit(c_win: int, c_all: int, r100_m0: int) -> bool:
    """§3.2 の 3: C_win − R_100(M0) と C_all − R_100(M0) がどちらも 0。"""
    return (c_win - r100_m0) == 0 and (c_all - r100_m0) == 0


def missing_excluded(keys, excluded: set) -> list:
    return sorted({str(k) for k in keys if str(k) not in excluded})


def parents_rule(an_sid, an_sim, alias: set, m2, min_sim=GEN_MIN_SIM, n_par=GEN_N_ANALOG, n_list=100):
    """#392 事前登録 §1 の親の規則（決めたこと 1）を数えのスクリプトの一覧に当てる（§2）。
    P0 = an_sid・an_sim から正解・別名を除き（M0 = drop_alias）、an_sim ≥ 0.3 の先頭 6。
    枠の残り 6 − |P0| = interleave(M0, M2, 100) に入った構造のうち an_sid（ctx の 100 件）に無いもの、併合の順に先頭から。
    返り値 (P0, 足した親)。"""
    assert len(an_sid) == len(an_sim)
    p0 = [int(s) for s, v in zip(an_sid, an_sim) if int(s) not in alias and float(v) >= min_sim][:n_par]
    an_set = {int(s) for s in an_sid}
    merged = interleave(drop_alias(an_sid, alias), m2, n_list)
    extra = [s for s in merged if s not in an_set][:n_par - len(p0)]
    return p0, extra


def r_parent_counts(keys, an: dict, m0: dict, m2: dict, near: dict, fold: dict, leak: dict) -> dict:
    """R_parent（P0 ＋ 足した親に近い構造がある照会の数）と、記録として R_P0（P0 だけ）。全体・fold ごと・漏れの照会を除いた数。
    an[k] = (an_sid, an_sim)、m0[k] = drop_alias(an_sid, 別名)（prep の出力）。別名のうち an_sid にあるものは an_sid − M0 で、
    M2 は別名を全部除いてあるので（m23 の 570 行）、枠の残りの決まり方はこれで同じ。"""
    rows = []
    n_extra_used = 0
    for k in keys:
        a_sid = [int(s) for s in an[k][0]]
        alias = set(a_sid) - set(int(s) for s in m0[k])
        assert drop_alias(a_sid, alias) == [int(s) for s in m0[k]], k
        p0, extra = parents_rule(a_sid, an[k][1], alias, m2[k])
        nr = near[k]
        n_extra_used += int(len(extra) > 0)
        rows.append((fold[k], int(leak[k] > 0), int(any(s in nr for s in p0)), int(any(s in nr for s in p0 + extra))))
    out = dict(n=len(rows), n_queries_with_added_parent=n_extra_used)
    groups = {'all': rows}
    for f in FOLDS:
        groups[f] = [r for r in rows if r[0] == f]
    groups['all_no_leak'] = [r for r in rows if r[1] == 0]
    out['by_group'] = {g: dict(n=len(rs), R_P0=sum(r[2] for r in rs), R_parent=sum(r[3] for r in rs)) for g, rs in groups.items()}
    return out


# ---------------------------------------------------------------- 入出力
def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def rss_guard(tag=''):
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # macOS: bytes
    if r > RSS_LIMIT:
        raise SystemExit(f'[stop] max RSS {r / 2**30:.2f} GiB > 3 GiB ({tag})')
    return r


def load_c3():
    assert sha256_file(C3_DECOMPOSE) == C3_DECOMPOSE_SHA256, 'c3_decompose.py の sha256 が違う'
    sys.path.insert(0, str(C3_DECOMPOSE.parent))
    import c3_decompose as C   # noqa: E402
    return C


def load_sel(which=None):
    """which（既定 HALF）の半分の照会だけを返す（もう一方の半分は行数だけ assert し、返さない）。"""
    import pandas as pd
    which = HALF if which is None else which
    assert which in ('sel', 'ver')
    pq = pd.read_csv(PERQ, usecols=['shard', 'gid', 'sid', 'fold'])
    assert len(pq) == N_ALL and pq.sid.is_unique
    h = pq.sid.map(half)
    assert int((h == 'sel').sum()) == N_SEL and int((h == 'ver').sum()) == N_VER
    sel = pq[h == which].sort_values(['shard', 'gid']).reset_index(drop=True)
    del pq
    assert len(sel) == (N_SEL if which == 'sel' else N_VER) and (sel.sid.map(half) == which).all()
    return sel


def structs(C):
    import pandas as pd
    st = pd.read_parquet(C.ST_PATH, columns=['sid', 'key', 'rawkey', 'inchikey14', 'smiles', 'mass'])
    assert (st.sid.values == np.arange(len(st))).all()
    return st


def alias_sets(keys):
    from collections import defaultdict
    d = defaultdict(set)
    for s, k in enumerate(keys):
        d[k].add(s)
    return d


def struct_modes():
    """構造ごとの代表の極性（Engine._reps の (sid, mode, lib) の代表は、極性が 1 つでもあれば存在する）。"""
    import pandas as pd
    sm = pd.read_parquet(SPEC / 'spec_meta.parquet', columns=['sid', 'mode'])
    u = sm.drop_duplicates(['sid', 'mode'])
    pos = np.zeros(sm.sid.max() + 1, bool); neg = np.zeros_like(pos)
    pos[u.sid[u['mode'] > 0].values] = True
    neg[u.sid[u['mode'] < 0].values] = True
    qmode = sm['mode'].values.astype(np.int8)
    return pos, neg, qmode


def query_meta(sel):
    """sel の各照会の target・qidx（rows の meta）と ctx の an_sid（選ぶ半分の記録だけ取り出す）。"""
    import glob
    import pickle
    import pandas as pd
    C = load_c3()
    want = set(zip(sel.shard.astype(int), sel.gid.astype(int)))
    meta, an = {}, {}
    for meta_p, glob_p in C.SHARDS:
        m = pd.read_parquet(meta_p, columns=['shard', 'gid', 'sid', 'regime', 'target', 'qidx'])
        for r in m.itertuples(index=False):
            k = (int(r.shard), int(r.gid))
            if k in want:
                assert r.regime == 'c3', k
                meta[k] = dict(sid=int(r.sid), target=float(r.target), qidx=np.asarray(list(r.qidx), np.int64))
        for f in sorted(glob.glob(glob_p)):
            with open(f, 'rb') as fh:
                recs = pickle.load(fh)
            for rec in recs:
                k = (int(rec['shard']), int(rec['gid']))
                if k in want:
                    an[k] = (np.asarray(rec['an_sid'], np.int64), np.asarray(rec['an_sim'], np.float64))
            del recs
    assert set(meta) == want and set(an) == want, (len(meta), len(an), len(want))
    return meta, an


# ---------------------------------------------------------------- 段
def cmd_prep(a):
    import pandas as pd
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    C = load_c3()
    sel = load_sel()
    sel_path = OUT / f'{HALF}_queries.csv'
    sel.to_csv(sel_path, index=False)
    st = structs(C)
    keys = st.key.values; smiles = st.smiles.values; mass = st.mass.values
    amap = alias_sets(keys)
    meta, an = query_meta(sel)          # ctx の読み込みの山を指紋より先に越える
    import gc
    gc.collect()
    rss_guard('prep ctx')
    fp = np.load(C.FP_PATH)   # (275810, 1279) uint8、メモリに読む（約 353 MB）
    assert fp.shape[0] == len(st)
    nb = C.NBITS
    # 先頭 10,226 ビットだけを数える（末尾のパディングを落とす。tanimoto_packed も [:10226] で切る）
    tail = fp.shape[1] * 8 - nb
    assert 0 <= tail < 8
    fp[:, -1] &= np.uint8((0xFF << tail) & 0xFF)
    pc = np.zeros(len(fp), np.int32)
    for c0 in range(0, len(fp), 16384):
        pc[c0:c0 + 16384] = np.bitwise_count(fp[c0:c0 + 16384]).sum(1)
    order = np.argsort(pc, kind='mergesort'); pcs = pc[order]
    fps = fp[order]
    del fp
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    fpm = lambda idx: fps[inv[idx]]   # noqa: E731  sid → 指紋（並べ替えた配列から引く）
    rss_guard('prep fp')
    sc_cache = {}

    def scaffold(s):
        if s not in sc_cache:
            m = Chem.MolFromSmiles(smiles[s])
            sc_cache[s] = None if m is None else Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
        return sc_cache[s]

    pos, neg, qmode_all = struct_modes()
    with open(OUT / f'{HALF}_meta.pkl', 'wb') as fh:      # m1・m23 は ctx を読み直さない
        import pickle
        pickle.dump(dict(meta=meta, an=an), fh, protocol=5)
    perq = pd.read_csv(PERQ, usecols=['shard', 'gid', 'sid', 'n_near_an', 'leak_an'])
    perq = perq.set_index(['shard', 'gid'])
    rows, near_out, m0_out = [], {}, {}
    thr = C.TAN_MIN - 1e-9
    for r in sel.itertuples(index=False):
        k = (int(r.shard), int(r.gid)); q = meta[k]; t = q['sid']
        assert t == int(r.sid)
        alias = amap[keys[t]]
        # 近い構造（ライブラリ全体）: popcount の下限・上限で絞ってから c3_decompose.tanimoto_packed で確かめる
        ca = int(pc[t])
        lo = np.searchsorted(pcs, int(np.ceil(thr * ca)), 'left')
        hi = np.searchsorted(pcs, int(np.floor(ca / thr)) if ca else 0, 'right')
        ft = fpm(t)
        inter = np.zeros(hi - lo, np.int64)
        for c0 in range(lo, hi, 16384):
            c1 = min(hi, c0 + 16384)
            inter[c0 - lo:c1 - lo] = np.bitwise_count(fps[c0:c1] & ft).sum(1)
        tan = inter / np.maximum(pcs[lo:hi] + ca - inter, 1)
        cand = order[lo:hi][tan >= thr]
        cand = np.array([s for s in cand if int(s) not in alias], np.int64)
        near = set()
        if len(cand):
            tan2 = C.tanimoto_packed(ft, fpm(cand))
            tsc = scaffold(t)
            for s, v in zip(cand, tan2):
                if v >= C.TAN_MIN and tsc is not None:
                    ss = scaffold(int(s))
                    if ss is not None and ss == tsc:
                        near.add(int(s))
        # 窓と極性
        md = set(int(x) for x in np.unique(qmode_all[q['qidx']]))
        # 窓の判定は Engine.analogs と同じ（searchsorted の left/right で境界を含む）: mass ∈ [target−200, target+200]
        near_win = {s for s in near if (q['target'] - ANALOG_WIN) <= mass[s] <= (q['target'] + ANALOG_WIN) and
                    ((1 in md and pos[s]) or (-1 in md and neg[s]))}
        m0 = drop_alias(an[k][0], alias)
        leak = len(an[k][0]) - len(m0)
        # #369 との照合: M0 の近い構造の数（an_sid の中、別名を除く）は per_query.csv の n_near_an と同じ
        n_near_an = sum(1 for s in an[k][0] if int(s) in near)
        pr = perq.loc[k]
        assert int(pr.sid) == t and n_near_an == int(pr.n_near_an), (k, n_near_an, int(pr.n_near_an))
        assert leak == int(pr.leak_an), (k, leak, int(pr.leak_an))
        near_out[k] = sorted(near); m0_out[k] = m0
        rows.append(dict(shard=k[0], gid=k[1], sid=t, fold=r.fold, modes=''.join('+' if x > 0 else '-' for x in sorted(md, reverse=True)),
                         target=q['target'], n_near_all=len(near), n_near_win=len(near_win), C_all=int(bool(near)),
                         C_win=int(bool(near_win)), leak_an=leak, m0_len=len(m0),
                         M0_R100=int(reached(m0, near, 100)), M0_R6=int(reached(m0, near, 6)), M0_first=first_rank(m0, near)))
        rss_guard('prep loop')
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'prep_per_query.csv', index=False)
    with open(OUT / 'prep_lists.json', 'w') as fh:
        json.dump({f'{k[0]}_{k[1]}': dict(near=near_out[k], M0=m0_out[k]) for k in near_out}, fh)
    rec = dict(n_sel=len(df), sel_queries_sha256=sha256_file(sel_path), rdkit=rdBase.rdkitVersion, numpy=np.__version__,
               half=HALF, script_sha256=sha256_file(__file__),
               seconds=round(time.time() - t0, 1), max_rss_gib=round(rss_guard('prep end') / 2 ** 30, 3),
               inputs=dict(per_query_csv=sha256_file(PERQ), c3_decompose=C3_DECOMPOSE_SHA256,
                           train_structs=sha256_file(C.ST_PATH), train_fp_sel=sha256_file(C.FP_PATH),
                           spec_meta=sha256_file(SPEC / 'spec_meta.parquet')),
               check_n_near_an_vs_369='all equal', check_leak_an_vs_369='all equal')
    (OUT / 'prep_run.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(json.dumps(rec, ensure_ascii=False))


def kit_rows(st):
    """train_structs の各 sid → kit の molecules.parquet の行（structures.parquet の inchikey14 → scorer_key）。無ければ -1。"""
    import pandas as pd
    s = pd.read_parquet(KIT_STRUCTS, columns=['inchikey14', 'scorer_key'])
    m = pd.read_parquet(KIT_CACHE / 'molecules.parquet', columns=['key'])
    sk = dict(zip(s.inchikey14, s.scorer_key)); mk = dict(zip(m.key, range(len(m))))
    r = st.inchikey14.map(sk).map(mk)
    return r.fillna(-1).astype(np.int64).values


def cmd_kitfp(a):
    """kit の指紋が無い構造（kit の取り込みで落ちたもの）だけ、kit の features.structure（RDKit 2026.03.3）で指紋を作る。"""
    from rdkit import rdBase
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    C = load_c3(); st = structs(C)
    rows = kit_rows(st)
    miss = np.flatnonzero(rows < 0)
    sys.path.insert(0, str(FOLDQ))
    import features as feat   # noqa: E402
    F = np.zeros((len(miss), 2048), np.uint8); ok = np.zeros(len(miss), bool)
    for i, s in enumerate(miss):
        try:
            F[i] = np.asarray(feat.structure(st.smiles.values[s], 2048)[-1], np.uint8); ok[i] = True
        except (ValueError, RuntimeError):
            pass
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'kitfp_missing.npz', sid=miss, fp=F, ok=ok)
    print(json.dumps(dict(n_missing=int(len(miss)), n_ok=int(ok.sum()), rdkit=rdBase.rdkitVersion, half=HALF,
                          script_sha256=sha256_file(__file__))))


def load_sel_meta(out=None, which=None):
    import pickle
    out = OUT if out is None else out; which = HALF if which is None else which
    with open(out / f'{which}_meta.pkl', 'rb') as fh:
        return pickle.load(fh)


def load_prep(out=None):
    import pandas as pd
    out = OUT if out is None else out
    df = pd.read_csv(out / 'prep_per_query.csv')
    lists = json.loads((out / 'prep_lists.json').read_text())
    return df, lists


def cmd_m1(a):
    import pandas as pd
    t0 = time.time()
    sys.path.insert(0, str(V1CODE))
    from casmi import spectra as spmod
    from casmi.library import SearchCfg
    cfg = SearchCfg()
    C = load_c3(); st = structs(C); keys = st.key.values; amap = alias_sets(keys)
    sel = load_sel(); meta = load_sel_meta()['meta']
    df, lists = load_prep()
    sm = pd.read_parquet(SPEC / 'spec_meta.parquet', columns=['sid', 'lib', 'mode', 'n_clean'])
    off = np.load(SPEC / 'spec_off.npy'); mz = np.load(SPEC / 'spec_mz.npy', mmap_mode='r'); it = np.load(SPEC / 'spec_it.npy', mmap_mode='r')
    mz = np.asarray(mz); it = np.asarray(it)
    Lsid = sm.sid.values.astype(np.int64); Lmode = sm['mode'].values.astype(np.int8); Llib = sm.lib.values.astype(np.int64)
    ncl = sm.n_clean.values.astype(np.int32)
    # Engine._reps と同じ代表
    grp = (Lsid * 2 + (Lmode > 0)) * 16 + Llib
    order = np.lexsort((-ncl, grp)); g = grp[order]
    first = np.ones(len(order), bool); first[1:] = g[1:] != g[:-1]
    rep = order[first]
    rep_by_mode = {md: rep[Lmode[rep] == md] for md in (1, -1)}
    out_lists = {}
    done = 0; times = []
    for r in sel.itertuples(index=False):
        if a.limit and done >= a.limit:
            break
        k = (int(r.shard), int(r.gid)); q = meta[k]; t = q['sid']
        alias = amap[keys[t]]
        tq = time.time()
        best = {}
        for md in (1, -1):
            grp_q = [(mz[off[i]:off[i + 1]], it[off[i]:off[i + 1]]) for i in q['qidx'] if Lmode[i] == md]
            if not grp_q:
                continue
            mm, ii = spmod.merge_spectra(grp_q)
            qm, qp = spmod.prep_query(np.asarray(mm, np.float64), np.asarray(ii, np.float64), cfg.floor, cfg.topk, cfg.power, cfg.ent_weight)
            if len(qm) == 0:
                continue
            cand = rep_by_mode[md]
            keep = ~np.isin(Lsid[cand], np.fromiter(alias, np.int64))
            cand = cand[keep]
            sc = spmod.search(qm, qp, cand, off, mz, it, cfg.tol, cfg.ppm_tol, cfg.floor, cfg.topk, cfg.power, cfg.ent_weight, 0)
            for s, v in top_structures(sc, Lsid[cand]).items():
                if v > best.get(s, -1.0):
                    best[s] = v
        out_lists[f'{k[0]}_{k[1]}'] = rank_desc(best, 100)
        times.append(time.time() - tq); done += 1
        rss_guard('m1')
        if done % 100 == 0:
            print(f'[m1] {done} queries, {np.mean(times):.2f} s/query', flush=True)
    tag = f'_limit{a.limit}' if a.limit else ''
    (OUT / f'm1_lists{tag}.json').write_text(json.dumps(out_lists))
    rec = dict(n=done, sec_per_query_mean=round(float(np.mean(times)), 3), sec_per_query_max=round(float(np.max(times)), 3),
               projected_full_min=round(float(np.mean(times)) * N_SEL / 60, 1), seconds=round(time.time() - t0, 1),
               max_rss_gib=round(rss_guard('m1 end') / 2 ** 30, 3), n_reps={int(md): int(len(v)) for md, v in rep_by_mode.items()},
               half=HALF, script_sha256=sha256_file(__file__))
    (OUT / f'm1_run{tag}.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


def cmd_m23(a):
    import pandas as pd
    import torch
    t0 = time.time()
    torch.set_num_threads(4)
    C = load_c3(); st = structs(C); keys = st.key.values; rawkeys = st.rawkey.values; mass = st.mass.values
    amap = alias_sets(keys)
    sel = load_sel()
    excluded = set(open(FOLDQ / 'excluded_keys.txt').read().split())
    tk = [keys[s] for s in sel.sid] + [rawkeys[s] for s in sel.sid]
    miss = missing_excluded(tk, excluded)
    rec = dict(excluded_keys_n=len(excluded), sel_truth_keys_checked=len(set(tk)), missing=miss, half=HALF,
               script_sha256=sha256_file(__file__))
    if miss:
        (OUT / 'm23_run.json').write_text(json.dumps(rec, indent=1))
        raise SystemExit(f'[stop] excluded_keys に無い正解の鍵 {len(miss)} 個 → M2・M3 は測らない')
    assert sha256_file(FOLDQ / 'final_model.pt') == FOLDQ_SHA256
    assert json.loads((FOLDQ / 'fold_audit.json').read_text())['fold'] == 'q'
    meta = load_sel_meta()['meta']
    pos, neg, qmode_all = struct_modes()
    # モデル（ownsc_build.load_model と同じ読み方）
    import importlib.util
    import types
    pkg = '_c3sel_foldq'; p = types.ModuleType(pkg); p.__path__ = [str(FOLDQ)]; sys.modules[pkg] = p
    for name in ('features', 'model'):
        spec = importlib.util.spec_from_file_location(f'{pkg}.{name}', FOLDQ / f'{name}.py')
        mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    feat = sys.modules[f'{pkg}.features']
    cfg = json.loads((FOLDQ / 'config.json').read_text())
    model = sys.modules[f'{pkg}.model'].SpectrumCandidateModel(cfg)
    ck = torch.load(FOLDQ / 'final_model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(ck['state_dict']); model.eval()
    # 構造の指紋（kit の cache、無いものは kitfp の段の出力）
    rows = kit_rows(st)
    kfp = np.load(KIT_CACHE / 'fingerprints.npy', mmap_mode='r')
    mz_ = np.load(OUT / 'kitfp_missing.npz')
    assert np.array_equal(mz_['sid'], np.flatnonzero(rows < 0))
    have = np.ones(len(st), bool)
    miss_pos = {int(s): i for i, s in enumerate(mz_['sid'])}
    for s, i in miss_pos.items():
        if not mz_['ok'][i]:
            have[s] = False

    def fp_of(idx):
        out = np.zeros((len(idx), 2048), np.uint8)
        kr = rows[idx]
        m = kr >= 0
        if m.any():
            srt = np.argsort(kr[m]); kk = kr[m][srt]
            blk = np.asarray(kfp[kk]); tmp = np.empty_like(blk); tmp[srt] = blk
            out[m] = tmp
        for j in np.flatnonzero(~m):
            out[j] = mz_['fp'][miss_pos[int(idx[j])]]
        return out

    # 照会のスペクトル（train.parquet の qidx の行、kit の peaks/metadata）
    need = np.unique(np.concatenate([meta[(int(r.shard), int(r.gid))]['qidx'] for r in sel.itertuples(index=False)]))
    qpath = OUT / f'{HALF}_query_rows.parquet'
    if not qpath.exists():
        sys.path.insert(0, str(POLLERS / 's3ownsc/src/scripts/train'))
        import ownsc_build as OB   # noqa: E402  #352 の extract_query_rows（流し読み）を使う
        OB.extract_query_rows(TRAIN, need, qpath)
    qrows = pd.read_parquet(qpath).set_index('row', drop=False)
    import gc
    gc.collect()
    rss_guard('m23 query rows')
    # 構造の埋め込み E と指紋 B（全構造を質量の順に並べ、窓を連続の切り出しにする）
    mord = np.argsort(mass, kind='mergesort'); msorted = mass[mord]
    Em = np.zeros((len(st), cfg['embedding']), np.float32); fpsum = np.zeros(len(st), np.float32)
    Bm = np.zeros((len(st), 2048), np.uint8)
    with torch.inference_mode():
        for s0 in range(0, len(st), 8192):
            sl = slice(s0, min(s0 + 8192, len(st)))
            Bm[sl] = fp_of(mord[sl])
            F = Bm[sl].astype(np.float32)
            Em[sl] = model.encode_molecules(torch.from_numpy(F)).numpy()
            fpsum[sl] = F.sum(1)
    have_m = have[mord]
    rss_guard('m23 emb')
    sm = pd.read_parquet(SPEC / 'spec_meta.parquet', columns=['sid', 'precursor_mz'])
    m2, m3 = {}, {}
    n_norec = 0
    for r in sel.itertuples(index=False):
        k = (int(r.shard), int(r.gid)); q = meta[k]; t = q['sid']
        assert (sm.sid.values[q['qidx']] == t).all()
        alias = amap[keys[t]]
        recs = []
        for row in qrows.loc[q['qidx']].itertuples(index=False):
            assert abs(float(row.precursor_mz) - float(sm.precursor_mz.values[row.row])) < 1e-6
            try:
                pk, n = feat.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz, cfg['max_peaks'])
                if n < cfg['min_peaks']:
                    continue
                mm, ad = feat.metadata(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev)
                recs.append((pk, n, mm, ad))
            except (ValueError, TypeError):
                continue
        key = f'{k[0]}_{k[1]}'
        if not recs:
            n_norec += 1; m2[key] = []; m3[key] = []; continue
        with torch.inference_mode():
            x = torch.tensor(np.stack([v[0] for v in recs])); ln = torch.tensor([v[1] for v in recs], dtype=torch.long)
            me = torch.tensor(np.stack([v[2] for v in recs])); ad = torch.tensor([v[3] for v in recs], dtype=torch.long)
            Z, P = model.encode_spectra(x, ln, me, ad)
            zbar = Z.mean(0).numpy().astype(np.float32)          # 平均の cos = Z の平均との内積
            prob = torch.sigmoid(P.mean(0)).numpy().astype(np.float64)
        md = set(int(x_) for x_ in np.unique(qmode_all[q['qidx']]))
        wlo = np.searchsorted(msorted, q['target'] - ANALOG_WIN, 'left')
        whi = np.searchsorted(msorted, q['target'] + ANALOG_WIN, 'right')
        w = mord[wlo:whi]
        pm = np.zeros(len(w), bool)
        if 1 in md:
            pm |= pos[w]
        if -1 in md:
            pm |= neg[w]
        keep = pm & have_m[wlo:whi] & ~np.isin(w, np.fromiter(alias, np.int64))
        ws = w[keep]
        s2 = (Em[wlo:whi] @ zbar)[keep]
        o2 = np.lexsort((ws, -s2))[:100]
        m2[key] = [int(x_) for x_ in ws[o2]]
        # M3: 連続 Tanimoto = q·b / (Σq + Σb − q·b)（かたまりごと、b は 0/1）
        pr32 = torch.from_numpy(prob.astype(np.float32))
        inter = np.empty(whi - wlo, np.float32)
        for c0 in range(wlo, whi, 16384):
            c1 = min(whi, c0 + 16384)
            inter[c0 - wlo:c1 - wlo] = (torch.from_numpy(Bm[c0:c1]).float() @ pr32).numpy()
        den = float(prob.sum()) + fpsum[wlo:whi] - inter
        s3 = np.where(den > 0, inter / np.where(den > 0, den, 1), 0.0)[keep]
        o3 = np.lexsort((ws, -s3))[:100]
        m3[key] = [int(x_) for x_ in ws[o3]]
        rss_guard('m23 loop')
    (OUT / 'm23_lists.json').write_text(json.dumps(dict(M2=m2, M3=m3)))
    rec.update(n=len(m2), n_queries_no_usable_spectrum=n_norec, n_struct_no_fp=int((~have).sum()), n_struct=int(len(st)),
               seconds=round(time.time() - t0, 1), max_rss_gib=round(rss_guard('m23 end') / 2 ** 30, 3),
               model_sha256=FOLDQ_SHA256, torch=torch.__version__)
    (OUT / 'm23_run.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(json.dumps(rec, ensure_ascii=False))


def cmd_report(a):
    import pandas as pd
    df, lists = load_prep()
    L = {'M0': {k: v['M0'] for k, v in lists.items()}}
    near = {k: set(v['near']) for k, v in lists.items()}
    if (OUT / 'm1_lists.json').exists():
        L['M1'] = json.loads((OUT / 'm1_lists.json').read_text())
    if (OUT / 'm23_lists.json').exists():
        d = json.loads((OUT / 'm23_lists.json').read_text())
        L['M2'] = d['M2']; L['M3'] = d['M3']
        L['M0uM2'] = {k: interleave(L['M0'][k], L['M2'][k]) for k in L['M0']}
        L['M0uM3'] = {k: interleave(L['M0'][k], L['M3'][k]) for k in L['M0']}
    keys = [f'{s}_{g}' for s, g in zip(df.shard, df.gid)]
    assert set(keys) == set(L['M0'])
    per = {}
    for m, lm in L.items():
        assert set(lm) == set(keys), m
        for kk in (100, 6):
            df[f'{m}_R{kk}'] = [int(reached(lm[k], near[k], kk)) for k in keys]
        df[f'{m}_first'] = [first_rank(lm[k], near[k]) for k in keys]
    res = dict(n=len(df), complete=sorted(L), missing=[m for m in METRICS if m not in L])
    grp = {'all': df}
    for f in FOLDS:
        grp[f] = df[df.fold == f]
    res['by_fold'] = {}
    for gname, g in grp.items():
        e = dict(n=len(g), C_win=int(g.C_win.sum()), C_all=int(g.C_all.sum()))
        for m in L:
            e[f'{m}_R100'] = int(g[f'{m}_R100'].sum()); e[f'{m}_R6'] = int(g[f'{m}_R6'].sum())
        e['C_win_minus_M0_R100'] = e['C_win'] - e['M0_R100']; e['C_all_minus_M0_R100'] = e['C_all'] - e['M0_R100']
        res['by_fold'][gname] = e
    al = res['by_fold']['all']
    res['ceiling_exit'] = ceiling_exit(al['C_win'], al['C_all'], al['M0_R100'])
    stats = {}
    for m in CANDIDATES:
        if m not in L:
            continue
        ox = int(((df[f'{m}_R100'] == 1) & (df.M0_R100 == 0)).sum()); o0 = int(((df[f'{m}_R100'] == 0) & (df.M0_R100 == 1)).sum())
        stats[m] = dict(R100=int(df[f'{m}_R100'].sum()), R6=int(df[f'{m}_R6'].sum()), only_x=ox, only_0=o0, p=mcnemar_greater(ox, o0))
        ox6 = int(((df[f'{m}_R6'] == 1) & (df.M0_R6 == 0)).sum()); o06 = int(((df[f'{m}_R6'] == 0) & (df.M0_R6 == 1)).sum())
        stats[m].update(only_x_R6=ox6, only_0_R6=o06, p_R6_record_only=mcnemar_greater(ox6, o06))
    res['mcnemar_R100_vs_M0'] = stats
    res['choice'] = choose(stats) if not res['missing'] else 'incomplete（全指標がそろうまで選ばない）'
    res['leak_an_queries'] = int((df.leak_an > 0).sum())
    if HALF == 'ver':
        # §2: R_parent は確かめる半分の 1 回の走りの中でだけ、両方の半分について数える（判定には使わない）
        res['half'] = 'ver'
        res['script_sha256'] = sha256_file(__file__)
        res['R_parent'] = dict(ver=r_parent_from(OUT, 'ver', df, lists, L['M2']),
                               sel=r_parent_from(OUT_BY_HALF['sel'], 'sel'))
        res['R_parent']['note'] = ('記録だけ・判定には使わない（#392 事前登録 §2）。R_P0 は対照の親だけの参考値。'
                                   'P0 は §2 のとおり数えのスクリプトの M0 = drop_alias(an_sid, 別名) の上で an_sim ≥ 0.3 の先頭 6 を取る'
                                   '（engine の対照の親は別名を除かないので、漏れの照会〈leak_an > 0〉では §1 の実装と違いうる。'
                                   'all_no_leak はその照会を除いた数）')
    df.to_csv(OUT / 'report_per_query.csv', index=False)
    (OUT / 'report.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


def r_parent_from(out: Path, which: str, df=None, lists=None, m2=None) -> dict:
    """out の置き場所の which の半分の出力（prep・m23・meta）から R_parent を数える。"""
    if df is None:
        df, lists = load_prep(out)
        m2 = json.loads((out / 'm23_lists.json').read_text())['M2']
    assert (df.sid.map(half) == which).all(), which
    meta = load_sel_meta(out, which)['an']
    keys = [f'{s}_{g}' for s, g in zip(df.shard, df.gid)]
    an = {f'{k[0]}_{k[1]}': v for k, v in meta.items()}
    assert set(an) == set(keys) == set(m2) == set(lists), which
    res = r_parent_counts(keys, an, {k: lists[k]['M0'] for k in keys}, m2, {k: set(lists[k]['near']) for k in keys},
                          dict(zip(keys, df.fold)), dict(zip(keys, df.leak_an)))
    res['out'] = str(out)
    res['inputs_sha256'] = {f: sha256_file(out / f) for f in ('prep_per_query.csv', 'prep_lists.json', 'm23_lists.json', f'{which}_meta.pkl')}
    return res


def main(argv=None):
    global OUT, HALF
    ap = argparse.ArgumentParser()
    ap.add_argument('--half', choices=('sel', 'ver'), default='sel')
    ap.add_argument('--out', default=None, help='出力の置き場所（既定は半分ごとの置き場所）')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('prep'); sub.add_parser('kitfp'); sub.add_parser('m23'); sub.add_parser('report')
    p1 = sub.add_parser('m1'); p1.add_argument('--limit', type=int, default=20)
    a = ap.parse_args(argv)
    HALF = a.half
    OUT = Path(a.out) if a.out else OUT_BY_HALF[a.half]
    assert not (a.half == 'sel' and OUT.resolve() == OUT_BY_HALF['ver'].resolve()), '選ぶ半分を確かめる半分の置き場所に書かない'
    assert not (a.half == 'ver' and OUT.resolve() == OUT_BY_HALF['sel'].resolve()), '確かめる半分を選ぶ半分の置き場所に書かない'
    if a.half == 'ver':
        # 確かめる半分は 1 回だけ数える: 各段の出力が既にあれば止まる（上書きしない）。m1 は全照会（--limit 0）だけ
        done = dict(prep='ver_queries.csv', kitfp='kitfp_missing.npz', m1='m1_lists.json', m23='m23_lists.json', report='report.json')
        assert not (OUT / done[a.cmd]).exists(), f'確かめる半分の {a.cmd} は既に回した（{OUT / done[a.cmd]}）。2 回目は回さない'
        assert a.cmd != 'm1' or a.limit == 0, '確かめる半分の m1 は --limit 0 だけ'
    dict(prep=cmd_prep, kitfp=cmd_kitfp, m1=cmd_m1, m23=cmd_m23, report=cmd_report)[a.cmd](a)


if __name__ == '__main__':
    main()
