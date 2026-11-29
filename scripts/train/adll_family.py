"""#187 次の手 (a): 付加イオンの族 `adll` を、版 1（#317 1a）の段 3（CPU の s3）に 7 番目の族として足す。

族の定義はこのファイル 1 か所だけ（生成器 `make_v4b_s3_adll_kernel.py` もノートもここを使う）。
事前登録: #187（docs/research/adduct-s3-variant-prereg.md）。予測器の作り方は PR #344
（`scripts/research/adduct_ll_queryfold.py`、48266b8 からバイトのまま写したもの）。

族（3 列、名前は build_feats と同じく昇順）:
  adll      = Σ_a [y_a ln p_a + (1 − y_a) ln(1 − p_a)]（a は 4 ラベル、p は [1e-6, 1 − 1e-6] でだけ切る）
  adll_gap  = adll − 照会の中の adll の最大（有限のものの中で）
  adll_rank = 照会の中の adll の順位（1 が最大、同点は最小の順位、有限のものの中で）
  y_a(q): 照会 q のスペクトル（qidx の全部）の付加イオンに a があるか。p_a(c): 候補 c の予測
  照会のライブラリが enveda の timsTOF（enveda-180・enveda-np-examples）でなければ 3 列とも NaN（#187 §6、L13）
  p が NaN の候補（SMILES が読めない・鍵が無い）は 3 列とも NaN

予測器（#344 §7 の作り方。ハイパラは #344 と同じ LightGBM の既定）:
  学習の構造 = train の enveda-180 の構造から、TC の照会 fold（np, nplib, syn, plusk, twin）の構造と
  その鍵（生の inchikey14・scorer_key・rawkey）・別名を外したもの（`adduct_ll_queryfold.exclusion`、v3 の鍵は渡さない）
  予測の fold = scorer_key（`key`）の sha256 を 5 で割った余り。fold k の 4 本は fold k 以外の学習の構造で学ぶ
  候補 c の予測は pred_fold(c の key) の 4 本で出す（学習に入っている候補にも入っていない候補にも同じ規則）
"""
import hashlib
import json
import math

import numpy as np

FAMILY = "adll"
LABELS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")      # adduct_ll_queryfold.LABELS と同じ（テスト）
COLS = ("adll", "adll_gap", "adll_rank")                       # build_feats.py と同じく名前の昇順
ONLY = tuple(f"{FAMILY}:{c}" for c in COLS)                    # train_v4_ranker / ranker_query_fold_cv の --only に足す
RANKER_NAMES = tuple(f"{FAMILY}__{c}" for c in COLS)           # ランカーの列名（v4b の 160 列の後ろ）
TC_LIBS = ("enveda-180", "pluskal_ms2", "riken", "gnps", "massbank", "mona", "spectraverse", "msdial",
           "drug_plus", "enveda-np-examples", "masaryk")         # TC casmi/build.py の LIBS（lib の番号）。ノートで照合
ENVEDA_LIB_NAMES = ("enveda-180", "enveda-np-examples")
ENVEDA_LIBS = tuple(TC_LIBS.index(n) for n in ENVEDA_LIB_NAMES)  # (0, 9)
TRAIN_LIB = "enveda-180"
P_CLIP = 1e-6
N_PRED_FOLDS = 5

# L13 の関門（結果の前に固定。#187 の事前登録と同じ値）
L13_MIN_QUERIES = 30          # この数より少ない (型, 組) のセルは G1 の判定に使わない（記録はする）
L13_MAX_NAN_GAP = 0.05        # G1: 正解の行と偽物の行の NaN の割合の差の上限
L13_MIN_FINITE = 0.95         # G2: enveda の照会の行のうち値が有限の割合の下限


def pred_fold(key) -> int:
    """予測の fold（0..4）。鍵の sha256 の 16 進を整数にして 5 で割った余り。"""
    return int(hashlib.sha256(str(key).encode("utf-8")).hexdigest(), 16) % N_PRED_FOLDS


def query_labels(adducts) -> np.ndarray:
    """照会のスペクトルの付加イオンの文字列の並び → 4 ラベルの 0/1（int8）。"""
    s = set(str(a) for a in adducts)
    return np.array([1 if a in s else 0 for a in LABELS], np.int8)


def family_block(y, P, enveda: bool) -> np.ndarray:
    """1 照会の族の行列（n, 3）、列は COLS の順。y: (4,) 0/1、P: (n, 4) の予測（NaN 可）。"""
    P = np.asarray(P, np.float64)
    n = P.shape[0]
    F = np.full((n, len(COLS)), np.nan, np.float32)
    if not enveda or n == 0:
        return F
    y = np.asarray(y, np.float64).reshape(1, -1)
    assert P.shape[1] == len(LABELS) and y.shape[1] == len(LABELS)
    ok = np.isfinite(P).all(1)
    if not ok.any():
        return F
    p = np.clip(P[ok], P_CLIP, 1 - P_CLIP)
    ll = (y * np.log(p) + (1 - y) * np.log(1 - p)).sum(1)
    mx = ll.max()
    # 順位: 1 が最大、同点は最小の順位（自分より厳密に大きいものの数 + 1）
    srt = np.sort(ll)
    rank = len(ll) - np.searchsorted(srt, ll, side="right") + 1
    F[ok, COLS.index("adll")] = ll
    F[ok, COLS.index("adll_gap")] = ll - mx
    F[ok, COLS.index("adll_rank")] = rank
    return F


def training_set(st, train_inchikeys, exclusion_fn, hold_folds):
    """学習の構造（inchikey14 の Index）と鍵（scorer_key）と除外の件数。

    st: train_structs（inchikey14・key・rawkey・sid）に TC の split の fold を付けたもの（無い構造は 'train'）。
    train_inchikeys: enveda-180 の構造（ラベルの index）。exclusion_fn = adduct_ll_queryfold.exclusion。
    """
    import pandas as pd
    ex, cnt = exclusion_fn(st, set(), hold_folds)
    sti = st.set_index("inchikey14")
    e = pd.Index(train_inchikeys)
    in_st = e.isin(sti.index)
    exk = set(sti.index[ex.to_numpy()])
    tr = e[in_st & ~e.isin(list(exk))]
    q = st.fold.isin(list(hold_folds))
    forbidden = set(st.inchikey14[q]) | set(st.key[q].dropna()) | set(st.rawkey[q].dropna())
    keys = sti.key.reindex(tr)
    assert keys.notna().all(), "学習の構造に scorer_key が無い"
    leak = dict(raw=int(pd.Index(tr).isin(list(forbidden)).sum()),
                key=int(keys.isin(forbidden).sum()),
                rawkey=int(sti.rawkey.reindex(tr).isin(forbidden).sum()))
    assert all(v == 0 for v in leak.values()), leak
    cnt.update(enveda_structures=int(len(e)), enveda_not_in_train_structs=int((~in_st).sum()),
               train_structures=int(len(tr)), leak_check=leak)
    return tr, keys.to_numpy().astype(object), cnt


def fit_predictors(X, Y, keys, params, rounds, lgb=None):
    """予測の fold ごとに 4 本（計 20 本）。models[k][j] は fold k 以外で学んだラベル j の模型。

    戻り値: (models, train_keys_by_fold) — 後者は漏れの assert（check_oof）用。
    """
    if lgb is None:
        import lightgbm as lgb
    folds = np.array([pred_fold(k) for k in keys])
    models, tk = {}, {}
    for k in range(N_PRED_FOLDS):
        m = folds != k
        tk[k] = set(keys[m])
        models[k] = []
        for j in range(len(LABELS)):
            ds = lgb.Dataset(X[m], label=Y[m, j], free_raw_data=True)
            models[k].append(lgb.train(params, ds, num_boost_round=rounds))
    return models, tk, folds


def check_oof(cand_keys, train_keys_by_fold) -> dict:
    """どの候補も、その候補の鍵を学習に含まない模型で採点されるか（数を返し、1 件でもあれば assert）。"""
    bad = 0
    for c in cand_keys:
        if c is None:
            continue
        if c in train_keys_by_fold[pred_fold(c)]:
            bad += 1
    assert bad == 0, f"{bad} 件の候補が自分の鍵を学習に含む模型で採点される"
    return dict(n_checked=int(sum(c is not None for c in cand_keys)), n_bad=bad)


def predict(models, keys, X, ok):
    """鍵ごとの予測（n, 4）。ok が False（SMILES が読めない）か鍵が None の行は NaN。"""
    n = len(keys)
    P = np.full((n, len(LABELS)), np.nan, np.float64)
    fk = np.array([pred_fold(k) if k is not None else -1 for k in keys])
    for k in range(N_PRED_FOLDS):
        m = (fk == k) & np.asarray(ok, bool)
        if m.any():
            for j in range(len(LABELS)):
                P[m, j] = models[k][j].predict(X[m])
    return P


def write_family_npz(path, ugs, blocks):
    """TC build_feats.py と同じ形式（ug (q,), n (q,), F (rows, 3) float32, names (3,)）。NaN を許す（build_feats は許さない）。"""
    F = np.concatenate(blocks).astype(np.float32) if blocks else np.zeros((0, len(COLS)), np.float32)
    np.savez(path, ug=np.asarray(ugs, np.int64), n=np.array([len(b) for b in blocks], np.int64), F=F,
             names=np.array(list(COLS)))


# ---------------------------------------------------------------- L13 の点検（学習の行で、正解と偽物の分布を型ごとに数える）

def l13_counts(df) -> dict:
    """df: 正解のある enveda の照会の行（列 ug, fold, regime, y, finite, in_pred_train, adll_rank）。

    (型, 組) ごとに: 照会の数、正解の行と偽物の行の NaN の割合、偽物のうち予測器の学習に入っている割合
    （正解は構造上 0）、adll だけで正解が 1 位の割合（記録だけ）。
    """
    out = {}
    for (t, r), d in list(df.groupby(["fold", "regime"])) + [(("all", "all"), df)]:
        tr = d[d.y > 0]
        de = d[d.y <= 0]
        nq = int(d.ug.nunique())
        top1 = tr[tr.finite].adll_rank.eq(1).groupby(tr[tr.finite].ug).max()
        out[f"{t}|{r}"] = dict(
            n_queries=nq, n_truth_rows=int(len(tr)), n_decoy_rows=int(len(de)),
            nan_truth=float((~tr.finite).mean()) if len(tr) else None,
            nan_decoy=float((~de.finite).mean()) if len(de) else None,
            in_pred_train_truth=float(tr.in_pred_train.mean()) if len(tr) else None,
            in_pred_train_decoy=float(de.in_pred_train.mean()) if len(de) else None,
            truth_top1_by_adll=float(top1.mean()) if len(top1) else None)
    return out


SRC_CLASSES = ("gen", "pool_train_only", "pool_coconut_only", "pool_both", "pool_other")


def src_class(pid: int, pool_src) -> str:
    """候補の出どころ: 生成（pid < 0）か、プールの src（v2 プール: 1 = train だけ、2 = COCONUT だけ、3 = 両方、#162）。"""
    if pid < 0:
        return "gen"
    return {1: "pool_train_only", 2: "pool_coconut_only", 3: "pool_both"}.get(int(pool_src[pid]), "pool_other")


def l13_provenance(df) -> dict:
    """記録だけ（止めない）。df は l13_counts の列 ＋ adll・src。型ごと（と all）に、出どころ × 予測器の学習に入っているか
    の組ごとの数: 正解と偽物の行の数、NaN の割合、adll だけで正解より上に来る偽物の割合（正解の adll が有限の照会で）。"""
    out = {}
    tv = df[(df.y > 0) & df.finite].groupby("ug").adll.max()
    for t, d in list(df.groupby("fold")) + [("all", df)]:
        cell = {}
        for (sc, ip), g in d.groupby(["src", "in_pred_train"]):
            tr, de = g[g.y > 0], g[g.y <= 0]
            dt = de[de.finite & de.ug.isin(tv.index)]
            above = (dt.adll.to_numpy() > tv.reindex(dt.ug).to_numpy()) if len(dt) else np.zeros(0, bool)
            cell[f"{sc}|in_pred_train={bool(ip)}"] = dict(
                n_truth_rows=int(len(tr)), n_decoy_rows=int(len(de)),
                nan_truth=float((~tr.finite).mean()) if len(tr) else None,
                nan_decoy=float((~de.finite).mean()) if len(de) else None,
                decoy_above_truth=float(above.mean()) if len(above) else None)
        out[str(t)] = cell
    return out


def l13_gate(counts: dict, finite_frac_enveda: float) -> dict:
    """G1: NaN の割合の差（正解 − 偽物）が L13_MAX_NAN_GAP を超えるセル（照会 ≥ L13_MIN_QUERIES）があれば止める。
    G2: enveda の照会の行で有限の割合が L13_MIN_FINITE 未満なら止める。
    G0: 正解の行が予測器の学習に入っていれば止める（構造上 0 のはず）。"""
    reasons = []
    for cell, c in counts.items():
        if c["n_truth_rows"] and c["in_pred_train_truth"]:
            reasons.append(f"G0 {cell}: 正解の行の {c['in_pred_train_truth']:.3f} が予測器の学習に入っている")
        if cell == "all|all" or c["n_queries"] < L13_MIN_QUERIES or c["nan_truth"] is None or c["nan_decoy"] is None:
            continue
        gap = abs(c["nan_truth"] - c["nan_decoy"])
        if gap > L13_MAX_NAN_GAP:
            reasons.append(f"G1 {cell}: NaN の割合の差 {gap:.3f} > {L13_MAX_NAN_GAP}")
    if not (finite_frac_enveda >= L13_MIN_FINITE):
        reasons.append(f"G2: enveda の照会の行の有限の割合 {finite_frac_enveda:.3f} < {L13_MIN_FINITE}")
    return dict(ok=not reasons, reasons=reasons, rule=dict(min_queries=L13_MIN_QUERIES, max_nan_gap=L13_MAX_NAN_GAP,
                                                         min_finite=L13_MIN_FINITE))


def save_predictors(path, models, train_keys_by_fold) -> dict:
    """予測器 20 本を 1 つの pickle に保存する（提出でも同じ 20 本を pred_fold の規則で使う。事前登録 §2）。
    中身: labels、n_pred_folds、fold ごとの 4 本の model_to_string、fold ごとの学習の鍵の数。"""
    import pickle
    blob = dict(labels=list(LABELS), n_pred_folds=N_PRED_FOLDS, rule="pred_fold = sha256(scorer_key) mod 5",
                models={k: [m.model_to_string() for m in models[k]] for k in range(N_PRED_FOLDS)},
                n_train_keys={k: len(train_keys_by_fold[k]) for k in range(N_PRED_FOLDS)})
    with open(path, "wb") as fh:
        pickle.dump(blob, fh, protocol=4)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return dict(path=str(path), sha256=h, n_models=sum(len(models[k]) for k in range(N_PRED_FOLDS)))


def feature_layout_ok(names, v4b_features) -> bool:
    """段 3・CV の列が「v4b の 160 列 ＋ adll の 3 列（この順）」か。"""
    return list(names) == list(v4b_features) + list(RANKER_NAMES)


def dumps(x) -> str:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not math.isfinite(float(o)) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, set):
            return sorted(o)
        return str(o)
    return json.dumps(x, default=conv, ensure_ascii=False, indent=1)
