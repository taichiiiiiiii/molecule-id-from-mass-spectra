#!/usr/bin/env python3
"""Issue #187 次の手 (a) の下準備: 付加イオンの組の予測器を、TC の照会 fold で漏れが無いように作って測る。

ランカー（版 2 の v4b の学び直し）の入力の族「候補ごとの付加イオンの組の対数尤度」の部品。ここではランカーは作らない。
予測器が照会 fold の構造（学習に入れない構造）で当たるか（ラベルごとの ROC AUC と分子のブートストラップの 95% 区間）
だけを測る。v3 では採点しない（#187 §6.2）。

設計（結果の前に #187 に固定した。公開ノートの APRIOR の値は写さない）:
- ラベル: train の enveda-180 の行で、構造（inchikey14）が 4 種の付加イオン（[M+H]+・[M-H]-・[M+CH2O2-H]-・[M+Na]+）の
  それぞれで記録されたか（1/0）。4 本の二値分類器
- 入力: Morgan のカウント（半径 2、1,024）＋ RDKit の記述子の全部（`Descriptors.CalcMolDescriptors`、217 個）。
  SMILES は train.parquet の normalized_smiles（構造ごとにファイルの順で最初のもの）。inf と |x| > 1e30 は NaN にする
- 模型: LightGBM の既定のハイパラ（objective=binary、100 回、seed 0、num_threads 6、verbose -1）。値を見て選び直さない
- 学習から外すもの: TC の照会 fold（split.parquet、sha256 d05a2f9f…649656 の fold ∈ {np, nplib, syn, plusk, twin}）
  の構造と、v3 の 4 集合（v3_c1・v3_c2・enveda_v1・v3_c2n）の `drop_keys.txt` の鍵。train_structs の生の inchikey14・
  scorer_key（`key`）・`rawkey` のどれかが鍵の集合に入る構造と、それと同じ scorer_key を持つ構造（別名）をすべて外す
- 測る構造: 照会 fold の構造のうち fold ∈ {np, nplib, syn, plusk} で enveda の timsTOF の行（enveda-180 または
  enveda-np-examples）を持つもの（型 = fold）。評価のラベルはその 2 つのライブラリの行から作る
  （修正 1、結果の前に #187 に記録: np 型の 250 構造は enveda-np-examples にしか行が無く、enveda-180 の行は 0。
  学習のラベルは enveda-180 の行だけのまま）
- 2 つの見かた（どちらかを後から選ばない）:
  - full: 評価のライブラリ（EVAL_LIBS）の全スペクトルでのラベル
  - test_like: 可視の test の 7 種の付加イオンのスペクトルだけ残し、構造ごとに ceil(n/2) 本へ間引いてからのラベル
    （間引き: 行を (inchikey14, ファイルの行番号) で並べ、default_rng(0) の一様乱数を順に振り、構造の中で乱数の
    小さい順に ceil(n/2) 本を残す）。7 種の行が 0 本の構造は数えない
  学習のラベルは full の 1 通りだけ（予測器は 1 組。見かたは評価のラベルだけを変える）
- 区間: 型・ラベル・見かたごとに、分子を復元抽出するブートストラップ（B = 2000、各セルで default_rng(0)）の
  2.5・97.5 パーセンタイル。片方のクラスしか無い抽出は捨てて数を記録する
- 判定の規則（#187 に固定）: test_like の np 型で、4 ラベルのうち 1 つ以上で AUC の 95% 区間の下限 > 0.5 なら
  「ランカーの入力の族の事前登録の下書きを書く」、1 つも無ければ「入れない」

段:
    # 1) 下準備（学習も評価もしない）: 除外の数、評価の分子数、陽性の数、Hanley–McNeil の予想の区間の幅
    .venv/bin/python scripts/research/adduct_ll_queryfold.py --stage prep --out-dir outputs/local_eval/adduct_ll_queryfold
    # 2) 当てはめと評価（prep の数と同じであることを確かめてから）
    .venv/bin/python scripts/research/adduct_ll_queryfold.py --stage fit --out-dir outputs/local_eval/adduct_ll_queryfold

メモリ: train.parquet は row group ごとに 4 列だけ読む（`pq.ParquetFile(buffer_size=1<<20, pre_buffer=False)`）。
特徴は float32（約 18 万 × 1,241 で約 0.9 GB）。集合の判定は pandas の isin。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data/train.parquet"
STRUCTS = ROOT / "data/ext/v4g/casmi26-v2-pool/train_structs.parquet"
SPLIT = ROOT / "data/ext/lineage_audit/split.parquet"
HOLDOUT_DIR = ROOT / "data/holdouts"
SPLIT_SHA = "d05a2f9f71cffd480b92581c458547f7aeb782436b07af4fbf8f696f96649656"
LIB = "enveda-180"
# 評価のラベルに使う enveda 自身の timsTOF のライブラリ（np 型 = enveda-np-examples の 250 構造。enveda-180 の行が無い）
EVAL_LIBS = ("enveda-180", "enveda-np-examples")
LABELS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")
HOLD_FOLDS = ("np", "nplib", "syn", "plusk", "twin")      # TC 06_train_fpnet.py の --holdout 既定
TYPES = ("np", "nplib", "syn", "plusk")                    # TC simulate_v1ctx.py の --folds 既定
V3_SETS = ("v3_c1", "v3_c2", "enveda_v1", "v3_c2n")
# 可視の test に現れる付加イオン（docs/research/adduct-set-counts.json の visible_vocab と同じ）
VISIBLE_VOCAB = ("[M+CH2O2-H]-", "[M+Cl]-", "[M+H]+", "[M+K]+", "[M+NH4]+", "[M+Na]+", "[M-H]-")
VIEWS = ("full", "test_like")
LGB_PARAMS = {"objective": "binary", "seed": 0, "verbose": -1, "num_threads": 6}
NUM_ROUNDS = 100                                           # LightGBM の既定の num_iterations
B_BOOT = 2000
MORGAN_RADIUS, MORGAN_BITS = 2, 1024


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 読み込み

def read_enveda_rows(path: Path, libs=EVAL_LIBS, batch: int = 8192) -> pd.DataFrame:
    """train.parquet の libs の行（row: ファイルの行番号、lib、inchikey14、smiles、adduct）。"""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False)
    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "adduct"]
    parts, off = [], 0
    for b in f.iter_batches(batch_size=batch, columns=cols):
        m = pc.is_in(b["ingest_lib"], value_set=pa.array(list(libs)))
        idx = np.flatnonzero(np.asarray(m.fill_null(False)))
        if len(idx):
            d = b.filter(m).to_pandas()[cols]
            d.insert(0, "row", idx + off)
            parts.append(d)
        off += b.num_rows
    df = pd.concat(parts, ignore_index=True).rename(columns={"normalized_smiles": "smiles", "ingest_lib": "lib"})
    df["adduct"] = df["adduct"].fillna("").astype(str)
    return df


def labels_from_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """構造（inchikey14）ごとの 4 ラベル（int8）。行の無いラベルは 0。index は inchikey14 の昇順。"""
    out = pd.DataFrame(index=pd.Index(sorted(rows.inchikey14.unique()), name="inchikey14"))
    for a in LABELS:
        pos = set(rows.inchikey14[rows.adduct == a])
        out[a] = out.index.isin(pos).astype(np.int8)
    return out


def thin_rows(rows: pd.DataFrame, vocab=VISIBLE_VOCAB, seed: int = 0) -> pd.DataFrame:
    """test に合わせた見かた: vocab の付加イオンの行だけ残し、構造ごとに ceil(n/2) 本へ間引く（決定的）。"""
    d = rows[rows.adduct.isin(list(vocab))].sort_values(["inchikey14", "row"], kind="mergesort").reset_index(drop=True)
    u = np.random.default_rng(seed).random(len(d))
    d = d.assign(_u=u)
    n = d.groupby("inchikey14")["row"].transform("size").to_numpy()
    r = d.groupby("inchikey14")["_u"].rank(method="first").to_numpy()   # 1 始まり
    keep = r <= np.ceil(n / 2)
    return d.loc[keep, rows.columns].reset_index(drop=True)


def first_smiles(rows: pd.DataFrame) -> pd.Series:
    return rows.sort_values("row", kind="mergesort").groupby("inchikey14")["smiles"].first()


# ---------------------------------------------------------------- 除外

def read_drop_keys(holdout_dir: Path, sets=V3_SETS) -> dict[str, set[str]]:
    return {s: set((holdout_dir / s / "drop_keys.txt").read_text().split()) for s in sets}


def exclusion(st: pd.DataFrame, v3_keys: set[str], hold_folds=HOLD_FOLDS) -> tuple[pd.Series, dict]:
    """st（inchikey14・key・rawkey・fold）から学習で外す構造の印と、理由ごとの件数。

    鍵の集合 K = 照会 fold の構造の {inchikey14, key, rawkey} ∪ v3 の drop_keys。
    直接: inchikey14・key・rawkey のどれかが K にある。別名: 直接の構造と同じ key を持つ（直接でない）構造。
    """
    q = st.fold.isin(list(hold_folds))
    kq = set(st.inchikey14[q]) | set(st.key[q].dropna()) | set(st.rawkey[q].dropna())
    K = kq | set(v3_keys)
    h_raw = st.inchikey14.isin(K)
    h_key = st.key.isin(K)
    h_rk = st.rawkey.isin(K)
    direct = h_raw | h_key | h_rk
    canon = set(st.key[direct].dropna())
    alias = st.key.isin(canon) & ~direct
    ex = direct | alias
    v3_only = set(v3_keys) - kq
    hv = st.inchikey14.isin(v3_only) | st.key.isin(v3_only) | st.rawkey.isin(v3_only)
    cnt = dict(
        keys_query_folds=len(kq), keys_v3=len(set(v3_keys)), keys_union=len(K),
        structures_query_folds=int(q.sum()),
        hit_raw_inchikey14=int(h_raw.sum()), hit_scorer_key=int(h_key.sum()), hit_rawkey=int(h_rk.sum()),
        hit_scorer_key_not_raw=int((h_key & ~h_raw).sum()), hit_rawkey_only=int((h_rk & ~h_raw & ~h_key).sum()),
        direct=int(direct.sum()), alias_added=int(alias.sum()), excluded=int(ex.sum()),
        excluded_outside_query_folds=int((ex & ~q).sum()),
        v3_hit_structures_outside_query_folds=int((hv & ~q).sum()),
    )
    return ex, cnt


def build_sets(train_index: pd.Index, eval_index: pd.Index, st: pd.DataFrame, v3_keys: set[str]) -> dict:
    """学習の構造（train_index = enveda-180 の構造から除外を引く）と評価の構造（eval_index のうち型つき）。
    漏れが無いことを assert する。"""
    ex, cnt = exclusion(st, v3_keys)
    sti = st.set_index("inchikey14")
    e = train_index
    in_st = e.isin(sti.index)
    missing = e[~in_st]
    # train_structs に無い enveda-180 の構造は鍵を確かめられないので、学習にも評価にも使わない（数を記録）
    exk = set(sti.index[ex.to_numpy()])
    train = e[in_st & ~e.isin(list(exk))]
    assert eval_index.isin(sti.index).all(), "評価の構造が train_structs に無い"
    fold = sti.fold.reindex(eval_index)
    ev = pd.Series(fold[fold.isin(list(TYPES))], name="type")
    # 漏れの点検: 学習の構造の鍵（生・key・rawkey）に、照会 fold の構造の鍵と v3 の鍵が 1 つも無い
    q = st.fold.isin(list(HOLD_FOLDS))
    forbidden = set(st.inchikey14[q]) | set(st.key[q].dropna()) | set(st.rawkey[q].dropna()) | set(v3_keys)
    tr = sti.loc[train]
    leak = dict(raw=int(pd.Index(train).isin(list(forbidden)).sum()),
                key=int(tr.key.isin(forbidden).sum()), rawkey=int(tr.rawkey.isin(forbidden).sum()),
                eval_in_train=int(ev.index.isin(train).sum()))
    assert all(v == 0 for v in leak.values()), leak
    cnt.update(enveda_structures=int(len(e)), enveda_not_in_train_structs=int(len(missing)),
               enveda_excluded=int(e.isin(list(exk)).sum()), train_structures=int(len(train)),
               leak_check=leak)
    return dict(train=pd.Index(train), eval=ev, counts=cnt)


# ---------------------------------------------------------------- 特徴

def _feat_one(smi: str):
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    g = _feat_one.__dict__.setdefault("g", rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS,
                                                                                     fpSize=MORGAN_BITS))
    nd = len(Descriptors.descList)
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return np.full(MORGAN_BITS + nd, np.nan, np.float32), False
    fp = g.GetCountFingerprintAsNumPy(m).astype(np.float32)
    d = Descriptors.CalcMolDescriptors(m)
    dv = np.array([d[n] for n, _ in Descriptors.descList], dtype=np.float64)
    dv[~np.isfinite(dv) | (np.abs(dv) > 1e30)] = np.nan
    return np.concatenate([fp, dv.astype(np.float32)]), True


def _feat_chunk(smis):
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = [_feat_one(s) for s in smis]
    return np.stack([o[0] for o in out]), np.array([o[1] for o in out])


def feature_names() -> list[str]:
    from rdkit.Chem import Descriptors
    return [f"morgan_{i}" for i in range(MORGAN_BITS)] + [f"desc_{n}" for n, _ in Descriptors.descList]


def featurize(smiles: list[str], workers: int = 6, chunk: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    chunks = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    if workers <= 1:
        res = [_feat_chunk(c) for c in chunks]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            res = pool.map(_feat_chunk, chunks)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


# ---------------------------------------------------------------- 指標

def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC（同点は平均順位）。片方のクラスが無ければ NaN。"""
    y = np.asarray(y).astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = pd.Series(np.asarray(s, dtype=np.float64)).rank(method="average").to_numpy()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def boot_ci(y: np.ndarray, s: np.ndarray, B: int = B_BOOT, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    vals, skipped = [], 0
    for _ in range(B):
        i = rng.integers(0, n, n)
        a = auc(y[i], s[i])
        if math.isnan(a):
            skipped += 1
        else:
            vals.append(a)
    if not vals:
        return dict(lo=None, hi=None, skipped=skipped)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return dict(lo=float(lo), hi=float(hi), skipped=skipped)


def hanley_mcneil_halfwidth(a: float, npos: int, nneg: int) -> float | None:
    """Hanley & McNeil (1982) の AUC の SE から、95% 区間の半幅 1.96·SE。"""
    if npos == 0 or nneg == 0:
        return None
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    var = (a * (1 - a) + (npos - 1) * (q1 - a * a) + (nneg - 1) * (q2 - a * a)) / (npos * nneg)
    return 1.96 * math.sqrt(var)


def decide(table: list[dict]) -> dict:
    """規則: test_like の np 型で 4 ラベルのうち 1 つ以上で下限 > 0.5 → draft、無ければ exclude。"""
    hits = [r["label"] for r in table if r["view"] == "test_like" and r["type"] == "np"
            and r.get("ci_lo") is not None and r["ci_lo"] > 0.5]
    return dict(rule="test_like × np: any label with bootstrap 95% CI lower bound > 0.5",
                labels_passing=hits, verdict="draft_ranker_feature_prereg" if hits else "do_not_add")


# ---------------------------------------------------------------- 本体

def prepare(a) -> dict:
    t0 = time.time()
    assert sha256(a.split) == SPLIT_SHA, "split.parquet の sha256 が想定と違う"
    rows = read_enveda_rows(a.train)
    st = pd.read_parquet(a.structs, columns=["sid", "inchikey14", "key", "rawkey"])
    sp = pd.read_parquet(a.split, columns=["sid", "fold"])
    st = st.merge(sp, on="sid", how="left", validate="one_to_one")
    st["fold"] = st.fold.fillna("train")
    assert st.inchikey14.is_unique
    dk = read_drop_keys(a.holdout_dir)
    v3 = set().union(*dk.values())
    lab_train = labels_from_rows(rows[rows.lib == LIB])
    lab = {"full": labels_from_rows(rows), "test_like": labels_from_rows(thin_rows(rows))}
    sets = build_sets(lab_train.index, lab["full"].index, st, v3)
    sets["lab_train"] = lab_train
    ev = sets["eval"]
    pos = {}
    hm = []
    for view in VIEWS:
        L = lab[view]
        for t in TYPES + ("all",):
            idx = ev.index if t == "all" else ev.index[ev.to_numpy() == t]
            idx = idx[idx.isin(L.index)]
            for lb in LABELS:
                y = L.loc[idx, lb].to_numpy()
                npos, nneg = int(y.sum()), int(len(y) - y.sum())
                pos[f"{view}|{t}|{lb}"] = dict(n=int(len(y)), pos=npos, neg=nneg)
                hm.append(dict(view=view, type=t, label=lb, n=int(len(y)), pos=npos, neg=nneg,
                               hm_halfwidth_auc08=hanley_mcneil_halfwidth(0.8, npos, nneg)))
    trl = lab_train.loc[sets["train"]]
    info = dict(
        inputs={"train": dict(path=str(a.train), rows_by_lib={k: int(v) for k, v in rows.lib.value_counts().items()}),
                "train_structs": dict(path=str(a.structs), sha256=sha256(a.structs)),
                "split": dict(path=str(a.split), sha256=SPLIT_SHA),
                "drop_keys": {s: dict(n=len(k), sha256=sha256(a.holdout_dir / s / "drop_keys.txt"))
                              for s, k in dk.items()}},
        design=dict(labels=list(LABELS), train_lib=LIB, eval_libs=list(EVAL_LIBS), views=list(VIEWS), visible_vocab=list(VISIBLE_VOCAB),
                    lgb_params=LGB_PARAMS, num_rounds=NUM_ROUNDS, morgan=[MORGAN_RADIUS, MORGAN_BITS],
                    bootstrap=dict(B=B_BOOT, seed=0), hold_folds=list(HOLD_FOLDS), types=list(TYPES)),
        exclusion=sets["counts"],
        eval_structures={t: int((ev == t).sum()) for t in TYPES},
        test_like_rows=int(len(thin_rows(rows))),
        train_label_pos={lb: int(trl[lb].sum()) for lb in LABELS},
        eval_counts=pos, hanley_mcneil=hm, seconds=round(time.time() - t0, 1))
    return dict(info=info, rows=rows, lab=lab, sets=sets)


def fit_and_eval(P: dict, a) -> dict:
    import lightgbm as lgb
    t0 = time.time()
    rows, lab, sets = P["rows"], P["lab"], P["sets"]
    smi = first_smiles(rows)
    tr_idx, ev = sets["train"], sets["eval"]
    Xtr, ok_tr = featurize(smi.loc[tr_idx].tolist(), workers=a.workers)
    Xev, ok_ev = featurize(smi.loc[ev.index].tolist(), workers=a.workers)
    t_feat = time.time() - t0
    names = feature_names()
    preds = pd.DataFrame(index=ev.index)
    preds["type"] = ev
    for lb in LABELS:
        y = sets["lab_train"].loc[tr_idx, lb].to_numpy()
        ds = lgb.Dataset(Xtr, label=y, feature_name=names, free_raw_data=True)
        bst = lgb.train(LGB_PARAMS, ds, num_boost_round=NUM_ROUNDS)
        preds[lb] = bst.predict(Xev)
        assert np.isfinite(preds[lb]).all()
    table = []
    for view in VIEWS:
        L = lab[view]
        for t in TYPES + ("all",):
            idx = ev.index if t == "all" else ev.index[ev.to_numpy() == t]
            idx = idx[idx.isin(L.index)]
            for lb in LABELS:
                y = L.loc[idx, lb].to_numpy().astype(bool)
                s = preds.loc[idx, lb].to_numpy()
                ci = boot_ci(y, s)
                table.append(dict(view=view, type=t, label=lb, n=int(len(y)), pos=int(y.sum()),
                                  auc=auc(y, s), ci_lo=ci["lo"], ci_hi=ci["hi"], boot_skipped=ci["skipped"]))
    import rdkit
    res = dict(table=table, decision=decide(table),
               featurize=dict(train=int(len(tr_idx)), train_parse_fail=int((~ok_tr).sum()),
                              eval=int(len(ev)), eval_parse_fail=int((~ok_ev).sum()), n_features=len(names),
                              seconds=round(t_feat, 1)),
               versions=dict(rdkit=rdkit.__version__, lightgbm=lgb.__version__, numpy=np.__version__,
                             python=sys.version.split()[0]),
               seconds=round(time.time() - t0, 1))
    preds.to_parquet(Path(a.out_dir) / "eval_predictions.parquet")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("prep", "fit"), required=True)
    ap.add_argument("--train", type=Path, default=TRAIN)
    ap.add_argument("--structs", type=Path, default=STRUCTS)
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--holdout-dir", type=Path, default=HOLDOUT_DIR)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/local_eval/adduct_ll_queryfold")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    P = prepare(a)
    prep_p = a.out_dir / "prep.json"
    body = json.dumps(P["info"] | {"seconds": None}, ensure_ascii=False, indent=1, sort_keys=True)
    if a.stage == "prep":
        prep_p.write_text(body + "\n")
        print(body)
        return
    # fit: 下準備の数が、#187 に固定したときの prep.json と同じであることを確かめる
    assert prep_p.exists(), "先に --stage prep を走らせる"
    assert prep_p.read_text() == body + "\n", "prep.json と今の下準備の数が違う"
    res = fit_and_eval(P, a)
    res["prep_json_sha256"] = sha256(prep_p)
    (a.out_dir / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    for r in res["table"]:
        print(r["view"], r["type"], r["label"], r["n"], r["pos"],
              None if math.isnan(r["auc"]) else round(r["auc"], 4), r["ci_lo"] and round(r["ci_lo"], 4),
              r["ci_hi"] and round(r["ci_hi"], 4))
    print(json.dumps(res["decision"], ensure_ascii=False))


if __name__ == "__main__":
    main()
