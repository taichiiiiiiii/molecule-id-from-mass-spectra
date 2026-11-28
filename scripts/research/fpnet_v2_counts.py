#!/usr/bin/env python3
"""FPNet 版 2 の事前登録（Issue #315 指摘 3・(g)）のための数え上げ。学習・採点はしない。

(1) NP 抽出の母数: TC の split（`data/ext/lineage_audit/split.parquet` = TC `04_make_split.py` の出力と同じ fold の数）で
    学習に残る構造（fold == 'train'。版 1 と同じ外し方 np,nplib,syn,plusk,twin）のうち COCONUT にある構造の数。
    COCONUT の判定は 2 通りを並べる:
      (a) pool の定義: 正準の鍵 `key` が v2-pool `pool_meta` の src ∈ {2,3} の key にある（TC の pool の作り方そのもの）
      (b) 元データ: COCONUT CSV（coconut_csv-09-2026.csv）の standard_inchi_key の先頭 14 文字に、構造の
          生の inchikey14 または正準の key が入る（(a) と独立な確認）
    さらに順に除いた数を出す: v3 の正解 → dev の正解（ラベル付きホールドアウトの truth.csv すべて）→ 見える test の正解（sub_test）。
    除く判定は生の鍵と正準の鍵の両方で行い、同じ正準の鍵を持つ構造（互変異性体の別名）もまとめて除く。
    スペクトルの本数と（構造, 極性）の組の数も出す（TC `traindata.Data` の tr・tr_groups と同じ定義）。
(2) ランカーの照会（TC `fe_v4/simulate_v1ctx.py` の既定: folds np,nplib,syn,plusk、regimes c1,c2,c3、qlibs 2）の
    (fold × regime) ごとの構造の数と照会の数。`Ctx.draw` の規則を spec_meta から数える。付加イオンの ok の判定は
    スペクトルの抜き取り（rng）に依るので、下限（その lib の全スペクトルが既知の付加イオン）と上限（ok を無視）を出す。

メモリ: COCONUT CSV は standard_inchi_key の 1 列だけ読む。spec_meta は 4 列だけ。ピーク < 3 GB（/usr/bin/time -l で確認）。
集合の判定は pandas の isin（np.isin は使わない）。

    .venv/bin/python scripts/research/fpnet_v2_counts.py --out outputs/local_eval/fpnet_v2_counts.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "data/ext/lineage_audit/split.parquet"
STRUCTS = ROOT / "data/ext/v4g/casmi26-v2-pool/train_structs.parquet"
POOL = ROOT / "data/ext/v4g/casmi26-v2-pool/pool_meta.parquet"
SPEC_META = ROOT / "data/casmi26-spec-cache/cache/spec_meta.parquet"
COCONUT = ROOT / "outputs/engine2_fp_retrain/work/ext/coconut_csv-09-2026.csv"
CODE = ROOT / "data/casmi26-fpnet-code"
HOLD_FOLDS = ("np", "nplib", "syn", "plusk", "twin")    # TC 06_train_fpnet.py の --holdout 既定
QUERY_FOLDS = ("np", "nplib", "syn", "plusk")           # TC simulate_v1ctx.py の --folds 既定
V3_SETS = ("v3_c1", "v3_c2", "v3_c2n")
VISIBLE_TEST = "sub_test"
# 見える test の正解: sub_test/truth.csv は鍵が空のダミーなので、train との完全一致（best_cos = 1.0、400/400、#311）の鍵を使う
VISIBLE_MATCH = ROOT / "outputs/test_library_match.parquet"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def truth_files() -> dict[str, list[Path]]:
    """名前 → truth.csv のパス（同じ名前が複数の場所にあれば全部）。"""
    out: dict[str, list[Path]] = {}
    pats = ["outputs/holdouts/*/truth.csv", "data/holdouts/*/truth.csv", "outputs/local_eval/*/truth.csv"]
    for pat in pats:
        for p in sorted(glob.glob(str(ROOT / pat))):
            out.setdefault(Path(p).parent.name, []).append(Path(p))
    return out


def truth_keys(paths: list[Path]) -> set[str]:
    ks: set[str] = set()
    for p in paths:
        d = pd.read_csv(p, usecols=lambda c: c in ("inchikey14", "scorer_key"))
        for c in d.columns:
            ks |= set(d[c].dropna().astype(str))
    return ks


def expand_by_canon(keys: set[str], st: pd.DataFrame) -> pd.Series:
    """構造ごとに「除く」かどうか: 生の鍵・正準の鍵のどちらかが keys にある構造の正準の鍵を集め、その鍵を持つ構造を全部除く。"""
    hit = st.inchikey14.isin(keys) | st.key.isin(keys) | st.rawkey.isin(keys)
    canon = set(st.key[hit])
    return hit | st.key.isin(canon)


def count_block(mask_struct: pd.Series, st: pd.DataFrame, spec_sid: np.ndarray, spec_mode: np.ndarray,
                spec_ok: np.ndarray) -> dict:
    sids = st.sid.to_numpy()[mask_struct.to_numpy()]
    sel = np.zeros(int(st.sid.max()) + 1, bool)
    sel[sids] = True
    sp = sel[spec_sid] & spec_ok
    groups = np.unique(spec_sid[sp] * 2 + (spec_mode[sp] > 0))
    return dict(structures=int(len(sids)), structures_with_spectra=int(len(np.unique(spec_sid[sp]))),
                spectra=int(sp.sum()), groups=int(len(groups)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/local_eval/fpnet_v2_counts.json"))
    a = ap.parse_args()
    t0 = time.time()
    sys.path.insert(0, str(CODE))
    from casmi import chem  # noqa: E402  (ADDUCT_LIST、TC と同じ公開コード)

    split = pd.read_parquet(SPLIT)
    st = pd.read_parquet(STRUCTS, columns=["sid", "inchikey14", "key", "rawkey", "n_spec"])
    assert (st.sid.to_numpy() == np.arange(len(st))).all()
    st = st.merge(split[["sid", "fold"]], on="sid", how="left", validate="one_to_one")
    st["fold"] = st.fold.fillna("train")
    fold_counts = st.fold.value_counts().to_dict()
    pool = pd.read_parquet(POOL, columns=["key", "src"])
    coco_pool = set(pool.key[pool.src.isin([2, 3])].astype(str))
    pool_keys = set(pool.key.astype(str))
    st["in_pool"] = st.key.isin(pool_keys)

    coco_csv = pd.read_csv(COCONUT, usecols=["standard_inchi_key"], dtype=str)
    coco_raw = set(coco_csv.standard_inchi_key.dropna().str.slice(0, 14))
    n_coco_rows = int(len(coco_csv))
    del coco_csv
    st["np_pool"] = st.key.isin(coco_pool)
    st["np_csv"] = st.inchikey14.isin(coco_raw) | st.key.isin(coco_raw) | st.rawkey.isin(coco_raw)

    sm = pd.read_parquet(SPEC_META, columns=["sid", "lib", "mode", "adduct_ix"])
    spec_sid = sm.sid.to_numpy().astype(np.int64)
    spec_mode = sm["mode"].to_numpy().astype(np.int64)
    spec_lib = sm.lib.to_numpy().astype(np.int64)
    add_ok = np.array([i < len(chem.ADDUCT_LIST) and chem.ADDUCT_LIST[i] != "<unk>" for i in range(256)])
    spec_add_ok = add_ok[np.clip(sm.adduct_ix.to_numpy().astype(np.int64), 0, 255)]
    in_pool_sid = st.in_pool.to_numpy()
    spec_trainable = in_pool_sid[spec_sid]          # traindata: sid2pid >= 0
    del sm

    train = st.fold.eq("train")                      # 版 1・版 2 の学習に残る構造（holdout 5 fold を外した）
    tf = truth_files()
    v3 = truth_keys([p for s in V3_SETS for p in tf.get(s, [])])
    vm = pd.read_parquet(VISIBLE_MATCH, columns=["best_key", "best_cos"])
    assert len(vm) == 400 and (vm.best_cos > 0.999).all(), "見える test の完全一致の表が想定と違う"
    vis = set(vm.best_key.astype(str)) | truth_keys(tf.get(VISIBLE_TEST, []))
    dev_names = sorted(n for n in tf if n not in V3_SETS and n != VISIBLE_TEST)
    dev = truth_keys([p for n in dev_names for p in tf[n]])
    ex_v3 = expand_by_canon(v3, st)
    ex_dev = expand_by_canon(dev, st)
    ex_vis = expand_by_canon(vis, st)

    res: dict = dict(inputs={str(p.relative_to(ROOT)): sha256(p) for p in (SPLIT, STRUCTS, POOL, VISIBLE_MATCH)},
                     coconut_csv=dict(path=str(COCONUT.relative_to(ROOT)), rows=n_coco_rows,
                                      unique_ik14=len(coco_raw), bytes=COCONUT.stat().st_size),
                     n_coconut_pool_keys=len(coco_pool), split_fold_counts={k: int(v) for k, v in fold_counts.items()},
                     truth_sets=dict(v3=list(V3_SETS), visible_test=VISIBLE_TEST, dev=dev_names,
                                     n_keys=dict(v3=len(v3), dev=len(dev), visible_test=len(vis))))
    cascade = []
    for np_def in ("np_pool", "np_csv", "np_either"):
        npm = (st.np_pool | st.np_csv) if np_def == "np_either" else st[np_def]
        m0 = train & npm
        steps = [("train_fold_and_coconut", m0), ("minus_v3_truth", m0 & ~ex_v3),
                 ("minus_dev_truth", m0 & ~ex_v3 & ~ex_dev), ("minus_visible_test", m0 & ~ex_v3 & ~ex_dev & ~ex_vis)]
        for name, m in steps:
            cascade.append(dict(np_def=np_def, step=name, **count_block(m, st, spec_sid, spec_mode, spec_trainable)))
    res["coconut_cascade"] = cascade
    res["train_all"] = count_block(train, st, spec_sid, spec_mode, spec_trainable)
    res["agreement_pool_vs_csv_on_train"] = dict(
        both=int((train & st.np_pool & st.np_csv).sum()), pool_only=int((train & st.np_pool & ~st.np_csv).sum()),
        csv_only=int((train & ~st.np_pool & st.np_csv).sum()))

    # (2) ランカーの照会の数（Ctx.draw の規則）
    q = st[st.fold.isin(QUERY_FOLDS)].copy()
    libs_of: dict[int, set] = {}
    allok_of: dict[tuple, bool] = {}
    qsel = np.zeros(len(st), bool)
    qsel[q.sid.to_numpy()] = True
    msk = qsel[spec_sid]
    for s, l, ok in zip(spec_sid[msk], spec_lib[msk], spec_add_ok[msk]):
        libs_of.setdefault(int(s), set()).add(int(l))
        k = (int(s), int(l))
        allok_of[k] = allok_of.get(k, True) and bool(ok)
    rows = []
    for s, fold, inp in zip(q.sid.to_numpy(), q.fold.to_numpy(), q.in_pool.to_numpy()):
        libs = libs_of.get(int(s), set())
        if not inp or not libs:
            rows.append(dict(sid=int(s), fold=fold, drawable=False, nlibs=len(libs)))
            continue
        nl = len(libs)
        # pref の順は rng 依存だが、上限・下限の数は lib の集合だけで決まる: c1/c2 は先頭 2 lib、c3 は先頭 1 lib
        n_ok_all = sum(allok_of[(int(s), l)] for l in libs)
        rows.append(dict(sid=int(s), fold=fold, drawable=True, nlibs=nl,
                         c1_hi=2 if nl >= 2 else 0, c2_hi=min(2, nl), c3_hi=1,
                         # 下限: 全スペクトルが既知の付加イオンの lib だけが ok と数え、先頭に来るのが ok でない lib という最悪の順
                         c1_lo=max(0, min(2, nl) - (nl - n_ok_all)) if nl >= 2 else 0,
                         c2_lo=max(0, min(2, nl) - (nl - n_ok_all)), c3_lo=1 if n_ok_all == nl else 0))
    qd = pd.DataFrame(rows).fillna(0)
    tab = []
    for fold in QUERY_FOLDS + ("all",):
        g = qd if fold == "all" else qd[qd.fold == fold]
        d = g[g.drawable]
        ent = dict(fold=fold, structures=int(len(g)), drawable=int(len(d)))
        for r in ("c1", "c2", "c3"):
            ent[f"{r}_queries_lo"] = int(d[f"{r}_lo"].sum())
            ent[f"{r}_queries_hi"] = int(d[f"{r}_hi"].sum())
            ent[f"{r}_structs_lo"] = int((d[f"{r}_lo"] > 0).sum())
            ent[f"{r}_structs_hi"] = int((d[f"{r}_hi"] > 0).sum())
        ent["queries_lo"] = int(sum(int(ent[f"{r}_queries_lo"]) for r in ("c1", "c2", "c3")))
        ent["queries_hi"] = int(sum(int(ent[f"{r}_queries_hi"]) for r in ("c1", "c2", "c3")))
        tab.append(ent)
    ps = qd[qd.drawable][["sid", "fold", "c1_hi", "c2_hi", "c3_hi"]]
    res["per_structure_queries_hi"] = [[int(r.sid), str(r.fold), int(r.c1_hi), int(r.c2_hi), int(r.c3_hi)]
                                       for r in ps.itertuples(index=False)]
    res["ranker_queries"] = dict(rule="TC simulate_v1ctx.py Ctx.draw (folds np,nplib,syn,plusk; regimes c1,c2,c3; qlibs 2)",
                                 author_record=dict(structures=5350, queries=15701, groups_with_truth=11086),
                                 table=tab)
    res["np_share_current_sampler"] = dict(
        spectra=float(count_block(train & st.np_pool, st, spec_sid, spec_mode, spec_trainable)["spectra"]
                      / res["train_all"]["spectra"]),
        groups=float(count_block(train & st.np_pool, st, spec_sid, spec_mode, spec_trainable)["groups"]
                     / res["train_all"]["groups"]))
    res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
