#!/usr/bin/env python3
"""GLACIER の合成スペクトルで FPNet を拡張するときの「拡張の分子」の数え上げ（Issue #329 の調査、読むだけ・学習しない）。

拡張の分子 = COCONUT の天然物。2 通りの定義を並べる:
  (P) pool の定義: v2-pool `pool_meta` の src ∈ {2,3} の行（正準の鍵 `key` と SMILES がある = GLACIER にそのまま渡せる）
  (C) 元データ: COCONUT CSV（coconut_csv-09-2026.csv）の standard_inchi_key 先頭 14 文字（生の鍵だけ。正準の鍵は
      train の構造に当たるものだけ train_structs から引ける。CSV にしか無い分子の正準の鍵は計算しない → 照合は生の鍵と、
      train にある別名の正準の鍵だけ。(P) の補助の確認）

除く構造（生の鍵・正準の鍵の両方。同じ正準の鍵を持つ構造＝互変異性体の別名もまとめて除く。fpnet_v2_counts と同じ規則）:
  1. TC split（data/ext/lineage_audit/split.parquet）で train 以外の fold（np,nplib,syn,plusk,twin = 照会 fold と twin）
  2. v3 の正解（v3_c1・v3_c2・v3_c2n の truth.csv と drop_keys.txt）
  3. dev の正解（ラベル付きホールドアウトの truth.csv すべて。fpnet_v2_counts.truth_files と同じ探し方）
  4. 見える test の正解（test_library_match.parquet の best_key）
  さらに別の段として:
  5. fold-safe の split（data/ext/foldsafe/split.parquet）の hold と np（v3 で測る版 3 を作るとき = fold 0 側を外す）
並べて出す: MSG（MassSpecGym 1.0 ∪ 1.5）の train ∪ val と重なる数（GLACIER がその構造の実測を学習で見た）、
MSG 全行と重なる数（保守的）。MSG の鍵は train の別名（同じ正準の鍵）まで広げて照合する。
(P) の src 2（COCONUT にだけある）の行は生の鍵が分からないので正準の鍵だけで照合する（MSG の列はその分の下限）。照会 fold・v3 の正解のうち MSG と重なる数（論文 Table 1 の設定 2 型の漏れの道）も出す。

メモリ: COCONUT CSV は 1 列、MSG tsv は inchikey と fold の 2 列を chunksize で読む。ピーク < 3 GB（/usr/bin/time -l）。
集合の判定は pandas の isin（np.isin は使わない）。

    .venv/bin/python scripts/research/glacier_aug_counts.py --out outputs/local_eval/glacier_aug_counts.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/research"))
import fpnet_v2_counts as fc  # noqa: E402  (truth_files・truth_keys・expand_by_canon・パスを流用)

FOLDSAFE_SPLIT = ROOT / "data/ext/foldsafe/split.parquet"
MSG = (ROOT / "data/ext/msg/MassSpecGym.tsv", ROOT / "data/ext/msg/MassSpecGym1.5.tsv")
CONDITIONS_PER_MOL = 20      # 論文 付録 A.2.1: 5 CE × 2 装置 × 2 付加イオン
GL_MS_PER_JOB = 10.094       # #302 版 4（T4）の実測 ms/本（docs/experiments/runs_2026-11-28_noon/e2e_timing_302_v4.json）
GL_FIXED_S = 29.67           # 同じ実測の固定費


def read_msg(paths) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for p in paths:
        for ch in pd.read_csv(p, sep="\t", usecols=["inchikey", "fold"], chunksize=50_000, dtype=str):
            ks = ch["inchikey"].astype(str).str.slice(0, 14)
            for f, g in ks.groupby(ch["fold"].astype(str)):
                out.setdefault(f, set()).update(g)
    return out


def drop_keys(names) -> set[str]:
    ks: set[str] = set()
    for n in names:
        for base in ("data/holdouts", "outputs/holdouts"):
            p = ROOT / base / n / "drop_keys.txt"
            if p.exists():
                ks |= {x.strip() for x in p.read_text().split() if x.strip()}
    return ks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/local_eval/glacier_aug_counts.json"))
    a = ap.parse_args()
    t0 = time.time()

    split = pd.read_parquet(fc.SPLIT)
    st = pd.read_parquet(fc.STRUCTS, columns=["sid", "inchikey14", "key", "rawkey"])
    st = st.merge(split[["sid", "fold"]], on="sid", how="left", validate="one_to_one")
    st["fold"] = st.fold.fillna("train")
    fs = pd.read_parquet(FOLDSAFE_SPLIT, columns=["inchikey14", "key", "fold"])

    tf = fc.truth_files()
    v3 = fc.truth_keys([p for s in fc.V3_SETS for p in tf.get(s, [])]) | drop_keys(fc.V3_SETS)
    vm = pd.read_parquet(fc.VISIBLE_MATCH, columns=["best_key", "best_cos"])
    assert len(vm) == 400 and (vm.best_cos > 0.999).all()
    vis = set(vm.best_key.astype(str)) | fc.truth_keys(tf.get(fc.VISIBLE_TEST, []))
    dev_names = sorted(n for n in tf if n not in fc.V3_SETS and n != fc.VISIBLE_TEST)
    dev = fc.truth_keys([p for n in dev_names for p in tf[n]])
    qf = set(st.inchikey14[st.fold.ne("train")]) | set(st.key[st.fold.ne("train")])
    fsk = set(fs.inchikey14.astype(str)) | set(fs.key.astype(str))

    def excl(keys: set[str]) -> set[str]:
        """keys（生・正準の混在）→ train の別名まで広げた生の鍵と正準の鍵の集合。"""
        m = fc.expand_by_canon(keys, st)
        return set(keys) | set(st.inchikey14[m]) | set(st.key[m]) | set(st.rawkey[m].dropna())

    steps = [("query_folds_and_twin", excl(qf)), ("v3_truth", excl(v3)), ("dev_truth", excl(dev)),
             ("visible_test", excl(vis))]
    fs_ex = excl(fsk)

    pool = pd.read_parquet(fc.POOL, columns=["key", "smiles", "src"])
    P = pool[pool.src.isin([2, 3])].drop_duplicates("key")[["key", "smiles", "src"]].reset_index(drop=True)
    # (P) の行の生の鍵: train にある構造だけ train_structs から引ける（正準の鍵 → 生の鍵の全部）
    raw_of = st.groupby("key").inchikey14.agg(lambda s: set(s)).to_dict()

    coco = pd.read_csv(fc.COCONUT, usecols=["standard_inchi_key"], dtype=str)
    C = pd.Series(sorted(set(coco.standard_inchi_key.dropna().str.slice(0, 14))))
    del coco
    # (C) の生の鍵 → 正準の鍵（train にある構造だけ）
    canon_of_raw = dict(zip(st.inchikey14, st.key))
    canon_of_raw.update({r: k for r, k in zip(st.rawkey, st.key) if isinstance(r, str)})

    msg = read_msg(MSG)
    # MSG の生の鍵を train の別名まで広げる（MSG の鍵の構造と同じ正準の鍵を持つ構造の生の鍵・正準の鍵も足す）
    msg_tv = excl(msg.get("train", set()) | msg.get("val", set()))
    msg_all = excl(set().union(*msg.values()))

    def p_mask(ex: set[str]) -> pd.Series:
        hit = P.key.isin(ex)
        hit |= P.key.map(lambda k: bool(raw_of.get(k, set()) & ex))
        return hit

    def c_mask(ex: set[str]) -> pd.Series:
        return C.isin(ex) | C.map(lambda r: canon_of_raw.get(r, r) in ex)

    def msg_counts_P(m: pd.Series) -> dict:
        keys = P.key[m]
        def ov(S):
            return int((keys.isin(S) | keys.map(lambda k: bool(raw_of.get(k, set()) & S))).sum())
        return dict(msg_train_val=ov(msg_tv), msg_all=ov(msg_all))

    res: dict = dict(inputs=dict(pool=len(pool), pool_coconut_keys=len(P), coconut_csv_unique_ik14=int(len(C)),
                                 msg_folds={k: len(v) for k, v in msg.items()}, msg_train_val=len(msg_tv),
                                 msg_all=len(msg_all), n_keys=dict(query_folds=len(qf), v3=len(v3), dev=len(dev),
                                                                   visible=len(vis), foldsafe_hold_np=len(fsk))),
                     dev_sets=dev_names)
    nP = nP_fs = 0
    for name, P_or_C in (("pool_def", "P"), ("csv_def", "C")):
        keep = pd.Series(True, index=(P.index if P_or_C == "P" else C.index))
        rows = [dict(step="coconut_all", molecules=int(keep.sum()))]
        for sname, ex in steps:
            keep &= ~(p_mask(ex) if P_or_C == "P" else c_mask(ex))
            r = dict(step=f"minus_{sname}", molecules=int(keep.sum()))
            if P_or_C == "P":
                r.update(msg_counts_P(keep))
            rows.append(r)
        keep_fs = keep & ~(p_mask(fs_ex) if P_or_C == "P" else c_mask(fs_ex))
        r = dict(step="minus_foldsafe_hold_np (版 3 を v3 で測る場合)", molecules=int(keep_fs.sum()))
        if P_or_C == "P":
            r.update(msg_counts_P(keep_fs))
        rows.append(r)
        res[name] = rows
        if P_or_C == "P":
            res["pool_def_src_after_all"] = P.src[keep].value_counts().to_dict()
            nP = int(keep.sum())
            nP_fs = int(keep_fs.sum())

    # 照会 fold・v3 の正解のうち MSG と重なる数（設定 2 型: 合成器が学習で見た構造が評価側にある）
    qs = st[st.fold.ne("train")]
    def msg_ov(keys_raw: pd.Series, keys_can: pd.Series, S: set) -> int:
        return int((keys_raw.isin(S) | keys_can.isin(S)).sum())
    res["eval_side_msg_overlap"] = {
        f: dict(structures=int(len(g)), msg_train_val=msg_ov(g.inchikey14, g.key, msg_tv),
                msg_all=msg_ov(g.inchikey14, g.key, msg_all))
        for f, g in qs.groupby("fold")}
    res["eval_side_msg_overlap"]["foldsafe_hold_np"] = dict(
        structures=int(len(fs)), msg_train_val=msg_ov(fs.inchikey14, fs.key, msg_tv),
        msg_all=msg_ov(fs.inchikey14, fs.key, msg_all))
    # v3 の各集合の正解（truth.csv の行）: fold-safe split の fold と、MSG（別名まで広げた）との重なり
    fs_hold = set(fs.inchikey14[fs.fold.eq("hold")]) | set(fs.key[fs.fold.eq("hold")])
    fs_any = set(fs.inchikey14) | set(fs.key)
    v3_rows = {}
    for n in fc.V3_SETS + ("enveda_v1",):
        ps = tf.get(n, [])
        if not ps:
            continue
        t = pd.read_csv(ps[0], usecols=lambda c: c in ("inchikey14", "scorer_key"), dtype=str)
        cols = [c for c in ("inchikey14", "scorer_key") if c in t.columns]
        def row_in(S):
            return int(t[cols].isin(S).any(axis=1).sum())
        v3_rows[n] = dict(truth_csv=str(ps[0].relative_to(fc.ROOT)), rows=int(len(t)), in_foldsafe_split=row_in(fs_any),
                          in_foldsafe_hold=row_in(fs_hold), msg_train_val=row_in(msg_tv), msg_all=row_in(msg_all))
    res["v3_truth_rows"] = v3_rows

    def cost(n_mol: int, cond: int = CONDITIONS_PER_MOL) -> dict:
        jobs = n_mol * cond
        s = jobs * GL_MS_PER_JOB / 1000 + GL_FIXED_S
        return dict(molecules=n_mol, jobs=jobs, t4_seconds=round(s, 1), t4_hours=round(s / 3600, 2))
    res["cost_t4"] = dict(rule=f"jobs × {GL_MS_PER_JOB} ms + {GL_FIXED_S} s（#302 版 4、1 回の実測、pool 候補の分布）",
                          jobs_100k=dict(jobs=100_000, t4_hours=round((100_000 * GL_MS_PER_JOB / 1000 + GL_FIXED_S) / 3600, 2)),
                          jobs_1m=dict(jobs=1_000_000, t4_hours=round((1_000_000 * GL_MS_PER_JOB / 1000 + GL_FIXED_S) / 3600, 2)),
                          pool_def_all_20cond=cost(nP), pool_def_foldsafe_20cond=cost(nP_fs),
                          # [M+H]+ だけ（上流の MSG 版 GLACIER の宣言）= 5 CE × 2 装置、さらに QTOF だけ = 5 CE
                          pool_def_all_10cond_mh_only=cost(nP, 10), pool_def_all_5cond_mh_qtof=cost(nP, 5))
    res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "dev_sets"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
