#!/usr/bin/env python3
"""
Issue #274: 提出用の LambdaRank を dev の全行で 1 回だけ学習する（時間の測定と配線の確認用。評価には使わない）。

- 表 = exp003 と同じ `outputs/local_eval/features/dev_b8_cc.parquet`（sha256 を EXPECT_TABLE_SHA で固定）
- 特徴 = exp003 と同じ 64 列（FEATURES − prior_unverified_pop ＋ cc, cc_z。sha256 を EXPECT_FEATURES_SHA で固定）
- 学習 = fold 1〜4 の全部、型 a〜d（lambdarank_oof.TRAIN_TYPES、型 e は exp003 と同じく学習に入れない）
- ハイパラ = lambdarank_oof.lgb_params(seed 0)、num_boost_round=100（既定。早期停止・検証集合なし）
- ラベル = lambdarank_oof.make_labels（metric のキー）。dev の行を全部学習に使うので、このモデルを dev で評価しない

    .venv/bin/python scripts/kaggle/train_submit_ranker.py --out-dir outputs/local_eval/ranker/submit_e2e_274
出力: <out-dir>/ranker_submit.txt、features.json、meta.json

Issue #308: `--kind version_a` で版 A の 81 列の型（exp016 と同じ表・同じ列・同じ学習の除外）を学習する。
- 表 = `outputs/local_eval/features/dev_b8_cc_gl2_n1.parquet`（exp016 の table_sha256 を VA_TABLE_SHA で固定）
- 特徴 = FEATURES − prior_unverified_pop ＋ cc, cc_z ＋ GLACIER の 15 列 ＋ N1 の 2 列（exp016 の features_sha256 を
  VA_FEATURES_SHA で固定）
- 学習から `docs/experiments/msg1_exclude.csv` の 528 分子を外す（exp016 と同じ。sha256 を VA_EXCLUDE_SHA で固定）
- それ以外（fold 1〜4 の全部・型 a〜d・既定のハイパラ・100 回・seed 0）は 64 列の型と同じ。dev で評価しない

    .venv/bin/python scripts/kaggle/train_submit_ranker.py --kind version_a \\
        --out-dir outputs/local_eval/ranker/submit_version_a_308
出力: <out-dir>/ranker_version_a.txt、features_version_a.json、meta.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ranker"))
sys.path.insert(0, str(ROOT / "scripts/validate"))

import lambdarank_oof as LR  # noqa: E402

EXCLUDE = ("prior_unverified_pop",)
EXTRA = ("cc", "cc_z")
EXPECT_TABLE_SHA = "304f50c3f763f8da360b050f903ea300b9ad3bc6465d9fff45f99d6f501a9628"   # exp003 の table_sha256
EXPECT_FEATURES_SHA = "e0b73e5cd9e46e0b11c89dea8aa4b0a03c4182efabc3c45daa0f61880c9ed303"   # exp003 の features_sha256
SEED = 0
# #308: 版 A（exp016 と同じ表・列・除外）
VA_GL = ("gl_cos_mean", "gl_cos_max", "gl_ent_mean", "gl_ent_max", "has_gl", "gl_cos_mean_dmean", "gl_cos_mean_z",
         "gl_cos_mean_dmax", "gl_cos_mean_softmax", "gl_cos_mean_sd", "gl_ent_mean_dmean", "gl_ent_mean_z",
         "gl_ent_mean_dmax", "gl_ent_mean_softmax", "gl_ent_mean_sd")
VA_N1 = ("nbr_ms_mean", "nbr_tani_mean")
VA_EXTRA = EXTRA + VA_GL + VA_N1
VA_TABLE = "outputs/local_eval/features/dev_b8_cc_gl2_n1.parquet"
VA_TABLE_SHA = "4eb2dadcef53cf3bbe8a56368c2a27d1d7e5ffcdac6f4053045ff50f4ec1c496"      # exp016 の table_sha256
VA_FEATURES_SHA = "720557d172d7edde14726b907eb554e54777ac98043c4386146be64a56febe6b"   # exp016 の features_sha256
VA_EXCLUDE = "docs/experiments/msg1_exclude.csv"
VA_EXCLUDE_SHA = "e6c375414026f39fa986d3758d23ac28a880620afd03591b4425d133f6ac65c3"    # exp016 の exclude_train_molecules
VA_EXCLUDE_N = 528
KINDS = dict(
    e2e_274=dict(extra=EXTRA, n=64, table="outputs/local_eval/features/dev_b8_cc.parquet", table_sha=EXPECT_TABLE_SHA,
                 features_sha=EXPECT_FEATURES_SHA, exclude=None, model="ranker_submit.txt", features="features.json",
                 issue=274),
    version_a=dict(extra=VA_EXTRA, n=81, table=VA_TABLE, table_sha=VA_TABLE_SHA, features_sha=VA_FEATURES_SHA,
                   exclude=(VA_EXCLUDE, VA_EXCLUDE_SHA, VA_EXCLUDE_N), model="ranker_version_a.txt",
                   features="features_version_a.json", issue=308),
)


def submit_features(kind: str = "e2e_274") -> tuple:
    k = KINDS[kind]
    feats = LR.resolve_features(EXCLUDE, k["extra"])
    assert len(feats) == k["n"], len(feats)
    assert LR.features_sha256(feats) == k["features_sha"], f"特徴の一覧が {kind} の固定の値と違う"
    return feats


def exclude_ids(kind: str, root: Path = ROOT) -> tuple:
    """学習から外す分子（群 id "set\tmolecule_id" の集合）と記録。e2e_274 は外さない。sha256・数は固定の値と合わなければ止める。"""
    ex = KINDS[kind]["exclude"]
    if ex is None:
        return set(), None
    path, sha, n = ex
    ids, rec = LR.read_molecule_list(root / path)
    assert rec["sha256"] == sha, f"除外の一覧の sha256 が違う: {rec['sha256']}"
    assert rec["n"] == n == len(ids), rec
    return ids, rec


def train_mask(df: pd.DataFrame, exclude: set | None = None) -> np.ndarray:
    """fold 1〜4 の全部のうち、型 a〜d の行（型 e は exp003 と同じく学習に入れない）。exclude の分子の行は外す（#308）。"""
    m = df["query_fold"].isin(list(LR.FOLDS)).to_numpy() & df["type"].isin(list(LR.TRAIN_TYPES)).to_numpy()
    if exclude:
        m &= ~pd.Series(LR.group_ids(df)).isin(exclude).to_numpy()
    return m


def main(argv=None) -> int:
    import lightgbm as lgb
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=tuple(KINDS), default="e2e_274", help="#308: version_a = 版 A の 81 列")
    ap.add_argument("--table", default=None, help="既定: 型ごとの固定の表")
    ap.add_argument("--eval-root", default=str(ROOT / "outputs/local_eval"))
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    k = KINDS[a.kind]
    out = Path(a.out_dir)
    if out.exists():
        raise SystemExit(f"出力先が既にある（上書きしない）: {out}")
    table = Path(a.table) if a.table else ROOT / k["table"]
    tsha = LR.sha256_file(table)
    assert tsha == k["table_sha"], f"表の sha256 が {a.kind} の固定の値と違う: {tsha}"
    feats = submit_features(a.kind)
    excl, excl_rec = exclude_ids(a.kind)
    df = pd.read_parquet(table)
    LR.check_columns(df.columns, k["extra"])
    LR.check_rows(df)
    truth = LR.load_truth(df, Path(a.eval_root))
    LR.check_truth_disjoint(df, truth)
    tr = train_mask(df, excl)
    if excl:
        assert not set(LR.group_ids(df)[tr]) & excl, "除外の分子が学習に残った"
    d = df[tr].reset_index(drop=True)
    y = LR.make_labels(d, truth)
    g = LR.group_ids(d)
    ds = lgb.Dataset(d[list(feats)].to_numpy(np.float64), label=y, group=LR.group_sizes(g), feature_name=list(feats))
    bst = lgb.train(LR.lgb_params(SEED), ds, num_boost_round=LR.NUM_BOOST_ROUND)
    assert tuple(bst.feature_name()) == feats
    out.mkdir(parents=True)
    bst.save_model(str(out / k["model"]))
    (out / k["features"]).write_text(json.dumps(list(feats), indent=1))
    meta = dict(issue=k["issue"], kind=a.kind, purpose="時間の測定と配線の確認だけ（dev の全行で学習したので評価には使わない）",
                table=str(table), table_sha256=tsha, features_sha256=LR.features_sha256(feats), n_features=len(feats),
                params=LR.lgb_params(SEED), num_boost_round=LR.NUM_BOOST_ROUND, lightgbm=lgb.__version__,
                train_types=list(LR.TRAIN_TYPES), folds=list(LR.FOLDS), n_train_rows=int(len(d)),
                n_train_molecules=int(len(pd.unique(g))), n_pos=int(y.sum()), exclude_train_molecules=excl_rec,
                n_excluded_molecules_in_scope=int(len(set(LR.group_ids(df)[train_mask(df)]) & excl)) if excl else 0,
                model_file=k["model"], features_file=k["features"],
                model_sha256=LR.sha256_file(out / k["model"]),
                features_json_sha256=LR.sha256_file(out / k["features"]), secs=round(time.time() - t0, 1))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
