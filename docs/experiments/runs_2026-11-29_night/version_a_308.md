# 版 A の提出の形の端から端まで（#308）— 手元の準備の記録

対象日: 2026-11-29 夜（計画の項目 2）。Kaggle の結果の記録と判定は項目 8 で、この Issue に書く。

## 提出用のランカー（配線と時間の確認用。dev で評価しない）
- `scripts/kaggle/train_submit_ranker.py --kind version_a --out-dir outputs/local_eval/ranker/submit_version_a_308`
- 表 `dev_b8_cc_gl2_n1.parquet`（table_sha256 4eb2dadc…、exp016 と同じ）、81 列（features_sha256 720557d1…、exp016 と同じ）
- 学習 = fold 1〜4・型 a〜d の 287,976 行・2,588 分子（正 2,348）。`msg1_exclude.csv`（528 分子、sha256 e6c37541…）を外した（学習の範囲に入っていたのは 521 分子、残り 7 分子は型 e）
- lambdarank 既定・seed 0・100 回。596.1 s、peak RSS 1.47 GB（`/usr/bin/time -l`）
- `ranker_version_a.txt` 358,925 B（sha256 5050c68e…）、`features_version_a.json` 1,528 B（sha256 f0fddd9b…）
- private dataset `taichiiiii/casmi26-version-a-inputs`（3 ファイル、計 362,069 B）。`kaggle datasets files --page-size 100` の名前と大きさが作った一覧と一致

## dev との突き合わせ（`version_a_devmatch_308.json`）
- b8_f1_a_t10 の先頭 2 分子・240 行。(A) dev が保存した GLACIER の予測を使うと、版 A のノートの関数で作った 17 列（GLACIER 15・N1 2）が dev の表と一致した（GLACIER は差 0、nbr_ms_mean は 5e-16）。64 列も同じ。予測の行（pool 360・tier 360 本）も dev の行と同じ集合
- (B) GLACIER を新しく CPU で予測すると、スペクトルの完全一致は pool 295/360・tier 287/360 本。これで作った 15 列は dev と最大 0.036 ずれる（z の列）。原因は torch のスレッドの数による float の下の桁の違い（8 と 12 で 360 本中 8 本が違う）と読む。記録だけで、合否にしない（経緯は #308 のコメント）
- 確かめていないこと: (1) GLACIER の予測の float の揺れ（CPU と GPU の違いを含む）。(2)「64 列も同じ」は dev_b8_cc の行を入力としてそのまま通したもので、e2e_timing.py が test で 64 列を作り直す経路の dev との一致ではない（その経路は #274・#288 と同じコード）。(3) Kaggle の GLACIER の site には casmi26-iceberg の rdkit（#294・#302 の記録では 2025.03.6）が入る。dev の GLACIER の予測は手元の rdkit 2026.09.1 で、版が違う。レビューの指摘で、GLACIER の予測を子のプロセスに分けた。これで n1・rank_a の段（N1 の候補の指紋を含む）は、base と同じシステムの rdkit で動く。各段の rdkit の版は version_a_timing.json に書く

## 手元の rehearsal（`version_a_rehearsal_308.json`）
- `scripts/kaggle/version_a_rehearsal.sh <scratch> 2`: 生成したノートの塊を scratch に展開し、セットアップのセルと同じ配置のリンクを張って、見える test の先頭 2 分子を CPU で通した（GLACIER は device cpu、入れ済みの site）
- 4 段すべて完了（GLACIER の予測を子のプロセスに分けた後の 2 回目）。base 27.9 s・glacier 11.7 s・n1 28.2 s・rank_a 0.08 s。submission は 2 行・各 25 件、ランカーの点に NaN 無し。submission の sha256 6bd427e7… は分ける前の 1 回目と同じ
- peak RSS 2.42 GB（最大の子のプロセス。分ける前の 1 回目は 3.21 GB）

## ノートの中の止め（安全のため。判定の基準ではない）
- ノートは開始から 16,200 s で子のプロセスの組を止める。ランナーには、その 120 s 前の 16,080 s を上限として渡す（レビュー 1 回目の指摘の後の直し。#308 の本文の「同じ時刻」から変えた点）。段の間と GLACIER の予測は、この時刻で自分で止まって `stopped_at` を書く
- 止まったときの判定（終わった段の実測 ＋ 残りの段の外挿、× 1.24）は、項目 8 で #308 の本文の式を使って手で計算する
