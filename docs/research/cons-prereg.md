# 族 cons（証拠の経路の合意の 5 列）を段 3 ランカーに足す — 事前登録（#413）

- 計画: 2026-12-06 夜 項目 1（カード t_777f2ea8）。定義・止める規則・漏れの assert・判定の規則は計画の「族の定義」の節を値を見る前に固定したもので、この文書はそれを写して実装との対応を書いたもの（変えたところは無い。言い換え・補足は【補足】と書く）
- 形は #399 の事前登録（PR #400 `docs/research/ms-agg-derived-features.md` §3）に倣う
- 経緯（初稿の qctx を捨てた）: 計画の初稿は照会単位の族 qctx（lib_top・lib_gap12・fz_gap12・ap_top・gen_share）を定義したが、計画の独立レビュー 1 回目で既存の `lib_grp_max`・`ap_grp_max`・`fz_grp_gap`・`n_gen`/`n_cand` と同じ値・定数倍・既存列から決まる列だと分かった。値を何も見ていない段で、経路をまたぐ数え上げの cons に定義し直した

## 1. 目的と根拠
- 版 1 ＋ CH2 の段 3 ランカー（自前で学び直す LambdaRank、`ranker_v4b.json` の 160 列）に、7 つの証拠の経路（library・FPNet の fz・類縁 ap・断片 fr・部分式 sf・xs・fragnet）が同じ候補を推しているかを数える列を足し、「経路が割れている照会では順位を信じすぎない」をランカーに学ばせる。しきい値・定数を持たない数え上げで、写し・定数の変更ではない
- 既存の列: 経路ごとの順位・差の列（`*_rank`・`*_gap`）と照会単位の列（`lib_grp_max`・`agree_lib` など）はあるが、経路をまたぐ票の数・順位の平均・最悪の順位は無い（160 列の名前とコードで確かめた: gap・rank を含む列は経路ごとのもの。`model_views__rank_spread`・`rank_worst` は FPNet の模型 A・B・D の fz の順位どうしの広がり・最悪〈`fe_v4/fams/model_views.py` 28-29 行〉で、経路をまたがない。経路をまたぐ既存の列は 2 経路の組だけ: `agree_lib`・`agree_ap` = library・ap の 1 位の候補の fz の順位〈engine.py 452-455 行〉、`lib_x_fz`・`ap_x_fz`・`fr_x_fz` = 値 × fz の順位〈450・456 行〉）
- 出典との違い: 順位の融合 RRF（Cormack, Clarke, Büttcher 2009「Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods」SIGIR '09、DOI 10.1145/1571941.1572114）は経路の順位を定数 k で 1/(k + r) にして足し、最終の並びにする。cons は定数を持たず、融合の結果を並びにも使わず、ランカーの特徴として入れて重みを学習に任せる（L27: 新しい点は平均で混ぜず学習するランカーの特徴に）
- 期待の差は**小さい見込み**: c1・c2 の並びの中の余地は 0.067 / 0.072（#352）、c3 は正解が候補に入らない割合 0.876（L40）。この族が動かせるのは主に c1・c2 の並びと c3 の候補に入った 12.4%

## 2. 族の定義（計画で値を見る前に固定。変えない）
- 「照会」= LambdaRank の群 g（`ug = shard × 10,000,000 + g`）と同じ単位
- 入力は同じ群の既存の 7 つの差の列だけ（`cons.INPUTS` の順）: `lib_gap`・`fz_gap`・`ap_gap`・`fr_gap`・`sf_gap`・`xs_gap`・`fragnet__fn_gap`。正解・y・正解の key・fold を使わない
  - どれも「その候補の値 − 群の最大」で 0 がその経路の 1 位。コードで確かめた行（`data/s1local/v4b/code/casmi/engine.py` sha256 `d914bf9d…`、CRLF）: 303 `lib_gap = lib_max - lmax`（300 `lmax = lib_max.max()`）、329 `ap_gap = ap - apmax`（327 `apmax = ap.max()`）、378 `fz_gap = (fz_avg - fzmax) / 100.0`（375 `fzmax = fz_avg.max()`）、409 `xs_gap = xall - xall.max()`、429 `fr_gap = fr[:, 0] - fr[:, 0].max()`、441 `sf_gap = sf[:, 0] - sf[:, 0].max()`。`data/s1local/v4b/code/fe_v4/fams/fragnet.py` sha256 `d0952d34…` 906 `fn_gap = full_sc - full_sc.max()`
  - 【補足】run2 の rows を作ったエンジンの写しがこの v4b のコードと同じかは確かめていない。代わりに試しと全件の計算（`run_cons.py`）で、各群・各列の最大がちょうど 0 で、値が有限であることを確かめ、違えば止める規則 (i) で止める（exit 4）
- 経路 c が群で「有効」= 群の中の gap_c の最小 < 0（全候補が同じ値の経路は票を出さない。xs・fr・sf は計算されないと全部 0 になるため）
- 候補 i の経路 c の正規化順位 r_c(i) = gap_c の降順の順位（1 始まり、**同点は平均の順位**）− 1 を (群の候補数 − 1) で割ったもの。0 が 1 位【補足: 計画の「順位 / (候補数 − 1)」の順位を 0 始まりにした書き方。0 が 1 位になる形はこれだけ】
- 5 列（族の npz の names は昇順 `mean_rank, n_active, vote_margin, votes, worst_rank`、段 3 の列の名前は `cons__<名前>`）
  1. `cons__votes` = 有効な経路のうち gap_c(i) == 0 の数
  2. `cons__mean_rank` = 有効な経路の r_c(i) の平均（有効な経路が 0 なら NaN）
  3. `cons__worst_rank` = 有効な経路の r_c(i) の最大（有効な経路が 0 なら NaN）
  4. `cons__n_active` = 群の有効な経路の数（群の中で一定）
  5. `cons__vote_margin` = cons__votes(i) − 群の他の候補の cons__votes の最大（候補が 1 つなら NaN）
- 群の候補が 1 つのときは r_c を NaN、有効な経路は 0 とする（votes 0、n_active 0、mean_rank・worst_rank・vote_margin は NaN）
- NaN はこの 2 つの場合だけ。LightGBM の欠損として扱う
- 予測（値を見る前に書く）: r_c の同点は平均の順位で、engine.py の `_rank_norm`（50-52 行、stable の argsort。`lib_max_rank`・`ap_rank`・`fz_rank`・`xs_rank`・`fr_rank`・`sf_rank`）と同点の所だけ違う。fragnet の `fn_rank` は `fe_v4/ctxlib.py` の `_rank_norm`（78-81 行、平均の順位）で `full_sc` を並べたもので、`fn_gap` と順が同じなので r_fragnet とほぼ同じ値になる（float32 に丸めた差で同点が変わる所を除く）。有効な経路が 1 つの照会では mean_rank・worst_rank はその経路の既存の *_rank とほぼ同じになる
- 実装: `scripts/features/cons.py` の `cons_features(gaps, st, en)`（純関数）、族の npz は `scripts/features/run_cons.py`（rows の 6 列と feats/fragnet の fn_gap を ug で結合。fragnet の族と同じ ug の並び・行の数で `<ctx>.npz`〈ug・n・F・names〉を書く）

## 3. 止める規則（値を見る前に固定。どれも列を差し替えない・定義を選び直さない。事実をこの文書と Issue に書いて止める）
- (i) 7 つの差の列のどれかが rows / feats に無い、またはコードで「値 − 群の最大」と確かめられない（§2 の行。加えて `run_cons.py` が各群・各列の最大 ≠ 0 か非有限を見つけたら止める）
- (ii) 1 ctx の試し（§6.1）で 5 列のどれかが既存の 160 列のどれかとバイト一致、または |Pearson 相関| ≥ 0.99（列どうしの比べで正解は使わない。NaN はその組の行だけ除く。分散 0 の列は相関を出さず、そのことを記録する）

## 4. 漏れの assert（実装とテストにある）
1. y を並べ替えても 5 列が変わらない（`run_cons.py` は rows の y を読まない。`tests/test_cons.py::test_leak1_run_cons_ignores_y` は y だけ違う 2 つの rows でバイト一致を確かめる）
2. n_active は群の中で一定（`test_leak2_n_active_constant_in_group`）
3. 関数の引数は 7 列の配列と群の境だけ（`inspect.signature(cons_features)` = `gaps, st, en`、`test_leak3_signature_has_no_labels`）
4. NaN は §2 の定義の場合だけ（入力に非有限があれば assert で止める。`test_leak4_nan_only_where_defined`）
- 段 3 のランカーの漏れは #399 と同じ照会 fold CV（fold の外で学習・内で評価、構造と canonical key が両側に無いことを assert）。族そのものは学習しない数え上げ

## 5. 判定の規則（次の回の判定の走りで 1 回だけ。#369・#399 と同じ型。計画の原文を写す）
- 照会 fold CV（版 1 ＋ CH2 の CV の rows と族、`pollers/c3stage3/out/run2/variant/` の `rows/`〈y・g・meta と基本の列〉と `feats/` の 5 族〈ids で結合〉。腕 = 160 列 vs 160 ＋ 5 列、LightGBM は既定の設定のまま #399 と同じ）で c1・c2・c3（= 答えの出所 × 参照の有無の 3 型。c2 は enveda_v1 型「プールにあり参照なし」を含む）のすべてで差の下限 ≥ −0.02、かつ 1 つ以上で下限 > 0 → 採用
- 加えて C1 = v3_c1 の差の下限 ≥ −0.02、C2 = v3_c2 の上位 25 に入る数で変種 ≥ 対照（v3 の正解と同じ canonical key の照会を CV の全行から除いて学習する #399 の形。版 1 系の A′ は v3 の正解を学習で見ているので、#387 (d) の 3c' と同じく「2 腕の間の害の点検」としてだけ読む）
- 特徴の重要度（gain）を保存する（L40）。測り直し・別の set・保留の出口は置かない。どれかが計算できなければ不採
- 差の区間: rr の差（変種 − 対照）の paired bootstrap、2,000 回、seed 0（`R.paired_bootstrap`、v3 は分子単位）。ハイパラは `ranker_v4b.json` の params・rounds 500・seeds 0〜3（実行の num_threads 12 → 4 だけ、両腕同じ）
- 見分けられる差の目安: #369 の CV の区間の半幅は c1 約 0.002・c2 約 0.002・c3 約 0.005（計画の記載のまま: 7415162791 (d) の区間から。この文書では原文を開いて確かめていない）
- 実装: `scripts/features/judge_cons.py`（§6.2）

## 6. 試し・判定の走りの実装
### 6.1 1 ctx の試し（この回）
- 単位は #399 と同じ CV の 1 ctx（`run2/variant` の `ctx_s0_c000`、fragnet の族の 200 群）。コミット済みの head で回し、head の sha を記録（L54）
- `scripts/features/cons_trial.py`: 秒、peak footprint、5 列ごとの NaN の割合・min/p50/max、止める規則 (ii) の最大 |相関| とその相手の列、バイト一致、分散 0 の列。正解を使う値（MRR・順位・y）は作らない・読まない
### 6.2 判定の走り（次の回。この回は起動しない）
- `scripts/features/judge_cons.py` は `judge_jointmol.py`（PR #401 の head `d55f1f8`、sha256 `f59a17d41d3aebd6b82b40b33f93e05bd9b740d03a6dec56e42746837a494d12`、レビュー PASS 済み・#399 で走った）の最小の変更。族の名前と列の名前を差し替えただけで、腕・fold・v3・規則・ハイパラは同じ。差分（`diff` で全部）:
  - `jointmol` → `cons`（族の名前 `JM`、列の名前 `cons__<名前>`、族の dir の既定 `pollers/cons/full/variant/feats/cons`・`pollers/cons/full/v3/variant/feats/cons`、記録の鍵 `cons_nan_cells`・`importance[...]["cons"]`、終わりの印 `JUDGE_CONS_DONE`）
  - `JM_NAMES` = `cons.NAMES`（`mean_rank, n_active, vote_margin, votes, worst_rank`）
  - Issue の番号 399 → 413、事前登録の参照 `#400 §3.3` → この文書の §5、docstring の 1 行目
  - `tests/test_judge_cons.py` は `tests/test_judge_jointmol.py`（d55f1f8、sha256 `f791a4db…`）に同じ置き換えをしたもの（合成データの規則・fold・v3 の除外・子の段の通しのテスト）
- 全件の族の計算: `run_cons.py --arm run2/variant --out pollers/cons/full/variant/feats/cons`（92 ctx）と `--arm run2/v3/variant --out pollers/cons/full/v3/variant/feats/cons`（2 ctx）。判定の起動器が判定の前に回す（記録は Issue）
- 起動器はリポジトリの外（`pollers/cons/launch_judge.py`、#399 の `pollers/jointmol/launch_judge.py` と同じ形: 第 1 引数は Issue の起動記録のコメントの URL、本文に judge_cons.py の sha256 と `FP_LIMIT_GIB=<L>` の行、memguard 15%、子孫の python の peak footprint の線、judge_report.json があれば起動しない）

## 7. 順・採用の後の道・不採の後の扱い
- 順: 事前登録・実装 → 1 ctx の試し → 独立レビュー PASS → Issue に「事前登録（拘束力あり）」と起動の命令 → **判定の走りは次の回の計画が採ったときだけ**（L14）
- 採用の後の道（記録だけ。別の事前登録にする）: 全行で段 3 ランカーを学び直す（ローカル CPU 約 2 分、#391 の 123.39 s）→ 版 1 ＋ CH2 のノートに 5 列の計算を足した変種（#387 の生成器を import して編集の list を当てる形。凍結の内側で 7 つの差の列が同じ意味かを確かめる、L13）→ 別の事前登録（帯・push の条件）→ commit run（GPU 約 3.6〜9.6 h、時間切れ 12 h）→ 提出は 12/11 12:00 JST まで。判定が 12/09 中に出なければ研究の記録だけにする
- 不採の後: 原因分析だけ（重要度・型ごとの差・rr が動いた照会の数）。別の族の定義を同じ週に作り直さない

## 8. 限界
- 7 つの経路は独立ではない（fz と fragnet は同じ FPNet 系の出力を使う部分がある、ap と lib はどちらも参照のスペクトルとの照合）。票の数は「独立な証拠の数」ではなく「1 位が一致する経路の数」としてだけ読む
- 期待の差は区間の半幅（c1・c2 約 0.002）と同じ程度か小さい見込みで、採用の条件の「1 つ以上で下限 > 0」を満たさない公算がある（推論）
