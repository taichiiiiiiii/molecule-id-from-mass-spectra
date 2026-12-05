# 調査: DreaMS-GINE の分子グラフ側（4 層 GINE）を、c2（同じ分子式の異性体）の候補の表現として足す案

Issue #402。計画 2026-12-05 夜 項目 3（カード t_5e0108e5）。Refs #378 #387 #369。**読むだけ・書くだけ**（学習・推論・Kaggle の push・提出は 0。GPU 0、インストール 0）。2026-12-06 00:02〜 JST に読んだ。

印: **【開いて読んだ】** = 原文・コードをこちらで開いて読んだ ／ **【主張】** = 作者の申告（docstring・見出し・コメント）で、こちらで確かめていない ／ **【未確認】** = 開いていない・分からない。

## 0. 結論を先に（区切りとの関係は §5）

- **12/11 12:00 JST の区切り（#387 (e)）には間に合わない見込みなので、この案は「研究の記録だけ」とする。** 版 1 ＋ CH2 の提出と、族 jointmol（#399 / PR #401）の判定には入れない。理由は §5
- 先例のノートは「DreaMS の 2 塔モデル（スペクトル塔 ＋ 指紋塔）の分子側に、立体を落とした 2D 分子グラフの GINE（1,885,701 パラメータ）を、学習するゲートで足し、同じ分子式の異性体を負例にして対照学習する」もの。分子グラフ側だけ取り出して自前の段 3 に使うには、自前で fold-safe に学習し直す必要がある（作者の重みは作者の fold 1 の分け方で学んでいて、こちらの照会 fold・v3 の正解を見ている可能性が高い。§3）
- 使い道の案は「GINE の点（スペクトルと候補の cos）とその分子式の群の中の相対の列を、段 3 の LightGBM の特徴の族にする」（L27: 新しい点は平均で混ぜずランカーの特徴にする）。測り方は族 jointmol と同じ規則（#400 §3.3）

## 1. 出典（印つき）

### 1.1 開いて読んだもの
1. **【開いて読んだ】** hukumjailer `casmi26-dreams-gine-fold1`（Kaggle ノート、`kaggle kernels pull hukumjailer/casmi26-dreams-gine-fold1 -p <dir> -m`、2026-12-06 00:02 JST 取得。`.ipynb` の sha256 `22a91a9f1f472e0a4ff9c3248b50e7a1c8ace7a8a45dd9ea1c9f72deae54e2e1`、79,304 B、セル 5 個）
   - `kernel-metadata.json`: `enable_gpu: true`・`machine_shape: NvidiaTeslaT4`・`enable_internet: false`。`dataset_sources` = `dmitriigluzdov/casmi26-identity-disjoint-validation-folds`・`dmitriigluzdov/casmi26-natural-product-knowledge-table`・`dmitriigluzdov/casmi26-natural-product-panel-benchmark`・`metric/rdkit-2026-3-3-wheel`。`kernel_sources` = `hukumjailer/casmi26-dreams-v3-fold1-isomer-hardened`
   - セル 2 が 5 つの .py を `write_text('…')` の文字列で書き出す。行番号は、セル 2 を `ast.parse` して各 `write_text` の引数の文字列を取り出したファイルの行（`dreams_backbone.py` 617 行・`gine_encoder.py` 218 行・`dreams_gine_model.py` 56 行・`prepare_dreams_gine_data.py` 320 行・`train_dreams_gine.py` 386 行）。以下「G:ファイル:行」と書く。セルの行は「G セル n:行」
   - 取り出した文字列は途中で省略されていない（各ファイルが `if __name__ == "__main__":` などで終わり、`ast.parse` が通る形で取り出せた）。ただし Kaggle 上の版と同じかはノートの版番号で照らしていない（**【未確認】**: 取得したのは pull の時点の最新の版）
2. **【開いて読んだ】** hukumjailer `casmi26-dreams-v3-fold1-isomer-hardened`（同じく `-m` で取得。sha256 `7fbd147542069eba16c38feb99a1c1ff180821596cba9d70a6b90313a45780c6`、セル 5 個）。`dataset_sources` は 1. の 3 つ ＋ `ahmedberatozer/casmi26-dreams-ssl-readiness-v1`・rdkit の wheel、`kernel_sources` は空。セル 2 が `dreams_backbone.py`（617 行）・`prepare_dreams_v3_data.py`（323 行）・`train_dreams_v3_model.py`（556 行）を書く。以下「V:ファイル:行」
3. **【開いて読んだ】** DreaMS の LICENSE（https://github.com/pluskal-lab/DreaMS/blob/dbec3a0b514a99e5056cfccde4559fda8cfe8129/LICENSE）: MIT、Copyright (c) 2024 Roman Bushuiev。commit `dbec3a0b…8129` は G:dreams_backbone.py の docstring（2 行目）が「Pinned to」と書く commit
4. **【開いて読んだ】** Zenodo 10997887（https://zenodo.org/records/10997887、"Weights of pre-trained DreaMS models"、2024-04-19、v1）: `ssl_model.ckpt` 1.4 GB（md5 `4deee91d…1f50`）、`embedding_model.ckpt` 1.2 GB。**ライセンスの欄はこちらの取得（web_extract）では本文に出ず【未確認】**（独立レビューの再取得では Rights 欄に CC BY 4.0 と出たと報告あり。こちらでは見ていない）。CC-BY-4.0 はノートの docstring（G:dreams_backbone.py 3 行）の **【主張】** と、こちらの `docs/research/rules-and-deps.md` 270 行の記録
5. **【開いて読んだ】** 競技の規則の記録（自分の文書）: `docs/research/rules-and-deps.md` 42 行・270 行 — 公式の DreaMS `ssl_model.ckpt` は使ってよい（主催者の回答 760397 id 3557921 の写し。この回は原文を開き直していない）

### 1.2 開いていない・分からないもの
- **【未確認】** 作者の検証の数値（見出しの「`0.59351` SWA」、G セル 0:2・G:dreams_gine_model.py 28 行のコメント）。ノートの出力・ログは取得していない（`kernels output` をしていない）
- **【未確認】** DreaMS の論文の本文（この回は開いていない。前の調査 `contrastive-alignment.md` 出典 6 が DOI 10.1038/s41587-025-02663-3 を読んでいる）
- **【未確認】** `ahmedberatozer/casmi26-dreams-ssl-readiness-v1` の中身（`ssl_model.ckpt` を入れたデータセットと推測。V:prepare_dreams_v3_data.py 120 行が `_find('ssl_model.ckpt')` で探す）
- **【未確認】** `dmitriigluzdov/casmi26-identity-disjoint-validation-folds` の fold と、こちらの TC の照会 fold（`split.parquet`、fold ∈ {np, nplib, syn, plusk, twin}、`adduct-ranker-feature.md` 69 行）の対応。`glacier-timstof-finetune.md`（#378）35 行が同じデータセットの `structures.parquet` を読んだ記録はある
- **【未確認】** DreaMS のスペクトル塔（backbone）のパラメータ数。V セル 3:9 が実行時に印字するが、出力を見ていない

### 1.3 見出しとコードの食い違い（コードを正とする）
- 見出しは「Fold-0」「Warm-starts … strictly from Fold-0 `DreaMS v2`」（G セル 0:1–2）、`CFG["version"]` も `dreams_gine_fold0_v1`（G:train_dreams_gine.py 22 行）だが、コードは **fold 1 を検証に使う**: `"val_identity_fold": 1`（同 23 行）、`prepare(..., val_fold=1, ...)`（G セル 3:5）
- warm start の重みは「DreaMS v2」と呼ばれているが、探すパスは `dreams_v3_scorer/final_model.pt`（G:prepare_dreams_gine_data.py 120 行、キー名は `dreams_v2_ckpt`）。これは `kernel_sources` の v3 fold1 のノートの出力（V:train_dreams_v3_model.py 54 行 `'output': '/kaggle/working/dreams_v3_scorer'`、52 行 `'val_identity_fold': 1`）。つまり実際の上流は **v3 fold 1**（fold 1 を検証、{0,2,3,4} で学習。V セル 0:3）で、検証の fold は GINE と揃っている（推論: パスの一致から。Kaggle 上の mount を見てはいない）
- 「zero-init gated」（G セル 0:3）だが、ゲートの初期値は 0 ではなく 0.02（G:dreams_gine_model.py 29 行 `torch.full((embedding,), 0.02)`、27–28 行のコメント「tanh(0)=0 の鞍点を避ける」）

## 2. 模型と学習

### 2.1 模型（G:dreams_gine_model.py）
- 全体: `DreaMSGINEDualEncoder` = `base`（`DreaMSDualEncoderV1`、スペクトル塔 ＋ 4,263 次元の指紋塔）＋ `gine`（`GINEGraphEncoder`）＋ `gine_gate`（512 次元）（9–29 行）
- 分子側の埋め込み: `z_fp = base.encode_molecules(fp)`、`z_g = normalize(gine(graph))`、`z_mol = normalize(z_fp + tanh(gine_gate) * z_g)`（41–47 行）。スペクトル側は `base` のまま（34–35 行）。`encode_molecules_parts` は `(z_mol, z_fp, z_g)` を返し、docstring は「Phase 4」の特徴名 `dreams_gine_cos`・`dreams_pure_gine_cos`・`dreams_topo_delta` を挙げる（37–40 行。Phase 4 のノートは開いていない **【未確認】**）
- GINE（G:gine_encoder.py）: 原子特徴 24 次元（元素 one-hot 10 ＋ その他、次数・電荷・H 数・混成 4・芳香族・環・5 員環・6 員環・N/O の H・ヘテロ原子。51–71 行）、結合特徴 7 次元（単/二重/三重/芳香族・共役・環・ヘテロ結合。78–84 行）。**立体は落とす**（`Chem.RemoveStereochemistry`、44 行）、原子は 96 個まで（36・49 行）。層は `PureGINEBlock`（`relu(h[src] + edge_proj(e))` を `index_add_` で集め、MLP・残差・LayerNorm、135–156 行）× 4、読み出しは平均 ＋ 注意の重みつき和を連結して 512 次元へ（159–199 行）。torch_geometric などの外部のグラフのライブラリは使わない（2 行）
- パラメータ数: GINE は **1,885,701**（`GINEGraphEncoder(hidden=256, n_layers=4, out_dim=512)` をこちらのローカルの torch 2.15.0 で作って数えた。**【開いて読んだ】**、学習はしていない）。見出しの「1.88M」と合う
- 指紋塔の入力 4,263 次元（G:prepare_dreams_gine_data.py 30–53 行）: Morgan r2 2,048（カウント、255 で切る）・Morgan r3 1,024（カウント）・RDKit FP maxPath 6 1,024（ビット）・MACCS 167

### 2.2 損失（G:train_dreams_gine.py 285–341 行）
- 1 歩 = バッチ 128 × `grad_accum` 2。バッチは天然物（`is_np`）40% ＋ 学習の fold の全体 60%（287–292 行）
- 同じ分子式の難しい負例: 先頭 96 照会それぞれに、学習の fold の同じ分子式の構造から 16 個まで（294–309 行。`formula_to_fit` は検証の fold の構造を含まない、227–228 行）
- 損失 = InfoNCE（スペクトル → 分子、温度 0.06、正例の重複は −1e4 で隠す、323–328 行）＋ 0.6 × 指紋の BCE（スペクトル塔の `fp_logits` と正例の指紋の 0/1、329–330 行）。上流の v3 は両向きの InfoNCE（V:train_dreams_v3_model.py 154 行）で、GINE の段はスペクトル → 分子の片向きだけ
- スペクトルの増強: ピークの m/z に σ 0.002 Da の正規の揺らぎ、強度に exp(N(0, 0.15)) 倍、ピーク落とし 8%（G:train_dreams_gine.py 50–52・71–88 行）

### 2.3 学習の段（warm start の上流の依存）
上流から順に（どれも作者の Kaggle の T4、**時間は【主張】**: `hard_time_limit_s` / `max_seconds` の上限の値だけ）:
1. DreaMS の SSL 事前学習（pluskal-lab、Zenodo 10997887 の `ssl_model.ckpt`）— こちらでは作らない（公式の重み、rules-and-deps.md 270 行で使用可）
2. `casmi26-dreams-v3-fold1-isomer-hardened`: `ssl_model.ckpt` から始めて、identity-disjoint の fold 1 を検証にし、26 epoch × 400 歩、同じ分子式（足りなければ近い質量、V:train_dreams_v3_model.py 306–320・363–390 行）の負例 16 × 96 照会、温度 0.06、SWA 20 epoch から（V:train_dreams_v3_model.py 25–56 行、ssl の読み込みは 326 行）。上限 19,800 s（53 行）
3. `casmi26-dreams-gine-fold1`: 2. の `final_model.pt` を `base` に `strict=True` で読み（G:train_dreams_gine.py 233–235 行）、GINE ＋ ゲートを新しく足して 16 epoch × 400 歩。epoch 1–2 はスペクトル塔と頭を凍結して GINE とゲートだけ（43・276–279 行）。学習率 GINE 6e-4・頭 1e-4・backbone 2e-5、AdamW、cosine（46–48・255–263 行）。上限 5.2 h（53 行）
- 選び方: 各 epoch の後に検証の fold の天然物 600 照会の `val_comb_mrr25` で best を取り、最後に 2,000 照会で best と SWA を比べて勝った方を書き出す（343–369 行）。**検証の fold で選んでいるので、作者の検証の値は選びの分だけ楽観的**（推論）
- 検証の候補: 正解 ＋ 同じ分子式の構造 63 個まで ＋ 精密質量の 0.01 Da 刻みのビンで自分と前後 1 つのビンの構造を足して 128 個まで（92–121 行）、点は cos/温度 ＋ 0.6 × 予測指紋と候補の指紋の内積 / 4,263（154–156 行）
- 再現に要る入力（ファイル単位、L35）: `train.parquet`、`structures.parquet` と `SUMMARY.json`（identity-disjoint folds）、`panel.parquet`、`natural_products.parquet`、2. の `dreams_v3_scorer/final_model.pt`・`config.json`・`compliance_report.json`（G:prepare_dreams_gine_data.py 115–120・135 行、G:train_dreams_gine.py 197–198 行）

## 3. fold-safe の作り方（自前で作る形、この回は学習しない）

### 3.1 作者の重みをそのまま使えない理由
- 作者の fold は identity-disjoint の fold 1 で、こちらの照会 fold とは別の分け方（対応は **【未確認】**、§1.2）。作者の v3・GINE の重みは fold 1 以外のすべての構造（照会 fold の構造と v3 の正解を含みうる）で学んでいるので、こちらの照会 fold CV と v3 の点数づけに使うと漏れる（skill の漏れの関門。`ms-agg-derived-features.md` §3.3 が A′ について同じ注意を書いている）
- 最終の再現性: 作者の重みは作者のノートで再生成できるが、こちらの「自前の模型」にはならない（区別: 公開のレシピの再学習は皆と同じ模型）

### 3.2 自前の案（2 段階。どちらもハイパラは作者の値・既定のまま）
- **案 A（軽い、第一案）**: スペクトル塔は **こちらで既に照会 fold ごとに作っている段 1 の出力を凍結して入力にする**（どのスペクトル模型の出力が CV の rows に入っているかと、それが照会 fold で fold-safe かを、次のカードの最初に `scripts/train/ranker_query_fold_cv.py` と段 1 の rows の作り方から読む。**【未確認】**）。学習するのは GINE（G:gine_encoder.py をそのまま、1,885,701 パラメータ）と小さな射影だけ。損失は §2.2 の InfoNCE（温度 0.06）＋ 同じ分子式の負例 16 × 96
  - 学習の構造: train の構造から、照会 fold の構造（その fold の CV 用）と、v3_c1・v3_c2 の正解の canonical key を除く。照会 fold ごとに 1 本（5 本）。v3 の点数づけ用は「CV の全構造から v3 の正解を除いた 1 本」（#400 §3.3 の C1/C2 の学習と同じ形）
  - DreaMS の `ssl_model.ckpt`（1.4 GB）を使わないので、ローカルの MPS に入る見込み（**未測定**）
- **案 B（重い）**: 作者の 3 段（§2.3 の 1→2→3）を照会 fold ごとに作り直す。T4 で 1 本あたり上限 5.5 h ＋ 5.2 h（§2.3、作者の上限の値）× 5 fold ≈ 50 h 以上で、週の Kaggle GPU の残り（27.06 h、`plan_2026-12-05_night.md` 11 行の記録）を超える。ローカルの MPS での速度は未測定（DreaMS の backbone は数十〜百 M 規模と推測、**【未確認】**）。**採らない**

### 3.3 ローカル MPS で 1 epoch の秒を測る段の設計（案 A、次の回以降。この回は起動しない）
- 1 epoch の定義: 作者と同じ 400 歩（バッチ 128 × 2、§2.2）
- 測り方: 1 照会 fold の学習の構造で 50 歩だけ回し（`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6`、`LOW=0.5`、memguard `MIN_FREE_PCT=15`、起動前に memory_pressure の空き ≥ 20%）、`/usr/bin/time -l` で peak footprint、歩ごとの秒の中央値 × 400 を 1 epoch の見込みにする。分子グラフの前計算（RDKit、CPU）の秒も別に測る
- 止める線: 1 epoch の見込みが 20 分を超えたら、5 fold × 16 epoch（約 27 h。v3 用を含め 6 本なら約 32 h）がローカルの窓に入らないので案 A も「研究の記録だけ」のまま
- 漏れの assert（#400 §3.2 と同じ形）: 学習の構造の集合に照会 fold の正解の raw・canonical key が無い／v3 用の 1 本に v3_c1・v3_c2 の正解の key が無い／収束の判定は学習の構造から 2% を内部の検証に取り、照会 fold・v3 を見ない（skill の収束の規則）

## 4. 使い道と測り方

### 4.1 段 3 の特徴の族 `gine`（案。いま固定はしない — 事前登録は実装の前に別のカードで）
- 点を特徴にする（L27、平均で混ぜない）。候補ごとに:
  1. `gine_cos` = スペクトルの埋め込みと候補の GINE の埋め込みの cos
  2. 同じ分子式の候補の群の中での `gine_cos` の順位（相対）
  3. 群の中の最大との差
- c2 に効く見込みの根拠（推論）: 作者の狙いは「指紋のハッシュの衝突で位置異性体が区別できない」こと（G セル 0:3 の **【主張】**）。GINE は立体を落とした 2D グラフの結合の位置をそのまま入力にする（G:gine_encoder.py 3–4・44 行）。自己テスト（203–217 行）は位置異性体（カテコール・レソルシノール・ヒドロキノン）で**学習前の**埋め込みが違うことを確かめるだけで、スペクトルと合うかは別
- 余地は小さい: L40（lessons.md 46 行）の記録で、段 3 の対照は c1・c2 ですでに 0.93 前後、並びの中の余地は c1 0.067 / c2 0.072。同じ形で足した自前のスコアラーの族 ownsc（#352）は c1 −0.00001 / c2 −0.0015 / c3 +0.0007 で不採だった。`gine` の族も同じ結果になりうる（推論）。L40 の規則に従い、判定のジョブは特徴の重要度を保存する
- 先例の注意: 自前の異性体を分ける模型 fragnn（#120）は不採（`isomer-negatives.md` 9 行: 悪化した 19 分子の新しい 1 位はすべて同じ分子式の異性体）。L27（自前スコアラーを平均で混ぜて不採）は「単独で混ぜた」もの。ランカーの特徴として足した ownsc も上のとおり動かなかった

### 4.2 測り方（採否の規則は族 jointmol と同じ。#400 §3.3 の写し）
下の引用は `docs/research/ms-agg-derived-features.md` §3.3（#400、main a83900b）の本文を、最後の「期待の大きさ」の項目（MS-AGG に固有）を除いて**そのまま**写したもの。この族で読み替えるのは、引用の後の「読み替え」に書いた所だけ。

> - 変える 1 点: 段 3 の入力に族 `jointmol` の 5 列を足す（160 → 165 列）。段 1・段 2 の rows と族、`ranker_v4b.json` の `params`・rounds 500・seeds 0〜3 は変えない（ハイパラは既定のまま）。`scripts/train/ranker_query_fold_cv.py`（#333）で、`--allow-non-v4b-features`（357 行）を付けて 165 列で回す
> - 対照: 測る時点で採用が決まっている段 3 の構成（版 1。#387 の CH2 の行が段 3 の rows に入っていればそれを含む — c3 の並びに CH2 の候補を含めるため）。どちらだったかを report に書く。同じ rows・同じ fold で対照と変種の両方を回す
> - 指標: 照会 fold CV の c1・c2・c3 を型ごとに、変種 − 対照の MRR の差（rr の差、分子単位の paired bootstrap、2,000 回、seed 0）の 95% 区間
> - 採否の規則: **型すべて（c1・c2・c3）で下限 ≥ −0.02、かつ 1 つ以上で下限 > 0、かつ下の C1 と C2 を満たすときだけ採用**。それ以外はすべて不採。測り直し・別の set・「保留」の出口は作らない。C1・C2 が計算できなかった場合も不採（#369 3c の採用の式〈C1 と C2 の両方必須〉と同じ形）
> - C1/C2 相当の害の点検（#369 3c・3c'、#387 (d) と同じ）: 腕ごとに、CV の全行から正解の canonical key が v3_c1・v3_c2 の正解と同じ照会を除いた行で 1 回だけ学習し、v3 の 2 set を点数づけする
>   - **C1** = v3_c1 で変種 − 対照の rr の差の 95% 区間（分子単位、2,000 回、seed 0）の下限 ≥ −0.02
>   - **C2** = v3_c2 で正解が上位 25 に入る分子の数が変種 ≥ 対照（あわせて順位の変わった分子を記録）
>   - A′ の FPNet などの模型が v3 の正解を学習で見ているので、C1・C2 は #369 の 3c' のとおり「同じ模型を使う 2 腕の間の害の点検」としてだけ読み、その旨を結果に書く（線は変えない。C1・C2 は害が無いことの確かめで、伸びの根拠にはしない）
> - 検出力（既存の記録、#369 3e）: MDE は c1 0.0187、c2 0.0127、c3 0.0168〜0.0184。c3 は正解に候補が届く照会が少ない（#369 3e: 届いた照会 112 / 3,449、L40: c3 で候補に入らない割合 0.876）ので、並びの特徴だけでは c3 の下限 > 0 は出にくい。伸びが出るとすれば c2（参照の無いプールの候補どうしを分ける）と読むが、これは推論で、規則は変えない

- 読み替え（ここだけを変える。それ以外は引用のまま）
  1. 族 `jointmol` の 5 列（160 → 165 列）→ 族 `gine` の 3 列（§4.1、160 → 163 列。対照に jointmol が採用で入っていれば、その列数から 3 列増える）
  2. 「C1/C2 相当の害の点検」の「1 回だけ学習」は段 3 の LightGBM の学習のこと。`gine` は族の側にも学習する模型（GINE）があるので、v3 の 2 set の点数づけに使う GINE は §3.2 の「CV の全構造から v3 の正解を除いた 1 本」にする。CV の rows の `gine` の列は、その照会 fold の構造を学習に含まない GINE（fold ごとの 1 本）で計算する
  3. 期待の大きさ: 根拠が無い（作者の検証の値は **【未確認】**、§1.2。ownsc の前例は §4.1）
- v3_c2 の今の値は 0.0304（日報 2026-12-05 夜 21 行の写し: #369 の判定で 0.0258 → 0.0304。#369 の元のコメントの行はこの回で照らせていない **【未確認】**）

## 5. 区切りとの関係

- 区切り: 版 1 ＋ CH2 の提出は 12/11 12:00 JST（#387 (e)）。族 jointmol の判定は 12/09 03:30 まで（計画 2026-12-05 夜 項目 2）
- この案の残りの段: 事前登録 → 段 1 の rows のスペクトル入力の fold-safe の確かめ → 実装と漏れの assert → MPS の 50 歩の試し → 5 fold ＋ v3 用の 6 本の学習 → 特徴の計算 → CV と C1/C2 → 提出のノートへの組み込み（Kaggle 上で隠れテストの候補の分子グラフを作り GINE を流す）。学習だけで、1 epoch 数分としても 6 本 × 16 epoch で数時間〜数十時間（未測定）
- jointmol の実装・判定と同じ窓（ローカルの重いジョブは 1 本だけ）を取り合う
- **したがって 12/11 には間に合わない見込みで、この回の成果は「研究の記録だけ」とする。** 12/11 の後、締切（12/14 23:59 UTC）までの残りでも、提出のノートへの組み込みと commit run（約 7〜8 h、#387 (e)）が要るので、最終の提出に入る見込みは低い（推論）。この判断は値を見る前で、計画（②）が変えるなら事前登録とレビューを経る
