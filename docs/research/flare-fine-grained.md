# 調査: FLARE（ピークと原子の細かい対照学習）を、c2（同じ分子式の異性体）の並びの特徴として使えるか

Issue #3（親）。計画 2026-12-06 昼 項目 3。① の report Q5（2026-12-06 昼）の続き。

## 0. 結論を先に（区切りとの関係は §6）

- **12/11 12:00 JST の区切り（#387 (e)）には間に合わない見込みなので、この案は「研究の記録だけ」とする。** 版 1 ＋ CH2 の提出、CH3（#392）の判定には入れない。理由は §6。この判断は値を何も見ていない時点のもの
- FLARE は「スペクトルの各ピーク（部分分子式 14 元素の数 ＋ 強度）の埋め込み」と「分子グラフの各原子（GCN）の埋め込み」の間で、両方向の max の平均を類似度にして対照学習する模型。MassSpecGym の分子式の候補（＝同じ分子式の異性体だけを並べる設定）で rank@1 22.66%（JESTR 11.85%、MVP 11.10%。論文の本文は MVP を second-best と呼ぶが、この設定の表 1 の 2 位は JESTR）と、c2 に当たる設定で強い（論文の表 1。§2.3）
- 公開物（Hugging Face の Space）には **学習・推論・部分分子式の割り当てのコードと、学習済みの重み `pretrained_models/flare.ckpt`（83,201,370 B）がある**（§1.1 で一覧を確かめた）。README は MIT ライセンスと書くが、**`LICENSE` のファイルは Space の中に無い**（117 項目の一覧に無い）。論文は CC BY 4.0
- 使い道の案は「FLARE の点（スペクトルと候補の類似度）とその分子式の群の中の相対の列を、段 3 の LightGBM の特徴の族にする」（L27: 新しい点は平均で混ぜずランカーの特徴にする）。測り方は族 jointmol（#400 §3.3）と同じ規則（§5）
- 作者の重みはそのままではこちらの照会 fold CV・v3 で測れない（MassSpecGym で学習している。既存の記録で MSG はこちらの照会と大きく重なる〈c1 の 57%〉。FLARE の分割では数え直していない。§4.1）。fold-safe に測るには、競技の train で自前に学び直す（5 fold ＋ v3 用 1 本）必要がある

## 1. 出典（印つき）

### 1.1 開いて読んだもの【確認済み】
1. 論文: Chen, Rushing, Hassoun「FLARE: Fine-grained Learning for Alignment of spectra-molecule REpresentation Enhances Metabolite Annotation」bioRxiv 2026-01-28、DOI 10.64898/2026.01.27.702086、PMC12873900（https://pmc.ncbi.nlm.nih.gov/articles/PMC12873900/ ）、PMID 41659479
   - 読んだ範囲: 要旨、§1、§2.1・§2.3〜§2.6 の一部、表 1、§3、§4.1〜§4.3（Europe PMC の全文 XML を本文に直して grep と通読）。補遺（Table S2 の模型の大きさ・探索の範囲）は開いていない
   - ライセンス: 本文の冒頭に「Creative Commons Attribution 4.0 International License」（Crossref の license 欄も `http://creativecommons.org/licenses/by/4.0/`）
2. 公開物: Hugging Face の Space `HassounLab/FLARE`（https://huggingface.co/spaces/HassounLab/FLARE ）、コミット `febfd0557a1d31c34ec627ee9ecc949cfbb21da2`（lastModified 2026-11-30T23:44:21Z）
   - `https://huggingface.co/api/spaces/HassounLab/FLARE/tree/main?recursive=true` で 117 項目の一覧を取った。中身を読んだのは README.md（sha256 `ce0285e1…`）、`run_scripts/README.md`、`run_scripts/msgym_main/params.yaml`（sha256 `45b7b856…`）と `params_cand_by_form.yaml`、`0_run_train.sh`、`requirements.txt`、`flare/models/contrastive.py`（sha256 `0f7f75af…`）、`flare/utils/loss.py`（sha256 `cbc71809…`）、`flare/data/datasets.py`・`transforms.py`、`flare/utils/data.py`、`flare/subformula_assign/run.sh`・`assign_subformulae.py` の該当行
   - 重み `pretrained_models/flare.ckpt` は一覧で大きさ（83,201,370 B）を見ただけで、落としていない

### 1.2 開いていない・分からないもの【未確認】
- **コードのライセンスの本体**: README 67 行は「This project is released under the [MIT License](LICENSE)」、62 行は `LICENSE`・`CITATION.cff` があると書くが、117 項目の一覧に `LICENSE` も `CITATION.cff` も無い。Space の cardData にも license の欄が無い。だから「MIT と書かれているが本体のファイルが無い」が事実で、MIT として扱ってよいかは**未確認**（作者に聞く・本体が足されるのを待つ、のどちらか）
- **学習の時間**: 論文の本文（§4）にも README にも GPU・時間の記載が無い（本文の grep で `GPU`・`NVIDIA`・`hours` は 0 件。補遺は開いていない）。params は `max_epochs: 2000`、`early_stopping_patience: 300`（params.yaml 20・29 行）、`batch_size: 64`、`lr: 2.88e-05`、`accelerator: gpu`
- `flare.ckpt` がどの params・どの分割で学習されたか（README は「論文の主模型」とだけ。中身を開いていない）
- 補遺の Table S2、MassSpecGym 自体のデータのライセンス（この回は開いていない）
- DGL 1.1.3（requirements.txt）が macOS arm64・Kaggle のオフラインで入るか（試していない）

## 2. 模型と学習

### 2.1 入力（論文 §4.2、コードで照らした）
- 親の分子式と付加イオンが**既知**であることを前提にする（§4.2「assuming that the parent chemical formula and adduct are known」）
- スペクトル: MIST の列挙で各ピークに部分分子式を ±20 ppm で付ける（`assign_subformulae.py` 52・96 行の既定 20 ppm）。強度の上位 60 ピーク（同 76 行 `max_peaks=60`）。部分分子式を 14 元素（C, H, O, N, P, S, Cl, F, Br, I, B, As, Si, Se）の数のベクトルにし、train の最大で割って正規化、強度をつなぐ。親の分子式は強度 1.1 の固定で必ず入れる（本文。コードの該当行は照らしていない）
- 分子: 原子を節、結合を辺とするグラフ。節の特徴は原子の種類・質量・価数・環・電荷・ラジカル・キラリティ・次数・水素数・芳香族（本文）。GCN 3 層（params `gnn_type: gcn`、89 行）
- スペクトル側は MLP の後に transformer（params `spec_enc: Transformer_Formula`、69 行）

### 2.2 損失と類似度（論文 §4.3 式 1〜4、`flare/utils/loss.py` 52 行 `filip_loss_with_mask`）
- 類似度 = (ピーク → 原子の cos の max をピークで平均 ＋ 原子 → ピークの cos の max を原子で平均) / 2（FILIP 型。loss.py 93・105 行の `max`）
- 損失 = バッチ内の対称な対照損失（温度 τ。params `contr_temp: 0.02277`、30 行）
- 推論: `contrastive.py` 221 行 `filip_similarity_batch` で候補ごとの点を出し、`_compute_rank`（134 行）で並べる

### 2.3 結果（論文 表 1、MassSpecGym の test。数字は表の写し）
- 質量の候補: FLARE rank@1 43.15 / @5 75.59 / @20 92.89、MVP 26.37 / 58.90 / 86.88、MIST 14.64
- 分子式の候補: FLARE rank@1 22.66 / @5 50.00 / @20 75.15、MVP 11.10 / 31.14 / 61.99、MIST 9.57、JESTR 11.85
- 注意: MassSpecGym の質量の候補の設定で、スペクトルの部分分子式は**その照会の分子式**（既定はラベルの分子式。`datasets.py` 127〜129 行で metadata の `formula` を使う）で付けている。msbuddy で予測した分子式で付ける変種のスクリプトもある（`run_scripts/msgym_cand_by_mass_msbuddy_pred_form/`）。質量の候補の 43.15% は「正しい分子式を知っている」ことの得を含みうる（推論。msbuddy の変種の値は論文の本文で見つけられていない【未確認】）
- 分子式の候補の 22.66% は、全候補の分子式が同じなので上の得は無く、c2 に当たる比べとして読める（推論）

## 3. この競技での使える条件

- **規則**: 760397 id 3557921（`rules-and-deps.md` 104 行）「公開スクリプトで学習し直すのは可。公開の重みを直接使うのも、元の学習コードと許可データがあれば可」。761105 id 3558579（同 44 行）「MassSpecGym-trained models … are allowed」。FLARE は学習コードがあり MassSpecGym で学習しているので、作者の重みも規則上は使える側と読む（**こちらの読み**。FLARE を名指しした主催者の答えは無い）
- **ライセンス**: 論文 CC BY 4.0【確認済み】。コードは README が MIT と書くが `LICENSE` の本体が無い【未確認】（§1.2）。自前に学び直す場合も、部分分子式の割り当て（MIST 由来のコード）と模型のコードを借りるなら、この点を先に確かめる
- **第三者データ**: 作者の重みは MassSpecGym（Space の HF API の応答のトップレベルの `datasets` 欄 `roman-bushuiev/MassSpecGym`。cardData〈README の frontmatter〉には datasets も license も無い）。自前に学び直すなら競技の train だけで足り、第三者データは要らない
- **オフラインで動くか**: 推論は torch・DGL・dgllife・RDKit・pytorch-lightning で、ネットは要らない（コードの依存の一覧からの推論）。Kaggle の提出のノートに入れるには DGL 1.1.3 と dgllife の wheel を dataset で持ち込む必要がある（入るかは試していない【未確認】）。私的 dataset の残りは小さい（スキルの記録 121 MB 程度）
- **こちらの設定への当てはめ**: こちらの窓の候補は分子式が混ざるので、**候補の分子式ごとにスペクトルの部分分子式を付け直し**、その分子式の群の候補を並べる形になる（FLARE の「分子式は既知」の前提を、候補の分子式で満たす）。c2（同じ分子式の異性体）の群の中の並びは論文の分子式の候補の設定と同じ形
- **fold-safe に学習する費用**: 6 本（照会 fold 5 本 ＋ v3 用に v3 の正解を除いた 1 本）。1 本の時間は分からない（§1.2）。DreaMS-GINE（#402 §5）と同じく、ローカル MPS で 1 epoch の秒を先に測る段が要る（未測定）

## 4. 漏れの点検（playbook §4.2 (a)〜(e) に沿って）

### 4.1 作者の重みを CV・v3 で使えない理由
- `flare.ckpt` は MassSpecGym（MSG）で学習している（README・run_scripts の既定。train だけか train ∪ val かは未確認）。重なれば、その照会の点は正解を学習で見た模型の点になる（(d) と同じ考え方: 「dev の分子で学習していない重みだけを使う」）
- 既存の記録では、MSG の構造はこちらの照会と大きく重なる: 「MSG は k0・k1 の照会の 36.8%」（`glacier-timstof-finetune.md` 82 行）、「c1 は 57% が MSG」（同 121 行）。これは ICEBERG・GLACIER の MSG の重みについての数で、FLARE の重みの学習の分割で数え直してはいない（この回は数えていない）
- だから作者の重みを CV の採否に使うなら、ICEBERG・GLACIER と同じく #361 §6 の規則 5（MSG train ∪ val の照会は族を照会ごと NaN）と「MSG に入らない照会で読む」が要り、MDE が大きくなる（c1 で約 1.5 倍、同 121 行の推定）。v3 では「同じ模型を使う 2 腕の間の害の点検」にしか使えない

### 4.2 自前に学び直す場合の点検（(a)〜(e)）
- (a) 該当の読み替え: FLARE の点は、その照会の fold の構造を学習に含まない FLARE（fold ごとの 1 本）で作る。v3 の 2 set は CV の全構造から v3 の正解を除いた 1 本で作る
- (b) ライブラリの参照は使わない族なので該当しない（FLARE はスペクトルと候補の構造だけを読む）
- (c) 部分分子式の割り当ての「最大で割る正規化」の最大は、その fold の学習側の構造だけから取る（全 train から取ると fold の外の値が入る。小さいが規則どおりにする）
- (d) 予測スペクトルは使わない
- (e) 段 3 の学習・評価は今までどおり照会 fold の GroupKFold（`ranker_query_fold_cv.py` の学習側 = fold ≠ k の assert）

## 5. 使い道と測り方（案。いま固定はしない — 事前登録は実装の前に別のカードで）

### 5.1 段 3 の特徴の族 `flare`（案）
- 候補ごとに: (1) `flare_sim` = §2.2 の類似度（候補の分子式で付けた部分分子式のスペクトルと候補のグラフ）、(2) 同じ分子式の候補の群の中での `flare_sim` の順位、(3) 群の中の最大との差
- c2 に効く見込みの根拠（推論）: 論文の分子式の候補の rank@1 が MVP の約 2 倍（§2.3）。ただしこちらの段 3 の対照は c1・c2 ですでに 0.93 前後で、並びの中の余地は c2 0.072（L40、lessons.md）。同じ形で足した自前のスコアラーの族 ownsc（#352）は不採、jointmol（#399）も不採だった。`flare` の族も同じ結果になりうる

### 5.2 測り方（採否の規則は族 jointmol と同じ。#400 §3.3）
- 規則の本文は `docs/research/ms-agg-derived-features.md` §3.3（#400）。変える 1 点を「族 `flare` の 3 列を足す」に読み替える。対照は測る時点で採用が決まっている段 3 の構成、指標は照会 fold CV の c1・c2・c3 の型ごとの rr の差（分子単位の paired bootstrap 2,000 回、seed 0）の 95% 区間、採否は「型すべてで下限 ≥ −0.02、かつ 1 つ以上で下限 > 0、かつ C1・C2」。測り直し・保留の出口は作らない
- C1・C2 の v3 の点数づけに使う FLARE は §4.2 (a) の「v3 の正解を除いた 1 本」
- 検出力（#369 3e の記録）: MDE は c2 0.0127。論文の差（分子式の候補で +11.6 点の rank@1）がこちらの段 3 の中でどれだけ残るかの根拠は無い
- ハイパラは作者の params のまま（`run_scripts/msgym_main/params.yaml`）。こちらの値を見て変えない

### 5.3 その前に安く確かめられること（順に。どれも値で採否は決めない）
1. コードのライセンスの本体の有無を作者・Space で確かめる（§1.2）
2. 作者の重みを使う道を残すなら、FLARE の学習の分割（`split_pth`、params では null）を確かめ、CV・v3 の正解との重なりを数え直す（§4.1。自前に学び直す道なら要らない）
3. 競技の train のスペクトルに MIST の部分分子式の割り当てを流し、割り当てられたピークの割合を数える（timsTOF の照会で割り当てが崩れないかの確かめ。論文 §2.5 は誤った割り当てで点が崩れる例を挙げている）
4. ローカル MPS で 1 epoch の秒を測る（DGL が macOS arm64 で入るかを含む）

## 6. 区切りとの関係

- 区切り: 版 1 ＋ CH2 の提出は 12/11 12:00 JST（#387 (e)）。CH3 の CV の判定は 12/09 03:30 JST まで（#392 §5）
- この案の残りの段: §5.3 の 1〜4 → 事前登録とレビュー → 実装と漏れの assert → 6 本の学習（1 本の時間は未知）→ 特徴の計算（候補の分子式ごとの部分分子式の割り当て。照会あたりの分子式の数・候補の数は数えていない）→ CV と C1/C2 → 提出のノートへの組み込み（DGL の wheel の持ち込み、隠れテストの候補でグラフと割り当てを作る）→ commit run（約 7〜8 h、#387 (e)）
- ローカルの重いジョブは 1 本だけで、CH3 の作業と同じ窓を取り合う
- **したがって 12/11 には間に合わない見込みで、この回の成果は「研究の記録だけ」とする。** 12/11 の後、締切（12/14 23:59 UTC）までの残りでも、上の段と commit run が要るので最終の提出に入る見込みは低い（推論）。12/11 の後に残るのは、§5.3 の安い確かめ（1〜3）を研究の記録として進めることまで。この判断は値を見る前で、計画（②）が変えるなら事前登録とレビューを経る
