# 調査: 検索向けの対照学習の損失（ms-mole）と、TC 06 の ctr 項・自前スコアラーの損失の比較、次の自前モデルの事前登録の下書き

Issue #347。計画 2026-11-30 夜 項目 5（カード t_4e818b43）。Refs #315 #314。**読むだけと数えるだけ**（学習・推論・Kaggle の push はしていない。GPU 0）。2026-11-30 01:00〜 JST に読んだ。

印: **確認** = 原文・コードをこちらで開いて読んだ ／ **主張** = 著者の申告で、こちらで再現していない ／ **未確認** = 調べていない・分からない。論文の数値はすべて **主張**（こちらで再現していない）。

前の調査 `docs/research/objective-mismatch.md`（#56）は 2602.16507 の表 1・表 6 と提言を読んだ。この文書は、その続きとして **損失のコード**（候補・負例・温度）を読み、こちらの 2 つの学習の損失と 1 行ずつ比べる。

## 1. 出典

1. **確認** A: De Waele et al., "On objective mismatch in molecular retrieval from tandem mass spectrometry", arXiv:2602.16507v2（2026-11-09、NeurIPS 2026）。https://arxiv.org/abs/2602.16507v2 、全文は https://arxiv.org/html/2602.16507v2 （CC BY 4.0）。HTML の全文を取り、§2.2 式 (4)・§4・表 1・App. F・App. G（図 3・表 3・表 4）・App. H（表 9）を読んだ
2. **確認** A のコード: https://github.com/gdewael/ms-mole （MIT、Copyright (c) 2025 Gaetan De Waele。clone した HEAD `45a0325d`、2026-11-09）。`ms_mole/loss.py`（全 361 行）、`ms_mole/train_transformer_retriever.py`（引数と損失の組み立て）、`ms_mole/data.py`（`get_n_max`）、`ms_mole/utils/generate_scripts_enveda.py`、README の Enveda-180 の節を読んだ
3. **確認** B: Krzakala et al., "MSAlign: Aligning Molecule and Mass Spectra Representations for Metabolite Identification", arXiv:2605.19752v3。https://arxiv.org/html/2605.19752v3 （CC BY 4.0）。§3 式 (4)・(6)、表 5、App. B.1 を読んだ（前の調査 #56・#99 でも読んでいる）
4. **確認** C: Kalia et al., "JESTR: Joint Embedding Space Technique for Ranking Candidate Molecules for the Annotation of Untargeted Metabolomics Data", arXiv:2411.14464v3。https://arxiv.org/html/2411.14464 （CC BY-SA 4.0）。コード github.com/HassounLab/JESTR1 （**未確認**: 開いていない）。§2.3（候補による正則化）、§3.6（正則化を外した比較）、補足 S1（温度 0.05、バッチ 32、k_aug 32）を読んだ
5. **未確認**（名前だけ。開いていない）: InfoNCE の元の論文 van den Oord et al., arXiv:1807.03748。CMC（Tian et al. 2020）、CMSSP（Chen et al. 2024）は C の本文の引用で見ただけ

こちら側のコード（**確認**、sha256 を書く）:
- TC 06: `casmi26-training-code` の `scripts/06_train_fpnet.py`（sha256 `20ae6ca4…`、scratch の 3 つの写しで一致）と `casmi/traindata.py`（`Data.negatives`・`batch`・`window_mrr`）
- 自前スコアラー: sanpier kit の `train.py`（sha256 `2a5aad69…`、#314 の学習に使っている写し `scratch/scorer_train/kit_staged/`）、`model.py`（`2547418…`）、`config.json`（`563fb2a2…`）。fold の分け方は `origin/scorer-own-5fold` の `scripts/scorer_own/train_fold.py`（`8751706`）

## 2. 3 つの損失を 1 行ずつ比べる

**ms-mole（A の Transformer、Contr. Fp-Cos / Emb-Cos）**（`loss.py`）
- 点: Fp-Cos = `cos(σ(W h), 候補の指紋)`（`FingerprintContrastiveFPCosineLoss.reranker`）。Emb-Cos = `cos(W₁ h, W₂ 候補の指紋)`（指紋を 256 次元〈`--contrastive_dim` 既定〉に射影）
- 損失: `listwise_contrastive_loss` = 照会ごとに `[正解の点, 正解以外のすべての候補の点] / temp` の交差エントロピー（正解のラベルが複数あれば最初の 1 つを正解に、残りの正解は分母から外す）。**BCE などの補助の項は無い**（指紋の当たりの項を足す `CombinedLoss`〈IoU と半々〉はコードにあるが、表 1 の行ではない）
- 負例: その照会の **評価と同じ候補リスト**（PubChem の同質量 ±10 ppm から無作為に最大 256。A §4）を毎 step **全部**使う（`get_n_max` は先頭から切るだけで、引き直さない）。バッチ内の他の照会の正解は使わない
- 温度: 引数の既定は `--temp 1.0`。表 1 の値は MassSpecGym・MLP の検証の HR@20 で選んだもの（表 4: Fp-Cos は τ = 1/256、Emb-Cos は 1/64）を、Transformer と Enveda-180 にもそのまま使う（App. F「All tuning was performed using MLP models」「All Enveda-180 experiments adopt the hyperparameters from our MassSpecGym experiments」、最大 20 epoch）。Enveda の生成スクリプトの既定は `temp 0.5`・`n_max_cands 256`・`batch_size 32` で、こちらは表 1 の設定と同じかどうか**未確認**
- 学習率は 5 値 × 5 回で選んでいる（App. F）。これはこの競技では写さない（§4）

**TC 06（FPNet、`06_train_fpnet.py` 64〜73 行）**
- 点: `raw = FPc @ z`（候補の **二値の指紋** と **ロジット z** の内積）、`sc = (raw − 行の平均) / √nbits`（nbits は `fp_bits.npy` の長さ）。cosine でも σ(z) でもない
- 損失: `loss = BCE(z, 正解の指紋) + 1.0·CE(sc, 0) + 0.1·MSE(元素)`。ctr 項は「正解 1 + 負例 63」の 64 列の softmax
- 負例: `Data.negatives` = 正解の質量 ±10 ppm（`ppm=10.0`）の **pool の窓**（`work/pool_meta.parquet`。照会の fold の構造や COCONUT の構造も含む全 pool。`searchsorted` で窓を取るので pool は質量順のはず〈**未確認**〉）から **復元抽出で 63 個**。正解と同じ番号は隣に置き換える。**同じ候補の重なりは外さない**（ms-mole・kit と違う）。窓が 2〜7 個なら半分を pool 全体からの無作為で埋め、窓が 1 個以下なら全部無作為
- 温度: 明示の τ は無い。目盛りは 1/√nbits と z の大きさで決まる
- バッチ内の他の照会は使わない（候補ベース）

**自前スコアラー（sanpier kit、`train.py` 109〜128 行）**
- 点: `cos(z, m)/τ`（z = スペクトル側の正規化埋め込み、m = Morgan 2048 bit を MLP で 192 次元にした正規化埋め込み）、τ = `temperature` 0.1。推論の点はこれに `fp_score_weight`·(fp·p̂)/2048 を足す
- 損失: `retrieval = CE([z·mᵀ（バッチ 96 × 96）, z·nm（96 × 16）] / τ, 対角)` ＋ `aux_weight 0.5 · BCE(p̂, fp, pos_weight)`
- 負例: **バッチ内の他の正例 95 個** ＋ 照会ごとの **hard negative 16 個**（`hard_pools`: 学習の分子だけから、同じ組成式を先に、次に中性質量の近い順で 128 個の pool を作り、そこから 16 個を非復元で引く）。重なり（バッチの正例と同じもの、同じ行での繰り返し）は −∞ で外す
- 温度: 0.1（kit の config。変えない）

**こちらで数えたこと（ラベルを使わない。`scripts/research/scorer_negatives_mechanism.py`、出力 `docs/research/retrieval-contrastive-loss/negatives_fold0.json`）**
- 自前スコアラー fold 0 の学習の分子 197,158（`key_folds.parquet` で fold 0 を外し、kit の hash 規則で内部検証 10% を外したもの）から 5,000 照会を無作為に選び、kit の分母 111 列（95 + 16）のうち、照会の ±10 ppm の窓に入る列の割合を数えた。窓の作り方の写しは、kit の `hard_pools` と 300 照会で一致することを確かめた（self_test）
  - バッチ内の 95 列: 窓に入るのは平均 **0.029 列**（0.03%）
  - hard negative 16 列: 窓に入るのは平均 **6.71 列**
  - 分母 111 列のうち窓に入る割合: **6.1%**
  - 学習の分子の中での ±10 ppm の窓の大きさ（自分を除く）: 中央値 44（10・25・75・90% 点 3・14・90・142）。窓が 128 以上の照会は 12.9%
  - 128 個の pool のうち窓に入るのは平均 53.8 個、同じ組成式は平均 33.1 個
- 読み: kit の分母の 94% は、評価の候補（±10 ppm の窓）ではあり得ない質量の分子。TC 06 と ms-mole の分母は、ほぼすべて窓の中（TC 06 は窓が 8 個未満の照会だけ外の分子が混ざる）。これは B 表 5（後述）が「バッチ内の負例は易しすぎる」と言っている状態そのもの

## 3. 論文の要点

**A（2602.16507v2）**
- 表 1（Enveda-180、同質量候補、Transformer、HR@1 / HR@5 / HR@20、%）: BCE 53.01 / 68.20 / 79.28、FL 57.30 / 72.42 / 82.49、Contr. Fp-Cos 63.11 / 81.04 / 89.97、Contr. Emb-Cos 63.05 / 82.54 / 92.98（**確認**: HTML の表の値。日報 Q4 の数と一致）。MRR は無い
- 対照の損失が検索に強く、指紋の当たり（Tanimoto）を最も良くする IoU は検索が最も弱い（パレート前線、図 1）
- 表 4（MassSpecGym・MLP・検証）: Fp-Cos の HR@1 は τ = 1/256 で 11.31、τ = 1 で 8.17。温度で検索の値が大きく動く。Tanimoto の最良は τ = 4 で、検索の最良と逆
- App. H 表 9（Emb-Cos、MassSpecGym）: 負例の候補の数を増やすほど良い傾向（"Hard" 同質量 64 → 1024 で HR@1 7.74 → 11.64）。ただし、モデルで「難しい」ものを掘った負例より、MassSpecGym の同質量の無作為の候補 256（12.29）の方が良い。同組成式の候補 256 で学習すると、同質量の検索では 10.43 に下がる
- 分け方（§4、App. G 図 3）: Enveda-180 の 184,330 分子を MCES 距離の単連結クラスタリング（適応しきい値 max(3, 0.1·min 重原子数)）で分ける。学習 / 検証 / テストは 149,054 / 17,969 / 17,307 分子。テストに学習とほぼ同じ指紋の分子は無い。**この競技の fold（`casmi26-identity-disjoint-validation-folds` の `fold_identity`、TC の split）とは別の分け方**で、表 1 の差がこの競技の fold・候補（v2-pool の窓、PubChem 層）で同じ大きさに出るとは言えない
- 学習率・γ・τ はすべて MassSpecGym の検証で選んでいる（App. F）

**B（MSAlign、2605.19752v3）**
- 表 5（MassSpecGym 組成式分割、R@1 / R@5 / R@20、3 seed 平均）: バッチ内の InfoNCE 19.5 / 42.6 / 67.7、**候補ベースの InfoNCE 47.5 / 71.3 / 87.0**、回帰 22.8 / 16.7（R@1）
- 主張（§3）: バッチ内の分子は質量や組成式で簡単に見分けられるので、バッチ内の負例は損失の情報が少ない。化学的に決まる候補集合そのものが hard negative になる。App. A.2 で候補ベースの InfoNCE が top-1 の誤りの上界になることを示す（**未確認**: 証明は読んでいない）
- 温度は学習するパラメータ（対数で、初期値 0.07。App. B.1）

**C（JESTR、2411.14464v3）**
- スペクトルと分子の埋め込みの cosine / τ（τ = 0.05）のバッチ内の対照学習に、**候補（同組成式の PubChem の分子を Tanimoto の近い順）との cosine を下げる正則化の項**を足す（§2.3、S1: バッチ 32、k_aug 32）
- 正則化を外して学び直した比較（§3.6）: 正則化があると rank@1 が NPLIB1 で 11.4%、NIST2020 で 6.0%、MoNA で 37.1% 良い（論文の書き方は「improves rank@1 by …%」で、相対か絶対かは本文から読み切れていない）。MassSpecGym では一貫した伸びは無かった（同質量の候補ではすべての rank@k で少し下がった）
- 温度などはグリッド探索で選んでいる（S2）

**3 本に共通すること**: 評価の候補と同じ種類の分子（同質量・同組成式）を負例に入れると検索の値が上がる。バッチ内の負例だけ、または易しい負例が大半の分母は弱い（B 表 5 が直接の比較、C §3.6 が足し算の比較。ただし C は MassSpecGym では伸びなかった）。A 表 9 は「数が多いほど良い」「無作為の同質量の候補が、掘った hard negative より良い」。

## 4. この競技で使う条件

- ライセンス: ms-mole は MIT、論文 A・B は CC BY 4.0、C は CC BY-SA 4.0。**コード・重みは取り込まない**。使うのは「分母を候補で作る」という考え方だけで、実装は kit の `train.py` を文字列の置き換えで変える（#314 の `train_fold.py` と同じやり方）
- 外部データ: 使わない（kit と同じく競技の `train.parquet` だけ）
- ハイパラ: 論文の τ（1/256・1/64・0.05）・候補の数（256）・学習率は、どれも著者がそれぞれの検証で選んだ値なので **写さない**。kit の既定（τ 0.1、batch_size 96、hard_negatives 16、negative_pool 128、aux_weight 0.5、lr 2e-4、patience 4、seed）は変えない。変える 1 点の中で数が要るところは、kit の既定の値から決まる数だけを使う（§5）
- 再現性: 学習は自前のコード（kit ＋ 置き換え）と競技の train だけで完結し、Kaggle の private Model として配れる（#314 と同じ）

## 5. 次の自前モデルの案（事前登録の下書き。まだ登録しない・学習しない）

### 5.1 どれにするか: スコアラーの次の版（scorer-v2）にする

- 版 3（TC 06 の次）にしない理由
  - TC 06 の ctr 項は、すでに窓の中の候補だけで分母を作っている（§2）。論文から拾える違いは「点を cos(σ(z), fp) にする」「候補を増やす」で、どちらも新しい定数（τ、K）を要る。τ を論文から持ち込むのは §4 の決まりに反し、こちらの検証で選ぶのはハイパラ調整になる
  - 学習は Kaggle T4 だけ（版 2-fp16 で 1.3986 it/s の実測、#315 の関門のコメント）。40,000 step で約 8 h の GPU を使い、v3 では測れない（TC 06 は照会 fold 以外の train 全体で学習し、v3 の正解を含む）。測り方は照会 fold CV だけで、段 1 も GPU が要る（項目 4: CPU では動かない）
- scorer-v2 にする理由
  - kit の分母の 94% が窓の外の分子（§2 の数え上げ）。B 表 5・C §3.6・A 表 9 が示す「候補を負例にする」と一番離れている
  - 変える 1 点の数を kit の既定から決められる（新しい定数を作らない）
  - ローカル MPS で学習でき（#314 で 5 本の学習の実測あり）、fold 0 のモデルで v3 を漏れなく測れる（§5.4）

### 5.2 変える 1 点

**softmax の分母から「バッチ内の他の正例」の 95 列を外し、その代わり各照会の hard negative を 16 個から 111 個（= batch_size − 1 + hard_negatives。分母の列の数を据え置く）に増やす。**
- 引き元は kit の `hard_pools`（同組成式を先に、次に中性質量の近い順、negative_pool 128）のまま。128 ≥ 111 なので非復元で引ける（kit の `replace=len(pool)<hard_negatives` の規則のまま）
- 重なりの −∞ の規則: 「同じ行で同じ候補が繰り返したもの」だけを外す。「バッチの他の正例と同じもの」を外す規則は、バッチ内の列が無くなるので要らなくなる（外すと、窓の中の負例を理由なく捨てることになる）。これは変える 1 点に付いてくる変更として書く
- 正例の列は対角（`z·m_i`）の 1 列だけになる: `logits = [z_i·m_i, z_i·nm_{i,1..111}] / τ`、正解の位置 0
- 変えないもの: τ 0.1、aux の BCE（0.5、pos_weight）、モデルの構成、内部検証（診断 MRR@25、候補 256、patience 4）、refit、推論の点の式（`cos/τ + 2.0·(fp·p̂)/2048`）、学習率、step 数の決め方
- 期待（書くだけ）: 分母の窓の中の列が平均 6.7 → 約 46.6（= 111/128 × 53.8 の見込み。未測定）に増える。B 表 5 の差（R@1 +28 点）は「hard negative が 0 個」の比較で、kit はすでに 16 個持つので、差はそれより小さいはず。大きさは分からない
- 実装（次の回、別の PR）: `train_fold.py` の置き換えの一覧に `(old, new, count)` を足し、当たる回数を assert する。置き換えの前後の差を `difflib` のテストで固定する。損失の新旧を、小さな合成のバッチで手計算と合わせる単体テストを書く

### 5.3 学習の場所と時間（測定からだけ。L24）

- 場所: ローカル MPS（オーナーの方針「Local で学習できるなら Local で」）。#314 の trainer が終わってから（同時に 1 本）
- 今ある実測（#314 の kit、同じ `train.py` のログ。1 epoch = 500 step）
  - 他の重い GPU のジョブが無いとき: 1 epoch **25〜32 s**（fold 2・full の HOLDOUT と REFIT の中央値 25〜27 s）
  - 他のジョブと MPS を分けているとき: 1 epoch **142〜338 s**（fold 0・1 の中央値 159〜166 s）
  - epoch の数（patience 4 で止まった実測）: HOLDOUT 48〜67、REFIT 44〜63（fold 0・1・2・full）
- 新しい版の 1 step は重くなる: 分子側の MLP に通す行が 1 step あたり 96 + 96×16 = 1,632 行から 96 + 96×111 = 10,752 行に増える（指紋を MPS に送る量も同じ比で増える）。**この増え方の時間は測っていない**
- だから学習の前に、同じスクリプト・同じ精度（MPS fp32）で 1 epoch（500 step）の速さの試走をし、その s/epoch × （HOLDOUT ＋ REFIT の epoch 数）で見込む。epoch 数は収束の規則（patience 4）で決まるので、見込みには上の実測の幅（92〜130 epoch）を使い、「見込み」と書く
- メモリ: 試走で `/usr/bin/time -l` の最大 RSS と `footprint` を測る（#314 の trainer は約 4.5 GB と計画に書かれている。新しい版の値は未測定）。memory_pressure の空き ≥ 15% と、他の python/MLX で max(RSS, footprint) ≥ 3 GiB が無いことを起動の条件にする
- 1 段目は fold 0 の 1 本だけ（§5.4 の v3 に要るのはこれだけ）。fold 1〜4 と full は、§5.4 で「採」になった後に回す

### 5.4 測り方と採否（結果の前に固定する）

**(A) v3 の fold 0（手元、主）**
- 前提: 項目 7（t_9534282a）の `scorer` 段（`score,prior,frag` の後にスコアラーの点の z を 1:1 で混ぜる）が main に入っていること。その段のモデルの sha256 の許可に、scorer-v2 の fold 0 を 1 つ足す（別の PR）
- 比べるもの: `--stages score,prior,frag,scorer` で、スコアラーを **今の fold 0**（`models/fold0/final_model.pt`、sha256 `333fff62…`）にしたもの（対照）と、**scorer-v2 の fold 0**（新）にしたもの。違いはモデルのファイルだけ
- 正解が fold 0 か（数えた。`scripts/research/scorer_fold_counts.py`、出力 `docs/research/retrieval-contrastive-loss/fold_counts_fold0.json`。kit の鍵〈立体を外し、互変異性体を正準化した InChIKey14、rdkit 2026.03.3〉で `key_folds.parquet` を引いた）
  - v3_c1: 200 / 200 が fold 0
  - v3_c2: 200 / 200 が fold 0
  - v3_c2n: 195 / 195 が fold 0
  - enveda_v1: 200 / 200 が fold 0
  - 外す分子は 0。4 集合とも入れる。scorer-v2 の fold 0 も同じ `key_folds` の規則で fold 0 を学習・内部検証・refit から外すので、同じ数え方が使える（学習の後に `fold_audit.json` で確かめる）
- 答えの出どころ × 参照の有無の組と集合
  - プールにある × 他の機器の参照あり: v3_c1
  - プールにある × 参照なし: v3_c2n、enveda_v1（enveda の型）
  - プールに無い（PubChem 層だけ）× 参照なし: v3_c2。スコアラーの段はプールの候補の並べ替えなので、差は 0 のはず（0 でなければ配線の誤りとして止める）
  - プールに無い × 参照あり: 組として存在しない（参照のある構造は train にあり、プールは train の構造を含む）
- 採否: 分子ごとの rr の差（新 − 対照）の 95% 区間（分子ブートストラップ 2,000 回、seed 0、百分位）の下限が **4 集合すべてで ≥ −0.02**、かつ **v3_c1・v3_c2n・enveda_v1 の 1 つ以上で下限 > 0**。v3_c2 だけの勝ちは数えない。集合が 1 つでも欠けたら判定しない
- 見分けられる最小の差（L4）: 測る前に `scripts/cv/net_mde.py` で集合ごとに出し直して Issue に書く。参考に、`docs/research/adoption-power.md` の sd(Δrr) の中央値（0.163・0.162・0.214、t10 版の集合での別の変種の値）を n = 200・200・195 に当てると、MDE ≈ 2.8·sd/√n は v3_c1 0.032、enveda_v1 0.032、v3_c2n 0.043（幅 0.017〜0.054）。期待の大きさ（+0.01〜0.02 程度）より大きいので、「区間が広い（決められない）」になりやすい
- 区間が広いとき: 決めない。fold 0 の正解だけでできた拡大版（#195 A3a の `*_t10` 系、まだ fold 0 の数え上げをしていない）で、数え上げてから 1 回だけ測り直す。それでも広ければ「不採」と同じ扱い（最終の構成に入れない）
- v3 は縮小版（score+prior は LB 0.282 相当、#37）で、ここでの勝ちは LB に移らなかった前例がある（#34、#42）。この値は「scorer-v2 が今の fold 0 より漏れなしで良いか」の証拠で、提出の採否そのものではない

**(B) 照会 fold CV（#333 の道具、従）**
- (A) が「採」のときだけ回す。scorer-v2 の fold 0〜4 を学習し、TC の照会（`simulate_v1ctx.py` の rows）の候補ごとに、**照会の構造の fold のモデル**で点を付けた族（段 2 の npz の形）を作る。fold k の照会は fold k のモデル（fold k を見ていない）だけで採点する（#344 の「1 つの規則で全部の候補を採点する」を照会の fold に当てる）
- 比べるもの: 同じ rows・同じ fold で、族を今の fold 0〜4 のスコアラーにしたもの（対照）と scorer-v2 にしたもの。規則は `docs/research/fpnet-v2-required-sets.json` の型・組の一覧で、(A) と同じ「下限 ≥ −0.02、かつ 1 つ以上で下限 > 0」
- 前提: 版 1a の段 1 の rows（Kaggle T4、#339）が揃っていること。揃わなければ (B) は回さず、(A) だけで記録する

**(C) L13 の点検（学習と本番で意味が変わらないか）**
- 気になる点: 新しい版では、学習の分子が「質量の近い他の照会の負例」として出る回数が 16/128 → 111/128 程度に増える。v3 の正解は fold 0 で、スコアラーの学習に一度も出ない（正例にも負例にもならない）。一方、隠れテストのクラス 1 の正解は train にあり、正例としても負例としても学習に出る。もし新しい版が「学習で負例によく出た指紋は低くする」ことを覚えると、v3 では正解が得をし（偽物の多くは学習の分子）、本番のクラス 1 では正解が損をする。v3 ではこの向きの誤りが見えない
- 点検 1（ラベルを使わない、先に行う）: v3 の 4 集合の候補を「fold 0 のスコアラーの学習の分子か、そうでないか」に分け、対照と新でスコアラーの点の z の平均と分布がどう動くかを集合ごとに出す。学習の分子の側だけが大きく下がるなら、正解を見る前に止めて原因を調べる（止める目安は点検 1 を実装するときに、値を見る前に Issue に書く）
- 点検 2（正解が学習に出ている集合）: `rk_f1_c1`（125 分子、正解はすべて scorer の fold 1。`fold_counts_fold0.json`）を同じパイプラインで、fold 0 の対照と新の両方で採点する。どちらのモデルも正解を学習しているので値の水準は意味が無いが、差（新 − 対照）の下限が **≥ −0.02** であることを採用の条件に加える（正解が学習に出ている型で下げないこと）。`run.py --holdout rk_f1_c1` がこの段で動くかは**未確認**
- 結果を見てから τ・候補の数・pool の作り方を選び直さない

### 5.5 使い道（結果の前に固定）

- 「採」: fold 1〜4 と full を同じ設定で学習し、(B) を回す。TTP への差し替え（#337 の経路）は、今の自前 full の差し替えの結果が出た後に、別の事前登録（帯つきの診断の提出 1 回）で行う
- 「不採」: 記録して終わる。τ・数・pool を変えた版は作らない（ハイパラ調整になる）。次の版を作るなら、点検 1・2 と誤り分析で分かった原因に対する構造の変更として、別に事前登録する
- 「区間が広い」: §5.4 (A) のとおり 1 回だけ測り直す

## 6. 分からないこと・限界

- 論文の差（BCE → 対照で HR@1 +10 点）は MassSpecGym で選んだハイパラ、MCES の分け方、PubChem の 256 候補の上の値で、この競技の候補（v2-pool の窓、PubChem 層）・fold・指標（MRR@25）で同じ大きさになる根拠は無い
- kit はすでに hard negative 16 個と補助の BCE を持つので、B 表 5 の「hard negative 0 個からの差」より伸びは小さいはず。伸びるかどうか自体も分からない
- 新しい版の 1 step の時間とメモリは測っていない（§5.3 の試走で測る）
- A 表 9 は「同組成式の候補で学習すると同質量の検索で下がる」と言っている。kit の `hard_pools` は同組成式を先に入れるので、その影響があるかもしれない。pool の作り方を変えるのは 2 点目の変更になるので、この版では変えない
- 同じく A 表 9 では、モデルで掘った「難しい」負例より、同質量の無作為の候補の方が良かった。kit の pool は「同組成式 → 質量の近い順」の決まった 128 個で、掘ったものでも無作為でもない。どちらに近い振る舞いをするかは分からない
- JESTR のコードは開いていない
- 2602.16507 の Enveda の生成スクリプトの既定（τ 0.5、バッチ 32）が表 1 の設定と同じかは確かめていない（App. F は「MassSpecGym の値をそのまま」と書いている）
