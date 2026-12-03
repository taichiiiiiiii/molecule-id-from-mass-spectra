# FPNet と下流 LightGBM ランカーの学習方法の調査と、工夫入り版 2 の案

結論を先に書く。

- **今の自前 FPNet（#82 の作り直し）は、公開の学習方法と同じで、工夫は入っていない。** #82 はキット（`dmitriigluzdov/casmi26-fold-safe-fpnet`）の `train_fpnet.py` を中身を変えずに `--holdout '' --max_steps 82855` で回したもの。TC の `06_train_fpnet.py`（full1・A・B を作ったスクリプト）でもない。モデルの構造・データ・拡張・損失はどの版も同じ `casmi/fpnet.py`・`casmi/traindata.py` から来る。
- 公開の版どうしの違いは学習ループの細部だけ（EMA の有無、weight decay、merge_p、順位の損失の温度、ステップ数、重みの選び方）。§1 の表。
- 手元の fold-safe の logits で測ると、(a) **NP の分子で指紋の予測が悪い**（分子ごとの AUC 0.806 対 0.845、MACCS 0.653 対 0.745、原子対 0.695 対 0.787）、(b) **RDKit パス指紋の 2,048 ビット（出力の 20%）は AUC 0.59 でほぼ当たらない**、(c) **確率が大きく出すぎる**（平均の予測確率 0.25〜0.30 に対し、実際に立つ割合 0.09〜0.10）。§3。
- 版 2 の案（§5）: **NP の分子を半分にする抽出 ＋ BCE を focal（γ=2）に置き換え ＋ TC の EMA 0.999**。ランカーの照会分子を学習から外した 1 本を学習する（13.5 h 前後、T4）。ランカーは同じ設定で学び直し、FPNet の点にクエリ内の相対特徴を足す。値はどれも論文か既存スクリプトの既定値で固定し、1 回で判定する。

## 1. 各 FPNet の学習方法（コードを読んで確かめた）

共通部分（`casmi/fpnet.py`・`casmi/traindata.py`。v3-models の code、TC、キットの `--code` は同じもの。`MODEL_INPUTS.json` の `fpnet_code_sha256` 0ea6e372…）:

| 項目 | 中身 |
|---|---|
| 入力のピーク | m/z ≤ 前駆体 + 2、最大強度の 1e-3 未満を捨て、強度の上位 160 本を m/z 順に並べる。強度は √(I/Imax)。ピークのトークン = [m/z の正弦波埋め込み, 中性損失（前駆体 − m/z）の正弦波埋め込み, Linear(√I, I)] → Linear(3d→d)。ビン化はしない |
| 大域トークン | 前駆体 m/z の正弦波埋め込み、CE の正弦波埋め込み（d/4）、ce_known、n_merged/4、極性 ±1、log1p(前駆体)/10 → Linear、＋付加イオンの埋め込み（`chem.ADDUCT_LIST`）。**装置は入力に無い**（cubres legacy-v2 の `fpmodel.py` には装置の埋め込みがあるが、Engine 1 の FPNet には無い） |
| 構造 | Transformer d 512・8 層・8 head・dropout 0.1、pre-LN。出力 = [大域トークン, ピークの平均] → MLP 2048 → 10,226 ロジット。補助の頭で元素数 10 種（log1p）を回帰。**49.7 M パラメータ**（ローカルで数えた） |
| 指紋の目標 | 生の 16,551 ビット（ECFP4 4096・ECFP6 4096・FCFP4 2048・RDKit path≤6 2048・atom pair 2048・torsion 2048・MACCS 167）から、頻度 0.005〜0.995 のビットを 20 万構造の標本で選んだ 10,226 ビット（`04_make_split.py` `select_bits(lo=0.005, hi=0.995)`）。内訳 ECFP4 1,464・ECFP6 3,278・FCFP4 792・RDK 2,048・AP 1,678・TT 827・MACCS 139（`fp_bits.npy` と `chem.FP_BLOCKS` から数えた）。Engine 2 の 6,930 ビット（#84）とは別物 |
| 損失 | ① 候補の窓での順位の損失: 正解 + 負例 K=63 の指紋 f と予測ロジット z の内積 f·z（ビットが独立なときの対数尤度の差）の softmax 交差エントロピー、② 正解の指紋への BCE（ビットの重み・pos_weight 無し）、③ 元素数の回帰 |
| 負例 | 候補プール（710,701 構造 = train 構造 + COCONUT）で正解の質量 ±10 ppm の窓から一様に 63 個。窓が 1 個以下なら無作為の構造、窓が 8 未満なら半分を無作為に置き換える |
| データ | competition の `train.parquet` だけ（spec-cache。外部ライブラリは無い）。構造単位の holdout（np = enveda-np-examples 全部、nplib 3,000、syn 1,500、plusk 600、twin） |
| 抜き出し | バッチの半分はスペクトル一様、半分は（構造, 極性）の組から一様に |
| 拡張 | 同じ分子の 2〜4 本を合わせる（確率 merge_p）、ピークの dropout（割合 U(0, 0.3)）、強度に lognormal(σ 0.3)、m/z に 4 ppm の揺らぎ、CE を 10% で「不明」にする |
| 下流 | 窓の候補を f·z で並べる（Engine 1 の FP バンク）。v4b の LightGBM は A・B・D の f·z ほかを model_views の特徴として読む。fold-safe の 5 本は z 化した点の平均を足す使い方が README にある |

版ごとの違い（下線の値以外は共通部分のとおり）:

| | fpnet_full1 | FPNet A / B | fold-safe 5 本 | 自前の作り直し（#82） |
|---|---|---|---|---|
| スクリプト | TC `06_train_fpnet.py`（コマンドは再構成） | TC `06_train_fpnet.py` | キット `train_fpnet.py`（`train_fivefold.py` 経由） | キット `train_fpnet.py` を**変えずに** |
| 学習から外したもの | 無し（2,539,608 スペクトル） | np, nplib, syn, plusk, twin（2,409,534） | fold k ＋ panel の 265 構造 | 無し（`--holdout ''`） |
| ステップ × バッチ | 40,000 × 256 | 40,000 × 256 | 82,855 × 256（`--hours 5` の時間切れの値） | 82,855 × 256 |
| AdamW | lr 3e-4、**wd 0.05（全パラメータ）** | 同左 | lr 3e-4、**wd 0.01（2 次元以上だけ）** | 同左 |
| 学習率 | warmup 2,000 → cosine で 2% まで | 同左 | 同左（進み = max(ステップ, 時間)） | 同左（ステップで決まる） |
| 精度 | bf16 autocast（RTX 5090） | 同左 | fp16 + GradScaler / bf16 | fp16 + GradScaler（T4） |
| EMA | **0.999、保存は EMA** | 同左 | **無し**、最後の重み | 無し |
| merge_p | **0.5** | 0.5 | **0.3** | 0.3 |
| 順位の損失の点 | **(f·z − 平均)/√10226**（温度 ≈ 1/101 の柔らかい softmax） | 同左 | **f·z そのもの**（温度 1） | 同左 |
| 損失の重み | BCE 1 ＋ 順位 1 ＋ 元素 **MSE** 0.1 | 同左 | 順位 1 ＋ BCE 1 ＋ 元素 **smooth L1** 0.1 | 同左 |
| 重みの選び方 | 最後の 1 回の VAL（学習に入った分子） | 2,000 ステップごと、0.5 np + 0.5 np-merged が最良の EMA（A: step 38,000、B: 40,000） | 最後 | 最後 |
| seed | 未記録 | A 7、B 未記録 | 0〜4 | 0 |
| 工夫 | — | — | holdout を変えただけ | **無し** |

読み方: 「工夫」と呼べる差は無い。キットと TC の差（EMA・温度・wd・merge_p）は学習ループの書き直しで生じたもので、どちらが良いかを比べた記録は無い。

## 2. 公開されている改善策（FPNet の学習）

出典の欄: 開 = 本文を開いて数値を確かめた、要 = 要旨だけ、未 = 確かめていない。「構造」= 学習のしかたや目的を変えるもの（許される）、「調整」= 既存の値を点を見て選ぶもの（許されない）。

| 手法 | 仕組み | 報告された効果 | 出典 | ここへの当てはめ | 種類 |
|---|---|---|---|---|---|
| focal loss（ビット単位） | 当たりやすいビットの重みを (1−p)^γ で下げる | Enveda-180・Transformer: HR@1 53.01 → 57.30（BCE → FL）、Tanimoto 32.49 → 31.93。MassSpecGym: 15.47 → 17.03 | 開: De Waele ら arXiv:2602.16507 表 1（γ は検証で選んだ値） | BCE の項を置き換えるだけ。順位の項はそのまま。γ は Lin らの既定値 2 に固定 | 構造 |
| 候補の窓での contrastive（listwise） | 正解と同じ質量の候補を負例にした softmax | Enveda-180・Transformer: HR@1 53.01 → 63.11（Fp-Cos）。窓の負例は in-batch 負例より大きく良い（MSAlign、2611.28096 の §1 に引用） | 開: 2602.16507 表 1、2611.28096 | **既に入っている**（K=63、±10 ppm）。TC とキットで温度が 101 倍違う点だけが未検証 | — |
| 指紋の正確さと検索はトレードオフ | ビット単位の損失は Tanimoto に、listwise は HR@1 に効く。並べるときは cosine の方が良い | Fp-Cos の Tanimoto 4.64（HR@1 は最良） | 開: 2602.16507 | 下流の LightGBM が sigmoid の確率から作る特徴は、順位の損失で確率がずれる影響を受ける（§3 の (c)） | — |
| 合成指紋（count の Morgan・AP・path・MACCS を L2 正規化して連結） | 目標を数え上げの指紋にする | 合成指紋は 2 値の Morgan より良い（S7.3）。3 seed の Stage 1 で R@1 21.01% | 開: arXiv:2611.28096 §2.2 | 目標の作り直し・プールの指紋の作り直しが要る（重い）。count の目標は BCE ではなく回帰になる | 構造（重い） |
| seed / fold の平均 | ロジットの平均 | 3 seed の平均で SCCF 20.81 ± 0.34%（val）→ 21.01%（test）、MSAlign 23.88 → 24.64 | 開: 2611.28096 表 | fold-safe の 5 本がある。新しく学習するなら本数に比例して時間がかかる | 構造 |
| DreaMS の事前学習から微調整 | SSL の重みから fingerprint 頭を学習 | MIST と同程度（DreaMS 論文 図 e）。De Waele らは「scratch の Transformer に比べ一貫した改善は無い」（表 5） | 開: DreaMS（PMC13090125）、2602.16507 | fe_D として既にある。微調整の追加は、規則の確認（NIST）と時間の点で版 2 に入れない | 構造 |
| MIST（部分式の付いたピーク、式の transformer） | ピークに部分式を割り当て、それを入力にする | MassSpecGym の質量の候補で HR@1 14.64%（DeepSets+Fourier 5.24 より上。ただし正解の式を使った値、2602.16507 の注） | 開: MassSpecGym arXiv:2410.23326 表。MIST 本体は要（Nature MI、本文は有料） | 入力の作り直しと式の推定が要る。15 h には入らない | 構造（重い） |
| CSI:FingerID（断片木のカーネル + MKL） | 断片木のカーネルを組み合わせた SVM | 次点より正解が 150% 多い。深いカーネル学習でさらに改善 | 要: PNAS 2015。開: Bioinformatics 38 i342（数値は抜き出していない） | SIRIUS の断片木が要る。オフラインの T4 には重い | — |
| EMA | 重みの指数移動平均で推論 | 公開の比較は見つけていない | 未 | TC の 06 にある（0.999）。キットと #82 には無い | 構造（既存の値） |
| ラベル平滑化 | 0/1 の目標を ε だけ寄せる | 指紋予測での数値は見つけていない | 未 | 確率のずれ（§3 (c)）を悪くする方向なので入れない | — |
| 合成スペクトルで事前学習 | CFM-ID などで作ったスペクトルで先に学習 | 指紋予測での数値は見つけていない | 未 | 合成スペクトルを作る計算が重い。外部データの規則も要確認 | — |
| test-time augmentation | 推論時にピークを揺らして平均 | 数値は見つけていない | 未 | 推論の時間が倍になる。merge で同じ分子の複数スペクトルを合わせる処理は既にある | 構造 |

## 3. 手元のデータで FPNet が外す所（fold-safe の logits）

`scripts/research/fpnet_bit_quality.py`。入力は `outputs/holdout_eval/<set>_fold<k>/pc_logits.npz`（各分子は自分の fold を学習に入れていない fold-safe モデル k の出力）、正解は `outputs/holdouts/<set>/truth.csv`。正解の指紋は公開コードの `chem.raw_fingerprint` で作り、`fp_bits.npy` で選んだ。NP = 正解の key が pool の src 2/3（COCONUT）にあるもの。1,600 分子（NP 199、非 NP 1,401。NP はほぼ np_v2 だけなので、「NP」と「np_v2 の集合」は分けられない）。

分子ごとの AUC（正解で立つビットのロジットが、立たないビットより上に来る割合）の平均:

| ブロック（ビット数） | 非 NP | NP | 差 |
|---|---|---|---|
| 全体（10,226） | 0.845 | 0.806 | −0.039 |
| ECFP4（1,464） | 0.840 | 0.817 | −0.022 |
| ECFP6（3,278） | 0.775 | 0.742 | −0.033 |
| FCFP4（792） | 0.848 | 0.797 | −0.052 |
| RDKit path（2,048） | 0.590 | 0.558 | −0.032 |
| atom pair（1,678） | 0.787 | 0.695 | −0.092 |
| torsion（827） | 0.765 | 0.723 | −0.041 |
| MACCS（139） | 0.745 | 0.653 | −0.092 |

ほかの値:
- 確率のずれ: 平均の予測確率は非 NP 0.253・NP 0.301。実際に立つビットの割合は 0.093・0.100。p>0.5 で 2 値にした Tanimoto は 0.238・0.205、正解のビットの再現率は 0.556・0.547。順位の損失が f·z の差だけを見るので、ロジットの水準が決まっていない（キットの `bias_init` は既定で 0）。f·z で並べる分には影響しないが、確率から作る特徴（Tanimoto・cosine）は影響を受ける
- 集合ごとの AUC: v3_c1 0.848、enveda_v1 0.840、rk_f1〜f4（c1/c2）0.84 台、np_v2 0.806。fold の間の差は小さい
- 正解で立つビットの数（四分位）で AUC は 0.834〜0.845 で、大きさの影響は小さい

読み方:
1. **伸びしろは NP 側にある**。隠れテストは NP なので、差が一番大きい AP・MACCS（大域の組成・官能基）と FCFP4 の改善が効くはず。NP は学習データに少ない（train は enveda-180 の合成品が多い）
2. **RDKit path の 2,048 ビットは AUC 0.59**。f·z の点では 2,048 項の雑音として足される。目標から外すのは構造の変更だが、プールの指紋を作り直す必要があるので、版 2 には入れず別に測る
3. 確率のずれは、ランカーの特徴を作るときに直せる（§4 のクエリ内の相対化）

## 4. 下流の LightGBM ランカーの学習（v4b と改善策）

v4b のランカー（TC README §2.3、`fe_v4/train_v4_ranker.py` を読んだ）:
- 照会: np・nplib・syn・plusk の 5,350 構造から 15,701 照会を模擬（c1 = その照会のライブラリのスペクトルを隠す、c2 = その構造の全スペクトルを隠す、c3 = 正解をプールから外す）。正解が候補にある 11,086 組、1,204,705 行、160 特徴
- **FPNet の特徴は fold の外**: エンジンのバンクも model_views も FPNet A（np・nplib・syn・plusk・twin を学習から外した）なので、照会の構造は A にとって未見。推論の full1 も隠れテストには未見なので、学習と推論で特徴の意味が揃う
- `objective lambdarank`、`label_gain [0,1]`（正解だけ 1）、`lambdarank_truncation_level 30`、num_leaves 63、min_data_in_leaf 40、feature_fraction 0.7、bagging 0.8、λ2 1、lr 0.03、500 本、seed 0〜3 の 4 本の平均。早期停止は無し（本数を固定。CV は `evalfe.py` での採否の判断だけ）

| 手法 | 中身 | 効果の数値 | 出典 | ここでの扱い |
|---|---|---|---|---|
| 上流の特徴を OOF で作る | 上流のモデルが学習で見た分子をランカーの学習に使わない | fold-safe README: 見た分子の 1 位率 97% 対 未見 68%。見た分子で作った特徴は推論の特徴と分布が違う | 開（データセットの README） | **必須**。v4b は守っている。自前 FPNet でも、照会の構造を FPNet の学習から外す |
| 学習と推論で意味が変わる特徴を避ける（教訓 L13） | 「学習データに載っているか」の類の特徴は、推論では値の意味が変わる | — | オーナーの教訓 | 版 2 で足す特徴は、FPNet の点を候補の中で変換したものだけにする |
| クエリ内の相対化 | 点のクエリ内の順位、z 値、1 位との差 | 2611.28096 の Stage 2 は「候補に対する相対の被覆」を使い、点だけの木より +2.52 pt は質量の特徴の分（相対化そのものの数値ではない） | 開 | 自前 FPNet の f·z と cosine を、順位・z・1 位との差に変える。ロジットの水準のずれ（§3）にも効かない形 |
| rank_xendcg | listwise の交差エントロピー。NDCG の凸上界 | LightGBM の文書「lambdarank より速く同程度」。MovieLens の比較では k=10 で lambdarank が上 | 開: LightGBM Parameters.rst、arXiv:1911.09798（要旨）、zenn の比較 | 目的関数を替えるのは点を見て選ぶことになるので、版 2 では替えない（lambdarank のまま） |
| 段階のあるラベル | 正解に近い構造に 1、正解に 2 など | MRR は正解の 1 本だけを数えるので、効果は不明 | 未 | 入れない |
| 難しい負例 | 照会の候補 = 窓の全部（上位 60 程度に切る） | — | v4b の設定 | そのまま |
| seed の平均 | 4 seed のブースターの平均 | — | v4b の設定 | そのまま |
| 早期停止 | 検証の組で本数を決める | — | — | 本数を決めるのは調整に当たる。500 本のまま |

## 5. 版 2 の案（1 案、値は固定、1 回で判定）

**FPNet（自前、キットの `train_fpnet.py` から派生、変更点は 3 つ）**
1. **NP を半分にする抽出**: バッチの半分を「正解の key が COCONUT にある構造」の（構造, 極性）組から一様に選び、残り半分は今の抽出のまま。割合は 1/2 で固定（v3 の `sample_ids` の半分ずつの形に合わせた。点では選ばない）。理由: §3 で NP の AUC が −0.039、AP・MACCS で −0.09
2. **BCE の項を focal loss γ=2 に置き換える**（Lin ら 2017 の既定値。De Waele らの Enveda-180 で HR@1 +4.3 pt。順位の項と元素の項はそのまま）
3. **EMA 0.999 で推論の重みを作る**（TC `06_train_fpnet.py` の値。保存は最後の EMA。最良の点で選ぶことはしない）

そのほかはキットの既定（82,855 ステップ、bs 256、lr 3e-4、merge_p 0.3、K 63、seed 0）。学習から外す構造 = ランカーの照会に使う構造（np・nplib・syn・plusk ＋ twin、TC の split）。これで 1 本を学習し、ランカーの特徴（OOF）と推論の両方に使う。時間は #82 と同じ程度（T4 で 13.5 h。focal と EMA の分は小さい見込みで、試走で測る）。

**LightGBM（v4b の設定のまま学び直す）**
- 照会・候補・特徴は v4b と同じ作り方。FPNet の特徴を版 2 の FPNet から作り直し、FPNet の点（f·z と sigmoid の cosine）にクエリ内の順位・z 値・1 位との差を足す
- lambdarank・`label_gain [0,1]`・truncation 30・500 本・lr 0.03・seed 0〜3。早期停止・目的関数の変更・特徴の取捨は無し

**判定（事前に固定する）**
- 対照: 今の組（自前の作り直し FPNet ＋ v4b の LightGBM を同じ照会で学び直したもの）。違いは FPNet の 3 点と相対特徴だけ
- 指標: fold-safe の dev（rk_f1〜f4 の c1/c2、np_v2）の MRR@25 と、学習中の窓の MRR（np・hold）。NP（np_v2）を主、合成品（v3/rk）を副とし、副が下がらないことを条件にする
- 1 回だけ。下がったら、値を変えて再挑戦はしない（3 点のどれが効いたかは分けない。分けたいときは別の Issue）

**危険**
- NP を半分にすると合成品の点が下がりうる（判定の副の条件で見る）
- focal は確率をさらにずらす。f·z の並びと相対特徴は影響を受けないが、確率の Tanimoto を使う既存の特徴は値が変わる
- 照会の構造を外すと学習のスペクトルが 2,539,608 から 2,409,534 に減る（A と同じ）
- 13.5 h は 1 セッションの上限に近い。#82 の resume 対応（`fpnet_resume.py`）を使う

## 6. 次に別に測るもの（版 2 には入れない）
- RDKit path のビットを目標から外す（§3 の 2）。プールの指紋の作り直しが要る
- 順位の損失の温度（TC 1/101 とキット 1）。2 つの公開スクリプトの差で、どちらが良いかの記録が無い
- fold-safe の 5 本の平均を推論に足す（README の使い方）

## 出典
- TC: `ahmedberatozer/casmi26-training-code`（README §2.1・§2.3・§3、`scripts/06_train_fpnet.py`、`scripts/04_make_split.py`、`casmi/structs.py`）
- キット: `dmitriigluzdov/casmi26-fold-safe-fpnet`（README、`train_fpnet.py` = `scripts/train/fpnet_kit/train_fpnet_orig.py`、`MODEL_INPUTS.json`）
- コード: `data/casmi26-fpnet-code/casmi/{fpnet,traindata,chem}.py`、`fe_v4/train_v4_ranker.py`
- De Waele ら, On objective mismatch in molecular retrieval from tandem mass spectrometry, arXiv:2602.16507v2（表 1、表 5 の本文）
- Auditing two-stage MS/MS molecular retrieval on MassSpecGym v1.5, arXiv:2611.28096（§2.2、表）
- Bushuiev ら, MassSpecGym, arXiv:2410.23326（表）／ DreaMS, Nat Biotechnol 2025（PMC13090125）
- Goldman ら, MIST, Nat Mach Intell 2023（要旨だけ）／ Dührkop ら, CSI:FingerID, PNAS 2015（要旨）／ Bioinformatics 38 i342（深いカーネル学習）
- LightGBM Parameters.rst（rank_xendcg・lambdarank）／ Bruch, arXiv:1911.09798（要旨）
- 測定: `scripts/research/fpnet_bit_quality.py`（出力は gitignore の outputs の下）
