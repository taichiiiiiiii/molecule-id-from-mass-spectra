# 過去の解法（CASMI 2016・2017・2022、MassSpecGym の検索）を同じ式の異性体の観点で読む

Issue #437（親 #3、#195 の C3 の一部）。計画 `plan_2026-12-08_noon.md` 項目 3（カード t_81a12d52）。取得は 2026-12-08 11:3x〜11:5x JST。

**読むだけの調査。** 学習・判定・提出・Kaggle への push・GPU は 0。新しい族の実装・判定はしない（`origin/feat/413-cons:docs/research/cons-prereg.md` §7）。**この記録では何も決めない。**

印の意味:
- **確認**: 今回、原文（論文・結果のページ・CSV）を開いて読んだ
- **主張**: 原文の著者・主催者の数で、こちらでは再現していない（数はすべてこれ）
- **既読**: 前の docs で読んだ記録があり、今回はその記録を引く
- **未確認**: 開いていない、または開けなかった

## 0. なぜ調べるか

- #399 の 164 照会のうち、段 3 ランカーの 1 位が正解と同じ分子式の異性体だった照会は **156**（`isomer-evidence.md` §1.3、#399 issuecomment-7460525915）。いまの負け方の大半は c2（同じ式の異性体の並べ）
- 過去の大会・ベンチマークの上位が、同じ式の候補どうしを**何の入力で**分けたかを並べ、この競技で使える物と、すでに入っている物を分ける

## 1. 範囲（先に固定した出典の一覧）

調べる前に次の 5 つに固定した。各出典は台帳 `papers-index.md` と DOI・題名・arXiv 番号の 3 つの鍵で `git grep -i`（origin/main 362a5c9 の docs 全体）して照らした。

| # | 出典 | 種類 | 台帳（3 つの鍵の照合） | 今回 |
|---|---|---|---|---|
| R1 | Schymanski ほか「Critical Assessment of Small Molecule Identification 2016: automated methods」J Cheminform 9:22（2017）、DOI 10.1186/s13321-017-0207-1、PMC5368104 | 主催者のまとめの論文 | DOI・PMC・題名とも 0 件 → **この PR で台帳 133 に足した** | **確認**（PMC の全文。Background・Methods・Results・Discussion の clustering の節の前半まで。「Machine learning approaches and training data」「Metadata and consensus identification」の節と補足は読んでいない） |
| R2 | CASMI 2017 の結果のページ http://casmi-contest.org/2017/results.shtml （主催 Schymanski・Neumann）と、優勝チームの所属の記事 https://bio.informatik.uni-jena.de/2017/11/casmi-2017-results-are-out | 主催者の結果の表（まとめの論文は検索で見つけていない） | URL で 0 件（論文ではないので台帳の対象外） | **確認**（4 部門の表と、Jena の記事の全文。各チームの abstract は開いていない） |
| R3 | CASMI 2022 の結果のページ https://fiehnlab.ucdavis.edu/resources/revisiting-casmi/results （Fiehn 研） | 主催者の結果の表 | 既読（`np-domain-shift.md` S6。論文ではないので台帳の対象外） | **確認**（4 部門の表〈priority・bonus で 8 表〉を開き直した。参加者の方法の抜粋〈Google Drive〉は開いていない） |
| R4 | MassSpecGym（arXiv:2410.23326）と公開の順位表 https://github.com/pluskal-lab/MassSpecGym/tree/main/results （README の「MassSpecGym leaderboard」節が案内する表。最後の更新 commit da10deaa、2025-10-27） | ベンチマークの論文と公開の順位表 | 2410.23326 は既読（台帳 34「全文・参照」） | **確認**（`results/retrieval_bonus.csv` sha256 4767d3c4…fa4a と `retrieval.csv` e3ed1bb0…6fc28 を開いた。論文は台帳の記録を引く） |
| R5 | MassSpecGym in the Wild（arXiv:2606.19624v2）の表 3「Updated Retrieval Performance Leaderboard … w/ Bonus (i.e., Chemical Formula Known)」 | 順位表を更新した論文 | 既読（台帳 40「全文・採」、`gems-isomer-search.md` 84〜86 行にも表 3 の一部） | **確認**（arXiv の HTML v2〈sha256 c6de5faf…9578〉から表 3 の全行を取り出した） |

範囲の外（今回は見ない）: CASMI 2012〜2014（2016 の論文の序論に回の名前だけ）、ディスカッションでの上位チームの手がかり（#195 C3 の残り。§5）、MassSpecGym の de novo・spectrum simulation の部門。

### 1.1 開けなかった・開いていないもの（未確認）
- CASMI 2017・2022 のまとめの論文: 今回の検索（web_search 5 本の問い）では見つけていない。`np-domain-shift.md` S6 も CASMI 2022 の査読つきの論文を「検索では見つけられなかった」と書いている
- R5 の表 3 の「MVP」（Chen & Hassoun 2026、Analytical Chemistry、R5 の文献 [44]）: 本文を開いていない。DOI も取っていない
- R5 の表 3 の「MIST 4M-aug」の補助データの印（✓a）の脚注の中身

## 2. 解法ごとの「同じ式の異性体を分けた入力」と、この競技での可否

各行: 解法（出典）｜成績（主張）｜同じ式の候補を分ける入力｜この競技での可否（開いて確かめた物だけ。他は未確認）

### 2.1 CASMI 2016（R1、208 課題、候補は ChemSpider の ±5 ppm の質量の窓。カテゴリ 2 = 断片化だけ、カテゴリ 3 = 何でも使える）
- **CSI:IOKR（Team Brouard、カテゴリ 2 の優勝）**｜gold 86/208（本文。後からの提出も並べた表 3 では 73）、Top 1 62｜予測した分子指紋と候補の指紋の一致（SIRIUS の断片化の木とスペクトルのカーネルを MKL でまとめ、IOKR で学ぶ）。学習は CASMI の学習スペクトル＋GNPS・MassBank｜方法は文章。SIRIUS は使用不可（台帳 71 の理由）。こちらの FPNet（`fz`・`fp_*` の列）が同じ種類の入力
- **CSI:FingerID（Team Dührkop、2 位）**｜Top 1 70（正イオンだけ提出）｜予測した指紋（Platt の確率）と候補の指紋。学習 7,352 スペクトル（GNPS・MassBank）｜同上。**学習の重なりの注意**: CASMI の課題の化合物を学習から除いた「leave out」版は Top 1 70 → 36（表 3）。著者は課題中に「1 位の候補が学習の化合物と一致した課題が 67」を見ていた
- **MS-FINDER（Team Vaniya、3 位）**｜gold 70、Top 1 46、負イオンで Top 1 14（個別の方法で最多）｜水素の転位の規則・結合の解離エネルギー・断片のつながりの罰点（規則の方法、学習なし）｜規則の方法を自前で書く形なら使える。こちらの frag 段（MetFrag-lite）・fragnn が近い種類
- **CFM-ID（Team Allen）**｜Top 10 123（大会の提出の中で最多。後からの CSI:IOKR_AR は 131）｜確率モデルで予測したスペクトルと実測の一致（Jaccard・DotProduct）｜既読: CFM-ID の既定の重みの出所は未確認（台帳 89）
- **MAGMa+（Team Verdegem）**｜Top 1 24｜部分構造の断片の割り当て（化合物クラスで 2 組のパラメータを切り替える）｜既読: 台帳 105「参照」
- **Combined MS/MS（主催者の後からの提出、6 つの断片化の方法を等しい重みで）**｜Top 1 82（個別の最良 CSI:IOKR_AR 78 より上）｜複数の予測の合議｜こちらの族 cons（#413）は不採（`experiment-ledger.md`）
- **カテゴリ 3（メタデータ）**: MS-FINDER+MD（Team Kind、優勝）gold 159・Top 1 146、MetFrag+CFM+RT+Refs（主催者、後から）Top 1 163｜**参照の数**（ChemSpider の参照数）・データベースに載っているか（HMDB・ChEBI・FooDB・DrugBank・植物由来の DB に 1 つ載るごとに +10、Team Allen の DB_SCORE）・保持時間の予測｜表 5: 参照の数だけで Top 1 **143**、Combined MS/MS だけで 82、保持時間だけで 1、ChemSpider の ID の小ささだけで 113。著者は「この種のメタデータは真の未知物では効き目が大きく減りうる」と書く。保持時間は、この競技の入力に無い（`isomer-evidence.md` §2.1 の 3DMolMS の補足: `test.parquet` に保持時間の列は無い）

### 2.2 CASMI 2017（R2、243 課題）
- **kai_iso（SIRIUS/CSI:FingerID、カテゴリ 2 の優勝）**｜Top 1 77/243、Top 10 147｜予測した指紋（R2 の Jena の記事: 「kai」が SIRIUS/CSI:FingerID で 1・2・4 部門に勝った）｜方法の詳細（abstract）は未確認
- **カテゴリ 4（候補の並べ）**: kai_iso Top 1 66/198、IOKRtransferAvgScore 36、metfrag 7｜同上｜Jena の記事（主張）: 同位体の形のデータが無く、SIRIUS が正しい分子式を 1 位にできない例が多かった。**これは分子式の誤りで、同じ式の異性体の話ではない**
- **tkind1（カテゴリ 3 の 1 位）**｜Top 1 91/238｜方法は abstract を開いていないので**未確認**

### 2.3 CASMI 2022（R3、生の LC-MS/MS、公開ライブラリに無い化合物）
- 2D 構造の正解率（priority の表）: Nikolic_KUCA 38%（21/55）、Duhrkop 26%（57/222）、Nothias 25%（58/228）、Rutz 25%（58/228）。bonus の表は Duhrkop 29%（64/219）が最多｜方法の抜粋は開いていないので、どの入力で異性体を分けたかは**未確認**。候補を与える形ではなく、分子式・付加イオンから当てる形（R3 の 4 部門）

### 2.4 MassSpecGym の検索（R4・R5。bonus = 分子式が既知 = 同じ式の候補だけを並べる設定で、c2 に一番近い）
- 公開の順位表（R4、`retrieval_bonus.csv`、Hit@1 %）: JESTR 11.85、ESP 11.05、MIST 9.57、DeepSets + Fourier 6.56、Fingerprint FFN 5.09、DeepSets 4.42、Random 3.06。更新は 2025-10-27 が最後
- 更新した順位表（R5 の表 3、Hit@1 %、括弧の区間は省いた）:
  - **MIST 4M-aug 40.31**（補助データの印あり）｜予測した指紋｜既読: MIST の MassSpecGym 版は規則上可だが、測る道が無く保留（台帳 81）
  - **GLACIER 39.47・ICEBERG 36.18（順方向の予測スペクトルで並べる）**｜分子グラフから予測したスペクトルと実測の一致｜既読: MassSpecGym 版の重みは主催者が承認（`glacier-iceberg-provenance.md`、台帳 41・32）。0.487 系統の Engine 2 の後段と、78 Arms の D1（同じ式の群だけの最終の並べ替え、`alexchilton-78arms-diff.md` 44 行）が使っている。**段 3 の 160 列の名前には ICEBERG・GLACIER の列が無い**（`ranker_v4b.json` sha256 a01f45b5…b7af の features を `ice`・`gl`・`berg`・`cfm`・`fwd`・`sim` で検索して、当たったのは `top_sim` など 9 列で、どれも順方向の予測の列ではない）
  - FLARE 22.66（台帳 111）・MVP 13.96（未確認）・JESTR 11.82（台帳 35）・Nearest Neighbor 13.13（R5 の文献 [42]。台帳 8 の 2610.02249 と同じ物かは未確認）｜スペクトルと構造の埋め込みの一致
  - **スペクトルを見ない基準: PubChem の既定の並び順だけで 49.98**、不斉中心の数で 4.88｜**文献・登録の多さの事前分布**。R5 の著者はこれを近道として問題視している（`gems-isomer-search.md` 86 行）

## 3. c2 に効く入力の整理（数と記述だけ。重み・族の定義には使わない）

| 入力 | 出典で効いた記録（主張） | この競技での可否 | いまの段 3（160 列）に入っているか |
|---|---|---|---|
| 予測した分子指紋 | CASMI 2016 カテゴリ 2 の 1・2 位、2017 の 1 位、R5 の MIST 4M-aug | 可（自前 FPNet） | 入っている（`fz`・`fp_*`・`model_views__*`） |
| 順方向の予測スペクトル | R5 の GLACIER・ICEBERG（Hit@1 36〜39%）、CASMI 2016 の CFM-ID（Top 10 最多） | 可（MassSpecGym 版、主催者の承認） | **名前の検索では無い**（§2.4）。上流（Engine 2・最終の並べ替え）での使われ方は上の記録のとおり |
| 規則の断片化 | CASMI 2016 の MS-FINDER（負イオンで最良） | 可（自前で書く） | 入っている（`fr_*`・`frag2__*`・`fragnet__*`） |
| 複数の予測の合議 | CASMI 2016 の Combined MS/MS（個別の最良より上） | 可 | 族 cons で判定して不採（#413） |
| 参照の数・DB に載っているか（文献の事前分布） | CASMI 2016 カテゴリ 3（参照の数だけで Top 1 143/208）、R5 の PubChem の並び 49.98% | 可（PubChem の物質数・PubMed 数の表 `data/ext/pop/pool_popularity.csv` は既にある。PubChem の層の候補〈Q〉と生成の候補には値が無い、`ranker-input-features.md` 104 行 F3） | **名前の検索では無い**（`pop`・`prior`・`pub`・`ref` で 0 列）。縮小版 v3 の prior 段と 0.479 系統の prior の並べ替え（`POOLPOP_MU = 0.15`）にはある（`spectrum-blind-and-np-priors.md` §2.2、`docs/design/lineage487-foldsafe-eval.md` 39 行） |
| 保持時間 | CASMI 2016 カテゴリ 3（単独では Top 1 1） | **入力に無い** | — |

読み（数から言えることだけ）:
- 同じ式の候補の並べでは、過去の大会でもベンチマークでも、**スペクトル以外の事前分布（参照の数・DB への在籍）**が個別のどのスペクトルの方法よりも Top 1 を多く取った（R1 表 5、R5 表 3）。ただし R1 の著者は「真の未知物の同定では、この種のメタデータの効き目は大きく減りうる」と書き、R5 の著者は、正解がよく研究された分子に偏ったベンチではスペクトルを見ない近道が効くと問題視している（R5 の付録 A.4 の Method 4）
- こちらの記録では、文献 prior（pop）は集合によって向きが逆になった: 縮小版 v3 で score → score+prior が v3_c1 −0.0176、v3_c2n +0.0404。pop だけの並べは v3_c1 0.0222、enveda_v1 0.0208、v3_c2n 0.3787（`spectrum-blind-and-np-priors.md` §2.2、`outputs/local_eval/spectrum_blind_v3.json`）。隠れテストに当たるのは「timsTOF の問い合わせ × 天然物の正解」の組（`np-domain-shift.md` 9 行）で、どちらに近いかは分からない

## 4. v3 で測る案（凍結 12/12 前は採らない）

### 案 P1: 段 3 の特徴としての「同じ式の群の中の文献 prior」
- 何か: いまの段 3 の 160 列に無い文献 prior（`log1p_substances + log1p_pubmed`、`pool_popularity.csv`）を、同じ分子式の群の中で相対化した列として足す（例: 群の中の順位・群の最大との差・値が無いことの印）。R1 カテゴリ 3 と R5 の PubChem の並びが示す「同じ式の中では文献の多さが強い」を、自前の学習したランカーの入力として試す形。**列の数・定義は測る回の事前登録で固定する（今回は決めない）**
- 採否の規則: 照会 fold CV の規則（型 c1・c2・c3 のすべてで差の 95% 区間の下限 ≥ −0.02、かつ 1 つ以上の型で下限 > 0。`type-weights.md` §3、オーナー 11/26 の承認 4）。ハイパラは既定のまま
- 報告に含めるもの:
  - **C1 = v3_c1 の in-pool の害**: 対照との MRR の差の 95% 区間の下限 ≥ −0.02 か。縮小版では prior が v3_c1 を −0.0176 動かした記録があるので、ここが一番の危険
  - **C2 = v3_c2 の上位 25 の到達**: 段 3 の特徴は候補を足さないので、到達の数が対照と同じ（差 0）ことを確かめるだけ。v3_c2 の正解は PubChem の層だけにあり、層の候補には pop の値が無い（F3）ので、値の無い候補が後ろに回る向きの害が出ないかを順位でも見る
  - **答えの出所 × 参照の有無の全組み合わせ**（`type-weights.md` §1 の (a)〜(e)）: (a) プールにあり・参照あり（v3_c1u_t10）、(b) プールにあり・参照なし・COCONUT（v3_c2nu_t10）、(c) PubChem の層だけ・参照なし（v3_c2_t10）、(d) プールにあり・参照なし・enveda の装置（enveda_v1u_t10、enveda_v1 型）、(e) プールに無い・参照あり（dev だけ）。pop は (b) で効き (a)・(d) で効かない記録（§3）なので、型ごとに別に書く
- **検出できるかの見込み（L62）**: 見込み = 動く照会の割合 × 偏り × 動きの大きさ
  - 前の 3 族（#352・#399・#413）は rr が動いた照会 3.5〜3.7%、上下はほぼ同数（jointmol 205 対 159）、区間の幅は ±0.002 程度（`lessons.md` L62、#413 issuecomment-7464727350）
  - 仮に P1 が同じ 3.6% を動かし、上下が 60 対 40（純の偏り 0.2）、動いた照会の |Δrr| の平均が 0.3 なら、見込みは 0.036 × 0.2 × 0.3 ≈ **+0.002**。区間の幅と同じ大きさで、**検出は境目**。3 つの数はどれも仮の値で、測っていない
  - 動く割合を先に上限で押さえる方法（正解を使わない）: CV の rows で、同じ式の群の中で pop の値が一定でない群の割合を数える（`isomer-evidence.md` §1 の (a) と同じ数え方）。これが小さければ判定しない（案。値は測る回の事前登録で決める）
  - 向きの危険: 縮小版の prior は v3_c1 で負（−0.0176）。段 3 の学習で重みが付くので同じ向きになるとは限らないが、C1 の下限 −0.02 にかかる大きさの記録がある
- 漏れの点検: pop は外部の表で、dev の正解を見て作った物ではない。ただし R5 の著者の言う近道（文献の多い分子ほど参照スペクトルを持ちやすい）にあたるので、(a) と (d) を分けて書く
- 費用（見込み、測っていない）: 列を作るスクリプトとテスト 1〜2 h、CV のローカル判定は前の族と同じ程度。GPU 0
- **凍結前に採るか: 凍結 12/12 前は採らない。** 新しい族の定義・判定は今週しない決まり（cons-prereg.md §7）で、12/8〜12/11 は最終 2 本の確認（B5・B11）に充てる計画のため。測るなら凍結後の記録としてだけ

### 参考: 前に書いた案との関係
- 順方向の予測スペクトル（GLACIER・ICEBERG）を段 3 の列にする案は、R5 で同じ式の候補の Hit@1 が一番高い方法の 1 つだが、段 3 の rows の全候補に予測を付ける GPU の時間が要る（`docs/design/lineage487-foldsafe-eval.md` 114 行: 予算の打ち切りで残りの分子に点が付かない作り）。今回は案にしない
- GLMR（台帳 132）・MS-AGG の近傍（`papers-index.md` の 12/08 朝の節）は、それぞれの行に案がある

## 5. #195 C3 との関係

- C3 の終わりの条件は「CASMI の過去回・MassSpecGym の上位解法、ディスカッションでの上位チームの手がかりを出典付きで整理する」（#195 本文 47 行）。この文書は前半だけで、**ディスカッションでの上位チームの手がかりは未了**。だから C3 はチェックしない

## 6. 出典の数

- 範囲の出典 5（R1〜R5）。今回開いたもの 5（R1 は全文の一部、R2・R3・R4 は表、R5 は表 3）
- 台帳に足したもの 1（R1 → 133）。R2・R3 は結果のページで論文ではなく、R4・R5 の論文は既読（台帳 34・40）
- 未確認: CASMI 2017・2022 のまとめの論文（検索で見つけていない）、各チームの abstract・方法の抜粋、MVP の本文
