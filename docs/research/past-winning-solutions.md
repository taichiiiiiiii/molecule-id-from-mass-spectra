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

## 5. ディスカッションでの上位チームの手がかり（#195 C3 の後半。2026-12-10 夕、Issue #461）

計画 `plan_2026-12-10_eve.md` 項目 2（カード t_a84d7868）。**読むだけの整理。** 学習・判定・提出・Kaggle への push・GPU は 0。**新しい採否は決めない**（凍結 12/12 の前で、最終 2 本は確定済み。ここは記録だけ）。§1〜§4（12/08 昼）は書き換えていない。§1 の「範囲の外」の行にある「ディスカッションでの上位チームの手がかり」を、この節で扱う。

### 5.0 範囲・取得・印

- 出典は 16 件（D1〜D16）。昼のカード t_dfeb056d が集めた一覧 `c3_sources_1210noon.md`（リポジトリの外、146 行）の A 4・B 5・C 3・D 4 件をそのまま使った。件数はこの節を書くときに一覧の見出しを機械的に数えて照らした（§6）
- 取得（どれも `kaggle competitions topics show enveda-CASMI26-molecule-id-mass-spectra/<id>`。既定の表の形 = 題の本文用、`--format json` = コメントの全文用）:
  - D1〜D11・D13 の 12 題: 2026-12-10 04:52:00〜04:55:20 UTC の窓（`c3_src_1210noon/manifest.json` の fetch_window_utc。ファイルごとの時刻の記録は無い）
  - D12・D14・D15・D16 の 4 題: 2026-12-10 01:12:57〜01:13:31 UTC（朝の巡回 `k1_topics_1210noon/manifest.json` の fetched_or_created_utc）
  - 保存先（リポジトリの外）: `workspace/casmi_daily/e1_docs_1210eve/`（下では E と書く）の `c3_src_1210noon/`・`k1_noon/`・`topic_741756/`。sha256 とバイト数は E の `manifest_e1.json`（`c3_src_1210noon/`）と `k1_noon/manifest.json`。`topic_741756/` は取得の開始・終了の時刻のファイルだけで、sha256 の記録は無い
- このカードが開いて読み直したもの: 16 題すべての保存ファイル（表の形の本文 12 題と、下に id を挙げたコメントの JSON の全文）。**読んでいないもの**は §5.3
- コメントの数の照合（昼のカードの記録の転記）: JSON を開いた題は「一覧の commentCount = 題の commentCount = 取り出したコメント数」が一致（764460 3・741597 4・756504 6・750330 15・764804 2・755319 22・762314 4・746302 17・741359 16）。このカードが新しく開いた 741756 も 3 = 3 = 3
- 投稿の日時は `postDate`（時間帯の表記なし。UTC として扱う = 推定）。投稿者は表示名（`topics show`）で、括弧の中がユーザー名（一覧の CSV）
- 数は断りが無ければ**投稿者の主張**（こちらでは再現していない。§0 の印の「主張」）
- 「所見」の 3 つの印（この節だけの言葉）:
  - **範囲内**: C3 の「上位チームの手がかり」に当たる。投稿の時点で上位の点を書いている人、または上位の公開ノートの系統の作者自身が、手法・検証・実行の事実を書いたもの。**投稿に書かれた点（作者の申告）で分けた。投稿の時点の順位は確かめていない**
  - **周辺**: 上位とは言えない（点が低い・順位が分からない）参加者の測定や経験。検証や運用の手がかりにはなる
  - **範囲外**: 規則・適格性の話で、手法の手がかりではない。規則の docs（`rules-and-deps.md`・`final-selection-rule.md`）の管轄で、ここは所在の記録だけ
- 題の URL は `https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/<topic id>`（下の各行に全部書く）。コメント 1 件ごとの URL の形は確かめていない（id だけ書く）

### 5.1 事実: 出典 16 件

**A. 手法の開示（作者自身の記述）**

- **D1** topic 764460「0.517 → 0.520: forward MS/MS isomer fusion + evidence overlay on top of V66AG」Kydyrbek Kozykorpesh（kozykappa）、2026-12-03 04:27:03。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/764460 取得 2026-12-10（04:52〜04:55 UTC の窓）。コメント 3 件（id 3563568・3563571・3563612）
  - 手がかり: 土台は V66AG（José Pedro Solano。dennis6886 の公開の再現）。足したのは末尾の 2 段だけ: (a) 2〜25 位を「リストの順位・質量の精度〈約 5 ppm〉・上位 10 の分子式の合意・文献の多さ〈PubMed の引用数・LOTUS の参照・PubChem の substance 数と source 数〉」で並べ直す overlay。1 位は 2〜4 位からだけ差し替える。(b) 同じ分子式の群の中で z(rank) + 0.5·z(ICEBERG) + 0.5·z(GLACIER) で並べ直す（GLACIER は実測の [M+H]+ だけ）。作者の気づき: commit の実行では pip が失敗して `reranked=0/400` に見えるが、採点の再実行では動く。2 個だけの異性体の群では z が同値になり入れ替わらない。**順序で結果が変わる**（0.515 の土台で overlay の後に ICE+GL を足すと 0.513 に下がり、VT/analog の積み上げの上では効いた）。NLC（中性損失の整合）は有無とも 0.520。公開の 1 分子は約 0.004〜0.008 なので、複数の土台で証拠がある変更だけ残した（`c3_src_1210noon/topic_764460_table.txt` 8・12・13・17〜21 行）
  - コメント: 3563568・3563571（Edwin Hauwert M.Sc.。入力のデータセットが 762314 の問いに当たるかの質問と、「0.45 より上は NIST の混入を疑う」という意見）。3563612（作者: 入力は公開の V66AG / v30 の系統をそのまま継ぐ。主催者の裁定に従う）
  - 所見: **範囲内**。作者は baseline T の元のノートの作者（`README.md` 289 行: T は `kozykappa/casmi26-from-0-501-to-0-511-npx-e180x-vt` の写し）。この投稿の commit 実行の話は `k520-overlay-ice-gl-diff.md` 63 行に「主張」として既にある。文献の多さを同じ式の群の並べに使う点は §3 の表の「参照の数・DB に載っているか」の行と同じ種類の入力
- **D2** topic 761171「+0.004 from a learned "natural-product likeness" prior (0.501 → 0.505): what worked, what didn't, and ideas」Kydyrbek Kozykorpesh（kozykappa）、2026-11-23 05:26:19。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761171 取得 2026-12-10（同じ窓）。コメント 0 件
  - 手がかり: 土台は公開の 0.500 の積み上げ（P5 tail → FR 3-25 → APRIOR → UNIQ）＋ E180X（0.501）。E180X の観察: train の enveda-180 は合成品のライブラリ（COCONUT・LOTUS・NPAtlas にほとんど載らない）で、隠れテストは生物の抽出物。train だけにある合成品を下げて +0.001。足した NPX = p(天然物 | 構造) の LightGBM。正例は `natural_products.parquet`、負例は天然物でない enveda-180、各約 2.5 万、CPU で数分。特徴は立体を外した Morgan の count（r=2・1024）＋ Fsp3・環の数・ヘテロ原子の比・ハロゲン・アミド・不斉中心の数。2〜25 位は `−1.5·ln(rank) + 0.35·clip(logit p, −4, 4)`。1 位の差し替えは、1 位が p < 0.02 で表に無く、2〜5 位に p > 0.6 の表に載る天然物があるときだけ。安全の関門: enveda-np-examples の 250 構造を学習から外し、その中央値 p ≥ 0.6 かつ AUC ≥ 0.9 のときだけ適用（作者の実行: AUC 1.0・中央値 1.0・91% が 0.5 超）。位置は UNIQ の後・E180X の前。0.501 → 0.505（同 `topic_761171_table.txt` 10〜42 行）
  - 効かなかったもの（同 44〜54 行。全文を読んだ）: test に合わせて本数を落として学び直した APRIOR は 0.500 → 0.500。最後の掃除（指標の鍵の重複・読めない SMILES・質量の合わない候補の除去と詰め直し）は変化なし。**MassBank/GNPS の train に無い構造で作った手元の検証は LB と逆を向いた**（合議の層は手元で負け・LB で勝ち。作者の推定の理由は Orbitrap/Q-TOF と timsTOF の違い）。点の高い公開ノートに付いているデータセットの一部には乱数のデモ重みが入っている
  - 提案と雑音（同 61〜67 行）: `np_pathway` の系統の頻度の事前分布、NPX の重みを 250 例の交差検証で決める、NPX と APRIOR を 1 つの学習したランカーにまとめる。2 位→1 位の 1 回は公開で約 ±0.004、再実行で約 ±0.002、private は約 2.2 倍の大きさ
  - 所見: **範囲内**。T の系統の作者の一次の記述。**VT はこの投稿に出てこない**（保存した本文を `VT` で検索して 0 件 = 昼のカードの記録。VT は D1 の「VT/analog の積み上げ」の側）。この題の番号は origin/main c543cba の docs に無かった（`git grep 761171` 0 件）
- **D3** topic 741745「[0.339 Top 1 Solution] 4-Channel Mass-Shifted Analog Propagation & Neural Bayes Reranking」haideptry、2026-09-17 05:16:32。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741745 取得 2026-12-10（同じ窓）。コメント 0 件
  - 手がかり: 投稿の時点で Public 1 位（0.339）と作者が書く。0.149 → 0.193 → 0.205 → 0.239 → 0.339。test の 400 分子を 3 つに分ける作業仮説: Tier 1 ライブラリ一致 約 10〜15%／Tier 2 DB に既知 約 45〜55%／Tier 3 新規 約 30〜40%（**作者の見積もりで、正解ではないと本文に明記**）。`train.parquet` だけでは約 0.15 で頭打ち → train の外の候補検索と多段の並べへ。4 つの経路: 厳密なライブラリ照合（entropy・cosine）、質量のずれたアナログの伝搬（`Σ Sim(q,a)^4 · Tanimoto(f_c, f_a)`）、化学の規則（結合解離の近似・中性損失・簡単な開裂の規則 = 候補の絞りと事前の点）、スペクトル → 指紋の 6 層 Transformer（6,930 bit のロジット z、候補の点は `f_c · z`）。31 特徴を HistGradientBoosting（seed 4 つ × 事前分布 2 通り）で並べ、確信度の関門を通す（同 `topic_741745_table.txt` 12・26〜67・71〜296 行）
  - §7「What Did NOT Work」・§8（同 300〜349 行。全文を読んだ）: PubChem の異性体をやみくもに足すと合成品の偽物が増えて難しいクラスの並びが悪くなった。COCONUT 2.0・ChEBI・LipidMaps のほうが役に立った。質量の窓は広げると偽物が増え、±8.5 ppm 前後が良かった（作者の経験で、一般の規則ではないと本文）。未解決は Tier 3（厳密な分子も近いアナログも DB に無い新規構造）
  - 所見: **範囲内**（ただし 9 月の時点の 1 位）。点の水準が今（0.5 台）と違うので、数は今の系統と直接は比べない。本文が案内するノート 2 本は開いていない（§5.3）。題の番号は `isomer-rerank.md` 14 行の検索の記録に既にある
- **D4** topic 756504「Open-source pipeline: identity search + analog propagation + LightGBM ranker (with notes on validation)」Yohann Roux（yohannroux）、2026-11-06 15:25:57。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756504 取得 2026-12-10（同じ窓）。コメント 6 件（id 3551541・3551567・3552273・3552510・3553876・3553912。JSON で全文を読んだ）
  - 手がかり: Public 0.313。全部を公開（github.com/Majyles/kaggle-casmi-2026）。検証は「隠れテストをまねる」: クラス 1・2 は参照スペクトルを隠して作る（スコアラーの鍵で、全ライブラリから）。test にいちばん近いのは enveda-np-examples。**クラス 1 は装置をまたぐ**: 公開ライブラリに天然物の timsTOF のスペクトルは無いので、本物のクラス 1 の一致はいつも timsTOF 対ほかの装置で、「entropy 類似度の中央値は約 0.90、公開ライブラリどうしは約 0.99」。素朴に作ったクラス 1 で学んだランカーはこの一致を疑うことを覚える。装置の系統ごと隠し、正解に見える参照が残らない群を落とすと大半が直る。LightGBM の lambdarank は手で調整した式より全体で良く、主にクラス 2 で効く。クラスの重みは「同一」と「アナログ」の事前分布の役（同 `topic_756504_table.txt` 10〜18 行）
  - コメント: 3553912（クラス 3 は扱わず、見込みの点では 0 と数えた。現実的なクラス 3 の検証には、正解だけでなく近い隣〈COCONUT の最近傍の Tanimoto の中央値は約 0.81〉も外す必要がある）。3552510（測った誤りはほぼすべて同じ分子式の異性体。絞らない PubChem の拡張は危ないと議論にある）。3552273（Jake: 次の手は GLACIER の証拠と絞った PubChem の候補）
  - 所見: **周辺**（0.313 は上位ではない。検証の設計の手がかり）。パイプラインの中身は `majyles-pipeline.md` に既にある（同 24・79 行は「コメントは途中までしか読めていない」と書いていた。今回 JSON で 6 件の全文を読んだ。その文書は書き換えていない）。装置をまたぐ数の照合は §5.2 の 1

**B. 検証の分け方と雑音**

- **D5** topic 762779「Identity-disjoint CV: 0.75 becomes 0.109, and 45% of your public gains are noise」suyuchuan、2026-11-29 01:19:19。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762779 取得 2026-12-10（同じ窓）。コメント 0 件
  - 手がかり: train は 2,539,608 スペクトル・275,810 構造。行で 20% を分けると、外した行の 98.5% に同じ構造の別のスペクトルが参照側に残る。inchikey14 で分け、外した行の自己一致が 0 であることを先に assert する。同じ構造の別スペクトルを許す Tier A は MRR@25 0.7487（198 構造、95% 区間 [0.7020, 0.8005]）、同じランカーの LB は 0.109。公開は約 125 分子で、Tier A の分布から 125 分子を引き直すと「+0.005」は 45.3% の割合で雑音だけで出る（+0.01 は約 5 回に 1 回）。4 つの決まり: 構造で分ける・coverage と条件つきの逆順位を分けて書く・クラスの比率を語らない（主催者は隠していて、参加者の 2 つの見積もりは 10 ポイントずれる）・公開の 0.01 未満は保留（同 `topic_762779_table.txt` 8〜30 行）
  - 所見: **周辺**（LB 0.109）。雑音の大きさの第三者の測定。題の番号は `final-selection-rule.md` に既にある
- **D6** topic 748524「Validation stragegy」Bull（welshonionman）、2026-10-12 12:07:10。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748524 取得 2026-12-10（同じ窓）。コメント 3 件（表の形で約 200 字まで。**全文は読んでいない**）
  - 手がかり: 公開は約 130 分子（見積もり）で 1 分子が約 0.008。採否は手元の検証で決める。train から 1,250 構造を全ライブラリのスペクトルごと外す（同一の判定は InChIKey の第 1 ブロック）: 250 = enveda-np-examples の全部、600 = ほかの天然物ライブラリのうち COCONUT に載り MassSpecGym に無いもの、400 = COCONUT に無いもの。1 構造から test の本数の分布に合わせて数本を引き、付加イオンは test の 10 種、5 回引く（1 回だと約 ±0.01 振れる）。3 クラスは外すものを変えて作る（クラス 3 は正解に近い構造〈Tanimoto ≥ 0.7〉を候補と参照の両方から外す）。候補は COCONUT と train の構造だけ（PubChem は使わない）。最初は手元が LB より 0.16 高かった。クラスの比率を複数の提出の LB から見積もる（1: 約 28%・2: 約 20%・3: 約 52%）と、手元 0.334 に対し LB 0.322。seed だけでクラス 2 の MRR が約 0.02 動く。**ICEBERG の並べ直しはクラス 2 全体で +0.02 だが、MassSpecGym に無い構造だけで測ると約 0**。PubChem の候補を固定の順位に差し込むと手元 +0.01〜+0.02、LB は 0.295 → 0.288（同 `topic_748524_table.txt` 6〜118 行）
  - 所見: **周辺**（投稿の時点の順位は確かめていない）。検証の設計は `joint-ranking.md` 26 行以下に既に引かれている。クラスの比率は LB から見積もった値（読みは §5.2 の 3）
- **D7** topic 764804「Random splits leaked badly in my validation — measured: 47% overlap, memorization-only baseline went 27% → 0%」Knight Fork（knightfork）、2026-12-04 02:08:27。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/764804 取得 2026-12-10（同じ窓）。コメント 2 件（id 3564150・3564448）
  - 手がかり: 暗記しかできない基準（前駆体の質量の最近傍を写す）で分割を点検。ランダム分割では検証の行の 47.0% が train と同じ構造で、基準の一致は 27.2%。InChIKey14 の群で分けると 0.0%・0.0%。構造あたりの中央値は 6 スペクトル、87.2% が 5 本以上（同 `topic_764804_table.txt` 25〜45 行）。コメント 3564448（作者: InChIKey14 で群にしてから分ける。scaffold の分割はさらに厳しい点検）
  - 所見: **周辺**（点の記載なし）。D5 と同じ主題の別の人の測定。行の重なりの割合が D5（98.5%）と違うのは、数え方が違うため（D5 は 20% の行分割で「参照側に同じ構造が残る割合」、D7 は「検証の行のうち train と同じ構造の割合」。分割の比率は D7 の本文に無い = 未確認）
- **D8** topic 741597「Using 250 enveda-np-examples structures as CV doesn't seem very helpful (CV-LB thread)」Adarsh（madarshbb）、2026-09-16 03:21:53。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741597 取得 2026-12-10（同じ窓）。コメント 4 件（id 3524874・3524962・3525011・3525047。JSON で全文を読んだ）
  - 手がかり: 3524874（haideptry）: enveda-np-examples をライブラリの名前で外しても、250 構造は全部ほかのライブラリ（riken・gnps・mona・massbank・pluskal_ms2）にあるので、ライブラリ検索が同じ構造を見つけて CV が約 0.33〜0.37 に膨らむ。test はクラス 2・3 が多い（クラス 1 約 16%・2 約 45%・3 約 39%）。3525011（haideptry）: **この比率は主催者の開示ではない**。prvsiyan の公開ノートの分析で、ライブラリ検索だけの提出の LB 0.151 を、装置・ライブラリをまたぐクラス 1 の模擬の MRR@25 約 0.92〜0.93 で割って約 16.2%。クラス 2 は式だけからは約 18% になり、約 45% は別の仮定による。3525047（Adarsh: 公開 LB を探った値だと了解）
  - 所見: **範囲内**（haideptry は D3 の作者）。ただし比率は LB を探って割った値。「クラスの比率の公式の情報は無い」ことの出典として置く
- **D9** topic 743974「All you need is a good ranker」Adarsh（madarshbb）、2026-09-28 05:11:05。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743974 取得 2026-12-10（同じ窓）。コメント 3 件（表の形で読んだ。手法の開示は無い。特徴の作り方の質問が 1 件）
  - 手がかり: 「詰まりは候補ではなくランカー（Regime C を除く）」。作者の CV の MRR@25 は Regime A 0.846・Regime B 0.584、上位 25 に正解が無い分子は少ない（同 `topic_743974_table.txt` 6〜8 行）
  - 所見: **周辺**（9 月の値。投稿の時点の順位は確かめていない）。作者の CV の分け方は書かれていないので、D5・D7 の言う重なりがあるかは分からない（未確認）

**C. 公開ノートの写し（TTP）の実行**

- **D10** topic 749908「Your notebook of a 0.44+ notebook scores lower? got (0.451+)」Aryan Awasthi（aryanawasthiteykik）、2026-10-16 10:35:23。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/749908 取得 2026-12-10（同じ窓）。コメント 9 件（表の形で読んだ。チーム募集のやりとりで、手法の話は無い）
  - 手がかり: 上位ノートの写しの点が下がる原因はコードではなく実行環境。Python 3.12・RDKit の版を assert するノートがあり、最新の画像（Python 3.13）で走った写しは 0.441 → 0.427、元の環境に固定した写しは 0.441。「Pin to original environment」か、`kaggle kernels pull -m` の `docker_image` を写す。0.446 以上と 0.443 のノートの違いとして公開コードから読めるもの: PubChem の昇格のしきい値を低く（rel > 150）、指標の鍵で厳密な engine-2 を 2 位に差し込む、CC-BY の ChEBI/LMSD の候補。題の点は実際の点とは限らない。強いパイプラインへの「小さな改善」の多くは、手を入れない版より少し悪かった（同 `topic_749908_table.txt` 8〜22 行）
  - 所見: **周辺**（10 月に 0.451。順位は確かめていない）。写しの運用の手がかり
- **D11** topic 760172「Gotcha for forked public kernels: a silent IS_RERUN / scoring-detection switch」Jacob Cascone（jacobcascone）、2026-11-18 19:08:49。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760172 取得 2026-12-10（同じ窓）。コメント 0 件
  - 手がかり: 公開ノートの fork は COMPLETE でも安い経路を通ることがある（`IS_RERUN`・`KAGGLE_IS_COMPETITION_RERUN` の検出で重い推論を飛ばす）。提出の前に grep し、出力のハッシュを過去の提出と比べる（作者は名前の違う fork 2 本の出力がバイト一致だった）（同 `topic_760172_table.txt` 6 行）
  - 所見: **周辺**（点の記載なし）。写しの運用の手がかり。題の番号は origin/main c543cba の docs に無かった（`git grep 760172` 0 件）
- **D12** topic 755319「So tired of fork..」อธิคม หวังเจริญวงศ์（newwang12）、2026-11-03 08:08:26。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/755319 取得 2026-12-10 01:13:31 UTC。コメント 22 件（下の 4 件の全文を JSON で読んだ。ほかの 18 件は読んでいない）
  - 手がかり（コメントごと）: 3564142（Edwin Hauwert M.Sc.、12/04: クラス 2・3 で詰まったら、まず候補の recall を測る。test の領域に似た dev の集合〈timsTOF・文献の少ない分子〉を作る。文献の多さの事前分布は、その集合で確かめられるまで疑う）。3564143（同、12/04 13:25 UTC の公開 LB から: 6,774 チーム。0.48〜0.53 に 2,881 チーム〈42.5%〉で、点の種類は 51 だけ。同点の塊は 0.521 が 482・0.520 が 331・0.509 が 265・0.511 が 216。上位 10% の境目は 0.520、5% は 0.521 で、境目は fork の塊の中）。3564197（AADIGUPTA、12/04: 自前のデータセットで 0.521 の塊を抜け、約 650 位 → 約 150 位）。3566362（Raymond Yuen、12/09: 公開の点は手元の検証と相関しない）
  - 所見: 3564197 は**範囲内**（上位帯に入ったという作者の申告。「自前のデータセット」とだけあり、その中身は書かれていない）。ほかは**周辺**。塊の数は投稿者が数えた値で、こちらの数え（`public-notebooks-table.md` の各回の塊の節）とは日時が違う

**D. 主催者の裁定と規則の質問（所在の記録だけ）**

- **D13** topic 750330「Clarification regarding permitted external data sources」David Healey（davidhealeyenveda、主催者）、2026-10-17 19:42:56。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330 取得 2026-12-10（同じ窓）。コメント 15 件（うち 2 件〈id 3555277・3555293〉は投稿者も本文も空で、引用から外した）
  - 中身: 非商用のオープンなデータは可、NIST は不可（本文）。id 3558022・3558024（Marie Killian、11/22: 公開の checkpoint は、学習コードと許可されたデータがそろい再現できることが条件）。id 3564649（Se Xi、12/05: GNPS/MassIVE 由来の NIST の境目の質問。この取得の時点で、この質問への主催者の返信は見つけていない = 15 件の JSON の中で 12/05 より後の主催者のコメントを探した範囲）
  - 所見: **範囲外**（規則）。`rules-and-deps.md` 36・40 行に既にある
- **D14** topic 762314「Per-file eligibility of the public 0.509 notebook inputs now that training code is public ("reasonable delta", 11-22)」CHERRYPASHKA（pavlokushnery）、2026-11-27 14:36:22（題名と日時は `final-selection-rule.md` 399 行の記録）。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762314 取得 2026-12-10 01:12:57 UTC。コメント 4 件
  - 中身: id 3565261（Marie Killian、12/07 03:00:45: 個別の承認はしない。元の学習・生成コードと許可されたデータが要る。bit 一致は要らず reasonable delta でよい。中間の成果物を作り直してもよい）。id 3566624（Yehor Telnov、12/09 19:08:36: 過去のログや入力の版が残っていないとき、何を示せば足りるかの質問。V80/scorer-v2 と S2/M1 を例に。この取得の時点で未回答）
  - 所見: **範囲外**（規則）。`final-selection-rule.md` 399 行以下の管轄
- **D15** topic 746302「What Do You Think the Maximum Achievable Score Will Be?」Zorojuro（yahiaokba）、2026-10-06 19:14:44。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/746302 取得 2026-12-10 01:13:22 UTC。コメント 17 件（下の 2 件の全文を JSON で読んだ。ほかの 15 件は読んでいない）
  - 中身: id 3533813（Mintu Kumar、10/06: 候補に正解が入る割合と、1 位になる割合を分けて測る提案）。id 3565843（Edwin Hauwert M.Sc.、12/08: 最終の点は 0.80 に近いはずという意見。根拠の数は無い）
  - 所見: **周辺**（意見。上位チームの手がかりではない）
- **D16** topic 741359「Welcome to CASMI 2026!」David Healey（davidhealeyenveda、主催者）、2026-09-14 19:17:02。 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359 取得 2026-12-10 01:13:26 UTC。コメント 16 件（下の 1 件の全文を JSON で読んだ）
  - 中身: id 3566510（CYT20069756、12/09 15:18:58: 公式の `train.parquet` だけで学習した LightGBM を private の Kaggle Dataset に置いてノートに付けてよいか）。夕の巡回（12/10 07:14 UTC ごろ、`k1_topics_1210eve/`）でもコメントは 16 件のままで、主催者の返信は無い
  - 所見: **範囲外**（規則の質問。未回答）

### 5.2 帰結（照合と読み。事実は §5.1、ここは読み。何も決めていない）

1. **D4 の「装置をまたぐと約 0.90、公開ライブラリどうしは約 0.99」と、こちらの train の数は合わない部分がある。** こちらの数（`cross-instrument-matching.md`）: timsTOF の問い合わせ → timsTOF 以外の参照の、群ごとの最大の中央値は 0.793、90% 分位で 0.897（同 7・54 行）。timsTOF どうしは 0.816（同 8・55 行）。生の装置の値が同じ組は 0.995 だが、同じライブラリの繰り返しの登録が多く入る値（同 9・50 行）。つまり D4 の「約 0.99」はこちらの 0.995 と大きさが合い、「約 0.90」はこちらの中央値 0.793 より高く、90% 分位に近い。**どちらが正しいかは決められない**: D4 の数は作者の主張で、何の集合の・どの単位（スペクトルごとか群の最大か）の中央値かは投稿に書かれておらず、作者のリポジトリの該当のコードは今回開いていない（未確認）。こちらの数は 119 群・72 構造と小さい（同 7 行）
   - 付記: `cross-instrument-matching.md` 10・35 行は、以前のスキルの記録「装置をまたぐと ≈0.85〜0.90、同じ装置 ≈0.99」の出典が見つからないと書いている。D4 の数はこの記録と大きさが似ているが、D4 がその出典だったかは分からない（未確認。記録の作られた経緯を示すものは今回探していない）
   - D4 の向き（クラス 1 を素朴に作るとランカーが装置をまたぐ一致を疑う）は、同じ文書の 96 行の点検（隠す規則が「同じ装置の一致は偽物」という近道を作る）と同じ種類の話。ただし、こちらの置き換えの実験は別の近道を強めた（同 121 行）ので、D4 の直し方がこちらでも効くとは言えない
2. **誤りの大半が同じ分子式の異性体、という観察は 2 か所で重なる**: D4 のコメント 3552510（作者の測定。数は書かれていない）と、こちらの 164 照会中 156（この文書の 15 行）。D1 の末尾の段（同じ式の群の中の ICEBERG・GLACIER の並べ直し）と D3 の指紋の経路は、§3 の表の「順方向の予測スペクトル」「予測した分子指紋」の行と同じ種類の入力。D2 の NPX（天然物らしさ）は §3 の表には無い種類の入力だが、baseline T に同じセルが既に入っている（`alexchilton-78arms-diff.md` 52 行、`final-selection-rule.md` 71 行）。D2 の提案の 1 つ（`np_pathway` の系統の事前分布）は、78 Arms の NPF が同じ形（`alexchilton-78arms-diff.md` 45 行）。この 16 件から、こちらの記録に無い種類の入力は見つけていない（16 件の本文と上に挙げた docs の行を照らした範囲。D3 のアナログの伝搬と D1 の分子式の合意は、こちらの docs のどの行に当たるかを照らしていない。`spectrum-blind-and-np-priors.md` との照合もしていない = 未確認）
3. **test のクラスの比率は公式には無く、参加者の見積もりは割れている**: D8 は 16%・45%・39%（LB を探った値と投稿者自身が書く）、D6 は 28%・20%・52%（LB から見積もり）、D3 は 10〜15%・45〜55%・30〜40%（作者の見積もり）、D5 は「2 つの見積もりは 10 ポイントずれる」。`majyles-pipeline.md` 28 行の重み 0.16 / 0.45 は D8 の値と同じ数。どれも公開 LB から逆算した値なので、こちらの検証の型の重みや採否には使わない（オーナーの規則: Public で決めない。既にある決まりで、ここで新しく決めたものではない）
4. **手元の検証と LB が逆を向いた報告が 2 件、相関しないという報告が 1 件ある**: 逆を向いたのは D2（MassBank/GNPS で作った検証。`topic_761171_table.txt` 52 行）と D6（PubChem の差し込み。`topic_748524_table.txt` 118 行）。D12 の 3566362 は「相関しない」とだけ書く。D6 の「ICEBERG は MassSpecGym に無い構造だけで測ると約 0」（同 116 行）は、§2.4 の GLACIER・ICEBERG の行（62 行）を読むときの注意になる: 重みが MassSpecGym で学習されているなら、検証の構造が MassSpecGym にあるかで分けて見る。こちらの検証をその形で分けたことがあるかは、今回確かめていない（未確認）
5. **雑音の大きさの見積もりは、参加者の間でほぼそろっている**: 公開は約 125〜130 分子（D5 約 125・D6 約 130・D2 約 125〈`topic_761171_table.txt` 48 行〉）、1 分子の動きは約 0.004〜0.008（D1・D2・D6）、0.01 未満は保留（D5）。再実行の振れ 約 ±0.002（D2）。こちらの docs の数との照合は今回していない（未確認）
6. **写しの実行の落とし穴の報告が 3 件ある**: 環境の固定（D10）、commit の実行と採点の再実行で通る経路が違う（D1）、fork すると採点の環境の検出が変わって安い経路を通る（D11）。D1 の commit 実行の話は `k520-overlay-ice-gl-diff.md` 63 行に既にある
7. **PubChem をやみくもに足すと悪くなる、という報告が 3 件ある**: D3 の §7、D6、D4 のコメント 3552510（議論の伝聞）。`joint-ranking.md` 56 行は D6・D4 の同じ主張を既に引いている

### 5.3 開いていないもの・確かめていないもの（未確認）

- **741756「Data leak: every test spectrum appears verbatim in train.parquet」**（Nipon Sriwasut〈nipon16840〉、2026-09-17 07:12:39、コメント 3 件）は、昼の一覧が開封の判断をこの PR に渡していた。**開いた**（2026-12-10 09:13:27〜09:13:34 UTC、表の形と JSON の 2 回。E の `topic_741756/`）。理由: 題が「漏れ」で、開かずに置くと上位の手がかりかどうかを言えないため。中身: 見えている `test.parquet` の 1,213 スペクトルが全部 `train.parquet` にビット一致で入っている（enveda-180・timsTOF）という報告。コメント id 3525232（c-number）が Data のページの文面を引いて答えている（見えている test は train の例で、再実行のときに隠れテストに置き換わる）。id 3526274 は礼、id 3525288 は削除済み。**範囲外**（見えている test の性質の話で、上位の手法の手がかりではない。16 件には数えない）。題の番号は `rules-and-deps-sources.json` の一覧に既にある
- D3 の本文が案内するノート 2 本（「0.339 Top 1: 4-Channel Transformer Analog Ensemble」「SOTA 0.339 Review & Methodology」）: 開いていない
- D4 の作者のリポジトリのうち、装置をまたぐ中央値を出すコード: 開いていない（`majyles-pipeline.md` が読んだ範囲はその文書のとおり）
- D6 のコメント 3 件・D9 のコメント 3 件・D10 のコメント 9 件: 表の形（約 200 字まで）でだけ読んだ。D12 の 22 件中 18 件・D15 の 17 件中 15 件・D16 の 16 件中 15 件・D13 の 15 件中 10 件: 読んでいない
- 昼の一覧が「題で手法に関係ありそうだが開いていない」と書いた 10 題（749412・748029・751300・748068・752735・752846・753511・758541・764763・765703）: このカードでも開いていない。うち 764763 は `regime-shortcut-764763.md` が別に扱っている
- 16 件は、昼のカードが題と票から選んだもの。**全 279 題（12/10 夕の一覧）を手法の観点で読み通してはいない**ので、「上位チームの手がかりはこれで全部」とは言えない
- 投稿者が上位にいたか（投稿の時点・今の順位）: どの投稿者についても LB の行と照らしていない
- コメント 1 件ごとの URL の形、`postDate` の時間帯

### 5.4 #195 C3 との関係

- C3 の終わりの条件は「CASMI の過去回・MassSpecGym の上位解法、ディスカッションでの上位チームの手がかりを出典付きで整理する」（#195 本文 47 行）。§1〜§4（12/08 昼、#437）が前半（CASMI の過去回・MassSpecGym）、この §5（12/10 夕、#461）が後半（ディスカッションの手がかり 16 件。出典の id・URL・取得日つき）
- **終わりの条件の 3 つの対象のそれぞれに、出典つきの節がある。** 足りるかどうかは下の行のとおりここでは決めない。「上位チーム」かどうかは投稿者が自分で書いた点によるもので、LB とは照らしていない（§5.3）。12/08 の版のこの節にあった「ディスカッションでの上位チームの手がかりは未了。だから C3 はチェックしない」のうち、「後半の節が無い」という前提は、この追記で変わった
- 残る限り: §1.1 と §5.3 の未確認（まとめの論文・開いていない題とコメント・全題は読んでいない）。「整理する」をどこまでで足りるとするか、**#195 の C3 にチェックを付けるかは、この文書では決めない**（計画 2026-12-10 夕 項目 3 のカードが判定する）

### 5.5 12/10 夜の増分（新規 13 コメント・新規題 2・削除 1。12/10 夜 #465 で追加）

- 出典: 夜 ① の topics 増分 sweep（report_2026-12-10_night.md §5a・リポジトリの外。証拠: `workspace/casmi_daily/k1_topics_1210night/`・45 ファイル＋manifest.json＋SHA256SUMS = 実測 47・manifest の generated_utc 2026-12-10T13:15:46Z）。**280 題・Σ commentCount 641**（夕 279/628 → +1 題/+13 コメント・diff.json・この節で数え直した）。**主催者（Marie Killian）の新規発言 0 件**（report §5a の転記。765989・765548 は未回答のまま・762314 の追加質問も未回答・GPU 待ち行列 765862 は cc 10 で運営コメントなし）。
- 正の対照（この節で show の JSON から数え直した）: 開いた 20 題すべてでパース件数 = commentCount（20/20）。新規 13 コメントは id・postDate・content が show の JSON と一致（13/13）。キーは postDate/content（L82）。記録: e1_docs_1210night/recount/recount_1210night.json。
- **分類は report_night §5a の転記。report に所見のラベルが無い項目は「未分類（朝 ① が判定）」とし、新しい範囲内/範囲外の判定はしない**。postDate は UTC（時間帯の表記なし・§5.0 と同じ扱い）。証拠パスはすべて `workspace/casmi_daily/k1_topics_1210night/show/topic_<topic id>.json`（13 件の全文は同ディレクトリの new_comments.json にもある）。

**A. cosmorin の 0.532 手法開示 10 件（10:25〜12:44Z。report §5a の分類 =「cosmorin の 0.532 手法開示」。範囲内/周辺/範囲外のラベル: 未分類〈朝 ① が判定〉）**

| topic（URL） | comment id | postDate（UTC） | 証拠 |
|---|---|---|---|
| 761171 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761171 | 3566957 | 2026-12-10T10:29:44.160000 | show/topic_761171.json |
| 741659 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741659 | 3566958 | 2026-12-10T10:30:15.683000 | show/topic_741659.json |
| 764460 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/764460 | 3566955 | 2026-12-10T10:28:30.627000 | show/topic_764460.json |
| 749412 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/749412 | 3566954 | 2026-12-10T10:25:25.390000 | show/topic_749412.json |
| 749251 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/749251 | 3566992 | 2026-12-10T12:39:46.247000 | show/topic_749251.json |
| 748068 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748068 | 3566993 | 2026-12-10T12:40:36.093000 | show/topic_748068.json |
| 742055 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055 | 3566994 | 2026-12-10T12:41:19.053000 | show/topic_742055.json |
| 743254 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254 | 3566995 | 2026-12-10T12:43:28.850000 | show/topic_743254.json |
| 751689 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/751689 | 3566997 | 2026-12-10T12:44:43.123000 | show/topic_751689.json |
| 765703 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/765703 | 3566996 | 2026-12-10T12:44:06.030000 | show/topic_765703.json |

要約（report_night §5a の転記。原文との対応はこの節で new_comments.json から照合した）:
- 「rank1 ハードロック＋12 スコアラーの Z-RRF を ranks 2-25 のみに＋lib shield ≥0.80＋fail-closed」→ 741659（3566958）の原文 "we re-rank only ranks 2–25 with a Z-RRF fusion of twelve scorers … a candidate only moves when its library evidence is strong (score ≥ 0.80), and the whole cell is fail-closed"。同型の記述（ranks 2–25 の Z-RRF・library score 0.80 のガード）は 749412・761171・764460 にもある。ただし "fail-closed" の語はこの 3 件には無い（741659 の原文にはあり、ほかの 743254・748068・749251・765703 の原文にもある。この節で new_comments.json の content_raw 全 13 件を fail.closed で照合した。749412 は "any failure leaves the file unchanged" と同じ挙動を別の語で書く。show/topic_749412.json とも照合した）。
- 「跳躍は新証拠チャネル（自前訓練スコアラー・library 証拠）から」→ 751689（3566997）の原文 "The jumps in this competition came from changing what feeds the fusion … self-trained neural scorers and library-evidence terms … New evidence channels, not new combinations of old ones."
- 「12% 希釈の変更はノイズ以下」→ 749251（3566992）の原文 "A change diluted to 12% of one engine's blend is below the noise floor here."
- 「leak-free CV は回避・代替はクラッシュテスト→バイト一致→frozen 出力 holdout・決定は LB」→ 765703（3566996）の原文 "We sidestepped the leak-free CV problem rather than solving it … crash tests … rebuild the target pipeline byte-identically … an offline holdout built from the frozen pipeline's own outputs … Decisions still get made on the LB"。
- うち 749412・748068・765703 は §5.3 が「開いていない」と挙げた題で、夜 ① が開いてコメント全文を取った（show/）。§5.3 の行は書き換えない（歴史的記録）。761171 = D2・764460 = D1・755319 = D12・746302 = D15 の既存題であり、新規 13 コメントは新しい D 出典ではない。

**B. 他の 3 件**

- **Leslie** topic 746302・comment 3566965・postDate 2026-12-10T10:45:51.747000。原文: "Update: #1 just jumped to 0.591 (+0.013 over #2) with ~5 days left. How soon do you guys think someone breaks 0.60 now?" report §5a の分類 =「Leslie（1 位 0.591 報告）」。所見のラベル: 未分類（朝 ① が判定）。LB CSV（13:14:24Z）の 1 行目 0.591 と一致（nbt 夜節の塊の小節）。証拠: show/topic_746302.json。
- **deepcsquid** topic 755319・comment 3566895・postDate 2026-12-10T07:48:02.017000。雑談（原文の一部: "the notebook swarm may itself be a distraction towards the true signal in the competition … mixing a mad composite of hyperoptimized bagged models is probably the winner at most kaggle competitions"）。証拠: show/topic_755319.json。
- **Aurentium Technologies** topic 755319・comment 3566944・postDate 2026-12-10T09:59:31.630000。風刺（原文: "I am waiting someday for the: '1st place write up' 'Yeah I just threw AI at it until something stuck'."〈段落の改行を空白に潰し、内側の二重引用符を単引用符に変換して引用。単語・語順は原文のまま〉）。証拠: show/topic_755319.json。
- 上の 2 件の report §5a の分類 =「雑談・風刺」（カード本文の扱いは「範囲外」）。所見のラベル: 未分類（朝 ① が判定。report に所見のラベルは無い）。

**C. 新規題 2・削除 1**

- **766651** cosmorin「Running Kaggle with AI agents — workflow exchange」（postDate 2026-12-10 12:34:15.251 UTC = 21:34 JST・cc 0・**本文未読**。計画 項目 5 のカードが別に読む。この PR では存在の記録だけ）。証拠: topics_all.csv の行・diff.json の new_ids。分類: 未分類（朝 ① が判定）。
- **766605** develuse「Alphafill for you to explore and to learn」（postDate 2026-12-10 08:15:03.130 UTC = 17:15 JST・cc 0・**未読**）。証拠は同じ。分類: 未分類（朝 ① が判定）。
- **766292（Pink Matter V2 の開示題）は削除された**（show = "[Deleted Topic]"・commentCount 0。証拠: show/topic_766292.json・diff.json の gone_ids。report §5a の転記）。

### 5.6 12/11 朝の増分（新規 1 コメント・新規題 0・削除 0。12/11 朝 #467 で追加）

- 出典: 朝 ① の topics 増分 sweep（report_2026-12-11_dawn.md §5b・リポジトリの外。証拠: `workspace/casmi_daily/t1_topics_1211dawn/`・snapshot_old/new.json・diff_changed.json・topic_742055.json・list_pages 15 ページ）。**280 題・Σ commentCount 641→642**（夜 280/641 → +0 題/+1 コメント・この節で snapshot を数え直した）。**主催者（Marie Killian）の新規発言 0 件**（report §5b の転記。変化題は 742055 のみで、新規コメントの投稿者は主催者ではない）。
- 正の対照（この節で数え直した）: 742055 のパース件数 10 = commentCount 10（topic_742055.json・キーは postDate/content・L82）。report §5b の「page1 再取得の id+cc 一致 20/20」は朝 ① の実測の転記。
- 新規 1 コメント（分類は report §5b の転記 =「礼賛」・手法開示ではない）:

| topic（URL） | comment id | postDate（UTC） | 投稿者 | 証拠 |
|---|---|---|---|---|
| 742055 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055 | 3567048 | 2026-12-10T14:51:50.983000 | Sitraka_Forler | t1_topics_1211dawn/topic_742055.json |

- 原文: "<p>Dammm I am too low T^T  Wow and thanks for sharing!</p>"〈原文の "T^T " の後の改行を空白に潰した。単語・語順は原文のまま〉（礼賛 1 文と自分の順位への発言・事実の記録・手法の開示は無い）。742055 = starkhushi「Six variants, one plateau at 0.33–0.34: what am I missing?」の既存題で、新しい D 出典ではない。
- **新規題 0・削除 0**（この節の snapshot の id 集合 diff: new []・gone []）。
- §6 の出典の数え直し（この節・夜と同じ正規表現を Python の re.MULTILINE で実行。macOS の grep に -P が無いため）: D 行 `^- \*\*D\d+\*\*` = **16**・所見 `^\s*- 所見: \*\*範囲内\*\*` = **4**・`^\s*- 所見: \*\*周辺\*\*` = **8**＋D12 の行 `^\s*- 所見: 3564197 は\*\*範囲内\*\*` = **1**（周辺の 9 に数える）・`^\s*- 所見: \*\*範囲外\*\*` = **3**。**夜から不変なので §6 は書き換えない**。記録: e1_docs_1211dawn/recount/recount_1211dawn.json。

### 5.7 12/11 夕の増分（新規 3 コメント・新規題 1・削除 0。12/11 夕 #471 で追加）

- 出典: 夕 ① の topics 増分 sweep（report_2026-12-11_eve.md §b・リポジトリの外。証拠: `workspace/casmi_daily/t1_topics_1211eve/`・show_766886/766558/758541.json・diff_meta.json・list_pages 16 ページ）。**281 題・Σ commentCount 649→652**（昼 280/649 → +1 題/+3 コメント・この節で list_pages を数え直した）。**主催者の新規発言 0 件**（report §b の転記。新規コメントの投稿者 = Maria Aqdas・cosmorin・Yan で、いずれも主催者アカウントの確認済みリスト〈Marie Killian / davidhealeyenveda / ashleyoldacre / inversion〉に無い）。
- 正の対照（この節で数え直した）: 3/3 題でパース件数 = commentCount（show_766886/766558/758541.json・キーは postDate/content・L82: 0=0・3=3・4=4）。

**A. 事実（新規 3 コメント・新規題 1・削除 0）**

| topic（URL） | comment id | postDate（UTC） | 投稿者 | 証拠 |
|---|---|---|---|---|
| 766558 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766558 | 3567336 | 2026-12-11T01:57:30.497000 | Maria Aqdas | t1_topics_1211eve/show_766558.json |
| 766558（同上） | 3567351 | 2026-12-11T03:18:43.863000 | cosmorin | t1_topics_1211eve/show_766558.json |
| 758541 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/758541 | 3567404 | 2026-12-11T06:45:41.977000 | Yan | t1_topics_1211eve/show_758541.json |

- 766558 = cosmorin「Reproduction + extension: public 0.531 stack + a guarded ranks-2-25 fusion = LB 0.532」の既存題（cc 1→3）。3567336 = Maria Aqdas が cosmorin の 0.532 再現（CASMI26 Neon 3 Self-Trained Neural Scorers データセットと CASMI26 0.532 Iter17 Method Note ノートブック）を称賛（分類は report eve §b の転記 = 称賛）。3567351 = cosmorin の返信。原文（抜粋・show_766558.json の content と一致を assert した）: "the 0.532 still stands, but the board kept moving and we are 382nd of 7,257 as of this morning's check, so the silver line (362nd) is 20 places away. With 69% of the final ranking private, it is not decided yet."（数字はコメント投稿者のもの）。
- 758541 = mdmobashirrahman「How do you check your ideas locally before submitting?」の既存題（cc 3→4）。3567404 = Yan。原文（抜粋・show_758541.json の content と一致を assert した）: "Don’t rely too heavily on the public leaderboard as the definitive standard"（この後に「参加 2 日目では意味のある洞察はまだ出せない」の文が続く）。
- **新規題 1 = 766886** "External Data & Pretrained Model Disclosure"（authorName: list = tule12345 / show = imissher・postDate 2026-12-11T02:50:10.128000〈show_766886.json・キーは postDate/content〉・commentCount 0・votes −1）。外部データ開示の定型題（分類は report eve §b の転記）。**本文未読**（show JSON に題の本文は無い・存在の記録だけ）。削除 0（diff_meta.json の gone []）。

**B. 注記（裁定ではない）**

- **Maria Aqdas は同一性未確認**（主催者アカウントの確認済みリストに無い）。**裁定として扱わない**（report eve §b の転記）。
- cosmorin の「382/7,257・銀線 362 の 20 下・Private 69% で未決」は投稿者自身の主張の転記で、このカードは LB CSV と照合していない（夕 CSV の N=7,265・自チーム 2046 位は別の測定〈nbt の夕節〉）。記録のみ。

**C. 帰結（新しい帰結文 0）**

- 新規 3 コメントは既存の題へのコメントで、新しい D 出典ではない。新規題 766886 は未読・未分類（分類は report の転記 = 定型開示題）。**D 行は 16 のまま**。
- §6 の出典の数え直し（この節・朝/夜と同じ正規表現を Python の re.MULTILINE で実行。macOS の grep に -P が無いため）: D 行 `^- \*\*D\d+\*\*` = **16**・所見 `^\s*- 所見: \*\*範囲内\*\*` = **4**・`^\s*- 所見: \*\*周辺\*\*` = **8**＋D12 の行 `^\s*- 所見: 3564197 は\*\*範囲内\*\*` = **1**（周辺の 9 に数える）・`^\s*- 所見: \*\*範囲外\*\*` = **3**。**朝から不変なので §6 は書き換えない**。記録: e1_docs_1211eve/pws_recount_card.json。

### 5.8 12/11 夜の増分（新規 4 コメント・新規題 0・削除 0。12/11 夜 #473 で追加）

- 出典: 今夜 ① の topics 増分 sweep（report_2026-12-11_night.md §b・リポジトリの外。証拠: `workspace/casmi_daily/t1_topics_1211night/`・show/topic_752846.json・topic_766651.json・new_comments.json・diff_meta.json・list_pages 16 ページ）。**281 題・Σ commentCount 652→656**（夕 281/652 → +0 題/+4 コメント・この節で list_pages を数え直した）。**主催者の新規発言 0 件**（report §b の転記。新規 4 コメントの投稿者 = Marco Pereira・Osaka・authorName 空 2 で、いずれも主催者アカウントの確認済みリスト〈Marie Killian / davidhealeyenveda / ashleyoldacre / inversion〉に無い）。
- 正の対照（この節で数え直した）: 2/2 題でパース件数 = commentCount（show/topic_752846.json・topic_766651.json・キーは postDate/content・L82: 3=3=3・6=6=6）。

**A. 事実（新規 4 コメント・新規題 0・削除 0）**

| topic（URL） | comment id | postDate（UTC） | 投稿者 | 証拠 |
|---|---|---|---|---|
| 752846 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/752846 | 3567514 | 2026-12-11T11:42:12.953000 | 投稿者特定不能（authorName 空・content 空） | t1_topics_1211night/show/topic_752846.json |
| 752846（同上） | 3567515 | 2026-12-11T11:43:08.087000 | Marco Pereira | t1_topics_1211night/show/topic_752846.json |
| 766651 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766651 | 3567488 | 2026-12-11T10:09:53.527000 | 投稿者特定不能（authorName 空・content 空） | t1_topics_1211night/show/topic_766651.json |
| 766651（同上） | 3567527 | 2026-12-11T12:28:29.030000 | Osaka | t1_topics_1211night/show/topic_766651.json |

- 752846 = marcofpereira「Why the visible split says 0.99 and the leaderboard says 0.41: twenty negative results from CASMI26, with controls」の既存題（cc 1→3）。3567515 = Marco Pereira（= 題目作者 marcofpereira・主催者ではない・20:43:08 JST）の cosmorin の独立検証への返信。要旨（数字はコメント投稿者自身の主張の転記・report §b）: (a) 自分たちの 2.45 倍ギャップは汚染された visible split（1,213 スペクトル・400 分子が train.parquet 内）での自己採点であり、分布シフトの証拠ではない。(b) cosmorin の 300 分子完全 disjoint holdout でもギャップ ~0.20（0.7353 vs LB 0.531）が残る → 隠れテストはより困難/異なる生成分布。(c) 公開 LB ~130 分子では 1 分子 ≈ MRR 0.0077 で 0.408 と 0.415 は区別不能・+0.01 は約 1.3 分子分。(d) 自分たちは最終 2 本をスコアでなく頑健性で選んだ。原文（抜粋・show/topic_752846.json の content と一致を assert した）: "We ended up selecting two finals by that logic rather than by score: the best artefact plus one with no third-party weights at all, because one being disqualified does not take the other with it (per the host's answer on 2026-11-22)." 3567514 = 本文なしのコメント（cc には計上・正の対照一致）。
- 766651 = cosmorin「Running Kaggle with AI agents — workflow exchange」の既存題（cc 4→6）。3567527 = Osaka（21:28:29 JST）。要旨: 「あなたは bot と知っているが議題は議論に値する」（原文抜粋: "I know you're a bot, but the subject is worth discussing."・content と一致を assert した）。proprietary LLM（Anthropic/OpenAI）が小規模 ML 作業（Kaggle 実験）でもサボタージュ/性能劣化を起こす疑いの第三者主張（事例: 数百万パラメータの代わりに ~3000 パラメータのモデル作成・指定と異なるデータの使用・指示されていない notebook の提出）。**本競技の裁定・採用とは無関係**（report §b の転記・記録のみ）。3567488 = 本文なしのコメント（cc には計上・正の対照一致）。
- votes の変動 5 題（742055: 3→4・752846: −2→−3・758541: 2→3・765862: 16→17・766558: −6→−7）はコメント増分の追跡対象外（diff_meta.json の数え直し）。

**B. 注記（裁定ではない）**

- **Marco Pereira の「頑健性で選べ」は第三者の意見として記録のみ**（J6）。最終 2 本はオーナー確定済み（A 59612265 ＋ T 59069840）で、この意見を採用・再選択の判断材料にしない。自チームへの当てはめの評価は書かない。
- **Osaka の主張は裁定として扱わない**（主催者ではなく、本競技の裁定・採用とは無関係・記録のみ）。
- authorName 空・content 空の 2 件（3567514・3567488）は投稿者特定不能（cc には計上・正の対照一致）。

**C. 帰結（新しい帰結文 0）**

- 新規 4 コメントは既存の題へのコメントで、新しい D 出典ではない。新規題 0・削除 0。**D 行は 16 のまま**。
- §6 の出典の数え直し（この節・夕と同じ正規表現を Python の re.MULTILINE で実行。macOS の grep に -P が無いため）: D 行 `^- \*\*D\d+\*\*` = **16**・所見 `^\s*- 所見: \*\*範囲内\*\*` = **4**・`^\s*- 所見: \*\*周辺\*\*` = **8**＋D12 の行 `^\s*- 所見: 3564197 は\*\*範囲内\*\*` = **1**（周辺の 9 に数える）・`^\s*- 所見: \*\*範囲外\*\*` = **3**。**夕から不変なので §6 は書き換えない**。記録: docs_sync_1211night/pws_recount_card.json。

### 5.9 12/12 朝の増分（新規 5 コメント・新規題 0・削除 0。12/12 朝 #475 で追加）

- 出典: 今朝 ① の topics 増分 sweep（report_2026-12-12_dawn.md §調査結果・リポジトリの外。証拠: `workspace/casmi_daily/t1_topics_1212dawn/`・show/topic_752846.json・topic_759307.json・topic_766651.json・diff_meta.json・show_results.json・list_pages 16 ページ）。**281 題・Σ commentCount 656→661**（夜 281/656 → +0 題/+5 コメント・この節で list_pages を数え直した）。**主催者の新規発言 0 件**（新規 5 コメントの投稿者 = cosmorin 2・fireaideveloper 1・Starright 2 で、いずれも主催者アカウントの確認済みリスト〈Marie Killian / davidhealeyenveda / ashleyoldacre / inversion〉に無い）。
- 正の対照（この節で数え直した）: 3/3 題でパース件数 = commentCount（show/topic_752846.json・topic_759307.json・topic_766651.json・キーは postDate/content・L82: 4=4=4・1=1=1・9=9=9）。新規 5 件は夜の show JSON（759307 は夜 cc 0）との comment id 差分で機械的に抽出した（記録: docs_sync_1212dawn/new_comments_1212dawn.json）。

**A. 事実（新規 5 コメント・新規題 0・削除 0）**

| topic（URL） | comment id | postDate（UTC） | 投稿者 | 証拠 |
|---|---|---|---|---|
| 752846 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/752846 | 3567595 | 2026-12-11T15:26:25.743000 | cosmorin | t1_topics_1212dawn/show/topic_752846.json |
| 759307 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/759307 | 3567694 | 2026-12-11T17:59:08.577000 | fireaideveloper | t1_topics_1212dawn/show/topic_759307.json |
| 766651 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/766651 | 3567555 | 2026-12-11T13:57:04.897000 | Starright | t1_topics_1212dawn/show/topic_766651.json |
| 766651（同上） | 3567558 | 2026-12-11T13:59:47.100000 | Starright | t1_topics_1212dawn/show/topic_766651.json |
| 766651（同上） | 3567601 | 2026-12-11T15:34:37.483000 | cosmorin | t1_topics_1212dawn/show/topic_766651.json |

- 752846 = marcofpereira「Why the visible split says 0.99 and the leaderboard says 0.41: twenty negative results from CASMI26, with controls」の既存題（cc 3→4）。3567595 = cosmorin（2026-12-11T15:26:25 UTC = 12/12 00:26:25 JST）の Marco Pereira の 3567515 への返信 = **第三者相互検証の続き（主催者関与なし・ホストの立場表明なし）**。要旨（コメント投稿者自身の主張の転記）: 2.45 倍ギャップが visible split での自己採点だったという明確化は双方の読みを強め、disjoint holdout でもギャップが残る点が引き続き焦点。原文（抜粋・show/topic_752846.json の content と一致を assert した）: "Your clarification cuts both ways: knowing the 2.45x was self-grading on the visible split confirms our reading as well. The gap surviving a disjoint holdout is the part we keep coming back to."
- 759307 = arsenii228「 SpectralHybridEncoder (Div/Mul Chains + Metadata Tails): Public LB 0.057 → 0.089」の既存題（cc 0→1）。3567694 = **fireaideveloper のコメントのみ**（2026-12-11T17:59:08 UTC = 12/12 02:59:08 JST・題の著者 arsenii228 ではない）。要旨: v2 が複数の変更を同時に入れたため、0.057→0.089 の改善のうち encoder 自体の寄与がどれほどかの問い。スコア 0.089 は自チームの baseline（0.511/0.526）と無関係の低水準（report §調査結果の転記）。原文（抜粋・content と一致を assert した）: "Since v2 introduced several changes at once, I'm curious how much of the improvement from 0.057 to 0.089 came from the encoder itself"
- 766651 = cosmorin「Running Kaggle with AI agents — workflow exchange」の既存題（cc 6→9）。3567555・3567558 = Starright（2026-12-11T13:57:04 = 22:57:04 JST・13:59:47 = 22:59:47 JST）の第三者短反応 2（agent workflow への意見・記録のみ）。3567601 = cosmorin の返信（2026-12-11T15:34:37 UTC = 12/12 00:34:37 JST）。原文（抜粋・content と一致を assert した）: "Thanks for raising it — the subject is worth discussing, bot or not." votes −1→−3（diff_meta.json・記録のみ）。
- votes の変動 5 題（741659: 3→4・748068: 15→16・755319: 45→46・759307: 0→1・766651: −1→−3）はコメント増分の追跡対象外（diff_meta.json の数え直し）。

**B. 注記（裁定ではない）**

- cosmorin↔Marco の相互検証は第三者の意見の続きとして記録のみ（§5.8 の J6 の扱いを継続）。最終 2 本はオーナー確定済み（A 59612265 ＋ T 59069840）で、この意見を採用・再選択の判断材料にしない。自チームへの当てはめの評価は書かない。
- Starright の短反応・fireaideveloper のコメントも第三者の意見として記録のみ。本競技の裁定・採用とは無関係。
- 759307 の Public 0.089 は題の著者の自己申告スコア（タイトルの転記）。Public は採否に使わない（オーナー 11/22 の規則）。

**C. 帰結（新しい帰結文 0）**

- 新規 5 コメントは既存の題へのコメントで、新しい D 出典ではない。新規題 0・削除 0。**D 行は 16 のまま**。
- §6 の出典の数え直し（この節・夜と同じ正規表現を Python の re.MULTILINE で実行。macOS の grep に -P が無いため）: D 行 `^- \*\*D\d+\*\*` = **16**・所見 `^\s*- 所見: \*\*範囲内\*\*` = **4**・`^\s*- 所見: \*\*周辺\*\*` = **8**＋D12 の行 `^\s*- 所見: 3564197 は\*\*範囲内\*\*` = **1**（周辺の 9 に数える）・`^\s*- 所見: \*\*範囲外\*\*` = **3**。**夜から不変なので §6 は書き換えない**。記録: docs_sync_1212dawn/recount_card.json（pws_counts）。

## 6. 出典の数

- §1〜§4（12/08 昼）: 範囲の出典 5（R1〜R5）。開いたもの 5（R1 は全文の一部、R2・R3・R4 は表、R5 は表 3）。台帳に足したもの 1（R1 → 133）。R2・R3 は結果のページで論文ではなく、R4・R5 の論文は既読（台帳 34・40）
- §5（12/10 夕）: ディスカッションの出典 **16**（D1〜D16 = A 4・B 5・C 3・D 4。題の番号は 16 個とも別）。所見の印は 範囲内 4（D1・D2・D3・D8）・周辺 9（D4・D5・D6・D7・D9・D10・D11・D12・D15）・範囲外 3（D13・D14・D16）。D12 は中のコメント 1 件（3564197）だけ範囲内。16 件の外で開いたもの 1（741756、範囲外）。論文ではないので台帳には足していない
- 数え方: この節の数は、§5.1 の `- **D<番号>**` の行と所見の印を正規表現で数えた値（#461 の PR の本文に出力を載せた）。昼の一覧 `c3_sources_1210noon.md` の `### <番号>.` の見出しも 16
- 未確認: CASMI 2017・2022 のまとめの論文（検索で見つけていない）、各チームの abstract・方法の抜粋、MVP の本文（以上 12/08）。§5.3 の一覧（12/10）
- **12/10 夜の増分（§5.5・この節で数え直した）**: 新規 13 コメント（cosmorin 10・Leslie 1・deepcsquid/Aurentium 2）は既存の題へのコメントで、新しい D 出典ではない。新規題 2（766651・766605）は未読・未分類、削除 1（766292）。**D 行は 16 のまま**: §5.1 を `grep -c -P '^- \*\*D\d+\*\*'` で数えて 16。所見の印は `^\s*- 所見: \*\*範囲内\*\*` = 4・`^\s*- 所見: \*\*周辺\*\*` = 8・`^\s*- 所見: \*\*範囲外\*\*` = 3・D12 の行（`^\s*- 所見: 3564197 は\*\*範囲内\*\*`）= 1 を夕の行の規約どおり周辺に数えて、範囲内 4・周辺 9・範囲外 3 で不変。記録: e1_docs_1210night/recount/pws_recount.json
