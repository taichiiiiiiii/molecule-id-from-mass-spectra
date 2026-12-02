# c3（正解がプールに無い型）の候補生成に使える論文と公開コード

Issue #367（親 #3）。計画 `plan_2026-12-02_night.md` 項目 2（F2、日報 Q4 の続き）。関連: #311・#352（TC の照会 fold CV で c3 の正解が候補に入るのは 12.4%、入らない分が 0.876。`report_2026-12-02_night.md` Q1）、項目 3（c3 の取りこぼしを TC の生成器の段ごとに分ける。別のカード・別の Issue）。

**この文書では何も測っていない。** 数字はすべて出典の著者のもので、こちらの測定ではない。候補源は作っていない。作るのは項目 3 の分解の結果を見て、事前登録とレビューを済ませてから。

## 0. 既読の確認（手順 1）

2026-12-03 00:05 JST に `git grep -l -i` を origin/main と開いている PR の全ブランチの `docs/` にかけた（MINE は語の一部〈determine など〉に当たるので、無いことは `-w` で確かめた）。

- BioTransformer、MINE、ModiFinder、V66AG、`ANALOG_MODE`、SMIRKS、RetroRules、"reaction rule": どこにも無い（未読）
- MS2Query: 既読（`neighbour-reference-features.md`、`ranker-input-features.md`、`neighbour-density-transfer.md`、`cross-instrument-matching.md`、`isomer-evidence-features.md`、`docs/experiments/experiments.csv`。ここまで main）と、開いている PR #357 のブランチ `research/356-stage3-relative-features` の `stage3-candidate-relative-features.md`。今回は開いていない。近傍の検索の段で既読の記録を引く
- GEMS / DiffMS: 既読（`gems-isomer-search.md`、#131）。今回は開いていない
- analog-edit（11 月の自前の編集の生成器の却下）: `headroom.md` などにある。スキルの記録では到達 約 50%、1 位 約 3%（漏れの無い fold 0 の z）で却下

## 1. 項目 3 の段と、いまの TC の生成器（読んだコード）

項目 3 の段の定義（`plan_2026-12-02_night.md` 項目 3 手順 1 のまま）: (E) 生成の候補が 0 件 / (A) 正解が候補に入った / (B)・(B′) 近い構造が生成の親にある＝**編集が足りない** / (C) 近い構造が近傍にあるが親に選ばれていない＝**親の選び方** / (D) 近い構造が近傍にも親にも無い＝**近傍の検索**。

TC の段 1 の生成器は、`pollers/s1local/a/work/analysis/` にある TC の写し（ローカル MPS の段 1 で使ったもの。Kaggle の dataset の版とバイト一致かは確かめていない）で読んだ。**ctx を作ったのは v1 エンジン** `v1fe/code/casmi/`（`fe_v4/simulate_v1ctx.py` sha256 `11948e11…` の 1〜20 行目が `v1fe/code` を sys.path の先頭に入れ、`casmi.__file__` がその下にあることを assert する）。読んだのは `v1fe/code/casmi/derive.py` sha256 `7c1e8c3a…`、`engine.py` sha256 `d914bf9d…`、`library.py` sha256 `21ee24de…`。同じ写しにある新しい版 `engine_v6/code/casmi/`（`derive.py` sha256 `301d3713…`）は ctx に使われていない（独立レビューの指摘で直した。レビュー役は s1full_k0 の ctx 46 個・967 照会の `combo_gen` を数え、v6 にだけある変換は 1 回も出ないことを確かめた）。

- 段 1 の設定: `simulate_v1ctx.py` の 2 行目「moderate generation (EngineCfg(generate=True))」。v1 の `EngineCfg` の既定値（`engine.py` l.43〜47）が `gen_n_analog=6, gen_min_sim=0.3, gen_max_per_parent=60, gen_max_total=150, gen_tol_da=0.004`
- 近傍の検索（`Engine.analogs`、v1 `engine.py` l.127〜171）: 代表スペクトルのうち質量が target ± `analog_win`（200 Da、v1 `library.py` l.23）にあるものを、前駆体の差だけずらして照合する。構造ごとの最大値で上位 `n_analog`=100 件（ctx の `an_sid`・`an_sim`・`an_shift`）
- 親の選び方（`Engine.generate`、v1 `engine.py` l.173〜）: 近傍のうち sim ≥ 0.3 の**上位 6 件だけ**が親。v1 にはプールから親を選ぶ道（v6 の `pool_parents`）は無い
- 編集（v1 `derive.py`）: 反応 SMARTS で書いた変換 46 種類（除去 14〈demethyl_O・dehexose など〉、残り 32 は付加と酸化還元〈hydrogenate_CO・oxidize_CHOH・dehydrogenate を含む〉）を、1 段か 2 段の組み合わせで、質量の差が tol（max(0.004 Da, 10 ppm)）以内のものだけ当てる。delta ≈ 0 のときは「外して付ける」組で同じ質量の位置異性体も作る（`allow_isomerisation=True` が既定、docstring に明記）。**打ち切りが多い**: 1 段目は 1 つの変換で 32 個、2 段目は 16 個、各段 24 分子まで、反応の適用は親あたり 800 回、親あたり 60 個、照会あたり 150 個。組み合わせは `_TRANSFORMS` の書かれた順に試すので、打ち切りに当たると後ろの変換・後ろの位置の生成物は出ない（v1 `derive.py` l.131〜162）
- v6 の `derive.py` は 71 種類で、v1 に無い 26 種類（keto_CH2・deketo・hydrate_CC・dehydrate_OH・isovaleryl_O・tigloyl_O・glcnac_O・hexose_N・phospho_O・geranyl_c・decaffeoyl ほか）を持つ（v1 にだけあるのは dehexose2）。**TC 自身の新しい版の表は、そのまま「編集の追加」の第一候補になる**（自前のリポジトリの外の写しだが、TC のコードと同じ出どころ。ライセンスは `rules-and-deps.md` の TC の扱いに従う）

つまり、(B) の「編集が足りない」には「変換の種類が無い」と「打ち切りで出なかった」の 2 つが混ざる。項目 3 の分解の後に、(B) の中をこの 2 つに分けると、下の手法のどれが効くかが決まる（提案。項目 3 の定義は変えない）。

## 2. 開いて読んだ出典

### 2.1 V66AG の ANALOG チャネル（公開ノートのコード）【開いて読んだ】

- 出典: josepedrosolano/casmi26-v66ag（https://www.kaggle.com/code/josepedrosolano/casmi26-v66ag 、`kaggle kernels pull -m` で 12/02 に取得した .ipynb sha256 `e9e35c49…`）のセル 30（sha256 `4298fb40…`）。セル 30 が読む `analog_core.py`・`analog_gen.py`・`analog_ranker3.txt` などは V66AG の `dataset_sources` に名前が無い（metadata の先頭が空文字の `""`）。中身は、写しのノート mizeroluckygall/casmi26-v66ag-analog-channel のセル 45 に「V66AG の Output に公開されたファイル」として base85＋lzma で埋め込まれていて、セルの sha256 照合が通った: `analog_core.py` `ea75f345…`、`analog_gen.py` `32b323a0…`、`analog_ranker3.txt` `83ee5eab…`
- 中身（コードで確かめた）:
  - 近傍の検索（`analog_core.neighbours`）: 照会のスペクトル（上位 30 ピーク、平方根の強度）を、同じ付加イオンのライブラリのスペクトルのうち「前駆体の差が、編集の 1〜2 段の組み合わせの質量のどれか ± 0.012 Da」のものと、modified cosine（0.02 Da、ずれありとずれなしのピークの両方を貪欲に対応づける）で照らす。点 ≥ 0.5 かつ対応ピーク ≥ 4、構造ごとの最大で上位 8 件。ライブラリから enveda-180 を除く
  - 編集（`analog_gen.py`）: 付加 20・除去 18・二重結合 4（±H2、±H2O）・特殊 4（カルボニルの還元と酸化、鎖への CH2 の挿入と削除）。2 段まで、1 段 400 個まで。同じ基の「付けて外す」組（+X/−X）を 2 段で許す（`MOVABLE`、同じ質量の位置異性体。質量の和が 0 なので delta ≈ 0 のときだけ）。TC v1 も delta ≈ 0 で同じことをする（§1）。カルボニルの還元と酸化も TC v1 にある（hydrogenate_CO・oxidize_CHOH）。**TC v1 に無いとはっきり言えるのは鎖への CH2 の挿入と削除**（表どうしの全比較はしていない）
  - 並べ方: LightGBM（`analog_ranker3.txt`、作者の説明では「保留したライブラリの分子で学習」）。特徴は近傍の点・段数・断片の説明（`frag_rescore`）・FPNet A+B と fold 0 の z
  - 公開版は `ANALOG_MODE = 'dump'`（セル 30 の 17 行目）で、提出の並びは変えない（日報 Q3 の記録どおり）
- 効く段: 近傍の検索（D）と編集（B）。特に「前駆体の差を編集の質量に限ってから modified cosine」は、TC の ±200 Da の全体の照合と違う探し方
- ライセンス・再現性: Kaggle で公開されたコードは規則 3.6.b で OSI ライセンスとみなされ、ライセンス表示の無い公開 dataset の中のコードも同じ扱い（host の答え 761272、`rules-and-deps.md` の読み）。V66AG のページのライセンス表示は未確認。**`analog_ranker3.txt` は使えない**: 学習に使ったライブラリの分子が TC の照会の正解を含みうる（漏れ）うえ、FPNet A+B は train 全部を見ている。使うなら生成の規則（`analog_gen.py` の編集の表）を参考に自前で書き、並べ方は自前の fold-safe な点（`z_m` の fz）にする
- 計算量: 作者の時間の記録はセル 30 に無い（`ANALOG_MAX_HOURS = 6.5` の上限だけ）。近傍の検索は照会あたり Δ の数（`all_deltas()`、編集 46 種類の 1〜2 段の組み合わせで最大 46 + 46·47/2 = 1,127 通り、丸めで重なる分を除く前）× 窓の中のスペクトル数の modified cosine。生成は近傍 8 件 × 一致する経路の数

### 2.2 mathleteutd の「linked-neighbour analogues」（公開ノートのコード）【開いて読んだ】

- 出典: mathleteutd/casmi26-virtual-nps-neighbour-analogues（12/02 に pull 済みの .ipynb の最後のセル、sha256 `e5b1e1aa…`）。中身は ishankarnick の 0.512 版の写しに最後の 1 セルを足したもの（セル 0 の説明）
- 中身: テストの分子どうしを N-1c の規則（modified cosine ≥ 0.6、ピーク ≥ 6）で結び、片方の 1 位がライブラリ一致 ≥ 0.825 なら、その答えに 1 段の編集（反応 SMARTS 16 種類。「virtual tier の変換の表の 1 段の編集」とある: ±CH3〈O・N・c〉、±OH、±アセチル、±ヘキソース、±デオキシヘキソース、±H2）を当て、相手の前駆体に 10 ppm で合う生成物を最大 2 個、3 位に入れる
- 著者の数字（未確認）: 「ラベルつきの天然物 234 分子で、結ばれた隣の答えの 1 段の編集が正解に届いたのは 11%、合成のスクリーニング分子では 0%」
- 効く段: 親の選び方（C）の別の道。親を「ライブラリの近傍」ではなく「確信度の高い**テストの**隣の分子の答え」から取る。c3 の照会では親が隠れたテストの分子なので、TC の照会 fold CV では「同じ fold の別の照会」で模すことになる（下の §4.4）
- ライセンス・再現性: 2.1 と同じ（3.6.b）。学習した部品は無い（規則だけ）ので漏れは無い。ただし親の答えの確信度（ライブラリ一致 ≥ 0.825）の判定に使うライブラリから、その照会の正解の参照を隠す必要がある
- 計算量: 編集は 1 段・16 種類だけで、親 1 つにつき RDKit の反応 16 回（軽い）。重いのは分子どうしの結びつけ（modified cosine の総当たり）で、照会数の 2 乗に比例する。テストの約 400 分子なら約 8 万組、TC の c3 照会 3,527 件どうしなら 6,218,101 組（3,527·3,526/2。時間は未測定。同じ fold の中に限ればもっと少ない）

### 2.3 ModiFinder（修飾の位置の推定）【開いて読んだ】

- 出典: Zare Shahneh MR, Strobel M, … Wang M. "ModiFinder: Tandem Mass Spectral Alignment Enables Structural Modification Site Localization." *J. Am. Soc. Mass Spectrom.* 35(11):2564–2578 (2024). DOI 10.1021/jasms.4c00061。本文は PMC11540723（author manuscript）を 12/03 に読んだ。コード https://github.com/Wang-Bioinformatics-Lab/ModiFinder_base
- 要点（本文から）:
  - 既知の構造とそのスペクトル、未知（1 か所だけ修飾された類縁体）のスペクトルを GNPS の整列（ずれありとずれなしの対応、＝modified cosine の整列）で合わせ、**前駆体の差だけずれたピーク**の部分構造の原子に点を足し、ずれないピークの部分構造の原子から点を引いて、原子ごとの「修飾の位置らしさ」を出す
  - 部分構造の割り当ては MAGMa の組み合わせ断片化（既定の深さ 2）。深さを上げると割り当ての曖昧さが増え、MF-R は下がる
  - 評価: 4 つのライブラリから作った、同じ付加イオン [M+H]+・同じ装置の「1 か所だけ違う」ペア 12,909 組。ずれたピークが部分構造で説明できるものに絞ると 8,033 組（62%）。指標 Average-distance で MF-R はランダムより +0.181（Fig. 3A）、ランダム（RC）より良いのは 81% の組（RD に対して 80%、SI Fig. SI-3A）。正解の位置を知る上限（MF-O）は 0.652、MF-R は 0.625
  - 限界: 修飾が 1 か所の場合だけ（modified cosine の整列のため）。ずれたピークが少ないと位置を絞れない。MAGMa は重原子の転位を扱わない
- 効く段: 編集（B）の**打ち切りの順番**と、親の選び方（C）。TC の `derive.py` は位置を書かれた順に試し、打ち切りに当たる（§1）。親と照会のスペクトルの整列から原子ごとの位置らしさを出し、その順に編集の位置を試せば、同じ打ち切りの量で正解の位置が残りやすくなる（仮説、未測定）。親の候補が複数あるとき「ずれたピークが説明できる親」を優先する使い方もある
- ライセンス・再現性: **コードは使えない**。`LICENSE.md` は「Academic Software License © 2024 UCR」で、学術・非営利の研究目的に限る（GitHub API で 12/03 に確認）。規則 3.6.c（OSI で商用利用を制限しないもの）に合わない。使うなら論文の考え方だけを自前で書く（ずれたピーク／ずれないピーク × 部分構造の原子の加点と減点）。断片化は自前の MetFrag-lite（既存）で代える。論文の本文のライセンスは PMC の表示で「TDM」（読むのは可、文の転載はしない）
- 計算量: 論文に時間の数字は無い（読んだ範囲）。親 1 つにつき断片化 1 回（深さ 2）と整列 1 回。照会あたり親 6 件なら 6 回。こちらの MetFrag-lite の既存の測定（5 holdout で 228 s・5.49 GiB、スキルの記録）から、同じ程度と推定（未測定）

### 2.4 MINE（BNICE の反応規則による代謝物の予測 DB）【開いて読んだ】

- 出典: Jeffryes JG, Colastani RL, Elbadawi-Sidhu M, Kind T, Niehaus TD, Broadbelt LJ, Hanson AD, Fiehn O, Tyo KEJ, Henry CS. "MINEs: open access databases of computationally predicted enzyme promiscuity products for untargeted metabolomics." *J. Cheminform.* 7:44 (2015). DOI 10.1186/s13321-015-0087-1。本文 PMC4550642（CC BY 4.0）を Europe PMC の全文 XML で読んだ。コード https://github.com/tyo-nu/MINE-Database（pickaxe）
- 要点（本文から）:
  - EC 分類に沿って手で整えた反応規則（BNICE）を、KEGG・YMDB・EcoCyc の化合物に当てて予測の化合物を作る。KEGG 13,307 → 571,368 化合物（43 倍）、うち PubChem にあるのは 6.99%（Table 1）
  - KEGG MINE の化合物は NP-likeness の平均が 0.98 で、KEGG 0.77、PubChem の無作為 50 万 −0.52 より天然物らしい（Fig. 3。KEGG MINE の値で、MINE 全般の値ではない）
  - MassBank の 667 化合物を前駆体の質量 2 mDa で引くと、KEGG だけで 84.5%、KEGG MINE で +14%（計 98.6%）に構造の候補が出る。候補数の中央値は MINE 46、PubChem 1,715（Table 2 の周りの本文）
  - 規則は反応物の部分構造を書くだけで、起こりやすさは計算しない
- コードと規則（GitHub で確かめた）: リポジトリは MIT（README のバッジ・GitHub API）。`minedatabase/data/original_rules/EnzymaticReactionRules.tsv` 250 規則（BNICE の元の規則）、`minedatabase/data/metacyc_rules/metacyc_generalized_rules.tsv` 1,224 規則（MetaCyc から作った一般化の規則）。規則は補助の反応物（coreactant、例 `cpd00003`）を含む多分子の SMARTS で、`pickaxe` がその表と一緒に当てる
- 効く段: 編集（B）の「変換の種類が無い」側。TC の v1 の 46 種類（v6 は 71 種類）・V66AG の 46 種類に無い変換（酸化還元・異性化・環の開閉など、EC の幅）を、前駆体の差に合う規則だけに絞って足せる
- ライセンス・再現性: コード（pickaxe）は MIT で 3.6.c に合う。規則の表のうち MetaCyc 由来のもの（1,224）は、MetaCyc 自体の利用条件を引き継ぐかを確かめていない（**未確認**。確かめるまでは BNICE の元の 250 規則だけを候補にする）。MINE の DB（予測された化合物の一覧）は「非商用は制限なし」と本文にあるので、DB をそのまま候補源にするのは規則 2.6 の外部データとしては可の見込み（750330 の host の答え: 非商用のオープンなデータは可。こちらの読み）、ただしサイト http://minedatabase.mcs.anl.gov が今も動くかは未確認
- 計算量: 規則の数が多い（250〜1,224）。前駆体の差に合う規則（補助の反応物の質量を足し引きした差）だけを当てれば、照会あたりの適用は数個〜数十個に絞れる見込み（推定、未測定）。多分子の SMARTS は RDKit の `RunReactants` で 1 分子＋補助分子として当てる必要があり、TC の `derive.py` の 1 分子の形にはそのまま入らない

### 2.5 BioTransformer 3.0【開いて読んだ】

- 出典: Wishart DS, Tian S, Allen D, Oler E, Peters H, Lui VW, Gautam V, Djoumbou-Feunang Y, Greiner R, Metz TO. "BioTransformer 3.0—a web server for accurately predicting metabolic transformation products." *Nucleic Acids Res.* 50(W1):W115–W123 (2022). DOI 10.1093/nar/gkac313。本文 PMC9252798（CC BY 4.0）を Europe PMC の全文 XML で読んだ
- 要点（本文から）:
  - 予測の種類は 8 つ（CYP450 の第 I 相、EC に基づく反応、第 II 相〈グルクロン酸・硫酸・グリシン抱合・N-アセチル化・グルタチオンなど〉、ヒトの腸内細菌、環境の微生物、その組み合わせ AllHuman・SuperBio・MultiBio）。反応の繰り返しは 1〜3 回
  - CYP450 は旧来の SMIRKS の規則（速いが過剰に予測する）と機械学習の CyProduct（慎重で正確）を選べる。比較は 68 の基質で Jaccard（Table 1）
  - 3.0 で 17 の SMIRKS を直し、15 を足した。分子量 < 1500 Da の有機分子が対象。計算は多くが 1 分以内、繰り返しの多いもの・大きい分子は最大 30 分（web サーバの説明）
  - 本体は Java。コマンドラインの JAR を配っている
- 効く段: 編集（B）の種類。ただし対象はヒト・微生物の**分解・抱合の代謝**で、天然物の**生合成**の類縁体（配糖化・アシル化・プレニル化の位置違い）とは向きが違う。c3 の正解（植物などの天然物）に届く変換は、TC と V66AG の表にすでにあるもの（水酸化・メチル化・配糖化・硫酸化）と重なる部分が大きいと見込む（推定）
- ライセンス・再現性: GitHub の Wishartlab-openscience/Biotransformer の README（検索結果の要約で読んだ。リポジトリ本体は開いていない）は「GNU LGPL version 3」と書きつつ「商用目的の利用と再配布には著者の明示の許可が要る」と書き、環境の微生物のモジュールは enviPath のデータ（CC BY-NC-SA 4.0）を使う。**商用の制限があるので 3.6.c に合わない扱いにする**（コードは使わない）。Kaggle のカーネルで Java が動くかも未確認。使うなら変換の種類の一覧を参考に、自前の SMARTS で書く
- 計算量: 1 分子あたり 1 分前後（web サーバの説明）。照会あたり親 6 件 × 3,527 照会では数十時間になりうる（推定）。規則を前駆体の差で絞らない作りなので、そのままでは重い

## 3. 手法と段の対応（まとめ）

- **編集の追加（項目 3 の B・B′）**
  - 種類が無い場合: TC v6 の表にあって v1 に無い 26 種類（同じ出どころで、まず試せる）＞ MINE の BNICE 250 規則（MIT、前駆体の差で絞る）＞ V66AG の表にあって TC に無いもの（鎖への CH2 の挿入・削除）＞ BioTransformer の種類（参考だけ）
  - 打ち切りで出なかった場合: ModiFinder の考え方（ずれたピークで位置を順位づけ）で、打ち切りの前に試す位置の順番を決める。または生成物を fz（`z_m`）で並べてから打ち切る（自前の案。ModiFinder とは別の道）
- **親の選び方（C）**
  - いまは近傍の sim の上位 6 件・sim ≥ 0.3。ModiFinder の「ずれたピークが説明できるか」を親の点に足す案、mathleteutd の「確信度の高い隣の照会の答えを親にする」案、TC v6 の `pool_parents`（FPNet の点でプールから親を選ぶ。v1 には無い）を足す案
- **近傍の検索（D）**
  - V66AG の「前駆体の差を編集の質量に限ってから modified cosine、対応ピーク ≥ 4」。MS2Query（既読、`neighbour-reference-features.md`）の「近傍の構造の参照の平均」は並べ方の特徴で、検索そのものではない
  - MINE の DB を「ライブラリに無い構造の候補源」として前駆体の質量で引く道は、近傍を経ない別の候補源（KEGG 由来なので、照会の正解との重なりを先に数える。スキルの pitfall「プールとの重なりを先に数える」と同じ）
- **(E) 生成が 0 件**: この文書の手法では直らない。原因（sim ≥ 0.3 の近傍が無い、前駆体の差に合う組み合わせが無い）の分解が先

## 4. 測り方（どの手法にも同じ。事前登録の下書きの材料で、この項目では測らない）

### 4.1 TC の c3 照会での到達と fz の順位

- 対象: TC の照会 fold の c3 照会（k0・k1 の 4 シャード。#352 の判定の記録では 3,527 照会、c-7339925942）。ctx（`outputs/local_eval/s1full_k0/ctx/out/sim1x/ctx/ctx_s*_c*.pkl`、k1 は `outputs/local_eval/s1full_k1/out/sim1x/ctx/`）の `an_sid`・`an_sim`・`an_shift`・`parent_gen`・`key_gen`・`z_m` を使う
- 到達: 生成した候補の canonical key（と同じ canonical key の別名すべて）に正解が入る照会の割合。**到達と順位は分けて出す**（スキル: 到達 約 50% でも 1 位 約 3% だった前例）
- 順位: 既存の候補（窓＋既存の生成）と新しい生成を合わせ、`z_m` と同じ指紋のビットの内積（fz）で並べたときの正解の順位。top-1・top-25 の割合と MRR@25
- 漏れの点検: 近傍・親に正解そのもの（canonical key）が入る照会を数えて別に出す。ライブラリの照合から照会自身の sid と別名を除く。学習した部品（V66AG の ranker3、FPNet A+B）は使わない
- 段ごとの比較: 項目 3 の段（B・B′・C・D・E）ごとに到達を出し、狙った段で増えたかを見る

### 4.2 v3_c2 での到達（ctx を作らずに測る）

- スキル step 8 の方式: fold-safe な `fpnet_fold0.pt` で `scripts/cv/local_fold0_logits.py --out-dir outputs/local_eval/<h>/` の logits を作り、窓の上位 25 件と新しい生成を `fp[bits] @ z` で並べる。近傍の検索はライブラリ（train.parquet）から正解の参照を raw key と canonical key の両方で隠して自前で回す（v3_c2 は ctx が無い）
- v3 の対照（v3_c2 0.0000）は変わらない。版 1（A′）とランカーは v3 の正解を含む train で学習しているので、v3 では版 1 の採否を決めない（この候補源の到達だけを見る）

### 4.3 v3_c1 の害

- `--keep-truth` の側（正解がプールにある型）で、同じ合わせ方の規則のもとで MRR がどれだけ下がるか。下限 ≥ −0.02（95% の区間）。break-even の割合 = −Δ2 / (Δ3 − Δ2)（スキル: 合わせ方を同じにして Δ を 2 つ測る）

### 4.4 照会 fold CV の採否の規則

- 段 3 のランカーに新しい候補源を入れた形で、c1・c2・c3 の型ごとに対照との差の 95% 区間を出す。3 型すべてで下限 ≥ −0.02、かつ 1 つ以上で下限 > 0（#352 と同じ規則）。型ごとに別に報告する
- mathleteutd の「隣の照会の答えを親にする」案は、同じ fold の別の照会の**予測**（正解ではない）だけを使う。隣の照会の正解を親にすると漏れになる
- 定数（sim の下限、親の数、打ち切りの数）は動かさない。既存の値（moderate）のまま、候補源の構造だけを足す

## 5. 未確認のもの（開いていない・確かめていない）

- BioTransformer 1.0 の論文（Djoumbou-Feunang ほか、J. Cheminform. 11:2 (2019)、DOI 10.1186/s13321-018-0324-5）は検索の要約だけ。GitHub の Wishartlab-openscience/Biotransformer の LICENSE.md 本体は開いていない（README の文は検索の要約）
- ModiFinder の補足（SI Note 1〜4）と続報（Multi-Spectrum ModiFinder、PMC12227169）は開いていない（続報は検索の要約だけ）
- MINE の Additional file 1（規則ごとの NP-likeness）、MetaCyc 由来の規則の利用条件、MINE のサイトが今も動くか
- V66AG のページのライセンス表示、作者の analog チャネルの手元の評価の数字（ノートの中に見つからない）
- GNPS の整列（modified cosine）の元の論文（Watrous ほか 2012）、Simile（複数の修飾の整列）
- TC の Kaggle の dataset の `derive.py`・`engine.py` が、読んだ写し（v1fe・engine_v6）とバイト一致か
- mathleteutd の「234 分子で 11%」は著者の主張
