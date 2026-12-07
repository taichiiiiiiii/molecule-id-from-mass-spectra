# 中性損失の一致（swx7ppj）を自前の段 3 の特徴にする前提（調査。実装・判定はしない）

Issue #425（親 #3）。計画 2026-12-07 夕 項目 1（カード t_852cbdee）。

**この文書では実装も判定もしていない。** 数えたのは既存の段 3 の行の表と control の OOF の点だけで、正解を使ったのは照会 fold CV の**選ぶ半分**（`sha256(str(sid))` の整数が偶数）の照会だけである。確かめる半分の照会は sid の偶奇を決めた直後に捨て、正解・点・特徴のどれも読んでいない。v3（v3_c1・v3_c2）は開いていない。学習・推論・Kaggle への push・提出はいずれも 0。

## 1. 出典

### 1.1 公開ノート swx7ppj「CASMI26 Neutral Loss RRF 535」
- ref `swx7ppj/casmi26-neutral-loss-rrf-535`（Version 1、lastRunTime 2026-12-07 05:17 UTC。`kaggle kernels list --competition … --search Neutral` と `--user swx7ppj` で確かめた）
- `kaggle kernels pull swx7ppj/casmi26-neutral-loss-rrf-535 -p <scratch>/nlpull -m`（2026-12-07 17:19 JST）
  - `casmi26-neutral-loss-rrf-535.ipynb` sha256 `73d46a3dd20109af4cca83c2ea352b6ada3331c2d77bcc7604670ec427476a90`（962,926 B、53 セル）
  - `kernel-metadata.json` sha256 `20220e03cdf532a0522c122a989b58b08c761c9158c8a3640724cb1a5224770d`（データセット 17、kernel_sources `popwenman/casmi26-scorer-train-v80`、docker `fc720c15…`、T4）
- **長い文字列は省かれていなかった**: セル 10 の 32 行 `FROZEN_B64`（凍結の 0.465 のノート本体、498,308 字）は pull の写しで完全で、base64 を戻した 373,731 B の sha256 は `d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88` = セル 10 の 31 行 `FROZEN_SHA256`（レビューの指摘で確かめ直した。最初の稿はツールの出力の伏せ字 `eyJjZW...` を省略と取り違えて「省かれていた」と書いた）。中性損失のコードは `MODULES['neutral_loss.py']`（セル 10 の 13 行）にあり、文字列を `ast.parse` で取り出した sha256 は `c8e2ec1806925c126f6b4b27fcde29489a9a8270f24a51039595477374fac192` で、ノート自身の `MODULE_SHA256["neutral_loss.py"]`（セル 10 の 15 行）と一致した
- 引用の行番号: 「セル i の n 行」はセル（0 始まり）の source を連結して `\n` で分けた 1 始まりの行。「neutral_loss.py:n」は上の文字列を取り出したファイルの 1 始まりの行
- ライセンス: ノートのページにライセンスの記載は見ていない（未確認）。この文書はコードを写さず、考え方だけを読む

### 1.2 文献
1. ◎ **Aisporna A, Benton HP, Chen A, Derks RJE, Galano JM, Giera M, Siuzdak G（著者の並びは Crossref。PMC の頁の著者欄は Derks の無い 6 名）. "Neutral Loss Mass Spectral Data Enhances Molecular Similarity Analysis in METLIN." *J Am Soc Mass Spectrom* 33(3): 530–534 (2022).** doi:10.1021/jasms.1c00343、PMC10131246（著者原稿。本文を通して読んだ。図は説明文だけ）
   - 開いて確かめたこと: METLIN の約 86 万の標準品の MS2 を「前駆体 − 断片」（Δm/z、強度は断片の強度のまま）に変えた METLIN-NL と変換器（github `masspec/MS2ToNLConverter`）を作った。断片どうしの差の版も別に持つ。例は 3 組だけ。16-B1-PhytoP と 16-keto 体（質量差 2 Da）、ロスバスタチンと脱メチル体（14 Da）の 2 組は「**別の構造**で前駆体の質量が違うと断片はほとんど重ならないが、中性損失は重なる」ことを図で示す。ジメチルスフィンゴシンと C20 スフィンゴシン（同じ組成）は MS2 も NL も重なる例（両方が補い合う、の例）
   - 数の評価（何件中何件が当たるか、など）は無い。「NL の方が類似を示すのに効く」は 3 例からの主張である
   - この競技への読み: 中性損失が効くのは「**前駆体の質量が違う近い構造**」（類縁体の検索、c3 の近傍の探し方）で、「同じ構造の参照との一致」（ライブラリの同定）ではない
2. ○ Bittremieux W ほか 2022（doi:10.1021/jasms.2c00153、台帳 61、既読・要旨のみ。この回は開き直していない）: cosine・modified cosine・neutral loss の比べで modified cosine がどの場合も最良（`analog-search-metric.md` 49〜51 行の記録）。neutral loss だけの検索は近傍の指標の候補から既に外している

既読の確認（L55）: DOI（`jasms.1c00343`）・PMC（`10131246`）・題名の語（`Neutral Loss Mass Spectral`・`METLIN-NL`）・著者（`Aisporna`）で origin/main（712f058）を `git grep -i` して 0 件。台帳に 129 として足した。Bittremieux 2022 と Moorthy 2017（台帳 57）は既にある。

## 2. 何と何を比べるか（swx7ppj の neutral_loss.py）

- **照会 ↔ 候補自身の参照スペクトル**。候補の同一性で訓練ライブラリを引く:
  - neutral_loss.py:58〜59 `mask = pc.or_(pc.is_in(light["inchikey14"], value_set=keys), pc.is_in(light["normalized_smiles"], value_set=smiles))` — `keys` は候補の `metric_key`（互変異性体を正規化した鍵）、`smiles` は候補の SMILES（neutral_loss.py:126〜129）。近い構造（類縁体）の参照ではない
  - neutral_loss.py:131・135 ライブラリは `COMP / 'train.parquet'`（セル 11 の 189〜190 行）の全行。**装置・アダクトでの絞り込みは無い**
- **前駆体の窓**: neutral_loss.py:13 `PRECURSOR_PPM = 20.0`、51 行 `tol = precursor * PRECURSOR_PPM * 1e-6`、69〜70 行 `if abs(mass - prec) <= tol` — 参照の precursor_mz が照会の前駆体の ±20 ppm に入るものだけを比べる（実質、同じアダクト・同じ前駆体の参照）
- **鏡映の式**: neutral_loss.py:23 `mass = 2.0 * precursor - np.asarray(fragments, dtype=np.float64)`、28 行 `bins = np.floor(mass[keep] / BIN_DA)`（12 行 `BIN_DA = 0.01`）、31 行で L2 正規化、34〜37 行 `mirror_cosine` は共通の bin の内積
- **点と票**: neutral_loss.py:102〜103・140〜145 照会の全スペクトル × 全参照の最大の cosine を候補の点にし、正の点を照会の中で順位にする。セル 11 の 200〜201 行 `NEUTRAL_LOSS_WEIGHT / (RRF_OFFSET + group.loss_rank)` を RRF の 3 本目の票にする。重みはセル 1 の 15 行 `NEUTRAL_LOSS_WEIGHT = 0.5     # CUSTOM third RRF vote`（セル 1 の 14 行 `RRF_OFFSET = 3.0`）。説明はセル 3 の 5 行（"Mirror each acquisition around its own precursor, compare at 0.01 Da within 20 ppm, and rank the best positive match for each existing candidate."）
- **読み（自前の読み。数値では確かめていない）**: 比べる 2 本の前駆体が ±20 ppm で同じなので、鏡映した位置 2P − f が合うことは、断片 f が合うこととほぼ同じ（ずれは 2·(P_q − P_r) で、500 Da なら最大 0.02 Da = 2 bin。bin の境界も違う）。つまりこの点は「同じ構造の参照との断片の cosine を、前駆体を基準に測り直したもの」で、文献 1 が言う「質量の違う近い構造を中性損失で結ぶ」効き目は、この比べ方では働かない

## 3. 前提の数え（選ぶ半分だけ）

- スクリプト: `/Users/taichi/.hermes/profiles/massspec/workspace/casmi_daily/pollers/nlmatch/count_nl.py`（git の外、sha256 `d544c4d481d1298978eb349af01d0659bd9e0f0d0627f2ee673127c95d296d46`）。実行 `<元のフォルダ>/.venv/bin/python count_nl.py count_nl.json`（rc=0、0.96 s、peak footprint 約 0.5 GB）。出力 `count_nl.json`（sha256 `947d70abbe857355a0a30339fc8ca99536f8641ac3cbb504b9c25df75f0ce593`。入力 13 ファイルの sha256 を中に記録）
- 入力（読むだけ）: `pollers/c3stage3/out/run2/control/rows/rows_[0-3].npz`・`_meta.parquet`（段 3 の行の表、4 シャード、94 列。variant は読まない）と、同じ control の照会 fold CV の OOF の点 `pollers/c3stage3/out/run2/judge/control/fold_[0-4].npz`・`per_query.csv`
  - 行の並べ替えは `s3ownsc_judge.load_rows_lean` と同じ（ug = shard·10⁷ + gid の安定な並べ替え）。OOF の点から出した rr は `per_query.csv` の rr と選ぶ半分の全照会で一致（不一致 0）
- 選ぶ半分: #380・`analog-search-metric.md` 77 行の定義（`sha256(str(sid))` の整数が偶数）を、**c3 用に作られた定義のまま c1・c2 の照会にも同じ形で当てた**。照会数 c1 1,135 / 2,251、**c2 2,353 / 4,691**（1,787 構造）、c3 1,766 / 3,527。後で判定をするなら全部の照会を使うので、この半分の守りはこの数えにだけ効く
- 参照の有無の列: `lib_hit`（lib_max > 0）、`lib_nspec`（参照の数を照会のスペクトルの数で割った値の log1p）、`lib_same_adduct`（同じアダクトの参照での最大）。どれも engine の L 段（照会と同じ極性、target の ppm 窓、照会の構造のスペクトルは `exclude` で隠す）で、**候補自身の参照との一致**である（`s1local/a/work/analysis/v1fe/code/casmi/engine.py` 261〜305 行）

### (a) 候補の中で参照を持つ候補の割合（照会ごと、c2 の選ぶ半分 2,353 照会）
- lib_hit > 0: 平均 0.362、中央値 0.301、p10 0.016・p25 0.091・p75 0.630・p90 0.808、最大 0.977
- lib_nspec > 0: 平均 0.368、中央値 0.308
- lib_same_adduct > 0（swx7ppj の ±20 ppm に近い）: 平均 0.325、中央値 0.241、p10 0
- 参考: c1（1,135 照会）lib_hit 平均 0.289・中央値 0.201、c3（1,766 照会）平均 0.403・中央値 0.350

### (b) 正解が参照を持つ照会の数
- c2: lib_hit 24 / 2,353（1.02%）、lib_nspec 24、lib_same_adduct 23。見込みの 0 ではなかった（`regime-shortcut-764763.md` 51 行の全照会の 1.24% と同じ向き。24 件の中身は見ていない）
- 参考: c1 1,099 / 1,135（96.8%）、c3 0 / 1,766（正解のある照会 218）

### (c) L13 の危険（学習と本番で値の意味が変わるか）
- swx7ppj の点は §2 のとおり**候補自身の参照との一致**なので、情報源は既存の `lib_max`・`lib_grp_max`・`lib_cos`・`lib_top3`（と `lib_same_adduct`）と同じである（前駆体の基準と bin の取り方だけが違う）
- c2 の選ぶ半分の行で、参照を持つ率は正解の行 24 / 2,353 = 1.02%、偽物の行 102,721 / 245,464 = 41.85%（lib_hit）。dev の c2 では「値が付く ＝ ほぼ偽物」で、学習で「一致がある＝偽物」を覚える形は既存の lib_* 列と同じ。c1 では正解の行の 96.8% に値が付くので、c1 と c2 を合わせて学べば「一致がある＝偽物」だけにはならない（`regime-shortcut-764763.md` の型の推定の問題はそのまま残る）
- 新しい列が既存の列に足すものは「前駆体を基準に測った cosine」だけで、新しい情報源ではない

### (d) 天井（正解を使う。記録だけ）
- 定義: 正解より点が上の偽物のうち参照を持つもの（lib_hit > 0）を、全部正解の下へ落とせたときの rr（同点の扱いは rr_groups と同じ）
- c2 の選ぶ半分: control の MRR 0.92107。正解が 1 位でない 276 照会のうち、上に参照を持つ偽物がいる照会 163（2,353 の 6.93%）。天井の MRR 0.94140、**差 +0.02033**（lib_same_adduct で同じことをすると 155 照会・+0.01965）
- 参考: c1（正解も参照を持つので、この「落とすだけ」の形は当てはまらない）65 照会・+0.0171、c3 49 照会・+0.0050

## 4. L62 の見込み（検出できる大きさか）

- **1 行**: c2 で動きうる照会は上限 6.9%（163 / 2,353）、全部の上の偽物を完全に落とす天井で +0.0203。判定の区間の半幅（#413 [issuecomment-7470821019](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/413#issuecomment-7470821019)、c2 0.0018〜0.0020）を超えるには**天井の約 9〜10% を取る必要がある**（0.001785 / 0.02033 = 8.8%、0.001998 / 0.02033 = 9.8%）。新しい情報源を足した 3 族の c2 の観測の差は天井の 4.1%（cons +0.000827）、4.5%（jointmol +0.000905）、−7.2%（ownsc −0.001456）で、同じ情報源の測り直しにすぎないこの列が 9〜10% を取る見込みは低い → **検出できない大きさの見込み**
- 注意: 天井は選ぶ半分、半幅は全照会の判定の値で、母数が違う（全照会での天井は数えていない）。上下限の比べはおおよその目安

## 5. 採否と v3 で測る案（もし作るなら。決めていない）

- 採否は照会 fold CV（`final-selection-rule.md` 22 行「規則: 組 c1・c2・c3 のすべてで 95% 区間の下限 ≥ −0.02、かつ 1 つ以上で下限 > 0」。構造 sid 単位の paired bootstrap 2,000 回・seed 0）。全照会（選ぶ半分に限らない）で 1 回だけ
- v3 は `analog-search-metric.md` §3.4（100〜102 行）の定義（README 152 行は同じ C1・C2 で版 1・A′ の判定をした結果の行）:
  - C1 = v3_c1 で in-pool の害（MRR の差の 95% 区間の下限 ≥ −0.02）
  - C2 = v3_c2。比べ方は #369 の事前登録 [issuecomment-7372638901](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7372638901) の原文「**C2** = v3_c2 で正解が上位 25 に入る分子の数が変種 ≥ 対照」。v3_c2 は窓に正解が無い（`bde-table-source.md` 162 行。cons の判定でも `judge_report.json` の v3_c2 `n_rank_changed` 0〈sha256 `a1d014ca…b42f`〉）ので、段 3 の特徴を足しても**差は定義から 0 の見込みで、0 を確かめるだけ**
  - 読み方の制約（README 153〜154 行）: A′ は v3 の正解を学習で見ている（v3_c1 193/200・v3_c2 197/200）ので、C1・C2 は「同じ模型を使う 2 腕の間の害の点検」としてだけ読む
- 報告は答えの出所 × 参照の有無の全組み合わせで: c1（プールにあり・他の参照あり）、c2（プールにあり・参照なし = enveda_v1 型）、c3（プールに無し・参照なし）、v3_c1・v3_c2。「プールに無いが参照あり」は、ライブラリの構造がプールに入る作りなので組として無い（確かめていない）
- 作者の重み 0.5・RRF の 3.0・bin 0.01 Da・20 ppm は写さない（ハイパラの決まり）。自前の列にするなら、ランカーの特徴にして重みは学習に任せ、bin と窓は engine の L 段の既定（`cfg.search`）を使う

## 6. 伺う材料（結論。決めていない）

- swx7ppj の中性損失の一致は「照会 ↔ 候補自身の参照（train.parquet の全装置、前駆体 ±20 ppm）」の鏡映の cosine で、既存の lib_* と**同じ情報源**である（§2）
- c2 の選ぶ半分では、正解が参照を持つのは 1.02%、偽物の行は 41.85%（§3 (b)(c)）。効くとすれば「上にいる参照つきの偽物を落とす」形だけで、その天井は +0.0203、判定で見えるには天井の 9〜10% が要る（§4）
- **推奨（数に従う）**: この形（同じ構造の参照との鏡映の一致）を C3′ として段 3 に足す判定は**しない**方がよい。足すなら別の形 — 文献 1 の効き目どおり「**前駆体の質量が違う近い構造**の参照と中性損失で比べる」近傍の指標（c3 の近傍の探し方。`analog-search-metric.md` で neutral loss だけの検索を外した根拠〈Bittremieux 2022〉との関係を先に整理する）— を別の案として計画で扱う
- この文書は cons §7（新しい族の実装・判定をしない）を変えない
