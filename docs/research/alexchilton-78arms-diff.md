# 調査: 公開ノート alexchilton「CASMI26 0.514 | What Moved the Board: 78 Arms」の部品の差分（#363）

計画 `plan_2026-12-02_eve.md` 項目 3（F2、routine 段 2 の残り）。親 #3。baseline は #312 の TTP（kozykappa/casmi26-from-0-501-to-0-511-npx-e180x-vt の写し、確認 submission 59069840 で Public 0.511）。関連: #361 / PR #362（ICEBERG / GLACIER を段 3 の族にする案）。

**この文書のためにしたこと**: 公開ノートを `kaggle kernels pull -m` で scratch に取り、セル単位で baseline の写しと比べた。ノートのページの点を headless のブラウザで読んだ。Kaggle への push・提出・学習・ランカーの実行は 0。点（MRR）は 1 つも計算していない。

## 結論（先に）

- **78 Arms のコードは adityaraj0612/casmi26-exp355-0511-icegl-only（ページ 0.514、V1）とセル単位で一致**（コードのセル 26 本中 26 本がバイト一致）。作者の alexchilton 自身が「パイプラインは何も自分のものでない」と書いている（セル 0）。中身は ozertuu 0.511 系に、ICEBERG 2.1 + GLACIER で最終の上位 25 の同じ組成式の異性体を並べ替える最後のセルを 1 本足したもの。
- baseline（kozykappa 0.511 の写し）との差は 5 つ。**構造の部品は 2 つ**（ICE+GL の最終の並べ替え、NPF〈生合成の系統の事前分布〉）。残りは定数 1 つ（仮想 NP 層の K / NEURAL_K）と実行環境 2 つ（runner.py の nvidia-smi の代役、docker イメージ）。
- **自分で設計したモデル（自前の部品）は 1 つも無い**。どちらの構造の部品も公開のモデル・公開の規則の写し。
- 自前で学習して版 1（A′ の段 1 → v4b の段 3）に足せる候補:
  - (1) **ICE+GL**: 公開の重み（MassSpecGym で学習）。段 3 の族 `fwgl` として #361 / PR #362 ですでに設計済み。78 Arms から新しく分かったことは「最終のリストを並べ替える形で Public +0.003」だけ（下の §3）。#361 の設計は変えない
  - (2) **NPF**: ノートの中で毎回 LightGBM を学習する規則で、生成コードはセルそのもの。版 1 の段 3 の族 `npf` として照会 fold CV で測る案を §4 に書いた。期待する効きは小さい（作者の arm C36〈同じコードかは未確認〉は 0.509 の上で同点）
- **乗り換えない**。0.514 − 0.511 = 0.003 は Public の SE（約 0.035）より 1 桁小さく、1 分子が 2 位から 1 位に動く量（約 0.004）にも届かない。Public の差では決めない（オーナーの規則）。

## 1. ノートの ref・版・点

| 項目 | 値 | 出所 |
|---|---|---|
| ref | `alexchilton/casmi26-0-514-what-moved-the-board-78-arms` | `kaggle kernels list --competition enveda-CASMI26-molecule-id-mass-spectra --sort-by scoreDescending --page-size 30`（12/02 18:44 JST、8 番目） |
| 版 | Version 14 of 14 | ノートのページ（headless、12/02 18:50 JST ごろ） |
| ページの Public Score | **0.514**（Best Score 0.514 V14） | 同上 |
| 実行 | 9 分 34 秒、GPU T4 x2、574.1 s の run が成功、Apache 2.0 | 同上（commit の速い実行。採点の rerun の時間ではない） |
| pull した .ipynb の sha256 | `4d8269c4…995042`（1,014,057 B、セル 33） | 手元 |
| baseline の写しの .ipynb の sha256 | `1ce6058f…1d1205`（974,411 B、セル 24、`origin/feat/314-ttp-ownscorer:kernels/casmi26-ttp-baseline/notebook.ipynb`） | 手元 |

同じ系統のほかのページ（12/02 19 時ごろ JST、headless）:
- adityaraj0612/casmi26-exp355-0511-icegl-only: Public 0.514（V1 of 1）。pull したコードのセル 26 本が 78 Arms と全部バイト一致（`alexchilton-78arms-diff/cells.json` の `extra.adityaraj0612`）
- ozertuu/casmi26-0-511-from-peaks-to-structures: Public 0.514（V148 of 148）。コードのセル 26 本中 25 本が 78 Arms と一致し、違う 1 本は ICE+GL のセルの「v2」（§3 の注）
- kozykappa/casmi26-from-0-501-to-0-511-npx-e180x-vt（baseline の元）: ページは Public 0.514（V12 of 12）。`kaggle kernels pull` は「The resource was not found」で取れず、**中身は読んでいない**。#312 で写した版（作者の 11-28 の実行、0.511）より後に、作者が何かを足して 0.514 になった可能性がある（未確認）

## 2. セル単位の差分（baseline の写し → 78 Arms）

比べ方: 各セルのソースを連結した文字列の sha1（先頭 10 桁）を比べ、同じなら「一致」。`alexchilton-78arms-diff/celldiff.py`（入力のファイルだけを読む）、出力 `alexchilton-78arms-diff/cells.json`。

- コードのセル: 78 Arms 26 本のうち 22 本が baseline とバイト一致。違うのは 4 本（78 Arms のセル 9・27・29・31）。baseline 側で一致しないのは 2 本（baseline のセル 4・23。78 Arms のセル 9・29 に当たる）
- markdown: 78 Arms のセル 0–4・30・32 は説明（作者の 210 回の提出の表を含む）。コードには効かない
- 入力: dataset_sources に `ahmedberatozer/casmi26-glacier`・`ahmedberatozer/casmi26-iceberg` が増えた。減ったもの無し。kernel_sources は同じ（popwenman/casmi26-scorer-train-v80）
- docker: baseline `…37c64f7d…` → 78 Arms `…fc720c15…`

| # | 78 Arms のセル（baseline のセル） | 中身 | 構造 / 定数 | 生成コード・学習 | 作者 | 呼ばれているか |
|---|---|---|---|---|---|---|
| D1 | 31（無し、新規） | **ICE+GL の最終の並べ替え**: submission.csv の上位 25 のうち、同じ組成式（RDKit `CalcMolFormula`）の候補が 2 つ以上ある群だけを、z(1/順位) + 0.5·z(ICEBERG) + 0.5·z(GLACIER)（コードは `1/(i+1)`、i は 0 始まり。z は群の中） で並べ替え、群の場所に戻す（`gl_fuse.rerank_multi`、top_n 25、min_covered 2）。予測との類似度は [M+H]+ / [M+Na]+ の正のスペクトルだけ（`build_ice_input(covered_only=True)`）。各 runner の予算 1,500 s、失敗したら元のまま | **構造**（新しい証拠の経路を最終のリストに足す） | 重みは公開（ms-pred の ICEBERG 2.1・GLACIER、MassSpecGym で学習した重みの再保存。#86）。学習のコードは上流の ms-pred（場所は未確認、#86）。並べ替えのコードは `gl_fuse.py`（sha256 `ea390f5f…`）・`fuse.py`（`6d1bdf0c…`）がデータセットにある | セル: adityaraj0612。部品: ahmedberatozer | 呼ばれる（`rerank_multi` を全分子に。`ice_candidates`・`build_ice_input`・`run_ice`・`run_gl` も） |
| D2 | 27（無し、新規） | **NPF（生合成の系統の事前分布）**: 知識表 `natural_products.parquet` の `np_pathway` の先頭の系統を各構造の系統とし、enveda-np-examples（250 構造）の系統の割合 ÷ 表の割合 = ratio_k（20 個分の表の割合で平滑化）。表に無い候補は表の構造 3 万件で学習した LightGBM 多クラス（NPX の特徴、作者の固定パラメータ）で p(k) を出す。系統の点 = ln Σ_k p_k·ratio_k（±2 で切る）。2 位以下（提出のリストは 25 まで）を −1.5·ln(順位) + 0.35·点 で並べ替え、1 位は動かさない（`range(1, len(cands))`）。関門（系統の分かる例 ≥ 100、学習の外の正解率 ≥ 0.6、max\|ln ratio\| ≥ 0.25）を満たさなければ何もしない | **構造**（新しい事前分布の経路。ノートの中で学習するモデル） | 生成コード = セルそのもの（毎回学習）。入力は公開の知識表（dmitriigluzdov/casmi26-natural-product-knowledge-table）と train.parquet の `ingest_lib`。`np_pathway` の付け方（どの分類器か）は未確認 | ozertuu（セルの見出しの「ours」と ozertuu のノートに入っていることからの推定、未確認） | 採点の rerun でだけ呼ばれる（`PIPELINE_DONE` のとき `npf_run`、`_NPF_ON = True`）。commit では小さな学習の試しだけ |
| D3 | 29（23） | 仮想 NP 層: baseline は `VT_CFG` に `'K': 100, 'NEURAL_K': 80`（kozykappa の「上位 80 をスコアラーにかける」）を持つ。78 Arms はそれが無く、runner の既定（K 50、NEURAL_K 40）。埋め込みの 4 ファイル（vt_core / vt_runner / vt_kit_features / vt_kit_model）は、base64 を解くと中身が一致（埋め込み方が base64 か生の文字列かの違いだけ） | **定数** | — | kozykappa（baseline 側の変更） | — |
| D4 | 9（4） | pinned sources のうち `runner.py` だけが違う: `subprocess.check_output` / `run` を包み、`nvidia-smi` の呼び出しが失敗したときに "Tesla T4" を返す代役。ほかの埋め込みモジュールと FROZEN_B64 は同じ（sha 表は runner.py の行だけ違う） | **実行環境**（点の順位の規則は変えない。効きは未確認） | — | ozertuu 系 | 起動時に適用 |
| D5 | メタデータ | docker イメージの違い | **実行環境** | — | — | — |

§2 の注:
- frozen の 0.465 系（baseline にも 78 Arms にもある）の中にも ICEBERG / GLACIER の同じ式の並べ替えはあるが、入力は Engine 2 の候補だけ（スキルの記録 casmi26.md「BASE_ICE=False」）。D1 は**最終のリスト**に同じ種類の並べ替えをもう一度かける点が新しい
- NPX・E180X・APRIOR・UNIQ・FR 3-25・P5 tail・N-1c・外部ライブラリの昇格は baseline にも同じバイトである（差分に出ない）

## 3. 各部品の効きの記録（作者の表・コードから読める範囲）

- **D1 ICE+GL**: 78 Arms のセル 32（作者の提出の表）の 54 行目: adityaraj0612 のノートをそのまま出して 0.514（ref 59176352）、直前の最良 0.512 から +0.002。ozertuu V148 の D1 v2 のセルの注は「exp355 の +0.003 は同じノート（0.511）の上の差」と書く。**この +0.003 は Public の SE（約 0.035）の 1/10 以下で、再実行の揺れ（約 ±0.002、casmi26.md）と区別できない**
  - ozertuu V148 の注（未確認）: commit の速い実行では、runner が cp312 の RDKit の wheel を cp313 のイメージに入れられず「reranked=0/400」。採点の rerun では frozen の 0.465 系が先に `/kaggle/working/ice_site` を作るので、このセルが働く。つまり **D1 は frozen 側の副作用に頼って動く**（v2 は自前で site を作る処理を足した）
  - ozertuu V148 の v2 は GLACIER の入力を [M+H]+ だけに絞り、[M+H]+ が無い分子は [M+NH4]+ / [M−H2O+H]+ を [M+H]+ に付け替えた代理を使う（「H1N1」。#361 の count はこの入力で数えている）。定数ではなく入力の規則の変更だが、v2 の Public の差は読んでいない
- **D2 NPF**: セル 32 の「試して落とした案」の表: **C36 NPF family prior、0.509 の層の上で 0.509 / 0.509、base 0.509 → 同点**。C36 のコードが 78 Arms のセル 27 と同じかは確かめていない（表の説明「biosynthetic family odds on ranks 2-25 of the tier code」が同じ仕組みを指すと読んだだけ、同一性は未確認）。0.511 系の上の単独の効きは表に無い（未確認）
- **D3**: 作者の表に K / NEURAL_K の arm は無い。kozykappa は 0.511 のまま（#312 の写しで 0.511）
- 作者の表全体: 「つまみ 1 つ」の arm 78 本（作者のセル 1 は「fixed base」と書くが、セル 32 の表では base が群ごとに違う）のうち、+0.002 を超えたのは 5 本で最大 +0.006、42 本は下がり最大 −0.047（セル 1）。作者の要約は「**最良の点は主に他の作者の新しい公開ノートを出すことで上がり、既知のノートの調整ではあまり上がっていない**」。ただし作者の climb にも定数の変更で上がった行がある（例: TAU 0.85→0.80 で climb の段差 +0.003、その base との差 +0.006〈58141942〉、`_AP_KEEP1` True→False で +0.004〈58757554〉）。どれも Public の SE より小さく、こちらは定数の調整をしない規則なので、部品の候補にはしない

## 4. 自前で学習して版 1 に足せる部品の案と、照会 fold CV での測り方

前提: 版 1 = 自前の FPNet A′ の段 1 → TC v4b の段 2 の族 → 段 3 の LightGBM（既定のハイパラ）。採否は照会 fold CV の 3 組（c1 = プールにあり他ライブラリの参照あり、c2 = プールにあり参照なし、c3 = プールに無く生成の候補だけ）で、#352・#317 の事前登録の共通の規則（3 組すべてで差の 95% 区間の下限 ≥ −0.02、かつ 1 つ以上で下限 > 0）。判定は k0・k1 の 4 シャード（#352 c-7339911264）。v3_c1 / v3_c2 は使わない。

### 4.1 D1 ICE+GL → #361 の族 `fwgl` のまま（新しい案は作らない）

- 自前の学習: 重みは MassSpecGym で学習した公開のもの。主催者は MSG / MIST の重みの使用を認めている（757307 / 757309、casmi26.md）。自前で学び直すには ms-pred の学習一式が要り、締切までの予算に入らない。**自前の設計のモデルではない**
- 測り方: #361 / PR #362 の §6–§8（GLACIER だけの族 `fwgl`、MSG の学習側に正解が入る照会の族を NaN にし、採否は正解が MSG の学習側に入らない照会だけで読む）。78 Arms の形（最終のリストの並べ替え）と #361 の形（段 3 の族）を両方測って良い方を選ぶことはしない（選び直しになる）。#361 の設計のまま進める
- 天然物への効きの見込み: 照会 fold np（構造は enveda-np-examples の部分集合、835 照会・167 構造）の正解の構造の **88.6% が MSG の train ∪ val に入る**（#361 `msg_audit.json`）。fold np では学習側の構造への偏りと区別できず、漏れの無い読みに使えるのは約 11% だけ。隠れテストの timsTOF 天然物の正解がどれだけ MSG に入るかは分からない（未確認）。入っていれば隠れテストでは CV より大きく効きうるが、それはこちらでは測れない

### 4.2 D2 NPF → 段 3 の族 `npf`（案。実行・事前登録はまだしない）

- 自前の学習: できる。セルのコードがそのまま生成コードで、入力は公開の知識表と train.parquet の列だけ。LightGBM の学習は CPU で軽い（作者の commit の試しは 4,000 構造。3 万構造の時間はこちらでは未測定）。**ただし作者の規則の写しで、自前の設計ではない**
- 段 3 の族にするときの漏れの止め方（測る前に決めること）:
  1. **ratio の交差の当てはめ**: ratio_k は enveda-np-examples の 250 構造から作るが、fold np は enveda-np-examples の構造から成る（casmi26.md の記録。照会に使われるのはそのうち 167 構造、#361）。fold np の照会には、その照会の構造を含まない部分から作った ratio を使う（250 構造を、生の InChIKey14 と正規化キー〈互変異性の別名を含む〉が同じものを同じ組にして 5 つに分け、各 1/5 の照会には残り 4/5 の ratio）。他の fold（nplib・syn・plusk・twin）の照会は 250 構造全部の ratio でよい（fold np 以外に enveda-np-examples の構造は無い、という記録を照会の前に数え直す）
  2. **系統の分類器**: 作者の規則はすでに enveda-np-examples の構造を学習から外している（`~nat["ik14"].isin(ex_keys)`）。案はそれを照会 fold 全部に広げ、表の構造から学習するとき、照会 fold の正解の構造（生の InChIKey14 と正規化キーの両方、互変異性の別名を含む）を学習から外した 1 本のモデルにする（#352 の ownsc・#349 と同じ「全照会 fold を外した 1 本」の形。CV の行と提出で同じモデル・同じ尺度）
  3. **表の引き当てをやめるかどうか**: 作者の規則は「表にある候補は表の系統（one-hot）、無い候補はモデルの確率」。表にある・無いで点の分布が変わり、表に正解が多ければ「表にある = 正解」という近道を学ぶ（H2 #287 の has_ref_xi と同じ型）。案は **全候補をモデルの確率で点にする**（作者からの変更として記録）。決める前に、組ごと・fold ごとに「正解と偽物のうち表に入る割合」と「RDKit で特徴が作れず点が無い（0 扱い）割合」を数える（後者も同じ型の近道になりうる。ラベルを使う数え上げだが点ではない。#361 の msg_audit と同じ扱い）
  4. 作者の定数（平滑化 20、切り ±2、LightGBM のパラメータ）はそのまま。段 3 には点 1 列だけを入れ、λ・γ（作者の並べ替えの重み）は使わない（ランカーが重みを学ぶ）
- 期待する効きと検出力: 作者の C36（同じコードかは未確認）は Public で同点。版 1 の照会は c1 2,251 / c2 4,691 / c3 3,527（#352 c-7339925942）で、c1〜c3 の多くは合成の構造（fold syn・plusk）なので、天然物の系統の点が効く照会は少ないと見る（未確認）。fold np だけで読むなら 835 照会・167 構造で、検出できる差は全体より大きくなる（MDE は事前登録の時に #352 と同じ式で出す）
- 天然物への効きの見込み: 設計は天然物向け（系統の割合が enveda-np-examples に近い候補を上げる）。隠れテストは timsTOF の天然物なので、効くならそこ。ただし Public の 0.509 の上では動かなかった（C36、同一性は未確認）。CV では fold np が唯一の天然物の組で、構造は 167 しかないので、効きを確かめにくい。また交差の当てはめをしても、ratio は fold np と同じ主催者のパネルから作るので、fold np での効きは隠れテストでの効きより大きく出うる（パネルの中が均質なら。未確認の外挿）
- 優先度: 低い。オーナーの規則の 1 番（自分で設計したモデルを作る・直す）に当たらず、Public でも動いていない。ほかの自前の項目（ownsc の判定、FPNet 版 2）を先にし、手が空いたときの追加の族の候補として残す

### 4.3 D3〜D5

- D3（K / NEURAL_K）は定数。足すものは無い（定数だけの変更はしない規則）
- D4・D5 は実行環境。版 1 の点には関係しない。版 1 を公開の系統の上で提出する形にするときに、nvidia-smi の失敗で止まる危険を避ける手として記録だけする

## 5. baseline を乗り換えるか

乗り換えない。
- 0.514（78 Arms / adityaraj0612）と 0.511（baseline）の差 0.003 は Public の SE（約 0.035）より 1 桁小さく、判断の材料にならない（スキルの規則「Public で決めない」）
- 差の中身（D1・D2）は版 1 の外の公開の部品で、自前の設計のモデルではない
- baseline の元（kozykappa）のページも今は 0.514（V12）を出している。中身は pull できず読んでいない。次の回の routine 段 2 で、kozykappa の新しい版の ref を確かめて pull を試す（取れなければ「未読」を残す）

## 6. 確かめていないこと

- `np_pathway` 列の付け方（分類器・版）
- kozykappa V12 の中身
- ozertuu V148 の注（commit では D1 が働かない理由、v2 の変更の効き）は作者の文の写しで、こちらでは走らせていない
- D4 の代役が採点の rerun で働いたか（ログを読んでいない）
- NPF の 3 万構造の学習時間、`npx_featurizer` の 1 構造あたりの時間
- 作者の表の点は作者の提出の点で、こちらでは再現していない

## 7. 再現

```
S=<scratch>
kaggle kernels pull alexchilton/casmi26-0-514-what-moved-the-board-78-arms -p $S/alex78 -m
kaggle kernels pull adityaraj0612/casmi26-exp355-0511-icegl-only -p $S/adit -m
kaggle kernels pull ozertuu/casmi26-0-511-from-peaks-to-structures -p $S/ozer_now -m
git show origin/feat/314-ttp-ownscorer:kernels/casmi26-ttp-baseline/notebook.ipynb > $S/base/notebook.ipynb
git show origin/feat/314-ttp-ownscorer:kernels/casmi26-ttp-baseline/kernel-metadata.json > $S/base/kernel-metadata.json
python docs/research/alexchilton-78arms-diff/celldiff.py $S/base/notebook.ipynb $S/base/kernel-metadata.json \
  $S/alex78/casmi26-0-514-what-moved-the-board-78-arms.ipynb $S/alex78/kernel-metadata.json \
  adityaraj0612=$S/adit/casmi26-exp355-0511-icegl-only.ipynb \
  ozertuu_v148=$S/ozer_now/casmi26-0-511-from-peaks-to-structures.ipynb > cells.json
kaggle datasets download ahmedberatozer/casmi26-glacier -f gl_fuse.py
kaggle datasets download ahmedberatozer/casmi26-iceberg -f fuse.py
```

公開ノートは作者が版を足すと中身が変わる（版は pull で固定できない）。この文書の値は 12/02 18:44–19:10 JST に取ったもの（sha256 は §1）。
