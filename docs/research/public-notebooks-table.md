# 公開ノートの表（点・足した手法・学び直せるか・規則上の危険）

Issue #415（親 #3）。オーナー 12/06「公開ノートの表（点・足した手法・学び直せるか・規則上の危険）を docs/research に維持する」に応える表。前の表 `top-notebooks-2026-11-12.md` は 11/14 の追記で止まっている。**次の回からは、この文書の末尾に「取得 YYYY-MM-DD」の節を足していく**（前の節は書き換えない）。

この文書のためにしたこと: 公開ノートを `kaggle kernels pull -m` で scratch に取り、セルを比べ、ノートのページの点をヘッドレスのブラウザで読んだ。ノートの実行・Kaggle への push・提出・学習は 0。点（MRR）は 1 つも計算していない。

## 書き方の決まり

- **点**: ノートのページの `document.body.innerText` の「Public Score」（ページが表示している版の点）と「Best Score」（作者の最良の版の点）。どちらもページに無ければ「未確認」。題や markdown に書かれた点は作者の申告で、この欄には入れない
- **比べる相手**: 10 本すべてが baseline T（`taichiiiii/casmi26-ttp-baseline` v1、.ipynb sha256 `1ce6058f…`、24 セル）とセル単位で 1 つも一致しない（T の 24 セルのどれとも sha1 が違う。V66AG の系統はセルを lzma + base85 で詰め直しているため。`k520-overlay-ice-gl-diff.md` の §「T と V66AG はほぼ全部の段で違う」と同じ）。そこで、10 本がそろって土台にしている **L = omerfarukmerey「CASMI26 LB 0.524 | Rerank only where it helps」**（版 2、.ipynb sha256 `bc7284ff…`、45 セル）を中間の基準にした。「足した手法」は L からの差。L 自身の T からの差は下の §L に書く
- **差の取り方**: 各セルのソースを連結した文字列の sha1（先頭 10 桁）を L のセルの集合と比べ、L に無いセルの先頭行を読んだ（`public-notebooks-table/diff_vs_L.py`、出力 `public-notebooks-table/diff_vs_L_20261207.txt`）。そのうえで、足されたセルのコメントとコードの要所を読んで 1 行にまとめた
- **構造か定数か**（`top-notebooks-2026-11-12.md` と同じ言葉）: 構造 = 新しい候補源・証拠の経路・並べ替えの規則・公開コードで学習し直したモデル。定数 = 既存の重み・しきい値・切り替えを動かしただけ。**定数の写しは案にしない**（ハイパラ調整の禁止）
- **学び直せるか**: その手法を私たちが自前のコードで作り直せるか。「規則（学習なし）」は自前で書き直せる。学習した部品は、学習のコードと許可データが公開されているかで分ける
- **規則上の危険**: `final-selection-rule.md` §0〜§1（#365）の分類 = 可 / 可〈条件つき〉/ 危険〈説明だけ〉/ 危険〈不可〉/ 未確認。**ノート全体の判定**は、読み込む部品のいちばん悪いもので決める。10 本はどれも L を通して T の 15 データセット＋ `popwenman/casmi26-scorer-train-v80` をすべて読むので、**ノート全体はどれも T と同じ危険〈不可〉**（T の内訳は `final-selection-rule.md` §1: taeyangg4 の 2 件・F の 8/9 など）。表の欄には、**足した部品だけ**の判定を書く
- **読んだ範囲**: 「markdown だけ」/「コードの差分まで」（L に無いセルのコードを読んだ）/「metadata まで」

## 取得 2026-12-07（12/06 15:15〜15:36 UTC = 12/07 00:15〜00:36 JST）

- 一覧: `kaggle kernels list --competition enveda-CASMI26-molecule-id-mass-spectra --sort-by scoreDescending --page-size 30 --csv`（12/06 15:15:18 UTC）の上位 10 本。並びは Kaggle のまま（点数の列は無い）
- 取得: `kaggle kernels pull <ref> -p <scratch>/pull/<owner>__<slug> -m`（15:16 UTC）。版は Kaggle API の `get_kernel` の `current_version_number`（pull は最新の版を取る）。L と V66AG（josepedrosolano/casmi26-v66ag 版 1、sha256 `e9e35c49…`、`c3-candidate-generation-sources.md` §2.1 の記録と一致）も同じ時刻に取った
- ページの点: ヘッドレスのブラウザ、1 ページごとに 60 s 以上あけるつもりで読んだ（15:16:58〜15:35:17 UTC。下の裏で動いた呼び出しと重なり、数秒しか空かなかった読みもある）。読んだテキストに題が入っていることを確かめた行だけを使った（取得の途中で、時間切れになった前の呼び出しが裏で動き続け、2 行が別のページの中身を記録した。その 2 行は捨てて取り直した）
- **系統の重複**: 10 本を 1 本にまとめてはいないが、次の重なりがある
  - ozertuu 版 228 の .ipynb は jnliang e160 版 2 と**バイト一致**（sha256 `373dbb42…`）。ozertuu の最新の版は e160 の写し
  - alexchilton 版 18 のコードは L と全部一致（L の 45 セルがすべてそのまま入り、足したのは markdown 3 セルだけ）
  - e159 は e160 とコードではセル 36 だけ違う（GLACIER の入力が AS355 か H1N1 か。ほかにセル 0 の markdown も違う）。dennis6886 は e160 に yunlong の定数 1 つを足したもの
  - したがって**中身が違う手法のまとまりは 6**（e160/e159 の 6 経路の融合、yunlong・dennis6886 の近傍の数、Spectral Parallax、rishabh の FCLC と ICE/GL の範囲、banany338 の AN2 challenger、davutkursun の R1R と AN2W。この 6 つに入るノートは 8 本）、新しい手法の無いもの 1（alexchilton）、写し 1（ozertuu 版 228）。計 10 本

### 表

| # | ノート（版） | 点（ページ） | L から足した手法 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 1 | jnliang「CASMI e160 0524 STRAT KEEP1 6P H1N1」（版 2、sha256 `373dbb42…`）https://www.kaggle.com/code/jnliang/casmi-e160-0524-strat-keep1-6p-h1n1 | Public 0.526（ページが表示した版 1）、Best 0.526 V1。版 2 は作者の申告で「説明の markdown を足しただけ、コード 39/39 セル同じ」（版 1 は取っていないので未確認） | セル 36 が L の後段 3 セル（範囲の決まった並べ替え・AN2・ICE+GL v2）を 1 つに置き換え（ほかに L と違うコードはセル 32〈analog チャネル。コメントと 1 つの print の引数だけ違い、処理は同じ〉とセル 39〈`import csv as _v66ag_csv…` の 1,186 字〉。セル 39 は読んでいない）: 式の合意の overlay ＋ AN2 ＋ **同じ式の異性体を 6 つの順方向の採点器で融合**（ICEBERG 0.25・GLACIER〈H1N1〉0.25・jnliang V10 0.22・V9 0.10・V7 0.10・V11 0.08。ICE と GL の両方に値が無いとき〈負イオンなど〉は V10/V9/V7/V11 だけの別の重み、片方だけのときも別の重み）＋ 1 位を固定（`FUSE_KEEP1`）。STRAT（弱い分子は前のリストに戻す）はそのまま | 構造（新しい証拠の経路 4 本: jnliang の自作の順方向スペクトル予測 V7・V9・V10・V11）。融合の重みは作者の定数 | V7/V9/V10/V11 の重みと推論の kit（`*_kit.py`、模型・損失・自己テスト）は CC0 で公開。kit に学習のループは見つからない（`for epoch`・`optim.` の grep 0 件。`loss.backward()` は自己テストの中だけ）。jnliang の CASMI のカーネル一覧にも学習のノートは見つからない → **学習コードは未確認**。V11 の kit の docstring は「train.parquet の CV-train の分子で学習」と書く（作者の記述） | 未確認（V7〜V11 の重みの生成コードが見つからない。753662・756893 の一般則〈再現できない中間物は不可〉に当たりうる）。ICEBERG・GLACIER（ahmedberatozer）は L と同じ | コードの差分まで（セル 0・36 の先頭、kit 4 本の先頭と grep） |
| 2 | jnliang「CASMI e159 0524 STRAT KEEP1 6P AS355」（版 1、`6b96a1ca…`）https://www.kaggle.com/code/jnliang/casmi-e159-0524-strat-keep1-6p-as355 | Public 0.526、Best 0.526 V1 | e160 と同じ。違いはセル 36 で GLACIER の入力が AS355 | 1 と同じ（AS355/H1N1 の差は定数） | 1 と同じ | 1 と同じ | コードの差分まで（セル 36 の先頭行） |
| 3 | yunlong「casmi26 v111 v524 nb12」（版 2、`99b050ca…`）https://www.kaggle.com/code/yunlong/casmi26-v111-v524-nb12 | Public は版 2 の表示に無し、Best 0.525 V1 | analog チャネルの `TOP_NEIGHBOURS` 8 → 12。コードで L と違うのはセル 33 だけで、その中の埋め込みの `analog_core.py`（lzma + base85）を解凍して比べると、違いは 27 行目の `TOP_NEIGHBOURS = 8` → `12` の 1 行だけ（埋め込みの sha256 の assert も解凍した中身と一致） | **定数** | 該当なし（定数） | 該当なし（L と同じ部品） | コードの差分まで（セル 33 の埋め込みを解凍して diff） |
| 4 | romantamrazov「CASMI 2026 \| Spectral Parallax」（版 31、`3f16b828…`）https://www.kaggle.com/code/romantamrazov/casmi-2026-spectral-parallax | Public 0.524（版 31）、Best 0.524 V30 | 最後にセル 41 を 1 本足す（L の 45 セルのうちコードは全部そのまま）: 弱い分子（`SP524_LIBRARY_GATE = 0.825`）で、analog チャネルの上位 5 と仮想 NP 層（VT）の上位 5 のどちらか・両方が推す構造を、上位 8 の中に候補と同じ式の参照が 2 つ以上あり、かつ 1 位か 2 位がその式のときだけ候補にし、ICEBERG と GLACIER の点がどちらも 0.25 以上で、同じ式の参照より差（両方が推すとき 0.045、片方 0.085）をつけて推せば 2〜5 位へ差し込む（1 位と式が違えば 4 位以下）。1 位は動かさない | 構造（新しい並べ替えの規則: analog × VT × 順方向 2 つの合意）。しきい値・差し込む順位は作者の定数 | 規則（学習なし）→ 自前で書き直せる。ただし入力の analog チャネル（`analog_ranker3.txt`）は学習コードが開けない（765140 の問い、`final-selection-rule.md` §8.4） | 規則そのものは可。入力の analog ranker は未確認（765140 は回答なし） | コードの差分まで（セル 41 の `_sp524_*` の関数） |
| 5 | ozertuu「👑 0.524+ CASMI26 Dual-Neural & Physical Isomer」（版 228、`373dbb42…`）https://www.kaggle.com/code/ozertuu/0-524-casmi26-dual-neural-physical-isomer | Public 0.524（ページが表示した版 226）、Best 0.524 V225。版 228 の点はページに無く未確認 | 版 228 は 1（e160 版 2）とバイト一致。版 226 の中身は取っていない | 1 と同じ | 1 と同じ | 1 と同じ | sha256 の一致まで |
| 6 | alexchilton「CASMI26 0.524 \| What Moved the Board: 79 Arms」（版 18、`7b2ba8f5…`）https://www.kaggle.com/code/alexchilton/casmi26-0-524-what-moved-the-board-79-arms | Public 0.524、Best 0.524 V18 | **無し**（コードは L と全部一致。足したのは markdown 3 セル: 作者の 226 提出・79 の「1 つだけ変えた試し」の記録） | 新しい手法なし | 該当なし | 該当なし | markdown だけ（12/06 夜 ① の report Q3 で読んだ。今回はセルの一致を確かめた） |
| 7 | rishabhbafnaiiitd「CASMI26 \| Skip Weak Sims, Guard the Leader」（版 10、`265e4e27…`）https://www.kaggle.com/code/rishabhbafnaiiitd/casmi26-skip-weak-sims-guard-the-leader | Public 0.524、Best 0.524 V10 | (i) 弱い分子の群を後段の前に 1 回だけ計算して共有（`weak_group.json`）、(ii) ICE+GL の順方向の計算を弱くない分子だけにする（STRAT が弱い分子の結果を捨てるので、時間の節約。採点の再実行で 1,500 s の上限・8.75 h の関門に当たらないため、と作者）、(iii) **FCLC**: 弱くない分子で、2〜3 位の異性体を ICEBERG と GLACIER の両方が差をつけて推し、library の一致が弱く、Engine 1 がどれかのスペクトルで 1 位にしていれば 1 位へ上げる（作者は「公開の FCLC のセルと同じ関門」と書く）、(iv) 最後に形式の確認 | (i)(ii) 実行の仕組み（点を変えない設計）、(iii) 構造（1 位の差し替えの規則。関門の値は作者・他のノートの定数）、(iv) 確認 | 規則（学習なし）→ 自前で書き直せる | 規則そのものは可。入力は L と同じ | コードの差分まで（セル 0・40 の markdown、セル 42・45〜48 の見出し） |
| 8 | banany338「CASMI26 \| v66ag explained, public inputs only」（版 22、`d0943357…`）https://www.kaggle.com/code/banany338/casmi26-v66ag-explained-public-inputs-only | Public 0.522（版 22）、Best 0.524 V20 | セル 40「AN2 challenger」: ICE/GL の融合で 1 位を固定（jiyuhao1213 v214 の考え）、ただし AN2 が 2 位に入れた類縁構造だけは、固定しない融合が 1 位にすれば 1 位、しなければ 25 位へ。**版 22 の metadata には ICEBERG・GLACIER のデータセットが無い**（L から 2 件減）。markdown の版の表は版 21 までで、版 22 で ICE/GL の段がどう動いたかは未確認 | 構造（1 位の固定の例外の規則）。作者の markdown の版の表に、ICE/GL の重みの 2 倍・半分などの定数の試しが並ぶ（どれも下がった、作者の申告） | 規則（学習なし）→ 自前で書き直せる | 規則そのものは可。入力は L から ICEBERG・GLACIER を除いたもの | コードの差分まで（セル 0 の markdown、セル 40 の先頭のコメント） |
| 9 | dennis6886「CASMI26 Candidate Rank Stability」（版 12、`92ae2324…`）https://www.kaggle.com/code/dennis6886/casmi26-candidate-rank-stability | Public は版 12 の表示に無し、Best 0.524 V8 | 1（e160）に 3 の `TOP_NEIGHBOURS` 8 → 12 を足し、セル 41 で analog のファイルの sha256 などを記録 | **定数**（e160 の上で） | 該当なし（定数） | 1 と同じ | markdown とセル 41 の先頭まで |
| 10 | davutkursun「CASMI26 V66AG + guarded overlay cell」（版 10、`d971c33a…`）https://www.kaggle.com/code/davutkursun/casmi26-v66ag-guarded-overlay-cell | Public は表示した版 8 に無し、Best 0.524 V4。版 7〜10 は作者の表でも「pending」 | L の後段を作者のヘッダつきで写し（各セルに元のセルの sha256 を記録）、STRAT の後に 3 つ: (v7) **R1R** = 弱い分子は 1 位だけ後段の前の値に戻し、2〜25 位は後段の結果を残す、(v8/v10) **AN2W** = 弱い分子のリストで、類縁チャネルの上位 3（v10 は 5、点の下限 −0.5 → −1.5）を 1 位のすぐ下に入れる、(v9) R1R を負イオンの分子にも広げる。overlay の自作セル（セル 37）は `EXPERIMENT = 'none'` で切ってある | R1R・AN2W は構造（規則）。v10 の上位 3 → 5・下限の変更は定数 | 規則（学習なし）→ 自前で書き直せる。AN2W の入力は analog ranker（4 と同じ問題） | 規則そのものは可。analog ranker は 4 と同じ | コードの差分まで（セル 1 の markdown、セル 33・37〜46 の見出し） |

### L（10 本の共通の土台）と T の差

- L = omerfarukmerey 版 2（Public 0.524、Best 0.524 V1）https://www.kaggle.com/code/omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps
- L の 45 セルのうち 11 セルが V66AG 版 1（33 セル）と sha1 一致。T とは 0 セル一致
- L の入力 = T の 15 データセット ＋ kernel `popwenman/casmi26-scorer-train-v80`（T と同じ）＋ `ahmedberatozer/casmi26-glacier`・`ahmedberatozer/casmi26-iceberg`・`ishankarnick/casmi26-vtpid`（T に無い 3 件）
- L が T に足した段（作者・前の文書の記録から。今回の差分では T とセルが 1 つも一致しないので、段ごとの対応はとっていない）: V66AG の analog チャネル（`c3-candidate-generation-sources.md` §2.1）、式の合意の overlay、AN2（analog の 1 位を 2 位へ）、ICE+GL の異性体の並べ替え（`k520-overlay-ice-gl-diff.md`）、STRAT（弱い分子 = library の最大 cosine < 0.825・外部ライブラリの段が 1 位を変えていない・正イオンだけ、は後段の前のリストに戻す）
- 規則上の危険: T と同じ部品をすべて読むので危険〈不可〉。加えて analog ranker（`analog_ranker3.txt`）は学習コードが開けない（765140、回答なし）

### この回の読み（自前の次の手の材料）

- **上位 10 本に、T 以降の新しい学習済みの部品として入ったのは jnliang の順方向の採点器 4 本（V7・V9・V10・V11）だけ**。ほかは規則（R1R・AN2W・FCLC・Spectral Parallax・AN2 challenger）か定数（近傍の数 8 → 12）。規則はどれも「1 位を守り、弱い分子／弱くない分子で後段の効く場所を分ける」方向にそろっている（STRAT の系統）
- 点の差: 0.524 → 0.526 は +0.002。Public 約 124 分子では 1 分子が 2 位から 1 位に動く量（約 0.004）にも届かず、Public の 1 SE（約 0.035〜0.04）より 1 桁小さい。**Public の差では何も決めない**（オーナーの規則）
- 自前の系統（版 1 ＋ CH2 の段 3 ランカー）への含み（案だけ。この回は何も測っていない）:
  - 順方向の採点器の点を**段 3 ランカーの特徴として入れる**形は、#361（ICEBERG / GLACIER の族 `fwgl`）ですでに設計済み。jnliang の V7〜V11 は学習コードが見つからないので、そのまま入れると規則上の危険が増える。使うなら自前で学習し直す道（kit の模型・損失は CC0）だが、凍結 12/12 に間に合わない見込み（推定）
  - 「弱い分子だけ後段を外す」型（STRAT・R1R・FCLC）は、照会単位の「経路の合意」をランカーの特徴にする #413（族 cons）と向きが近い。規則のしきい値（0.825 など）を写すのは定数の写しなので案にしない
- 前の表（`top-notebooks-2026-11-12.md`）の 6 本と同じ ref は、今回の上位 10 本に無い。同じ作者は ozertuu だけ（slug は `0-500-…` から `0-524-…` に変わっていて、同じカーネルの改名かは未確認。今の版 228 は e160 の写し）

### 再現のコマンド

```
S=~/.hermes/profiles/massspec/cache/scratch/t989
kaggle kernels list --competition enveda-CASMI26-molecule-id-mass-spectra --sort-by scoreDescending --page-size 30 --csv
kaggle kernels pull jnliang/casmi-e160-0524-strat-keep1-6p-h1n1 -p $S/pull/jnliang__casmi-e160-0524-strat-keep1-6p-h1n1 -m   # ほかの 9 本と L・V66AG・T も同様
python docs/research/public-notebooks-table/diff_vs_L.py $S/pull > diff_vs_L.txt
kaggle datasets files jnliang/casmi26-scorer-v10-fwdfrag --page-size 50   # v11-isomercross・v7-crossphys・v9-fwdfrag・v7-xinst も同様
kaggle datasets download jnliang/casmi26-scorer-v10-fwdfrag -f v10_fwdfrag_kit.py -p $S/kits   # 学習ループの grep 用
```

## 取得 2026-12-07 昼（12/07 03:13 UTC = 12:13 JST）

- 計画 2026-12-07 昼 項目 3（#423）。12/07 昼 ① の report Q4 が挙げた新しい上位ノート 1 本だけを足す（上位 10 本の取り直しはしていない）。前の節は書き換えない
- 一覧: `kaggle kernels list --competition enveda-CASMI26-molecule-id-mass-spectra --sort-by scoreDescending --page-size 15 --csv`（03:13:22 UTC）の 2 番目。題は report Q4 の「CASMI26 | LB 0.527 | Analog Neighbours 12」から「CASMI26 LB[0.527] 6-Scorer Fusion + Analog N12」に変わっていた（ref は同じ）
- 取得: `kaggle kernels pull <ref> -p <scratch>/koz -m`、比べる相手の jnliang e160 も同じ時刻に取り直した（.ipynb sha256 `373dbb42…`、前の節の 1 番と同じ版 2）
- ページの点: ヘッドレスのブラウザで 1 ページだけ読んだ（03:13:43 UTC）。読んだテキストに題が入っていることを確かめた

| # | ノート（版） | 点（ページ） | e160 から足した手法 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 11 | kozykappa「CASMI26 LB[0.527] 6-Scorer Fusion + Analog N12」（版 36、sha256 `cc4a041c…`）https://www.kaggle.com/code/kozykappa/casmi26-lb-0-527-6-scorer-fusion-analog-n12 | Public 0.527（ページが表示した版 36）、Best 0.527 V36 | e160（前の節の 1 番、版 2）と 40 セルを比べて、違うのはセル 0 の markdown とセル 32 だけ。セル 32 の違いは 2 行の追加（`ac.TOP_NEIGHBOURS = 12` と、その値を出す print）。analog チャネルの近傍の数 8 → 12（前の節の 3 番 yunlong・9 番 dennis6886 と同じ変更）。kernel-metadata は id・title・code_file・id_no のほかは同じ（データセット 23 件も同じ） | **定数**（e160 の上で） | 該当なし（定数） | 該当なし（e160 と同じ部品）。ノート全体は e160 と同じ（前の節の 1 番） | コードの差分まで（e160 版 2 とのセルごとの diff と metadata の比べ） |

- 読み: 定数の写しなので案にしない（ハイパラ調整の禁止）。baseline の乗り換えの材料にもしない（Public の +0.001〈0.526 → 0.527〉は 1 SE 約 0.035〜0.04 より 1 桁以上小さい）

## 取得 2026-12-07 夕（12/07 08:48〜08:49 UTC = 17:48〜17:49 JST）

- 計画 2026-12-07 夕 項目 3（#427）。12/07 夕 ① の report Q3 が挙げた新しい公開ノート 1 本だけを足す（上位の一覧の取り直しはしていない）。前の節は書き換えない
- 一覧: `kaggle kernels list --competition enveda-CASMI26-molecule-id-mass-spectra --user swx7ppj --csv`（08:49 UTC）で ref・題・lastRunTime 2026-12-07 05:17:36 UTC を確かめた
- 取得と中身: `kaggle kernels pull -m`（12/07 17:19 JST）と中性損失のコードの読みは `neutral-loss-match.md` §1.1・§2（#425）のとおり。この節のために取り直していない
- ページの点: ヘッドレスのブラウザで 1 ページだけ読んだ（08:48:33 UTC）。読んだテキストに題「Neutral Loss RRF」が入っていることを確かめた。テキストに「Score」の語は無く（「Public Score」「Best Score」とも無い）、「Version 1 of 1」「42m 29s · GPU T4 x2」だった

| # | ノート（版） | 点（ページ） | 足した手法 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 12 | swx7ppj「CASMI26 Neutral Loss RRF 535」（版 1、.ipynb sha256 `73d46a3d…6a90`〈`neutral-loss-match.md` §1.1〉）https://www.kaggle.com/code/swx7ppj/casmi26-neutral-loss-rrf-535 | **表示なし**（Public Score・Best Score ともページに無い。題の 535 は作者の申告で、この欄には入れない） | 中性損失の一致の RRF 票: 照会の各スペクトルを前駆体の周りで鏡映（2P − f、0.01 Da の bin）し、候補自身の参照（train.parquet の全装置、前駆体 ±20 ppm）との最大の cosine を照会の中で順位にして、3 本目の RRF の票（`NEUTRAL_LOSS_WEIGHT = 0.5`、`RRF_OFFSET = 3.0`）にする（`neutral-loss-match.md` §2）。土台は L ではなく「0.509+ SOTA Sovereign Apex」系統（最初のセルの見出し。L とのセルの比べはしていない） | 票の経路は**構造**（新しい証拠の経路）。重み 0.5 は作者の定数で、写すなら定数の写し（案にしない）。情報源は既存の lib_* と同じ（`neutral-loss-match.md` §2・§3 (c)） | 規則（学習なし）なので自前で書き直せる。ただし凍結 12/12 までに段 3 の特徴として入れて判定する予定は無い（report Q3） | 足した部品は train.parquet だけを読む規則なので、それ自体は可（自前で書き直す場合）。ノート全体は T の系統と同じ型の入力（fold-safe FPNet・fr3to25・scorer v80 など 17 データセット、report Q3）を読むので、T と同じ型の危険〈不可〉 | コードの差分まで（中性損失のモジュールとその票のセル。ノート全体のセルの比べはしていない） |

- 読み: 点が表示されていないので、乗り換えの材料にしない（オーナーの規則では表示されていても Public の差では決めない）。考え方は `neutral-loss-match.md`（#425）で「同じ構造の参照との一致」で既存の lib_* と同じ情報源と読んだ

## 取得 2026-12-07 夜（12/07 14:12〜14:2x UTC = 23:12〜23:2x JST）

- 計画 2026-12-07 夜 項目 1（#431）。12/07 夜 ① の report Q1 が挙げた新しい上位ノート 1 本だけを足す（上位の一覧の取り直しはしていない）。前の節は書き換えない
- 一覧: `kaggle kernels list --competition enveda-CASMI26-molecule-id-mass-spectra --search "Rank-1 Swap" --page-size 20 --csv`（14:1x UTC）の 1 行目で ref `sanpier/casmi26-lb-0-531-neural-rank-1-swap`・題・lastRunTime 2026-12-07 00:11:49 UTC を確かめた。版は Kaggle API の `get_kernel` の `current_version_number` = 2
- 取得: `kaggle kernels pull <ref> -p <scratch>/sanpier531 -m`（14:12 UTC）。.ipynb sha256 `266918c6cc6284dadb3c9c4c7dc36ff913508ca76e2efc615a132f3aef06d5e9`（① の記録 `266918c6cc62…` と一致）、43 セル。比べる相手の kozykappa（前の昼の節の 11 番）も同じ時刻に取り直した: .ipynb sha256 `cc4a041c7318537685e791dfc1236085f6d72e1c413f74f1146819493bd8acc8`（昼の節の版 36 と同じ値）、40 セル
- ページの点: **この節のためには読んでいない**。12/07 夜 ① の記録（headless の `document.body.innerText`、22:2x JST）: Public Score 0.531、Best Score 0.531 V1、Version 1 of 2。**採点されたのは V1、比べたのは pull した版 2**。作者は「版 2 は説明を足しただけ」と書くが、V1 は取っていないので未確認
- セルの比べ方: 各セルのソースの sha256 の列を `difflib.SequenceMatcher` で並べた（kozykappa のセル番号 → sanpier のセル番号、0 始まり）。`dataset_sources`・`kernel_sources`・`docker_image` は `jq` で取り出して diff し一致

| # | ノート（版） | 点（ページ） | kozykappa 0.527 から足した手法 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 13 | sanpier「🚀 CASMI26 LB 0.531 \| Neural Rank-1 Swap」（版 2、.ipynb sha256 `266918c6…d5e9`）https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap | Public 0.531、Best 0.531 V1（① の記録。採点は V1、比べたのは版 2） | セルの差は 4 か所: koz 0 → san 0・1（markdown）／ koz 31・32 → san 32・33（32 は `analog_core.py` の埋め込みの sha256 が `ea75f345…` → `1bdd246a…` の 1 行、33 は `ac.TOP_NEIGHBOURS = 12` とその print の 2 行が無い）／ koz 36 → san 37（e160 のセルの圧縮文字列 `_E160_CELL35_Z` の 1 行。作者の申告では状態を書き出す 1 行、展開はしていない）／ san 40（markdown）・41（新しいコード 17,252 字）の挿入。セル 41: 順方向の予測（ICEBERG・GLACIER）が 1 つも点を付けていないリストで、同じ式で別の InChIKey-14 の候補を V10・V9・V7 CrossPhys・V11 の 4 つすべてが 1 位より上に置くとき、一致した差の最小が大きい順に上限の数のリストだけその候補を 1 位にする（`C2_ARM = 'a'`）。定数: **セル 41:20** `C2_CAP = {'a': 15, 'b': 15, 'c': 25}.get(C2_ARM, 25)`（arm a で 15。同じ行のコメント「molecules probed at most (of 400; ~1/3 public) … decode needs slot-1 hits <= 3」）、**セル 41:21** `C2_LIB_GUARD = 0.825`、**セル 41:22** `C2_START_MAX_H = 8.80`（`ast.parse` で代入を拾い、セルのソースの行番号〈1 始まり〉で引用） | 後処理の規則（新しい証拠は無く、既存の 4 スコアラーの点の合意で 1 位を入れ替える）。**定数 15・0.825 を持つ**うえ、15 は「Public で当たりを読む」ための数（同じ行のコメント）で、**Public の探りの作り** | 学習なし（後処理だけ）。規則なので自前で書き直せるが、写すなら定数の写し | 足したセルは e160 のセルが書き出した V10・V9・V7 CrossPhys・V11 の点を読むだけ（新しい入力なし）。入力は kozykappa と同じ（`dataset_sources`・`kernel_sources`・docker が一致）なので、ノート全体の危険は kozykappa（＝ e160、前の節の 1 番）と同じ | コードの差分まで（kozykappa 版 36 とのセルごとの diff。セル 41 は先頭の 1〜40 行（コメント・定数・重み）を読んだ。37 の圧縮文字列は展開していない） |

- 読み: **乗り換えない・候補にしない**。定数（15・0.825）の写しになり（ハイパラ調整の禁止）、Public の +0.004（0.527 → 0.531）は Public 約 125 分子で 1 分子の逆数順位が 0.5 動いた大きさで 1 SE（約 0.035）の内側。「証拠の経路が一致したら上げる」考えは自前の族 cons（#413、7 経路の合意の 5 列を段 3 の特徴にする）で既に判定して**不採**（[#413 issuecomment-7464609929](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/413#issuecomment-7464609929)）なので、新しい根拠にはならない

## 取得 2026-12-08 朝（12/07 20:3x UTC = 12/08 05:3x JST）

- 計画 2026-12-08 朝 項目 3（#433）。12/08 朝 ① の report Q2 が挙げた、スコア順の上位に新しく出た 2 本だけを足す（上位の一覧の取り直しはしていない）。前の節は書き換えない
- 取得: `kaggle kernels pull <ref> -p <scratch>/nb1208m/{miz,ban} -m`（12/08 05:3x JST）。.ipynb の sha256 は 2 本とも ① の取得（`nb1208d/`、04:09 JST）と一致
- ページの点: **この節のためには読んでいない**。12/08 朝 ① の記録（headless、04:1x JST）: mizeroluckygall は Public 0.531・Best 0.531 V2、banany338 は Public 0.531・Best 0.531 V24（題の 0.522 は作者の申告で、採点と違う）。pull した版がページの採点の版かは確かめていない
- セルの比べ方: 前の節の 13 番（sanpier 版 2、.ipynb sha256 `266918c6…d5e9`）と、各セルのソースの sha256 の列を `difflib.SequenceMatcher`（autojunk なし）で並べた。コードセルだけの列と全セルの列の両方。`dataset_sources`・`kernel_sources`・`competition_sources` は JSON で比べて一致（`docker_image` は mizeroluckygall だけ sanpier と違う〈① の report Q2 の記録と同じ〉。下の表の「同じ入力」はこの 3 つの sources の意味）

| # | ノート（版） | 点（ページ） | sanpier 0.531 版 2 との差 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 14 | mizeroluckygall「CASMI26 · Six-Model Fusion + Neural Rank-1 Swap」（.ipynb sha256 `ed0d878b…45aa`）https://www.kaggle.com/code/mizeroluckygall/casmi26-six-model-fusion-neural-rank-1-swap | Public 0.531、Best 0.531 V2（① の記録） | 43 → 63 セル。コードセルは 40 → 40 で、**違うのは最後のコードセル 1 つ**（san のコードセルの 40 本目〈0 始まり 39〉= セル 42、1,186 字 → 1,131 字）: 同じ確かめ（analog の候補が出たこと、submission.csv の id が sample と同じ、各行 25 件以内）に説明の 1 行を足し、`000-v66ag-proof.json` を書いて print する 4 行（`_v66ag_artifact = dict(…` 2 行・write・print）を、print 1 行に置き換えた。submission.csv を書き換える行は無い。ほかは markdown の書き換え・追加（全セルの並べで等しくない区間は 20、そのうち最後の区間〈san 42 → miz 60〜62〉がこのコードセルを含む） | 構造の差なし（確かめのセルの書き換えと説明だけ） | 該当なし（新しい部品なし） | sanpier（13 番）と同じ入力なので同じ | コードの差分まで（コードセルの差は全文を読んだ。markdown は読んでいない） |
| 15 | banany338「CASMI26 0.522 explained \| ICE/GL rank-1 lock」（.ipynb sha256 `c7b3f513…6057`）https://www.kaggle.com/code/banany338/casmi26-0-522-explained-ice-gl-rank-1-lock | Public 0.531、Best 0.531 V24（① の記録） | 43 → 41 セル。**コードセルの差は 0**（40 → 40、すべて sha256 一致）。先頭の markdown 2 セル → 1 セル、san のセル 40（markdown）を削除 | 構造の差なし（説明だけ） | 該当なし（新しい部品なし） | sanpier（13 番）と同じ | コードの差分まで（セルの sha256 の並べ） |

- 計画の文（「2 本ともコードセルの差 0」）との違い: 0 だったのは banany338 だけで、mizeroluckygall は最後の確かめのコードセル 1 つが違う（① の report Q2 の本文にも書かれている）。違いは提出の中身に効かない確かめのセルなので、読みは変わらない
- 読み: **乗り換えない・候補にしない**。2 本とも sanpier 0.531（13 番）の写しに説明を足したもので、新しい構造（候補源・証拠の経路・学習した部品）は無い。13 番と同じく定数（15・0.825）の写しにもなる

## 取得 2026-12-09 朝（12/08 19:19〜19:24 UTC = 12/09 04:19〜04:24 JST）

- 計画 2026-12-09 朝 項目 3（#446）。12/09 朝 ① の公開ノートの調査（`workspace/casmi_daily/research_dawn/notebooks_1209.md`、リポジトリの外）が pull して比べた 4 本のうち、jnliang（e160 の作者）の 1 本だけを足す。前の節は書き換えない。**この節のために pull・ページの読み取りはしていない**
- 一覧と取得（① の記録）: `kaggle kernels list --competition enveda-CASMI26-molecule-id-mass-spectra --sort-by scoreDescending --page-size 30`（19:19 UTC）の 8 番目。`kaggle kernels pull jnliang/casmi-e167-verbatim-sanpier-0531-r1swap -p <scratch>/nb1209d/… -m`（19:21 UTC）
- この節を書くときに確かめたこと（12/09 06:2x JST、scratch に残っていた pull の結果を読んだ）: .ipynb の sha256 `13cd79ffce0594f70a919e751995c4eafba39e9c0b0a21129fac44d8eb156df2`、43 セル（コード 40）、kernel-metadata の `dataset_sources` 23 件・`kernel_sources` 1 件
- セルの比べ（① の記録。比べた相手 = 前の節の 15 番 banany338 の取得〈sanpier 版 2 とコードセル 40/40 一致〉。各セルのソースの sha256 の列を `difflib.SequenceMatcher(autojunk=False)` で並べた）: **コードセルの差 0（40/40 の sha256 が一致）**。全セルでは markdown だけが違う（先頭 1 → 2 セル、位置 40 に markdown 1 つ）。`dataset_sources`・`kernel_sources`・`competition_sources` も一致。**比べた相手の取得は scratch から消えていて、この節のためには数え直していない**（① の `cmp.json` の `code_diff_ops` が空であることだけ読んだ）
- ページの点: **未確認**。① の回は、CLI・API のどれにも点の列が無く、ログインしていないブラウザではノートの一覧が描かれなかった（`notebooks_1209.md` 6 行）。版の番号も取っていない（未確認）

| # | ノート（版） | 点（ページ） | sanpier 0.531 版 2（13 番）との差 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 16 | jnliang「casmi-e167-verbatim-sanpier-0531-r1swap」（版は未確認、.ipynb sha256 `13cd79ff…6df2`）https://www.kaggle.com/code/jnliang/casmi-e167-verbatim-sanpier-0531-r1swap | **未確認**（ページを読んでいない。題の 0531 は作者の申告で、この欄には入れない） | **コードセルの差 0**（40 → 40、すべて sha256 一致。① の記録）。43 セルのうち違うのは markdown だけ。入力の 3 つの sources も同じ | 構造の差なし（写し。定数も変えていない） | 該当なし（新しい部品なし。ノートの中に学習のループは無い: ① が `for epoch`・`optim.`・`loss.backward`・`.fit(`・`train(` を grep して 0 件） | sanpier（13 番）と同じ | コードの差分まで（① のセルの sha256 の並べ。この節では .ipynb の sha256 とセルの数だけ確かめた） |

- 読み: **乗り換えない・候補にしない**（13〜15 番と同じ理由。定数 15・0.825 の写しになり、新しい構造は無い）。e160（1 番）の作者自身が sanpier 0.531 の写しを公開した、という事実の記録
- ① の回が pull したほかの 3 本（kchuang `casmi26-e367-nb16-on-531` = 近傍の数 12 → 16 の定数、banany338 `casmi26-0-531-explained-small-experiments` = `C2_LIB_GUARD` 0.825 → 0.70 の定数、sachchidanandadaki `casmi26` = 14 番 mizeroluckygall の写し）は、この回は行にしていない。① の記録のまま（数え直していない）
- 夜の計画（12/08 夜 項目 2）にあった ozertuu `casmi26-public-lb-0-531-neural-rank-1-swap-on`、listenj `casmi26-s2cap30`・`casmi26-s2cap8` の 3 行と、ページの Public Score の読み取りは、この回に入れていない（3 本は pull していない。次の回に渡す、#446）

### LB の 0.531 の同点の塊（2026-12-08T19:23:40 UTC の CSV）

- `kaggle competitions leaderboard … -d` の CSV（ファイル名の時刻 2026-12-08T19:23:40、順位つき 7,151 行）を 12/09 06:2x JST に数え直した: 上位 10% の境目は 715 位（int(7151 × 0.10)）で、その点は **0.531**。**0.531 の同点は 918 チーム（191〜1108 位）で、境目の 715 位は塊の内側**
- 同点は先にその点に届いた順に並ぶので、いまから 0.531 の写しを出すと塊の末尾（約 1109 位）に並び、Public では銅に入らない（① の読み、#365 issuecomment-7529038113 の事実 5）。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは「写しでは銅に届かない」という位置の記録

## 取得 2026-12-09 昼（① 10:1x JST 取得・12/09 昼 #448 で追加）

- 計画 2026-12-09 昼 項目 3（#448）。12/09 昼 ① の公開ノートの調査（report_2026-12-09_noon.md 64 行・リポジトリの外。一覧: research_noon/kernels_top30.txt・10:10 JST 取得）が pull した 2 本を行にする。前の節は書き換えない。朝の節の 140 行で次の回に渡した ozertuu 新 slug はこの節の 17 番で足す（140 行はそのまま残す）。
- 朝の節の 140 行で次の回に渡した listenj の 2 本（casmi26-s2cap30・casmi26-s2cap8）とページの Public Score の読み取りは、この回にも入れていない（Issue #448 の範囲外・次の回に渡す）。
- 取得: ① の pull の結果（scratch/nb1209noon/・12/09 10:1x JST）が残っていたので、この節で sha256 とセルの比べを数え直した（11:58:35〜12:00:43 JST）。比べ相手の e167 は ① の朝の pull（scratch/nb1209d/・.ipynb sha256 `13cd79ff…6df2`・16 番の記録値と一致）。ページの点はこの節では読んでいない（browser 0）。版番号は取っていない（未確認）。
- ozertuu の .ipynb sha256 = `ed0d878bcf4f12b2ccbfa11e9a2bbc65116acbc89b4c63ea9e0e93a2166745aa`。mizeroluckygall（14 番）の記録値 `ed0d878b…45aa` の先頭 ed0d878bcf4f12b2（report 64 行）と末尾 45aa が一致 → miz 版のバイト一致写し（① の記録。miz の pull は残っていないので全バイトの比べはしていない。記録値の sha256 の先頭・末尾の一致が根拠）。

| # | ノート（版） | 点（ページ） | 比べ相手との差 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 17 | ozertuu「CASMI26 · Public LB 0.531 \| Neural Rank-1 Swap on」（版は未確認、.ipynb sha256 `ed0d878b…45aa`）https://www.kaggle.com/code/ozertuu/casmi26-public-lb-0-531-neural-rank-1-swap-on | **未確認**（ページを読んでいない。題の 0.531 は作者の申告で、この欄には入れない） | mizeroluckygall（14 番）のバイト一致写し（sha256 が記録値と一致）。e167（16 番・sanpier verbatim）との比べ: **コードセル 39/40 が一致**・違うのは最後のコードセルだけ（1,186 字 → 1,131 字: コメント 1 行の追加・`000-v66ag-proof.json` を書いて print する 4 行の削除・print 1 行の追加。14 番の sanpier との差と同型）。metadata の `dataset_sources`（23 件）・`kernel_sources`・`competition_sources` は一致・`docker_image` は e167（16 番）と異なる（37c64f… vs fc720c…。14 番の miz が sanpier と違う記録と同じ状況。miz と同じかは miz の pull が残っていないので未確認） | 構造の差なし（写し。定数も変えていない） | 該当なし（新しい部品なし） | sanpier（13 番）と同じ | コードの差分まで（この節で sha256・e167 とのコードセルの sha256 の並べ・最後のセルの diff を数え直した。markdown は読んでいない） |
| 18 | abhirupdas10「LB 0.531 Score Notebook」（新版・版は未確認、.ipynb sha256 `d0825744…4622`・lastRunTime 2026-12-09 00:12:18 UTC〈kernels_top30.txt 20 行〉）https://www.kaggle.com/code/abhirupdas10/lb-0-531-score-notebook | **未確認**（ページを読んでいない。題の 0.531 は作者の申告で、この欄には入れない） | 前の版との差は先頭コードセルの**定数 1 行 `CUSTOM = dict(w_top=0.25→0.60, w_mid=0.75, rescue=0)`**（融合の重み。① の記録・report 64 行。この節で pull の CUSTOM 行が w_top=0.60・コメント行は 0.25 のままを確認した。前の版の pull は無いので 1 行の差は数え直していない）。58 セル（コード 40）・metadata の datasets 23 件・kernel_sources popwenman/casmi26-scorer-train-v80（sanpier 系と同じ）。e167（16 番）との比べ: コードセル 39/40 が一致・差は先頭コードセル（コードセル 0 番・全体のセル 3）の CUSTOM 行だけ（この節で数え直した・docker_image は e167 と同じ fc720c…） | **定数** | 該当なし（定数） | 該当なし（sanpier 系と同じ部品） | コードの差分まで（① の記録＋この節で CUSTOM 行と metadata を確認） |

- 読み: **どちらも乗り換えない・候補にしない**。17 番は 14 番（sanpier 0.531〈13 番〉の写し）の写しで、新しい構造は無く、定数（15・0.825）の写しにもなる（13〜15 番と同じ理由）。18 番の差は定数 w_top 0.25→0.60 の 1 行で、**ハイパラ調整の禁止に該当・案にしない**。

### LB の 0.531 の同点の塊（2026-12-09T01:10:21 UTC の CSV・12/09 昼に追加）

- ① が取得した CSV（ファイル名の時刻 2026-12-09T01:10:21・benchmark 1 行を含む 7,167 行・チーム 7,166。summary.json を research_noon/ に写した）から 12/09 12:00:43 JST に直接数え直した: 上位 10% の境目は 716 位（int(7167 × 0.10)）で、その点は **0.531**。**0.531 の同点は 1,020 チーム（211〜1230 位）で、境目の 716 位は塊の内側**。朝の記録（前の節: 918 チーム・191〜1108 位・CSV 2026-12-08T19:23:40）はそのまま残し、これは昼の値（+102）。自チームは 2468 位 taichiiiii 0.511（TeamMemberUserNames で照合）。
- 朝の節と同じ: 同点は先にその点に届いた順に並ぶので、いまから 0.531 の写しを出すと塊の末尾（約 1231 位）に並び、Public では銅に入らない。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは「写しでは銅に届かない」という位置の記録。

## 取得 2026-12-09 夕（① 16:1x JST 取得・12/09 夕 #452 で追加）

- 計画 2026-12-09 夕 項目 2（#452）。夕 ① の公開ノートの調査（report_2026-12-09_eve.md 56〜62 行・リポジトリの外。一覧: research_1209eve/nb/kernels_top30_eve.txt・16:1x 取得）が pull した 4 本と 0.531 の塊を行にする。前の節は書き換えない。昼の節の 150 行で次の回に渡した listenj の 2 本（casmi26-s2cap30・casmi26-s2cap8）はこの節の 19・20 番で足す（150 行はそのまま残す）。
- 取得: 夕 ① の pull の結果（scratch/eve1209/nb/・12/09 16:08〜16:33 更新）を research_1209eve/nb/ に写した（18:01:41 JST・21/21 ファイルのサイズ照合）。この節で sha256・セルの比べ・定数を数え直した（18:03〜18:04 JST・記録: k1_f95ab6dd/evidence_notebooks.json・リポジトリの外）。比べ相手: banany338 の朝の版（scratch/nb1209d/・12/09 04:21 JST 取得〈report 59 行〉・sha256 `6d7f80c6…8e99`）、e167（同じ nb1209d/・`13cd79ff…6df2`・16 番の記録値と一致）、ozertuu の昼の版（scratch/nb1209noon/・`ed0d878b…45aa`・17 番の記録値と一致）。ページの点はこの節では読んでいない（browser 0）。listenj 2 本のページの値は夕 ① が headless で読んだ記録（report 60 行）。版番号は取っていない（未確認）。
- 5 本とも metadata の `dataset_sources` 23 件・`kernel_sources` popwenman/casmi26-scorer-train-v80・`competition_sources` enveda-CASMI26-molecule-id-mass-spectra（この節で数え直した・report 62 行と一致）。

| # | ノート（版） | 点（ページ） | 比べ相手との差 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 19 | listenj「Casmi26 s2cap30」（版は未確認、.ipynb sha256 `d8c5346f…e92b`・lastRunTime 2026-12-07 21:41:11 UTC〈kernels_top30_eve.txt〉）https://www.kaggle.com/code/listenj/casmi26-s2cap30 | Public 0.531・Best 0.531 V1（夕 ① が headless で読んだ記録・report 60 行。Runtime 49m49s・GPU T4 x2・Version 1 of 1・Apache 2.0） | e167（16 番）との比べ: **コードセル 40/40 が一致・コードの差はコードセル 38 番（全体のセル 41）の 1 行だけ**: `C2_CAP` の 'a' 15→30（**定数**。この節で数え直した: 行の diff は -1/+1）。markdown はセル 0 の jnliang の見出し 4 行の削除（全体のセル 0・この節で数え直した）。43 セル（コード 40）・入力の 3 つの sources も同じ | **定数**（e167・sanpier 系の上） | 該当なし（定数） | 該当なし（sanpier 系と同じ部品） | コードの差分まで（この節でセルの sha256 の並べと C2_CAP 行の diff を数え直した。ページの点は ① の記録） |
| 20 | listenj「Casmi26 s2cap8」（版は未確認、.ipynb sha256 `f5a256fb…1ad1`・lastRunTime 2026-12-07 22:12:08 UTC〈kernels_top30_eve.txt〉）https://www.kaggle.com/code/listenj/casmi26-s2cap8 | Public 0.531・Best 0.531 V1（夕 ① が headless で読んだ記録・report 60 行。Runtime 48m24s・GPU T4 x2・Version 1 of 1・Apache 2.0） | 19 番と同じ: コードの差はコードセル 38 番（全体のセル 41）の `C2_CAP` 'a' 15→8 の 1 行だけ（**定数**）・markdown はセル 0 の見出し 4 行の削除（この節で数え直した） | **定数** | 該当なし（定数） | 該当なし（sanpier 系と同じ部品） | コードの差分まで（19 番と同じ） |
| 21 | banany338「CASMI26 0.531 explained + small experiments」新版 V3（版は未確認、.ipynb sha256 `b5ee6b66…5a61`・lastRunTime 2026-12-09 02:32:27 UTC〈kernels_top30_eve.txt〉）https://www.kaggle.com/code/banany338/casmi26-0-531-explained-small-experiments | **未読**（ページを読んでいない。V3 は pending〈作者の markdown の申告〉） | 朝の版（nb1209d・sha256 `6d7f80c6…8e99`・`C2_LIB_GUARD` 0.70 の V2）との差は markdown セル 0 と全体のセル 39（コードセル 38 番・0 始まり。report 59 行の「コードセル 39」は全体の番号）だけ。**規則の変更**: `C2_AGREE_A = 3`（arm a の challenger は 4 神経スコアラー中 3 つが leader より上でよい・前は全部 4。順位は 3 番目に大きい z gap。セル 39:21・158〜161）。`C2_LIB_GUARD` 0.70→0.825（セル 39:22）・cap 15 はそのまま（セル 39:20）。作者の markdown: V1（cap 20）・V2（guard 0.70）はどちらもちょうど 0.531・各 tweak は public の約 1 分子しか触らない（~130 public molecules・作者の申告） | 構造（規則の変更: 合意の数 4→3）。guard 0.825 の戻しは定数 | 規則（学習なし）→ 自前で書き直せる。写すなら定数・規則の写し（案にしない） | 規則そのものは可。入力は sanpier 系と同じ（datasets 23・v80） | コードの差分まで（この節でセルの並べ・定数・markdown の版の表を数え直した。ページの点は未読） |
| 22 | ozertuu「CASMI26 · Public LB 0.531 \| Neural Rank-1 Swap on」新版（版は未確認、.ipynb sha256 `5e10bbe6…3480`・lastRunTime 2026-12-09 01:27:28 UTC〈kernels_top30_eve.txt〉）https://www.kaggle.com/code/ozertuu/casmi26-public-lb-0-531-neural-rank-1-swap-on | **未確認**（ページを読んでいない。題の 0.531 は作者の申告で、この欄には入れない） | 昼の版（17 番・`ed0d878b…45aa`）との比べ: **差はセル id の有無だけ**（夕の版はセル id を持たない・昼は 63/63 に id あり）。ソース 63/63 セル一致・outputs・execution_count・ノート metadata 一致（この節で数え直した）。新しい構造なし | 構造の差なし（写し） | 該当なし（新しい部品なし） | sanpier（13 番）と同じ | sha256 とセル id・ソース・outputs・metadata の比べまで（この節で数え直した） |
| 23 | davutkursun「CASMI26 V66AG + guarded overlay cell」新版（版は未確認、.ipynb sha256 `a2027724…80b5`・lastRunTime 2026-12-07 19:40:09 UTC〈kernels_top30_eve.txt〉）https://www.kaggle.com/code/davutkursun/casmi26-v66ag-guarded-overlay-cell | **未読**（ページを読んでいない・report 61 行） | 表の 10 番の記録は版 10（`d971c33a…`）。古い版の pull は残っていない（scratch/t989 は消えた）ので古い版との差は数え直していない。夕 ① の記録（report 61 行）: コード 41 セル・jnliang base との差は analog channel の nb 8→12＋query spectra 6→10（定数）。この節で確かめたもの: 43 セル（コード 41）・セル 33:16 のパッチ `('TOP_NEIGHBOURS', '8', '12'), ('MAX_QUERY_SPECTRA', '6', '10')`・V66AG 形（omerfarukmerey）の analog channel（セル 34）・overlay v3.2（セル 38）・weak-group/late-stage のセル（セル 39〜42・omerfarukmerey 0.524 のスナップショット）。jnliang base との全セルの比べは数え直していない | 定数（nb 8→12・query spectra 6→10）と規則（overlay。`EXPERIMENT='none'` で切ってある・セル 38:48） | 規則（学習なし）→ 自前で書き直せる。定数の写しは案にしない | 入力は sanpier 系と同じ（datasets 23・v80）。analog ranker は 4 番と同じ問題 | コードの差分まで（この節でセルの数・パッチの定数・overlay の印を確かめた。古い版との差は ① の記録・ページの点は未読） |

- 注記（sha256）: ipynb の sha256 は実行し直しで変わりうる。同じ中身かはコードセルのソースで比べる（report_2026-12-09_eve.md 89 行の文面。ozertuu の昼→夕が例: sha は変わったがソース 63/63 は一致）。
- 読み: **どれも乗り換えない・候補にしない**。19・20 番は定数（cap 30/8）の写し、21 番は規則の変更（合意 3/4）と定数（guard 0.825）で、ハイパラ調整の禁止に当たる（夕 ② の計画「採らなかった候補」と同じ）。22 番は写しで新しい構造は無く、23 番は定数と規則（overlay は切ってある）。baseline（sanpier 0.531 系）より上の新しい構造は無い（report 56 行）。

### LB の 0.531 の同点の塊（2026-12-09T07:08:44 UTC の CSV・12/09 夕に追加）

- research_1209eve/lb/ に写した CSV（ファイル名の時刻 2026-12-09T07:08:44・benchmark 1 行を含む 7,182 行・チーム 7,181）から 12/09 18:02:06 JST に直接数え直した: 上位 10% の境目は 718 位（int(7182 × 0.10)）で、その点は **0.531**。**0.531 の同点は 1,085 チーム（231〜1315 位）で、境目の 718 位は塊の内側**。昼の記録（前の節: 1,020 チーム・211〜1230 位・CSV 2026-12-09T01:10:21）はそのまま残し、これは夕の値（**5 時間 58 分で +65**）。自チームは 2488 位 taichiiiii 0.511（TeamMemberUserNames で照合・L74。昼 2468 位から 20 後退・チーム +15）。lb_summary_eve.json（block 1085・cut_rank 718・own 2488）と一致。
- 朝・昼の節と同じ: 同点は先にその点に届いた順に並ぶので、いまから 0.531 の写しを出すと塊の末尾（約 1316 位）に並び、Public では銅に入らない。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは「写しでは銅に届かない」という位置の記録。

## 取得 2026-12-09 夜（① 22:07 JST 取得・12/10 朝 #455 で追加）

- 計画 2026-12-10 朝 項目 4（#455）。夜 ① の公開ノートの調査（report_2026-12-09_night.md 60〜64 行・リポジトリの外。一覧: scratch/night1209/kernels_top30_night.txt・22:07 取得）の新版 2 本を行にする。前の節は書き換えない。15 番（`c7b3f513…6057`）は触らない。
- 取得: 夜 ① の pull が scratch/night1209/nb/（abhirup・banany_icegl）に残っていたので、この節で sha256・セルの差・定数を数え直した（12/10 06:3x JST・記録: scratch/t_623b6371/nb_recount.json・リポジトリの外）。abhirup の比べ相手 = 昼の pull（scratch/nb1209noon/abhirupdas10・`d0825744…4622`・18 番の記録値と一致）。banany の比べ相手の e167（scratch/nb1209d/）は scratch から消えているので、e167 との 10 行の差は ① の記録の転記（数え直していない）。ページの点は 2 本とも読んでいない（browser 0）。版番号は取っていない（未確認）。
- lastRunTime（kernels_top30_night.txt・この節で確認）: abhirupdas10 2026-12-09 13:00:40 UTC・banany338 2026-12-09 13:07:20 UTC。

| # | ノート（版） | 点（ページ） | 比べ相手との差 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 24 | abhirupdas10「LB 0.531 Score Notebook」新版（版は未確認、.ipynb sha256 `629ef922…e24b`・lastRunTime 2026-12-09 13:00:40 UTC）https://www.kaggle.com/code/abhirupdas10/lb-0-531-score-notebook | **未確認**（ページを読んでいない。題の 0.531 は作者の申告で、この欄には入れない） | 昼の版（18 番・`d0825744…4622`）との差は **58 セル中 2 セルだけ**（この節で数え直した・セル番号は 0 始まり）: セル 1 の markdown の uniqueness mark「(1)」→「(1) 2」と、セル 3（先頭コードセル）12 行目の**定数 1 行 `CUSTOM = dict(w_top=0.60→0.10, w_mid=0.75, rescue=0)`**。コードセル 40 のうち違うのは先頭だけ。ノートの metadata と kernel-metadata.json は一致（この節で数え直した） | **定数** | 該当なし（定数） | 該当なし（sanpier 系と同じ部品） | コードの差分まで（この節でセルの差と metadata を数え直した。ページの点は未読） |
| 25 | banany338「CASMI26 0.522 explained \| ICE/GL rank-1 lock」新版（版は未確認、.ipynb sha256 `9e9d458c…5da4`・lastRunTime 2026-12-09 13:07:20 UTC）https://www.kaggle.com/code/banany338/casmi26-0-522-explained-ice-gl-rank-1-lock | **未読**（ページを読んでいない） | jnliang e167（16 番・sanpier とコード 40/40 一致）との差は**最後から 2 番目のコードセル**（コード 0 始まり 38・全体 0 始まり 39・41 セル/コード 40）の **10 行（追加 8・削除 2）**= ① の記録の転記（比べ相手の pull が scratch から消えているため数え直していない）。実行される差は**定数 `C2_LIB_GUARD` 0.825→0.95**（セル 22 行目・この節で数え直した）。`C2_C_REAL = False` の追加（セル 20 行目・この節で数え直した。コメント「V27 tried True: 0.531, no change」= 作者の申告・未確認）により **arm c real の新しい経路はこの版では動かない**。markdown は先頭 2→1 セル・e167 の説明セルの削除・metadata の kaggle/papermill は作者の 12/07 の実行記録（いずれも ① の記録） | **定数**（LIB_GUARD）。arm c real は構造の追加だが False で無効 | 該当なし（定数。無効の経路は実行されない） | sanpier（13 番）と同じ | コードの差分まで（この節で sha256・セルの数・定数 2 つを数え直した。e167 との 10 行の差は ① の記録・ページの点は未読） |

- 読み（夜 ① の Claude Q3 (b)・report_2026-12-09_night.md 108 行の転記）: **2 本とも候補にしない・baseline の乗り換えも不要**。abhirup の差は定数 w_top 0.60→0.10、banany の実行される差は定数 C2_LIB_GUARD 0.825→0.95（arm c real は False で無効）で、定数だけの違いで出せばハイパラ調整の禁止に当たる（原文では【推論】の印）。baseline（sanpier 0.531 系）より上の新しい構造は無い（report_2026-12-09_night.md 60〜64 行）。

### LB の 0.531 の同点の塊（2026-12-09T19:08:10 UTC の CSV = 12/10 04:08 JST 取得・12/10 朝に追加）

- 朝 ① が取得した CSV（ファイル名の時刻 2026-12-09T19:08:10・benchmark 1 行〈simple_benchmark〉を含む 7,209 行・チーム 7,208。scratch/lb_1210dawn/・記録: scratch/t_623b6371/lb_recount.json）から 12/10 06:3x JST に直接数え直した: 上位 10% の境目は 720 位（int(7209 × 0.10)）で、その点は **0.531**。**0.531 の同点は 1,247 チーム（289〜1535 位）で、境目の 720 位は塊の内側**。0.532 以上は 288 チーム。自チームは 2559 位 taichiiiii **0.511**（TeamMemberUserNames の完全一致で照合・L74。正の対照: 完全一致は必ず当たる 1 行を返した。部分一致 'taichi' は 4 行〈他チーム taichiii 2126 位を含む〉に当たるので使わない）。境目との差 **−0.020**。
- 塊の推移: **918**（CSV 2026-12-08T19:23:40・朝の節の記録。その CSV は scratch に残っていない）→ **1,182**（CSV 2026-12-09T13:07:29・この節で数え直した: 7,196 行・境目 719 位・塊 270〜1451 位・0.532 以上 269）→ **1,247**（この CSV）。昼の 1,020（CSV 01:10:21）・夕の 1,085（CSV 07:08:44）は前の節にある。
- 朝・昼・夕の節と同じ: 同点は先にその点に届いた順に並ぶので、いまから 0.531 の写しを出すと塊の末尾（約 1536 位）に並び、Public では銅に入らない。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは「写しでは銅に届かない」という位置の記録。

## 取得 2026-12-10 夕（① 16:1x JST 取得・12/10 夕 #461 で追加）

- 計画 2026-12-10 夕 項目 2（#461）。夕 ① の公開ノートの調査（report_2026-12-10_eve.md 51〜54 行〈§5b〉と 72 行〈§7 Q2〉・リポジトリの外。一覧: `nb_lb_1210eve/kernels_p1.csv`・2026-12-10T07:13:31Z 取得）の新しい 1 本と新版 3 本を行にする。前の節は書き換えない（21・24・25 番はそのまま残し、新版は新しい番号で足す）。
- 取得: 夕 ① の pull の結果（scratch/nb_lb_1210eve/・07:13:31〜07:18 UTC。27 番の pull だけ 07:23:06 UTC〈fetch_log.txt〉）を `workspace/casmi_daily/e1_docs_1210eve/nb_lb_1210eve/` に写した（49 ファイル・sha256 は同じフォルダの上の manifest_e1.json・原本と 49/49 一致）。この節で sha256・セルの比べ・定数・metadata を数え直した（12/10 18:1x JST・記録: e1_docs_1210eve/recount/nb_recount.json・nb_recount_vs_night.json・リポジトリの外）。比べ相手: e167（同じフォルダの jnliang_pull/・.ipynb sha256 `13cd79ff…6df2`・16 番の記録値と一致）、abhirup と banany ICE/GL の夜の版（scratch/night1209/nb/・sha256 `629ef922…e24b`・`9e9d458c…5da4`・24・25 番の記録値と一致）。
- **このカードはページを読んでいない（browser 0）。** ページの値は 27 番の 1 本だけで、夕 ① が web_extract で 1 回読んだ記録（`banany_page_read.json`・`banany_small_exp_page.md`・07:14 UTC ごろ）の転記。版番号は 27 番のほかは取っていない（未確認）。
- 一覧の差（夕 ① の記録 `nb_diff.json` の転記・数え直していない）: scoreDescending の上位 30 の ref の集合と並びは昼と同じ（新規 0・消失 0）。jnliang の 3 本（e160・e159・e167）の pull の sha256 は昼の記録値と 3 本とも一致（新版なし）。
- 4 本とも metadata の `kernel_sources` は popwenman/casmi26-scorer-train-v80。`dataset_sources` は 26 番が 24 件、28 番が 23 件（この節で数え直した。27・29 番は数えていない）。

| # | ノート（版） | 点（ページ） | 比べ相手との差 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 26 | cosmorin「casmi26-0532-repro-iter17-keep1」（版は未確認、.ipynb sha256 `e58fb9d7…0f88`・lastRunTime 2026-12-10 03:30:03 UTC・status COMPLETE〈07:16:23Z〉）https://www.kaggle.com/code/cosmorin/casmi26-0532-repro-iter17-keep1 | **未読**（ページを読んでいない。題と markdown の 0.532・「submission ref 59614013・Rank #300 / 7,220」は作者の申告で、この欄には入れない。scoreDescending の上位 50 にこの ref は無い = 夕 ① の記録。チームの LB の行は下の塊の節） | e167（16 番・sanpier verbatim）との比べ: 43 セル（コード 41）。**コードセル 0〜38 が e167 と一致・最後のコードセル（40 番）が e167 の最後（39 番）と一致・コードセルの差は新しい 1 個（39 番・82,303 字）の挿入だけ**（この節でコードセルの sha256 の並べを数え直した。markdown のセルは e167 が 3・このノートが 2。markdown の中身の比べはしていない）。新しいセル（Iter17・`neon17_12arch_fdb`）: 2〜25 位だけを並べ直す（1 位は動かさない KEEP1）。自前学習と作者が書く 8 スコアラー（EM-FPFormer・SpecConvResNet-FP・CrossAttn-SpecMol v3・IsoSet-CrossAttn v2・MolGraph-2D v2・AtomPeak-Bridge v1・FragDiff-EMFormer v2・FragDiff-Bridge v1。8 つの名前がセルにあることをこの節で確かめた）× 0.55 ＋ キャッシュした e160 の 4 スコアラー × 0.45（`NEON17_ALPHA_JN = 0.45`）。Hybrid Z-RRF（`NEON17_RRF_ALPHA = 0.25`・`NEON17_W_LOG = 0.31`）。ライブラリ一致 ≥ 0.80 のリストは触らない（`NEON17_LIB_SHIELD_TAU = 0.80`）。失敗したら元のまま（fail-closed の語がセルにある）。時間の関門 `NEON17_END_HOURS = 8.75`（数値の定数 5 つはこの節で数え直した。ほかに切り替え `NEON17_ON = True`。8 スコアラーの個別の重みと e160 の 4 つの内訳は夕 ① の記録 `cosmorin_check.json`）。metadata: `dataset_sources` は e167 の 23 件 ＋ **`cosmorin/casmi26-neon-3neural-scorers` の 1 件**（削除 0）・`kernel_sources`・`docker_image`（fc720c…）は e167 と同じ（この節で数え直した）。同じ作者の method note（46 セル・sha256 `3e6ee395…3c8a`）はコード 41/41 がこのノートと一致（この節で数え直した） | **構造**（学習したスコアラー 8 個の新しい証拠の経路と、2〜25 位の融合の規則）。重みと閾値は定数 | **学び直せない（今ある物からは）**: 8 スコアラーの重みは `cosmorin/casmi26-neon-3neural-scorers`（CC0-1.0・11 checkpoints ＋ 融合のスクリプト 1 本、とデータセットの説明文。この節で metadata を読んだ）。学習コードはデータセットの説明文に無い（夕 ① の記録: 含まれない。**このカードはファイルの一覧を取っていない = 未確認**）。「zero leakage」は作者の申告 | **未確認**（学習コードと学習データを確かめていない）。夕 ① の Claude Q2 の判定の転記（report_2026-12-10_eve.md 72 行）: 「8 スコアラーの学習コードが dataset に含まれず、元 kernel は非公開または削除（…） = 新裁定の条件に照らすと適格性は A/T より弱い」。ほかの入力は sanpier（13 番）と同じ | コードの差分まで（この節でセルの並べ・定数 5 つ・metadata・method note との一致を数え直した。新しいセルの中身は定数と名前の検索だけで、通しては読んでいない。markdown は先頭 2 セルを読んだ。ページの点は未読） |
| 27 | banany338「CASMI26 0.531 explained + small experiments」（**Version 6 of 6**〈ページ〉、.ipynb sha256 `ce31e61a…f1b4`）https://www.kaggle.com/code/banany338/casmi26-0-531-explained-small-experiments | **Best Score 0.531 V1**・「Public Score」の行はページに無い（= 表示中の Version 6 は未採点）。夕 ① が web_extract で読んだ記録の転記（`banany_page_read.json`・07:14 UTC ごろ・記録にノートの題が入っていることを ① が確認） | 21 番（V3・`b5ee6b66…5a61`）の続き。**21 番で「未読・pending」だった V3 の点は、ページの本文の作者の版の表で `0.531 (= base, no change)`**（V3 = 4 スコアラー中 3 つの合意 `C2_AGREE_A = 3`。表は作者が書いたもので、V3 の版そのもののページの点は読んでいない = 夕 ① の記録）。同じ表で V1（cap 20）・V2（guard 0.70）は 0.531、V4（3-of-4 ＋ cap 40）は pending。pull した V6 のコード（この節で数え直した）: `C2_CAP` の 'a' が 40・`C2_AGREE_A = 3`・`C2_LIB_GUARD = 0.825`（= V4 の構成）。V5・V6 が何を変えたかは表に無い（未読）。21 番の pull との全セルの比べはしていない | 規則の変更（合意 4→3・21 番と同じ）と定数（cap 15→40） | 規則（学習なし）→ 自前で書き直せる。写すなら定数・規則の写し（案にしない） | 規則そのものは可。入力は sanpier 系と同じ（21 番の記録。この節では metadata を数えていない） | ページ（夕 ① の実読の転記）と、コードの定数 3 行（この節で数え直した） |
| 28 | abhirupdas10「LB 0.531 Score Notebook」新版（版は未確認、.ipynb sha256 `72975bb5…3979`・lastRunTime 2026-12-10 05:27:53 UTC〈nb_diff.json〉）https://www.kaggle.com/code/abhirupdas10/lb-0-531-score-notebook | **未読**（ページを読んでいない。題の 0.531 は作者の申告で、この欄には入れない） | 夜の版（24 番・`629ef922…e24b`）との差は **58 セル中 1 セルの 1 行だけ**（この節で数え直した・セル番号は 0 始まり）: セル 3（先頭コードセル）の**定数 `CUSTOM = dict(w_top=0.10→0.25, w_mid=0.75→0.40, rescue=0)`**。e167（16 番）との比べ: コードセル 39/40 が一致・差は先頭コードセルだけ（この節で数え直した） | **定数** | 該当なし（定数） | 該当なし（sanpier 系と同じ部品。`dataset_sources` 23 件） | コードの差分まで（この節でセルの差を数え直した。ページの点は未読） |
| 29 | banany338「CASMI26 0.522 explained \| ICE/GL rank-1 lock」新版（版は未確認・作者のコメントでは V31、.ipynb sha256 `046f6f02…e420`・lastRunTime 2026-12-10 01:27:23 UTC〈nb_diff.json〉）https://www.kaggle.com/code/banany338/casmi26-0-522-explained-ice-gl-rank-1-lock | **未読**（ページを読んでいない。V31 は pending と作者の markdown = 夕 ① の記録） | 夜の版（25 番・`9e9d458c…5da4`）との差は 41 セル中 2 セル（この節で数え直した）: markdown のセル 0（−3 行・+8 行）と、コードのセル 39（−3 行・+4 行）。コードの差: `C2_LIB_GUARD` 0.95→0.825（コメント「V30 tried 0.95: 0.531, no change」= 作者の申告）・`C2_A_BY_FUSED = True` の追加・`_C2_LAMS_A` (0.48, 0.22, 0.16, 0.14)→(0.25, 0.25, 0.25, 0.25)・arm a の並べの鍵 `(agreed, fused)`→`(fused, agreed)`（`C2_A_BY_FUSED` のとき）。`C2_C_REAL = False` は 25 番と同じ（arm c real は無効のまま） | 規則の変更（arm a の並べの鍵）と定数（guard・重み） | 規則（学習なし）→ 自前で書き直せる。写すなら定数・規則の写し（案にしない） | sanpier（13 番）と同じ | コードの差分まで（この節でセルの差を数え直した。ページの点は未読） |

- 読み（夕 ① の Claude Q2 の判定・report_2026-12-10_eve.md 72 行と 54 行の転記。このカードは判定を足していない）: **cosmorin（26 番）は「記録のみ・伺わない」。写しの対象にしない。** 理由（Q2 の文面の要約）: 再現の実行の枠 8.75 h ＋ 採点 7.7 h ＋ 投稿前のレビューが、提出の締切の 8 h 前（12/11 04:00 JST）の線に収まらない。+0.001 は雑音の帯（≤ 0.002）で Private では入れ替わりうる。8 スコアラーの学習コードがデータセットに無く、元の kernel（`cosmorin/casmi26-0531-iter17-r225-keep1`）は非公開または削除で、バイト一致の申告は照らせない。27〜29 番も「いずれも写し対象にしない」（凍結・最終 2 本確定済み。report 54 行）。27 番は規則と定数、28 番は定数、29 番は規則と定数の変更で、定数だけの写しはハイパラ調整の禁止に当たる（前の節と同じ）。
- **baseline（sanpier 0.531 系）より上の新しい構造は、この表では 26 番が初めて**（前の節までの読み「baseline より上の新しい構造は無い」は、その時点の記録として残す）。「上」の根拠はチームの LB の行（下）で、ノートのページの点ではない。
- 元の kernel について（夕 ① の記録 `cosmorin_check.json` の転記）: 作者の一覧（50 件）と `-s iter17` の検索に `casmi26-0531-iter17-r225-keep1` は無く、検索に [Private Notebook] の行が出た → 非公開または削除。26 番の markdown の「41 コードセルが元とバイト一致」は作者の申告で、照らせない。

### LB の 0.531 の同点の塊（2026-12-10T07:10:24 UTC と 07:22:13 UTC の CSV・12/10 夕に追加）

- 夕 ① が取得した 2 つの CSV から、この節で直接数え直した（12/10 18:1x JST・記録: e1_docs_1210eve/recount/lb_recount.json・リポジトリの外。Rank が 0 の benchmark 1 行〈simple_benchmark・0.137〉は順位から外した）:
  - **07:10:24 UTC の CSV**（e1_docs_1210eve/lb_1210eve/・sha256 `64948749…a7c3`・7,233 行・チーム 7,232）: 上位 10% の境目は 723 位（int(7233 × 0.10)）で、その点は **0.531**。**0.531 の同点は 1,328 チーム（318〜1645 位）で、境目の 723 位は塊の内側**。0.532 以上は 317 チーム。自チームは 1863 位 taichiiiii **0.526**。
  - **07:22:13 UTC の CSV**（e1_docs_1210eve/nb_lb_1210eve/lb_only/・sha256 `addeed12…bdf7`・7,234 行・チーム 7,233）: 境目は 723 位（int(7234 × 0.10)）= **0.531**。**0.531 の同点は 1,330 チーム（320〜1649 位）**。0.532 以上は 319 チーム（0.532 ちょうどは 83）。自チームは 1864 位 taichiiiii **0.526**。夕 ① の `lb_check.json`（block 1330・cut 723）と一致（lb_check.json は 07:22 の値だけ）。
  - 自チームの行は 2 つとも TeamMemberUserNames の完全一致で照合（L74。完全一致は 1 行だけを返した。部分一致 'taichi' は 4 行〈他チーム taichiii 1549 位を含む〉に当たるので使わない）。境目との差 **−0.005**。
- 塊の推移: 朝 **1,247**（CSV 2026-12-09T19:08:10・前の節）→ 昼 **1,298**（`README.md` 65 行の記録: 721 位 = 0.531・308〜1605 位。昼の CSV はこの節では数え直していない）→ 夕 **1,328**（07:10:24）→ **1,330**（07:22:13）。昼の記録から約 6 時間で +30（07:10 の値）。12 分の間にも +2。
- **cosmorin のチームの行**（TeamMemberUserNames `cosmorin,foodwood,gechimo,renmatsushita`・この節で数え直した）: 07:10:24 の CSV で **309 位・0.532**、07:22:13 の CSV で **311 位・0.532**（最終提出 2026-12-09 19:05:12 UTC）。夕 ① の記録（`cosmorin_check.json`）では、昼の CSV（01:11:17 UTC）は 1098 位・0.531（最終提出 12/09 13:35:31）。0.532 がどのノート・どの版の提出かは LB の行からは分からない（作者の申告は submission ref 59614013）。
- 前の節と同じ: 同点は先にその点に届いた順に並ぶので、いまから 0.531 の写しを出すと塊の末尾（約 1650 位）に並び、Public では銅に入らない。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは位置の記録。

### 主催者の裁定 763617（2026-12-10 04:24 UTC・公開ノートの入力の扱いに関わる記録）

- topic 763617「bgunshui/casmi26-scorer-v2-model.」 https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/763617 のコメント id **3566847**（Marie Killian・postDate 2026-12-10T04:24:28.730000 = 13:24 JST）。原文（項目 1 のカードの #365 への投稿 https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7580896327 が引いた文。この節で `k1_topics_1210eve/topic_763617.json`〈リポジトリの外・取得 2026-12-10T07:14:03Z〉の content から前後の HTML のタグ `<p>`・`</p>` を除いた本文と 1 字ずつ同じことを確かめた）:
  > Use of public competition datasets and code shared by other competitors is allowed, provided they are derived from permissible sources, comply with applicable licensing requirements, and the original training code and access to the permitted training data needed to reproduce them are available.
- 読み（夕 ① の Claude Q1 の判定の転記・report_2026-12-10_eve.md 71 行。同じ #365 の投稿の 3 節）: **条件つきの許可**。ほかの参加者が公開したデータセット・コードは、許可された出どころ・ライセンスの順守・再現に要る元の学習コードと許可された学習データへのアクセスがそろえば使ってよい。T・A の危険は「回答なしのまま危険」から「条件つきで許可（v80 は一部確認済み・残りは未監査）」に下がったが、消えてはいない。**規則の数・候補の順・最終 2 本（A＋T）は変えない。**
- この表への当てはめ: 「書き方の決まり」の「規則上の危険」の欄と、これまでの行の判定（`final-selection-rule.md` §0〜§1 の分類）は**書き換えていない**。この裁定で分類を見直すかは、この節では決めない。26 番の「未確認」は、この裁定の条件（元の学習コードと許可された学習データ）を確かめていない、の意味。

## 取得 2026-12-10 夜（① 13:0x〜13:1x UTC 取得・12/10 夜 #465 で追加）

- 計画 2026-12-10 夜 項目 2（#465）。夜 ① の公開ノート再点検（report_2026-12-10_night.md §5b・リポジトリの外。一覧: `nb_lb_1210night/kernels_p1.csv`・2026-12-10T13:0x〜13:1xZ 取得〈findings.md 4 行〉）と LB CSV（13:14:24 UTC）を記録する。前の節は書き換えない（26〜29 番はそのまま残し、夜の変化は新しい番号で足す）。
- 証拠の写し: scratch/nb_lb_1210night/ を `workspace/casmi_daily/e1_docs_1210night/nb_lb_1210night/` に写した（109 ファイル・写し 2026-12-10 23:54:06 JST・sha256 とバイト数は同じフォルダの上の manifest.json と SHA256SUMS）。この節で sha256・セルの比べ・ページ値・LB の数を写しから数え直した（12/10 23:5x JST・記録: e1_docs_1210night/recount/recount_1210night.json・リポジトリの外）。ページの値は夜 ① が 37 ページを実読したテキスト（`web_*.txt`）の転記で、**このカードはページを読んでいない（browser 0）**。
- CLI `kernels list` は score 列を返さない（`--format json` でも keys は ref/title/author/lastRunTime/totalVotes のみ・夜 ① 実測・findings.md §0）。点はページ実測による（題の点は作者の申告で、この欄には入れない）。

| # | ノート（版） | 点（ページ） | 比べ相手との差 | 構造か定数か | 学び直せるか | 足した部品の規則上の危険 | 読んだ範囲 |
|---|---|---|---|---|---|---|---|
| 30 | cosmorin「How to Reach Silver: CASMI26 0.532 Reproduction」（改名後 slug `how-to-reach-silver-casmi26-0-532-reproduction`・**Version 1 of 1**・.ipynb sha256 `e58fb9d70c2f6f2dc2e55a8eb0d6714a119aa55827c8b84a2b5e0d9cae820f88`〈全文・pull_diffs.json から転記〉・metadata id_no **150918942**・lastRunTime 2026-12-10 03:30:03.727 UTC）https://www.kaggle.com/code/cosmorin/how-to-reach-silver-casmi26-0-532-reproduction | **Public 0.532・Best 0.532 V1（採点済み）**・Runtime **50m 3s · GPU T4 x2**（夜 ① のページ実測 `web_cosmorin_silver.txt` 46〜60 行。夕 26 番は未採点だった）。チーム LB **344 位 / 0.532**（13:14:24Z CSV・提出 35 回・最終提出 2026-12-10 04:06:26 UTC・この節で数え直した） | 夕 26 番（`casmi26-0532-repro-iter17-keep1`）と**同一カーネルの改名**: id_no 150918942 一致・ソース sha256 が夕 pull と一致（全文上）・43 セル（コード 41）一致 = **コード変更なし**（この節で pull_diffs.json と pull ファイルから数え直した。旧 slug は status/pull とも 404 = 夜 ① の記録 findings.md §1）。**判定 = 維持（記録のみ・写しを作らず push・提出もしない）= 夜 ① の Claude Q1 の転記（下の小節）** | 差分なし（改名のみ。構造は 26 番に記録の Iter17 guarded fusion そのまま） | **学び直せない（今ある物からは）**: 8 スコアラーの学習コードは dataset 非搭載のまま（夜 ① findings.md §4 の転記・夕からの監査の継続。**このカードは dataset のファイル一覧を取っていない = 未確認**） | **未確認**（学習コード非公開 = 主催者裁定 763617 の条件を満たさず A/T より適格性が弱い = judge Q1 (d) の転記。ほかの入力は 26 番と同じ） | sha256・セルの比べ・id_no まで（この節で数え直した）。ページの値は夜 ① の実測の転記 |
| 31 | ozertuu「CASMI26 · Public LB 0.531 \| Neural Rank-1 Swap on」（17・22 番と同じ slug）https://www.kaggle.com/code/ozertuu/casmi26-public-lb-0-531-neural-rank-1-swap-on | **未確認**（ページを読んでいない。夜の top60 から消失・pull 不可） | **消失**: pull **403 Forbidden**（"You don't have access to this resource."・`pulls/ozertuu.err`）・status は "Permission 'kernels.get' was denied"（`status_ozertuu.err`）= **非公開化または削除**（夜 ① findings.md §1 の転記。原因 = 作者側操作は judge Q5〈51〜53 行〉の記録） | —（取得不可） | —（取得不可） | —（最後の記録は 22 番） | pull 403・status 拒否の記録まで（この節で写しを読んだ） |
| 32 | banany338「CASMI26 0.522 explained \| ICE/GL rank-1 lock」（**Version 31 of 31**〈ページ実測〉）https://www.kaggle.com/code/banany338/casmi26-0-522-explained-ice-gl-rank-1-lock | **Public 0.531・Best 0.531 V24**・Runtime 50m 13s · GPU T4 x2（`web_banany_icegl.txt`。夕 29 番は pending → **採点 0.531・改善なし**） | 夕から新版なし（lastRunTime 2026-12-10 01:27:23 不変・findings.md §3 の転記）。夕 29 番の規則変更（等重み fused マージン順位）の版が採点された | 29 番と同じ（規則の変更と定数） | 29 番と同じ | 29 番と同じ（sanpier 系） | ページ値は夜 ① の実測の転記（この節で web ファイルを読んだ） |
| 33 | banany338「CASMI26 0.531 explained + small experiments」（**Version 6 of 6**〈ページ実測〉）https://www.kaggle.com/code/banany338/casmi26-0-531-explained-small-experiments | **Public 0.527・Best 0.531 V3**・Runtime 49m 7s · GPU T4 x2（`web_banany_smalle.txt`。夕 27 番は未採点 → **採点 0.527・V3 の 0.531 を超えず**） | 夕から新版なし（lastRunTime 2026-12-09 17:46 不変・findings.md §3 の転記） | 27 番と同じ（規則の変更と定数） | 27 番と同じ | 27 番と同じ | ページ値は夜 ① の実測の転記（この節で web ファイルを読んだ） |
| 34 | evgendvorkin「spectra-to-structures-deep-eda-molecular-clues」（**Version 55 of 55**〈ページ実測〉・この表の行は初）https://www.kaggle.com/code/evgendvorkin/spectra-to-structures-deep-eda-molecular-clues | **Public 0.525・Best 0.531 V54**・Runtime 39m 16s · GPU T4 x2（`web_evgendvorkin__spectra-to-structures-deep-eda-molecular-clues.txt`） | baseline とのセルの比べはしていない（このカードは pull していない = 未確認。夜 ① の top30 実測で 3 位・votes 210→213・top30_measured.json） | 未確認（pull していない） | 未確認 | 未確認 | ページ値のみ（夜 ① の実測の転記） |
| 35 | abhirupdas10「LB 0.531 Score Notebook」（**Version 12 of 12**〈ページ実測〉・.ipynb sha256 `72975bb500d4e15f0d8789c7d81cc03181abdaab5109d6364785160263413979`〈全文〉・lastRunTime 2026-12-10 06:23:14 UTC）https://www.kaggle.com/code/abhirupdas10/lb-0-531-score-notebook | **未採点**（ページに Public Score の行なし・Best 0.531 V1・Runtime 46m 40s · GPU T4 x2・`web_abhirup.txt`） | **再実行のみ**: sha256 が夕 28 番と一致（全文上）・58 セル（コード 40）の差分 0（この節で pull_diffs.json から数え直した）。lastRunTime 05:27:53 → 06:23:14（findings.md §1） | 差分なし（再実行のみ。内容は夕 28 番の定数 CUSTOM w_top=0.25/w_mid=0.40 のまま） | 該当なし（定数） | 28 番と同じ | sha256・セルの比べまで（この節で数え直した）。ページの値は夜 ① の実測の転記 |
| 36 | sanpier「🚀 CASMI26 LB 0.531 \| Neural Rank-1 Swap」（**Version 1 of 2**〈ページ実測〉・V2 は実行取消・.ipynb sha256 `266918c6cc6284dadb3c9c4c7dc36ff913508ca76e2efc615a132f3aef06d5e9`〈全文・13 番の記録値と一致〉）https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap | Public 0.531・Best 0.531 V1・Runtime 47m 28s · GPU T4 x2（`web_sanpier__casmi26-lb-0-531-neural-rank-1-swap.txt`） | **V2 キャンセル**（status `KernelWorkerStatus.CANCEL_ACKNOWLEDGED`・`status_sanpier.txt`）。pull ソースのコード 40 セルが jnliang e167（16 番）と**バイト一致**（`sanpier_kozykappa_check.json` の sanpier_vs_e167_code_diff_regions = []・この節で写しを読んだ）→ 新構造なし。12-07 以降の新規実行なし（findings.md §3） | 構造の差なし（写し） | 該当なし | 13 番と同じ | sha256・コードセルの比べ・status まで（この節で写しを読んだ）。ページの値は夜 ① の実測の転記 |

- **jnliang e160/e159/e167 は新版なし**: pull の sha256 が夕/昼の registry と 3 本とも一致（e160 `373dbb42de22dc1883e098e313bf89d68a762eea5e36f954feab3523ac362ffb`・e159 `6b96a1ca93b52da3932ac216662175882cb4b79e626d4a3ba069b7987a3aa29f`・e167 `13cd79ffce0594f70a919e751995c4eafba39e9c0b0a21129fac44d8eb156df2`・セル同一・この節で pull_diffs.json から数え直した）。ページの値（夜 ① の実測）: e160 = 0.526（Version 2 of 2・`web_jnliang__casmi-e160-0524-strat-keep1-6p-h1n1.txt`）・e159 = 0.526（V1・findings.md §2）・e167 = 0.531（Version 2 of 2・`web_jnliang__casmi-e167-verbatim-sanpier-0531-r1swap.txt`）。
- **banany338 v66ag**: ページ Version 26 of 27 = V27 存在・未採点・実行なし（lastRun 12-07 不変）・内容差分未取得（夕 pull ベースなし = 未確認）。現表示 V26 = 0.527（findings.md §3・`web_banany338__casmi26-v66ag-explained-public-inputs-only.txt`）。**kozykappa**: 新規実行なし（lastRunTime 12-06 14:31 不変・status COMPLETE・findings.md §3）。
- 読み（report_2026-12-10_night.md §5b・findings.md §5 の転記）: **baseline より上の新構造は 0**。top30 の唯一の新規 ref は cosmorin repro の改名（コード差分 0）。banany の追試（ICE/GL V31 等重み・small-exp V6）は 0.531 を超えず（V6 は 0.527 に低下）。abhirup V12・v66ag V27 は未採点。夜の実質的進展は cosmorin Iter17（0.532）の公開 repro が採点されたこと（判定は下の小節）。

### cosmorin 0.532 の判定（夜 ① の Claude Q1 の転記。事実は上の表・この小節は判定の転記で新しい帰結文は 0）

出典: `workspace/casmi_daily/e1_docs_1210night/judge_night_claude_ans.md`（W/judge_night_claude_ans.md の写し・sha256 `29e3c215ebeadb63c21d353ac797d5317e0779222bd0e79560e2605f3ac3ae90`・8,418 B〈wc -c〉・写し 2026-12-10 23:54:06 JST）の 2〜19 行と report_2026-12-10_night.md §7（写し sha256 `9361653fbc929d6116ca909d8454f21beca0df5808f28cb8c33d624c9d301284`・17,562 B）。19 行目の Q2 の部分は下の LB 塊の小節に記録する。原文（一字一句そのまま・行 3 のように 1 行に 2 文ある箇所も原文のまま）:

> Q1 判定: 維持（記録のみ。写しを作らず、kernel の push も提出もしない）時刻の再計算（今 12/10 22:30 JST から）
> - 写しを作って push し、レビューを通す。コード変更扱いなので Qwen 1 回と Opus 1 回が要り、少なく見て 1.0〜1.5h かかる。終わりは 23:30〜24:00。- commit 実行が 50 分で、終わりは 00:20〜00:50。
> - 採点用の再実行を提出し、採点に 7.7h かかる。終わりは 08:00〜08:30。時間ゲートの上限 8.75h まで使えば 09:05〜09:35。
> - 時刻だけ見れば収まる:
>   - L83（12/11 04:00）を「その時刻までに提出する」線と読めば、提出 01:00 前後で収まる。「その時刻までに採点が終わる」線と読めば収まらない。
>   - 提出区切り 12/11 12:00 には、どちらの読みでも収まる。
> - つまり時間は決め手でなくなった。それでも出さない理由は、次の規則と適格性の問題が残るから。
>
> (a)〜(e) の再評価
> - (a) 時間: 弱まった。commit が 50 分になり、L83 を「提出の線」と読めば間に合う。決め手から外す。
> - (b) ノイズ帯: 書き直す。A との差は +0.006 で、ノイズ帯 0.002 を超える。ただしこれは Public の点数で、オーナー 11/22 の「Public の点数で採否を決めない」に当たる。Private で上か下かを示す証拠はない。採る根拠にならない点は変わらない。
> - (c) 照合できない: 解けた。repro そのものが公開・採点済みで、ソースの sha も一致する。理由から外す。
> - (d) 適格性: 変わらず、これが決め手。スコアラー 8 種の学習コードは非公開のまま。主催者裁定 763617 の条件「再現に必要な元訓練コードへのアクセス」を満たさない。A/T より適格性が弱いものを最終候補にする理由はない。
> - (e) fsr §14.2 L750: 変わらず。「0.531 以上の公開系は出さない」と同じ向きで、規則の文言を夜に解釈し直さない。
> - (f) 新しい理由として、事前登録の規則 §14.1 の 2 で最終 2 本は A+T に確定済み。写しを出しても最終枠には入れられない。入れるなら規則を事後に変えることになる。枠に入らない提出は Public の点を見るだけで、改善ループとして意味がない。
> - (g) A を置き換えるにはオーナーへの新しい伺いが要る。夜間は返事が見込めず、「新しい伺いは増やさない」方針にも反する。
>
> まとめ: (a)(c) は解けたが、(d)(f) は時刻と関係なく残る。夕 Q2 の判定は維持。

### LB の 0.531 の同点の塊（2026-12-10T13:14:24 UTC の CSV・12/10 夜に追加）

- 夜 ① が取得した CSV の写し（`workspace/casmi_daily/e1_docs_1210night/nb_lb_1210night/lb_night/enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-12-10T13:14:24.csv`・sha256 `f9479eadbfd9088a2474afdb8f4bbe58912c0bf0d7842a927fba9f706c0d5d53`・518,919 B〈wc -c〉・7,243 データ行〈ヘッダを除く行数・benchmark 1 行を含む・ファイルはヘッダを入れて 7,244 行・前の節と同じ数え方〉）からこの節で直接数え直した（12/10 23:5x JST・記録: e1_docs_1210night/recount/recount_1210night.json）。Rank が 0 の benchmark 1 行は除去し、Rank 列が 1..n であることを assert した（PASS）。**チーム数 N = 7,242**。
- **0.531 の同点 = 1,335 チーム（376〜1,710 位）**（夕 1,330〈07:22:13Z〉から +5）。**0.532 ちょうど = 115 チーム（261〜375 位）**（夕 83 → **+32/6 h**）。**0.532 以上 = 375 チーム**。**0.526 の同点 = 64 チーム（1,859〜1,922 位）**。**0.511 の同点 = 105 チーム（2,559〜2,663 位）**。
- **銅の境目（上位 10%）: floor(0.1×N) = 724 位・ceil(0.1×N) = 725 位で、どちらの順位の点も 0.531**（この節で数え直した）。規約の注記: 日報 §1 の **725** は ceil、judge Q2 の **724** は floor（前の節までの規約 int(CSV 行数×0.10) = int(7243×0.10) = 724 とも一致）。**差は丸め規約の差で、点はどちらも 0.531**。この節は両方を記録し、どちらか一方を黙って採用しない（計画 §1・lessons L92 の記録事項）。
- 自チームは **1915 位 / 7,242・taichiiiii 0.526**（TeamMemberUserNames の完全一致 1 行・L74。提出 18 回・最終提出 2026-12-09 17:06:16 UTC）。夕 1863/7,232（07:10:24Z CSV）から **52 後退・チーム +10**（report_night §1 の転記）。境目との差 **−0.005**。
- **1 位 0.591**（CSV 1 行目実測・TeamName `Aneesh & Yash & Vamshi`。夕の 0.578 から跳躍）。2 位 0.578×2（CSV 2〜3 行目実測・`Shehab Alshehabi`・`Terry and democat`）。参加者 Leslie のコメント 3566965（topic 746302・postDate 2026-12-10T10:45:51.747000 UTC・"Update: #1 just jumped to 0.591 (+0.013 over #2) with ~5 days left."・W/k1_topics_1210night/show/topic_746302.json）と一致。**注記**: report_night §1 は「Leslie の 07:48Z 発言」と書くが、実測の postDate は 10:45:51Z（07:48:02Z は topic 755319 の deepcsquid のコメント 3566895 で、0.591 への言及は無い）。この節は実測値を使う。
- **cosmorin のチームの行**: **344 位 / 0.532**（提出 35 回・最終提出 2026-12-10 04:06:26 UTC・TeamMemberUserNames `cosmorin,foodwood,gechimo,renmatsushita`・この節で数え直した）。夕 311 位（07:22:13Z）から 33 後退（点は動かず）。
- 塊の推移: 朝 **1,247**（CSV 2026-12-09T19:08:10）→ 昼 **1,298**（README の記録）→ 夕 **1,328**（07:10:24）/ **1,330**（07:22:13）→ 夜 **1,335**（13:14:24）。
- 前の節と同じ: 同点は先にその点に届いた順に並ぶので、いまから 0.531 の写しを出すと塊の末尾（約 1711 位）に並び、Public では銅に入らない。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは位置の記録。

### 参加者の開示題 766292 の削除（12/10 夜に追加）

- **766292（Pink Matter V2 の開示題）は削除された**（report_night §5a の転記。`topics show` の題名 = "[Deleted Topic]"・commentCount 0・証拠: W/k1_topics_1210night/show/topic_766292.json・diff.json の gone_ids）。原因 = 作者側操作（夜 ① の記録）。pws §5.5 にも所在を記録する。

## 取得 2026-12-11 朝（① 19:08〜19:11 UTC 取得・12/11 朝 #467 で追加）

- 計画 2026-12-11 朝 項目 3（#467・カード t_741da72c）。朝 ① の調査（report_2026-12-11_dawn.md §1・§5a〜d・§7・リポジトリの外）の転記＋この節の証拠からの数え直し。証拠の写し: `workspace/casmi_daily/e1_docs_1211dawn/`（manifest.json＋SHA256SUMS・写し 2026-12-11 06:08:05 JST）。数え直しの記録: `e1_docs_1211dawn/recount/recount_1211dawn.json`（リポジトリの外）。前の節は書き換えない（30〜36 番はそのまま）。このカードは browser 0・ページの値は朝 ① の実測の転記。Kaggle API は読み取りの pull 1 回（Twelve-Model のソース保存・L90）。

### 公開ノート top30 の差分（朝 ① の実測＋この節の数え直し）

- **新規 1 = Twelve-Model**（slug `mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion`・題「CASMI26 · Twelve-Model Rank 2–25 Fusion」・作者 Mizero Lucky Gall・lastRunTime 2026-12-10 16:35:41.863000・totalVotes 4 = `t1_topics_1211dawn/kernels_top30_1211dawn.csv` 実測）https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion 。数値: **ページ実測 Best Score 0.527（V5）・表示版に Public Score 無し（最新版は無採点）・A は 0.526**。Public は採否に使わない（11/22 規則）。ページの値は朝 ① の実測の転記（report §5c・タイトル照合の正の対照つき）。
- ソース保存（このカードの pull・2026-12-11 06:08:26〜29 JST）: .ipynb sha256 `54592c9cede44613a608e6f454817f1193777844b8cba787f6f26fc49be3ae1a`・1,040,083 B〈wc -c〉・metadata id_no **134601730**・is_private false（公開ノート）。pull は最新版を取り metadata に版の欄が無いので、**V5 と一致するかは未確認**（judgment Q5）。ソースの本体は `workspace/casmi_daily/e1_docs_1211dawn/twelve/` にだけ保存し、PUBLIC リポジトリには置かない（slug・sha256・id_no だけの記録）。
- 入力の diff（凍結記録 §4 との機械的な diff・この節で数え直した。基準: A = `a_freeze_1210dawn/a_inputs.json`・T = `k5_freeze_1209night/k5_inputs.json`）: **vs A（データセット 23＋カーネル 1）= データセット追加 1（`cosmorin/casmi26-neon-3neural-scorers`）・削除 0・共通 23、カーネル共通 1（`popwenman/casmi26-scorer-train-v80`）**。**vs T（データセット 15＋カーネル 1）= データセット追加 9・削除 0・共通 15、カーネル共通 1（v80）**。追加 9 = ahmedberatozer/casmi26-glacier・ahmedberatozer/casmi26-iceberg・cosmorin/casmi26-neon-3neural-scorers・ishankarnick/casmi26-vtpid・jnliang/casmi26-scorer-v10-fwdfrag・jnliang/casmi26-scorer-v11-isomercross・jnliang/casmi26-scorer-v7-crossphys・jnliang/casmi26-scorer-v7-xinst・jnliang/casmi26-scorer-v9-fwdfrag。
- 読み（report §5c の転記）: cosmorin 開示の rank2〜25 Z-RRF を 12 スコアラーで実装した形。このカードは metadata と入力の diff だけを読み、セルは通して読んでいない = 中身は未確認。番号付きの表には行を足さない（新しい分類の判定はしない）。
- 判定 = **記録のみ・写しを作らず push/提出しない**（凍結＋最終 2 本確定の転記・judgment_1211dawn.txt Q5・report §6）。
- **脱落 1 = `mizeroluckygall/casmi26-e160-0-526-nb12-analog-channel`**（同作者。この節の top30 ref diff: 新規 1・脱落 1）。report_dawn §5c は「0.526 のまま窓外」と書く。**注記（食い違いの記録）**: 最後のページ実測（12/10 夜 `e1_docs_1210night/nb_lb_1210night/top30_measured.json`）は Public 0.527・Best 0.527 V5・Version 5 of 5・lastRunTime 2026-12-07 18:13:47.183000 で、report の「0.526」の表記と合わない（0.526 は slug の題と一致）。このカードはページを読み直していない = 現在の点は未確認。両方を記録し、判定はしない。
- **top10 の lastRunTime 変化 0**（この節で dawn CSV の top10 を夜 top30_measured.json と ref で照合: 10/10 一致）。**baseline 超え（0.532 超）0**（report §5c の転記。この節で夜の top30_measured.json の最大点を数え直し: 0.532 = cosmorin・0.532 超は 0。Twelve-Model のページ実測は 0.527）。

### LB の同点の塊（2026-12-10T19:08:09 UTC の CSV・12/11 朝に追加）

- 朝 ① が取得した CSV（`workspace/casmi_daily/lb_1211dawn/enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-12-10T19:08:09.csv`・sha256 `ffa2c75541d7870450eb29233981b6efb00cbdb330412dfc8b21711d065007f1`・519,596 B〈wc -c〉）からこの節で直接数え直した（2026-12-11 06:1x JST・記録: e1_docs_1211dawn/recount/recount_1211dawn.json）。Rank が 0 の benchmark 1 行は除去し、Rank 列が 1..n であることを assert した（PASS）。**チーム数 N = 7,251**。
- **0.531 の同点 = 1,259 チーム（505〜1,763 位）**。**0.532 ちょうど = 231 チーム（274〜504 位）**。**0.532 以上 = 504 チーム**。**0.526 の同点 = 60 チーム（1,903〜1,962 位）**。**0.511 の同点 = 105 チーム（2,573〜2,677 位）**。
- **銅の境目（上位 10%）: floor(0.1×N) = 725 位・ceil(0.1×N) = 726 位で、どちらの順位の点も 0.531**（この節で数え直した）。規約: floor = floor(0.1×N)・ceil = ceil(0.1×N)。report §1 の「floor 725 / ceil 726」とこの節は一致する。境目は 0.531 の塊の内側。
- 自チームは **1956 位 / 7,251・taichiiiii 0.526**（TeamMemberUserNames の完全一致 1 行・L74。提出 18 回・最終提出 2026-12-09 17:06:16 UTC）。
- **1 位 0.591**（CSV 1 行目実測・TeamName `Aneesh & Yash & Vamshi`・夜から不変）。
- 01:02 の CSV（`workspace/casmi_daily/lb_1210night_late/enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-12-10T16:02:54.csv`・sha256 `1685ddcf0c091a31d783488373885f3d74d86f565bc0056fe67a506215d26cec`・519,118 B・N = 7,245・自 1935 位・この節で数え直した）との差分: **チーム +6・自チームの順位 +21（後退・点は不変）**。0.531 塊 **−43**（1,302→1,259）・0.532 塊 **+64**（167→231）・0.526 塊 −3（63→60）・0.511 塊 0（105）・≥0.532 **+68**（436→504）。時刻の差 3 h 05 m 15 s（16:02:54→19:08:09 UTC・この節の計算）。report §1・§5a の塊の数はこの節の数え直しと一致する。注記: report §5a の時刻差「2 h 58 m」は誤記（§1・§7 Q2 の「+64/3h」は実測と時間単位で合う）。
- 前の節と同じ: 同点は先にその点に届いた順に並ぶ。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは位置の記録。

### topics の増分（朝 ① の sweep・証拠 `workspace/casmi_daily/t1_topics_1211dawn/`）

- **280 題（新規 0・削除 0）** = この節の snapshot_old/new の id 集合 diff（new []・gone []）。**Σ commentCount 641→642**（この節で数え直した）。**commentCount の変化 1 題のみ = 742055 +1**（9→10・diff_changed.json と snapshot の cc の diff が一致。votes の変動はコメント増分の追跡対象外）。
- 新規 1 コメント = 742055 の **3567048**（Sitraka_Forler・postDate 2026-12-10T14:51:50.983000 UTC・礼賛 1 文と自分の順位への発言・手法開示ではない・主催者ではない）。詳細は pws §5.6。
- 正の対照: **742055 のパース件数 10 = commentCount 10**（この節で topic_742055.json を数え直した・キーは postDate/content・L82）。report §5b の「page1 再取得の id+cc 一致 20/20」は朝 ① の実測の転記。
- **主催者（Marie Killian）の新規発言 0 件**（report §5b の転記。この節の変化題は 742055 のみで、新規コメントの投稿者は主催者ではない）。765989・765548・762314 の追聞は未回答のまま（report §5b の転記）。

### 朝 ① の Claude 判断 §7 の転記（事実は上の節・この小節は判定の転記で新しい帰結文は 0）

出典: judge ファイルの写し `workspace/casmi_daily/e1_docs_1211dawn/judge_dawn_1211_out.txt`（scratch/judge_dawn_1211_out.txt の写し・sha256 `a2fb6872f6fe8a9086fb8db32e2dcd84b2bf59de12edb6709d56cd2f37681a21`・12,245 B〈wc -c〉・写し 2026-12-11 06:08:05 JST）と report_2026-12-11_dawn.md §7（sha256 `b1bc5d88e8b2089b14ebc6728a73c3f14a8126e25208ca6b7fc08f867c67657e`・13,749 B）。以下は report §7 の原文の転記（Q1・Q2・リスクの行は ①〜③ の全文）:

> - **Q1（766651・766605）: どちらも記録のみ。凍結前の今日も写し・学習・統合・投稿・提出をしない**。766651 の guarded fusion 実装は新規開発に当たり停止裁定と凍結に反する。766605 の alphafill-2d は本文だけでは T/A や 0.532 系統との関係を判定できない（A/T は 12/10 以前に確定した写しなので新データセットが入力である可能性は低い【推定・中身・ライセンス未取得】）。
> - **Q2: §14 の最終 2 本（A＋T）と計画候補は不変**。銅見込みの一文だけを差し替え: 「19:08Z の Public LB（N=7251）で自チーム A=0.526 は 1956 位、銅の境目は 0.531（725/726 位）で差 0.005・約 1,230 チーム分。≥0.532 は 504 チームに増加（0.532 塊 約 +64/3h）で境目が締切前に 0.532 へ上がる可能性がある。Public 上の銅圏入りは見込めず、Private 変動による入賞にも根拠のある見込みはないため銅メダル見込みは『低（ほぼなし）』。最終 2 本の採否は Public 点数で変えない（11/22 決定維持）」。
> - 【見落とした前提・リスクへ反映】① 画面選択がされないまま締切ると Auto（Public 上位 2 本と推定）で T が外れる恐れ → 12/14 18:00 JST 前にオーナーが A＋T を明示選択・確認。② 0.532 系統は共通の公開スタック由来で Private でもまとまって上がりうる → 順位変動を楽観しない。③ 元ノートが消えても提出済み 59612265 は消えないが、画面選択時に A・T が残っていることを目で確認。

注記（食い違いの記録・判定はしない）: リスク①の「Auto（Public 上位 2 本と推定）で T が外れる恐れ」は項目 2 の再照合の実測と合わない。submissions の Public 上位 2 本は 59612265（0.526）= A と 59069840（0.511）= T で、その推定どおりなら Auto は A＋T になる（run_2026-12-11_dawn.md 項目 2「気づいた食い違い」・③ 見張りの submissions 実測）。自動選択の基準は規則に無いので、明示の選択を頼む理由は残る。#3 への訂正コメントは未投稿 → 昼 ① に回す（項目 2 の引き継ぎ）。

### fsr §10(iv) 記録の義務のクローズ（12/11 朝 項目 1・投稿 2 件）

- **抜け 2 種は投稿 2 件でクローズした**（項目 1・カード t_8e567c18）: #365（A）= comment **7600282752**・#312（T）= comment **7600283289**（created 2026-12-10T21:00:08Z / 21:00:09Z = 12/11 06:00:08 / 06:00:09 JST・締切 12/11 23:59 JST の約 18 h 前。このカードが 06:07:34 に gh api で実在と本文を確認・編集なし）。
- 項目 2 の再照合（カード t_571f152c）: **対応表 11 行 = 閉じた 11・残る 0・未実施 0**（うち行 3・8・5・10 の 4 行は投稿 2 件の「記録の単位の解釈の明記」で閉じた・根拠 J2・オーナーの明示の承認は無い）。記録 = `workspace/casmi_daily/fsr_freeze_handoff_1211dawn.md`（19,404 B・sha256 `dd580f0de1c83e088e3c04ab038f17ea11fb30cf19ce7b283ff8654fcd2ee54b`）。最終 2 本の健全性（項目 2 (b)）: A・T とも COMPLETE・ipynb sha256 は凍結の pin と 2/2 一致・submissions の先頭 59612265・0.526・COMPLETE は不変。画面選択の状態は CLI から見えない（未確認）。

## 取得 2026-12-11 昼（① 01:10〜01:2x UTC 取得・12/11 昼 #469 で追加）

- 計画 2026-12-11 昼 項目 2（#469・カード t_d8a8b49e）。昼 ① の調査（report_2026-12-11_noon.md §1・§5a〜c・リポジトリの外）の転記＋この節の証拠からの数え直し。証拠の写し: `workspace/casmi_daily/e1_docs_1211noon/`（manifest.json＋SHA256SUMS・103 ファイル・写し 2026-12-11 11:35:12 JST・写し前後 sha256 一致 assert）。数え直しの記録: `e1_docs_1211noon/recount/recount_1211noon.json`（80 asserts PASS・2026-12-11 11:37:14 JST・リポジトリの外）。前の節は書き換えない。このカードは browser 0・Kaggle API 0（証拠はローカル）・ページの値は昼 ① の実測の転記（タイトル一致確認済み）。

### 公開ノート top30 の差分と Twelve-Model V6 の監査（昼 ① の実測＋この節の数え直し）

- **top30 の実質新規 0**。最大変化 = Twelve-Model **26 位 → 1 位**（votes 4→35）。banany338 の「0-532」は朝の「0-531」のリネーム（votes 67 引き継ぎ・実測 Best 0.531 V3・表示版 V8 は無採点）= 新規 0.532 として数えない（report「調査が要ること」項目 3〈25 行〉と summary_1211noon.md §1〈10〜11 行〉・43 行の転記）。
- **Twelve-Model V6**（`mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion`・id_no 134601730）: ページ実測 **Public Score 0.532・Best Score 0.532 V6・Version 6 of 6・Runtime 46m 29s · GPU T4 x2・votes 35** = cosmorin 0.532（V1・votes 196）と並び**公開最良タイ**。CLI の lastRunTime は朝と同一だがページ版 V6 が最新 → ページ実測優先（report §5b の転記）。
- **V6 監査 4 点**（`nb_lb_1211noon/twelve_model_v5_v6_diff.json` をこの節で数え直した）:
  1. **dataset_sources の追加・削除 0（V5=V6=24 件・集合完全一致）**。kernel_sources も同じ（`popwenman/casmi26-scorer-train-v80`）。注記（食い違いの記録）: summary_1211noon.md 41 行は「V5 は 23 datasets」と書くが、diff JSON の実測は V5=V6=24 件。この節は実測に従う（23 は A のデータセット数〈朝節〉と一致・混同とみられる・判定はしない）。
  2. **pull = V6 で確定**（pull_equals_v6_cells=True・pull の sha256 `54592c9cede44613a608e6f454817f1193777844b8cba787f6f26fc49be3ae1a` = V6 の sha256）。朝節の「pull は最新版で V5 かどうかは未確認」はこれで解消。
  3. **追加分 = e160 埋め込み blob の更新（code35・+1/−1）と neural rank-1 swap（code38 置換・+337/−25・C2 arm a）＋新規コード 2 セル（code39 = 12 アーキテクチャ fusion・code40 = final checks）＋タイトル変更（markdown セル 0）**。セル数 V5 61（code 39）→ V6 65（code 41）。0.532 への寄与の内訳（swap 単独 vs fusion 単独）は未確認（アブレーション公開なし・report 結論〈6 行〉と summary_1211noon.md 42 行の転記）。
  4. **最終 2 本に影響なし（A 59612265・T 59069840 は提出済み・V6 は不採・記録のみ）**。採否は Public で変えない（11/22 規則）。
- A 比の dataset 追加 1（`cosmorin/casmi26-neon-3neural-scorers`・CC0・11 checkpoints・学習コード未監査）は朝 PR #468 で記録済み（上の朝節の入力 diff の行・README 12/10 夕の節）。
- **jnliang e160 = 変化なし**（ページ Version 2 of 2・Public 0.526・CLI lastRunTime 2026-12-06 20:04:27.463000 は 12/10 夜スナップショットと完全一致 → A の写しの基準は維持）。e167 0.531・cosmorin 0.532 V1 は不変（votes 169→196）。
- 判定 = **記録のみ・写しを作らず push/提出しない**（凍結＋最終 2 本確定の転記）。

### LB の同点の塊（2026-12-11T01:10:16 UTC の CSV・12/11 昼に追加）

- 昼 ① が取得した CSV（`workspace/casmi_daily/lb_1211noon/enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-12-11T01:10:16.csv`・sha256 `eb0ff7af5607a388ed0e780a77159bc1513c8b2651d36dab037c160186a17c96`・520,029 B〈wc -c〉）からこの節で直接数え直した（記録: e1_docs_1211noon/recount/recount_1211noon.json）。Rank が 0 の benchmark 1 行は除去し、Rank 列が 1..n であることを assert した（PASS）。**チーム数 N = 7,257**。
- **0.532 ちょうど = 422 チーム（293〜714 位）— 朝 231 → +191**（ラベル: 0.532 ちょうど）。
- **≥0.532 = 714 チーム — 朝 504 → +210**（ラベル: ≥0.532。0.532 ちょうどの +191 とは別の量）。
- **0.531 の同点 = 1,102 チーム（715〜1,816 位・朝 1,259 → −157）**。**0.526 の同点 = 58 チーム（1,952〜2,009 位）**。**0.511 の同点 = 104 チーム（2,599〜2,702 位）**。
- **銅の境目（上位 10%）: floor(0.1×N) = 725 位・ceil(0.1×N) = 726 位で、どちらの順位の点も 0.531**（不変・境目は塊の内側）。**1 位 0.591**（CSV 1 行目実測・TeamName `Aneesh & Yash & Vamshi`・朝から不変）。
- 自チームは **2003 位 / 7,257・taichiiiii 0.526**（TeamMemberUserNames の完全一致 1 行・L74。提出 18 回・最終提出 2026-12-09 17:06:16 UTC）。朝 CSV（2026-12-10T19:08:09 UTC・sha256 `ffa2c75541d7870450eb29233981b6efb00cbdb330412dfc8b21711d065007f1`・N 7,251・自 1956）との差: **自 −47（後退・点は不変）・N +6**。CSV 時刻差 **6 h 02 m 07 s**（この節の計算）。
- 前の節と同じ: 同点は先にその点に届いた順に並ぶ。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは位置の記録。

### topics の増分（昼 ① の sweep・証拠 `workspace/casmi_daily/t1_topics_1211noon/`）

- **280 題（新規 0・削除 0）** = snapshot_dawn/noon の id 集合 diff。**Σ commentCount 642→649**（この節で数え直した）。変化 4 題 = 752846（0→1）・758541（2→3）・766558（0→1）・766651（0→4）= **朝以降の新規コメント 7 件**（閾値 = 朝 sweep の終わり 2026-12-10T19:11:59Z・朝の最終記録コメント 14:51:50Z より後でも同じ 7 件になることを assert）。
- **主催者（Marie Killian）の新規 0 件**。内容のある 4 件はすべて cosmorin（上位公開作者・主催者ではない）: 3567300 = 766558「0.532 不変だが板が動いた。366/7,253・銀線 362 の 4 つ下」・3567303 = 766651「Enveda 再現ノートが Code gold（186 votes）」・3567308 = 758541 と 3567309 = 752846 で「凍結した 300 分子 holdout」「local と LB が双方向に食い違う」検証構成の開示（引用は report §5a の転記・数字はコメント投稿者のもの）。**記録のみ（開発は凍結・採用しない）**。残り 3 件 = 短い反応 2（3567281・3567304）と作者空欄 1（3567302・cc には計上）。
- 正の対照: **11/11 題でパース件数 = commentCount**（show/topic_*.json を postDate/content キーで数え直した・L82）。votes の変動 2 件（741359: 31→32・766558: −1→−2）はコメント増分の追跡対象外（diff_meta.json の other_field_changes）。
- **回答待ち 762314・765989・765548・766605 は回答なし継続**（4 題とも cc は朝から不変。762314 の主催者コメント 3565261 は 12/07 のもの〈記録済み〉で新規ではない）。

## 取得 2026-12-11 夕（① 07:08〜07:12 UTC 取得・12/11 夕 #471 で追加）

- 計画 2026-12-11 夕 項目 2（#471・カード t_1a249c92）。夕 ① の調査（report_2026-12-11_eve.md §1・§b〜e・リポジトリの外）の転記＋この節の証拠からの数え直し。証拠の写し: `workspace/casmi_daily/e1_docs_1211eve/`（manifest.json＋SHA256SUMS・65 ファイル・写し 2026-12-11 17:52 JST・写し前後 sha256 一致 assert）。数え直しの記録: `e1_docs_1211eve/lb_recount_card.json`・`nb_recount_card.json`・`topics_recount_card.json`・`arxiv_recount_card.json`・`pws_recount_card.json`（リポジトリの外）。前の節は書き換えない。このカードは browser 0・Kaggle API 0（証拠はローカル）・ページの値は夕 ① の実測の転記。

### 公開ノート top60 の差分（夕 ① の実測＋この節の数え直し）

- **新規 ref 0・脱落 0・lastRunTime の変化 0**（夕の top30_1211eve.csv＋top30_p2_1211eve.csv〈30+30=60 ref〉と昼の kernels_top30_p1/p2_1211noon.csv〈60 ref〉をこの節で突合: new []・gone []・lastRunTime 変化 0 = diff_noon_eve.json と一致）。
- **votes の変化 7 件**（diff_noon_eve.json と CSV からこの節で数え直した。**votes は点数ではない**〈L88〉。LB の点は CSV 実測〈下の LB 塊の節〉）:
  - report eve §c が名指しした 3 件: Twelve-Model（`mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion`）35→**78**・cosmorin silver（`cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`）196→**211**・banany338（`banany338/casmi26-0-532-explained-small-experiments`）67→**72**。
  - ほか 4 件（小幅・同じ diff の数え直し）: `mizeroluckygall/casmi26-six-model-fusion-neural-rank-1-swap` 176→178・`evgendvorkin/spectra-to-structures-deep-eda-molecular-clues` 217→218・`sanpier/casmi26-lb-0-531-neural-rank-1-swap` 271→274・`alexchilton/casmi26-0-527-what-moved-the-board-79-arms` 118→119。
- **jnliang e160（A の基準）は lastRunTime 不変**（report eve §c の転記: 昼の実測〈Version 2 of 2〉のまま）。ページでの点数・版の確認は今回していない（CLI 一次・report eve §c の転記）。
- 判定 = **記録のみ・写しを作らず push/提出しない**（凍結＋最終 2 本確定の転記）。

### LB の同点の塊（2026-12-11T07:08:12 UTC の CSV・12/11 夕に追加）

- 夕 ① が取得した CSV（`workspace/casmi_daily/lb_1211eve/enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-12-11T07:08:12.csv`・sha256 `fa881c7bf592a7eb15d3d5ccc95c5068de8e21c673c30703872f365b69e51d58`・520,622 B〈wc -c〉）からこの節で直接数え直した（記録: e1_docs_1211eve/lb_recount_card.json）。Rank が 0 の benchmark 1 行は除去し、Rank 列が 1..n であることを assert した（PASS）。**チーム数 N = 7,265**。
- **0.532 ちょうど = 537 チーム（301〜837 位）— 昼 422 → +115**（ラベル: 0.532 ちょうど）。
- **≥0.532 = 837 チーム — 昼 714 → +123**（ラベル: ≥0.532。0.532 ちょうどの +115 とは別の量）。
- **0.531 の同点 = 1,023 チーム（838〜1,860 位・昼 1,102 → −79）**。**0.526 の同点 = 57 チーム（1,995〜2,051 位）**。**0.511 の同点 = 101 チーム（2,622〜2,722 位）**。
- **銅の境目（上位 10%）: floor(0.1×N) = 726 位・ceil(0.1×N) = 727 位で、どちらの順位の点も 0.532**（昼 0.531〈floor 725/ceil 726〉→ 上昇。規約: 境目 = 0.1×N の floor/ceil 順位の点）。**1 位 0.591**（CSV 1 行目実測・昼から不変）。
- 自チームは **2046 位 / 7,265・taichiiiii 0.526**（TeamMemberUserNames の完全一致 1 行・L74）。昼 CSV（2026-12-11T01:10:16 UTC・sha256 `eb0ff7af5607a388ed0e780a77159bc1513c8b2651d36dab037c160186a17c96`・N 7,257・自 2003）との差: **自 −43（後退・点は不変）・N +8**。CSV 時刻差 **5 h 57 m 56 s**（この節の計算）。
- 前の節と同じ: 同点は先にその点に届いた順に並ぶ。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは位置の記録。

### topics の増分（夕 ① の sweep・証拠 `workspace/casmi_daily/t1_topics_1211eve/`）

- **280→281 題・Σ commentCount 649→652（+3）**（この節で list_pages 16 ページ〈page16 は "No topics found" の 0 行〉を数え直した: 281 題・Σ652。昼の 280/649 も t1_topics_1211noon/list_pages から数え直した）。
- **新規題 1 = 766886** "External Data & Pretrained Model Disclosure"（authorName: list = tule12345 / show = imissher・postDate 2026-12-11T02:50:10.128000〈show_766886.json〉・commentCount 0・votes −1）。外部データ開示の定型題（分類は report eve §b の転記）。
- **増 2 題**: 766558 cc 1→3（+2 = Maria Aqdas 3567336〈2026-12-11T01:57:30.497000・cosmorin の 0.532 再現の称賛〉と cosmorin 3567351〈03:18:43.863000・「382/7,257・銀線 362 の 20 下・Private 69% で未決」〉）・758541 cc 3→4（+1 = Yan 3567404〈06:45:41.977000・「Public を最終基準にしすぎるな」〉）。原文の引用は past-winning-solutions.md §5.7。
- **Maria Aqdas は同一性未確認**（主催者アカウントの確認済みリスト〈Marie Killian / davidhealeyenveda / ashleyoldacre / inversion〉に無い）。**裁定として扱わない**（report eve §b の転記）。
- **主催者の新規発言 0 件**（report eve §b の転記。この節の show 3 ファイルの新規コメント投稿者 = Maria Aqdas・cosmorin・Yan で、いずれも主催者ではない）。
- **回答待ち 765989・765548・762314・766605 は回答なし継続**（昼/夕の list から cc を数え直した: 0/0/4/0 で不変）。
- 正の対照: **3/3 題でパース件数 = commentCount**（show_766886/766558/758541.json を postDate/content キーで数え直した: 0=0・3=3・4=4・L82）。

### fr3to25-clean の実測と T pin の被覆（夕 ① の実測＋項目 1 の投稿）

- **3/3 sha 一致**: taeyangg4/casmi26-fr3to25-clean の fragfeat.py `7b54023d89617fafebbd052e500dba30a7825d8e6893e8bf6567fe11ab7f8ecf`・model.py `b6276a285903181455df40bfe1215788f31f3ed6466066152efa68d2f21f596d`・fr_model.pt `4888123625bfff8b56ee631b4048a402c5620ab5e7d403132de39814687443df` が T ノートブック plaintext pin cell 18:36-38 と一致（この節でコード再計算・W/e1_fr3pin_1211eve/verification.json とも一致）→ **plaintext 層 22/22 被覆完了**（昼 ③: 被覆 19・未被覆 3 → 夕実測 3）。
- データセット内蔵 SHA256SUMS **10/10**（内訳: 9 エントリと対応ファイルの再計算 sha256 が 9/9 一致＋SHA256SUMS 自身〈10 番目のファイル〉の sha256 `b64a82748e50ea98c40dab3a6f9b1492af79ef0dee90ed67e1c47b393851bf61` が夕 ① のダウンロード時実測記録と一致 1/1。項目 1 の投稿 7615132610 の内訳の転記・この節で 9/9 と自身 sha を再計算）。
- SOURCE.md の要約: fr_model.pt は作者自前の学習（fr_train_clean_v1.py 同梱・sha `ea363ad5143d49beb49d5622c8f85d6bb8c18a9a88c1e296e1f2dc98928d4f3c` 一致・train 254,971 クエリ・val group MRR 0.8892・GPU 3,182 s）。fragfeat.py/model.py は agentili/casmi26-fr-reranker-blend の公開コードのバイト写し（その重みは未使用）。
- ライセンス **CC-BY-NC-SA-4.0**（CLI 出力のまま）。**版数は未確認**（API が current_version_number=None を返す）。T 提出時（2026-11-28）の内容 = 現在の内容、は**【推論】**。
- fr3to25-clean は T の dataset_sources 15 件に入る（k5_freeze_record_1209night.md 38・44 行・リポジトリの外）。同 85 行に「版 1・last_updated 2026-11-14 13:12:14.013000・licence CC BY-NC-SA 4.0」は凍結時点（2026-12-09 夜）の記録として既存。
- 項目 1 の投稿: [#312 issuecomment-7615132610](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/312#issuecomment-7615132610) （2026-12-11 17:48:46 JST・個別 sha256 全文 3・SOURCE/ライセンス詳細・記録の単位は変更しない）。

### t_pins 記録の引用（昼 ③ 引継ぎ・run_2026-12-11_noon.md 項目 3）

- 引用: `workspace/casmi_daily/t_pins_1211noon/pins_table.md`（全 38 pin の表・カード t_a06ae23b・2026-12-11 12:34 JST 作成）: **plaintext 層 22 出現 / 22 distinct = 被覆 19 → 22（夕実測 3）**・**埋め込み層 17 出現 / 16 distinct = 被覆 10＋provenance 宣言 6**（埋め込み層は 22 に含めない）。証拠: t_pins_1211noon/pins.json・t_pins_1211eve/（pins_hex.txt・ds/ 10 ファイル）。
- 昼 ③ 引継ぎの「pins_table.md の docs 引用は次の docs 同期で」= この節。

## 取得 2026-12-11 夜（① 14:01〜14:17 UTC 取得・12/11 夜 #473 で追加）

- 計画 2026-12-11 夜 項目 5（#473・カード t_9ad79444）。今夜 ① の調査（report_2026-12-11_night.md §1・§b〜d・リポジトリの外）の転記＋この節の証拠からの数え直し。証拠の写し: `workspace/casmi_daily/docs_sync_1211night/evidence/`（SHA256SUMS・64 ファイル・写し 2026-12-12 01:13 JST・写し前後 sha256 一致 assert）。数え直しの記録: `docs_sync_1211night/recount_card.json`（137 checks FAIL 0・リポジトリの外）。前の節は書き換えない。このカードは browser 0・Kaggle API 0（証拠はローカル）・ページの値は ① の実測の転記。

### 公開ノート top60 の差分（① の実測＋この節の数え直し）

- **新規 ref 0・脱落 0・lastRunTime の変化 0・タイトル変更 0**（夜の top30_1211night.csv＋top30_p2_1211night.csv〈30+30=60 ref〉と夕の top30_1211eve.csv＋top30_p2_1211eve.csv〈60 ref〉をこの節で突合: new []・gone []・lastRunTime 変化 0・title 変化 0 = diff_eve_night.json と一致）。3 ページ目（61〜90 位・top30_p3_1211night.csv）も lastRunTime はすべて 12/07 以前（この節で実測: 2026-12-08 以降の行 0）。
- **votes の変化 5 件**（diff_eve_night.json と CSV からこの節で数え直した。**votes は点数ではない**〈L88〉。LB の点は CSV 実測〈下の LB 塊の節〉）:
  - Twelve-Model（`mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion`）78→**108**
  - cosmorin silver（`cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`）211→**216**
  - banany338（`banany338/casmi26-0-532-explained-small-experiments`）72→**77**
  - deep-EDA（`evgendvorkin/spectra-to-structures-deep-eda-molecular-clues`）218→**220**
  - sanpier（`sanpier/casmi26-lb-0-531-neural-rank-1-swap`）274→**275**
  - 0.532 系統の拡散は LB 塊 +195 と整合（report §c の転記）。
- **0.526 超の新構造なし**（report §c: ページ実測は対象候補 0 のため未実施）。自チーム taichiiiii の新ノート・新 version 0（report §c の転記: casmi26-a-e160v2-copy lastRun 12/09 14:30 UTC・dateCreated/lastRunTime 両順で確認）。
- 判定 = **記録のみ・写しを作らず push/提出しない**（凍結＋最終 2 本確定＋オーナー 12/11 夜「ノートの写しは不要です」〈owner_approval 57〜59 行・写し不出は確定〉の転記）。

### LB の同点の塊（2026-12-11T14:17:37 UTC の CSV・12/11 夜に追加）

- ① が取得した CSV（`workspace/casmi_daily/lb_1211night/enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-12-11T14:17:37.csv`・sha256 `1dcd4ab48028093888e80ffd07977c2cdee6c4a482214c6dbe53ac86ce18cd2c`・521,044 B〈wc -c〉・zip sha256 `986006d8c4f19c2fadd7429f2fdd746d212ff65d6161d79cc5ca2a2f32393d1e`）からこの節で直接数え直した（記録: docs_sync_1211night/recount_card.json）。Rank が 0 の benchmark 1 行は除去し、Rank 列が 1..n であることを assert した（PASS）。**チーム数 N = 7,269**。
- **0.532 ちょうど = 732 チーム（336〜1067 位）— 夕 537 → +195**（ラベル: 0.532 ちょうど）。
- **≥0.532 = 1,067 チーム — 夕 837 → +230**（ラベル: ≥0.532。0.532 ちょうどの +195 とは別の量）。
- **0.531 の同点 = 849 チーム（1068〜1916 位・夕 1,023 → −174）**。**0.526 の同点 = 51 チーム（2040〜2090 位）**。**0.511 の同点 = 100 チーム（2647〜2746 位）**。
- **銅の境目（上位 10%）: floor(0.1×N) = 726 位・ceil(0.1×N) = 727 位で、どちらの順位の点も 0.532**（夕から不変。規約: 境目 = 0.1×N の floor/ceil 順位の点）。**1 位 0.591**（CSV 1 行目実測・TeamName `Aneesh & Yash & Vamshi`・夕から不変）。
- 自チームは **2085 位 / 7,269・taichiiiii 0.526**（TeamMemberUserNames の完全一致 1 行・L74。提出 18 回・最終提出 2026-12-09 17:06:16 UTC）。夕 CSV（2026-12-11T07:08:12 UTC・sha256 `fa881c7bf592a7eb15d3d5ccc95c5068de8e21c673c30703872f365b69e51d58`・N 7,265・自 2046）との差: **自 −39（後退・点は不変）・N +4**。CSV 時刻差 **7 h 09 m 25 s**（この節の計算）。
- 前の節と同じ: 同点は先にその点に届いた順に並ぶ。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは位置の記録。

### topics の増分（① の sweep・証拠 `workspace/casmi_daily/t1_topics_1211night/`）

- **281 題不変（新規 0・削除 0）・Σ commentCount 652→656（+4）**（この節で list_pages 16 ページ〈page16 は "No topics found" の 0 行〉を数え直した: 281 題・Σ656。夕の 281/652 も t1_topics_1211eve/list_pages から数え直した）。
- **増 2 題**: 752846 cc 1→3（+2）・766651 cc 4→6（+2）= 新規 4 件。内訳と原文は past-winning-solutions.md §5.8（本文なし 2〈投稿者特定不能〉・Marco Pereira〈752846・20:43:08 JST・頑健性選択の意見 = 第三者の意見として記録のみ〉・Osaka〈766651・21:28:29 JST・本題と無関係〉）。**主催者の新規発言 0 件**（新規 4 件は主催者アカウントの確認済みリスト〈Marie Killian / davidhealeyenveda / ashleyoldacre / inversion〉のいずれも不在）。
- **回答待ち 765989・765548・762314・766605 は 4 題とも回答なし継続**（夕/夜の list から cc を数え直した: 0/0/4/0 で不変）。
- 正の対照: **2/2 題でパース件数 = commentCount**（show/topic_752846.json・topic_766651.json を postDate/content キーで数え直した: 3=3=3・6=6=6・L82）。votes の変動 5 題（742055: 3→4・752846: −2→−3・758541: 2→3・765862: 16→17・766558: −6→−7）はコメント増分の追跡対象外（diff_meta.json の数え直し）。

## 取得 2026-12-12 朝（① 19:07〜19:11 UTC 取得・12/12 朝 #475 で追加）

- 計画 2026-12-12 朝 項目 3（#475・カード t_dab76369）。今朝 ① の調査（report_2026-12-12_dawn.md §調査結果・リポジトリの外）の転記＋この節の証拠からの数え直し。証拠の写し: `workspace/casmi_daily/docs_sync_1212dawn/evidence/`（SHA256SUMS・72 ファイル・写し 2026-12-12 06:55 JST・写し前後 sha256 一致 assert）。数え直しの記録: `docs_sync_1212dawn/recount_card.json`（158 checks FAIL 0・リポジトリの外）。前の節は書き換えない。このカードは browser 0・Kaggle API 0（証拠はローカル）・ページの値は ① の実測の転記。

### 公開ノート top60 の差分（① の実測＋この節の数え直し）

- **新規 ref 0・脱落 0・lastRunTime の変化 0・タイトル変更 0**（朝の top30_1212dawn.csv＋top30_p2_1212dawn.csv〈30+30=60 ref〉と夜の top30_1211night.csv＋top30_p2_1211night.csv〈60 ref〉をこの節で突合: new []・gone []・lastRunTime 変化 0・title 変化 0 = diff.json と一致）。
- **votes の変化 10 件**（diff.json と CSV からこの節で数え直した。**votes は点数ではない**〈L88〉。LB の点は CSV 実測〈下の LB 塊の節〉）:
  - Twelve-Model（`mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion`）108→**125**
  - banany338（`banany338/casmi26-0-532-explained-small-experiments`）77→**85**
  - cosmorin silver（`cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`）216→**220**
  - six-model（`mizeroluckygall/casmi26-six-model-fusion-neural-rank-1-swap`）178→**179**
  - deep-EDA（`evgendvorkin/spectra-to-structures-deep-eda-molecular-clues`）220→**221**
  - sanpier（`sanpier/casmi26-lb-0-531-neural-rank-1-swap`）275→**276**
  - jnliang e167（`jnliang/casmi-e167-verbatim-sanpier-0531-r1swap`）2→**3**
  - davutkursun（`davutkursun/casmi26-v66ag-guarded-overlay-cell`）31→**32**
  - 6-scorer（`mizeroluckygall/casmi26-6-scorer-rank-1-locked-fusion`）41→**43**
  - jnliang e159（`jnliang/casmi-e159-0524-strat-keep1-6p-as355`）41→**42**
- **0.532 超の新しい構造なし・baseline 乗り換えなし**（report §調査結果の転記。Public は採否にも最終 2 本にも使わない〈オーナー 11/22 の規則〉）。Twelve-Model のソース pull はしていない（① が新規 0 と確認済み・L90 の保存は ① の記録を参照）。自チーム taichiiiii の新ノート・新 version 0（own_taichiiiii_1212dawn.csv 34 行・max lastRunTime 2026-12-09 14:30:06.390000 = casmi26-a-e160v2-copy・diff.json own と一致）。
- 判定 = **記録のみ・写しを作らず push/提出しない**（凍結＋最終 2 本確定＋オーナー 12/11 夜「ノートの写しは不要です」〈owner_approval 57〜59 行〉の転記）。

### LB の同点の塊（2026-12-11T19:07:39 UTC の CSV・12/12 朝に追加）

- ① が取得した CSV（`workspace/casmi_daily/lb_1212dawn/enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-12-11T19:07:39.csv`・sha256 `d7ad36d6def88983ca41c4a19f4b492757ba64e910075043145639e705f2654d`・521,583 B〈wc -c〉・zip sha256 `6a7e331c12aed8567a2a9d1a0447fe32a574dff10c871d764b111ed7391c3aa6`）からこの節で直接数え直した（記録: docs_sync_1212dawn/recount_card.json）。Rank が 0 の benchmark 1 行は除去し、Rank 列が 1..n であることを assert した（PASS）。**チーム数 N = 7,276**。
- **0.532 ちょうど = 798 チーム（352〜1,149 位）— 夜 732 → +66**（ラベル: 0.532 ちょうど）。
- **≥0.532 = 1,149 チーム — 夜 1,067 → +82**（ラベル: ≥0.532。0.532 ちょうどの +66 とは別の量）。
- **0.531 の同点 = 791 チーム（1,150〜1,940 位・夜 849 → −58）**。**0.526 の同点 = 50 チーム（2,062〜2,111 位・夜 51 → −1）**。**0.511 の同点 = 98 チーム（2,662〜2,759 位・夜 100 → −2）**。
- **銅の境目（上位 10%）: floor(0.1×N) = 727 位・ceil(0.1×N) = 728 位で、どちらの順位の点も 0.532**（夜から不変。規約: 境目 = 0.1×N の floor/ceil 順位の点）。**境目は 0.532 の塊（352〜1,149 位・798 チーム）の内側**。**1 位 0.591**（CSV 1 行目実測・TeamName `Aneesh & Yash & Vamshi`・夜から不変）。
- 自チームは **2,104 位 / 7,276・taichiiiii 0.526**（TeamMemberUserNames の完全一致 1 行・L74。提出 18 回・最終提出 2026-12-09 17:06:16 UTC）。夜 CSV（2026-12-11T14:17:37 UTC・sha256 `1dcd4ab48028093888e80ffd07977c2cdee6c4a482214c6dbe53ac86ce18cd2c`・N 7,269・自 2085）との差: **自 −19（後退・点は不変）・N +7**。CSV 時刻差 **4 h 50 m 02 s**（この節の計算）。
- 前の節と同じ: 同点は先にその点に届いた順に並ぶ。Public は採否にも最終 2 本にも使わない（オーナーの規則）ので、これは位置の記録。

### topics の増分（① の sweep・証拠 `workspace/casmi_daily/t1_topics_1212dawn/`）

- **281 題不変（新規 0・削除 0）・Σ commentCount 656→661（+5）**（この節で list_pages 16 ページ〈page16 は "No topics found" の 0 行〉を数え直した: 281 題・Σ661。夜の 281/656 も t1_topics_1211night/list_pages から数え直した）。
- **増 3 題**: 752846 cc 3→4（+1）・759307 cc 0→1（+1）・766651 cc 6→9（+3）= 新規 5 件。内訳と原文は past-winning-solutions.md §5.9（cosmorin 2・fireaideveloper 1・Starright 2）。**主催者の新規発言 0 件**（新規 5 件の投稿者はいずれも主催者アカウントの確認済みリスト〈Marie Killian / davidhealeyenveda / ashleyoldacre / inversion〉に不在）。
- **回答待ち 765989・765548・762314・766605 は 4 題とも回答なし継続**（夜/朝の list から cc を数え直した: 0/0/4/0 で不変）。
- 正の対照: **3/3 題でパース件数 = commentCount**（show/topic_752846.json・topic_759307.json・topic_766651.json を postDate/content キーで数え直した: 4=4=4・1=1=1・9=9=9・L82）。votes の変動 5 題（741659: 3→4・748068: 15→16・755319: 45→46・759307: 0→1・766651: −1→−3）はコメント増分の追跡対象外（diff_meta.json の数え直し）。
