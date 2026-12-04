# 上流の部品の差し替えに強いランカー入力（クエリ内の正規化・順位の特徴）

Issue #340（2026-11-29 昼 計画 項目 5、F2）。**この文書では何も測っていない**（学習・採点・holdout の読みは 0 回）。下の「効いた」はすべて各出典の著者の数字で、こちらの測定ではない。§3 の案は回していない。

- 目的: 部品を 1 つ自前に替えるたびに LB が 0.04〜0.05 下がった（教訓 L1: #77 Engine 2 を自前表に 0.435、#82 Engine 1 の FP バンクを作り直し 0.449）。L1 の原因の候補「下流が元の部品の点の分布に合わせて学んでいる」（**未確認**）に効く入力の作り方を拾い、版 1a（#317）・版 2（#315）・#314 の差し替えで、ランカーの入力を決める材料にする
- 先に書いておく限界: #77・#82 の差し替えの下流が「学習した部品」だったか「固定の式」だったかは、この文書では確かめていない。#314 の TTP の経路では、下流に neural の点を読む学習済みの部品は無く、固定の RRF と、neural_cos・neural_fp の絶対値の閾値（#314 の事前登録コメント、PR #337 `docs/research/ttp-scorer-swap.md`）がある。したがって「学習した下流の合わせ込み」と「固定の式の閾値・鋭さの合わせ込み」の 2 つを分けて扱う（§2.3）

## 0. 出典と読んだ範囲

印: **【開いて確かめた】** = 本文を自分で取得して読んだ（読んだ範囲を書く）。**【未確認】** = 開いていない、または開いたが該当の記述が無かった部分。取得はすべて 2026-11-29。

1. **LETOR 3.0 の論文** — Qin T, Liu T-Y, Xu J, Li H. "LETOR: A benchmark collection for research on learning to rank for information retrieval". Inf Retrieval 13, 346–374 (2010). doi:10.1007/s10791-009-9123-y 、著者版 PDF https://microsoft.com/en-us/research/wp-content/uploads/2016/08/letor3.pdf
   - **【開いて確かめた】** 著者版 PDF を curl で取り、pypdf で文字にして（74,676 字）`QueryLevelNorm` の段落（§3.5 Finalizing Datasets の 3 版の説明と 5-fold の分け方）を読んだ
   - **【未確認】** QueryLevelNorm の**式**。本文は「Taking into consideration that the values of different features or different queries may vary largely, this version further conducted query-level normalization of the feature values based on the Feature MIN version」とだけ書き、式を書いていない（PDF の全文で `QueryLevelNorm` の出現は 2 か所だけ）。よく言われる「クエリ内の min-max で [0,1]」は、この文書では出典で確かめていない
   - ライセンス: 論文は Springer の出版（著者版 PDF は Microsoft Research が公開）。使うのは考え方だけ
2. **LETOR 4.0** — Qin T, Liu T-Y. "Introducing LETOR 4.0 Datasets". arXiv:1306.2597 (2013). https://arxiv.org/abs/1306.2597 （PDF https://arxiv.org/pdf/1306.2597）
   - **【開いて確かめた】** PDF の全文（短いメモ）。Supervised ranking の 3 版（NULL・MIN・QueryLevelNorm）、Rank aggregation の版（特徴が「入力の各ランキングでの順位」だけ）
   - **【未確認】** ここにも QueryLevelNorm の式は無い
   - ライセンス: arXiv（ライセンスのリンクは確かめていない）。使うのは考え方だけ
3. **Montague & Aslam 2001** — Montague M, Aslam JA. "Relevance score normalization for metasearch". CIKM 2001, 427–433. doi:10.1145/502585.502657 、著者 PDF https://www.ccs.neu.edu/home/jaa/papers/MontagueAs01b.pdf
   - **【開いて確かめた】** 著者 PDF の §1（点と順位の違い）、§3（正規化の 3 方式と、shift invariant・scale invariant・outlier insensitive の 3 条件、Table 1）、§4（候補に出なかった文書の点の推定）、§6.3・§7（結果と結論）。図の数値は読んでいない（PDF の文字起こしでは図の軸しか取れない）
   - ライセンス: ACM の出版（著者のページで公開）。使うのは考え方だけ
4. **Cormack, Clarke & Büttcher 2009（RRF）** — "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods". SIGIR 2009. doi:10.1145/1571941.1572114 、著者 PDF https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
   - **【開いて確かめた】** 2 ページの全文（式、Table 1〜3、Discussion）
   - ライセンス: ACM の出版（著者のページで公開）。RRF は TTP の build_consensus がすでに使っている（#314 の事前登録コメント）
5. **Qin Z ら 2021（ICLR）** — Qin Z, Yan L, Zhuang H, et al. "Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees?". ICLR 2021. https://openreview.net/forum?id=Ut1vF_q_vC （PDF https://openreview.net/pdf?id=Ut1vF_q_vC）
   - **【開いて確かめた】** PDF の §1、§2.2（LambdaMART の式 5）、§3 の Table 1・2、§4.1 の Feature transformation の段落、§4.2.1 の式 6（log1p）、付録 B.6・C の一部
   - **【未確認】** 付録 B.1 の Table 5 の数値（見出しまでしか読んでいない）、Saberian ら 2019・Zhuang ら 2020（特徴の変換の論文）は開いていない
   - ライセンス: OpenReview の公開。使うのは考え方だけ
6. **TC のエンジン（公開コード）** — `ahmedberatozer/casmi26-training-code`（以下 TC、MIT。`final-repro-inventory.md` 20 行）の `v1fe_code_casmi/engine.py`（sha256 `d914bf9d5eb56cfff434b5d53a4d55881b97697aa834a627d9932a4f8c650d27`。#317 の原因分析で scratch に取った写し。scratch にある別の写し `v4b_mv/code/casmi/engine.py` も同じ sha256 だが、その取得元は記録を確かめていない。TC の trial の記録にある `engine_v6/code/casmi/engine.py`（`v4b-sim1-t4-trial_report.json` 274 行、sha256 78554b89…）とは**別のファイル**で、段 1 が実際にどちらを使うかはこの文書では確かめていない）
   - **【開いて確かめた】** 50〜57 行（`_rank_norm`・`_z`）、66〜79 行（FEATURES の 94 列）、357〜393 行（fz 系・fp 系・el 系の列の式）、444〜462 行（`mr`・`*_x_fz`・`agree_*`・`gen_rank_fz`）
   - 版 1a・版 2 のランカー（v4b、LightGBM lambdarank）の基本 94 列は、この式で作られる（`fpnet-v2-prereg.md` 80 行）
7. 参考（このリポジトリの記録、新しくは開いていない）: 公開ノート flexonafft の joint ranker が、FPNet の点を z 標準化 `fzz`・`fz_gap`・log 順位の形で入れていること（`public-lineage-frigid-alignability.md` §2.2 の 5、「確認」の印つき）。0.479 版の prior の段が「上位 TOPN を z 標準化してから人気度を足す」こと（`scripts/local_eval/run.py` 8 行の docstring）

## 1. 各出典の要点

### 1.1 LETOR（出典 1・2）: クエリ単位の正規化は標準の前処理として配られている【開いて確かめた／式は未確認】
- LETOR 3.0 の 7 データセット、4.0 の MQ2007・MQ2008 は、どれも「NULL・MIN・QueryLevelNorm」の 3 版で配られ、5-fold の分け方は QueryLevelNorm 版に付いている（4.0 の本文）
- 理由として書かれているのは「特徴の値が、特徴ごと・**クエリごと**に大きく違う」ことだけ
- LETOR 4.0 の rank aggregation の版は、特徴が「入力のランキングでの文書の順位」だけ（点を渡さない。本文の例の行では、入力ランキングでの順位が 25 列〈1〜25〉）
- こちらへの意味: 「クエリの中で揃えた特徴」は、学習順位づけのベンチマークでは前処理の既定。ただし**式が出典に無い**ので、min-max か z かは各自が決める（下の Montague & Aslam が比べている）

### 1.2 Montague & Aslam 2001（出典 3）: 点を揃える 3 条件と、外れ値に強い正規化【開いて確かめた】
- 別々の検索システムの点は「尺度・範囲・分布が違い、そのままでは比べられない」。著者は点の意味（確率か、対数オッズか）を仮定せず、各システムを中身の分からない専門家として扱う
- 正規化に望む 3 条件: **shift invariant**（定数を足しても同じ）、**scale invariant**（定数を掛けても同じ）、**outlier insensitive**（1 件の外れ値で他が動かない）
- 3 方式（Table 1）: Standard（min を 0、max を 1）、Sum（min を 0、和を 1）、ZMUV（平均 0、分散 1）。3 つとも shift・scale invariant だが、Standard は max と min に依るので外れ値に弱い
- 結果（§6.3、著者の記述）: CombSUM では ZMUV が Standard より「ほぼいつも有意に良い」、Sum より「たいてい良い」。CombMNZ では ZMUV は悪い（負の点を数で掛けるため）。結論は「max と min より頑健な統計量を使うだけで有意に良くなる」
- 候補に出なかった文書の点は、ZMUV では平均の 2 標準偏差下（−2）と置いた（定数は調整していないと著者が書いている）
- 同じ論文の §1: 点は順位より情報が多い（点から順位は作れるが逆はできない）。なので点を捨てる前に、点を揃える
- こちらへの意味: TC の `fz_z` は ZMUV と同じ形（§2.1）。`fz_gap`（最大との差）は shift invariant だが scale invariant でない。`fz_softmax` は固定の温度なので scale invariant でない

### 1.3 Cormack ら 2009（出典 4）: 順位だけの融合（RRF）が点の融合や個々のランカーに勝った【開いて確かめた】
- RRF: score(d) = Σ_r 1/(k + r(d))、k = 60 は予備実験で決めて以後変えていない（Table 1 では k 10〜100 で MAP がほぼ同じ）
- 結果（著者の数字）: TREC の 4 組で RRF が Condorcet に全勝、CombMNZ に 1 回を除いて勝ち、最良の単独の系に人手入りの 1 回を除いて勝った。LETOR 3 の基準の学習順位づけ 6 本の融合では RRF 0.6051 が最良の個々（ListNet 0.5846）より +0.02、CombMNZ（点の融合）とは −0.0056（有意でない）
- 著者の考察: RRF は「個々のランキング手法が返す任意の点を見ないで順位を組み合わせる」性質を Condorcet と共有する。CombMNZ は「較正されていない点」を足すので結果のばらつきが大きく、「たまたま扱いやすい点だった」かどうかに左右される、と推測している
- こちらへの意味: 上流を替えても、順位だけを使う結合は点の尺度の変化を受けない。TTP の build_consensus が RRF なのは、#314 の差し替えには有利な形（ただし #314 の事前登録にある neural_cos・neural_fp の絶対値の閾値と z の混ぜ方の鋭さは、点の尺度に依る）

### 1.4 Qin Z ら 2021（出典 5）: GBDT は特徴の「単調な変換・尺度」に強いが、それは学習と推論で同じ変換のとき【開いて確かめた】
- 著者の §4.1: 学習順位づけのデータは尺度の違う、裾の長い特徴が多い。木のモデルは特徴の空間を分けるのが得意で、変換と尺度を自分で扱える（ニューラルの弱点として、log1p の変換（式 6）を足すと良くなったと書く）
- LambdaMART（式 5）の lightgbm 実装 λMART_GBM が 3 つのベンチマークで最も強い基準（Table 2）
- こちらへの意味（著者の主張ではなく、こちらの読み）: 木の分割は、学習と推論で**同じ**単調な変換がかかるなら結果が変わらない。部品の差し替えは逆で、学習は元の部品の点、推論は新しい部品の点になる。木の閾値（例: `fz > 0.35`）は元の点の尺度で切られているので、尺度が変わると枝が変わる。これを防ぐのは「どちらの部品でも同じ尺度になる入力」（クエリ内の順位・z）か、「ランカーを新しい部品の点で学び直す」（L1 の「組で学び直す」）のどちらか

### 1.5 TC のエンジン（出典 6）: v4b の 94 列のうち FPNet の点から作る列の、変換に対する性質【開いて確かめた】
- `_rank_norm(x)`: 大きい順の順位を 0〜1 に（0 が 1 位）。`_z(x)`: クエリの中の平均と標準偏差で z（sd ≤ 1e-9 なら 0）
- `fz_avg = cfp @ (0.5·(z_single + z_merged))`（候補の指紋 × FPNet のロジット）。下の §2.1 の表に、各列がどの変換で変わらないかを式から分けた

## 2. こちらへの当てはめ

### 2.1 v4b の FPNet 由来の列を、変換に対する性質で分ける（式から。データは見ていない）
上流の部品の差し替えで点が変わるとき、そのうち「クエリの中での並び」以外の変化（尺度・ずれ・鋭さ・確率の較正）が L1 の候補の原因にあたる。列を、どの変化まで受けないかで分ける。

- **R（クエリの中の単調な変換で変わらない＝並びだけ）**: `fz_rank`、`fz_top`（最大と等しいか）、`gen_rank_fz`、`lib_x_fz`・`ap_x_fz`・`fr_x_fz`（それぞれ lib_max・ap・fr_int に (1 − mr) を掛ける。mr = `_rank_norm(fz_avg)`、450〜456 行）、`agree_lib`・`agree_ap`（ライブラリ・類似物の最良の候補の mr）
- **Z（クエリの中の正の一次変換で変わらない）**: `fz_z`
- **S（尺度に依る。ずれには依らないものを含む）**: `fz`・`fz_single`・`fz_merged`（生の点 / 100）、`fz_norm`（/√(候補のビット数 cbits) /10、378 行）、`fz_gap`・`fz_single_gap`・`fz_merged_gap`・`fz_grp_gap`（差なのでずれには依らないが尺度に依る）、`fz_softmax`・`fz_grp_ent`（指数の前の係数 4/√nbits＝温度の逆数が固定。尺度が 2 倍なら鋭さも 2 倍）
- **C（ロジットの確率としての較正に依る）**: `fp_ll`・`fp_ll_gap`（σ(z_avg) を通した対数尤度とその最大との差、367〜370 行。ll のずれには依らないが z の較正に依る）・`fp_cos`・`fp_tan`（σ(z) と 0.5 の閾値）、`el_c`・`el_n`・`el_o`・`el_sum`（FPNet の元素の頭の予測と候補の分子式の差の絶対値）。`el_rank` は順位だが、元素の頭の出力の並びなので R に近い
- 版 2 の事前登録（`fpnet-v2-prereg.md` 80 行）では、これらを「値だけ版 2 のバンクで作り直す」と決めてある。この分け方は、その作り直しの後でも、**ランカーを学び直さないとき**にどの列が元の尺度のまま閾値を当てられるかを示す
- 一般の注意（Montague & Aslam §1）: R・Z だけにすると、クエリの間で比べられる情報（1 位の点の高さ＝確信度、クエリの難しさ）を捨てる。v4b にはクエリ単位の列（`fz_grp_ent`・`fz_grp_gap`、`n_cand` など）もあり、L1 の原因がこれらにある可能性も同じく残る

### 2.2 3 つの作り方と、それぞれが効く原因
1. **クエリ内の順位・z だけを入れる（R・Z）**: 上流の尺度・ずれ・鋭さの違いを受けない（出典 3・4・5 の読み）。失うのは、クエリをまたぐ確信度の情報
2. **ランカーを新しい部品の点で学び直す（組の学び直し）**: 版 1a（#317）の設計。学習と推論の尺度が一致するので、S・C の列も使える。L1 の「組で学び直す」と同じ。ただし学び直したランカーと元のランカーの差は「部品の強さ」と「合わせ込みの解消」が混ざる
3. **固定の式の下流（RRF・閾値）**: 順位の融合（RRF）は尺度を受けない（出典 4）。絶対値の閾値・固定温度の softmax・z の混ぜ方は尺度を受ける（#314 の TTP の経路）

### 2.3 版 1a・版 2・#314 で、この文書から言えること（決定ではない）
- 版 1a・版 2: 設計は 2（学び直し）で、L1 の原因候補を直接は受けない。ただし「単独の差し替え」の損失と「部品の弱さ」を分けるには §3.1 の交差の評価が要る
- #314: 下流は 3（固定の式）。RRF の部分は尺度を受けないが、neural_cos・neural_fp の絶対値の閾値と z の鋭さは受ける。診断提出の帯（#314 の事前登録）を読むとき、この 2 か所を「尺度の交絡」として書いておくと、Δ < −0.08 の原因を探す順番が決まる（配線の次にこの 2 か所の分布）。**帯や設定は変えない**
- 新しい列を足す・列を選び直すことは、この文書では決めない（ハイパラ・列の選び直しの禁止。足すなら別の Issue で事前登録してから）

## 3. 手元で測れる案（この Issue では回さない）

### 3.1 照会 fold のランカー CV（#333 の `scripts/train/ranker_query_fold_cv.py`）での交差の評価
- 問い: 上流のバンクを A（作者の TC 06 の FPNet）から A′（自前で学び直した FPNet、#336）に替えたとき、**ランカーを学び直さない**と MRR がどれだけ落ち、その落ち方が列の性質（§2.1 の R・Z と S・C）でどう違うか
- 量（各照会 fold k について、fold k を外して学習したモデルで fold k の照会だけを採点する。道具の assert のまま）
  - M(AA): A の rows で学習し、A の rows で採点
  - M(A′A′): A′ の rows で学習し、A′ の rows で採点
  - M(AA′): A の rows で学習したモデルで、**同じ照会の A′ の rows** を採点（単独の差し替えの模擬）
  - 差し替えの損失 = M(AA′) − M(A′A′)（合わせ込みの分）、部品の差 = M(A′A′) − M(AA)（部品の強さの分）。L1 の交絡（「重みが弱い」か「ランカーが合わない」か、スキルの落とし穴）を分けられる
- 列の組（性質で前もって決める。値で選ばない）
  - full: v4b の 94 列（＋族は版 1a と同じ）
  - RZ: §2.1 の S・C の列を除いたもの（R・Z の列と、FPNet に依らない列は残す）
  - SC: §2.1 の R・Z の列を除いたもの
- 仮説（結果の前に書く）: SC の差し替えの損失は full より大きく、RZ の損失は 0 に近い。逆になった、または全部 0 に近いなら、L1 の原因は「ランカーの合わせ込み」ではない側（候補の集合の変化、部品の弱さ）にある
- 条件（すべて満たすときだけ読む。7 は満たせなければ解釈を弱める）
  1. A と A′ の rows が**同じ照会・同じ候補**であること。版 1a の段 1（PR #339、`s1full`）は候補の生成（`EngineCfg(generate=True)`）がバンクの点を使うかが未確認なので、候補が違えば M(AA′) は作れない。先に候補の集合（照会ごとの候補の key の集合）の一致を数え、一致しない照会の数を記録する。一致しない照会は M(AA′) から外し、外した数を書く
  2. A′ の rows は、A′ の push（#317 の関門 g1）と段 1〜3 の完了の後でしかできない。いまある rows は trial 1（作者の A、17,590 行、status incomplete＝syn が無い）だけ
  3. 必要な集合（`fpnet-v2-required-sets.json`: 型 np・nplib・syn・plusk と組 c1・c2・c3）を全部、別々に出す。1 つでも 0 件なら判定しない
  4. 区間は照会の構造（sid）での対の bootstrap（2,000 回、seed 0、95%）。MDE（≈ 2.8·sd(Δrr)/√n）は対の差の sd が要るので、M(AA) だけからは出せない。読む前に、sd(Δrr) の代わりに上限 √(sd₁² + sd₂²)（sd₁・sd₂ は比べる 2 つの構成それぞれの per_query の rr の sd。2 つの rr が負に相関しない ρ ≥ 0 のときの上限）を使うと決めて、その値を書く。ρ ≥ 0 を仮定しない上限は rr ∈ [0,1] からの sd(Δrr) ≤ 1
  5. ハイパラは `ranker_v4b.json` のまま（道具が assert する）。列の組は上の 3 つだけで、結果を見て組を足さない・選ばない
  6. 道具の変更が要る: いまの `ranker_query_fold_cv.py` は基本の 94 列を必ず全部使い、v4b の並びと違えば止まる（379 行）。(a) 学習の rows と採点の rows を別に渡す引数、(b) 基本の列を除く引数（`--allow-non-v4b-features` と組で記録に残す）を足す PR が先に要る
  7. 上流の点が照会構造を学習で見ていないか: 道具の assert が守るのはランカーの段の fold だけ。A（TC 06）と A′（#336、TC 06 を `--holdout np,nplib,syn,plusk,twin` で学習）のそれぞれで、rows の照会構造が FPNet の学習から外れているか（TC 06 の holdout と段 1 の照会の対応）を先に確かめる。この文書では確かめていない。外れていなければ、M(A′A′) − M(AA) には覚え込みの度合いの差が混ざり、M(AA′) も学習で見た点どうしの比べになって本番の差し替えと同じ意味にならない。その場合は分解の解釈を弱めて書く
- この測りは**採否を決めない**（部品の採否は #317 の事前登録の規則のまま）。L1 の原因の切り分けにだけ使い、結果は教訓の表に書く

### 3.2 v3 で測る案（fold-safe の fold 0 のモデルで作った点の列に限る）
- 条件: v3 で使う点の列は、fold 0 を学習・内部検証・refit から外したモデルで作ったものだけ。v3_c1・v3_c2 の正解 200 + 200 が fold 0 であることの根拠は、モデルごとに別: v3-a（FPNet）は fold-safe FPNet の split（`split.parquet` の fold=hold、`scripts/cv/local_fold0_logits.py` の docstring）で、v3 がそこから作られていることは `docs/research/b8-fold-counts/b8_fold_counts.json` と `trainstruct-bias.md` 30 行の記述による（この文書では数え直していない。v3-a を回す前に、正解が split で fold=hold であることを数え、外れがあればその分子を外して数を書く）。v3-b（#314 のスコアラー）は fold_identity を scorer_key で引いて全部 fold 0（#314 の事前登録コメント、11/29 に数えた）。A・A′・版 2・#314 の full・fold 1〜4 は v3 の正解を見ているので使わない。v3 では採否を決めない（版 1a・版 2 の部品は train 全体で学習していて v3 の正解を含むため）。C1 と C2 を両方書く（C2 は対照 0.0000＝正解がプールに無いので、プールの中の並びの測りとしては読めない。値は記録する）
- 案 v3-a（今の材料でできる）: fold-safe の fold 0 の FPNet のロジット（`scripts/cv/local_fold0_logits.py`）で `scripts/local_eval/run.py --stages score,prior,frag` を回し、score の点に**クエリの中で**前もって決めた変換をかけて、どの段の出力が動くかを見る
  - 変換（結果の前に固定）: 正の定数倍 c ∈ {0.5, 2}（鋭さの変化の模擬）と、符号つきの冪 sign(x)·|x|^p（p ∈ {0.5, 2}、並びは保つが尺度の形を変える）。これらは上流の差し替えの模擬で、モデルの設定ではない（値を結果で選ばない・足さない）
  - 予想（式から）: score の段は並べ替えだけなので全部の変換で出力が同じ。prior の段は z 標準化の後に人気度を足すので、定数倍では同じ、冪では動く。frag の段は `fuse.rerank_multi` が点をどう使うかを確かめていない（**未確認**）
  - 出力: 各変換で submission の sha256 が対照（821c05b5…・1b561bc0…）と同じか、違えば MRR の差（C1・C2）と動いた分子の数
  - 読み方: 段ごとの「尺度を受けるか」の確認にだけ使う。結果で変換や入力の形を選ばない（下の注意と同じ。決めるのは §3.1 か事前登録した診断提出だけ）
- 案 v3-b（別の PR が要る）: 上流を fold-safe の別のモデルに替える。候補は #314 の自前スコアラーの **fold 0** のモデル（fold 0 を学習から外している。`train_fold.py` 102〜107 行、#314 の記録）。ただし入力（Morgan 2048 bit）も出力（neural の点）も FPNet と違うので、`run.py` にスコアラーの段を足す PR が要る（#314 の記録のとおり）。点を (i) 生のまま、(ii) クエリの中の z、(iii) 順位にして同じ prior・frag の段に入れ、上流を替えたときの下流の利得（prior+frag − score だけ）の変わり方を比べる
- どちらも v3 のための新しい定数・重みを作らない。v3 の値で入力の形を選ばない（形の採否は 3.1 か事前登録した診断提出で）

## 4. この文書の後でやること（決定ではなく候補）
- §3.1 の道具の変更（交差の評価と列の除外）を、A′ の rows ができる前に PR にする（rows を待たずにテストできる）
- §3.2 の v3-a は軽い（CPU、既存の fold 0 のロジット）。回すなら事前登録してから 1 回だけ
- 未確認のまま残るもの: LETOR の QueryLevelNorm の式、#77・#82 の下流の種類、`fuse.rerank_multi` が点の尺度をどう使うか、版 1a の段 1 で候補の集合がバンクに依るか、段 1 の照会構造が A・A′ の FPNet の学習から外れているか（§3.1 条件 7）、段 1 が実際に使う engine.py の版（§0 出典 6）
