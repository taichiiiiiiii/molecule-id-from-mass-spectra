# 調査: c3 型の analog の救い上げの先行例と、固定の位置への差し込みの害（#385）

- 書いた日: 2026-12-04 夕（カード t_2f0c3501、計画 `plan_2026-12-04_eve.md` 項目 5）
- 関連: #369（自前の CH2、事前登録 issuecomment-7372638901）・#367（c3 の候補生成の調査）・#376（0.520 系統の差分）
- 範囲: 記録と「測る案」だけ。**この文書の中では何も計算していない**（§4 の数は、既に Issue に記録された数の掛け算だけで、そう書いてある。§5 は案だけで数は無い）。提出 0・Kaggle への push 0・GPU 0
- 決めていること（計画の決定 5、結果を見る前）: 0.521 系統（torrreeesss の ACR、IONWRAITH v27）には乗り換えない・取り入れない。固定の位置に差し込む定数つきの規則で、Public で決めないため

## 1. 出典

### 開いて読んだもの
1. **torrreeesss「CASMI26 — 0.521 baseline + Analog Candidate Rescue」**（Version 1 of 1、2026-12-04 07:06 UTC、GPU T4 x2、Runtime 45m 57s、Apache 2.0）
   - https://www.kaggle.com/code/torrreeesss/casmi26-0-521-baseline-analog-candidate-rescue
   - `kaggle kernels pull torrreeesss/casmi26-0-521-baseline-analog-candidate-rescue -m`（12/04 18:23 JST、ipynb sha256 `27e34be7…d4b235`、39 セル）。読んだセル: 0（説明）・32（analog の候補を作るセル。この版では `ANALOG_MODE = 'dump'` で `analog_cands.json` を書くだけ）・34（VT の一致のセル。`analog_cands.json` を読む）・**36（ACR 本体）**・37（ICE+GL の並べ直し、ACR の後に走る）・**38（ACR の候補が最後に何位に残ったかの監査）**。番号は 0 始まり
   - ページ（headless、ログインなし、`document.body.innerText`）: 「Copied from torrreeesss (+114,-142)」「Version 1 of 1」「2757.1 second run - successful」。**Public Score の表示は無かった**
   - 出力 `acr_audit.json`（`kaggle kernels output … --file-pattern acr_audit.json`、ファイルの時刻 12/04 07:52〈走りの開始 07:06 UTC＋約 46 分と合うので UTC と見られる〉）: `run = commit`、400 分子、`inserted 58`・`no_qualified_novel_candidate 223`・`missing_analog 110`・`direct_protected 9`。`final_ranks` は 58 本すべて **最終 2 位**（4 位に差し込んだ後、セル 37 の並べ直しで 2 位に上がった）
2. **MSFlow**: Mqawass, Le, Theis, Clevert「De novo molecular structure elucidation from mass spectra via flow matching」arXiv:2602.19912
   - v1（2026-02-23）https://arxiv.org/abs/2602.19912v1 の要旨: 分子式で制約した transformer でスペクトルを連続の埋め込みにし（段 1）、離散の flow matching の復号器で構造を作る（段 2）。「最大 45% のスペクトルを正しい構造に訳せる。従来の最良の最大 14 倍」。学習済みの模型を非商用で GitHub に公開と書く
   - v2（2026-03-12、1 KB、withdrawn）https://arxiv.org/abs/2602.19912v2 のコメント欄の原文: 「This preprint has been withdrawn by the authors after identifying a potential data leakage issue. Further analysis is underway」
3. **MS2Query**: de Jonge et al.「MS2Query: reliable and scalable MS2 mass spectra-based analogue search」Nature Communications（2023-03-29 公開、open access）https://doi.org/10.1038/s41467-023-37446-4 （https://www.nature.com/articles/s41467-023-37446-4 を開いた）
   - Spec2Vec・MS2Deepscore の構造類似の予測と前駆体の質量を合わせた機械学習で、ライブラリの analog（完全一致ではないが化学的に近い分子）と完全一致を並べる
   - 評価は「完全一致の test set」と「**analog の test set**（ライブラリに同じ分子のスペクトルが無い照会）」を分けている。analog の set は 2D 構造の単位で 20 fold に分け、「完全一致はライブラリから除いて、最良の答えが analog になるようにした」。どの照会のスペクトルも MS2Deepscore・Spec2Vec・MS2Query の学習に使っていない
   - analog の良さは「回収率に対する平均 Tanimoto」で測る（modified cosine の方法は回収率 35% で平均 Tanimoto 0.45）
4. **MassSpecGym**: Bushuiev et al., NeurIPS 2024 Datasets and Benchmarks、arXiv:2410.23326（HTML 版 v3 https://arxiv.org/html/2410.23326v3 の「Train-validation-test splitting」と de novo の指標の節を読んだ）
   - 従来の分け方（2D InChIKey が同じ分子だけを別の fold に分けない）では、小さな修飾だけ違う近い分子（Tanimoto > 0.85）が学習から test に漏れる、と図 3 で示す
   - MassSpecGym は学習と test の間の MCES（結合の編集距離）が 10 未満にならないように分ける
   - de novo の指標: 上位 k の正解率に加えて、上位 k の中の最小 MCES と最大 Tanimoto

### 開いていない・確かめていないもの（未確認）
- ACR のノートの **Public Score**（ページに表示が無い。タイトルの「0.521」は親の系統の数で、この版の点ではない可能性がある。`workspace/casmi_daily/lessons.md` の L23: タイトルの点と実際の Public が違った例があり、作者の目標の値をタイトルに書いていた）
- 隠れテストの再実行で ACR が何本差し込んだか（読めたのは commit の走りの監査だけ。commit の走りの 400 分子は見える test）
- 58 本すべてが最終 2 位になった仕組み（セル 37 の `rerank_multi` の式は読み切っていない。原因は未確認）
- セル 32 の analog の LightGBM（`analog_ranker3.txt`、「held-out の library 分子で学習」とコメント）の学習データと、CASMI の train との重なり（漏れの有無は未確認）
- MSFlow の本文・GitHub・漏れの中身（v2 は 1 KB で本文が無い）
- MS2Query・MassSpecGym の本文の数（上に引いたもの以外）は読んでいない

## 2. ACR（Analog Candidate Rescue）の規則（セル 36 のコードから）

### 定数（セル 36 の原文。計画の「4 つの定数」に、発動しない条件の閾値 1 つを足した 5 つ）
- `ACR_DIRECT_MAX = 0.80` — 「original Analog direct-match protection」。発動しない条件に使う
- `ACR_MIN_PRED = -1.0` — 「original VT agreement score floor; heuristic here」
- `ACR_MAX_PPM = 8.0` — 「baseline MASS_FULL scale」
- `ACR_SLOT = 4` — 「experimental 1-based insertion position」
- `ACR_TOP_K = 3` — 「search only among top three generated analogs」
- どの定数にも、選んだ根拠（検証の数）は書かれていない

### 発動しない条件（分子ごと、`acr_select`）
- 分子の中性質量が無い・有限でない・0 以下 → `missing_mass`
- `direct`（analog のセルが記録した、ライブラリとの直接の一致）が有限でない、または **≥ 0.80** → `direct_protected`（c1 型の守り）
- analog の構造の一覧が空 → `no_structures`
- 分子が `analog_cands.json` に無い → `missing_analog`
- 上位 3 本の analog のどれも次をすべて満たさない → `no_qualified_novel_candidate`（RDKit で読めず key が空になる候補は飛ばす）
  - analog の点 `pred` が有限で、**床 = max(−1.0, 今のリストの候補のうち analog のランカーの点を持つものの点の最大)** 以上
  - InChIKey の先頭 14 文字が今のリストに無い
  - 質量の差が ±8 ppm 以内

### 発動したときの動き
- 上位 3 本のうち条件を満たす最初の 1 本を **4 位**（0 始まりの添字 3）に差し込む
- リストが 25 本あり、添字 3 以降に同じ連結（InChIKey 14 文字）の重複があれば、最後の重複を 1 本抜いてから差し込む。そのあと 25 本で切る（重複が無ければ 25 位が落ちる）
- 1 位は変えない（`assert out[0] == lst[0]`）
- このあとセル 37（ICE+GL の並べ直し）が上位 25 を並べ直す。セル 38 が差し込んだ候補の最終の順位を `acr_audit.json` に書く

### 読み
- 「床」は既存の候補の点の最大なので、差し込む analog の点は、analog のランカーの点を持つ既存の候補の点の最大以上（`pred ≥ floor`。点を持たない既存の候補とは比べていない）。それでも位置は 1 位でなく 4 位に固定している（位置は点ではなく定数で決まる）
- 守りは `direct ≥ 0.80`（c1 型）だけ。**c2 型（正解はプールにあるが参照スペクトルが無い）は守られない**。c2 の照会で発動すると、正解が上位 25 に居る場合は、差し込んだ analog は正解ではない（リストにある key は除かれる）ので、正解が 4 位以下なら 1 つ下がる・25 位なら落ちる。正解が上位 25 の外（プールの中）に居る場合は、差し込む analog が正解になる余地が理屈の上で残る（得の側。§5 の上限では数えない）
- これはスキルの落とし穴（`casmi26-candidate-generation.md`: 編集で作った異性体を同じリストに入れると class 2 の top1 が 0.80 → 0.36、「入れる前に必ず `--keep-truth` で副作用を測る」）と、L13（型ごとに正解の出どころが一定）と同じ形の害。ACR のノートには c1・c2 型の副作用の測りが無い
- commit の走りでは 58/400 分子で差し込み、58 本すべてが最終 2 位。つまり実際の効きは「4 位」ではなく、下流の並べ直しの後で 2 位だった（見える test での 1 回の走り。隠れテストでも同じかは未確認）

## 3. MSFlow・MS2Query・MassSpecGym の要点と、この競技への意味
- **MSFlow**: 「de novo で急に大きく伸びた」報告が、著者自身により漏れの可能性で取り下げられた例。この競技の c3 も「正解がプールに無い」型で、生成で届く割合はわずか（#369: c3 で正解が候補に入る割合 12.4%）。生成の数の大きな伸びは、近い構造（Tanimoto > 0.85、同じ骨格）が学習側に残っていないかを先に疑う。自前の規則（照会 fold・identity-disjoint・#369 の「漏れの照会」〈近傍 100 件に正解と同じ key がある照会を c3 の分母から除く〉）はこれに沿っている。採らない（取り下げ・新しい生成模型の学習は範囲外）
- **MS2Query**: analog の検索を「完全一致の set」と「analog の set（完全一致をライブラリから除く）」に分けて評価する。この競技の c1（参照あり）と c3（プールに無い）を分けて読むのと同じ考え。analog の良さを「当たり外れ」でなく平均 Tanimoto でも測る（#369 の「近い構造」= 同じ Murcko 骨格かつ Tanimoto ≥ 0.85 の定義と近い）。MS2Query 自体は analog を**ライブラリの中から**選ぶ道具で、ライブラリに無い構造を作らない（CH2・ACR の「編集で作る」とは違う段）。使うかどうかは決めていない（ライセンス・模型の重みの条件は読んでいない）
- **MassSpecGym**: 2D InChIKey だけで分けると修飾違いの近い分子が漏れる。ACR の analog ランカー（セル 32、「held-out の library 分子で学習」）が、どの単位で held-out にしたかはコードからは分からない（未確認）。自前の CH2 は学習の無い規則（`ch2_edit.py`）で、親は照会の構造を隠した後の近傍なので、この形の漏れは無い（#369 事前登録 3f）

## 4. CH2（#369）の読み方 — ACR との違い
- CH2 は新しい候補を**ランカー（160 列、照会 fold CV で学習）の候補として足す**。位置は定数でなくランカーの点で決まる。ACR は**固定の 4 位**に差し込む
- CH2 は候補源の印の列を足さない。ただし derivation の dg_* の列は combo_gen = None のため実質的に新しい候補の印として働くと、事前登録自身が開示している（7372638901 §3b）。ACR は印も点も使わず位置で決める
- CH2 の事前登録は c1・c2 の害を採否の条件に入れている（3 組すべてで rr の差の 95% 区間の下限 ≥ −0.02、v3 の C1・C2）。ACR は c1 の守り（`direct ≥ 0.80`）だけ
- 両方とも c1・c2 で上がる仕組みは無い（足す候補は正解でない）。差は「害を学習が抑えられるか（CH2）」か「害の上限が位置で決まるか（ACR）」
- 固定の位置は c3 の得の上限も決める: 4 位に入った正解の rr は 0.25（最終 2 位なら 0.5）。参考の掛け算（**#369 の 3e に記録済みの数だけを使う。ACR の候補の数ではない**）: CH2 で届いた照会 112 / 3,527 が全部 1 位なら +0.0318、全部 4 位なら 112 × 0.25 / 3,527 = +0.0079、全部 2 位なら +0.0159。いずれも c3 の MDE（0.0168〜0.0184）以下で、「固定の 4 位」では c3 の下限 > 0 は CH2 の到達の量ではほぼ出ない
- この文書は CH2 の規則・定数・進む条件を何も変えない

## 5. 測る案（1 つ。この回は計算しない）

**問い**: 「1 本の正解でない候補を固定の位置に差し込むと、正解がその位置以下にあった c1・c2 の照会の rr が、いくつ下がるか」の**上限**を、手元の照会 fold CV の対照で、正解のラベルを使って数える。記録だけ。

- 入力（読むだけ、ファイル単位で実在を確かめた）: `outputs/local_eval/s3ownsc_judge/control/per_query.csv`（sha256 `fc74b399…7847eb4277`、#369 3e と同じファイル。列 `ug, sid, fold, regime, qlib, cv_fold, has_truth, n_cand, rr, truth_lib_max`、regime の行数 c1 2,251・c2 4,691・c3 3,527）
- 差し込む位置 s（**ACR の出典の値だけを使い、ほかの位置を試さない**）:
  - 主: s = 4（`ACR_SLOT`）
  - 記録: s = 2（ACR の commit の走りで 58 本すべてが最終的に居た位置。出典の監査の値）
- 規則（照会ごと、regime ∈ {c1, c2}）
  - rr > 0 の照会: r = round(1/rr)（|1/rr − r| < 1e-6 かつ 1 ≤ r ≤ 25 を assert）
  - r < s → 変わらない。s ≤ r ≤ 24 → rr′ = 1/(r+1)。r = 25 → rr′ = 0
  - rr = 0（上位 25 に無い）→ 変わらない
  - Δ = rr′ − rr（≤ 0）
- 上限にするための仮定（すべて「害を大きく見る」側）
  - c1・c2 のすべての照会で発動するとする（ACR の `direct ≥ 0.80` の守りは per_query に `direct` が無いので再現しない。`truth_lib_max` は正解の参照との一致で、照会の direct とは違うので代わりに使わない）
  - 差し込む候補は正解でないとする（c1・c2 では正解の key はリストかプールにあり、リストにある key は除かれる。上位 25 の外の正解が差し込みで入る得は数えない）
  - 重複の 1 本抜きは無視する（抜けるのが正解より上なら正解は下がらないので、無視すると害は大きく出る）
- 出力（regime ごと、s ごと）: 照会の数、影響を受ける照会の数（s ≤ r ≤ 25）と割合、25 位から落ちる照会の数、Δ の照会平均、構造 sid ごとに平均してからの平均（#369 3e の MDE と同じ集計）。並べて書くもの: #369 3e の MDE（c1 0.0187・c2 0.0127）
- 使い方: 記録だけ。CH2 の採否・ACR の採否・位置の選び直しには使わない。#369 の規則（7372638901）とハイパラに触れない。結果を見て s を足さない
- 実行の形（次の回以降、計画で確定してから）: `workspace/casmi_daily/pollers/c3_analog_rescue/slot_harm.py`（リポジトリの外）＋合成の per_query での単体テスト（r = 3, 4, 24, 25, rr = 0 の各場合）。CPU 1 本、秒単位、peak 100 MB 未満の見込み（未測定）。出力 `slot_harm.json` に入力の sha256 を入れ、#385 にコメント

## 6. 限界
- 上限は「全照会で発動」の仮定に強く依る。実際の ACR は commit の走りで 58/400 分子でしか差し込んでいない（見える test。照会 fold CV の照会とは集合が違う）
- per_query は TC の照会 fold CV の対照（自前のランカー）で、0.521 系統の並びではない。系統の並びの r の分布は違う
- 下流の並べ直し（セル 37）が差し込んだ候補をどこへ動かすかは、上の 2 つの s でしか表していない
