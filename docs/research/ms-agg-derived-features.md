# MS-AGG の 16 個の「導いた特徴」と、版 1 の段 3 の 160 列・群 N1 の対応 — 組の近傍を c3 の並びの特徴に足す案

Issue #399（2026-12-05 夕 計画 項目 4、F2・C3）。Refs #392 #387 #356 #369。

**この文書では何も数えていない・学習していない。** 特徴の値、MRR、正解のラベルは 1 つも新しく作っていない。下の論文の数字は著者のもの、こちらの数字は既存の記録から写したもので、写した元を書く。§3 の定義・定数・採否の規則は値を見る前にここで固定する。

印: **【開いて読んだ】** = この回に本文・コードを自分で取得して読んだ。**【既存の文書の記録】** = 今回は開き直さず、リポジトリの文書から写した。**【未確認】** = 読んでいない・確かめていない。

## 1. 出典と 16 特徴の定義

### 1.1 出典
- 論文: Yinkai Wang, Yan Zhou Chen, Soha Hassoun. "MS-AGG: Learning to Aggregate Tandem Mass Spectrometry Annotation Scores and Features for Improved Molecular Retrieval". arXiv:2611.40614v1, 2026-11-30. https://arxiv.org/abs/2611.40614 、doi:10.48550/arXiv.2611.40614
  - **【開いて読んだ】** HTML 版 https://arxiv.org/html/2611.40614v1 を `curl -sL -A Mozilla` で取得（412,189 B、2026-12-05 18:4x JST）。この回に読んだのは Table 1 と §Feature Construction（Predicted molecular fingerprints／Query-centered molecular neighborhoods／Candidate-centered spectral neighborhoods／Joint spectrum–structure neighborhoods の 4 段落）。ほかの節（Table 2〜5、補足）は `stage3-candidate-relative-features.md` §1（#356、2026-12-02 に全文を読んだ記録）による **【既存の文書の記録】**
  - ライセンス: 論文 CC BY 4.0（`stage3-candidate-relative-features.md` §0 の記録）
- コード: https://github.com/HassounLab/MS-AGG 、commit `8f0579181b715edad486beb452e7ffbbcbb85752`（2026-11-28）を `git clone --depth 1` で取得 **【開いて読んだ】**
  - `LICENSE` の 1 行目「MIT License」（この回に確かめた）
  - 読んだファイル: `src/msagg/features/neighborhoods.py`（214 行、全部）、`src/msagg/features/build.py`（200 行、全部）、`configs/features/derived.json`、`docs/DATA_FORMAT.md` の Feature names の節、`src/msagg/features/encode.py` 95〜110 行、`reproduction/data/export_reference_library.py` 40〜140 行
  - 読んでいない: `fingerprint_models.py`・`dreams_encoder.py`（予測ヘッドと埋め込みの中身）、学習（`reproduction/training/`）、評価のコード **【未確認】**
- 使い方: コードは**取り込まない**。定義の考え方と定数（20・上位 3）だけを使う。MIT なので取り込む場合も条件は著作権表示の保持だけ

### 1.2 前提の部品（コードで確かめた）
- 16 個の名前と順: `neighborhoods.py:9-26` の `FEATURES`（`configs/features/derived.json` と同じ並び）
- 候補の指紋: `neighborhoods.py:48-66` — Morgan r=3 8,192 bit（`r3`）、Morgan r=2 2,048 bit（`r2`）、Avalon 4,096 bit（`av`）、Atom-Pair 2,048 bit（`ap`）、Morgan r=2 4,096 bit（`r24`）
- `half_tanimoto`（`neighborhoods.py:77-82`）: 0/1 のベクトルの Tanimoto（float16 の行列積、和集合 ≤ 0.5 なら 0）
- 問い合わせの埋め込み: DreaMS の token の平均を L2 正規化（`encode.py:104`）。参照側の埋め込み（`train_embeddings`・`msn_embeddings`・`pool_embeddings`）が正規化されているかは**【未確認】**（コードは内積 `q @ msn.T`・`train_spec @ q` を「cos」として使う。論文は cosine と書く）
- 問い合わせ中心の 3 つの近傍（`query_neighbors`、`neighborhoods.py:85-123`）
  - molecular: 予測した r3 指紋と参照の分子の r3 の cosine の上位 100（`:89-95`）
  - spectral: 埋め込みの内積で MSnLib の参照スペクトルの上位 500 → その先頭 100 本の分子の r3（`:97-99`。同じ分子のスペクトルが重なりうる）
  - pool: 埋め込みの cosine で参照スペクトルの上位 400 を取り、分子で重複を除いた先頭 100 分子とその cosine（`:101-117`。100 に満たなければ最後の分子を繰り返す `:115-117`）
- 漏れの扱い（`export_reference_library.py`）: MassSpecGym では、照会の fold（val/test）の分子（canonical）を `excluded` に集め（`:46-57`）、MSnLib の参照（`:118`）から除く。候補中心の近傍に使う `train_embeddings`・`train_r24` は benchmark の train fold そのもの（`:62-64`, `:91-92`）で、照会の分子とは benchmark の分け方で別（除く処理は無い）。論文本文も「target molecule was not available from the reference library for retrieval」と書く

### 1.3 16 特徴の定義（コードの行。論文の文と違う所は書く）
族 1 — 予測した指紋（4 個）
- `s_r3` **【開いて読んだ】** `neighborhoods.py:138-144`: 候補の r3（0/1）と予測した r3（確率）の Σmin / Σmax（連続の Tanimoto）
- `s_r2` **【開いて読んだ】** 同じ式、r2
- `s_av` **【開いて読んだ】** 同じ式、Avalon
- `s_ap` **【開いて読んだ】** 同じ式、Atom-Pair

族 2 — 問い合わせ中心の分子の近傍（6 個）
- `pn_msn` **【開いて読んだ】** `:147`: 候補の r3 と molecular 近傍 100 分子の Tanimoto の最大
- `pn_msn_spec` **【開いて読んだ】** `:148`: 候補の r3 と spectral 近傍 100 本の分子の Tanimoto の最大
- `nn_max_K10` **【開いて読んだ】** `:150-160`: 候補の r3 と pool 近傍（埋め込みの近い順の 100 分子）の先頭 10 分子の Tanimoto の最大（整数の積で計算 `:149-158`）
- `nn_max_K30` **【開いて読んだ】** 同じ、先頭 30
- `nn_max_K100` **【開いて読んだ】** 同じ、100 全部
- `nn_mean_K100` **【開いて読んだ】** `:161`: 100 分子との Tanimoto の平均（重みなし）

族 3 — 候補中心のスペクトルの近傍（2 個）
- `s_anchor_max` **【開いて読んだ】** `:186-192`: 候補の r24 と train の**スペクトルの行ごとの**分子の r24 の `half_tanimoto` の上位 20 行（同じ分子の複数のスペクトルが入りうる）について、問い合わせとの埋め込みの内積 a_i の最大
- `s_anchor_posw` **【開いて読んだ】** `:193-196`: 同じ 20 行で Σ w_i·max(a_i, 0) / max(Σ w_i, 1e-8)（w_i は上の Tanimoto。論文の「重みが全部 0 なら 0」と同じ結果）

族 4 — スペクトルと構造の組の近傍（4 個）
- `joint_spec_max` **【開いて読んだ】** `:205-211`: pool 近傍の 100 分子について「候補との r3 の `half_tanimoto` × 問い合わせとの cosine」の最大（論文の「nn_max_K100 に使う 100 の近傍」と一致）
- `joint_mol_max` **【開いて読んだ】** `:162-170` と `:197-199`: train の**一意な分子**ごとに、その分子の参照スペクトルの問い合わせとの内積の最大 `mol_cos`（`scatter_reduce` の amax。コードには参照の無い分子を 0 にする分岐〈`:168-170`〉があるが、一意な分子は train のスペクトルの行から作る〈`export_reference_library.py:96-105`〉ので、実際には通らない）を作る。候補の r24 と一意な分子の `half_tanimoto` の上位 20 分子について joint_m = w_m · mol_cos_m、その最大
- `joint_mol_wmean` **【開いて読んだ】** `:200-201`: Σ w_m·joint_m / max(Σ w_m, 1e-8)（Tanimoto を重みにした joint の平均。joint の中にも w が入っているので、w の 2 乗の重み）
- `joint_mol_top3` **【開いて読んだ】** `:202-204`: joint の上位 3 の平均

- 候補自身が train の分子なら、族 3・4 の近傍に自分自身（Tanimoto 1）が入る（コードに除く処理は無い。`:189`・`:197`）
- 著者の ablation は「注釈の点だけ／導いた 16 個だけ／全部」まで（分子式の pool、Hit@1: 37.93 → 全部 46.98、+9.05 [+6.23, +12.81]）。**族ごとの寄与は論文に無い** **【既存の文書の記録】**（`stage3-candidate-relative-features.md` §1.3）

## 2. 自前の列との対応（版 1 の段 3 の 160 列・群 N1）

### 2.1 比べた自前のコード
- 版 1 の段 3 の列: `docs/research/v4b/ranker_v4b.json`（sha256 `73982527…ea9ef`、`features` 160 列、`n_groups` 11,086、`n_rows` 1,204,705）。版 1 のランカーの入力もこの 160 列（`edit-site-shifted-peaks.md` 65 行）
- 160 列のうちエンジンの 94 列を作る場所: 段 1 の sim が読む v1 の engine（`data/s1local/v4b/code/casmi/engine.py`、sha256 `d914bf9d…`、gitignore の写し。`data/s1local/tc/v1fe_code_casmi/engine.py` と同じバイト）の `Engine.run`（236 行〜）の X への代入。列の並びは `FEATURES`（66-79 行）
- 残りの 66 列（段 2 の 5 族）を作る場所: TC の `fe_v4/build_feats.py`（写し `data/s1local/tc/fe_v4/build_feats.py`、sha256 `2a8cc677…`、102 行）。族ごとに `fams/<name>.py` の `compute(v)` を呼び（18-19 行・27 行）、`feats/<fam>/<ctx>.npz` に名前の昇順で書く（41-45 行・56 行）。非有限の値があると止まる（47-49 行）
  - 類縁体の近傍: `analogs()`（127-171 行）。問い合わせのスペクトル（極性ごとに merge）を、代表スペクトル（構造 × 極性 × ライブラリで 1 本、`_reps` 114-124 行）のうち target ± `analog_win` = 200 Da（`library.py:23`）にあるものと、質量のずれを許す照合 `spmod.search_shift`（160-162 行）で比べ、構造ごとの最大で上位 `n_analog` = 100 構造（36 行・170 行）
  - 指紋: 10,226 bit の選んだビット（`P.nbits`）
- 段 2 の族の 66 列: `data/s1local/v4b/code/fe_v4/fams/*.py`。この回に読んだのは `analog_struct.py`（sha256 `2311219a…`）の docstring（1-45 行）と `st_ap` の代入（536 行）だけ。ほかの族は列名からの読みで **【未確認】**
- 群 N1: `scripts/features/neighbour_ref.py`（sha256 `94a836d7…`、#261）。**版 1 の 160 列には入っていない**（#356 の族 `nbrref` の案のまま。`ranker_v4b.json` の `features` に `nbr_` の列 0、`git grep nbrref` はこの文書を除くと #356 の文書だけ）

### 2.2 16 特徴ごとの対応
数え: **同じ形 2・近い 6・無い 8**（160 列について）。N1 を入れると「無い」の 2（族 3）が「近い」になる。

族 1
- `s_r3` → **近い**: `fp_tan`（engine.py 372-374 行: 候補の指紋と予測確率を 0.5 で 2 値にしたものの Tanimoto）、`fp_cos`（371 行）、`fz`（364-366 行・377 行、f·z）。違い: こちらは 1 種類の 10,226 bit で、MS-AGG の連続の Σmin/Σmax ではない
- `s_r2` → **近い**: 同上（こちらに指紋の種類の区別は無い。別のモデルの見方 `model_views__fzD_*`・`fzABD_*` は同じビットの別モデルで、別の指紋ではない）
- `s_av` → **無い**（Avalon の予測ヘッドが無い。作るには新しい学習が要る）
- `s_ap` → **無い**（同上、Atom-Pair）

族 2
- `pn_msn` → **無い**（予測した指紋で参照を引く近傍が無い）
- `pn_msn_spec` → **近い**: `best_tan`（318 行、類縁体 100 構造との Tanimoto の最大）。違い: MS-AGG は MSnLib の 100 本（分子の重なりあり、質量の窓なし）、こちらは ±200 Da の一意な 100 構造
- `nn_max_K10` → **近い**: こちらは K = 1（`top_tan`、318 行）と K = 100（`best_tan`）だけで、K = 10 の切り方は無い
- `nn_max_K30` → **近い**: 同上
- `nn_max_K100` → **同じ形**: `best_tan`（318 行）。近傍の引き方（DreaMS の cosine か、質量のずれを許す照合か）と指紋は違う
- `nn_mean_K100` → **近い**: `mean_tan`（319 行、sim⁴ の重みの平均）。重みなしの平均は無い。`ap_sum`（320 行）も重みつきの和

族 3
- `s_anchor_max` → 160 列には**無い**。`lib_max`（286-287 行）は候補**自身**の参照（`sid2c`、264 行）だけで、参照の無い候補（生成の候補・参照の無いプールの候補）は 0。N1 の `nbr_ms_mean`（`neighbour_ref.py` 6-8 行・137-155 行）が**近い**（近傍 10 構造、構造ごとの平均の平均、エントロピー類似度、重みなし。最大ではない）
- `s_anchor_posw` → 160 列には**無い**。N1 の `nbr_ms_mean` が近い（重みなし）。重みつきの形は無い

族 4
- `joint_spec_max` → **同じ形**: `a1` = max(tan × asim)（317 行、類縁体 100 構造）。`ap`（317 行）は sim⁴ の重み。`analog_struct__st_ap`（`analog_struct.py` 536 行、max_j w4·R_ij、R は骨格・環などの構造の関係、近傍は上位 15）は同じ組の形を別の構造の近さで作ったもの。**計画の本文は joint_spec_max を「無いもの」の例に挙げていたが、コードを比べると版 1 に同じ形（a1）がある**（#356 の文書 §3 も同じ読み）
- `joint_mol_max` → **無い**。近いのは生成の候補だけの `gen_parent_sim`・`gen_parent_tan`（458-459 行。親 = 生成の元の類縁体 1 つについて、その照合の sim と候補との Tanimoto〈202 行〉。積も最大も無い）。N1 は `nbr_ms_mean` と `nbr_tani_mean` を別々に持つだけ（積・最大は無い。N1 は版 1 に無い）
- `joint_mol_wmean` → **無い**（同上）
- `joint_mol_top3` → **無い**（同上）

### 2.3 読み（推論）
- 版 1 の近傍の列は、ほぼすべて**問い合わせ中心**（問い合わせのスペクトルで引いた 100 構造と候補の構造の近さ）。**候補中心**の列（候補の構造の近くの参照のスペクトルが問い合わせに似ているか）は 160 列に 1 つも無い（族 3・4 の `joint_mol_*` と `s_anchor_*`）
- 候補中心の列は、候補自身の参照が無くても値が付く。版 1 では参照の無い候補どうしは `lib_*` が全部 0 で、照合で分ける列が無い（#356 §4.1 と同じ読み）。c2（プールにあり参照なし）・c3（生成の候補で届く）がこの場合にあたる
- ただし問い合わせ中心の 100 構造の外にある近い構造は、版 1 では見えない（±200 Da の窓、上位 100）。候補中心の近傍は窓を使わずに候補から引くので、その分だけ別の情報になる

## 3. 足す案: 族 `jointmol`（候補中心の 5 列）を c3 の並び（CH2 の候補を含む）の特徴に

### 3.1 定義（いま固定。値を見て変えない）
- 足す列（5 列、名前は MS-AGG のまま）: `joint_mol_max`・`joint_mol_top3`・`joint_mol_wmean`・`s_anchor_max`・`s_anchor_posw`。`joint_spec_max` は足さない（§2.2 のとおり `a1` がある）。族 1 の `s_av`・`s_ap` と族 2 の `pn_msn` は学習（新しい予測ヘッド）が要るので入れない
- 近傍: 候補の 10,226 bit の指紋（プールの候補は `pool_fp`、生成の候補・CH2 の候補は `raw_fingerprint(smiles)[fp_bits]` = engine.py 198-201 行と同じ）と、**隠す規則（§3.2）の後に参照が 1 本以上残る** train の構造（正準の鍵の単位）の Tanimoto の上位 **k = 20**（MS-AGG の `topk(20)`、`neighborhoods.py:189`・`:197`）。同点は構造の番号の小さい順（`neighbour_ref.py` の `topk_neighbours` 62-112 行と同じ厳密な選び方を、k だけ 20 にして使う）。候補自身も近傍に入りうる（MS-AGG のコードと同じ）
- 構造 m の照合の点 sim_m: m の残った代表スペクトル（engine の `_reps` と同じ、構造 × 極性 × ライブラリで 1 本）のうち問い合わせと同じ極性のものについて、問い合わせ（極性ごとに merge、`analog_query = 'merged'`）との `spmod.search_shift`（shift = target − m の質量、engine.py 160-162 行と同じ引数）の最大。同じ極性の代表が無ければ sim_m = 0
  - MS-AGG は埋め込みの cosine で質量に依らない。こちらは段 1 の類縁体の照合と同じ関数を使う（近傍の構造は問い合わせと質量が違うので、ずれを許す照合にする）。**これは MS-AGG からの変更**として記録する
  - 族 3 の単位: MS-AGG の `s_anchor_*` はスペクトルの行ごとの上位 20（同じ分子の複数の行を含む）だが、ここでは `joint_mol_*` と同じ**構造ごとの上位 20** に揃える（これも変更として記録）
- 式（w_m = Tanimoto、j_m = w_m · sim_m）
  - `joint_mol_max` = max_m j_m
  - `joint_mol_top3` = j_m の上位 3 の平均（近傍が 3 未満ならある分の平均）
  - `joint_mol_wmean` = Σ w_m·j_m / Σ w_m（Σ w_m = 0 なら 0）
  - `s_anchor_max` = max_m sim_m
  - `s_anchor_posw` = Σ w_m·max(sim_m, 0) / Σ w_m（Σ w_m = 0 なら 0）
- 近傍 0 件、または問い合わせのスペクトルが無い照会の候補は 5 列とも NaN（LightGBM の欠損として扱う）。`build_feats.py` は非有限で止まる（47-49 行）ので、#349・#352 の `ownsc` と同じく族の形式 `feats/jointmol/<ctx>.npz`（`ug`・`n`・`F`・`names` 昇順）に直接書く（`edit-site-shifted-peaks.md` 93 行と同じ扱い）
- 群の中の相対の列（gap・rank・z）は足さない（列を増やすほど選択の余地が増えるため。5 列だけ）
- #356 の族 `nbrref`（#356 §4.2 の案の 5 列 = N1 の `nbr_ms_mean`・`nbr_tani_mean` ＋ `nbr_ms_mean` の群の中の相対 3 列。`neighbour_ref.py` 自体が出すのは `nbr_ms_mean`・`nbr_tani_mean`・`nbr_n` の 3 列）との関係: どちらも候補中心の近傍で、まだどちらも測っていない。**どちらを先に測るかは、値を見る前に計画（②）が決める**。両方を測った場合も、互いを比べて良い方を選ぶことはしない（それぞれを同じ対照に対して §3.3 の規則で判定し、両方を入れるのは別の事前登録）

### 3.2 漏れの点検（照会 fold CV、いま固定）
- 隠す参照は段 1 がその照会で隠した参照と**同じか、より厳しく**する（`fe_v4/simulate_v1ctx.py` sha256 `11948e11…` の `Ctx.args`、106-113 行）
  - c1: 正解の構造の、照会のライブラリ（`qlib`）の行だけを隠す
  - c2・c3: 正解の構造の行をすべて隠す
  - 加えて、正解と正準の鍵が同じ別名の構造の行も同じ条件で隠す（#393 §3.1「正解と別名を全部の指標で外す」、`neighbour_ref.py` の raw と正準の両方で隠すやり方と同じ）
- 実装で入れる assert（#393 §3.1 の `excluded_keys` の assert と同じ形。1 つでも落ちたら数えない）
  1. 数える前に: c2・c3 の照会の正解の鍵（raw と canonical の両方）が、その照会の隠す鍵の集合にすべてあること
  2. 照会ごとに: 近傍の構造の点 sim_m に使った代表スペクトルの行が、隠す行に 1 つも無いこと（c1 は `qlib` の行、c2・c3 は全部）。隠す行の集合が `Ctx.args` の `exclude` の行を含むこと
  3. 特徴の関数の引数に正解のラベル（truth_key・truth_pid など）が無いことを `inspect.signature` で確かめ、隠す行の集合を固定したまま正解のラベルだけを変えても 5 列のバイトが同じになる単体テスト
  4. 候補自身が正解のとき（c3 で生成が正解に届いた場合など）、その候補の近傍に正解の構造が入らないこと（c2・c3 では正解の行は全部隠すので、参照の残らない構造は近傍の候補にならない — `neighbour_ref.py` 151-153 行の「参照の残らない構造が近傍に入ったら止める」を引き継ぐ）
- v3（C1・C2）: #369 の 3c' と同じ隠し方（v3_c1 は hide_rule の enveda の timsTOF の参照だけ、v3_c2 は正解と同じ鍵の参照を全部）
- 学習するモデルは無い（Tanimoto と既存の照合関数だけ）ので、モデルの漏れは段 3 のランカー（照会 fold の外で学習・内で評価）だけ
- 提出（隠れテスト）: 隠さない（train の参照をすべて使う）

### 3.3 測り方（いま固定）
- 変える 1 点: 段 3 の入力に族 `jointmol` の 5 列を足す（160 → 165 列）。段 1・段 2 の rows と族、`ranker_v4b.json` の `params`・rounds 500・seeds 0〜3 は変えない（ハイパラは既定のまま）。`scripts/train/ranker_query_fold_cv.py`（#333）で、`--allow-non-v4b-features`（357 行）を付けて 165 列で回す
- 対照: 測る時点で採用が決まっている段 3 の構成（版 1。#387 の CH2 の行が段 3 の rows に入っていればそれを含む — c3 の並びに CH2 の候補を含めるため）。どちらだったかを report に書く。同じ rows・同じ fold で対照と変種の両方を回す
- 指標: 照会 fold CV の c1・c2・c3 を型ごとに、変種 − 対照の MRR の差（rr の差、分子単位の paired bootstrap、2,000 回、seed 0）の 95% 区間
- 採否の規則: **型すべて（c1・c2・c3）で下限 ≥ −0.02、かつ 1 つ以上で下限 > 0、かつ下の C1 と C2 を満たすときだけ採用**。それ以外はすべて不採。測り直し・別の set・「保留」の出口は作らない。C1・C2 が計算できなかった場合も不採（#369 3c の採用の式〈C1 と C2 の両方必須〉と同じ形）
- C1/C2 相当の害の点検（#369 3c・3c'、#387 (d) と同じ）: 腕ごとに、CV の全行から正解の canonical key が v3_c1・v3_c2 の正解と同じ照会を除いた行で 1 回だけ学習し、v3 の 2 set を点数づけする
  - **C1** = v3_c1 で変種 − 対照の rr の差の 95% 区間（分子単位、2,000 回、seed 0）の下限 ≥ −0.02
  - **C2** = v3_c2 で正解が上位 25 に入る分子の数が変種 ≥ 対照（あわせて順位の変わった分子を記録）
  - A′ の FPNet などの模型が v3 の正解を学習で見ているので、C1・C2 は #369 の 3c' のとおり「同じ模型を使う 2 腕の間の害の点検」としてだけ読み、その旨を結果に書く（線は変えない。C1・C2 は害が無いことの確かめで、伸びの根拠にはしない）
- 検出力（既存の記録、#369 3e）: MDE は c1 0.0187、c2 0.0127、c3 0.0168〜0.0184。c3 は正解に候補が届く照会が少ない（#369 3e: 届いた照会 112 / 3,449、L40: c3 で候補に入らない割合 0.876）ので、並びの特徴だけでは c3 の下限 > 0 は出にくい。伸びが出るとすれば c2（参照の無いプールの候補どうしを分ける）と読むが、これは推論で、規則は変えない
- 期待の大きさ: 根拠が無い。MS-AGG の +9.05 は 16 個全体（族ごとは不明）、データも違う（MassSpecGym・DreaMS）。自前の近い記録は N1（別のパイプライン、旧 dev ランカー、exp010 − exp003、型 c +0.0416 [+0.0254, +0.0578]、#356 §4.1 の写し）だけ

### 3.4 費用（見込み。実装のレビューで見直す）
- 特徴の計算（照会 fold CV の rows、1,204,705 行は v4b の記録。CH2 の行で増える）
  - Tanimoto の上位 20: N1 の実測（候補 21,463 × 構造 274,186 で 115.5 s、`neighbour-reference-features.md` 73 行）から、行ごとに計算すると 1.2M 行で約 6,500 s（約 1.8 h）。鍵で重複を除き、上位 (20 + 隠す数) を 1 回だけ取って照会ごとに隠す行を落とすと減る（未測定）
  - 照合 sim_m: 近傍 20 構造 × 代表スペクトルの `search_shift`。N1 の参照の流し読み 29.7 s / 21,463 候補（近傍 10）から、近傍 20 で約 2 倍、1.2M 行で約 1 h 前後（`search_shift` は N1 のエントロピー類似度と関数が違うので**未測定**）
  - 合計 2〜3.5 h、CPU 1 本、peak 約 4 GB（N1 の 3.5 GB から）。memguard 15%
- 段 3 の照会 fold CV 2 腕: #369 3d の見込み（1 fold 119 s × 5 × 2）で約 20 分
- v3 の 2 腕（段 1・段 2・学習 2 回・推論）: 30〜60 分（#369 3d と同じく未確認）
- GPU 0、Kaggle 0、インストール 0。提出に入れる場合は、隠れテストの候補数 × 274,186 構造の行列積が Kaggle の時間内に入るかを別に測る（**未測定**）
- 実装は次のカード（事前登録 → レビュー → 実装 → レビュー → 計算）。この回は数えない・学習しない

## 4. 限界
- MS-AGG の数字は MassSpecGym・Spectraverse（DreaMS の埋め込み）でのもので、この競技に移せない（著者自身が特徴の効きはデータに依ると書く、S4.4、**【既存の文書の記録】**）
- 段 2 の族のうち `analog_struct` 以外のコードは読んでいない。「無い」と書いた族 3・4 の列が段 2 の族の中に別名で入っている可能性は、列名と docstring から低いと読むが、**【未確認】**
- 参照側の埋め込みの正規化（§1.2）は未確認。§3 の定義は埋め込みを使わないので、この案には影響しない
