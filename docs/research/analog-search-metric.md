# 調査: c3 の類縁体の近傍の検索の指標（親を近傍 100 件の外からも探す。#392）

Issue #392（親 #3）。計画 `plan_2026-12-05_dawn.md` 項目 3（F2、定常の調査 1 件）、カード t_b23f5b6d。関連: #369（c3 の取りこぼしの分解、PR #370）、#380（np の式の差、§5 の推奨 1・§6 の測り方）、#367（c3 の候補生成の文献、`c3-candidate-generation-sources.md`）、#388（SIMBA、止めたまま、PR #389）。

**この文書では何も数えていない。** 確かめる半分（`sha256(str(sid))` が奇数の c3 照会）は見ていない。選ぶ半分も、この回は数えていない。学習・推論・インストール・Kaggle への push・提出はいずれも 0。下の数字は、出典の著者の数字か、既に Issue・文書に記録された数（出どころを添える）である。

## 0. 問い
- #369（PR #370）: c3 全体 3,527 照会のうち 69.5%（2,452）は、近傍 100 件（`an_sid`）に「近い構造」（正解と同じ Murcko 骨格かつ Tanimoto ≥ 0.85）が無い
- #380 §4.2・§5 の 1: np の選ぶ半分 82 照会のうち、届いていない 49 照会の 34（D 12、E2 で近傍にも無い 22）は近傍 100 件に近い構造が無い。編集を足しても届かない
- そこで、近傍を選ぶ**指標**を替えたり足したりすると、近い構造が近傍 100 件に入る照会が増えるか。その前に、そもそもライブラリに近い構造があるか（天井）を測る案にする

## 1. 今の近傍の検索の場所（TC の v1 エンジン）

読んだ写しは #367 §1 と同じ `~/.hermes/profiles/massspec/workspace/casmi_daily/pollers/s1local/a/work/analysis/` の下（ローカル MPS の段 1 で ctx を作ったもの。Kaggle の dataset の版とバイト一致かは確かめていない、#367 §5 と同じ）。ファイルの sha256 は先頭 8 桁。CRLF のファイルがあるので、行番号は `grep -n` で数えた。

- **ctx の書き手**: `fe_v4/simulate_v1ctx.py`（`11948e11`）が v1 の `Engine` を `EngineCfg(generate=True)` で作り（141 行）、照会ごとに `V.run(... want_record=True, **ctx.args(q))`（183 行。`--no_ctx` のときだけ 181 行の `E1.run`）を呼ぶ。`fe_v4/v1engine.py`（`90745469`）は 77 行で `hooks_v1.install(E1)` を呼び、`run`（144 行〜）が 147 行で `hooks_v1.reset(E)`、148 行で `E.run(...)`。`fe_v4/hooks_v1.py`（`d0cb1e37`）の `install`（49 行〜）の 51〜54 行が `E.analogs` を包み、戻り値を `E._last_an` に残す。`v1engine.py` の `context()`（96 行〜）が 104 行でその一覧を読み、`an_sid`・`an_sim`（114 行）と `an_shift`・`an_np`（115 行）を書く
- **近傍の関数**: `v1fe/code/casmi/engine.py`（`d914bf9d`）の `Engine.analogs`（127〜171 行）
  - 照会のスペクトルを極性ごとに 1 本へまとめる（`analog_query = 'merged'`、37 行。130〜136 行で `merge_spectra`）
  - 候補は「代表スペクトル」。代表は (構造, 極性, ライブラリ) ごとに、きれいにしたピークが最多の 1 本（`_reps`、114〜124 行）。代表を質量で並べ、target ± `analog_win` の範囲を `searchsorted` で切る（139〜140 行）
  - `analog_win` = 200 Da（`library.py`〈`21ee24de`〉の `SearchCfg`、23 行）。点の設定も同じ `SearchCfg`: `floor` 0.002（16 行）、`topk` 256 ピーク（17 行）、`ent_weight` True（19 行）、`tol` 0.01 Da（20 行）、`ppm_tol` 20 ppm（21 行）
  - 隠す: `exclude_sid`（と c1 では `exclude_lib`）の代表、`exclude` のマスクのスペクトル（144〜150 行）。c3 の模擬では `exclude = L.sid == sid`（`simulate_v1ctx.py` 111 行）で、**正解の sid だけ**を隠す。正解の別名（canonical key が同じ別の sid）は残る（#369 の「漏れ」の節: 近傍に別名がある照会 78）
  - 点: 同じ極性の代表について `spectra.search_shift`（`spectra.py`〈`e2481761`〉293 行）→ `hybrid_sim`（204 行〜）。ずれ = target − 代表の構造の質量。1 回目に照会のピークと候補のピークをそのまま合わせ、2 回目にまだ合っていない候補のピークを「ずれ」だけ動かして合わせる（照会の各ピークは 1 回だけ使う）。点はエントロピー類似度（`_weights` 58 行〜の重み: スペクトルのエントロピー S < 3 なら強度を 0.25 + 0.25·S 乗）。ずれが |shift| < 1e-4 のときは普通のエントロピー類似度
  - **件数 100 の出どころ**: `EngineCfg.n_analog = 100`（`engine.py` 36 行）。極性ごとに点の上位 `4 * n_analog` = 400 本を取り（164〜165 行）、構造ごとの最大で上位 `n_analog` = 100 構造に切る（170 行）。`SearchCfg.n_analog`（`library.py` 24 行）も 100 だが、`Engine.analogs` は `EngineCfg` の方を読む
- **親**: `Engine.generate`（`engine.py` 173 行〜）の 178 行 `parents = [a for a in analogs if a[1] >= cfg.gen_min_sim][:cfg.gen_n_analog]`（`gen_min_sim` 0.3、`gen_n_analog` 6、43〜44 行）
- 読み: **今の近傍は「スペクトルの似かた（ずれありのエントロピー類似度）だけ」で、構造の情報は使っていない**。質量の窓は ±200 Da。構造ごとの最大で並べるので、1 つの構造が多くのライブラリに代表を持っても 1 枠
- 注意: ctx の `z_s`・`z_m` は公開の A・B・D のモデルの出力で（`c3-ch2-edit-reach.md` の「カードの前提の訂正」）、これらは train 全部で学習している。**ctx の `z_m` で「予測指紋の近傍」を作ると、正解を見たモデルの指紋で探すことになり、漏れる**（§2.3 の M3 は別のモデルを使う）

## 2. 出典と可否（印: ◎ 本文を開いて読んだ／○ 要旨・要約だけ／△ 未確認）

### 2.1 この回に新しく読んだもの
既読の確認: 下の 4 本の DOI・著者・語（Flash entropy、MSEntropy の論文、Spec2Vec の論文、Moorthy、hybrid similarity search、cosine_neutral_loss）を `git grep -i` で origin/main と開いている PR のブランチ（#386・#389 ほか 19 本）の `docs/` にかけた（12/05 06:4x JST）。Spec2Vec は `ranker-input-features.md` に「MS2Query の入力 1」として名前だけあり（論文は読んでいない）、FlashEntropy は `majyles-pipeline.md` に依存パッケージとして名前だけある。どれも論文の本文は読まれていなかった。

1. ◎ **Li Y, Fiehn O. "Flash entropy search to query all mass spectral libraries in real time." *Nat Methods* 20, 1475–1478 (2023). doi:10.1038/s41592-023-02012-9、PMC11511675（著者原稿）。** PMC の HTML で Methods（Entropy similarity・MS/MS spectra search・Flash entropy algorithm・Variations・Benchmark）を読んだ。本文は著者のサイトの PDF の前半だけ（速さの比較の段落まで）。補足は読んでいない
   - 要点: 検索を 4 つに分ける。identity（前駆体の質量で絞る）、**open**（前駆体の質量で絞らない。「aglycone と配糖体のように大事な部分構造を共有する分子を見つける」ための形）、neutral loss（ピークを「前駆体 − 断片」に替えて open と同じに検索）、**hybrid**（= modified cosine の検索。照会の各ピークは断片か中性損失のどちらか一方にだけ合わせ、断片を先に合わせる）
   - 前処理: 前駆体 − 1.6 より上のピークを除く、最大の 1% 未満のピークを除く、エントロピーの重み（S < 3 なら 0.25 + 0.25·S 乗）、強度の和を 0.5 に。断片の許容 20 mDa、identity の前駆体 10 mDa
   - 速さ（著者の数）: 100 照会 × 100 万スペクトルで、open と neutral loss は MatchMS の 25,000 倍、hybrid は 1,500 倍速い。要旨は「精度の損失なし」（Extended Data Fig. 8 は速い方式と元の方式の点の最大の差の図で、値は読んでいない）
   - TC との対応（こちらの読み）: TC の `hybrid_sim` は「先にそのまま合わせ、残りをずらして合わせ、照会のピークは 1 回だけ」で、Flash の hybrid の規則と同じ形。違いは、TC が ±200 Da の窓で候補を絞ること、ピークの床が 0.2%（Flash は 1%）、許容が 0.01 Da / 20 ppm（Flash は 20 mDa）。**Flash の論文が足すのは、窓を外した open 検索を全部の代表にかけられる速さ**で、点の式そのものは TC と同じ系統
   - ライセンス: コードは Apache-2.0（論文の Code availability、`gh api repos/YuanyueLi/MSEntropy` の license も Apache-2.0）。論文は Springer Nature（PMC は著者原稿）。学習する部品は無いので fold-safe（漏れの心配はライブラリから正解とその別名を隠すことだけ）。付加イオン・装置の制限は無い（スペクトルだけ）
2. ◎ **Huber F, Ridder L, Verhoeven S, Spaaks JH, Diblen F, Rogers S, van der Hooft JJJ. "Spec2Vec: Improved mass spectral similarity scoring through learning of structural relationships." *PLoS Comput Biol* 17(2): e1008724 (2021). doi:10.1371/journal.pcbi.1008724、PMC7909622。** Europe PMC の全文 XML で Results（Unknown compound matching、Fig 4・5 の説明）と Methods（データ、Code and trained models）を読んだ。S1〜S4 Text は読んでいない
   - 要点: Word2Vec で、断片と中性損失を「一緒に出やすいもの同士が近い」ベクトルにし、スペクトルをその重みつきの和で表す。教師なしなので、構造の分からないスペクトルでも学習できる
   - 類縁体の検索の実験（Fig 5）: 200 個の InChIKey の全スペクトル（1,030 本）をデータから抜き、残りの注釈つき 76,062 本で学習したモデルで、抜いたスペクトルを Spec2Vec の点だけで全ライブラリに照合（前駆体の質量で絞らない）。**上位 10 件の中の最良の構造類似が 0.6 を超える照会はほぼ 60%**。400 Da を超える分子で良い。1,030 照会 × 76,062 本で 140 s（i7-8550U、照会あたり 0.14 s）
   - 学習の時間: 12,797 本（UniqueInchikey）で約 30 分（i7-8550U）。データは GNPS の正イオンのスペクトル（フィルタ後 95,320 本）
   - 構造類似の指紋の種類は、読んだ範囲では確かめていない（△）
   - ライセンス: 論文 CC BY 4.0（全文 XML の license）。コード iomega/spec2vec は Apache-2.0（`gh api repos/iomega/spec2vec`）。**配布の学習済みモデル（GNPS で学習）は使わない**: TC の照会 fold の正解の構造のスペクトルを含みうる。教師なしなので、CASMI の train から照会 fold の構造のスペクトルを抜いて自前で学習すれば fold-safe に作れる。正・負イオンは別のモデルにする（論文は正イオンだけ）
3. ○ **Moorthy AS, Wallace WE, Kearsley AJ, Tchekhovskoi DV, Stein SE. "Combining Fragment-Ion and Neutral-Loss Matching during Mass Spectral Library Searching: A New General Purpose Algorithm Applicable to Illicit Drug Identification." *Anal Chem* 89(24): 13261–13268 (2017). doi:10.1021/acs.analchem.7b03320、PMC5841953。** 検索の道具が返した PMC のページの抜粋（要旨・序論の冒頭・Method の冒頭）だけ。本文の全体は読んでいない
   - 要点（要旨）: Hybrid Similarity Search（HSS）は、断片と中性損失の両方の一致で点を出す。DeltaMass（照会とライブラリの化合物の質量差）だけライブラリの中性損失のピークをずらす。「1 つの不活性な構造の違い」だけの類縁体を想定し、ライブラリの範囲を最近傍の化合物に広げる。例は EI のスペクトル（フェンタニルの類縁体など）
   - TC の `hybrid_sim` の考え方の元（ずれありの一致）。**前提は「違いが 1 か所で、断片化を変えない」**で、#369・#380 の D・E2（近傍に近い構造が無い）の照会には向かない形だと読む（読み。測っていない）
   - ライセンス: NIST の著者原稿（米国政府の著作）。式だけで、コードは使わない（TC に同じ系統の式が既にある）
4. ○ **Bittremieux W, Schmid R, Huber F, van der Hooft JJJ, Wang M, Dorrestein PC. "Comparison of Cosine, Modified Cosine, and Neutral Loss Based Spectrum Alignment for Discovery of Structurally Related Molecules." *J Am Soc Mass Spectrom* 33: 1733–1744 (2022). doi:10.1021/jasms.2c00153（プレプリント bioRxiv 10.1101/2022.06.01.494370）。** 要旨だけ（PubMed と bioRxiv のページの抜粋。Europe PMC に全文は無かった）
   - 要点（要旨）: ペプチドの 955,228 組と小分子の 1,000 万組で、cosine・modified cosine・neutral loss の一致を比べ、**modified cosine がどの場合も最良**。成績は修飾の位置と種類、化合物の系統で変わる
   - 読み: 「ずれありの一致」（TC の hybrid と同じ系統）を neutral loss だけの検索に替えても良くはならない見込み。指標の候補から neutral loss だけの検索は外す
   - コード bittremieux/cosine_neutral_loss は BSD-3-Clause（`gh api`）。使わない

### 2.2 既に読んだもの（引用だけ。読み直していない）
- スペクトルのエントロピー類似度（Li 2021、*Nat Methods*、doi:10.1038/s41592-021-01331-z）: `cross-instrument-matching.md` 出典 1。TC の点と同じ式
- MS2Query（de Jonge 2023、doi:10.1038/s41467-023-37446-4）: `neighbour-reference-features.md`・`cross-instrument-matching.md` 出典 2・PR #386 の `c3-analog-rescue.md` 出典 3。流れは「MS2Deepscore で全スペクトル → 上位 2,000 → ランダムフォレストで構造の Tanimoto を予測して並べる」。MS2Deepscore と Spec2Vec の学習済みモデルを使う
- MS2DeepScore 2.0（de Jonge 2026、doi:10.1038/s41467-026-69083-y）: `cross-instrument-matching.md` 出典 3。付加イオンは効き、装置の one-hot は効かなかった
- DreaMS（Bushuiev 2025、doi:10.1038/s41587-025-02663-3）: `contrastive-alignment.md` 出典 6。コード MIT、重み CC BY 4.0（埋め込みのモデル 1,241,290,418 B）
- SIMBA（Piedrahita Giraldo 2026、bioRxiv）: PR #389 の `simba-ch2-parents.md`。**#388 は止めたまま**（3 回続けて FAIL、ユーザー判断）。この文書では使う案にしない
- V66AG の ANALOG チャネルの近傍（`analog_core.neighbours`）: `c3-candidate-generation-sources.md` §2.1。前駆体の差を「編集の 1〜2 段の質量 ± 0.012 Da」に限って modified cosine、上位 8 件

### 2.3 指標の候補と可否（上の出典からの組み立て。M0 が対照）
- **M0（対照）**: 今の `Engine.analogs`（±200 Da、ずれありのエントロピー類似度、構造ごとの最大、上位 100）。ctx の `an_sid` をそのまま使う
- **M1 open のエントロピー類似度（窓なし）**: 出典 1 の open 検索。全部の代表（同じ極性）に、ずれなしのエントロピー類似度（`casmi.spectra.search` の `kind=0`、既存の関数）をかけ、構造ごとの最大で上位 100。±200 Da の外（配糖体とアグリコンで糖が 2 つ以上違う、など）を拾う狙い。学習なし → fold-safe。インストール不要（ms_entropy は使わず既存の numba の関数で書く）
- **M2 学習した「スペクトル → 構造」の埋め込み（自前、#352 の ownsc foldq）**: `outputs/local_eval/own_scorer_qfold/models/foldq/`（`model.py` の `SpectrumCandidateModel`。照会のスペクトルを transformer で 192 次元の正規化ベクトルにし〈`encode_spectra`〉、構造は Morgan 2,048 ビット〈半径 2〉を MLP で同じ 192 次元に〈`encode_molecules`〉）。cos(照会, 構造) で、窓 ±200 Da の中のライブラリの構造を並べて上位 100
  - **fold-safe**: `fold_audit.json` で照会 fold np・nplib・syn・plusk・twin の鍵 5,598 を外し、外した分子 5,337、学習 241,647、内部検証 26,849。TC の照会 fold CV にはそのまま使える。ただし v3 の正解は学習に入っている（#352 の事前登録「v3 では測らない」）
  - 付加イオン: `features.py` の 10 種（[M+H]+・[M−H]−・[M+Na]+・[M+K]+・[M+NH4]+・[M+Cl]−・[M+FA−H]−・[M+H−H2O]+・[M+2H]2+・[M−2H]2−）は埋め込みの番号、それ以外は 0 番
  - 注: #352 で「段 3 のランカーの特徴」としては不採だった（README の #352 の節）。近傍の検索という別の使い方の証拠にはならない
- **M3 予測指紋での構造の検索（自前、同じ foldq）**: 同じモデルの `fp_head`（Morgan 2,048 ビットのロジット）の sigmoid と、ライブラリの構造の Morgan 指紋の連続 Tanimoto で、窓 ±200 Da の中を並べて上位 100。fold-safe の条件は M2 と同じ。FPNet A′（照会 fold を `--holdout` で外したもの）でも作れるが、手元に重みのファイルを見つけられなかった（`outputs/`・`data/` を `find` で探した。△）。ctx の `z_m` は使わない（§1 の注意）
- **M4 Spec2Vec（自前で学習）**: 出典 2。CASMI の train から照会 fold の構造のスペクトルを抜き、極性ごとに Word2Vec を学習。gensim のインストール（LGPL-2.1、OSI。規則の照合は使う段で）と学習が要るので、M1〜M3 の後にする
- **併合（M0 ∪ Mx）**: M0 と Mx の一覧を 1 件ずつ交互に取り、重複を飛ばして 100 件にする（定数なし。枠は M0 と同じ 100）。入れる候補源の形はこれを第一案にする（親の規則は §3.5）
- 使わないもの: 配布の学習済みのモデル（MS2Deepscore・Spec2Vec の GNPS 版・DreaMS の埋め込み・SIMBA）。どれも学習データが公開ライブラリで、TC の照会 fold の正解の構造を含みうる（漏れ）。DreaMS の埋め込み（`embedding_model.ckpt`）は MoNA の約 5,500 構造で「同じ構造の別スペクトルを正、質量差 0.05 Da 以内の別構造を負」として微調整しているので同じ扱い。自己教師ありの `ssl_model.ckpt`（GeMS のラベルの無いスペクトル）は構造のラベルを使わないが、照会の構造のスペクトルを含みうる点は残る（どちらも `contrastive-alignment.md` 30・40〜42 行の記録による。この回は確かめ直していない）。neutral loss だけの検索（出典 4 で modified cosine に劣る）

## 3. 測り方（記録だけの到達の数と、判定の形。この回は数えない）

### 3.1 定義（#369・#380 と同じものを使う）
- 照会: TC の照会 fold の c3 照会 3,527（`outputs/local_eval/c3reach/c3_decompose_per_query.csv`、s1full k0・k1 の 4 シャード）。半分の分け方は #380 §3 と同じ（`sha256(str(sid))` の偶数が選ぶ半分 1,766、奇数が確かめる半分 1,761）
- 近い構造: 正解と同じ Murcko 骨格（RDKit `GetScaffoldForMol` の canonical SMILES、環の無い分子は ""）かつ Tanimoto ≥ 0.85（`train_fp_sel` 先頭 10,226 ビット）。#369 の `c3_decompose.py`（sha256 `6c5902e9…`）の関数を import して使い、書き直さない
- **正解と別名を全部の指標で外す**: 正解の sid に加えて、正解と同じ canonical key の sid を近傍・天井の両方から除く（M0 も ctx の `an_sid` から除いて数え直す。除かない数も並べる）
- 到達 R_k(M): 指標 M の上位 k 件（k = 100 と、親の数と同じ 6）に近い構造が 1 つ以上ある照会の数。あわせて、最初の近い構造の順位の分布
- 天井（正解の構造を使う。記録だけ）
  - C_win: 窓（target ± 200 Da）の中で、照会と同じ極性の代表を持つライブラリの構造に、近い構造があるか
  - C_all: ライブラリ全体に近い構造があるか
  - C_all − C_win が M1 の上限、C_win − R_100(M0) が M2・M3 の上限になる
- 漏れの点検（数える前に assert）: c3 照会の正解の鍵（raw と canonical の両方）が foldq の `excluded_keys.txt` にすべてあること。1 つでも無ければ M2・M3 は測らない

### 3.2 順番と、半分の使い分け（事前に決めておく）
1. **選ぶ半分**で、天井（C_win・C_all）と R_100・R_6（M0〜M3、M0 ∪ M2、M0 ∪ M3）を数え、fold ごと（np・nplib・syn・plusk）に書く。**入れる指標をここで 1 つ選ぶ**: M0 に対して「Mx でだけ届く照会 − M0 でだけ届く照会」を McNemar の正確検定（片側 5%）にかけ、有意なもののうち R_100 が最大のもの。どれも有意でなければ、候補源は作らず記録して止める（M4 に進むかは、そのとき別に決める）
2. **確かめる半分**では、同じ数を記録するだけ（判定には使わない）。選んだ後に 1 回だけ数える
3. 天井で止める出口: 選ぶ半分の C_win − R_100(M0) と C_all − R_100(M0) がどちらも 0 なら、指標を替えても届かない（近い構造がライブラリに無い）。その場合は近傍の検索ではなく、ライブラリの外の候補源（#367 の MINE など）の問題として記録する
- この順は、#380 §5 の「選ぶ半分の分解を見た後に推奨の順を決めた」の続きなので、選ぶ半分の数は楽観寄りに読む

### 3.3 判定の形（#380 §6 と同じ。入れる指標を決めた後の事前登録で使う）
- 選んだ指標を候補源（近傍 → 親 → 既存の derive と CH2 の編集）に入れ、照会 fold CV（TC の段 3、`ranker_v4b.json` の既定、seeds 0〜3、rounds 500）の c1・c2・c3 で、変種 − 対照の MRR の差の 95% 区間を出す。**すべての組で下限 ≥ −0.02、かつ 1 組以上で下限 > 0 のときだけ採用**。測り直しの出口は作らない
- **c3 は確かめる半分の照会（1,761）だけで判定する**。c1・c2 は全部（近傍は c1・c2 の照会の親も変えるので、害の点検に要る）
- MDE は事前登録のときに、確かめる半分の n と対照の rr の sd から MDE ≈ 2.8·sd(Δrr)/√n で書く（全体で測る場合の約 √2 倍）
- np は fold ごとの数として別に書く（判定には使わない。確かめる半分の np は 85）
- ハイパラは触らない: 親の数 6・閾値 0.3・件数 100・窓 200 Da・生成の上限・ランカーの設定は既定のまま

### 3.4 v3 の C1・C2
- C1: v3_c1 で in-pool の害（MRR の差の 95% 区間の下限 ≥ −0.02）
- C2: v3_c2 で到達（v3_c2 は ctx が無いので、近傍を自前で回す。`c3-candidate-generation-sources.md` §4.2 の形）
- **M2・M3 は v3 では漏れる**（foldq は v3 の正解を学習に含む）。v3 では M2・M3 の到達（C2）は読まず、C1 を「同じ模型の 2 腕の間の害の点検」としてだけ読む（#380 §6 の版 1・A′ と同じ扱い）。M1 は学習が無いので v3 でも読める

### 3.5 入れ方の第一案（事前登録で確定する）
- 近傍の一覧を「M0 ∪ 選んだ指標」（§2.3 の交互の併合、100 件）に替える。親は今の規則（`an_sim ≥ 0.3` の先頭 6）を M0 の点を持つ構造にだけ当て、選んだ指標から来た構造は先頭から順に親の枠（6）の残りに入れる、など。M2・M3 の点は `an_sim` と尺度が違うので、0.3 の閾値を当てない形を事前登録のレビューで決める。新しい定数は作らない

## 4. 費用（どれも未測定。見込み）
- 天井（C_win・C_all）: 構造の数は `structures.parquet` で 277,566 行（照会 fold の外し方の元、#352）。骨格は全構造に 1 回（RDKit、数分の見込み）。Tanimoto は照会 1,766 × 窓の中の構造（数万〜十数万）× 10,226 ビットの packed の popcount。CPU 数分、メモリは指紋 277,566 × 1,279 B ≈ 355 MB ＋ α（1 GB 以下の見込み）。`structures.parquet` の `scaffold` 列が #369 の骨格の定義と同じかは確かめていない（同じなら骨格の計算は要らない）
- M1（open）: 代表の全部（同じ極性）への numba の照合。今の ±200 Da の窓の照合の何倍かは、窓の中の代表と全部の代表の数の比で決まる（数えていない）。最初に 20 照会で秒数を測ってから全体を回す。Flash の索引の方式は、遅ければ後で考える
- M2・M3（foldq）: ライブラリの構造の Morgan 指紋 277,566 個（RDKit）と MLP の符号化、照会のスペクトルの符号化（照会あたり最大 16 本、transformer 3 層・幅 192）。CPU で数分〜十数分、モデルのファイルは 11.9 MB。類似度は照会のかたまりごとに計算して上位 100 だけ残す（全体の行列 3,527 × 277,566 × 4 B ≈ 3.9 GB は作らない）。MPS は不要。重いジョブには当たらない見込みだが、走らせる前に memory_pressure を確かめる
- M4（Spec2Vec）: gensim のインストールと学習。train は 2,539,608 スペクトル。論文は 12,797 本で約 30 分（i7-8550U）。線形に伸ばすのは当てにならないので、5 万本の試しで時間とメモリを測ってから決める。重いジョブの決まり（memguard、同時に 1 本）に従う
- 全体: GPU 0、Kaggle 0。M1〜M3 と天井で CPU 1 時間以内の見込み（未測定）。次の回の 1 項目（測るカード）に収まる大きさ

## 5. 未確認のもの
- Flash entropy の補足（Supplementary Note 1・Table 2）、Fig. 2 の数値
- Spec2Vec の S1〜S4 Text（GNPS で学習したモデルの範囲の話、Fig G）と、構造類似に使った指紋の種類
- Moorthy 2017 の本文（結果の数）と、レビュー（PMC9722809）が引く「NIST17 の 4,153 照会のうち 85% で同じ系統の構造を見つけた」（Jang 2019 の数。元の論文は読んでいない）
- Bittremieux 2022 の本文（要旨だけ）
- FPNet A′ の重みの置き場所（M3 を A′ で作る場合）
- TC の Kaggle の dataset の `engine.py`・`library.py`・`spectra.py` が、読んだ写しとバイト一致か（#367 §5 と同じ）
- `structures.parquet` の `scaffold` 列の定義
