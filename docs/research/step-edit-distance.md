# 調査: STEP / MT-GEM で CH2 の親を選ぶ基準（#411）

Issue #411（親 #3）。計画 `plan_2026-12-06_eve.md` 項目 2（F2・C3）、カード t_db16ac06。関連: #369（CH2 の候補源、判定 adopt）、#388（SIMBA で CH2 の親を選び直す案。独立レビューが 3 回続けて FAIL で止めたまま、PR #389 未マージ）、#392（`analog-search-metric.md`、近傍の指標の案）、#405（論文の台帳）。

**この文書では何も数えていない。** 学習・推論・インストール・Kaggle への push・提出はいずれも 0。下の数字は、論文の著者の数字（要旨）か、既に文書に記録された数（出どころを添える）である。

## 1. 出典（開けたもの／開けなかったもの）

- **STEP / MT-GEM**: Wang X, Kiler G, Herrera-Rosero D, Shahneh MR, Strobel M, Geibel C, El Abiead Y, Phelan VV, Petras D, Wang M. "Predicting Discrete Structural Transformations in Small Molecules from Tandem Mass Spectrometry." bioRxiv, 2026-05-11（v1、new results、bioinformatics）。DOI 10.64898/2026.05.06.723373、https://www.biorxiv.org/content/10.64898/2026.05.06.723373
  - 【開けた】題名・著者・投稿日・要旨: bioRxiv の API（`api.biorxiv.org/details/biorxiv/10.64898/2026.05.06.723373`）と Crossref の API（`api.crossref.org/works/…`）で 12/06 17:3x JST に取った。Europe PMC は PPR1210639（`isOpenAccess` N、`inEPMC` N、`hasPDF` N）
  - 【開けなかった】本文（`.full`）・PDF（`.full.pdf`）・JATS XML（API が示す `…723373.source.xml`）: 12/06 17:3x、ヘッドレスのブラウザと curl はどれも Cloudflare の確認の頁（「Just a moment...」）で止まり、`web_extract` の PDF は HTTP 403。Wayback Machine に写しは無かった（`archive.org/wayback/available` で `.full`・`.full-text`・`.full.pdf` とも空）。Europe PMC の全文の XML は HTTP 500。オーナーの Chrome で開くと確認を通って頁の題名と著者までは出たが、本文の文字を取り出す手段（アクセシビリティの木は見えている範囲だけ、Apple Events からの JavaScript はオフ）が無く、本文は読んでいない（開いたタブはすぐ閉じた）。**したがって、入力の形・学習データ・損失・学習の時間・評価の分け方・コードの公開先は、本文で確かめていない**
  - ライセンス: bioRxiv の API の `license` は `cc_no`（CC のライセンスなし = All rights reserved）。Crossref の license の URL は `https://www.biorxiv.org/about/FAQ#license`。本文・図の再配布はできない。方法を読んで自前で書き直すのは別の話（本文を読めていないので、今は書き直す材料も無い）
- **コードの公開先**: report（`report_2026-12-06_eve.md` Q4）が「本文に示された GitHub」として挙げた `Wang-Bioinformatics-Lab/edit-distance-paper` は、12/06 17:3x に `gh api repos/Wang-Bioinformatics-Lab/edit-distance-paper` で **404**（午後の 404 と同じ）。この名前が本文のどこにあるかは、本文を開けなかったので確かめていない【未確認】
  - 別名の探し: `gh search repos "edit distance" --owner Wang-Bioinformatics-Lab` は 0 件。組織の公開リポジトリ 93 本の名前を `edit|distance|step|gem|transexion|ms2` で絞ると、`ReDU-MS2-GNPS2`・`ms2lda_workflow`・`ms2query_workflow`・`MS2CrossCompare` の 4 本だけで、STEP・MT-GEM に当たるものは無い。`gh search repos "MT-GEM"`・`"STEP structural edit mass spectra"` にも当たるものは無い（LLM の MTP などの無関係な結果だけ）
  - 結論: **公開のコード・重みは今は見つからない**（非公開か、まだ出していない。どちらかは分からない）
- **範囲外の 1 本（台帳だけ）**: Gonçalves Nunes ほか "Capturing human expertise for AI-assisted molecular structure annotation." bioRxiv 2026-11-27、DOI 10.64898/2026.11.25.769360（bioRxiv の API で要旨を読んだ。license `cc_by_nc_nd`）。胆汁酸の構造決定の専門家の推論（手書きのノート・文献・録音の書き起こし）を LLM の道具にし、候補の構造の賛否の根拠を書いた報告を出すもの。候補の検索・並べ替えの学習の手法ではないので、この競技の段には当てはまらない

## 2. 要点（要旨から。本文で確かめていない）

- **MT-GEM**（Molecular Transformation Graph Edit Measure）: 2 つの分子の間の「離散的な構造の変化」の数を、グラフの辺の除去で近似して数える距離。正確な定義（どの辺を数えるか、環の扱い、水素・電荷の扱い）は要旨に無い【未確認】
- **STEP**（Spectrum Transformation Edit Predictor）: スペクトルの組（MS/MS 2 本）から MT-GEM の距離を予測する ensemble。TransExION と DreaMS の上に作ったと要旨にある（どう組み合わせたか、どちらかを学び直したかは未確認）
- 著者の数字（要旨）: 「1 回の変化の組」を見つける average precision **48.4%**。同じ課題で spectral entropy の類似度 3.8%、modified cosine 2.5%（10 倍超）。人の腸内の微生物群集の実データで、同じ precision で feature-based molecular networking の 3 倍の「1 回の変化の組」を見つけた。発見の例として、薬の代謝物 1 つと天然物の類縁体 2 つ
- 読み（自分の解釈）: 「似ているか」ではなく「1 回の変化で行けるか」を当てる学習問題に直した点が新しい。CH2 の候補源は「親に 1 段の編集（環外の CH2 の挿入・削除）を当てる」ものなので、親を選ぶ問いの形がちょうど合う。ただし著者の AP は著者のデータの分け方での数で、評価の組が学習の構造と重なるか（漏れ）は本文を読めないので分からない

## 3. この競技で使えるか（条件ごと）

- **コード**: 見つからない（§1）→ そのままは使えない
- **重み（学習済みのモデル）**: 見つからない。仮に出ても、学習データは公開ライブラリ（GNPS など）のはずで【未確認】、TC の照会 fold の正解の構造を含みうる。`analog-search-metric.md` §2.3 で「配布の学習済みのモデル（MS2Deepscore・Spec2Vec の GNPS 版・DreaMS の埋め込み・SIMBA）は漏れのため照会 fold CV に使わない」と決めたのと同じ扱いになる。照会 fold CV で測るには、照会 fold の構造を外して学び直す必要がある
- **土台の部品**:
  - DreaMS: コード MIT、重み CC BY 4.0（`contrastive-alignment.md` 出典 6 の記録。この回は確かめ直していない）。自己教師ありの `ssl_model.ckpt` も照会の構造のスペクトルを含みうる（`analog-search-metric.md` §2.3）
  - TransExION: 論文・コード・ライセンスとも、この回は調べていない【未確認】。台帳（papers-index）に行は無い
- **第三者データ**: 競技の規則（外部データ・道具は公開・誰でも無償で使えること、`rules-and-deps.md`）に合うかは、学習データが分からないので判断できない。train だけで学び直すなら、外部データの問題は土台の部品（DreaMS の重みを使うなら、その学習データ）だけに残る
- **オフラインで動くか**: コードが無いので判断できない。提出のカーネルはネットに出られないので、使うなら重みをデータセット・Model に入れる形になる（DreaMS の埋め込みのモデルは 1,241,290,418 B〈`contrastive-alignment.md` の記録〉で、private の残りに収まらない見込み）
- **fold-safe に学び直す費用**: 見積もれない（コード・本文の学習の設定が無い）。自前で作るなら、(i) MT-GEM のラベルを自前の定義で計算する関数（RDKit、定義は要旨の「辺の除去」だけが手がかり）、(ii) 照会 fold の構造を外したスペクトルの組の作り方（正の組 = MT-GEM 1 の組。CASMI の train で何組あるかは数えていない）、(iii) 組の分類器（自前の ownsc foldq の符号器〈`analog-search-metric.md` §2.3 の M2〉の上に頭を載せる、など）の 3 つが要る。どれも 1 日を超える見込みで、測っていない

## 4. CH2 の親の選び直しへの当てはめ（#388 SIMBA との違い）

- 今の親: `Engine.analogs` の先頭 100 のうち `an_sim ≥ 0.3` の先頭 6（`c3-ch2-edit-reach.md` 要点・`analog-search-metric.md` §1）。CH2 の到達は c3 の N = 3,449 照会で 112（3.25%）、そのうち r1 ≤ 25 が 111（`c3-ch2-edit-reach.md`）。照会 fold CV の判定は adopt（c3 Δ +0.02815 [+0.02281, +0.03378]、同じ文書の「判定の結果」）
- 案: 親の 6 件を、`an_sim` の順ではなく「この近傍の構造から 1 回の変化で照会の構造に行ける確率」（STEP の P(MT-GEM = 1) にあたるもの）の順で選ぶ。親の数 6・近傍 100 件・生成の上限は今のまま（ハイパラは触らない。閾値 0.3 を予測の確率に当てるかは尺度が違うので、事前登録のレビューで決め、新しい定数は作らない）
- **#388 SIMBA との違い**:
  - 予測するもの: SIMBA は部分構造の編集距離と MCES 距離（連続の距離。#388 の本文）、STEP は MT-GEM（要旨では「辺の除去で構造の変化を近似して数える」距離。正確な定義は【未確認】。「1 回か」を当てる形で評価）
  - 手に入るもの: SIMBA はコードが公開で、#388 はその学習の設定を読み込んで fold-safe の学習を設計した。STEP はコードが無い
  - **#388 の止まった原因を踏まない書き方**: #388 は、外部のコードの既定値・前処理・データの増やし方の記述を、コードの行で確かめずに書いて、6 回のレビューのうち 5 回が FAIL（2 回目だけ PASS、6 回目は minor・nit だけの FAIL）で、そのたびに新しい読み落としを指摘された（#388 のレビューの経過のコメント）。この文書では STEP のコードの中身・学習の設定について**何も主張しない**（コードも本文も読めていないため）。今後コードが出て設計を書くときは、L52 のとおり、外部のコードの記述ごとに「ファイル:行」と sha256 を添え、読んでいない段は「未読」と書く
- **STEP 無しで先に測れる天井（自前の案。この回は数えていない）**: どんな「親の選び直し」でも、届くのは近傍 100 件の中に 1 段の CH2 の編集で正解になる構造がある照会だけ。そこで、CH2 の編集を今の 6 件ではなく近傍 100 件の全部に当てた到達 R(100 件) を数えれば、R(100 件) − R(今の 6 件) が「近傍 100 件の中での親の選び直し」の上限になる（正解を使う数。記録だけで判定には使わない）。これが小さければ、STEP を作り直す価値は無い。`c3-ch2-edit-reach.md` の数え方（編集・受け入れ・正解の照合）をそのまま使い、#392 §3.2 と同じく選ぶ半分（`sha256(str(sid))` が偶数の c3 照会 1,766）で数える。費用の見込み: 12/03 の全件 386 s（6 親）の約 100/6 倍 ≈ 1.8 h（CPU 4 スレッド、memguard 15%。測っていない。今の規則で親が 6 件に届かない照会もあるので、実際の倍率は 100/6 より大きくなりうる）

## 5. 照会 fold CV での測り方の案（STEP にあたる予測が手に入った後。この回は数えない）

- 定義は `analog-search-metric.md` §3.1〜§3.3 と同じものを使う（c3 照会 3,527、漏れ 78 を除く。選ぶ半分 1,766・確かめる半分 1,761 は `sha256(str(sid))` の偶奇）
1. 漏れの点検（数える前に assert）: 予測の模型の学習の鍵に、TC の照会 fold（np・nplib・syn・plusk・twin）の正解の鍵（raw と canonical）が 1 つも無いこと。1 つでもあれば測らない
2. **選ぶ半分**で、親を「予測の確率の先頭 6」に替えた CH2 の到達を数え、今の親（`an_sim ≥ 0.3` の先頭 6）と比べる: 「新しい親でだけ届く照会 − 今の親でだけ届く照会」を McNemar の正確検定（片側 5%）。有意でなければ CV に進まず記録して止める。fold ごと（np・nplib・syn・plusk）にも書く
3. **判定（事前登録して 1 回だけ）**: 新しい親の CH2 の候補を段 3 に入れた照会 fold CV（TC の段 3、`ranker_v4b.json` の既定、seeds 0〜3、rounds 500）で、変種 − 対照（今の CH2）の MRR の差の 95% 区間を型ごとに出す。c1・c2 は全部、**c3 は確かめる半分（1,761）だけ**。すべての型で下限 ≥ −0.02、かつ 1 つ以上で下限 > 0 のときだけ採用。測り直しの出口は作らない
4. MDE は事前登録のときに、確かめる半分の n と対照の rr の sd から MDE ≈ 2.8·sd(Δrr)/√n で書く
5. v3: C1 = v3_c1 の害（差の下限 ≥ −0.02）、C2 = v3_c2 の到達の記録。予測の模型が v3 の正解を学習で見ているなら、C1・C2 は「同じ模型の 2 腕の間の害の点検」としてだけ読む（`c3-ch2-edit-reach.md` 3c' と同じ扱い）

## 6. 12/11 に間に合うか（判断）

- **間に合わない。研究の記録だけにする。** 理由: (i) コード・重みが無く、本文も開けないので、MT-GEM の定義・学習の設定を確かめられない、(ii) 自前で作り直すと MT-GEM のラベルの関数・組のデータ・組の分類器の学習・§5 の CV（CH2 の CV は 12/04 に 2 h 24 min、`c3-ch2-edit-reach.md` の走り）が要り、区切りの 12/11 12:00 JST（`plan_2026-12-06_eve.md` 37 行）までの残り（12/06 夕から約 4.7 日）に、レビューの関門を含めて収まる見込みが無い、(iii) 効きの上限（§4 の天井）を数えていない
- 台帳の採否: **不採（コード無し・12/11 に間に合わない）**。§4 の天井の数え（STEP を使わない自前の案）は、CH2 の次の手の候補として計画（② の候補）に回す。数えるかは計画が決める
- 本文が開けたら（人のブラウザで読める場合など）: §1 の【未確認】（MT-GEM の定義、学習データ、評価の分け方、コードの記載）を埋め、この節を見直す
