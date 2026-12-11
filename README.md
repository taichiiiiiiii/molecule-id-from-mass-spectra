# Molecule ID From Mass Spectra（Kaggle）

**Enveda CASMI 2026 — Molecule ID From Mass Spectra**（コードコンペ）

- URL: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
- スラッグ: `enveda-CASMI26-molecule-id-mass-spectra`
- 開催期間: 2026-09-14 〜
- エントリー締切: 2026-12-07 23:59 UTC
- 最終提出締切: 2026-12-14 23:59 UTC
- 賞金: **$50,000**（1位 $16,000 / 2位 $12,000 / 3位 $9,000 / 4位 $7,000 / 5位 $6,000）

## 方針・状況

- 評価指標は **MRR@25**。
- 任は「未知・新規分子の同定」であり、参照ライブラリの類似比較では不十分な
  クラス（3: novel）が最も難しい。

### いまの方針（2026-11-29 時点。追跡 #3、方針 #177）

- **baseline = 上位の公開ノートの TTP（そのままの写し）**。自前の最小の版（Public 0.247、提出 59007905）から積み上げる方針は改めた
  （オーナー指示 11/29、[#177 issuecomment-7242063711](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/177#issuecomment-7242063711)）
- **差をつけるのは baseline の中の学習済みモデルを自前で学習したものに替えること**。部品を 1 つだけ替えると下流のランカーとずれるので、
  その出力を使うランカーも組で学び直す
  （[#177 issuecomment-7242084122](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/177#issuecomment-7242084122)）
- 当面の目標: Engine 1 の FPNet と LightGBM 4 本（v4b）を自前の組に替えた版を提出し、baseline からの差で読む
  （[#177 issuecomment-7242323316](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/177#issuecomment-7242323316)）
- 採否は Public ではなくリークの無い手元の検証で決める。診断提出は「動くか・時間に収まるか・baseline より −0.08 より悪くないか」の確認だけで、±0.08 の内側の差で部品を入れる・外すを決めない
  （[#177 issuecomment-7076729341](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/177#issuecomment-7076729341)）。
  版 1・版 2 は照会構造の fold で分けたランカー CV で測る（[#317 issuecomment-7242541537](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7242541537)、`docs/research/fpnet-v2-prereg.md`）。
  11/29 の指示（[issuecomment-7242323316](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/177#issuecomment-7242323316)）は baseline からの差を「±0.035 は誤差」と書いているが、部品の入れる・外すは上の ±0.08 の規則で決める（版 2 の事前登録も −0.08・±0.08 の帯を使う）
- ハイパラ調整（重み・しきい値を LB や検証に合わせて動かすこと）はしない。ハイパラは既定値に固定
  （[#177 issuecomment-7167885191](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/177#issuecomment-7167885191)）

### 状態

12/06 昼〜12/07 朝の事実を最初に書く（12/07 06:2x JST に Issue・PR・`kaggle competitions submissions` で確かめた。次の 12/06 朝〜昼の節の「提出はまだ」「提出」「open の PR」の行、#366 を「draft・マージは 12/7 の回に判断」とする行、「PR #401 は draft のまま」は、この節で置き換わる）。その次が 12/06 朝〜昼の事実（12/06 13:2x JST に Issue・PR・`kaggle competitions submissions`・poller のログで確かめた。版 1 ＋ CH2 の「push 0」、jointmol・CH3・open の PR の行は、この節で置き換わる）。その次が 12/05 夕〜12/06 0 時台の事実（12/06 00:2x JST に Issue・PR・`kaggle competitions submissions`・poller のログで確かめた）。その次が 12/05 朝〜昼の事実（12/05 12:3x JST に Issue・PR・poller のログで確かめた。版 1 ＋ CH2・#396 のマージ・open の PR の行は最初の節で置き換わる）。その次が 12/03〜12/04 夕の事実（12/04 17:4x JST に Issue・PR・`kaggle competitions submissions` で確かめた。#369 の完走と判定だけは 12/05 00:4x JST に #369 のコメントで足した。「提出は 11-30 が最後」の行は最初の節の提出 59382970 で置き換わる）。その下は 12/02 夜までの記録。

12/09 昼の事実（#448 で足した。12/09 11:53〜12:00 JST に 4 つのコメントの原文を `gh api` で、PR #447 を `gh pr view` で、LB を research_noon に写した summary.json と CSV の数え直しで確かめた。どれも記録と docs の追記で、提出・Kaggle への push・Kaggle の GPU は 0）:

- **PR #447 MERGED**（[PR #447](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/447)、Fixes #446、head 0b0e00b → merge 1821fc1、2026-12-08T21:44:01Z = 12/09 06:44:01 JST。`gh pr view 447 --json state,mergeCommit,mergedAt` で確認）。2 回目レビュー PASS のときの nit 3 件（n1〜n3）はこの PR（#449）で直す。
- **#317 の訂正コメント**（[#317 issuecomment-7532533419](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7532533419)、12/09 06:57:40 JST）: 7511596540 の 15 行目の見出し「(A) は収まる」を「**段 1 を除けば収まる**」に訂正（根拠は同じコメントの 17 行目「足し算に入っていないもの」）。始めてよい最終時刻は 12/09 12:30 JST（上限 47.5 h 側）・12/10 07:30 JST（下限 28.5 h 側）で、2 つとも段 1 を除いた和に対する値。この記録では何も決めていない。
- **#3 の注記**（[#3 issuecomment-7532540763](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/3#issuecomment-7532540763)、12/09 06:57:58 JST）: 夜日報のお願い 1（7518056082 の 86 行目）は #365 の伺い 4（[7529038113](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7529038113) の本文 30 行目・自前学習の停止・推奨: 止める）に置き換わった＋「段 1 を除いた和」の注記。オーナーの返事を待っている。
- **#3 の昼の日報**（[#3 issuecomment-7537254855](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/3#issuecomment-7537254855)、2026-12-09T01:38:15Z = 10:38:15 JST）: この 6 時間（朝の ① 04:06 以降）は提出・学習・判定・実験 0 本。オーナーの返事は無い（10:10 JST 確認・伺い 1 の返答期限は今日 12:00 JST）。主催者の新しい回答 0 件（全 273 題の一覧の cc 差分＋8 題を開いた範囲）。銅の境目 0.531 の同点塊は 918 → 1020 チーム。伺い 3 (i)（今夜 21:00 JST までの画面選択）の再掲。
- **候補 A（jnliang e160 版 2 の写し）の事実**（`workspace/casmi_daily/e160_facts_1209dawn/facts_bc.md`・リポジトリの外。朝のカード t_54f9c7d1・読むだけ）: 作者の出力 submission.csv 400 行 = 埋め草 388（最頻値 CCO・候補 1 個）＋本物 25 候補行 12。版 1/版 2 はコードセル 39/39 バイト一致（差は markdown セル 0 の +26 行だけ・時間に効く差分 0）。入力データセット 23/23・カーネル入力 1/1 とも作者の実行 2026-12-06T20:04:27 UTC 以降の更新 0。
- **事実メモ 2 本は #365 に未投稿のまま**: 時刻ゲートの全列挙（facts_af.md r3）と 765989 依存の対応表（r3）は、朝の独立レビュー 2×FAIL で #365 に投稿していない（run_2026-12-09_dawn.md 30・59 行）。
- **LB**（CSV 2026-12-09T01:10:21 UTC・benchmark 1 行を含む 7,167 行。summary.json を `workspace/casmi_daily/research_noon/` に写した）: 銅の境目 716 位 = **0.531**・**0.531 の同点 1,020 チーム（211〜1230 位）**で境目は塊の内側（朝の 918 から +102）。自チームは 2468 位 taichiiiii **0.511**（TeamMemberUserNames で照合）。Public は採否にも最終 2 本にも使わない（オーナーの規則）。

12/09 夕の事実（#452 で足した。12/09 18:01〜18:05 JST に PR #449・#451 を `gh pr view` で取り直し、research_1209eve/ に写した CSV・XML の数え直しとノートのセル比べで確かめた。どれも記録と docs の追記で、提出・Kaggle への push・Kaggle の GPU は 0）:

- **昼 ③ の項目 1・2（facts_af r3・765989 対応表 r3）は 3 回目の独立レビューがどちらも FAIL**（major 1・minor 6・nit 3 / minor 2・nit 3）。L67 により #365 への投稿 0・直し 0・4 回目 0（run_2026-12-09_noon.md 5・18 行、report_2026-12-09_eve.md 35 行）。数・sha256・行番号・引用の中身に事実誤りの指摘は残っていない（run_noon 8・22 行）。
- **昼 ③ の項目 3: [PR #449](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/449) MERGED**（merge 3106075・2026-12-09T03:22:37Z = 12:22:37 JST・head 32b5217・CI tests pass 2 回・独立レビュー 2×PASS。run_noon 43〜44・48〜49・51 行、report 36 行。18:04:44 JST に `gh pr view 449` で取り直した）。README・ノート表・台帳の同期＋Crossref 残り 109 件の取得（T=139・n=109・m=0・命中 k=2）。
- **昼 ③ の項目 4: 未発動**（12:25〜14:01 JST の返事の見張り 105 回・変化なし。run_noon 60 行）。
- **夕 ①: 提出・学習・判定・実験 0 本**（report_2026-12-09_eve.md 6 行）。**オーナーの返事は無い**（16:07 確認・report 8 行。このカードの関門 18:01:10 JST に再確認: #365 の id > 7529038113 のコメント 0 件・owner_approval 4384 B・PR #445 OPEN・コメント 0・レビュー 0）。
- **夕 ①: 主催者の新規発言 0 件**（全 274 題の cc 差分＋8 題を開いた範囲。report 55 行）。**公開ノートに baseline（sanpier 0.531 系）より上の新しい構造は無い**（report 56 行。banany338 V3・listenj 2 本・ozertuu 新版・davutkursun 新版をこの PR でノート表に追記した〈19〜23 番〉。どれも定数・規則の変更・写しで、baseline より上の新しい構造は無い）。
- **夕 ①: 論文の分野内の新着 1 件 SOUR（arXiv 2612.12176）**（範囲内・凍結前は不採。理由は規則の灰色と日程。判定は夕 ① の Claude Q3・report 98・108 行）。research 文書と台帳の 135 番の行は夕 ③ の項目 1（[PR #451](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/451)）で足した。
- **夕 ③ の項目 1: [PR #451](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/451) MERGED**（merge 2670437・2026-12-09T08:53:51Z = 17:53:51 JST・head 8c1ddf9。run_2026-12-09_eve.md 項目 1 の節、18:04:44 JST に `gh pr view 451` で取り直した）。`docs/research/sour-spectrum-conditioned-generation.md`＋台帳の 135 番の行。
- **LB**（CSV 2026-12-09T07:08:44 UTC・benchmark 1 行を含む 7,182 行・チーム 7,181。research_1209eve/ に写し、18:02:06 JST に数え直した）: 銅の境目 718 位 = **0.531**・**0.531 の同点 1,085 チーム（231〜1315 位）**で境目は塊の内側。昼の 1,020（211〜1230 位）から **5 時間 58 分で +65**（CSV 01:10:21 → 07:08:44 UTC）。自チームは 2488 位 taichiiiii **0.511**（TeamMemberUserNames で照合・L74。昼 2468 位から 20 後退・チーム +15）。Public は採否にも最終 2 本にも使わない（オーナーの規則）。
- **GPU 残り 23.43 h**（kaggle quota・report 29 行。昼から変化なし・GPU 実行 0）。

12/10 昼の事実（#459 で足した。12/10 13:2x〜13:3x JST に #365 のコメント 7570925615 の原文を `gh api` で取り直し、LB CSV（sha256 `c5109813…b0dba7`）と jnliang の版 JSON を数え直して確かめた。どれも記録と docs の追記で、提出・Kaggle への push・Kaggle の GPU は 0。下の 12/09 夜〜12/10 朝の節の「**PENDING が継続**」行と 12/08 夕〜12/09 朝の節の「いまの最終 2 本はオーナーの回答 (a) の T 59069840 ＋ 59130845」は、確定した事実に更新済み）:

- **A の採点 COMPLETE・Public 0.526**（ref 59612265 = e160 版 2 のバイト一致写し。poller が 2026-12-10T00:47:50Z = 09:47:50 JST に検出して #365 へ自動記録（[issuecomment-7570925615](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7570925615) ）。PENDING→COMPLETE 実測 7 h 41 m 34 s・提出 12/10 02:06:16 JST。出典: report_2026-12-10_noon.md §1〈リポジトリの外・workspace/casmi_daily/〉）
- **最終 2 本は A ＋ T で確定**: §14.4 関門 (11)（Public > 0.511 の厳密比較）充足。A（59612265・0.526）＋ T（59069840・0.511）。59130845（0.499）は 3 本目扱い（§14.1 の 2 = final-selection-rule.md 745 行・§14.4 (11) = 766 行）。規則はオーナー 12/09 夜の事前承認どおり。画面での選択は引き続きオーナーの操作（期限 12/14 18:00 JST・§14.1 の 3）。出典: report §1・7570925615・#459 の表）
- **順位 1829 / 7219**（LB CSV 2026-12-10T01:11:17 UTC・sha256 `c5109813…b0dba7`。自チーム Taichi Nakamura の行 1829・Score 0.526・提出 18 回・TeamMemberUserNames 完全一致 1 行。0.526 の同点 77 チームは 1762〜1838 位。CLI 10:0x の値とも一致）。出典: report §1・lb_numbers.txt〈リポジトリの外・scratch/nb_lb_1210noon/〉
- **銅の境目の同点塊 1,298**（同 CSV: 721 位 = 0.531・0.531 の同点 1,298 チームで 308〜1605 位。朝 1,247 → +51/6 h。1 位 0.578・100 位 0.537・1000 位 0.531・2000 位 0.523）。Public は採否にも最終 2 本にも使わない（オーナーの規則）。出典: report §1
- **jnliang e167 のページ実読 0.531 を初確認**（Version 2 of 2・.ipynb sha256 `13cd79ff…6df2` は 12/09 pull と一致。**ページ実読で、CLI は bestScore を返さないので裏取り不可**。上位の新しい構造はこの時点で 0.531 帯〈12/10 夕に cosmorin 0.532 が塊の上に出た。下の 12/10 夕の節〉）。出典: report_2026-12-10_noon.md §5（52 行）・jnliang_versions.json〈リポジトリの外〉

12/10 夕の事実（#463 で足した。12/10 19:2x JST に 2 つの LB CSV〈2026-12-10T07:10:24 UTC・07:22:13 UTC〉を数え直し、裁定の原文 JSON〈夕 ① が 2026-12-10T07:14:03Z = 16:14:03 JST に取得・このカードは再読して照合〉と #365 の投稿 7580896327〈このカードが `gh api` で取り直し〉で確かめた。どれも記録と docs の追記で、このカードの提出・Kaggle への push・Kaggle の GPU は 0。上の 12/10 昼の節の e167 の行の「上位の新しい構造は依然 0.531 帯」の句だけ、この節を指す注記に書き換えた）:

- **順位 1863 / 7232（CLI 16:06・07:10:24Z CSV）→ 1864 / 7,233（07:22:13Z CSV）**（07:10:24 UTC の CSV = sha256 `64948749…a7c3`・7,233 行〈benchmark 1 行込み〉・チーム 7,232。自チーム Taichi Nakamura の行 1863・Score 0.526・提出 18 回・最終提出 2026-12-09 17:06:16 UTC・TeamMemberUserNames 完全一致 1 行〈L74・部分一致は使わない〉。07:22:13 UTC の再取得 = sha256 `addeed12…bdf7`・7,234 行・チーム 7,233 で 1864 位〈12 分で順位 +1・チーム +1〉。0.526 の同点は 07:10 で 70 チーム〈1802〜1871 位〉・07:22 で 69 チーム〈1804〜1872 位〉。昼の 1829 / 7219〈01:11:17Z CSV〉から 07:10 で 34 位・07:22 で 35 位後退）。出典: report_2026-12-10_eve.md 13 行・両 CSV の数え直し〈リポジトリの外・workspace/casmi_daily/e1_docs_1210eve/recount/lb_recount_readme_1210eve.json〉・public-notebooks-table.md 229〜231 行
- **銅の境目の同点塊 1,328（07:10:24Z）→ 1,330（07:22:13Z）**（両 CSV とも上位 10% の境目 = 723 位 = **0.531** で、境目は塊の内側。0.531 の同点は 07:10 で 1,328 チーム〈318〜1645 位〉・07:22 で 1,330 チーム〈320〜1649 位〉。昼 1,298 → 約 6 時間で +30〈07:10 の値〉・12 分で +2。0.532 以上は 317〈07:10〉→ 319 チーム〈07:22・0.532 ちょうどは 83〉。1 位 0.578・100 位 0.537・1000 位 0.531・2000 位 0.524・3000 位 0.495〈両 CSV 同一〉）。Public は採否にも最終 2 本にも使わない（オーナーの規則）。出典: report_2026-12-10_eve.md 14 行・lb_check.json〈07:22 の値のみ〉・両 CSV の数え直し・public-notebooks-table.md 229〜232 行
- **cosmorin 0.532 = LB 実測 311 位（07:22:13Z CSV・07:10:24Z では 309 位）— 0.531 の塊より上に出た新しい構造は初**（チーム行の最終提出 2026-12-09 19:05:12 UTC・提出 31 回・TeamMemberUserNames `cosmorin,foodwood,gechimo,renmatsushita`。構造 = e167/sanpier の 0.531 系統とコードセル 0〜38 が byte 一致・最後のコードセル〈40 番〉も e167 の最後〈39 番〉と一致 ＋ 新規 1 セル〈自前 8 スコアラー×0.55 ＋ キャッシュした e160 の 4 スコアラー×0.45・Hybrid Z-RRF・KEEP1・lib shield 0.80・fail-closed〉。dataset `cosmorin/casmi26-neon-3neural-scorers` = CC0・11 checkpoints・**学習コードは未監査**〈zero-leakage は作者申告〉・元 kernel は非公開または削除で byte 一致の申告は照合不可。ノートのページの点と版番号は**未読**〈このカードは browser 0〉。**判定 = 記録のみ・伺わない（写し対象にしない）**〈夕 ① の Claude Q2「記録のみ・伺わない」= report_eve 72 行、および report 54 行・nbt 222 行の「写し対象にしない」の転記〉）。出典: report_2026-12-10_eve.md 15・53・72 行・lb_check.json・public-notebooks-table.md 217・222〜224・233 行
- **主催者裁定 763617 = 条件付き許可**（topic 763617「bgunshui/casmi26-scorer-v2-model.」・comment id **3566847**・投稿者表示名 Marie Killian・postDate **2026-12-10T04:24:28Z = 13:24 JST**。原文〈HTML の `<p>`・`</p>` タグのみ除く〉: "Use of public competition datasets and code shared by other competitors is allowed, provided they are derived from permissible sources, comply with applicable licensing requirements, and the original training code and access to the permitted training data needed to reproduce them are available." 読み = 許可ソース由来・ライセンス遵守・再現に要る元の訓練コードと許可訓練データへのアクセスが揃う条件で、他の参加者が公開したデータセット/コードの使用は許可。T/A のリスクは「回答なしのまま危険」→「条件付きで許可〈v80 は一部確認済み・残りは未監査〉」に低下〈消えてはいない〉。**規則の数・候補の順・最終 2 本〈A＋T〉は変えない**〈夕 ① の Claude Q1 の判定の転記〉）。出典: report_2026-12-10_eve.md 47・71 行・[#365 issuecomment-7580896327](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7580896327) ・k1_topics_1210eve/topic_763617.json〈リポジトリの外・取得 2026-12-10T07:14:03Z〉・public-notebooks-table.md 236〜241 行

12/10 夜の事実（#465 で足した。12/10 23:5x JST に #195 の判定コメント 3 件（7582777626・7566307488・7575020752）の原文と #195 の本文を `gh api` で取得して数え直し、LB CSV（2026-12-10T13:14:24 UTC・sha256 `f9479eadbfd9088a2474afdb8f4bbe58912c0bf0d7842a927fba9f706c0d5d53`）を写しから数え直して確かめた。どれも記録と docs の追記で、このカードの提出・Kaggle への push・Kaggle の GPU は 0）:

- **#195 の現在の状態: チェック済み 21・未チェック 14**（この節で `gh api` 取得の本文から数え直した: `- [x]` 21・`- [ ]` 14。末尾の改行を除いた sha256 `777c0bbf86cb892544be603e0b804f0f67ff53239a87a9dde85b2f28a714a5cc` = run_2026-12-10_eve.md 82 行の記録と一致）。
- **B4・C3 = 12/10 夕にチェック**（判定コメント [#195 issuecomment-7582777626](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/195#issuecomment-7582777626) 、2026-12-10T10:21:21Z = 19:21 JST。原文: 「B4（本文 40 行）= 満たす → チェックする（文面との違いを下に書く）」「C3（本文 47 行）= 満たす → チェックする」。本文の diff は 40・47 行の 2 行だけ・未チェック 16→14・チェック済み 19→21）。
- **B9・B6 = 満たさない**（判定コメント [#195 issuecomment-7566307488](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/195#issuecomment-7566307488) 、2026-12-09T21:24:45Z = 12/10 06:24:45 JST。原文: 「判定: B9 = 満たさない、B6 = 満たさない。どちらもチェックしない」）。
- **B5（T）= 一部・B11（A＋T）= 一部**（判定コメント [#195 issuecomment-7575020752](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/195#issuecomment-7575020752) 、2026-12-10T04:27:43Z = 13:27:43 JST。原文: 「結果: B5（T）= 一部、B11（A＋T）= 一部。どちらもチェックしない」）。注記: plan_2026-12-10_night.md §1 とこのカードの本文は「B5/B6/B9/B11 = 満たさない」と書くが、B5/B11 の判定コメントの原文は「一部」。この節はコメントの原文に従う（カードの規則「状態語は判定コメントと一字一句同じにする」）。
- **残り 10 の判定の内訳**（7582777626 の原文の転記）: 「チェックしない = 10（一部 4 = B8・B10・B12・C1／満たさない 5 = B1・B2・B3・B7・C4／見送り 1 = C2）」。項目ごとの理由の種類（同コメントの原文の転記）: B12 = 未了・B8 = 未了・B10 = 方針転換・C1 = 未了・B1 = 外部の事実・B2 = 未了・B3 = 方針転換（playbook でやめると決めた）と学習停止（fsr 747 行）・B7 = 外部の事実・C4 = 外部の事実・C2 = 条件（A6 で可）が確かめられていない。
- **夜の LB と公開ノート**（詳細は `docs/research/public-notebooks-table.md` の「取得 2026-12-10 夜」の節）: 自チーム 1915 / 7,242（0.526）・0.531 の塊 1,335（376〜1,710 位）・銅の境目 floor 724 位 / ceil 725 位 = 0.531（丸め規約の差・点は不変）・0.532 ちょうど 115（夕 83 → +32/6 h）・1 位 0.591（CSV 1 行目実測）。cosmorin 0.532 の判定 = 維持（記録のみ・写しを作らず push・提出もしない）= 夜 ① の Claude Q1 の転記。Public は採否にも最終 2 本にも使わない（オーナーの規則）。

12/11 朝の事実（#467 で足した。12/11 06:07〜06:2x JST に LB CSV 2 本〈2026-12-10T16:02:54 UTC・19:08:09 UTC〉・topics の snapshot と topic_742055.json・arXiv XML の写しを数え直し、項目 1 の投稿 2 件と #195 の本文を `gh api` で確かめた。どれも記録と docs の追記で、このカードの提出・Kaggle への push・Kaggle の GPU は 0）:

- **順位 1956 / 7,251**（LB CSV 2026-12-10T19:08:09 UTC・sha256 `ffa2c75541d7870450eb29233981b6efb00cbdb330412dfc8b21711d065007f1`・benchmark 1 行除去・Rank 1..n 検証済み・TeamMemberUserNames 完全一致 1 行・Score 0.526・提出 18 回）。01:02 の CSV〈16:02:54 UTC・N=7,245・1935 位〉比で **順位 −21（後退・点は不変）・チーム +6**（符号は report §1 と同じ「旧順位 − 新順位」の規約: 1935 − 1956 = −21。PR #468 持ち越し n2 の表記訂正・誤りではない）。
- **銅の境目 0.531 は不変・塊は動いた**: floor(0.1×N) = 725 位 / ceil(0.1×N) = 726 位でどちらも 0.531（境目は塊の内側）。0.531 の同点 **1,259**（505〜1,763 位・01:02 の 1,302 → −43）・0.532 ちょうど **231**（274〜504 位・167 → **+64/3 h 05 m 15 s**）・≥0.532 **504**（436 → +68）・0.526 の同点 60（1,903〜1,962 位）・0.511 の同点 105。1 位 0.591 不変。Public は採否にも最終 2 本にも使わない（オーナーの規則）。詳細は `docs/research/public-notebooks-table.md` の「取得 2026-12-11 朝」の節。
- **公開ノート新規 1 = Twelve-Model**（`mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion`・top30 の新規 1）: ページ実測 Best Score 0.527（V5）・表示版に Public Score 無し（最新版は無採点）・A は 0.526。Public は採否に使わない（11/22 規則）。判定 = 記録のみ・写しを作らず push/提出しない（凍結＋最終 2 本確定の転記）。ソースは W に保存（sha256 `54592c9c…be3ae1a`・id_no 134601730・pull は最新版で V5 かどうかは未確認）。脱落 1 = 同作者の `e160-0-526-nb12-analog-channel`（report_dawn §5c は「0.526 のまま」と書くが夜のページ実測は 0.527・両方を nbt 朝節に記録）。top10 の lastRunTime 変化 0・baseline 超え（0.532 超）0〈top30 のノート数。LB の ≥0.532 チーム数ではない・PR #468 持ち越し n1 の明記〉。
- **topics**: 280 題・Σ commentCount 642（641 → +1）。commentCount の変化 1 題のみ = 742055 +1（Sitraka_Forler の礼賛 1 文・主催者ではない）。**主催者の新規発言 0**。**arXiv 新着 0**（同一 2 クエリ 40/40 完全一致 ×2・X-Cache MISS×3・totalResults 3244/521 不変）。
- **fsr §10(iv) 記録の義務はクローズ**（項目 1 の投稿 2 件: [#365 issuecomment-7600282752](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7600282752) ・[#312 issuecomment-7600283289](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/312#issuecomment-7600283289) 、12/11 06:00:08/09 JST = 締切 23:59 より前。項目 2 の再照合: 対応表 11 行 = 閉じた 11・残る 0・未実施 0〈うち 4 行は記録の単位の解釈の明記で閉じた〉）。
- **最終 2 本 = A 59612265（0.526）＋ T 59069840（0.511）で不変**（§14.1 の 2・§14.4 関門 (11)）。A・T とも COMPLETE・ipynb sha256 は凍結の pin と 2/2 一致（項目 2 の実測）。**画面選択はオーナーの操作待ち**（期限 12/14 18:00 JST・今日中の実施を推奨。お願いは 12/11 00:50 JST に投稿済み = 7591716668・返事 0）。
- **銅メダル見込みは「低（ほぼなし）」**（朝 ① の Claude 判断 Q2 の転記: 境目 0.531 と A 0.526 の差 0.005・約 1,230 チーム分。≥0.532 は 504 チームに増加で境目が締切前に 0.532 へ上がる可能性がある。Private 変動による入賞にも根拠のある見込みはない。最終 2 本の採否は Public 点数で変えない〈11/22 決定維持〉）。
- **#195 の状態: チェック済み 21・未チェック 14**（この節で `gh api` 取得の本文から数え直した。末尾の改行を除いた sha256 `777c0bbf86cb892544be603e0b804f0f67ff53239a87a9dde85b2f28a714a5cc` = 夜の記録と一致）。B5（T）= 一部・B11（A＋T）= 一部（判定コメント 7575020752 の原文どおり・詳細は 12/10 夜の節）。

12/11 昼の事実（#469 で足した。12/11 11:35〜11:37 JST に昼 LB CSV〈2026-12-11T01:10:16 UTC・sha256 `eb0ff7af5607a388ed0e780a77159bc1513c8b2651d36dab037c160186a17c96`〉・topics の snapshot と show JSON・arXiv XML・V5/V6 diff JSON の写しを数え直し〈80 asserts PASS〉、訂正・再掲のコメント 3 件を `gh api` で確かめた。どれも記録と docs の追記で、このカードの提出・Kaggle への push・Kaggle の GPU は 0）:

- **順位 2003 / 7,257**（昼 LB CSV・benchmark 1 行除去・Rank 1..n 検証済み・TeamMemberUserNames 完全一致 1 行・Score 0.526・提出 18 回・最終提出 2026-12-09 17:06:16 UTC）。朝 1956 から **−47（後退・点は不変）**・チーム +6（符号は report §1 と同じ「旧順位 − 新順位」の規約）。CSV 時刻差 6 h 02 m 07 s（19:08:09 → 01:10:16 UTC）。
- **0.532 ちょうど = 422 チーム（293〜714 位）— 朝 231 → +191**（ラベル: 0.532 ちょうど）。
- **≥0.532 = 714 チーム — 朝 504 → +210**（ラベル: ≥0.532。0.532 ちょうどの +191 とは別の量）。
- **銅の境目 0.531 は不変**: floor(0.1×N) = 725 位 / ceil(0.1×N) = 726 位でどちらも 0.531（境目は塊の内側）。0.531 の同点 **1,102**（715〜1,816 位・朝 1,259 → −157）・0.526 の同点 58（1,952〜2,009 位）・0.511 の同点 104（2,599〜2,702 位）・1 位 0.591 不変。Public は採否にも最終 2 本にも使わない（オーナー 11/22 の規則）。詳細は `docs/research/public-notebooks-table.md` の「取得 2026-12-11 昼」の節。
- **Twelve-Model V6 = ページ実測 Public 0.532 = 公開最良タイ**（cosmorin 0.532 と並ぶ・votes 35・Runtime 46m 29s・GPU T4 x2・Version 6 of 6）。V6 監査 4 点: dataset 追加削除 0〈V5=V6=24 件〉・pull = V6 確定〈朝の「V5 かどうか未確認」を解消〉・追加分 = e160 埋め込み blob 更新（code35）と neural rank-1 swap（code38・+337 行）＋新規コード 2 セル・**最終 2 本に影響なし（A/T 提出済み・V6 は不採・記録のみ）**。**jnliang e160 は変化なし**（Version 2 of 2・0.526・A の写しの基準は維持）。詳細は nbt の昼節。
- **fsr §10(iv) 記録の義務はクローズ済み**（朝 ③ の投稿 2 件: [#365 issuecomment-7600282752](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7600282752) ・[#312 issuecomment-7600283289](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/312#issuecomment-7600283289) 、12/11 06:00 JST = 締切 23:59 の約 18 h 前。対応表は閉じた 11・残る 0〈うち 4 行は記録の単位の解釈の明記による〉）。
- **#3 の訂正 2 件**: [#3 issuecomment-7606513888](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/3#issuecomment-7606513888) （朝日報の誤り 2 件: 「Auto のままになると T が外れる恐れ」は誤り＋時刻差「2 h 58 m」は実測 3 h 05 m 15 s・昼 ①・10:28:38 JST）と [#3 issuecomment-7607650736](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/3#issuecomment-7607650736) （昼日報の「朝比 +210」の帰属: ≥0.532 の差 504→714・0.532 ちょうどの差は +191〈231→422〉・項目 1・11:28:02 JST）。画面選択のお願いの再掲 = [#365 issuecomment-7607648978](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7607648978) （項目 1・11:27:56 JST）。
- **最終 2 本 = A 59612265（0.526）＋ T 59069840（0.511）で不変**（§14.1 の 2・§14.4 関門 (11)）。画面選択はオーナーの操作待ち（期限 12/14 18:00 JST）。
- **topics**: 280 題不変・Σ commentCount 642→649・朝以降の新規 7 件・**主催者（Marie Killian）0 件**・回答待ち 762314/765989/765548/766605 は回答なし継続。内容のある 4 件は cosmorin（記録のみ・採用しない）。**arXiv 新着 0（確定）**（同一 2 クエリ 40/40 完全一致 ×2・ID 集合 69=69・X-Cache MISS・totalResults 3244/521 不変・最新 published 2026-12-09T15:33:40Z）。
- 出典: report_2026-12-11_noon.md（C1・C2・リポジトリの外）と数え直し `workspace/casmi_daily/e1_docs_1211noon/recount/recount_1211noon.json`（80 asserts PASS・リポジトリの外）。証拠写し = `workspace/casmi_daily/e1_docs_1211noon/`（manifest.json＋SHA256SUMS・103 ファイル）。

12/11 夜の事実（#473 で足した。12/12 01:13 JST に夜 LB CSV〈2026-12-11T14:17:37 UTC・sha256 `1dcd4ab48028093888e80ffd07977c2cdee6c4a482214c6dbe53ac86ce18cd2c`〉・公開ノート top60 の CSV 3 ページ・topics の list_pages 16 ページと show JSON 2 題・arXiv XML 2 本の写しを数え直し〈137 checks FAIL 0〉、項目 3/4 の投稿 3 件と #195 の本文を `gh api` で確かめた。どれも記録と docs の追記で、このカードの提出・Kaggle への push・Kaggle の GPU・browser・Kaggle API は 0）:

- **凍結遷移: 12/12 00:00 JST から新しい開発をしない**（final-selection-rule.md 300・311・613 行・#195 B12「最後の 3 日（12/12〜）は新しい開発をやめる」）。今夜 ③（12/12 00:00〜03:30 JST）は凍結後の最初の回 = 記録・docs・確認のみで、学習・新しい開発・push・提出は 0（凍結＋自前学習の停止裁定〈オーナー 12/09 夜〉＋最終 2 本 A＋T 確定）。
- **順位 2085 / 7,269**（夜 LB CSV `workspace/casmi_daily/lb_1211night/enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-12-11T14:17:37.csv`・2026-12-11T14:17:37 UTC = 23:17 JST・zip sha256 `986006d8c4f19c2fadd7429f2fdd746d212ff65d6161d79cc5ca2a2f32393d1e`・521,044 B〈wc -c〉・benchmark 1 行除去・Rank 1..n 検証済み・TeamMemberUserNames 完全一致 1 行〈taichiiiii〉・Score 0.526・提出 18 回・最終提出 2026-12-09 17:06:16 UTC）。CLI 22:06 は 2075 / 7,267（report §1 の転記）。夕 2046 から **−39（後退・点は不変）**・チーム +4（符号は report §1 と同じ「旧順位 − 新順位」の規約）。CSV 時刻差 7 h 09 m 25 s（07:08:12 → 14:17:37 UTC・この節の計算）。
- **0.532 ちょうど = 732 チーム（336〜1067 位）— 夕 537 → +195**（ラベル: 0.532 ちょうど）。
- **≥0.532 = 1,067 チーム — 夕 837 → +230**（ラベル: ≥0.532。0.532 ちょうどの +195 とは別の量）。
- **銅の境目 0.532（夕から不変）**: floor(0.1×N) = 726 位 / ceil(0.1×N) = 727 位でどちらも 0.532（規約: 境目 = 0.1×N の floor/ceil 順位の点・N = 7,269・上の CSV の 23:17 JST 実測）。0.531 の同点 **849**（1068〜1916 位・夕 1,023 → −174）・0.526 の同点 51（2040〜2090 位）・0.511 の同点 100（2647〜2746 位）・1 位 0.591 不変。自チーム 0.526 は境目の下。Public は採否にも最終 2 本にも使わない（オーナー 11/22 の規則）。詳細は `docs/research/public-notebooks-table.md` の「取得 2026-12-11 夜」の節。
- **オーナーの夜の返事 2 件（Discord・記録の mtime 20:00:30 実測・5,694→6,192 B）**: 原文「**代わりに選んだ**」「**ノートの写しは不要です**」（owner_approval_2026-11-30.md 57〜59 行・リポジトリの外・message id 1580902022343823374・1580902069391335477）。扱い = **0.532 公開ノートの写しは出さない（確定）**・最終 2 本は A 59612265（0.526）＋ T 59069840（0.511）のまま。**「代わりに選んだ」の意味は未確定**（画面選択を完了した意味か他意か確認中・自動解釈しない）。GitHub 側の証跡 0（この節の K0: #3・#365・#312 とも閾値より新しいオーナー返事 0）。
- **画面選択の検証不能（両経路実測・L98）**: ① の実測（report 6・43 行）= ローカル Chrome はプロファイル使用中でロック（強制終了しない）・クラウドブラウザはログアウトで Submissions ページが 404。**項目 1（カード t_0974ddec・Claude）の再試行 1 回**（12/11 23:27:18〜23:27:55 JST）も同じ状態（プロファイルロック → ログイン情報のない新規ブラウザ・ページは "We can't find that page." 表示・innerText 595 文字・screen_check_1212night/record.md 実測）で、最終選択の状態は 5 区分のどれにも分類できず。A/T の存在は CLI の一覧で 2/2（どちらも COMPLETE）・画面の一覧では未確認。CLI の列に選択状態の欄は無い。記録: `workspace/casmi_daily/screen_check_1212night/record.md`。
- **項目 2（カード t_5fd9d30d）: §10(i) の 13 題の再読を果たした**（12/12 00:00:26〜00:21 JST・J3 前倒し・fsr 613 行「12/12 に (i) の題をもう一度読み直し」）。13 題とも cc は今夜 ① の取得から不変・新規コメント 0・主催者の新規発言 0。fr3to25 の CC-BY-NC-SA-4.0 のライセンス**判定は保留**（J3・12/12 朝 ① の割り当て・凍結後で行動を変えない）。記録: `workspace/casmi_daily/s10i_reread_1212night.md`。
- **項目 3（カード t_b57ac4ee）: S1 最終 2 本の記録を 12/12 付けで投稿**（fsr 307〜310 行の義務・J1=(b)）: A → [#365 issuecomment-7626376010](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7626376010) （2026-12-11T15:57:41Z = 12/12 00:57:41 JST）・T → [#312 issuecomment-7626376537](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/312#issuecomment-7626376537) （2026-12-11T15:57:42Z = 00:57:42 JST）。転記投稿 2 件・読み取り照合 2/2・機械検証 641 checks all pass・レビュー Qwen PASS→Opus PASS（run 項目 3 の節）。
- **項目 4（カード t_071874a2）: S2 §8 の伺いを投稿**（fsr 320 行「12/12 JST、1 回、推奨を先頭に」・項目 1 = 検証不能なので分岐 (b)）: [#365 issuecomment-7626618631](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7626618631) （2026-12-11T16:06:40Z = 12/12 01:06:40 JST）。推奨先頭＋「代わりに選んだ」の 2 つの意味の確認（断定なし）＋Q3（返事期限 12/14 12:00 JST）＋画面選択期限 12/14 18:00 JST（fsr 746 行）＋明示の許可なき選択禁止＋GitHub/Discord どちらでも可＋12/13 18:00 再掲。レビュー Qwen PASS→Opus PASS（run 項目 4 の節）。
- **#195 の状態: チェック済み 21・未チェック 14（不変）**（この節で `gh api` 取得の本文から数え直した: `- [x]` 21・`- [ ]` 14。末尾の改行を除いた sha256 `777c0bbf86cb892544be603e0b804f0f67ff53239a87a9dde85b2f28a714a5cc` = 12/10 夜の記録と一致）。**B12 は今夜チックしない**（Claude 判断 J4: 開始時点のチックは完了の主張になる。締切後 12/15 08:59 JST 以降に「12/12 以降の提出 0・push 0」の実測証拠でチックする）。他の 13 未チェックは**未チェックのまま残す（凍結により未実施）**。
- **open PR の注記（J6 の文言）**: 夕のクロスチェックの「開いている PR は 0」はマージ予定の PR 0 の意味。実数は draft 17 本（12/11 23:09 の gh pr list で実測）。いずれもユーザー判断で、凍結をまたぐマージ 0（このカードも 12/12 01:11:47 JST に gh pr list で open 17・draft 17 を実測）。
- **topics・公開ノート・arXiv（今夜 ① の調査）**: topics 281 題不変・Σ commentCount 652→656（+4）・新規題 0・主催者の新規発言 0・回答待ち 4 題は回答なし継続（内訳は past-winning-solutions.md §5.8）。公開ノートは新規 ref 0・lastRunTime 変化 0・votes のみ 5 件（nbt の夜節）。**arXiv 新着 0 確定**（全 MISS・age=0・ID 集合 67→67 完全一致・totalResults 3,247/523 不変・papers-index の夜の検索記録）。
- 出典: report_2026-12-11_night.md（23:20 作成・リポジトリの外）・run_2026-12-11_night.md の項目 1〜4 の節・judgment_1211night.txt J4/J6・このカードの数え直し `workspace/casmi_daily/docs_sync_1211night/recount_card.json`（137 checks FAIL 0・リポジトリの外）。証拠写し = `workspace/casmi_daily/docs_sync_1211night/evidence/`（SHA256SUMS・64 ファイル・写し前後 sha256 一致 assert）。

12/12 朝の事実（#475 で足した。2026-12-12 06:55 JST に朝 LB CSV〈2026-12-11T19:07:39 UTC・sha256 `d7ad36d6def88983ca41c4a19f4b492757ba64e910075043145639e705f2654d`〉・公開ノート top60 の CSV 2 ページ・topics の list_pages 16 ページと show JSON 3 題・arXiv XML 2 本の写しを数え直し〈158 checks FAIL 0〉、#195 の本文を `gh api` で確かめた。どれも記録と docs の追記で、このカードの提出・Kaggle への push・Kaggle の GPU・browser・Kaggle API は 0）:

- **順位 2,104 / 7,276**（朝 LB CSV `workspace/casmi_daily/lb_1212dawn/enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-12-11T19:07:39.csv`・2026-12-11T19:07:39 UTC = 12/12 04:07 JST・zip sha256 `6a7e331c12aed8567a2a9d1a0447fe32a574dff10c871d764b111ed7391c3aa6`・521,583 B〈wc -c〉・benchmark 1 行除去・Rank 1..n 検証済み・TeamMemberUserNames 完全一致 1 行〈taichiiiii〉・Score 0.526・提出 18 回・最終提出 2026-12-09 17:06:16 UTC）。夜 2085 から **−19（後退・点は不変）**・チーム +7（符号は report §1 と同じ「旧順位 − 新順位」の規約）。CSV 時刻差 4 h 50 m 02 s（14:17:37 → 19:07:39 UTC・この節の計算）。CLI userRank 2104 / teamCount 7276 と一致（朝 ① 実測の転記・report §成績）。
- **0.532 ちょうど = 798 チーム（352〜1,149 位）— 夜 732 → +66**（ラベル: 0.532 ちょうど）。
- **≥0.532 = 1,149 チーム — 夜 1,067 → +82**（ラベル: ≥0.532。0.532 ちょうどの +66 とは別の量）。
- **銅の境目 0.532（夜から不変）**: floor(0.1×N) = 727 位 / ceil(0.1×N) = 728 位でどちらも 0.532（規約: 境目 = 0.1×N の floor/ceil 順位の点・N = 7,276・上の CSV の 04:07 JST 実測）。**境目は 0.532 の塊（352〜1,149 位・798 チーム）の内側**。0.531 の同点 **791**（1,150〜1,940 位・夜 849 → −58）・0.526 の同点 50（2,062〜2,111 位・夜 51 → −1）・0.511 の同点 98（2,662〜2,759 位・夜 100 → −2）・1 位 0.591 不変。自チーム 0.526 は境目の下。Public は採否にも最終 2 本にも使わない（オーナー 11/22 の規則）。詳細は `docs/research/public-notebooks-table.md` の「取得 2026-12-12 朝」の節。
- **銅メダル見込み（J4 文言・判断セッション）**: 「Public 基準では圏外。Private で逆転を否定できないが根拠はない」—「Private で順位が入れ替わる余地はある（752846 で visible split と LB の乖離が報告されている）。ただ、上位の大半は A と同系の公開解で相関が高いとみられ（推測）、約 1,400 チーム差を逆転する根拠は現時点で無い。」（judgment_1212dawn.txt 247 行の原文・242 行の結論の要旨。Public は採否に使わない）。
- **fr3to25 ライセンス判定（朝 ① の割り当て J3・判断 J1・完了）**: 提出適格=実質懸念なし・賞金適格=障害にならない読みが有力（断定はしない）。Rules Competition-Specific §2.5.a.3 の免除条項を原文で確認（2026-12-12 04:1x JST 取得・スナップショット 101 行目）。#365/#312 への補足投稿なし・主催者への問いなし。詳細は `docs/research/rules-and-deps.md` の「fr3to25 ライセンス判定（2026-12-12 朝・J1）」の節。記録: `workspace/casmi_daily/license_judgment_fr3to25_1212dawn.md`。
- **朝 ① の調査: arXiv 新着 0・公開ノート新規 0・topics 主催者の新規発言 0**（topics 281 題不変・Σ commentCount 656→661（+5）・変化 3 題のみ開封・正の対照 3/3・内訳は past-winning-solutions.md §5.9。ノート top60 新規 0・脱落 0・lastRunTime 変化 0・タイトル変化 0・votes 変化 10 本のみ〈nbt 朝節〉。arXiv ID 集合 67→67 完全一致・totalResults 3,247/523 不変・最新 published 2026-12-09T15:33:40Z 不変〈papers-index 朝検索記録〉）。
- **補足投稿は ID 7632102110 のみ**（[#365 issuecomment-7632102110](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7632102110) 、2026-12-11T19:26:48Z = 12/12 04:26:48 JST・`gh api` created_at 実測・本文はここに転載しない）。内容は §8 の伺いへの事実の先行伝達（この環境では選択操作を実行できない・A/T は自チームの Public 上位 2 本〈提出 18 件〉）。
- **§8 の伺いは返事待ち**（[#365 issuecomment-7626618631](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7626618631) 、2026-12-11T16:06:40Z = 12/12 01:06:40 JST）。「代わりに選んだ」の意味は確認中（伺い §2.2・断定なし）。このカードの K0（2026-12-12 06:51:56 JST・gh api graphql・正の対照 3/3）: #365/#3/#312 ともオーナーの新規返事 0（#3 の新規 1 = 7632135879 は朝日報 ① の自前投稿）。owner_approval_2026-11-30.md = 6,192 B・mtime 2026-12-11 20:00:30 不変（11-26 ファイル 1,806 B 不変）。返事期限 12/14 12:00 JST（Q3）・画面選択期限 12/14 18:00 JST（fsr 746 行）・12/13 18:00 JST に返事 0 なら 1 回だけ再掲（fsr 342 行・項目 2 で文面案準備済み: `workspace/casmi_daily/repost_draft_1213_1212dawn.md`）。Discord だけの返事はこのカードからは見えない。
- **画面選択は未検証（L98）**: この環境はログイン済みの Kaggle 画面に到達できない（両経路実測・補足 7632102110）。最終選択の状態は未検証・A/T の存在は CLI の一覧で 2/2（どちらも COMPLETE・12/11 夜の記録の転記）。**最終 2 本 = A 59612265（0.526）＋ T 59069840（0.511）で不変**（§14.1 の 2）。画面選択はオーナーの操作待ち（期限 12/14 18:00 JST）。
- **項目 1（カード t_6de4eacf）: #365/#312 の最終監査が完了**（2026-12-12 06:00〜06:11 JST・fsr §2/§8/§10(iv)/§14 の全 280 行を機械的に列挙・義務×対象 59 セルの対応表・空セル 0。Claude 判定 = PASS（条件つき）・追加の投稿が要るもの 0・Q6 エスカレーションなし。条件の 2 点は判定原文どおり「満たした」とは書かない: (1) T の B5 は未実施のまま（記録済み）。(2) A に当たる回答待ちの題の全対応は未確認のまま。記録: `workspace/casmi_daily/final_audit_1212dawn/`）。
- **項目 2（カード t_6f6b9e24）: 12/13 18:00 再掲の文面案を作成**（2026-12-12 06:12〜06:23 JST・作成のみ・投稿 0。`workspace/casmi_daily/repost_draft_1213_1212dawn.md`）。
- **#195 の状態: チェック済み 21・未チェック 14（不変）**（この節で `gh api` 取得の本文から数え直した: `- [x]` 21・`- [ ]` 14。末尾の改行を除いた sha256 `777c0bbf86cb892544be603e0b804f0f67ff53239a87a9dde85b2f28a714a5cc` = 12/11 夜の記録と一致）。**B12 はこの PR でもチックしない**（夜 J4 の扱い継続: 締切後 12/15 08:59 JST 以降に「12/12 以降の提出 0・push 0」の実測証拠でチックする）。他の 13 未チェックは未チェックのまま残す（凍結により未実施）。軽微の持ち越し 2 件（T 記録投稿 53 行目「両提出日」の指示対象・PR #474 の Opus 軽微 2）はこの PR で直さない（J5 item 4・項目 1 が handoff に各 1 行記録済み）。
- 出典: report_2026-12-12_dawn.md（04:28 作成・リポジトリの外）・judgment_1212dawn.txt J1/J4・license_judgment_fr3to25_1212dawn.md・run_2026-12-12_dawn.md の項目 1/2 の節・このカードの数え直し `workspace/casmi_daily/docs_sync_1212dawn/recount_card.json`（158 checks FAIL 0・リポジトリの外）。証拠写し = `workspace/casmi_daily/docs_sync_1212dawn/evidence/`（SHA256SUMS・72 ファイル・写し前後 sha256 一致 assert）。

12/11 夕の事実（#471 で足した。12/11 17:52〜18:00 JST に夕 LB CSV〈2026-12-11T07:08:12 UTC・sha256 `fa881c7bf592a7eb15d3d5ccc95c5068de8e21c673c30703872f365b69e51d58`〉・topics の list_pages と show JSON・公開ノート top60 の CSV 2 本・arXiv XML 2 本・pin 実測の写し〈65 ファイル〉を数え直し、項目 1 の投稿 1 件を `gh api` で確かめた。どれも記録と docs の追記で、このカードの提出・Kaggle への push・Kaggle の GPU・browser・Kaggle API は 0）:

- **順位 2046 / 7,265**（夕 LB CSV `workspace/casmi_daily/lb_1211eve/enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-12-11T07:08:12.csv`・520,622 B〈wc -c〉・benchmark 1 行除去・Rank 1..n 検証済み・TeamMemberUserNames 完全一致 1 行〈taichiiiii〉・Score 0.526）。昼 2003 から **−43（後退・点は不変）**・チーム +8（符号は report §1 と同じ「旧順位 − 新順位」の規約）。CSV 時刻差 5 h 57 m 56 s（01:10:16 → 07:08:12 UTC・この節の計算）。
- **0.532 ちょうど = 537 チーム（301〜837 位）— 昼 422 → +115**（ラベル: 0.532 ちょうど）。
- **≥0.532 = 837 チーム — 昼 714 → +123**（ラベル: ≥0.532。0.532 ちょうどの +115 とは別の量）。
- **銅の境目 0.532（上昇）**: floor(0.1×N) = 726 位 / ceil(0.1×N) = 727 位でどちらも 0.532（規約: 境目 = 0.1×N の floor/ceil 順位の点。昼は 0.531〈floor 725/ceil 726〉）。0.531 の同点 **1,023**（838〜1,860 位・昼 1,102 → −79）・0.526 の同点 57（1,995〜2,051 位）・0.511 の同点 101（2,622〜2,722 位）・1 位 0.591 不変。自チーム 0.526 は境目の下。Public は採否にも最終 2 本にも使わない（オーナー 11/22 の規則）。詳細は `docs/research/public-notebooks-table.md` の「取得 2026-12-11 夕」の節。
- **オーナーの返事 2026-12-11 12:56 JST「推奨で進めてください」**（Discord message 1580795268582867047・記録は owner_approval_2026-11-30.md 53〜55 行〈リポジトリの外・5,694 B・mtime 12:56:28 実測〉）。= 昼 ③ のお願い 1・2 への返事。**お願い 2（pollers/c3stage3/out 約 12 GB の削除）は承認＋実施済み**（report eve §整理の disk 実測: 空き 74→84 GiB・削除後 c3stage3 375 MB・out 64 MB・判定記録 judge/ログ/学習済み ranker は残存）。お願い 1（画面での最終 2 本の選択）はオーナー操作のまま残る。
- **T の pin plaintext 層 22/22 の被覆が完了**（昼 ③ の数え: 被覆 19・未被覆 3 → 夕 ① が未被覆 3 = taeyangg4/casmi26-fr3to25-clean の fragfeat.py・model.py・fr_model.pt を Kaggle API で実測し 3/3 一致。証拠 `workspace/casmi_daily/t_pins_1211noon/pins_table.md`・`t_pins_1211eve/`）。項目 1 が個別 sha256 全文と SOURCE/ライセンス詳細を #312 に投稿済み（[#312 issuecomment-7615132610](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/312#issuecomment-7615132610) 、2026-12-11 17:48:46 JST）。
- **fr3to25-clean の事実**: SOURCE.md = fr_model.pt は作者自前の学習（fr_train_clean_v1.py 同梱・train 254,971 クエリ・val group MRR 0.8892・GPU 3,182 s）、fragfeat.py/model.py は agentili/casmi26-fr-reranker-blend の公開コードのバイト写し（その重みは未使用）。ライセンス **CC-BY-NC-SA-4.0**（CLI 出力のまま）。**版数は未確認**（API が current_version_number=None を返す）。T 提出時（2026-11-28）の内容 = 現在の内容、は【推論】。版 1・last_updated 2026-11-14 13:12:14.013000・licence CC BY-NC-SA 4.0 は k5_freeze_record_1209night.md 85 行に凍結時点の記録として既存（リポジトリの外）。
- **最終 2 本 = A 59612265（0.526）＋ T 59069840（0.511）で不変**（§14.1 の 2）。画面選択はオーナーの操作待ち（期限 2026-12-14 18:00 JST）。
- **銅メダル見込みは「低（ほぼなし）」**（12/11 朝 ① の Claude 判断 Q2 の転記〈report_2026-12-11_dawn.md §7 Q2〉・不変。夕の実測で境目は 0.532 に上がり自 A 0.526 はその下。Private 変動による入賞にも根拠のある見込みはない。最終 2 本の採否は Public 点数で変えない〈11/22 決定維持〉）。
- 出典: report_2026-12-11_eve.md（§1・§a〜e・リポジトリの外）とこのカードの数え直し `workspace/casmi_daily/e1_docs_1211eve/lb_recount_card.json` ほか（リポジトリの外）。証拠写し = `workspace/casmi_daily/e1_docs_1211eve/`（manifest.json＋SHA256SUMS・65 ファイル・写し前後 sha256 一致 assert）。

12/09 夜〜12/10 朝の事実（#455 で足した。12/10 06:27〜06:35 JST にコメント 3 件の原文を `gh api` で、PR #445・#454 を `gh pr view` で取り直し、LB CSV・ノートの pull・arXiv XML の数え直しで確かめた。どれも記録と docs の追記で、このカード自身の提出・Kaggle への push・Kaggle の GPU は 0）:

- **オーナーの返事（12/09 夜・Discord）**: 伺い 1〜4 に「推奨で進めて下さい」（[#365 issuecomment-7554122949](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7554122949)、2026-12-09T14:23:17Z = 23:23:17 JST。記録は owner_approval_2026-11-30.md 45〜47 行・リポジトリの外）。伺い 1 = PR #445 を close・追補 v4 を作り直し・独立レビュー 1 回・FAIL なら A をやめて T 59069840＋59130845 で確定／伺い 2 = A の Public > 0.511 なら A＋T・それ以外は T＋59130845／伺い 4 = 凍結まで新しい自前の学習は止める（同コメント 3〜6 行）。**伺い 3（画面での選択）は未実施のまま**（同コメント 5 行。オーナーの操作が要る・期限 12/14 18:00 JST = final-selection-rule.md 746 行）
- **A の提出の了承**: 「提出sitemoiidesuyo」（= 提出してもいいですよ。12/09 23:4x JST・Discord。owner_approval 49〜51 行）。関門 (7)〜(10) と提出前の独立レビューは省かない（同 51 行）
- **[PR #445](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/445) CLOSED**（2026-12-09T14:22:54Z = 23:22:54 JST・mergeCommit null。06:28 JST に `gh pr view 445` で取り直した）→ **追補 v4 の [PR #454](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/454) MERGED**（head 3079668 → merge f29a5d2、2026-12-09T14:29:58Z = 23:29:58 JST。`gh pr view 454`）。`docs/research/final-selection-rule.md` の **§14 が発効**（origin/main 737〜783 行）: 既定は T 59069840＋59130845、A の Public > 0.511 なら A＋T、それ以外（12/11 21:00 JST までに点が出ない場合を含む）は T＋59130845（§14.1 の 2 = 745 行・§14.4 (11) = 766 行）
- **候補 A（jnliang e160 版 2 の写し）を 12/09 23:30 JST に push**（[#365 issuecomment-7554336162](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7554336162)、14:30:38Z）: `taichiiiii/casmi26-a-e160v2-copy` 版 1。.ipynb sha256 `373dbb42…2ffb` は作者版 2 と一致・入力 24 件の取り直しは変化 0・非公開（関門 (6): pull -m の metadata が is_private true・認証なし curl 404。同コメント 4〜5・9 行）
- **commit run は 12/10 00:20:39 JST に COMPLETE**（2026-12-09T15:20:39Z。ログの所要 約 2,785 s vs 作者 約 2,790 s。[#365 issuecomment-7559349338](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7559349338) 3 行・a_push/commit_result.md 3 行〈リポジトリの外〉）。**関門 (7)〜(10) 通過**（定義は final-selection-rule.md 765 行）: 400 行・本物 12 行は作者と同じ id・1 位一致 12/12・**submission.csv は作者のものとバイト一致**（sha256 `02d82175…050e`・17,229 B）・メインログ SUBMISSION READY 3・Traceback 0（commit_result.md 5〜9 行・7559349338 4 行。コメント自体は (8)〜(10) の記録で、(7) は COMPLETE の状態）
- **A を 12/10 02:06 JST に提出・ref 59612265**（[#365 issuecomment-7559349338](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7559349338)、2026-12-09T17:07:02Z。提出前の独立レビュー Opus 1 回 PASS = 同コメント 6 行）。**当時は PENDING**: 05:06 時点で約 3 h（plan_2026-12-10_dawn.md 9 行）・05:51:54 時点で約 3 h 46 m（run_2026-12-10_dawn.md 項目 1）→ 12/10 09:47:50 JST に採点 COMPLETE・Public 0.526（上の 12/10 昼の節）。採点の線は 12/11 21:00 JST（§14.1 の 2）。Public は採否にも最終 2 本にも使わない（オーナーの規則）
- **夜 ③（cron）は done 2・blocked 4**: 項目 2（K2 時間表・レビュー 1 回 FAIL→第 2 版 PASS）・項目 5（K5 凍結記録 176 行・sha256 `b29c1818…0817`）が完了。項目 1・3・4・6 は項目 0 の関門文言が全カード共通だったため停止（教訓 L80）。K1 は「不要・前提が消えた」で閉じた。マージ 0・提出 0・PR 0（report_2026-12-10_dawn.md 27 行。sha256 と 176 行の出典は run_2026-12-09_night.md 88 行）。このカード（#455）は夜の K3（t_1dbaccf4・関門文言で停止・run_2026-12-09_night.md 37〜51 行）のやり直し

12/08 夕〜12/09 朝の事実（#446 で足した。12/09 06:2x JST に 7 つのコメントの原文を `gh api` で、PR #442・#444・#445 を `gh pr view` で取って確かめた。どれも記録と docs の追記で、提出・Kaggle への push・Kaggle の GPU は 0（TC 06 の試走はローカルの MPS）。**当時の最終 2 本はオーナーの回答 (a) の T 59069840 ＋ 59130845**（12/10 昼に A＋T として確定。上の 12/10 昼の節）で、下の「12/12 Q0 の伺いの下書き」の推奨（V1 ＋ CH2 と S）はこの回答で置き換わった。Kaggle の画面で 2 本が選ばれているかは未確認）:

- **オーナーの回答 (a)**（[#365 issuecomment-7521032718](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7521032718)、12-09 00:01 JST）。伺った 3 択は (a) T 0.511（59069840）＋ T に自前スコアラーを入れた版 0.499（59130845）／(b) T ＋ 版 1＋CH2（0.468）／(c) 版 1＋CH2 ＋ 版 1。回答の原文は「a」と「再度計画を立てて、進めて下さい」。
  扱い: いまの手持ちでは (a) の 2 本を最終にする。銅を優先する再計画（上位の公開系統の再現を候補に足すか）は、独立レビューを通してから進める
- **PR #445 を独立レビュー 3 連続 FAIL で止めた記録と、オーナーへの伺い 1〜4**（[#365 issuecomment-7529038113](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7529038113)、12-09 04:44 JST）。この記録では最終 2 本を決めていない。
  PR [#445](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/445)（`final-selection-rule.md` に §14 を足す追補と `e160_time_gates.txt` の 2 ファイル。OPEN・未マージ、head 4fcadc2）は独立レビュー 1〜3 回目がすべて FAIL。教訓 L67（同じ計画・PR のレビューが 3 回続けて FAIL なら止める）により、マージしない・4 回目の修正を回さない・これを前提にした候補 A（jnliang e160 版 2 の写し）の push をしない。同じ中身を別の番号で出し直すこともしない
- **再計画 v3 は 3 回目の独立レビューで PASS（1・2 回目は FAIL）。ただし注記が 2 つある**（同じ [#365 issuecomment-7529038113](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7529038113) の事実 1（漏れ 2 件）と事実 2（列挙は未達））。
  (1) v3 §5（PASS の条件の反映）はレビューの後に書かれ（ファイルの更新が PASS より後）、**その部分は未レビュー**。(2) **PASS は崩れた前提の上にある**: 関門 f は commit run のログの経過時間で隠れテストの時間を見るが、e160 の commit run は `COMMIT_MODE='smoke'` の 12 分子だけの実行で、隠れテストの時間は読めない。関門 g（1 位の一致 396/400）も同じ穴の疑いがある（レビューアの推論。作者の出力を見る前の指摘）。関門 a（時刻の関門の全列挙）は列挙が未達（漏れ 2 件）。
  伺い 1（L67 の後の進め方、返答の期限 12/09 12:00 JST・最終の線 12/10 10:00 JST）・伺い 2（A の採点の後の最終 2 本）・伺い 3（画面での選択）・伺い 4（自前学習の停止）は、この節を書いた時点で返事が無い。返事が無い間は、読むだけの事実確認だけを続け、v4 の追補・push はしない
- **TC 06（A′-fp16 のレシピ）のローカル MPS の試走: 起動前の記録**（[#317 issuecomment-7510931042](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7510931042)、12-08 17:28 JST）。40,000 step の本番の学習は起動しない。起動するのは速さとメモリを測る試走だけ（500 step か、step 0 から壁時計 12 分の早い方で正常終了。合計 30 分以内）。
  起動器は、このコメントの本文に spec の sha256 があることを `gh api` で確かめてからでないと起動しない。学習の中身（損失・lr の式・バッチ 256・EMA・seed）は変えない
- **同じ試走の結果**（[#317 issuecomment-7511596540](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7511596540)、12-08 17:56 JST）。fp16 ＋ GradScaler で rc 0、720 s の打ち切りで 373 step。速さは中央値 **0.5177 step/s**（step 50 より後の 25 step の窓 12 個）、peak memory footprint **20,079,103,600 B（18.7 GiB）**。Kaggle T4 の A′-fp16（1.441 it/s）より 2.78 倍遅い。
  足し算は T_40k = 21.46 h、(A) 提出用 1 本 = 28.5〜47.5 h で残り 66.17 h に「収まる」、(B) fold-safe ＋ 提出用 = 49.9〜68.9 h は上限が残りを超える。**この和には、段 1 のバンクを作る道（`fp-objective-mismatch.md` 135 行では採用された道が無い）と本番の VAL の時間が入っていない**（同じコメントの「足し算に入っていないもの」）。だから「(A) は収まる」は段 1 を除いた和の話。この記録では何も決めていない
- **上の実測の文書**: `docs/research/tc06-mps-speed.md`（39 行: 中央値 0.5177 step/s、41 行: peak 20,079,103,600 B = 18.7 GiB、47 行: T_40k = 40,000 / 0.5177 = 77,269 s = 21.46 h）。
  PR [#442](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/442)（Fixes #441、12-08 17:56 JST に MERGED、head 7e96645 → merge f2b6cc0、1 ファイルの追加 +63、削除 0）
- **12/12 Q0 の伺いの文面（送れる形の下書き）**（[#365 issuecomment-7512159178](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7512159178)、12-08 18:18 JST）。下書きで、何も決めていない。推奨は 1 本目 V1 ＋ CH2（提出 59431552）、2 本目 S（提出 58119572）で、Public は推奨・候補の順・2 本の選びに使っていない。
  **この推奨は、上のオーナーの回答 (a) で置き換わった**（文面は記録として残る）
- **最終 2 本を選ばないときの扱いを公式の文書で確かめた**（[#365 issuecomment-7512418402](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7512418402)、12-08 18:27 JST）。規則 3.18.c で、選ばなければ Kaggle が自動で選ぶ。自動で選ぶ基準は、規則・Overview・Kaggle の docs のどれにも書かれていない。選べるのは 2 本まで（規則 2.2.b）、締切は 2026-12-14 23:59 UTC。
  選んだかどうかを CLI・API から読む手段は見つけていない（確認は画面だけ）。「選ばない分は Public の上位で埋まる」は Kaggle Staff の 13 年前の別のコンペへの答えにあるだけで、このコンペでは未確認
- **そのレビューの記録と、言い回しの補足 1 件**（[#365 issuecomment-7512427274](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7512427274)、12-08 18:27 JST）。独立レビュー（Opus、読むだけ）は PASS。補足: 上のコメントの「344 行の引用と一致」は、正しくは「344 行の書き方と内容が合う」（344 行は英文の引用ではなく日本語の文）
- **README に 12/08 昼の記録 7 件、`final-selection-rule.md` に §13**（PR [#444](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/444)、Fixes #443、12-08 18:09 JST に MERGED、head 3dd3d93 → merge d6cb6ec、2 ファイルに追記だけ +33、削除 0）
- **`final-selection-rule.md` に無い参照**: #365 の 7512159178・7512418402・7512427274・7521032718・7529038113 は、`final-selection-rule.md`（§13 は PR #444 の時点までの 10 件）にまだ入っていない。同じファイルを変える PR #445 が open のまま止めてあるので、このファイルには足さず、参照はこの節に置く（#446）

12/08 昼の事実（#443 で足した。12/08 17:5x JST に 5 つのコメントの原文を `gh api` で、PR #438・#440 を `gh pr view` で取って確かめた。どれも記録と docs の追記だけで、提出・push はしていない）:

- **締切の後の事実と GPU の待ち行列の遅れの報告の記録**（[#365 issuecomment-7503187576](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7503187576)）。この記録では何も決めていない。
  チーム統合の公式の締切（2026-12-07 23:59 UTC）はオーナーの返事が無いまま過ぎ、統合はしていない。開示の投稿（公式の締切ではなく、こちらで期限として扱った 12/8 08:59 JST）もしていない。参加者の題 765862・765815 の待ち行列の遅れの報告から、新しい GPU の push には 12 h 以上の余裕を見込む（見積もりで、測っていない）
- **B5・B11 確認表の「見つけていない」20 セルの追記**（[#365 issuecomment-7503476608](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7503476608)、読むだけ。この記録では何も決めていない）。
  埋めた 0、一部 4、残る 16（決定性 5・正負イオン別 5・最大メモリ 3・B5 の時間 3）
- **#195 C3（過去と周りの情報）の前半の記録**（[#195 issuecomment-7503941556](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/195#issuecomment-7503941556)）。C3 はチェックしていない。
  CASMI の過去回・MassSpecGym の上位解法を、範囲 R1〜R5 を先に固定して 5 つとも開き、`docs/research/past-winning-solutions.md` にまとめた（台帳に足したのは 1、checker の missing 0）
- **過去の解法の整理と README の追記**（PR [#438](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/438)、Fixes #437、12-08 11:47 JST に MERGED、head 28f6c3e → merge fe8698e）。3 ファイルに追記だけ（+123、削除 0）
- **#195 B9（2 段目の学習した並べ替え）を段 3 ランカーの記録と照らした**（[#195 issuecomment-7504105920](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/195#issuecomment-7504105920)、読むだけ）。
  7 つに分けた条件のうち満たす 4・満たさない 1（7: fold-0 の hold を 2 つに分ける文が事前登録に無い）・確かめられない 2（3・6）で、B9 はチェックしない（数は採用されたランカーについてで、#352 の変種は照らしていない）。進めるか・やめるかは決めていない
- **試したことの台帳 第 4 版**（PR [#440](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/440)、Fixes #439、12-08 12:14 JST に MERGED、head c4e37d5 → merge 40fe046。`docs/research/experiment-ledger.md` に追記だけ +25、削除 0）。
  第 3 版 §0 の「行なし 15」を行にする 4・行にしない 11 に分け、台帳は 35 行 → 39 行
- **B6 の範囲の記録**（[#195 issuecomment-7504500811](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/195#issuecomment-7504500811)）。上の PR #440 の範囲と分け方、第 3 版の範囲 (i)〜(iii) の中で行の無いものが 0 になったことの記録

12/08 朝の事実（#437 で足した。12/08 11:4x JST に 3 つのコメントの原文を `gh api` で、PR #436 を `gh pr view` で取って確かめた。提出はしていない。PR の操作は #3 の 4 本を閉じたことと #436 のマージだけ）:

- **棚卸しの「閉じる候補」4 本を閉じた**（[#3 issuecomment-7494835756](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/3#issuecomment-7494835756)）。#414・#358・#349・#338 を CLOSED（マージなし、ブランチは 4/4 残す）。
  残りの open PR は 21 本 → 17 本で、17 本の state・isDraft・head は前後で一致。戻すときは `gh pr reopen <N>`
- **最終候補ごとの B5（時間）・B11（推論の工学）の確認表**（[#365 issuecomment-7495132142](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7495132142)、読むだけ）。この記録では何も決めていない。
  V1 ＋ CH2 の B5 は 12,174.3 s（関門 16,200 s との比 0.7515）、V1 は 12,220.3 s（0.7543、下限）。T・L の B5 と、どの候補の決定性も「見つけていない」
- **#195 B13（チーム統合の選択肢）の記録とチェック**（[#195 issuecomment-7495916963](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/195#issuecomment-7495916963)）。
  お願いを出したのは 2026-12-07 23:12 JST（14:12 UTC、締切 12/7 23:59 UTC の約 9 h 47 m 前）、推奨は「しない」、記録の時点で返事は無い。チェックは「1 回出す」という終わりの条件を満たした意味で、統合する・しないを決めたものではない
- **実験表を第 3 版にした**（PR [#436](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/436)、Fixes #435、12-08 06:13 JST に MERGED、head acfe876 → merge 362a5c9）。`docs/research/experiment-ledger.md` に 1-21〜1-35 の 15 行を足して 35 行（追記だけで 50 行、削除 0）

12/07 夜の事実（#433 で足した。12/08 05:4x JST に 3 つのコメントの原文を `gh api` で取って確かめた。どれも記録だけで、提出・PR の操作はしていない）:

- **主催者の発言を全題で数えた**（[#365 issuecomment-7486579743](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7486579743)）。題の総数 254、commentCount ≥ 1 の題 158 を全部開いて失敗 0。
  主催者の発言は計 126 件（コメント 123・題の本文 3）、2026-12-07 以降（UTC）は 2 件（762314 comment 3565261・764288 comment 3565256、どちらも夕に記録済み）。
  開示やチーム統合の義務・期限を新しく求める主催者の発言は、その範囲では見つからない。この記録では何も決めていない
- **#195 の B1〜B13・C1〜C5（18 項目）の状態表**（[#195 issuecomment-7486773305](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/195#issuecomment-7486773305)）。チェックしたのは C5 の 1 つだけ。
  凍結後: B4・B12（12/12 の Q0 の後）。記録すれば閉じる: B13。凍結までに閉じうるが計画に無い: B6・B9・B5・B11。見送り・閉じない見込み: B1・B2・B3・B7・B10・C1・C2・C3・C4。B8 はチェックの基準が無い（12/10 夕の判定で更新: B4・C3 チェック済み・未チェック 14。現在の状態は上の『12/10 夜の事実』の節）
- **open の draft PR 21 本の棚卸し表**（[#3 issuecomment-7487076989](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/3#issuecomment-7487076989)、読むだけの表）。推奨はマージ候補 0、閉じる候補 4（#414・#358・#349・#338）、凍結後まで保留 17

12/07 夕の事実（#431 で足した。12/07 23:2x JST に各 PR・コメントの原文を `gh` で取って確かめた）:

- **中性損失の一致（swx7ppj）は段 3 の特徴にしても検出できない大きさの見込み**（PR #426、Fixes #425、12-07 17:40 JST に MERGED、head bf93715 → merge 02f062f）。
  比べる相手は候補自身の参照で、既存の lib_* と同じ情報源。c2 の選ぶ半分 2,353 照会で、天井（上にいる参照つきの偽物を全部落とす）は MRR 0.92107 → 0.94140（+0.0203）。
  判定の区間の半幅（#413、c2 0.0018〜0.0020）を超えるには天井の約 9〜10% が要り、3 族の c2 の観測は天井の 4.1%・4.5%・−7.2%。実装・判定はしていない
- **L の時刻の関門 15 箇所に「超えたときの動き」を足した**（[#421 issuecomment-7477023619](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/421#issuecomment-7477023619)、読むだけ・記録だけ）。
  最大のしきい値は c25 の E180X **8.80 h = 31,680 s** で、採点の再実行の上限 9 h（32,400 s）との差 720 s、commit run の 12 h（43,200 s）との差 11,520 s。
  c13（`PROVENANCE = False` が先に当たる）と c16（`SESSION_START` がノートのどこにも定義されていない）の 2 箇所は実際には効かない。各段の所要時間は未確認（実測なし）
- **実験表を第 2 版にした**（PR #430、Fixes #429、12-07 18:11 JST に MERGED、head 1fc8431 → merge a42d862）。`docs/research/experiment-ledger.md` に 1-15〜1-20 の 6 行
  （判定 3: #392 CH3・#399 jointmol・#413 cons、提出 2: 59382970・59431552、打ち切り 1: #315 版 2）。範囲の外が残るので #195 の B6 はチェックしない（§0 の決まり）

12/07 昼の事実（#423）: **V2（版 2 の FPNet）は 12/7 12:00 JST の打ち切りで 1 本目の候補から外れた**（12:00 の後に版 2 の段 1・CV のプロセスが無く、CV の判定もどこにも無いことを確かめた記録: [#365 issuecomment-7470413464](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7470413464)）。

12/06 昼〜12/07 朝の事実（12/07 06:2x JST に確かめた）:

- **版 1 ＋ CH2 の提出 59431552 は COMPLETE、Public 0.468**: 12-06 08:30:35 UTC に `taichiiiii/casmi26-ttp-ownfp-lgbm-ch2` の version 1 を `-v 1` で提出した。
  12-07 00:41 JST の poller の投稿で COMPLETE・Public **0.468**（[#387 issuecomment-7460070103](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7460070103)）。
  帯 (d)（相手 = 版 1 59382970 の 0.473 − 0.08 = 0.393）の判定は「壊れていない」で、記録だけ。CH2 を採る・外すを Public で決めない。#387 (f) の線 0.431 も満たす（既定を V1 ＋ CH2 にする条件の 1 つ。確定は 12/12 の Q0 でオーナー）
- **提出**: 12-07 06:2x JST の `kaggle competitions submissions` で、新しい順に 59431552（0.468）・59382970（0.473）・59130845（0.499）・59069840（0.511）。12/07 の提出 0
- **マージした docs の PR**: #366（最終 2 本の選び方・§11・12/7 の追記、12-07 00:13 JST に MERGED、head 4401841 → merge cbd5f88、レビューの記録 [#366 issuecomment-7459661053](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/366#issuecomment-7459661053)）、
  #416（公開ノートの表の作り直し、Fixes #415、12-07 00:51 JST に MERGED、head 1dc63a3 → merge 2c8ae93、レビューの記録 [#416 issuecomment-7460212752](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/416#issuecomment-7460212752)）、
  #418（同じ式の異性体を分ける証拠の調べ、#417、12-07 06:22 JST に MERGED、head 7c07bc0 → merge 7dc99ad）
- **族 cons（#413、draft PR #414 head c19bac2）は不採**: 判定の走りを事前登録どおり 1 回だけ起動した（12-07 05:17:26 JST 起動、rc 0、1410 s）。
  照会 fold CV の差の 95% 区間は c1 [−0.0018, +0.0019]・c2 [−0.0010, +0.0026]・c3 [−0.0015, +0.0014] で、下限 > 0 の型が無い（any_pos = False）ので `cons-prereg.md` §5 により不採
  （[#413 issuecomment-7464609929](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/413#issuecomment-7464609929)）。PR #414 は draft のまま。
  §7 の不採の後の原因分析は [issuecomment-7464727350](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/413#issuecomment-7464727350)（別の族の定義を同じ週に作り直さない）
- **jointmol（#399）・CH3（#392）は不採のまま**（判定は 12/06 朝〜昼の節）。jointmol の PR #401 は棚卸しで 12-06 20:04 JST に閉じた（ブランチは残す、
  [#401 issuecomment-7456319327](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/pull/401#issuecomment-7456319327)）。CH3 の PR #407・#408 は draft のまま
- **V2（版 2 の FPNet）**: 12/7 12:00 JST の打ち切りの前の時点で、照会 fold CV は回っていない（#315 の最後のコメントは 2026-12-01 22:52 UTC で V2 の CV の結果は無い。
  `docs/research/final-selection-rule.md` §12 (4)、merge cbd5f88）。打ち切りの記録は [#365 issuecomment-7470413464](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7470413464)
- **open の PR**: 12-07 06:2x JST の時点で 20 本（すべて draft、`gh pr list --state open --limit 500`）

12/06 朝〜昼の事実（12/06 13:2x JST に確かめた）:

- **版 1 ＋ CH2 の 400 分子 commit run（#387）は COMPLETE**: `taichiiiii/casmi26-ttp-ownfp-lgbm-ch2` の version 1 を 12-06 05:20:15 JST に push した（PR #391 の head e2e3410 から、push 直後は QUEUED、
  [#387 issuecomment-7444746016](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7444746016)、push 前の条件の読み直し [7444731275](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7444731275)、レビュー PASS [7444760109](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7444760109)）。
  poller のログで 09:00:59 JST から RUNNING。12-06 12:36:31 JST に **COMPLETE**（poller の投稿 [issuecomment-7450840007](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7450840007)）:
  B5 = 12,174.3 s（関門 16,200 s の内）、配線の関門（`OWN_FPNET`・`OWN_RANKER`・`OWN_CH2` の sha256 が 2/2 ずつ一致）と E004_SMOKE_CHECK は通る、`CH2_T4REC` done（57 分子で 1 位の一致 57/57）。
  提出はまだ（poller は提出しない。提出は #387 (e) 5 の残りの手順〈提出の前の独立レビュー PASS ほか〉の後）
- **オーナー 12/06 の指示と #366 §11**: 原文「自前学習したものを積極的に使用して下さいね」。PR #366（draft）の `docs/research/final-selection-rule.md` に §11 を足した（head 64e2c9b、独立レビュー 2 回目 PASS、CI `tests` pass、マージは 12/7 の回に判断、
  [#365 issuecomment-7447086911](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7447086911)）。1 本目の既定は V1（59382970）で、#387 (d)(e)(f) の条件をすべて満たしたら V1 ＋ CH2 に替える。
  写し（T）に戻すのは V1 の Public < 0.431 か規則違反のときだけ。最終 2 本の確定は 12/12 の Q0 でオーナーに伺う。#387 (f) の上書きは [#387 issuecomment-7447087103](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7447087103) に記録した
- **族 jointmol（#399）は不採**: 全件の計算（05:35〜06:27 JST、rc 0、[#399 issuecomment-7445671410](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/399#issuecomment-7445671410)）と判定の走り（06:37〜07:01 JST、rc 0）の後、§3.3 どおり 1 回だけ判定した。
  照会 fold CV の差の 95% 区間は c1 [−0.0015, +0.0030]・c2 [−0.0009, +0.0027]・c3 [−0.0011, +0.0012] で、下限 > 0 の型が無い（[#399 issuecomment-7446307777](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/399#issuecomment-7446307777)）。段 3 は 160 列のまま、PR #401 は draft のまま。
  事後の原因分析（判定は変えない）は「決められない」: 既存 160 列との最大 |Spearman| 0.63〜0.73（< 0.8）、照会内の単独 AUC 0.84〜0.92（≥ 0.55）で、H1 にも H2 にも当たらない
  （[#399 issuecomment-7451351904](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/399#issuecomment-7451351904)）
- **候補源 CH3（#392）は不採**: 拘束力のある事前登録 [#392 issuecomment-7440651645](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/392#issuecomment-7440651645)。確かめる半分の数え（1 回だけ、判定には使わない、draft PR #407）は
  M0∪M2 の McNemar 24 対 10（p = 0.0122）、R_parent 346 / 1,761（[issuecomment-7450252663](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/392#issuecomment-7450252663)）。
  選ぶ半分の c3 で n_new を数えた（生成関数は draft PR #408）: n_sel 1,728・n_new 2、式 2 × 0.877 / 1,728 = 0.00102 < 0.0238 で進む条件を満たさず、照会 fold CV・v3 は回さない
  （[issuecomment-7450998784](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/392#issuecomment-7450998784)）
- **マージした docs の PR**: #406（読んだ論文の台帳 papers-index、12-06 07:35 JST に MERGED、merge 60e03cd。マージ後の `papers_index_check.py` は台帳に無いもの 0、
  [#405 issuecomment-7446909697](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/405#issuecomment-7446909697)）、#409（FLARE の調べと台帳の 5 行、12-06 13:04 JST に MERGED、merge 4be22c8）
- **提出**: 12-06 13:2x JST の `kaggle competitions submissions` で、最新は 59382970（0.473）のまま。12/06 の提出 0
- **open の PR**: 12-06 13:2x JST の時点で 22 本（すべて draft、`gh pr list --state open --limit 500`）

12/05 夕〜12/06 0 時台の事実（12/06 00:2x JST に確かめた）:

- **版 1 の提出 59382970 は COMPLETE、Public 0.473**: 12-05 08:41:14 UTC に `taichiiiii/casmi26-ttp-ownfp-lgbm` の version 1 を `-v 1` で提出した
  （[#317 issuecomment-7435079301](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7435079301)、事前登録 [7434962026](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7434962026) ＋ 訂正 [7435038072](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7435038072)、レビュー PASS [7435073548](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7435073548)）。
  12-06 00:23:07 JST に COMPLETE・Public **0.473**（比べる相手 T 59069840 の 0.511 との差 −0.038）。帯（< 0.431 → 壊れている疑い）の判定は「壊れていない」で、記録だけ。Public で何も選び直さない
  （poller の投稿 [issuecomment-7440371886](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7440371886)）
- **版 1 ＋ CH2（#387、draft PR #391）**: 凍結のセル 50 の smoke 専用の assert（35〜38 行目）を `E004_SMOKE_CHECK` の記録に替える追補
  （[#387 issuecomment-7435152438](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7435152438)、補足 [7435404404](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7435404404)）と、#391 の head `e2e3410` は独立レビュー PASS・CI `tests` pass
  （[issuecomment-7435424766](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7435424766)）。12/05 朝〜昼の節の「生成したノートはレビュー FAIL、push できる状態ではない」は、これで解消した
  - poller を e2e3410 向けに更新した（`poll_v1ch2_400_e2e3410.py`、sha256 `74d1fe80…01bf`）。偽の kaggle/gh の試しは 39/39 一致、独立レビューは 2 回目で PASS。
    push の条件 (ii)（版 1 の提出が COMPLETE で Public ≥ 0.431）が 12-05 23:25 JST の時点で PENDING だったので push していない
    （[issuecomment-7439575045](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7439575045)）。(ii) はその後 00:23 JST に満たした（上の行）が、12-06 00:2x JST の時点で push 0・提出 0
- **#396・#398 をマージした**: 12-05 18:44 JST に MERGED（#396 は head 3219dad → merge 019c4c4、#398 は head 670a488 → merge ad90f04。どちらも PASS の head = マージの head。
  PASS は [#395 issuecomment-7430733558](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/395#issuecomment-7430733558)・[#392 issuecomment-7431665488](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/392#issuecomment-7431665488)、`gh pr view` で確かめた）
- **族 jointmol（#399）**: PR #400 を 12-05 23:27 JST に MERGED（head b2ab937 → merge a83900b）。`docs/research/ms-agg-derived-features.md` §3 を族 jointmol の拘束力のある事前登録とし、
  nbrref より先に測ると値を見る前に決めた（[#399 issuecomment-7439592452](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/399#issuecomment-7439592452)）。
  実装は draft PR #401（head d5627cf、CI `tests` pass、独立レビュー 2 回目 PASS [issuecomment-7440063774](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/399#issuecomment-7440063774)）。
  head での 1 ctx の試しは 17,611 行で 28.96 s、peak footprint 2,693,483,808 B、NaN 0（[issuecomment-7439981451](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/399#issuecomment-7439981451)。最初の記録 [7439798550](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/399#issuecomment-7439798550) は作業中の版の出力で、そのコメントで訂正した）。
  全件の計算・段 3 の CV・v3 の判定は起動していない。正解を使った値は作っていない
- **調査 DreaMS-GINE（#402、draft PR #403）**: `docs/research/dreams-gine-isomer-graph.md`。独立レビュー 2 回目 PASS（head 4f20b33、CI `tests` pass、
  [#402 issuecomment-7440288862](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/402#issuecomment-7440288862)）。12/11 12:00 JST の区切りには間に合わない見込みで、研究の記録だけ
- **候補源 CH3（#392）**: 事前登録の下書き（拘束力なし・レビュー前）を投稿した（[#392 issuecomment-7435950071](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/392#issuecomment-7435950071)）
- **open の PR**: 12-06 00:2x JST の時点で 20 本（すべて draft、`gh pr list --state open --limit 500`）

12/05 朝〜昼の事実（12/05 12:3x JST に確かめた）:

- **版 1 の 400 分子の commit run（#317）は ERROR で終わった**: 12-05 09:02:06 JST に push（`taichiiiii/casmi26-ttp-ownfp-lgbm` 版 2、
  [#317 issuecomment-7427778145](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7427778145)）、
  09:07:09 から RUNNING（`poll_v1_400.log`）、12:07:34 JST に **ERROR**（poller の投稿 [issuecomment-7430815486](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7430815486)）。
  - 落ちたのは凍結 v80 のセル 50 `_e004_postflight` の smoke 専用の assert（`if not full:` の中）。ICE と GL の meta の `errors` に Sn を含む SMILES の却下が 3 件あった。自前の部品や時間切れが原因ではない
    （[issuecomment-7430849511](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7430849511)）。採点の rerun ではこの assert は動かない（推論、rerun では未確認）
  - B5 = 12,220.3 s（関門内）は**落ちた時点までの値**で、セル 51 以降と外側のセルの時間は含まない（未測定）。この版は提出しない。出し直しの直し方は次の ② が事前登録とレビューを通して決める
- **版 1 ＋ CH2（#387、draft PR #391）**: 段 3 のランカーを全 train の CH2 つきの行で 1 回だけ学び直した（wall 123.39 s、peak footprint 4,280,537,024 B、
  `ranker_v4b.pkl` sha256 `61d5b8ff…e1c4`）。私的 dataset `taichiiiii/casmi26-v1ch2-ranker-local` は ready、ノート `kernels/casmi26-ttp-ownfp-lgbm-ch2/` の送る大きさは 998,178 B。
  #391 の head は e0a532e で CI `tests` pass（[#387 issuecomment-7430378098](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7430378098)）。
  poller と偽の試しは独立レビュー PASS だが、生成したノートはレビュー FAIL（high: 版 1 と同じセル 50 の smoke 専用の assert を受け継ぐ）で、**push できる状態ではない**
  （[#387 issuecomment-7431063322](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/387#issuecomment-7431063322)）。push 0・提出 0（12/05 夕に解消。上の 12/05 夕〜12/06 0 時台の節）
- **調査の文書**: c3 の類縁体の近傍の検索の指標（#392、PR #393、merge 846208c）と c3 型の analog の救い上げ（#385、PR #386、merge 200ac68）を 12/05 昼にマージした（どちらも PASS の head = マージの head）。
  実験の台帳の第 1 版（#195 B6、PR #394、merge 042e23e）は 12/05 朝にマージ済み。スペクトル網の 2 ホップ M5（#395、draft PR #396、head 3219dad）はレビュー PASS
  （[#395 issuecomment-7430733558](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/395#issuecomment-7430733558)）で、マージしていない
- **#365**: 新しい題 765066（「Dec 7 の外部データの開示の締切」）を回答待ちの一覧に足した。規則・Overview・741359・750330 に開示の締切は見当たらず、3 つの問いには既存の主催者の回答（761105 id 3558579・750330）がある
  （[#365 issuecomment-7431108622](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7431108622)）
- **open の PR**: 12-05 12:3x JST の時点で 19 本（すべて draft、`gh pr list --state open --limit 500`）

- **c3 の自前の候補源「CH2 の挿入・削除」（#369）**: c3 照会 3,527 のうち漏れ 78 を除いた 3,449 で、正解に届いたのは **112**（3.25%）
  （[#369 issuecomment-7359471870](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7359471870)、3,527・78 は [issuecomment-7381961269](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7381961269)）。
  ローカル fp32 の 1 経路で順位を出すと、r1 の上位 25 に 111（1 位 66）で、進む条件（≥ 35）を満たした
  （[issuecomment-7381961269](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7381961269)、レビュー PASS [7381960577](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7381960577)）。
  段 3 のランカーを腕ごとに学び直す判定の規則は、結果を見る前に固定した（事前登録 [issuecomment-7372638901](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7372638901)）
  - 判定の走り 1 回目（12-04 05:29 JST 起動）は、段 2 が 15/92 ctx を終えたところで python の peak footprint 7,790,505,840 B が止める線 7 GiB を越え、06:39 に止まった（exit 6）。
    資源の線で止まったもので、段のコードの誤りではない。起動の上限 3 回のうち 1 回に数える
    （[issuecomment-7399073121](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7399073121)）
  - 段 2 の peak の試し（12-04 昼）は、17/92 ctx で **9,881,498,728 B（9.20 GiB）** になり、試しの線 9.0 GiB で止まった。判定は **(c2) 資源の都合**で、不採にはしない
    （[issuecomment-7399302737](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7399302737)、訂正 [7399325037](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7399325037)）
  - 記録だけの走り out_agree は 12-04 14:30:39 JST に完走した（rc 0、9,306 s、peak footprint 4,503,196,424 B、
    [issuecomment-7402455575](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7402455575)）。
    数え直すと、analogs の不一致 2,194（列の中の同点 2,178・境目の同点 16・どちらでもない 0）、generate の不一致 48（親の中の同点 45・親の境目の同点 3・どちらでもない 0）で、
    全件が同じ sim の間の並びで説明できた（記録だけ、[issuecomment-7406306110](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7406306110)）
  - 2 回目は、段 2 を ctx ごとの子プロセスに分けた。変えたのは起動器だけで、段のコードは変えていない（開示 [issuecomment-7406191865](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7406191865)）。
    バイトの試しは、決定性 24/24・対照 90/90・変種 48/48 がすべて一致した。子の peak は最大 3.35 GiB で、止める線は L = 7.0 GiB。
    起動前レビューは PASS（[issuecomment-7406295119](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7406295119)）。
    12-04 17:44:14 JST に起動した（起動器 PID 72505、見込み 約 2〜2.5 h、[issuecomment-7406342950](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7406342950)）。
    12-04 17:48 JST の時点では動いている。結果（per_query・区間）は判定の規則で読むまで開かない
  - **判定の走り 2 回目は 12-04 20:07:48 JST に完走した**（rc 0、起動 17:44:14、全段 rc 0、段 2 の子は両腕とも 92 本で rc ≠ 0 は 0 本、子の peak の最大 3,516,240,864 B。
    起動の回数は 2 / 3、[issuecomment-7409675304](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7409675304)）
  - **判定は adopt**（事前登録 7372638901 の規則で再判定し、judge の decision と一致。記録 [issuecomment-7414410136](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7414410136)、
    レビュー PASS [7414416444](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/369#issuecomment-7414416444)、12-04 23:29 JST に投稿）。値は記録のコメントのまま:
    - CV c1（全照会 2,251）: Δ −0.0000105、95% 区間 [−0.00218, +0.00215]
    - CV c2（全照会 4,691）: Δ −0.00066 [−0.00247, +0.00106]
    - CV c3（漏れ 78 を除く 3,449）: Δ **+0.02815** [+0.02281, +0.03378]（新しい候補で届いた 112 照会は MRR 0 → 0.8770）
    - v3_c1: Δ −0.00784 [−0.01675, −0.00051]（C1: 下限 ≥ −0.02 ○）。v3_c2: 上位 25 の数 変種 8・対照 7（C2 ○）
  - **v3 の読み方（3c'）**: A′ は v3 の正解を学習で見ている（v3_c1 193/200・v3_c2 197/200、TC split で数え直し）。
    そのため C1・C2 は「同じ模型を使う 2 腕の間の害の点検」としてだけ読む。v3_c1 の損 −0.00784 のうち −0.00551 は、候補の数が同じ 8 分子でのランカーの模型の違いによるもの（事後の分析、規則は変えない）。
    dg_* の列は新しい候補の印として働きうる（3b の再開示）。詳しくは同じ記録と `docs/research/c3-ch2-edit-reach.md` の「判定の結果と事後の分析」（PR #371、merge eb86f96）
  - **採用でも提出には直結しない**（3c 末）。提出の前に T4 の経路で 1 位の一致と順位相関を測る段を置く（3b 末）。
    版 1 に CH2 を足す提出の事前登録は #387 で進める。最終 2 本の候補の順（#365 の §3）には #369 は無く、足すかはオーナーに 12/11 昼より前に別の問いとして聞く
- **最終 2 本（#365、draft PR #366）**: §8.4「主催者の回答と回答待ちの題」を足し、レビューは PASS
  （[#365 issuecomment-7385418491](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7385418491)）。
  回答待ちは 764288・764475（どちらも 0 件）、762314（主催者の回答なし）などで、12-04 01:2x JST に取得した値。最終 2 本はまだ決めていない。12/7 に確定形にする（オーナーの 12/04 の依頼。依頼の原文は Issue に無い）
- **版 2 の段 1（MPS）**: 他プロジェクトの MLX の学習を待っていて、12/7 までに回る見込みは低い（推定）。12/7 は版 1 で固定する予定を変えない。
  待っている見張り 85685 は 12-05 12:01 JST ごろに自分で時間切れになる
  （[#317 issuecomment-7365674075](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7365674075)）。
  版 1 の 400 分子の commit run は、push 前のレビューが PASS 済み。push は GPU 枠が戻る 12-05 09:00 JST 以降
  （[#317 issuecomment-7358625035](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7358625035)）
- **型と正解の出どころの近道（#382、draft PR #383）**: #352 対照の OOF で数えた（ディスカッション 764763 の型）。
  正解に参照があるのは c1 97.38%・c2 1.24% で、c3 の正解は 100% が生成だった。1 位の候補の出どころも型ごとに分かれる。
  ただし 1 位の正解率が高いので、近道を使っている証拠にはならない
  （[#382 issuecomment-7399848059](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/382#issuecomment-7399848059)）
- **自前の部品の不採・判定なしの全件の表（#195 A9、draft PR #384）**: `docs/research/rejections.md` に 11 件と共通の原因 3 つ。レビュー PASS
  （[#195 issuecomment-7400119016](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/195#issuecomment-7400119016)）
- **open の PR**: 12-04 17:48 JST の時点で **40 本**（draft 38、`gh pr list --state open --limit 500`）。
  棚卸しの分け方（採用待ち／不採の記録／判定待ち／古い／調査）と推奨は #195 A16 の表にある（12-03 18:15 JST、36 本の時点、[#195 issuecomment-7373678037](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/195#issuecomment-7373678037)）。
  マージは、独立レビュー PASS の対象の head が今の head と同じで、かつ CI `tests` が pass のものだけにする（オーナー 11/26 の「レビュー PASS・CI pass の PR はマージしてよい」の範囲。その原文は Issue に無い）。PASS の後に commit があるものは、差分を再レビューしてから
- **Public は採否に使わない**: 部品を入れる・外すはリークの無い手元の検証で決める。最終の評価は Private（上の「いまの方針」の
  [#177 issuecomment-7076729341](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/177#issuecomment-7076729341)）。
  提出は 11-30 の #337（0.499）が最後で、それ以降の提出は無い（12-04 17:48 JST に `kaggle competitions submissions` で確認）

12/02 夜までの記録:

- **TTP baseline（#312）**: `kozykappa/casmi26-from-0-501-to-0-511-npx-e180x-vt`（タイトル表記の Public 0.511）を
  `taichiiiii/casmi26-ttp-baseline` v1 としてバイト一致で写した（[#312 本文](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/312)）。
  commit run の submission.csv は作者のものと sha256 一致（[issuecomment-7245439708](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/312#issuecomment-7245439708)）。
  確認提出 ref 59069840（2026-11-28 21:07 UTC、[issuecomment-7245800814](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/312#issuecomment-7245800814)）は
  Public **0.511**（11-29 04:10 UTC に採点、事前の帯 0.501〜0.521 の内 →「再現できた」。[#312 issuecomment-7250497679](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/312#issuecomment-7250497679)）
- **版 1（#317）**: TC 06 そのもの（作者の A と同じ外し方）で学習する自前 FPNet A′ 1 本と、その出力で学び直した v4b 4 本。
  版 1a は A′ を学習データづくりと推論の両方に使い、版 1b は作者と同じ形（推論は全データの full1′）
  （決定: [#317 issuecomment-7242541537](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7242541537)、記録: [issuecomment-7247436177](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7247436177)）。
  配線カーネル `casmi26-v4b-retrain-ownfp` v1 は **`wiring_mismatch`**（X の 49,046 個が試走 1 と許容の外。最大の差 12.22。当初の「20 列」は一覧を `[:20]` で切った数で、実際の列の数ではない）で、
  原因が分かるまで A′ の学習の push へは進まない（[issuecomment-7245714831](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7245714831)）。
  原因の 1 つ（merged ビューの付加イオンの同点がプロセスごとの str のハッシュで決まる）は見つかったが、49,046 個すべてを説明するかは未確認
  （[issuecomment-7248063565](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7248063565)）。
  rows を残して同点の群を分けて比べる配線 v2（PR #318）は 11-29 02:38 UTC に push、**status=ok**（j1〜j4 すべて真、bank_parity 0.0）。
  同時に測った fpnet06-speed は T4 で **0.345 it/s**（見込み 1.61 の約 1/4.7。TC 06 は bf16 autocast）で、A′ 40,000 step は 32.2〜34.0 h と見込まれ、
  A′ の push の関門は **NO-GO**（11 h と GPU の残り 26.95 h を超える。[#317 issuecomment-7250001838](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7250001838)）。
  fp16 autocast（GradScaler つき）の 500 step の測定は **1.504 it/s**（bf16 の 4.36 倍、skip 0、PR #343）で、関門 (a)〜(f) がすべて真（T_lo 7.413 h・T_hi 8.026 h、
  [issuecomment-7254172643](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7254172643)）。
  A′-fp16（`taichiiiii/casmi26-fpnet06-aprime-fp16` v1）を 11-29 19:04 JST に push、21:1x JST ごろから RUNNING
  （[issuecomment-7254185459](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7254185459)。poller `pollers/poll_317_aprime_fp16.sh`）。
  A′-fp16 は 11-30 04:54 JST に **COMPLETE**（40,000 step、`out/fpnet_aprime.pt` sha256 `b0789970…`、
  [issuecomment-7261663884](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7261663884)）。
  段 1 の k0（`taichiiiii/casmi26-v4b-s1full-k0` v1）を関門 `gate_317_k0.sh` が 11-30 04:57 JST に push した
  （[issuecomment-7261696642](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7261696642)）。
  k0 は 11-30 09:18 JST に **COMPLETE**（RUNNING から COMPLETE まで 約 3.3 h、[issuecomment-7265148628](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7265148628)）。
  k1（`taichiiiii/casmi26-v4b-s1full-k1` v1、シャード 2・3）は 12-02 05:00 JST に **COMPLETE**（点検 ok、段 1 の wall 10,735.9 s、
  [issuecomment-7323851605](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7323851605)）。
  版 1 の段 3 と #352 の判定は k0・k1 の 4 シャードだけで行い、k2 は版 1 には作らない（結果を見る前の変更、
  [issuecomment-7339911859](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7339911859)）。
  段 3（v4b LightGBM）のローカルの実測（fold 0、4 シャード 1,140,652 行・160 列、スレッド 4、点は計算していない）: **117.22 s**、peak footprint **3.66 GB**
  （[issuecomment-7339795528](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7339795528)）。
  版 1a の提出ノートは PR #318（draft）で launch-ready（ランカーの sha256 は PENDING のまま。[issuecomment-7262241126](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7262241126)）。
  段 1 を Kaggle CPU で回す実行時パッチ（PR #354）は、速さが見込み 10.04 h で上限 9.6 h を超えた。T4 との一致も、許容の外の値が 1% を超えた列が 8 つあって外れた。
  そのため版 2 の段 1 は GPU のまま（[issuecomment-7264757682](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7264757682)）
- **版 A の T4 での端から端まで（#308）**: `casmi26-version-a-e2e` v1 は COMPLETE。elapsed 6,417.5 s、比 1.24 で 7,957 s、関門 16,200 s の内
  （[#308 issuecomment-7248614610](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/308#issuecomment-7248614610)）。提出はしていない
- **自前スコアラーの 5 fold（#314、ローカル MPS）**: fold 0 は best epoch 51・診断 MRR@25 0.6482・20,939 s で終わり
  （[#314 issuecomment-7248614796](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/314#issuecomment-7248614796)）、
  fold 1 は best epoch 63・診断 MRR@25 0.6868・26,435 s で終わった。fold 2 は 11-29 15:45 JST に memguard（空き 12% < 15%）で止まり、
  順番を full → 2 → 3 → 4 に変えた見張り `pollers/watch_314.sh` が 11-29 21:30 JST に full の学習を起動した
  （[#314 issuecomment-7254484499](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/314#issuecomment-7254484499)、ログ `scratch/scorer_train/logs/foldfull.log`、出力 `models/foldfull/`）。
  full と fold 2〜4 の学習は終わった（見張りの ALL_DONE は 11-29 17:01 UTC、[issuecomment-7259359365](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/314#issuecomment-7259359365)）。
  fold 1〜4 の重みは scratch の外（`outputs/local_eval/own_scorer_folds/`）へ写し、sha256 の不一致は 0 / 112
  （[issuecomment-7262263662](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/314#issuecomment-7262263662)）
- **自前スコアラー fold 0 を v3 の段に足す（#350）**: **不採**。enveda_v1 で −0.062 [−0.100, −0.024]。v3_c1 は −0.009、v3_c2 は 0、v3_c2n は −0.029 だった
  （[#350 issuecomment-7260297839](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/350#issuecomment-7260297839)、[#314 issuecomment-7260302534](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/314#issuecomment-7260302534)）。
  事前に決めた使い道に従い、最終の構成に自前スコアラーの差し替えは入れない。
  TTP の v80 スコアラーを自前の full に替えた #337 は、「end-to-end で動くか」を見る診断提出としてだけ出す。
  事前登録は [#314 issuecomment-7263911229](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/314#issuecomment-7263911229) にある（親は 0.511、提出は 1 回だけ）。
  commit run の関門（`gate_314_337.sh`）は「同時 2 本の上限」で 30 分おきに push をやり直していて、提出の関門（`submit_314_337.sh`、PID 41396）が 11-30 09:43 JST に提出した（ref 59130845）。Public **0.499**（Δ −0.012、事前登録の帯では「決めない」＝end-to-end で動いた確認だけ、[#314 issuecomment-7271557727](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/314#issuecomment-7271557727)）
  （[issuecomment-7264025444](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/314#issuecomment-7264025444)）
- **自前スコアラーを版 1 の段 3 の族 `ownsc` に（#352）**: 事前登録と、照会 fold を全部外したスコアラー 1 本の学習の準備（draft PR #353）。
  #314 の fold のモデルは照会 fold の構造の約 8 割を学習に持つので使えない
  （[#314 issuecomment-7262610743](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/314#issuecomment-7262610743)）。
  照会 fold CV（4 シャード、対照 160 列 vs 変種 163 列、ローカル 1,171.92 s）の判定は **不採**: 差と 95% 区間は c1 −0.0000 [−0.0022, +0.0023]・
  c2 −0.0015 [−0.0035, +0.0005]・c3 +0.0007 [−0.0007, +0.0020] で、下限 > 0 の組が無い。L13 の AUC 0.4362（止める線 0.60 の内側）。
  rr が変わった照会は 3.7%。版 1 は 160 列のまま、PR #353 は draft のままマージしない（結果: [#352 issuecomment-7350954527](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/352#issuecomment-7350954527)）
- **版 2（#315）**: 版 1 を対照にした工夫入りの自前 FPNet（NP をバッチの半分に、ほか）。事前登録 `docs/research/fpnet-v2-prereg.md` が
  PR #328 で main に入った（[#315 issuecomment-7247204880](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/315#issuecomment-7247204880)）。
  fp16 の速さの測定は **1.3986 it/s**（T_lo 7.964 h・T_hi 8.596 h）。学習 `taichiiiii/casmi26-fpnet06-v2-fp16` は 11-30 00:30:37 JST に push した
  （PR #338 head `f2d2f06`、[#315 issuecomment-7258185174](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/315#issuecomment-7258185174)）。
  学習は 11-30 12:32 JST に **COMPLETE**（40,000 step、内部の検証の最良は step 10,000 で np 0.5493・np-merged 0.5972。A′-fp16 の最良 np 0.5731・np-merged 0.6174 より低い、[#315 issuecomment-7267986729](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/315#issuecomment-7267986729)。A′-fp16 の値は [#317 issuecomment-7265148628](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7265148628)）。
  提出はまだ
- 最近マージした PR: #321（版 A の 5 組のバギングの分岐、既定は fold0）、#323（fold のバギングと順位の統合の調査）、
  #325（版 A の誤り分析）、#327（最終 2 本の選び方の規則の下書き）、#328（版 2 の事前登録）、#330（GLACIER の合成スペクトルによる拡張の調査）、#332（この節を TTP 方針に合わせた）、#334（照会 fold で分けたランカー CV の道具）
- 提出の記録（`kaggle competitions submissions`、12-01 22:0x JST に確認。11-30 以降の提出は #337 の 1 本（0.499）だけ）: 最良の Public は **0.511**（59069840、#312 TTP baseline の写し、自前の変更なし。それまでの最良は 0.495 の 58594647）。
  自前の部品を入れた診断提出は 0.449（58699228、#82 FPNet の差し替え）・0.435（58411499、#77 Engine 2 の自前表）・0.480（58492462、#127）、
  自前の最小の版は 0.247（59007905、#288）
- 検証は **アイデンティティ分離（分子が学習と重複しない）hold-out** を使う。
  パブリックLBの波（再ランによるスパーキング）を鵜呑みにしない。

## 公式記述

公式ページ（概要 / データ / 評価 / タイムライン / 賞金 / 規約）は
`docs/competition/` に取り込んでいる。公式情報は必ず原文（上リンク）を参照。

- `docs/competition/README.md` — 公式記述の取得方法・注意点
- `docs/competition/overview.md` — 概要・評価指標・タイムライン・賞金
- `docs/competition/data.md` — データ説明
- `docs/competition/rules.md` — 参加・提出ルール

## コンペの概要（要約）

- 植物・哺乳類・微生物などの天然物様試料中の低分子を、LC-MS/MS スペクトルから
  2D 構造（SMILES）として同定する。
- 分子あたり 1〜16 スペクトル（中央値 3）を 1 つの順位付きリストに集約する。
- 3 クラス（非明瞭性）: **1** 公開ライブラリ / **2** 既知だが公開スペクトルなし
  / **3** 完全新規（de-novo）。

## データ（要約）

| ファイル | 内容 |
|---|---|
| `train.parquet` | 約 250 万 MS/MS スペクトル、約 27.5 万種の構造 |
| `test.parquet` | 約 1,500 スペクトル、約 400 分子（1〜16 スペクトル/分子、中央値 3） |
| `sample_submission.csv` | 提出形式の参考例 |

- 試験は **Bruker timsTOF**、質量 157〜1,159 Da（中央値 348）。
- 提出は `submission.csv`（`molecule_id,smiles`、1 行 1 分子、最大 25 候補・セミコロン区切り）。

## リポジトリ構成

```
.
├── README.md
├── config.toml
├── .gitignore
├── scripts/download.sh      # データ取得
└── docs/competition/        # 公式記述（概要 / データ / 規約 / 取り込み方法）
    ├── README.md
    ├── overview.md
    ├── data.md
    └── rules.md
```

## クイックスタート

1. Kaggle CLI が認証済みであることを確認:
   ```bash
   kaggle auth check
   ```
2. データを取得（参加登録後に 1 回だけ）:
   ```bash
   bash scripts/download.sh
   ```
3. 提出用カーネル（Kaggle Notebook）で `submission.csv` を作成する。
   提出は必ず **Kaggle Notebooks** から（CPU/GPU 9h 以内・インターネットオフ）。

## 参考文献（他のKaggleコンペの構成）

- RSNA: `/Users/taichi/コンペティション/Kaggle/RSNA-Knee-Abnormality-Detection/`
- biohub: `/Users/taichi/コンペティション/Kaggle/biohub-cell-tracking/`

- 他参加者の手法: `docs/competition/sota.md`（gnshx / nghianguyen7171 / dmitriigluzdov ほか）
- 検証手法: `docs/competition/validation.md`（identity-disjoint folds / パネルベンチ）

## ライセンス

- このリポジトリのコードは MIT ライセンス（`LICENSE` を参照）。

---

*このリポジトリは他のKaggleコンペの構成と、他参加者の成果物に倣って整理しています。*
