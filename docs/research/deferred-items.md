# 見送るものの記録（#195 C5）: de novo の生成・SIRIUS / CSI:FingerID の持ち込み（2026-11-29 夕）

Issue #195 の C5（親 #3）。計画は `plan_2026-11-29_eve.md` の項目 7（カード t_03ff482c）。**この作業では読むだけで、測定・学習・提出・GPU はどれも行っていない。**

C5 の文言: 「de novo の生成、SIRIUS / CSI:FingerID の持ち込み（オフラインで動くか、ライセンス）は、A4・A6 の結果を付けて『見送る / やる』を 1 行で記録する」。A4 = `headroom.md`、A6 = `rules-and-deps.md`。

印の意味（`rules-and-deps.md` と同じ）:
- **確認**: 原文（投稿・ページ・Issue のコメント）をこの作業（2026-11-29 20:4x〜20:5x JST）で開いて読んだ
- **文書**: リポジトリの既存の文書に「確認」として書かれているが、この作業では原文を開き直していない
- **主張**: 出典にそう書いてあるが、こちらでは再現していない
- **未確認**: 確かめていない、または推測

ディスカッションの出典は `https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/<話題>` で、「話題 / コメント id」と書く。投稿・コメントの日付は UTC（GitHub のコメントも UTC）。

## 1. 判断（1 行ずつ）

1. **SIRIUS の持ち込み（ソフト本体。断片木・ZODIAC・COSMIC など SIRIUS に入った機能も含めるのはこちらの読み）: 見送る。** 主催者が名指しで不可にした（751373 / 3543071、David Healey 2026-10-22「SIRIUS / CSI:FingerID: correct, not allowed」、**確認**）。加えて SIRIUS 4 は GPL v3 の Java（`train-independent-evidence.md` §1.6、**文書**）で、提出は「Internet access disabled」（Overview の Code Requirements、**確認**）。考え方（断片木の点）に近いものは自前のコードで既に持っている（`metfrag_lite`・`mf_int_cov`、`ranker-input-features.md` C3 の行「近いものは既にある」、**文書**）ので、持ち込みとしてやることは無い。
2. **CSI:FingerID の重み・指紋予測（web サービスを含む）: 見送る。** 同じ答え（751373 / 3543071、**確認**）。質問の本文が理由として「the training set isn't fully public and may include NIST」と書き、主催者は「correct」と返している（751373 の本文、**確認**）。NIST を使った・NIST で学習した解は失格（744470 / 3530300、`rules-and-deps.md` §1(a)、**文書**）。web サービスは採点の環境（ネット無し、**確認**）では使えない。学習データの範囲そのものは**未確認**。
3. **公開の de novo 生成器（FRIGID・DiffMS など）を候補源に足すこと: 見送る（規則の上では、公式の FRIGID は可。DiffMS は一般則〈学習コードと許されたデータ〉次第で未確認）。** 規則: 公式の FRIGID の重みは学習コードと許されたデータを示せば可（746430 / 3538189 と 748882 / 3538202、Marie Killian 2026-10-13、**確認**）。DiffMS の重みへの主催者の答えは無い（750444 はコメント 0 件、**確認**）。見送る理由は期待値: A4 で「どちらの窓にも無い（i-c、de novo が要る）」区分の上限は 0.0355・見込み「低」・10 日・0.0001 /日で 7 区分の最下位（`headroom.md` §3 の 7 番、**文書**）。FRIGID の Top-1 は改めた値で NPLIB1 14%・MSG 9%（`public-lineage-frigid-alignability.md` §3.3、**文書**）で、GPU が要る（同じ文書、base 6.58 秒/スペクトル、Ada、**文書**）。締切 12/14 まで 15 日で、10 日の見積もりは他の区分を止めないと入らない（こちらの判断）。
4. **自前の類似体の編集による生成（analog-edit、組成式を保つ 1 段の編集）: 見送る（2026-11-03 UTC に却下済み）。** リーク無しの fold-0 ロジットで、正解に届く 50.5%・編集だけのクラス 3 の MRR 0.073（1 位 3.5%）、損益分岐はクラス 3 の割合 65%（np_v2）/ 83%（enveda_v1）で不採用（#18 のコメント https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/18#issuecomment-6607519289 、PR #19、**確認**）。届いても FPNet が位置異性体を分けられず順位で点にならない、が原因（同じコメント、**確認**）。
5. **許された構造の集合に変換規則を掛けて作る派生物の表（オフラインの列挙、または推論の中での列挙）: 見送る（規則の上では可）。** 主催者 761952 / 3560893（Marie Killian 2026-11-28）: この方法で検索用の DB を作るのは可（オフラインでも推論の中でも）、クラス 3 の見つけ方に追加の制限は無く、クラスの分類は分析用で採点に影響しない（**確認**。A6 の取得〈11/24〉より後に出た答え）。見送る理由は 4 からの類推（**未確認**。4 は組成式を保つ編集で、5 の変換規則は分子式が変わるものを含むので、4 の数はそのまま当てはまらない）。参加者の報告でも、65 個の生体変換の規則・2 段までで正解の生成 46%、クラス 3 の MRR 0.080、クラス 3 を 20% と仮定して +0.004〜+0.010（753400 の本文、blaise yonga 2026-10-28、**主張**）。
6. **非公開の de novo の部品（heliosli の `casmi26-denovo-v3` など、公開ノートの 2 位への差し込み）: 見送る。** `kaggle datasets files` が 403 で非公開、生成コードが見つからない（`top-notebooks-2026-11-12.md`、**文書**）。主催者の条件（学習コードと許されたデータ、748882 / 3538202、**確認**）を満たせない。

### 「やる」側に回すもの（C5 から出るもの）
- 無し。ただし次の **新しい根拠** が出たときだけ、事前登録から 3・5 をやり直す（`schedule.md` 7 番の「新しい根拠が出たときだけ事前登録から」を引き継ぐ）:
  - 並べ替えの側が、プールの中の同じ分子式の異性体（v3 の異性体の集合）で 1 位を大きく上げた（4 の原因は「届いても並ばない」なので、並べ替えが先）
  - 隠れテストのクラス 3 の割合についての主催者の数（今は「公開・非公開の両方に 3 クラスとも入る」だけ、748882 / 3538202 の C.、**確認**）

## 2. A4・A6 の結果との対応（C5 の文言どおり）
- A4（`headroom.md` §3）: de novo が要る区分（i-c）は 7 区分の最下位（上限 0.0355、0.0001 /日、**文書**）→ 3・5 の見送りの根拠
- A6（`rules-and-deps.md` §1(a)）: SIRIUS / CSI:FingerID は名指しで不可、FRIGID の公式の重みは条件つきで可（**文書**。この作業で 751373・748882 の原文を開いて**確認**し直した）→ 1・2 は規則で見送り、3 は規則ではなく期待値で見送り
- A6 の後に出た答え: 761952 / 3560893（11/28、**確認**）→ 5 を規則の上で可と書き直した（A6 の文書には入っていない。A6 の文書は直さない）

## 3. 読んだもの（2026-11-29 20:4x〜20:5x JST）
- `kaggle competitions topics show <slug>/<id> --format json --page-size 200`（4 秒おき）: 751373・761105・748882・750330・761952・751300・750401・746430・742274・741815。742274 の主催者の答え 3527095 は「Class 3 is absent from both PubChem and COCONUT.」（**確認**）。本文が要る 751373・761952・750401 は JSON と表の形（`--format` なし）の両方、753400・750444 は表の形だけで取った
- 題の一覧: `kaggle competitions topics list --csv -p 1..11`（10 ページ・188 件。11 ページ目は 0 件）。題に sirius・csi・de novo・generat・frigid・class 3・novel・diffms を含むものは上の話題と、741659・753363・752234・754292・753900・753662・756893・755089（題だけ確かめた。SIRIUS / de novo の可否に関わるものは上で開いた分）
- Overview のページ（web 抽出）: Code Requirements の「Internet access disabled」「Freely & publicly available external data is allowed, including pre-trained models」
- リポジトリ: `rules-and-deps.md`、`headroom.md`、`schedule.md`、`public-lineage-frigid-alignability.md`、`train-independent-evidence.md`、`ranker-input-features.md`、`top-notebooks-2026-11-12.md`、Issue #18 のコメント、PR #19 の本文、#195 の本文の C5

**読んでいないもの**: Code Competition FAQ、SIRIUS / CSI:FingerID の利用規約と学習データの一覧（2 の「学習データの範囲」は未確認のまま）、DiffMS・MSNovelist の論文と重みのライセンス、741659・753363 などの本文（題だけ）。
