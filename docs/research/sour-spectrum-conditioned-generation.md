# SOUR（arXiv 2612.12176）: 照会のスペクトルに合わせて合成データを選ぶ構造生成 — 読んだ範囲・規則との関係・凍結の後に測るとしたらの形

Issue #450（親 #3）。計画 2026-12-09 夕 項目 1（調査の項目）。**この文書では何も決めない・学習しない・事前登録しない・コードを実行しない。** 提出・Kaggle への push・GPU は 0。下の精度・件数・計算の量の数は、論文・README・公開コードの記述の値で、こちらでは再現していない。

略記: 「本文 §x（T:行）」の T は、PDF から取り出した文字のファイル `pdf_text.txt`（891 行）の行番号。`README.md:行` などは、(a) に書いたコミットのファイルの行番号。「照会」は、解釈する対象のスペクトル（論文の test query）。

## (a) 出典と読んだ範囲

- 論文: Hongxuan Liu, Mrunali Manjrekar, Runzhong Wang, Connor W. Coley「SOUR: Scaling Synthetic Data for Small Molecule Structure Elucidation via Train- and Test-Time Guidance」arXiv:2612.12176v1（cs.LG が主、q-bio.QM。published 2026-12-07T22:48:41Z。題名・著者・日付・版は arXiv API の応答 `arxiv_api.xml` から）
- 取得（2026-12-09 17:32〜17:34 JST、すべて HTTP 200。記録は `fetch_log.txt`）
  - `https://arxiv.org/pdf/2612.12176` → `2612.12176.pdf`（850,782 B、sha256 `ef2d85d7…e0ff`）
  - `https://export.arxiv.org/api/query?id_list=2612.12176` → `arxiv_api.xml`（sha256 `43810bdf…2613`）
  - GitHub `coleygroup/SOUR` の main の先頭コミット `c616e5cbebadb310c1d6b0e8653b32318f4ef864`（2026-12-09T04:46:13Z「Add the arXiv link and citation」。`gh_commit_main.json`）。木の一覧 125 項目（`gh_tree.json`、truncated = false）
  - そのコミットの `README.md`（13,643 B、sha256 `f0298dab…4745`）・`LICENSE.md`（1,154 B、`b23e5aac…4438`）・`NOTICE.md`（975 B、`f1ad10d4…f55c`）・`LICENSES/ms-pred.txt`（1,071 B、`611892e1…2d0c`。LICENSES/ の中はこの 1 ファイルだけ）
  - 同じコミットの blob 102 個のうち、画像 4・npz 2 と上の README.md・LICENSE.md・NOTICE.md を除く 93 ファイルも保存した（`repo/` の下。LICENSES/ms-pred.txt を含む。大きさと git の blob の sha が木の一覧と一致）
- **読んだもの**
  - 論文: PDF から取り出した文字の全部（要旨、§1〜§6、AI Use Statement、Reproducibility Statement、付録 A〜D。T:1-891）。参考文献の一覧（T:302-419）は目を通しただけ
  - コード: `README.md`・`LICENSE.md`・`NOTICE.md`・`LICENSES/ms-pred.txt`・`scripts/01_download.sh`〜`07_predict.sh`・`scripts/common.sh`・`configs/mist/canopus/phase1.yaml`・`phase2.yaml`・`configs/sour/pretrain.yaml`・`configs/sour/canopus/midtrain.yaml`・`posttrain.yaml`・`predict.yaml`・`pyproject.toml`・`environment.yml`・`src/sour/download.py` は全行。`src/sour/artifacts.json`・`src/mist/artifacts.json` は鍵の名前と項目の名前だけ（コードで数えた）
- **読んでいないもの**
  - 論文の図（文字の取り出しなので、図は説明文と図の中の文字の断片だけ）。表 2・3・5・6 は取り出しで列がずれた所があり、下の数は本文の文か README の表から取った
  - 取り出しの道具が行の途中で切った 2 か所の後ろ: §5.3 の「Encoder-side improvements」の段の終わり（T:238、「state-of-the-art exact-match accuracies amo」の後ろ）と、付録 A.2 の第 2 段の終わり（T:426、「validation checks confirm that encoder performance i」の後ろ）
  - コード: `src/` の下の Python（`src/sour/download.py` を除く。保存しただけ）・`configs/*/msg/` の yaml・`tests/`・`data/exclude_inchikey.csv`・画像・npz
  - 取得していないもの: Zenodo の 2 つの記録（README.md:256-263 が挙げる重み・合成データ・前処理済みデータ）、`coleygroup/MIST` と `ms-pred` と `datamol-io/safe` のリポジトリ、GLACIER の論文、SAFE-GPT のデータ、PubChem の `CID-SMILES.gz`
- 保存先（リポジトリの外）: `~/.hermes/profiles/massspec/workspace/casmi_daily/research_1209eve/sour/`

## (b) 手法の段（著者の記述。1 行ごとに出典）

段ごとに、照会のスペクトルの使い方を 3 つに分けて書く。【A】照会を見ない学習。【B】照会のスペクトルを推論の入力に使うが、重みは動かさない。【C】照会のスペクトル（または、それで選んだ合成データ・擬似ラベル）で重みを更新する。

### 全体

- 形は「スペクトル → 指紋（エンコーダ）→ 構造（デコーダ）」の 2 段。エンコーダは MIST、指紋は半径 2 の Morgan 4,096 ビット、順方向シミュレータは GLACIER、デコーダは SAFE の列を出す自己回帰の transformer（本文 §3 の冒頭・§4.1、T:107・T:161）
- 評価は MassSpecGym と NPLIB1 の公式の分割で、分子式が与えられる設定（本文 §5.1・付録 A.1、T:183・T:425）。test は NPLIB1 が 819 本、MassSpecGym が 17,556 本（付録 A.1、T:425）
- 照会は、スペクトル・分子式・付加イオン・測定の条件（衝突エネルギー、装置の種類）の組として扱う（本文 §3、T:107）
- 論文の文字に timsTOF・ion mobility の語は 0 件（`pdf_text.txt` を `tims`・`ion mobility` で検索）。query に依らない合成の設定に出る装置は Orbitrap と QTOF（付録 A.2・B.3、T:430・T:532）

### エンコーダの側（MIST^SOUR）

- 【A】GLACIER は各ベンチマークのラベル付きの学習分割だけで学習し、エンコーダの適応とデコーダの学習の間は固定（付録 A.3・本文 §5.1、T:435・T:184）
- 【A】PubChem のライブラリ P は約 1.04 億構造で、MassSpecGym と NPLIB1 の検証・test の構造（InChIKey の先頭 14 文字で照合）を先に除く（付録 A.2、T:426。`scripts/02_build_library.sh:3-6` は約 1.19 億構造を標準化し、質量順の約 60 GB の shard を書くと記す）
- 【A】学習の近傍 D_nbr: ラベル付きの学習分子ごとに、P から Tanimoto の近い構造を K_nbr 件（MassSpecGym 70・NPLIB1 291）取り、元のスペクトルの装置のまま 10〜50 eV の 5 条件で GLACIER に出させる（本文 §3.1 式 1・付録 A.2、T:109-112・T:430。`scripts/03_build_synthetic.sh:23-25`）。D_nbr は学習データだけに依り、test の前に 1 度作る（付録 D.5、T:880）
- 【C】照会の近傍 D_qry,spec: 照会ごとに、中性の前駆体質量の窓（MassSpecGym ±0.01 Da・NPLIB1 ±0.1 Da）に入る P の構造を、照会の付加イオンと装置で GLACIER に出させ、0.1 m/z の bin の cosine で照会のスペクトルに近い順に K_qry 件（64・2,048）取り、5 条件で出し直す（本文 §3.1 式 2・3・付録 A.2、T:114-122・T:426。`scripts/03_build_synthetic.sh:18-21` は「for every test query」と記し `--test-cache data/compact/$DS/test` を渡す。同 37-38 行は `--conditioning test_queries`）
- 【C】Phase 1: MIST No-aug. から始め、D_real（ラベル付きの学習）∪ D_nbr ∪ D_qry,spec で重みを更新して E_θ1 を得る（本文 §3.1 式 4・付録 B.2、T:124-131・T:467。`configs/mist/canopus/phase1.yaml:28` は `allow_test_conditioning: true`、同 30-32 行が `query` の源）
- 【C】Phase 2: E_θ1 が照会のスペクトルから出した指紋で、同じ質量の窓の構造を soft Tanimoto で並べ、スペクトルの順位と RRF（κ = 60）で合わせ、上位 10 件の指紋の medoid を照会の擬似ラベルにする。その後、（照会のスペクトル、擬似ラベル）の組とラベル付きの学習データで重みを更新して E_θ2 を得る（本文 §3.2 式 5・6・付録 B.2 式 12、T:136-152・T:519-523。`scripts/04_train_mist.sh:20-28` は test の cache を `--allow-test-input` で読み、`sour-pseudolabel` に `--test-cache` を渡す。`configs/mist/canopus/phase2.yaml:30-32` が `pseudolabels` の源）
- 【C】Phase 2 の学習の view は、どれも断片ピークを 1 本ずつ確率 0.7 で落とす（「Every training view independently drops each fragment peak with probability 0.7」付録 B.3、T:545。付録 B.1、T:461 は「on every view」。`configs/mist/canopus/phase2.yaml:17-18` は `spectrum_probability: 1.0`・`peak_drop_probability: 0.7`）。照会の view だけに限った操作ではない
- 著者の記述: 照会の正解の構造・指紋は、候補の並べ方・擬似ラベルの選び方・損失のどれにも使わない（本文 §3 の冒頭・付録 B.2、T:105・T:523。README.md:43 は「Both phases see the test spectra but not their labels」）
- 【C】単一照会の適応: 照会 1 本ごとに共有の土台から別々に微調整し、指紋を出したら更新した重みを捨てる（本文 §3.3・付録 B.4、T:154・T:550）。Phase 1 の更新は 128（MassSpecGym）・384（NPLIB1）回、Phase 2 は 16・96 回（付録 B.4 表 6、T:572・T:577）
- 学習の量（全照会をまとめる設定）: Phase 1 は 80,000（MassSpecGym）・30,000（NPLIB1）更新、Phase 2 は 500・400 更新。Phase 1 は bfloat16、Phase 2 は float32（両方のデータセットの値は付録 B.2、T:500（表 5）・T:514-515。NPLIB1 の 30,000・400 と精度は `configs/mist/canopus/phase1.yaml:55,59`・`phase2.yaml:49,53` にもある）
- エンコーダは 72.3M パラメータ（付録 B.1、T:452）

### デコーダの側

- 【A】事前学習: SAFE-GPT のデータ（約 11.7 億分子。検証・test の構造を除く）で、分子式と正しい指紋から SAFE の列を出す学習。スペクトルは使わない（本文 §4.1 式 7・付録 A.2・C.1、T:161-162・T:432-434・T:603）。デコーダは 2.08 億パラメータ・16 層・幅 1,024・文脈長 512（付録 C.1、T:603）
- 中間学習（mid-training）: SAFE-GPT から一様に取った 1 億分子で、指紋のビットを誤りの模型 Π で乱して学習する（本文 §4.2 式 8・9、T:164-168）。Π は、**適応の後のエンコーダ E_θ2** がラベル付きの学習スペクトルに出した予測から作り、検証スペクトルで較正する（本文 §4.2・図 3 の説明文・付録 C.1、T:164-167・T:97・T:603-607）。照会のスペクトルは入力にしないが、Π の元の E_θ2 は【C】で作ったもの
- 事後学習（post-training）: ラベル付きの学習の組 (y, x) に、x の指紋の近傍から誤った構造 x′ を取り、G(x′) と y のピークの一致・不一致から原子ごとの keep・edit の手がかりを作り、足した 2 ブロックと 308 個の feedback トークンだけを学習する。ほかの重みは凍結（本文 §4.3 式 10・付録 C.2、T:170-174・T:660-673）。接頭の指紋は学習スペクトルに対するエンコーダの予測で、`scripts/06_train_decoder.sh:23-26` は適応の後の `mist_${DS}_sour.ckpt` を渡す
- 学習の量: 事前学習 500,000 更新 × 全体 batch 1,920（6 GPU）、中間学習 78,125 更新 × 1,280（4 GPU）、事後学習 12,000（MassSpecGym）・8,000（NPLIB1）更新 × 128（4 GPU）（付録 C.1 表 7 と直後の段、T:646-658）。修正の組は 1,648,746（MassSpecGym）・1,030,051（NPLIB1）（付録 C.2、T:662-666）
- 表 7 の事前学習は「per-device batch 64・accumulation 5」（T:649-650）、`configs/sour/pretrain.yaml:11-12` は `per_device_train_batch_size: 40`・`global_batch_size: 1920`。1 GPU あたりの数が論文と設定ファイルで違う（全体 batch 1,920 は同じ。論文の側は T:651）

### 推論

- 【B】SOUR-base: beam 50・新しいトークン最大 256 で候補を出し、分子式が一致する候補を、予測した指紋との近さで並べる（付録 C.3、T:675。README.md:54-55。`configs/sour/canopus/predict.yaml:8`）
- 【B】SOUR-full: 上位 8 候補を GLACIER に出させて照会のスペクトルと比べ、親ごとに beam 8 の修正を 1 回出し、元の候補と合わせて式 16（beam の順位・スペクトルの Jensen–Shannon 距離・指紋の距離・修正の定数）で並べる。デコーダの重みは推論の間は固定（本文 §4.4・付録 C.3 式 16、T:178-179・T:675-681。`configs/sour/canopus/predict.yaml:9-10`）
- 式 16 の重み (w_spec, w_fp, b_rev) は検証スペクトルで選んだ値で、MassSpecGym (0.2, 2.0, 0)・NPLIB1 (0.5, 0.5, −0.05)（付録 C.3、T:681）

### 著者の値（再現していない）

- 指紋の平均 Tanimoto: MIST No-aug. 0.468（NPLIB1）・0.264（MassSpecGym）→ MIST^SOUR 0.606・0.527（本文 §5.2 表 1、T:192-201）。README.md:67 の No-aug. は 0.459・0.262 で、論文の表 1 と違う（どちらが正しいかは確かめていない。開いたのはこの 2 か所だけ）
- 合成データの量との関係（MassSpecGym）: 無作為の合成は 500 万組で 0.328 が最大、1,000 万組で 0.291 に下がる。照会に合わせた Phase 1 は 500 万組で 0.441、Phase 2 を足して 0.507（付録 D.1.1 表 8、T:691-695・T:731-732）
- de novo の top-1（分子式あり）: SOUR-full ＋ MIST^SOUR は NPLIB1 27.35%・MassSpecGym 17.98%（README.md:101、本文 §5.3、T:270）
- エンコーダを照会に依らない MIST 2M/4M-aug. にした行: SOUR-base 14.77%・10.87%、SOUR-full 18.32%・11.67%（README.md:94-95、本文 §5.3、T:238）。この行のデコーダも、MIST^SOUR の行と同じデータセットごとのデコーダ（付録 A.4、T:448）。中間学習の Π は E_θ2 から作る（本文 §4.2、T:164-167）ので、この行もデコーダの側は E_θ2 に依る
- 修正と並べ替えの切り分け（MIST^SOUR）: NPLIB1 は base 23.20 → 並べ替えだけ 25.64 → 修正だけ 25.15 → 両方 27.35。MassSpecGym は 17.09 → 16.75 → 17.77 → 17.98。2 回目の修正の上乗せは top-1 で 0（付録 D.3 表 11、T:836）
- 正解の構造と Phase 1 の合成データの構造の最大の類似度で分けた SOUR-base の top-1（MassSpecGym）: 0.5 未満 0.2%、0.5〜0.7 が 3.9%、0.7〜0.9 が 14.4%、0.9 以上 36.5%（付録 D.1.3 表 9、T:807）
- 著者の注意: この増強は test の構造に似たラベルなしの構造を使うことから利益を得る。test の構造そのものは除いてある（本文 §6、T:292）
- 計算の量（著者の見積もり、NVIDIA RTX PRO 6000 Blackwell が基準）: エンコーダの Phase 1・2 の学習は NPLIB1 1.2742 GPU 時間・MassSpecGym 3.4221 GPU 時間。照会に合わせた合成スペクトルは 7,654,065 本・2,538,635 本。test 1 本あたりの合計は 14.11 秒・4.41 秒（付録 D.5、T:866-891）
- デコーダの学習の所要時間は、付録 C・D.5 の文字に見当たらない（T:603-681・T:865-891 を読んだ。更新の回数と GPU の台数だけがある）
- D_nbr だけ（照会の近傍なし）で学習したエンコーダの値は、読んだ文字に見当たらない（表 1・2・8 と付録 D.1.2 を確かめた。T:186-201・T:208-234・T:717-732・T:736-798）
- 正解の構造がライブラリ P に残る条件での値は、読んだ文字に見当たらない（付録 A.2 は検証・test の構造を P から先に除くと記す。T:426）

## (c) この競技の規則との関係（`docs/research/rules-and-deps.md` の文のとおり。新しい解釈は足さない）

行番号は origin/main `3106075` の `docs/research/rules-and-deps.md`（316 行）で確かめた。

- 隠れテストのスペクトルは、再実行のときにだけノートに渡る（rules-and-deps.md:66-68。Data ページの文と、主催者の確認 756064 id 3553096）
- 主催者の回答: 「Yes, automated, unsupervised processing across test spectra at inference time is allowed.」（rules-and-deps.md:71。752297、id 3544964）。同じ形を問うた 751373 への「yes its allowed」（rules-and-deps.md:73）
- **書いていないこと**: 「推論のときに test のスペクトルだけでモデルの重みや埋め込みを更新すること（test-time adaptation）」（rules-and-deps.md:77）。この点は 748882 で質問が出ていて、「取った 135 件の話題の主催者のコメント 112 件に、この点への答えは無い」（rules-and-deps.md:78。その後に増えた話題は、このカードでは開いていない）。「だから『可』とは書かない。#195 C2 の条件（A6 で可と確かめられたときだけ候補にする）に照らすと、**今は候補にしない**」（rules-and-deps.md:79）
- 擬似ラベル: 名指しした文は「上の 3 ページにも 135 件の話題の主催者のコメントにも無い」。「unsupervised processing」に入るかは「**解釈になるので決めない**」（rules-and-deps.md:80。範囲は同じ文書を書いた時点のもの）
- SOUR の段との対応: (b) の【C】の段（D_real ∪ D_nbr ∪ D_qry,spec で学習する Phase 1〈本文 §3.1、T:122・付録 B.2、T:467。照会に依るのは D_qry,spec で、D_nbr は学習データだけに依る・付録 D.5、T:880〉、擬似ラベルで学習する Phase 2、単一照会の適応）は、照会のスペクトルに依って重みを更新する（段の中身の出典は (b) の各行）。**当てはめ（推論）**: これを rules-and-deps.md:77 の「書いていないこと」（test-time adaptation）の側に置く。著者も自分の手法を test-time adaptation・test-time training と呼ぶ（本文 §1・§2、T:36・T:79）。ただし rules-and-deps.md:77 の文は「test のスペクトル**だけ**で」で、SOUR の Phase 1 は照会で選んだ合成データ（D_qry,spec）・学習の近傍の合成データ（D_nbr）・ラベル付きの学習データで（式 4 の前、T:122）、Phase 2 は擬似ラベルを付けた照会とラベル付きの学習データで（式 6、T:145-150）学習するので、文字どおりには同じ形ではない。Phase 2 は rules-and-deps.md:80 の擬似ラベルにも当たる（同じく当てはめ）
- この当てはめの下で、【C】の段は rules-and-deps.md:79 の文のとおり**今は候補にしない**（慎重な側に置いた扱い。主催者の回答で決まるまで動かさない）
- 読み（推論。決定ではない）: 隠れテストは再実行のときにだけ渡る（rules-and-deps.md:66-68）ので、【C】の段をこの競技で動かす形は、合成データの生成とエンコーダの学習をノートの再実行の中で行う形になる。論文どおりに組む場合は、E_θ2 から作る誤りの模型 Π の作り直し・デコーダの中間学習（78,125 更新 × 1,280、4 GPU。付録 C.1、T:646-658）・事後学習（接頭の指紋が E_θ2 の予測。`scripts/06_train_decoder.sh:23-26`）も E_θ2 の後に来る（本文 §4.2、T:164-167。README.md:51）。その所要時間は測っていない
- 【B】の段（重みを動かさない推論時の修正と並べ替え、本文 §4.4、T:178-179）が rules-and-deps.md のどの文に当たるかは、この文書では決めない
- 公開の重みについて: 公開の MIST^SOUR の重みは、MassSpecGym と NPLIB1 の test のスペクトルで Phase 1・2 を行ったもの（README.md:269-270・`scripts/04_train_mist.sh:20-28`）。この競技のデータに対する値は論文にも README にも無い（論文の評価はこの 2 つのベンチマークだけ。本文 §5.1、T:183）
- 再現性とライセンスの条文は rules-and-deps.md:85-89（2.5.a.1・2.5.a.3・2.5.b・2.8.a.1・3.6.c）。SOUR がこれらに当たるかの判定は、この文書ではしない（確かめられた範囲は (d)）
- GLACIER をこの競技で使ってよいかの主催者への問い（765989）の状態は、このカードでは開いていない（report_2026-12-09_eve.md 106 行は「未回答」と渡している。未確認のまま写した）

## (d) ライセンスと再現性で確かめられた範囲

- `LICENSE.md:1-4`: MIT License。著作権の行は 2 つ（2026 Hongxuan Liu, Mrunali Manjrekar, Runzhong Wang, Connor W. Coley と、2022 Samuel Goldman）
- GitHub の API の表示: license.spdx_id = MIT、created_at 2026-12-07T22:01:48Z、pushed_at 2026-12-09T04:46:15Z（`gh_repo.json`）
- `pyproject.toml:11,14`: license は `LICENSE.md` のファイル、分類子は `License :: OSI Approved :: MIT License`
- `NOTICE.md:3-7`: `src/mist/` は coleygroup/MIST の MIST の実装で、MIT の samgoldman97/mist の上に作られ、その著作権の表示は LICENSE.md に残してある、と記す
- `NOTICE.md:9-11`: `src/mist/glacier/` の GLACIER の推論コードは ms-pred から派生し、その著作権と MIT の文を `LICENSES/ms-pred.txt` に写した、と記す。`LICENSES/ms-pred.txt:1-3` は「MIT License」「Copyright (c) 2023 Samuel Goldman」
- `NOTICE.md:13-14`: デコーダは datamol-io/safe の SAFE の表現と、SAFE-GPT の tokenizer とコーパスを使う、と記す。**SAFE と SAFE-GPT のライセンスは NOTICE.md にも LICENSES/ にも書かれていない**（LICENSES/ は ms-pred.txt の 1 ファイルだけ。`gh_tree.json`）
- 合成データの生成・修正の組・SOUR-full には、公開の ms-pred の版 `708148c` と、その DGL・PyTorch Geometric の依存が要る、と README.md:144-152 は記す
- 再学習の手順は `scripts/02`〜`06` の順で、`scripts/01` のダウンロードだけで `scripts/07`（推論）は動く、と README.md:175-178 は記す。乱数の種は設定ファイルにある（`configs/mist/canopus/phase1.yaml:1`・`phase2.yaml:1`・`configs/sour/pretrain.yaml:2`）
- 公開物の一覧（README.md:265-273）: Phase 1 の合成スペクトル（照会の近傍・学習の近傍）、Phase 1 の後と Phase 2 の後のエンコーダ、事前学習・中間学習・事後学習のデコーダ。`src/sour/artifacts.json` は 13 項目で、鍵は description・filename・sha256・url・zenodo_doi の 5 つ（ライセンスの鍵は無い。コードで数えた）
- **未確認（「規則の条文を満たす」とは書かない）**
  - Zenodo の 2 つの記録（重み・合成データ・前処理済みデータ）のライセンス: 記録のページを開いていない。README.md:256-263 と `artifacts.json` にライセンスの記述は無い
  - 事前学習のデータの出どころ: 論文は SAFE-GPT（datamol-io/safe-gpt v2）が ZINC20 と UniChem を集めたものと記す（付録 A.2、T:432-434）。SAFE-GPT・ZINC20・UniChem の利用条件は開いていない
  - PubChem の `CID-SMILES.gz`（`scripts/02_build_library.sh:12-13`）の利用条件、MassSpecGym と NPLIB1 のデータのライセンス: 開いていない
  - coleygroup/MIST・ms-pred・datamol-io/safe のリポジトリそのもののライセンスの表示: 開いていない（確かめたのは SOUR のリポジトリに写された文だけ）
  - `src/` の下の Python のファイルごとの著作権の表示: 読んでいない（`grep -i license` で当たったのは `src/mist/glacier/model.py:3` の「Derived from the MIT-licensed ms-pred implementation. See NOTICE.md.」の 1 行）
  - 公開の重みを使わず自前で学習し直したときに、論文の値が再現するか: 実行していない

## (e) 採否

- **凍結（12/12 00:00 JST）の前は採らない。理由は規則の灰色と日程。**（計画 2026-12-09 夕 項目 1 の文。元は report_2026-12-09_eve.md 108 行「採否 = 凍結前は不採。理由は規則の灰色と日程」）
- 規則の灰色: (c) のとおり、【C】の段を rules-and-deps.md:77-80 の「書いていないこと」の側に置く（**当てはめ（推論）**。(c) 節の「SOUR の段との対応」の行）。この当てはめの下で、同 79 行の文のとおり今は候補にしない
- 日程にかかわる規模（著者の値。所要時間は**測っていない**）
  - デコーダの事前学習: 約 11.7 億分子のコーパスから 9.6 億回の提示（500,000 更新 × 1,920）、6 GPU（付録 C.1 表 7 と直後の段、T:646-658。README.md:50）
  - 中間学習: 1 億分子・78,125 更新 × 1,280、4 GPU（付録 C.1、T:646-658。README.md:51）
  - PubChem のライブラリ: 約 1.19 億構造の標準化・約 60 GB（`scripts/02_build_library.sh:3-6`）
  - Phase 1 の合成スペクトル: MassSpecGym 500 万本（照会 2,538,635 ＋ 学習の近傍 2,461,365）、NPLIB1 13,205,630 本（照会 7,654,065 ＋ 学習の近傍 5,551,565）（付録 A.2、T:430。照会の 7,654,065 は付録 D.5、T:880 と README.md:267）
  - この Mac や Kaggle の GPU での所要時間、ms-pred の DGL の依存がこの Mac で動くかは、測っていない・試していない
- 公開の重みは MassSpecGym と NPLIB1 向けで、この競技のデータへ移した値は論文にも README にも無い（(c) の「公開の重みについて」の行）

## (f) 凍結の後に測るとしたらの形（効果の見込みは書かない。何も測っていない）

- 対象は【A】の部品（照会を見ずに学習したもの）を、重みを動かさない推論で使う形に限る。【C】（照会ごとの適応・照会の近傍での学習・擬似ラベル）は、(c) の点（rules-and-deps.md:77-80 の「書いていないこと」）が主催者の回答で解けるまで測らない（計画 2026-12-09 夕 項目 1 の決まり）
- 注意（(b) から）: 論文のデコーダの中間学習の Π と事後学習の接頭の指紋は、適応の後の E_θ2 から作られている（本文 §4.2、T:164-167。`scripts/06_train_decoder.sh:23-26`）。【A】だけで組む場合は、Π と接頭の指紋を照会に依らないエンコーダから作り直す形になる（その形の値は論文に無い。T:448 の行も E_θ2 由来のデコーダ）
- 生成器は候補の源なので、#369 CH2 と同じ形で測る（`c3-ch2-edit-reach.md:26` の C1・C2 の形）
  - v3_c2（正解を候補から除いた集合）で、正解への到達率と順位
  - v3_c1（正解を残した集合）で、生成器の候補を既存の候補に足したことによる順位の悪化（C1 の害）
- 採否の規則は既存のものを使う: 4 集合 v3_c1・v3_c2・enveda_v1・v3_c2n のすべてで（新 − 対照）の 95% CI 下限 ≥ −0.02、かつ 1 つ以上で下限 > 0（`glacier-iceberg-provenance.md:99`）
- 答えの出所 × 参照の有無の全組み合わせを別々に出す: v3_c1（正解はプールにある・正解の参照は他の装置だけに残る）、v3_c2（正解がプールに無い）、enveda_v1（正解の参照を隠した集合）、v3_c2n（正解はプールにある・参照なし）（定義は `diagnostic-reporters.md:104` の文）
- 事前登録に書くこと（ここでは項目だけ）
  - 検出の見込み: 動く照会の割合 × 偏り × 動きの大きさを、区間の幅と比べる（lessons.md の L62）
  - fold-safe: 学習に v3 の正解と fold 0 を入れない。全 train で学習した版は v3 に使わない（`spectral-degradation-aug.md:108` と同じ決まり）
- どの対照に対して値が動くかは、測っていないので書かない
