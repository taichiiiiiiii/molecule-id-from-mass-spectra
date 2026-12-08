# 最終 2 本の選び方・提出の枠・凍結日の事前登録（#195 B4・B12、#365、2026-12-02 夕）

この文書では次のことをしない。

- 最終 2 本を決めること（12/12 にオーナーに聞く、§8）
- 提出・Kaggle への push（オーナー 12/01）
- 何かを測ること

11/29 の下書き `final-two-selection.md`（#326）を、11/29 の方針替えに合わせて置き換える。下書きは記録として残すが、選ぶときにはこの文書を使う。

## 0. 守る決まり（出典）

- **Public で選ばない。** Public は「壊れていないか（−0.08 より悪くないか）」の確認だけに使う（オーナー 11/22、#177 issuecomment-7076729341）。候補どうしの Public を比べて選ばない。順位を守るための出し直しもしない
- **最終 2 本の形**
  - 11/22 の決定 1（#177 issuecomment-7069159347）: 「床（写し、再現性の要件は満たさない見込み）＋再現できる枠」
  - 11/26 の決定 3（#195 issuecomment-7167762956）: 2 本目は (b)。自前の構成を目指し、12/7 の時点で間に合わなければ写しに戻る
- **最終 2 本の確定はオーナーに聞く**（11/26 の決定 6 の例外）。この文書の規則で出すのは推奨だけ
- **方針**（11/29、#177 issuecomment-7242063711・7242084122・7242323316）
  - baseline は TTP（#312）
  - 自前で差をつけるのは、Engine 1 の FPNet と LightGBM を組で替えた版 1（#317）と、その上の族（#352）
- **採否の規則は照会 fold CV**（README の「方針」、#317 issuecomment-7242541537）
  - 規則: 組 c1・c2・c3 のすべてで 95% 区間の下限 ≥ −0.02、かつ 1 つ以上で下限 > 0
  - 照会構造の sid 単位の paired bootstrap、2,000 回、seed 0
  - 出典: #352 issuecomment-7339911264、オーナー 11/26 の決定 4
  - v3（v3_c1・v3_c2）では採否を決めない。版 1 の FPNet A′ は照会 fold だけを外した train で学習していて、v3 の正解を見ているため
- 規則の本文の決まり（Kaggle Rules、2026-12-02 に再取得）
  - 2.2.a: 1 日 5 回まで
  - 2.2.b: 最終は 2 本まで
  - 3.18.c: 選ばなければ Kaggle が自動で選ぶ。自動の選び方の基準は規則に書かれていない
  - 締切: 2026-12-14 23:59 UTC（= 12/15 08:59 JST）
- 再現性の判定の決め方は `rules-and-deps.md` §2.1 のまま（可 / 可〈条件つき〉/ 危険〈説明だけ〉/ 危険〈不可〉）
  - 片方が失格になっても、もう片方は残る（753502 id 3558037）
  - 順位は規則に合う提出だけで決まる

## 1. 候補と再現性の状態

部品の番号は `lineage-reproducibility.md` §2 と `rules-and-deps.md` §2.2 のものを使う。F は凍結パイプライン（`FROZEN_SHA256` `d1e757c2…`）。「未確認」は、この文書の作業で確かめていないもの。

| 候補 | 中身 | 提出 | 再現性（出典） |
|---|---|---|---|
| **T: TTP baseline の写し** | `taichiiiii/casmi26-ttp-baseline` v1。kozykappa の原本とバイト一致（#312） | 59069840、COMPLETE（#312 issuecomment-7250497679） | **危険（不可）**。内訳は下 |
| **V1: 版 1** | T の Engine 1 の推論バンクを自前の A′-fp16 に、ランカー `ranker_v4b.pkl` を A′ の出力で学び直した自前の 4 本に替えたもの。版 1a、4 シャード（#317 issuecomment-7339911859） | 未提出。ノートは PR #318（draft、ランカーの sha256 は PENDING） | **危険（不可）**。T から 1・2 を除いただけ。内訳は下 |
| **V1+: 版 1 ＋族 ownsc** | V1 の段 3 に族 `ownsc` の 3 列を足したもの（163 列、#352） | 未提出 | V1 と同じ。それに ownsc の部品の条件が足される（下） |
| **V2: 版 2**（参考） | 工夫した自前 FPNet（#315、`fpnet-v2-prereg.md`）。12/7 の打ち切りまでに照会 fold CV で採用になったときだけ候補になる | 未提出 | V1 と同じ形 |
| **S: score+prior**（自前の縮小版、#37） | fold-safe FPNet ＋ v2 プール ＋ 文献 prior。学習した並べ替えは持たない | 58119572、COMPLETE | **可**（`schedule.md` §4.2: 17・6・7・16）。ただし、提出したノートのコードがリポジトリのどの commit か（`--emit score_prior`、c86647d）は未確認。12/11 23:59 JST までに突き合わせる。**12/03 追記**: 突き合わせ済み（版 4 ＝ c86647d）。S も 764288 が名指ししたデータセット 2 件を読む（§1.1） |

T・V1 の依存の内訳。

- **F から引き継ぐもの**（`rules-and-deps.md` §2.2）
  - **危険（不可）**: 8 `rank_train.npz`、9 `sim_rank_rows_nofp.npz`
    - どちらも Engine 2 が読む。主催者は名指しの質問に一般の規則（再現できない中間物は不可）で答えている: 754292 id 3550245、756893 id 3553098
  - **危険（説明だけ）**: 11a〜c（Engine 2 の候補バンク）、19（外部参照スペクトル）
  - **未確認**: S1（hengck23 の DreaMS の埋め）
  - **可（条件つき）**
    - T: 1・2・3B・4・5・10（10 は 12/03 に §1.1 で見直し）
    - V1: 3B（FPNet B）・4（fe_D）・5（fe_v4 の表）・10（10 は 12/03 に §1.1 で見直し）。model views の fe_A・fe_B・fe_D は作者のまま（#317 本文 §3）
- **TTP で足された後段**（#312 本文の段の表と「学習コードが公開されているか」の表から）
  - **危険（不可）**
    - taeyangg4/casmi26-extlib-gnps-full
    - taeyangg4/casmi26-fr3to25-clean（入力 6 つのうち 3 つが見つからない）
    - 出典: `rules-and-deps.md` §2.3 の C1 の行（0.495 の写しと同じデータセット）
  - **危険（説明だけ）**: 22 samartalwar massbankharmonized（CC-BY-NC-SA-4.0）
  - **生成コードが見つからない**（#312 本文の表。A6 の点検は未実施なので、判定は未確認）
    - bgunshui/casmi26-scorer-v2-model
    - ishankarnick/casmi-scorer-x1full
    - ishankarnick/casmi26-vt0、ishankarnick/casmi26-vtlp
      - **12/04 夜 更新**: 12/01 に生成・学習のコード `ishankarnick/casmi26-vt-training-code`（MIT）が公開されていた。作者が書いた再現の穴がある。判定は未確認のまま（§8.4）
  - **可（条件つき）**: 20 popwenman scorer-train-v80（版の記録が要る、3545025）
  - **可**: 17 fold-safe FPNet、18 sanpier v1、16 文献 prior
  - **未確認**: sanpier catalogue-experiment-saner の combiner。#312 は「learned.py / ranking.py が同梱」と書くが、学習の入力は確かめていない
  - 後段の rr8・APRIOR・NPX は、ノートに埋め込みか、ノートの中で学習する（#312）。rr8 の埋め込みの重みの学習コードは未確認
  - **未確認**: NPX・E180X が読む dmitriigluzdov の natural-product-knowledge-table（外部参照スペクトルの部分は 19 で「説明だけ」。それ以外の表の部分）と natural-product-panel-benchmark
  - **未確認**: VT の段（セル 23）が読む `ranker_0.pkl` の出どころ
    - **12/04 夜 追記**: glob は `casmi26-v3-models/**/ranker_0.pkl`（§8.4）。どの写しが当たるかは未追跡
- **V1 で自前になる部品**（規則の上は「自前の公開コード＋許可データ」で作り直したもの。745072 id 3545813）
  - A′-fp16
    - 学習は TC `06_train_fpnet.py` のまま。精度だけ fp16 ＋ GradScaler に替えた（#317 issuecomment-7253114965）
    - 生成器は PR #343（draft）
    - 重みの sha256 は `b0789970…da0b8`（issuecomment-7261663884）
  - 段 1
    - k0・k1 は Kaggle で回した。生成器は PR #339（draft）
    - 入力の spec-cache は「可（条件つき）」（`rules-and-deps.md` §2.3 の C4）
  - 段 2・段 3
    - 段 2 は Kaggle（k0・k1 のカーネルの中）、段 3 は手元で回す
    - 段 3 の CV・全体の学習の包みは、いまは `workspace/casmi_daily/pollers/` にあり、**リポジトリの外**
  - 提出ノートの生成器: PR #318（draft）
- **ownsc で足される条件**（#352）
  - 照会 fold のスコアラー foldq（sha256 `641bba0e…`）の学習コード: PR #353（draft）
  - 族の作り方: `ownsc_family.py`

**読み**

- いまある候補のうち、再現性で「危険」が 1 つも無いのは S だけ（**12/03 訂正**: `rules-and-deps.md` §2.1 の判定で「危険」の行を持たないのは S だけ、が正しい。S も 764288 が名指しした attributed-v4g・pubchem-tier を読む。§1.1）
- T・V1・V1+・V2 は、F の 8・9 と、TTP の extlib-gnps-full・FR 3-25 を共通に持つ。V1 にしても、この危険は減らない（替えるのは Engine 1 の 1・2 だけ）
- そのため、T と V1 系統は**同じ理由で同時に失格になりうる**

### 1.1 12/03 昼の見直し（主催者への質問 764288 と S の実行経路、#365）

上の表と「読み」は 12/02 夕に書いたもの。12/02 20:02Z に参加者の質問 764288（Edwin Hauwert、「Provenance & Reproducibility of Widely-Used Third-Party Datasets」）が出て、次の 6 データセットを名指しした（主催者の回答は 12/03 12:15 JST の時点で 0 件。`kaggle competitions topics show enveda-CASMI26-molecule-id-mass-spectra/764288`）。

- prvsiyan/casmi26-ranker-features（`rules-and-deps.md` §2.2 の行 8）
- prvsiyan/casmi26-fp-models-v2（行 10）
- megayak/casmi26-simulated-ranker-rows（行 9）
- ahmedberatozer/casmi26-pubchem-tier（行 15）
- dmitriigluzdov/casmi26-natural-product-knowledge-table（行 19 と表のほかの部分）
- dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets（v4g。上流の写しを束ねたもの。764288 は「downstream aggregated bundles」として名指し）

質問は 3 つ: (1) 生成コードと出どころの確かめが無いこの 4 系統に頼る最終提出は、順位・賞の対象か (2) NIST などの禁止は、出どころを示せない中間の表・候補表・学習済みの重みにも及ぶか (3) 締切の前に裁定を出すか。

**S の実行経路（12/03 に確かめたこと。計算はしていない）**

- 提出 58119572 は `taichiiiii/casmi26-ranker-submit` の **版 4** の出力（scriptVersionId と版番号の対応は API で直接は見ていない。下の時刻と中身からの推定で、強い推定）
  - 提出の記録の URL が `scriptVersionId=366819110`。このカーネルの提出は 2 件で、58111373（02:01:52 UTC）と 58119572（07:41:39 UTC）
  - 版 3 の出力 `submission.csv` の時刻は 01:57、版 4 は 07:39。版 2・3 のコードは同じで `--emit` が無い（ランカーの提出）。版 4 だけが `--emit score_prior` を持つ
  - 版 4 の 3 セルのコードは、c86647d の `kernels/casmi26_ranker/notebook.ipynb` の 3 セルと一致（連結した文字列の sha256 が両方 `8fdd4958…c370e`）。dataset_sources 6 件は c86647d・origin/main の `kernel-metadata.json` と同じ集合
  - コードのデータセット `taichiiiii/casmi26-ranker-code` は版 3（2026-11-08 05:09 UTC、メモ「emit score_prior (#37)」）が最新。版 4 の実行（約 05:10〜07:39 UTC）に載ったのはこの版と推定する（作成から実行の開始まで約 1 分しか無いので時刻だけでは決めきれない。ログの報告に `"emit": "score_prior"` が出ていて、`--emit` を持つコードは版 3 だけ）。中のスクリプト 8 本は c86647d の同じパスと sha256 が一致。リポジトリに無い 7 ファイル（`data/holdouts/v3_c1/*`、`outputs/holdouts/v3_c1/truth.csv`、`outputs/ranker/model_c2p.txt`、`data/ext/frag/frag_rescore.py`）は、S の経路では並びに効かない（下の表）
  - 入力の版（11/08 05:10 UTC の時点の版。どれもその後の版は無い）: attributed-v4g 版 9（10-28）、pubchem-popularity-prior 版 13（10-27）、pubchem-tier 版 1（09-23）、fold-safe-fpnet 版 5（10-21）、metric/rdkit-2026-3-3-wheel 版 1（09-08）
  - 版 4 のログで `OWN_`・`FAILED`・`Traceback` は 0 行、`error` は nbformat の警告（「…will become a hard error…」）の 1 行だけで、失敗ではない（読んだもの: `casmi26-ranker-submit.log`）。`counts` は ranker 0・fallback_score_prior 400・fallback_cco 0
- S の並びは、手順 1（ロジット）と手順 3（`run.py --stages score,prior`）だけで決まる。手順 2（score,prior,lib,pubchem）と手順 4（特徴量・ランカー）は回るが、並びには効かない。行番号は c86647d のもの

| 手順（`ranker_submission.py`） | 開くファイル | データセット | 出どころ | 並びに効くか（根拠の行） |
|---|---|---|---|---|
| ノートのセル 1 | `rdkit-2026.3.3-cp312-…whl` | **v4g** の `rdkit-2026-3-3-wheel/`（ログの JSON 17・18 行。glob の並びで metric のものより先に当たる） | RDKit（BSD-3）の配布 wheel。metric のものと同じファイル名。sha256 は比べていない | 環境として効く（指紋の計算） |
| 1 `local_fold0_logits.py` | `fpnet_fold0.pt` | fold-safe-fpnet（行 17） | dmitriigluzdov のキット（`train_fivefold.py` ほか） | 効く（60・66・82 行 → z） |
| 1 | `casmi/chem.py`・`fpnet.py`・`spectra.py` | **v4g** の `casmi26-v3-models/code/`（22〜24 行） | TC のコード。TC の同じパスと sha256 が 3 本とも一致（`99474f23…69f1`、`0ea6e372…7608`、`e2481761…ae74`。v4g はローカルの写しで照合、版 9 と同じかは時刻〈ローカル 10-28 06:10、Kaggle の一覧 06:09〉からの推定） | 効く |
| 1 | `test.parquet` | コンペのデータ | — | 効く |
| 2 `run.py --stages score,prior,lib,pubchem` | `pc_mass.npy`・`pc_off.npy`・`pc_smiles.npy` | **pubchem-tier**（行 15。セル 1 の `find("pc_smiles.npy")` が先に当てるもの。popularity-prior の中にも写し `casmi26-pubchem-tier/` がある、ログの JSON 11 行） | TC `scripts/02c_build_pubchem.py`（sha256 `f5ff88cd…e0c1`、docstring「PubChem CID-SMILES + CID-Mass -> … pc_{mass,off,smiles,cid}.npy」と 91〜92 行の `np.save` を読んだ）。入力の PubChem の版は記録が無い | **効かない**。手順 3 は手順 2 の出力を読まない（`run.py` 188 行で `need_lib` は偽、238 行の pubchem の枝に入らない。読むのは 172・60〜62・175・176・186〜187 行だけ）。`ranker_submission.py` 146 行で `--emit score_prior` のときランカーの並びは空、144 行の予備は手順 3 の出力。**ただし実行には要る**: 81 行 `check=True` で手順 2 が落ちると手順 3 が回らず、ノートの予備は sample_submission になる |
| 2 | `train.parquet`（参照スペクトル） | コンペのデータ | — | 効かない（同上。`library.py` 44 行） |
| 3 `run.py --stages score,prior` | `casmi26-v2-pool/pool_meta.parquet`・`fp_bits.npy` | **v4g**（v2 プールの写し。行 6・7） | TC `01`・`02`・`05_build_pool.py`（行 6）、`04_make_split.py`（行 7） | 効く（60・175・195〜203・219 行） |
| 3 | `casmi/chem.py`（`raw_fingerprint`） | **v4g** の `casmi26-v3-models/code/`（31・74・79 行） | TC と sha256 一致（手順 1 の行と同じファイル） | 効く（候補の指紋） |
| 3 | `hide_rule.json`・`drop_keys.txt`・ダミーの `truth.csv` | `prepare`（61〜76 行）が作るもの。手順 2 の出力ではない | 自前 | 効かない（何も隠さない規則・空の一覧。186〜187 行） |
| 3 | `pool_popularity.csv` | pubchem-popularity-prior（行 16） | データセットの `scripts/` | 効く（62〜64・100 行） |
| 3 | `pc_logits.npz` | 手順 1 の出力 | 自前 | 効く（172・198 行） |
| 4 `ranker_features.py`、`build_lists` | 手順 2 のキャッシュ、`frag_rescore.py`、`model_c2p.txt` | コードのデータセット（自前、`frag_rescore.py` は行 12 の写し） | 自前 ＋ 行 12 | 効かない（146 行で使わない。結果は 151 行の `diagnostics` だけ。ログの `top1_pubchem 0.705` は使われなかったランカーの並びの値で、S の提出の値ではない）。142 行（手順 4、`check=True`）か 143 行で落ちても、ノートの予備は手順 3 の出力を使うので並びは同じ |

- 名指しの 6 件と S
  - 直接載せて、ファイルを開くもの: **attributed-v4g**（v2 プール・`fp_bits.npy`・TC と同じ `casmi` のコード・RDKit の wheel。並びに効く）、**pubchem-tier**（実行に要るが並びには効かない）
  - 開かないもの: ranker-features・fp-models-v2・simulated-ranker-rows（v4g の中に写しのフォルダがあるが、S のコードが開く v4g のパスは `casmi26-v2-pool/`・`casmi26-v3-models/code/`・`rdkit-2026-3-3-wheel/` だけ）、knowledge-table（載せていない）
- pubchem の段を外した S を作れるか（コードの読みだけ。作っていない）: **作れる**
  - `--emit score_prior` のとき手順 2・4 と 143・151 行を飛ばす（手順 3 は手順 2 の出力を読まないので、並びは変わらないはず。走らせて確かめてはいない）。セル 1 の `data/ext/pubchem_tier` のリンクと dataset_sources の pubchem-tier も外す（popularity-prior の中の写しが当たらないように、リンクそのものを消す）
  - v4g も外すなら、v2 プールを配布元 `ahmedberatozer/casmi26-v2-pool` から、`casmi` のコードを TC から、wheel を metric から読む。配布元の v2 プールと v4g の写しが同じバイトかは**未確認**
  - どちらも新しい提出になる（S の 58119572 はいまの経路の出力）。作るか・出すかはオーナーの判断（§8 Q2）

**版 1・T と名指しの 6 件**（dataset_sources は `nb_base_312/kernel-metadata.json`〈T。Kaggle の `taichiiiii/casmi26-ttp-baseline` を 12/03 に pull して同じ集合〉と PR #318 head 5ec8c6f の `kernels/casmi26-ttp-ownfp-lgbm{,-v400}/kernel-metadata.json`〈版 1。T の 15 件 ＋ `taichiiiii/casmi26-v1-ranker-local`、kernel_sources に A′-fp16〉）

| 名指し | T | 版 1 | 読む部品（`lineage-reproducibility.md` §2 の「使われる場所」。このカードでは F のコードを追い直していない） |
|---|---|---|---|
| prvsiyan/casmi26-ranker-features | 直接は載せない。v4g の写し `casmi26-ranker-features/` | T と同じ | 行 8 `rank_train.npz` → F セル 32 の HGB（Engine 2、並びに効く） |
| prvsiyan/casmi26-fp-models-v2 | v4g の写し `casmi26-fp-models-v2/` | T と同じ | 行 10 → F セル 32 `pv_fp.load_fp_models`（Engine 2 の特徴） |
| megayak/casmi26-simulated-ranker-rows | v4g の写し `casmi26-simulated-ranker-rows/` | T と同じ | 行 9 → F セル 32 `fit_rankers` |
| ahmedberatozer/casmi26-pubchem-tier | 直接は載せない。v4g の `pubchem_tier__pc_*.npy` と popularity-prior の中の `casmi26-pubchem-tier/` に写し（どちらを開くかは未追跡） | T と同じ | 行 15 → F セル 34・43（PubChem の差し込み） |
| dmitriigluzdov/casmi26-natural-product-knowledge-table | **直接載せる** | **直接載せる** | 行 19 → F セル 36（外部参照スペクトル）。TTP の後段 NPX・E180X も読む（未確認の部分は §1 の上のとおり） |
| dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets | **直接載せる** | **直接載せる** | 行 1〜3・5〜11・13・14 ほかの写し（版 1 は 1・2 を自前に替える） |

**§1 の判定の見直し（変えた理由: 764288 が、こちらが「可」「可（条件つき）」とした部品の配布元を名指しし、主催者の回答がまだ無いため。規則の読み方〈`rules-and-deps.md` §2.1〉は変えていない）**

- 行 10（prvsiyan の FP モデル）: 「可（条件つき）」→ **「可（条件つき）。ただし 764288 で名指し、回答待ち」**。T・版 1 が v4g の写しで読む。行 8・9 と同じ Engine 2 にあり、T・版 1 の判定（危険〈不可〉）はもともと行 8・9 で決まっているので、最終 2 本の推奨は変わらない
- 行 15（PubChem 層）: 「可」→ **「可（条件つき）。764288 で名指し、回答待ち」**。生成コード（TC `02c_build_pubchem.py`）はあり、764288 の「No public build/replicator script」とは食い違う（764288 は TC を見ていない可能性。こちらの読み）。入力の PubChem の版の記録は無い（3545025 の条件を満たしていない）。S はこれを実行に要するが、並びには効かない
- 12/02 夕の「読み」の「いまある候補のうち、再現性で『危険』が 1 つも無いのは S だけ」は**訂正する**: S も名指しの 2 件（attributed-v4g、pubchem-tier）を載せて開く。正しくは「`rules-and-deps.md` §2.1 の判定で『危険』の行を持たないのは S だけ。ただし S も 764288 が名指しした 2 データセットを読み、並びに効くのは v4g の写しの v2 プール・`fp_bits.npy`・TC と同じ `casmi` のコード。これらには TC の生成コードがある」
- 12/02 夕の S の行の「提出したノートのコードがどの commit か未確認」は、上のとおり**突き合わせ済み**（c86647d と一致）。入力の版も上に書いた
- 主催者の答えによる分かれ（推奨は §8 で聞く。ここでは決めない）
  - 「生成コードがあれば可」なら、S は残る（並びに効く部品はどれも TC・キット・popularity-prior の生成コードがある）。ただし行 6（v2 プール）の「入力の版か取得日の記録が要る」（3545025、COCONUT の版）の条件は S にも残る。T・版 1 は行 8・9 でもともと危険
  - 「名指しのデータセットとその写しの束（v4g）は、生成コードの有無にかかわらず不可」なら、S も今の経路のままでは危険になる。その場合の S の代わりは、上の「pubchem の段と v4g を外した S」（新しい提出が要る）

## 2. 候補になれる条件（どの枠でも同じ。Public の高さは入らない）

1. **動く**: その候補のノートの版そのもので、隠れテストの再実行が COMPLETE になった提出が 1 つある
   - ノートの版は、凍結した commit とモデル・ランカーの sha256 を提出の Issue に書いたもの
2. **時間**: 提出の前に B5 の関門を満たす
   - 関門: 見える test 400 分子の実測の合計 × 1.24 ≤ 16,200 s（#195 issuecomment-7233118575）
   - V1+ は、さらに #352 本文 手順 1 (c) の提出前の実測の関門も満たす
3. **壊れていない**: §5 の帯で「壊れていない」
4. **作った部品のコードが読める**: 自前で作った部品は、学習・生成・推論のコードが公開リポジトリで読める
   - 置き場所は、main か、提出の Issue に書いた commit
   - リポジトリは PUBLIC で、LICENSE（MIT）は main にある
   - 入力のデータセットには、版か取得日を提出の Issue に書く（751373 id 3545025）
   - 自前の部品のコードの置き場所は、その候補を提出する前に提出の Issue に書く。入力の版・取得日の記録と S の突き合わせの期限は 12/11 23:59 JST（§3.1）
   - この条件が受け継いだ危険（§1）を消すわけではない

## 3. 1 本目（「手元の検証でいちばん良い自前の構成」の枠）の規則

候補は V2 → V1+ → V1 の順に見る。§2 の 1〜4 を満たした最初のものを 1 本目にする。

**この順の根拠（先に書く）**
- V2・V1+・V1 の間の上下は、事前登録の照会 fold CV の規則だけで決める。この文書で新しい比べは作らない
  - V2 は版 1a（V1）に対してだけ判定される（`fpnet-v2-prereg.md`）。V2 を V1+ より上に置くのは、この文書で事前に決めた順で、V2 と V1+ を手元で直接比べた結果ではない
- **V1 系統を T（写し）より上に置くことには、手元の検証の根拠も再現性の根拠も無い**
  - 照会 fold CV は学び直したランカーどうし（V1 と V1+）しか比べない。v3 は使えない
  - 再現性は T・V1 ともに「危険（不可）」で、V1 は T から 1・2（可〈条件つき〉）を除いただけ
  - 根拠はオーナーの方針だけ: 11/22 の枠の考え方（自前の構成の枠）、11/29 の「自前の FPNet と LightGBM を組で替えた版を提出して比べる」（#177 issuecomment-7242323316）、11/26 の決定 3 の「自前を目指す」
  - その結果、V1 系統は §2 の 3（Public ≥ 0.431）を満たせば T より上に残る。11/29 の指示の読み（±0.035 は誤差、−0.035 より下は「悪化」→ 原因分析）で「悪化」になる V1（T との差が −0.08〜−0.035）でも、1 本目に残る。この点は §8 の Q0 でオーナーに確かめる

**各候補**
- **V2**: `fpnet-v2-prereg.md` の規則で採用になり、12/7 12:00 JST の打ち切りまでに CV が回ったとき（prereg の文面は「12/7（JST）までに」。12:00 は #317 issuecomment-7339795528 の記述に合わせた）
  - 規則: 照会 fold CV で版 2 − 版 1a が、7 集合すべてで下限 ≥ −0.02、かつ 1 つ以上で下限 > 0
  - 採用でなければ V2 は候補から外れる
  - V2 に ownsc を足した組み合わせは測っていないので、作らない
- **V1+**: #352 の `verdict3` が「採用」のとき
  - 判定のジョブは 12/05 12:00 JST までに終わらなければ止める（#352 issuecomment-7339911264）
  - #352 本文の出口（落ちたらもう 1 回、2 回落ちたら止めて判断を仰ぐ）は、その期限の中で使う
  - 最終の選び方では、期限までに `verdict3` が出なかった・L13 で止まった・不採のときは V1+ を候補にしない。#352 の「判断を仰ぐ」は V1+ を後から足す道にしない（この文書で上書きする）。「区間が広いので測り直す」出口は置かない
- **V1**: V2・V1+ が候補にならなかったとき
- V1+ と V1 は、判定で選んだ**片方だけを提出する**。両方を出して Public を比べる道は作らない。例外は §3.1 の「V1+ が壊れている疑いのとき、V1 に移る」だけ
- #337（TTP の v80 を自前スコアラーに替えたもの、59130845）は、1 本目の候補にしない
  - 理由: #350 の不採を受けて「最終の構成に自前スコアラーの差し替えは入れない」と事前に決めている（#314 issuecomment-7263911229）。#337 は動くかを見るための診断提出だった
  - **12/06 朝 追記**: オーナー 12/06「自前学習したものを積極的に」の後も扱いは同じ。確かめ直した依存・実行の経路と、使わない理由は §11 (2)
- 版 A（#177 issuecomment-7245284213 で「baseline 上の材料」に下がった）と、その親の #288（A6 は未点検）は候補にしない
  - 11/29 の下書きにあった 12/6・12/11 の判定用 holdout の読みは、この規則では使わない

### 3.1 戻り先（版 1 系統が間に合わない・壊れているとき）

- **区切り: 12/11 23:59 JST に隠れテストの再実行が COMPLETE**
  - この時点で V2・V1+・V1 のどれも §2 の 1〜4 を満たしていなければ、1 本目は **T（TTP の写し、59069840）**にする
  - §2 の 4 のうち、自前の部品のコードの置き場所は提出の前に書く。入力の版の記録の期限は 12/11 23:59 JST（12/12 に推奨を出すため）
  - 採点に約 7 h かかった前例がある（#312: 提出 11-28 21:07Z → 採点 11-29 04:10Z）。したがって、提出は遅くとも 12/11 の昼までに出す
  - この戻り先は、11/26 の決定 3（2 本目の戻り先）を 1 本目に当てはめた**新しい規則**で、オーナーの決定そのものではない（§8 の Q0）
- 版 1 の提出の目標は **12/7**（計画 12/02 夕 項目 5、#317 の時刻表）。12/7 を過ぎても、上の区切りまでは提出してよい（目標の延長。§8 の Q0 に書く）
- **壊れている疑い（§5 の帯の外）**のとき
  - 規則の順で次の候補に移る（V2 → V1 系統〈V1+ が壊れていれば V1〉→ T）
  - 移った先が未提出なら、その提出 1 回を §6 の枠で出す
  - 次の 3 つをすべて満たすときは、直して出し直す（次の候補には移らない）。1 つでも満たさなければ、直さずに次の候補に移る
    - 原因が、Public を見ずに特定できたコードの欠陥であること（例: ログに `OWN_FPNET ok` / `OWN_RANKER ok` の行が無い、例外、ファイルの取り違え）
    - 直した版が、CV で判定したものと同じ構成・同じ重み（sha256）であること
    - その候補の出し直しがまだ 0 回であること（候補ごとに 1 回まで）
  - 出し直した版も帯の外か ERROR なら、次の候補に移る
- **ERROR・時間切れ**のとき
  - 原因がコード（ログで特定）なら、上の 3 つの条件で 1 回だけ直して出し直す
  - 原因が Kaggle 側の環境（ログでコードの失敗が見つからない、待ち行列・基盤のエラー）なら、同じバイトのノートを 1 回だけ出し直す
  - どちらも 2 回目に失敗したら次の候補に移る
- 出し直しは、原因（コード・環境）を問わず候補ごとに 1 回、全候補で 2 回まで。上限を使い切った後に帯の外・ERROR になったら、次の候補に移る
- **許可が要る**: 版 1 の提出には、オーナー 12/01 の「提出 0・push 0」（計画の共通の決まり）を解く許可が要る（**12/05 夕 訂正の注記**: この行は誤り。「提出 0・push 0」は計画の回ごとの制約で、オーナーの指示ではない。オーナー 12/01 の原文「基本的にはLocalないで学習を行い、Kaggleでは提出のみにして下さい。」は提出を許す。#365 issuecomment-7348969498、#317 issuecomment-7357885632 (c)。元の文は消さずに残す）
  - #317 issuecomment-7339795528 は「commit run・提出はオーナーの判断が要る（お願いのまま）」と記録している。今夜（12/02 夕）の計画のお願いには入っていない（**12/05 夕 訂正の注記**: 上の行の訂正のとおり、オーナーの追加の許可は要らない。7348969498）
  - このため、次の回の計画のお願いに「版 1 の commit run と提出 1 回の許可（推奨: 許可）」を入れる（#365 に記録する）（**12/05 夕 訂正の注記**: 許可は要らないので、このお願いは不要。7348969498）
  - 許可が無いまま区切りを過ぎたら、上のとおり T に戻る（**12/05 夕 訂正の注記**: 許可は前提にならない。区切りを過ぎたら T に戻るのは、上の「区切り」の規則による。7348969498）

**追記（12/05 夕の事実、#365）**

- この追記は 12/05 夕（カード t_66a61add）に足すもので、§10 の前置きの「12/06〜07 の回は、(i) の commentCount を読み直して、新しい回答の有無だけを足す。」の範囲（12/06〜07 の回）には当たらない。規則の文・数・候補の順は変えず、事実だけを足す
- **版 2 の commit run は ERROR**: kernel `taichiiiii/casmi26-ttp-ownfp-lgbm` の version 2（400 分子の commit run の版、凍結 `ba1ce76d…`）は、凍結のセル 50 `_e004_postflight` の 37 行目 `assert not meta.get('errors') …` で落ちた。ICE・GL の meta の `errors` に Sn を含む SMILES の却下 3 件（`n_bad_smiles: 3`）。34〜38 行目は `if not full:`（`full = bool(scope['IS_RERUN'])`）の中で、採点の再実行では動かない（推論。再実行では確かめていない）。セル 49 までは終わり、B5 = 12,220.3 s は落ちた時点までの値（#317 issuecomment-7430849511）
- **版 1 は kernel の version 1 を `-v 1` で提出する道**: version 1（smoke の commit run は COMPLETE、ノート sha256 `966b2efa…`、凍結 `73309f8a…`）を作り直さずにそのまま出す。7357885632 (b)「この 400 分子の commit run の版（凍結の sha256 を記録したもの）のバイトのまま提出する」と 7358191092 §2（どちらも版 2 を指す。追補 7434962026 §1 の要約では「版 2 のバイトのまま」）とぶつかるので、事前登録の追補を #317 に書いた（issuecomment-7434962026、訂正 7435038072、独立レビュー PASS 7435073548）。版 1 と版 2 の違いは凍結の内側の commit だけの 3 行と FROZEN_SHA256・FROZEN_B64 だけで、3 行とも再実行では値が同じ（追補 §0）。帯は §5 のまま（比べる相手 T、0.431）
- 提出: ref 59382970（2026-12-05 08:41:14 UTC、`kaggle competitions submissions` で PENDING を確かめた。`-v 1` を付けたコマンドの記録は #317 issuecomment-7435079301。submissions の一覧には version の列が無い）。結果は #317 に書く。この文書では Public を読まない（§5）
- この道は §3.1 の「ERROR・時間切れのときの出し直し」を使っていない（version 1 は ERROR の版ではなく、提出もこれが初回）。V1 の出し直しの回数（候補ごとに 1 回、全体で 2 回）は残ったまま（こちらの読み。追補 7434962026 の「ERROR・時間切れ」の扱いと同じ向き）

## 4. 2 本目（「再現性の要件を満たす構成」の枠）の規則

- **2 本目 = S（score+prior、58119572）**
  - 「危険」が 1 つも無く（§1）、隠れテストで COMPLETE の提出があるのは、いま S だけ
  - **12/03 追記**: S も 764288 の名指しの 2 件（attributed-v4g、pubchem-tier）を読む。主催者の答えが「名指しのものは生成コードがあっても不可」なら、S もいまの経路では危険になる（§1.1）
  - 12/11 23:59 JST までに §2 の 4（提出したノートのコードと commit の突き合わせ、入力の版の記録）を満たすことが条件
- **選んだ理由**: 次の 3 つで、Public は使っていない
  - オーナー 11/22 の決定 1 の「再現できる枠」
  - 11/26 の決定 3 の「2 本目は自前の構成を目指す」（S は自前で、既に COMPLETE なので、12/7 の戻り先〈写し〉は発動しない）
  - #195 B4 の 2 本目の文面（原文）: 「2 本目 = 床（0.495 の写し。ただし A6 で失格の危険が無いと確かめられた場合に限る。危険があれば、オーナーに判断を求めたうえで、手元の検証で次点の、1 本目と性格の違う自前の構成）」
    - 写し（T）には危険があるので、床の条件は満たさない（§1）
    - ただし S は「手元の検証で次点」として選んだものではない。S と V1 系統を同じ手元の検証で比べる手段が無いため。S にした理由は再現性の危険が無いことで、この違いは §8 の Q0 でオーナーに確かめる
- **1 本目との違い**
  - 学習した並べ替えを持たない
  - F・TTP の部品を使わない
  - そのため、1 本目（V1 系統または T）が再現性の理由で失格になっても、S は残る（753502 id 3558037）
- **S が §2 の 4 を満たせなかったとき**
  - 2 本目は、手順の上では T（写し）になる（決定 3 の戻り先）
  - ただし T は 1 本目の V1 系統と同じ危険を持つので、§8 の Q2 で、それでよいかをオーナーに聞く
  - S が使えないまま 1 本目も T になった場合は、T を 2 本並べることはしない。2 本目をどうするかを Q2 で聞く
- S は §2 の 3（帯）の対象外とする。帯は新しく出す提出の壊れの確認のためのもので、S は新しく出さない。S を T（0.511）と比べると、系統の違う構成どうしの Public の比べになり、Public による選択になるため
- 参考（選択には使わない）: S の Public は 0.282（58119572）、T は 0.511（59069840）
  - 2 本目を S にする推奨は、Public の差を承知のうえでの「再現性の保険」。差の大きさは Q2 で、オーナーの判断の材料として書く

## 5. Public の使い方（−0.08 の確認だけ）

- 新しく出す候補の提出 1 本ごとに、出す前に提出の Issue に書く
  - 帯
  - 比べる相手
  - 各帯で次にすること
- 帯: **Public ≥ 比べる相手の Public − 0.08** なら「壊れていない」。下回れば「壊れている疑い」で、§3.1 の順に移り、原因を調べる Issue を立てる
  - 上回ったときは何も読まない
  - −0.08 は Public の約 125 分子の SE 約 0.04 の約 2 倍（`headroom.md`、#177 の 11/22）
- 比べる相手は**候補の親の流れ**（同じ流れで、隠れテストで COMPLETE になった一番近い提出）
  - V1・V1+ の相手は T（59069840、0.511）で、帯は 0.431
    - V1 と V1+ は片方しか出さないので（§3）、親はどちらも T
  - V2 の相手は、V1（版 1a）の提出があればそれ、無ければ T（`fpnet-v2-prereg.md` の提出の帯のとおり。V1+ の提出は相手にしない）
  - S・T は COMPLETE の提出が既にあるので、新しい提出は要らない。帯の対象外（§4）
- #317 本文 §7 の「±0.035 の読み」（同じ / 悪い → 原因を調べる / 良い → もう一度 rerun）は原因分析の入口で、**最終の選択には使わない**
  - −0.035 より悪くても −0.08 の内側なら、1 本目の資格は変わらない
  - 「良い」のときの再 rerun は、最終の選択のためには行わない（枠を使わない）
- 帯の外でも、規則・列・重みを Public に合わせて直さない（ハイパラ調整の禁止）

## 6. 提出の枠と日程（B12）

規則の上限は 1 日 5 回。この計画では 1 日 2 回までにする（オーナーの常の許可「1 日 1〜2 回」）。どの日も 5 回を超えない。

| 日（JST） | すること | 使う枠 |
|---|---|---|
| 12/02〜12/05 12:00 | 版 1 の段 3 の照会 fold CV（対照・V1+、#352）→ `verdict3`。提出用の全行の学習 | 0 |
| 〜12/06 | 版 1 の提出ノート（PR #318 の更新、ランカーの sha256）・独立レビュー・手元の rehearsal | 0 |
| 12/06〜12/07（目標。遅れても 12/11 の昼まで、§3.1） | V1 か V1+（判定で選んだ方）の提出 1 回（§2 の 2 の関門の後、§5 の帯をこの前に書く）。オーナーの許可が前提（§3.1）（**12/05 夕 訂正の注記**: 許可は前提にならない、§3.1 の訂正の注記。V1 は 12/05 に version 1 を `-v 1` で提出、ref 59382970、§3.1 の追記） | 1 |
| 12/07 12:00 | V2 の打ち切り（`fpnet-v2-prereg.md`） | 0 |
| 12/07〜12/10 | V2 が採用なら、その提出 1 回 | 0〜1 |
| 〜12/11 の昼 | V1+ が壊れている疑いのときの V1 の提出（§3.1） | 0〜1 |
| 〜12/11 の昼 | ERROR・時間切れ・Public を見ずに特定したコードの欠陥を直した版の出し直し（候補ごとに 1 回まで、同じ構成・同じ重み、§3.1） | 0〜2 |
| **12/12 00:00 凍結** | ここから新しい開発をしない。§2 の 4 の記録をそろえ、§8 でオーナーに確定を聞く | 0 |
| 12/12〜12/14 | 動作の確認だけ。最終の 2 本はどちらも既に COMPLETE なので、提出はしない | 0 |

- 合計の見込み: 1〜5 回（S・T は既に提出済みなので 0。出し直しは全体で 2 回まで）
- 日は Kaggle の数え方（UTC の日、JST 09:00 に戻る）で数える。表の JST の日付は目安
- 同じ UTC の日に 2 回を超えそうなときは、§3.1 で移ると決まった候補の初回の提出を先にし、出し直しを次の日に回す。区切り（12/11 の昼 JST）より後に回せない分は出さず、§3.1 の順で次の候補に移る
- 同じ流れで定数だけを変えた提出・順位のための写しの出し直しはしない
- 12/12 に、最終 2 本それぞれについて次を Issue に書く
  - 依存（データセット・重み・中間物）
  - 版または取得日
  - sha256
- 凍結日 12/12 は `#195` B12 の「最後の 3 日（12/12〜）は新しい開発をやめる」のとおり
- 版 1 の提出は Kaggle への push（commit run）を含む。commit run は提出のノートの実行で、学習ではない（オーナー 12/01「Kaggle では提出のみ」の範囲と読む）。それでも、計画の「提出 0・push 0」を解く許可が要る（**12/05 夕 訂正の注記**: 誤り。「提出 0・push 0」は計画の回ごとの制約で、オーナー 12/01 の原文は提出を許すので、許可は要らない。#365 issuecomment-7348969498、#317 issuecomment-7357885632 (c)）

## 7. 型の比率への感度（B10）

- 判定の規則は組 c1・c2・c3 のすべてに下限 ≥ −0.02 を求める
- 型の混ざり方を w にすると、差は Δ(w) = Σ w_t Δ_t ≥ min_t Δ_t になる。だから、どの比率でも、いちばん悪い組より悪くはならない（`final-two-selection.md` §6 と同じ論法）
- 組の外の型（隠れテストにだけある型）での損は測れない。これは記録として書き、判定には使わない

## 8. オーナーに聞くこと（12/12 JST、1 回、推奨を先頭に）

### 8.1 オーナーの決定・#195 B4 の文面との違い（Q0 で確かめる）
- (a) 11/22 の決定 1 の形は「床（写し）＋再現できる枠」。この規則の既定の形は「V1 系統（写しではない。再現性は危険〈不可〉）＋ S」で、写し（T）は 1 本目の戻り先にしか残らない
- (b) 11/26 の決定 3 は 2 本目についての決定（自前を目指し、12/7 に間に合わなければ写し）。この規則では 2 本目は S で満たされ、写しへの戻りは起きない。1 本目の「12/11 23:59 JST に T へ戻る」は、決定 3 を 1 本目に当てはめた新しい規則で、期日も 12/7 ではない（§3.1）
- (c) #195 B4 の 1 本目の文面は「A6 の再現性の条件を満たす構成の中で、手元の検証で最良のもの」。この規則の 1 本目（V1 系統または T）は再現性の条件を満たさない。再現性は 2 本目（S）で守る
- (d) #195 B4 の 2 本目の文面は「手元の検証で次点の、1 本目と性格の違う自前の構成」。S は再現性で選んでいて、手元の検証の次点として選んだものではない（§4）
- (e) V1 系統を T より上に置くのは方針だけによる（§3）。V1 の Public が T より 0.035 以上低くても、0.431 以上なら 1 本目に残る
- (f) 版 1 の提出の目標 12/7 を、区切り 12/11 まで延ばせるようにした（§3.1）

### 8.2 質問
- **Q0（必須）**: §3・§4 の規則で出した最終 2 本（1 本目・2 本目）でよいか。8.1 の (a)〜(f) を含めて確かめる
  - 材料として、V1 系統の Public と T の 0.511 を並べて添える（参考。選択には使わない）
  - **12/03 追記**: 764288（12/02 20:02Z、6 データセットを名指し）への主催者の答えを添える。答えが無いままなら「回答なし」と書き、§1.1 の分かれ（生成コードがあれば可／名指しは不可）のどちらでも推奨が成り立つかを並べる。T・版 1 は名指しの 2 件を直接、4 件を v4g の写しで読む。S は 2 件（v4g・pubchem-tier）を読む
  - **12/03 夕 追記**: 764475（12/03 05:13Z、公開の重み・第三者の事前学習済みモデル・ライセンスの無い資産・MIST）への主催者の答えも添える。どの部品が当たるかは §8.3。答えが無いままなら「回答なし」と書き、§8.3 の分かれのどちらでも推奨が成り立つかを並べる
  - **12/04 夜 追記**: 761460 の回答（使わないファイルは再現しなくてよい）、762314 への主催者の答え（12/04 01:3x JST の時点で 0 件）、§8.4 の回答待ちの題の、その時点の状態も添える
- **Q2（2 本目、S を推奨）**: S（再現性の保険、§4）でよいか。それとも、失格の危険を承知で T を置くか
  - 材料: T を置くと、2 本とも同じ理由（F の 8・9、TTP の extlib・FR 3-25）で失格になりうる
  - S の Public は T より低い（参考、選択には使わない）
  - **12/03 追記**: 764288 で S も影響を受けうる（attributed-v4g の v2 プール・`fp_bits.npy`・`casmi` のコードが並びに効き、pubchem-tier は実行に要る）。答えが「名指しは不可」なら、S の代わりに「pubchem の段と v4g を外した S」（§1.1、コードの読みでは作れる、新しい提出が要る）を作って出すかも併せて聞く
  - **12/03 夕 追記**: 764475 の問い 1（他の参加者が train で学習して公開した重み）は S にも当たる。S の並びに効く学習済みの重みは fold-safe FPNet（行 17、dmitriigluzdov、学習コードはキットにある）だけ。問い 3（ライセンス表示の無い資産）も S の第三者のデータセット 4 件（と v4g の中の v2 プールの写し）に当たりうる（§8.3）。答えが「他の参加者の重みは不可」なら、S は今の経路のままでは危険になり、T・版 1 はさらに多くの部品で当たる。その場合の S の代わり（例: キットの学習コードで fold-safe FPNet を自前で学習し直したもの）は**未検討**で、作るか・出すかはオーナーの判断
- **Q3（返事が無いまま締切に近づいたとき）**: 12/12 の質問に、「12/14 12:00 JST までに返事が無ければ、推奨どおりの 2 本を Kaggle の画面で選んでよいか」を併せて聞く
  - 12/13 18:00 JST までに返事が無ければ、もう一度だけ聞く
  - 事前の許可も確定も無いまま、こちらから最終を選ぶことはしない
  - 選ばないまま締切になると、規則 3.18.c により Kaggle が自動で選ぶ。その基準は規則に書かれていない。Public の上位が選ばれる可能性がある（未確認）。その場合、S ではなく T・V1 系統が 2 本とも選ばれ、2 本とも同じ理由で失格になりうる
- 聞かないこと: 規則の中の数（−0.02・−0.08・bootstrap の設定・区切りの日時）と分岐。この文書で決め、結果を見た後で変えない

### 8.3 764475 の問いと当たる部品（12/03 夕、#365）

参加者の質問 764475（Atsushi Iwai、2026-12-03 05:13:19 UTC、「Clarification on pretrained models and external asset eligibility」）。主催者の回答は 12/03 18:1x JST の時点で 0 件（コメント 0）。764288 も同じ時点でコメント 0（どちらも `kaggle competitions topics show enveda-CASMI26-molecule-id-mass-spectra/<id>` で読んだ）。参加者の質問で、規則ではない。

問いの要約（4 つ）

1. 他の参加者が train で学習して公開した重みは、賞の対象の提出に使えるか
2. 許可された第三者の事前学習済みモデルは、出どころ・checkpoint の版・ライセンス・推論コードを出せば足りるか。元の学習を再現するコードも要るか
3. はっきりしたライセンスの無い公開資産を使えるか
4. Coley Group の MIST 4M-aug（MIT。MassSpecGym の実測と GLACIER の合成スペクトルで学習）は賞の対象の提出に使えるか

これまでの答えとの関係（`rules-and-deps.md` §1 (a)・(c) の引用から。どれも一般の答えで、764475 への答えではない）

- 問い 1: 745841 id 3533343「any model trained on it is fine, redistributed artifacts are fine」、750330 id 3558024「You may use a publicly shared checkpoint, but you remain responsible for ensuring that the training code and permitted data are available …」。これまでは「学習コードと許可データがあれば可」の向き
- 問い 2: 748882 id 3538202「existing third-party weights may be used if the original training code and permitted training data needed to reproduce them are provided」。DreaMS の `ssl_model.ckpt`（760397 id 3557921）と ICEBERG・GLACIER の MassSpecGym 版（761105 id 3558579）は名指しで可
- 問い 3: 761272 id 3558585 はコードについての答え（公開 dataset の中のコードは 3.6.b の規定に入る）。データ・重みでライセンス表示の無いものについての答えは、`rules-and-deps.md` の取得の範囲には無い
- 問い 4: MIST は 757307 id 3553101 で名指しで可。4M-aug の版についての答えは無い

当たる部品（行の番号は `lineage-reproducibility.md` §2・`rules-and-deps.md` §2.2。T・版 1・S が載せるデータセットは、12/03 夕に取り直したカーネルの metadata で確かめた: T と S は `kaggle kernels pull taichiiiii/casmi26-ttp-baseline`・`taichiiiii/casmi26-ranker-submit -m`、版 1 は PR #318 head 5ec8c6f の `kernels/casmi26-ttp-ownfp-lgbm{,-v400}/kernel-metadata.json`。ライセンスの欄は同じ時刻に `kaggle datasets metadata` で取った）

| 問い | T | 版 1 | S |
|---|---|---|---|
| 1 他の参加者の公開重み | 行 1 `ranker_v4b`、2 `fpnet_full1`、3A・3B FPNet A/B、4 `fe_D`（作者が DreaMS を train で微調整）、5 fe_v4 の fragnet、10 prvsiyan の FP モデル、17 fold-safe FPNet、18 sanpier v1、20 v80（kernel_sources の popwenman/casmi26-scorer-train-v80 の出力）。TTP の後段の bgunshui/casmi26-scorer-v2-model・ishankarnick/casmi-scorer-x1full・casmi26-vt0・casmi26-vtlp（#312 の表。中身が重みかは名前からの推定で未確認）、rr8 のノート埋め込みの重みと VT の `ranker_0.pkl`（どちらも出どころ未確認） | T から行 1・2 を除いたもの（自前の A′-fp16 とランカー 4 本に替えた）。3A・3B・4 は model views に作者のまま残る | **行 17 だけ**（`fpnet_fold0.pt`、§1.1 の手順 1。学習コード〈`train_fivefold.py` ほか〉と学習ログはデータセットにある）。ほかに並びに効く学習済みの重みは無い（§1.1 の表） |
| 2 第三者の事前学習済みモデル | 行 4 の土台の DreaMS `ssl_model.ckpt`、行 13・14 の ICEBERG・GLACIER の MassSpecGym 版（どれも名指しで可）。S1 hengck23 の DreaMS の埋めは未確認 | T と同じ | なし |
| 3 ライセンス表示の無い資産（Kaggle の licenses 欄） | `unknown`: bgunshui/casmi26-scorer-v2-model、sanpier/catalogue-experiment-saner、metric/rdkit-2026-3-3-wheel。`other`: ahmedberatozer/casmi26-pubchem-tier（T は直接は載せない、写しを読む）、dmitriigluzdov の fold-safe-fpnet・natural-product-knowledge-table・natural-product-panel-benchmark・pubchem-popularity-prior。v4g（CC-BY-NC-SA-4.0）の中の写しの上流（casmi26-v2-pool・casmi26-v4b-models・casmi26-training-code ほか。この 3 件は `other` を確かめた。fpnet-full1・v3-models・iceberg・glacier なども `lineage-reproducibility.md` §2 では other）。v80 のカーネルの metadata にはライセンスの項目が無い | T と同じ。ほかに自前の taichiiiii/casmi26-v1-ranker-local（`other`）と自前のカーネル casmi26-fpnet06-aprime-fp16（ライセンスの項目なし）。A′-fp16 の学習カーネルが読む ahmedberatozer/casmi26-spec-cache も `other`（training-code・v2-pool も読む。どちらも `other`） | `other`: pubchem-tier、fold-safe-fpnet、pubchem-popularity-prior。`unknown`: metric/rdkit-2026-3-3-wheel（RDKit 自体は BSD-3）。v4g の中の v2 プールの写し（上流 `other`）。自前の taichiiiii/casmi26-ranker-code も `other` |
| 4 MIST 4M-aug | 使わない | 使わない | 使わない |

- 問い 4 の確かめ方: F の 59 セル（`kernels/lb495` の `FROZEN_B64` を復号、sha256 `d1e757c2…`）、T の Kaggle の版の見えるセル、S の 3 セル、c86647d の `scripts/`・`kernels/casmi26_ranker`、PR #318 head 5ec8c6f の `kernels/`・`scripts/` で `mist` を単語として探した。当たりは PR #318 の `scripts/research/msg_overlap.py` のコメント 2 行だけ（提出の経路ではない）
- `other` は Kaggle の欄で名前の付いたライセンスを選んでいないという意味で、カードの文でライセンスを書いているものがある（例: fold-safe-fpnet は「チェックポイントは競技データの条件、スクリプトは Apache-2.0」、行 17）。問い 3 の「explicit license が無い」に `other` が入るかは、主催者の答え次第（こちらの読み）
- 自前のデータセット（casmi26-ranker-code・casmi26-v1-ranker-local）の欄も `other` のまま。リポジトリは MIT なので、欄を直すかは別の作業（未実施。この回は Kaggle への書き込みをしない）

主催者の答えによる分かれ（推奨は Q0・Q2 で聞く。ここでは決めない）

- 問い 1 が「学習コードと許可データがあれば可」（これまでの答えの向き）なら、推奨は変わらない。S の行 17 は §2.2 で「可」。T・版 1 は、もともと行 8・9 で危険（不可）
- 問い 1 が「他の参加者の公開重みは、学習コードがあっても不可」なら、S も行 17 で危険になり、T・版 1 は上の表の多くの行で当たる。2 本とも当たるので、S の代わり（例: キットの学習コードで fold-safe FPNet を自前で学習し直したもの）が要る。これは**未検討**（Q2）
- 問い 3 が「ライセンス表示の無い資産は不可」なら、S も T・版 1 も当たる。`other` が入るかで範囲が変わる
- 問い 4 はどの候補にも当たらない

### 8.4 主催者の回答と回答待ちの題（12/04 夜、#365）

取得: 2026-12-04 01:23〜01:31 JST。`kaggle competitions topics show enveda-CASMI26-molecule-id-mass-spectra/<id>` を表の形と `--format json` で読んだ（表の形は返信を約 200 文字で切るので、返信の原文は JSON で読んだ）。新しい動きは `topics list -s recent` の 1〜2 ページ（40 題）で探した。題名から関係なしとして開かずに外した題（実行エラー・チーム募集・研究の紹介・LLM の利用・前駆体の質量など。例: 756912、760105、760387、762746、762554、762115、763139、762842、762779、2 ページ目の 11/28 より前の題）は、この節に載せていない。760387 には主催者 David Healey の返信もあるが、LLM の利用の話で関係が無い。764547（前駆体の質量）は開いたが、コメントは 0 件で関係が無い。下で「主催者」と書くのは Marie Killian（762314 が主催者として名指ししている人。この節で開いた題の範囲では、返信している主催者はこの人だけ）。どれも主催者の個々の返信で、規則の本文ではない。

**761460**（Avineesh Arora、2026-11-24 05:57 UTC、「Are mounted input files that a solution never uses, only hashes for a receipt, acceptable?」）

- 問い: 公開データセットの束の中に、再現できないファイルがあるとする。解法はそれを読まず、sha256 の受け取りを計算するだけ。この場合も提出は規則に合うか。合わないなら、ハッシュをやめれば足りるか。それとも、データセットを外して、要るフォルダだけを載せ直す必要があるか
- 回答（主催者、2026-11-28 22:09 UTC、comment id 3560886、原文）: "You do not need to reproduce files you do not use. You will be responsible for the code and permissible data needed to reproduce your solution and any datasets or intermediates you use in your solution."
- 読み（こちらの読み。ハッシュの扱いと外し方には、主催者は直接答えていない）
  - 載せただけで使わないファイルは、再現しなくてよい。再現の責任は、使うデータセットと中間物にある
  - S: v4g を載せるが、開くのは v2 プール・`fp_bits.npy`・`casmi` のコード・RDKit の wheel だけ（§1.1）。v4g の中の行 8・9・10 の写しを S は使わない。したがって 761460 の答えの範囲では、それらは S の再現の対象にならない。ただし 764288 は v4g そのものを名指ししていて、回答はまだ 0 件。§1.1 の分かれ（名指しは不可）は残る
  - T・版 1: 行 8・9 は Engine 2 が読む（使う）。そのため 761460 は T・版 1 の判定（危険〈不可〉）を変えない
  - §1 と `rules-and-deps.md` §2.1 の判定は変えない

**762314**（CHERRYPASHKA、2026-11-27 14:36 UTC、「Per-file eligibility of the public 0.509 notebook inputs now that training code is public ("reasonable delta", 11-22)」）

- 問い（Q1〜Q8 の要約）
  - Q1: Özer の Engine 1 の部品（fpnet-full1、v3-models の FPNet A/B、v4b-models の fe_A/B/D と ranker_v4b）。学習コードは公開されているが、作者が書いた穴（seed・コマンドの記録なし、fe_D の作り直しは対話的、実行後のスクリプトの編集）がある。それでも、「reasonable delta」の範囲としてそのまま使えるか
  - Q2: prvsiyan の fp-models-v2 をそのまま使えるか
  - Q3: ranker-features の `rank_train.npz` について、公開の builder が reasonable delta の範囲で作り直せるなら、ファイルをそのまま使ってよいか
  - Q4: x1full と scorer-v2 は「公開キット＋同梱の config_used.json＋競技データ」でそのまま使えるか（作者の実行ノートは 403 と質問者）
  - Q5: builder が残っていない候補バンク（ChEBI/LIPID MAPS、COCONUT、PubChemLite）は、自前の公開コードで同等に作り直せば足りるか
  - Q6: 生成コードの無い表（megayak の `sim_rank_rows_nofp.npz`、ishankarnick の vt0・vtlp）は、756893 のとおり「自前の公開コードで作り直さない限り不可」でよいか
  - Q7: 読まないファイル（761460 と同じ問い）
  - Q8: 適合の確認は、賞だけでなくメダル・private の順位にも及ぶか
- 回答: **主催者の回答は 0 件**。コメントは 2 件（commentCount 2）。削除済みの 1 件（11/30 11:41 UTC）と、参加者 Edwin Hauwert の 1 件（12/03 10:43 UTC、764288 への誘導）
- 当たる部品
  - T・版 1
    - Q1 → 行 1・2・3A・3B・4（版 1 では 3A・3B・4 が残る）
    - Q2 → 行 10、Q3 → 行 8、Q5 → 行 11a〜c
    - Q6 → 行 9 と vt0・vtlp
    - Q4 → 後段の x1full・scorer-v2
  - S: 並びに使う部品（§1.1 の表）は、762314 の列挙に無い。S が開く v3-models はコードだけ。Q7 は 761460 の答えで済んでいる、と読む
- Q6 の前提「vt0・vtlp に生成コードが無い」は、762314 の投稿（11/27）の後に古くなった。12/01 に生成コードが公開された（下）

**vt0・vtlp の生成コード**（`ishankarnick/casmi26-vt-training-code`）

- 確かめ方: 12/04 01:25 JST に `kaggle datasets metadata`・`kaggle datasets files --page-size 100`・`kaggle datasets download -f README.md`・`-f LICENSE` を実行した
  - ライセンスの欄は MIT。LICENSE は「MIT License / Copyright (c) 2026 Ishan Karnick」
  - ファイルは 31 件で、作成はすべて 2026-12-01 14:20 UTC
- 中身（README の主張。走らせて確かめてはいない）
  - vt0（47,702,392 行）は 4 段で作る
    1. `pool_cid.py`
    2. `build_tier.py --procs 10`（作者の機械で 37 分）
    3. `merge_tier.py`（47,954,533 構造）
    4. `tier_pc.py`・`export_tier.py`（プールの構造を除いて 47,702,392 行）
  - vtlp `vt_lp_e1.npy` は 5 段で作る
    1. `tf_logodds.py`
    2. `lp_feat.py pool`・`lp_feat.py full`（94 分、12 コア）
    3. `lprior.py prep` → `gbm --tag g1`（13 分）
    4. `lprior.py mlp --tag m1/m3/m4`（各約 4 分）
    5. `make_e1.py`
    - e1 = 0.5·(g1 + mean(m1, m3, m4))（logit）。[−30, 30] に切って float16 で保存する
  - 学習済みのモデル（`model_g1.txt`、`mlp_m{1,3,4}.pt`）、元の走りのログ（2026-11-10）、学習の行の鍵 `lprior_split_keys.npz` を同梱している
  - 入力は 5 つ（README の Inputs の表。ほかに、train.parquet はプールを通して入り、hold-out の一覧 `specbench_keys.parquet`〈dmitriigluzdov の fold-safe split の fold 0 から作ったもの〉は同梱、と作者）
    - ahmedberatozer/casmi26-v2-pool（`pool_meta.parquet`・`train_structs.parquet`）
    - casmi26-v4b-models の `derive.py`（46 の変換のうち 45 を使う）
    - dmitriigluzdov の pubchem-popularity-prior（`pc_ik14.npy`・`pc_cid.npy`）
    - dmitriigluzdov の panel-benchmark（`panel.parquet`）
    - RDKit Contrib の NP_Score
  - 最初の 2 つは v4g の写しから読んだ、と作者は書く。写しと元で `pool_meta.parquet`・`derive.py` の sha256 は同じ、とも書く。スペクトルは読まず、NIST は関わらない（作者）
  - 作者が確かめたこと（12/01）
    - `make_e1.py` が、保存したスコアから e1・g1 をバイト一致で作る
    - g1 を同じ機械で学び直すと、バイト一致になる
    - `lprior.py` は学習の前から変わっていない
  - 作者が書いた穴
    - 手順 1〜7 と MLP は、11/10 以降やり直していない
    - MLP は MPS で学習していて、ビット単位では再現しない
    - `merge_tier.py` の順序が固定されていない。約 1.1% の行で親が変わりうる。同じ質量の行の順も変わりうる
    - 特徴を作った後に `lp_feat.py` を編集した（出力先を足しただけで、特徴は変えていないと作者）
    - `vt_core.py` は 11/10 のものより新しい
    - `tf_logodds.py`・`make_e1.py`・`export_pid.py` は、12/01 にコマンドの履歴から書き起こした
- T が読むもの（`nb_base_312` で確かめた）
  - dataset_sources に `ishankarnick/casmi26-vt0`・`ishankarnick/casmi26-vtlp` がある（vtpid は無い）
  - セル 23 の `VT_CFG` は `'LP': 'vt_lp_e1.npy'`、`'W_LP': 0.25`。層は `vt_tfmask.npy` のあるフォルダ（vt0）
  - 版 1 も T の 15 件を載せる（§1.1）
- 判定への影響（こちらの読み。判定は変えない）
  - vt0・vtlp の状態を、「生成コードが見つからない」から次に更新する: 生成・学習のコードが公開されている（MIT、12/01）。作者が書いた再現の穴がある。入力のうち 2 つは、764288 が名指しした v4g の写しから読んでいる（作者は元と sha256 が一致と書く）
  - データの vt0・vtlp 自体は CC-BY-NC-SA-4.0（`isomer-evidence-features.md` §2）
  - A6 の判定（可・条件つき・危険）はしていない。762314 の Q6 と 764183（「reasonable delta」の幅）の答えが出るまで決めない
  - T・版 1 の判定は、もともと行 8・9 で危険（不可）なので変わらない
- x1full
  - README の「The scorer」の節には「bgunshui の公開の学習ノート `bgunshui/casmi26-scorer-train-public` で、train.parquet だけから学習した。設定は config_used.json」とある
  - 12/04 01:26 JST に `kaggle kernels pull bgunshui/casmi26-scorer-train-public -m` を試したが、取れなかった（権限のエラーの文面）。762314 の「作者の実行ノートは 403」と合う。判定は未確認のまま
- 未確認のまま
  - scorer-v2（763617 も回答 0 件）
  - combiner
  - rr8
  - `ranker_0.pkl`: `nb_base_312` のセル 20 とセル 23 が `casmi26-v3-models/**/ranker_0.pkl` を glob で探す。セル 23 はそのフォルダを VT の runner に渡す。どのデータセットの写しが当たるか、セル 20 と runner がそれをどう使うかは追っていない

**この取得で見つけた、ほかの主催者の回答**（origin/main と PR #366 の docs で、番号の `git grep` が 0 件だったもの）

- 763616（yuya、12/01 01:28 UTC。extlib-gnps-full のうち GNPS-NIST14-MATCHES 由来の約 117 行について）
  - 主催者 12/01 17:56 UTC の原文: "As clarified in discussion 745832, GNPS-NIST14-MATCHES is allowed for library matching and training because it has been in GNPS for many years. You are not required to remove it."
  - `rules-and-deps.md` の 11/21 の記録（117 行は可）と同じ向き。extlib-gnps-full が「危険（不可）」なのは生成コードが見つからないからで（`rules-and-deps.md` §2.3）、この答えは判定を変えない
- 762928（Shyam Shetty、11/29。競技データで学習した重みのライセンスについて）
  - 主催者 12/01 17:53 UTC の原文: "Yes, models trained on the competition data may be used in a winning solution and may be open sourced under MIT. That extends to models trained on a combination of the competition data and permissible external data (provided you comply with competition rules and licensing requirements)."
  - 自前で学習した重み（A′-fp16、版 1 のランカー、foldq）を MIT で出してよい向きの答え。764475 の問い 1（他の参加者の重み）への答えではない
- 761952（Michael Hernandez、2026-11-26 04:23 UTC、「Class 3: does an offline-enumerated derivative table count as de novo generation?」）
  - 問い: 許された構造プールに 1 段の変換を全構造へオフラインでかけて表に保存し、推論時に前駆体の質量で引く作りは、de novo の生成に当たるか
  - 主催者 2026-11-28 22:35 UTC（comment id 3560893）の原文（抜粋）: "Using the method you described to build up your retrieval database is allowed (with enumeration happening either offline or at inference time)." 同じ返信で "The class classifications are used for analysis purposes only and do not affect the scoring" とも書く
  - こちらの読み: vt0 の作り方（`derive.py` の 45 変換をプールに 1 回かけた表）は、方式としては許される向きの答え。再現性（A6）の判定とは別の軸で、判定は変えない
- 764460（0.520 のノートの投稿）のコメント 3 件は、どれも参加者のもの（主催者の返信は無い）

**750330 の追いの問い**（12/04 夕 追記、#365。12/04 18:04 JST に `kaggle competitions topics show enveda-CASMI26-molecule-id-mass-spectra/750330 --format json` で読んだ）

- URL: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330 （題は主催者 David Healey の「Clarification regarding permitted external data sources」、2026-10-17）
- 追いの問い: dead_signals_lab、2026-12-02 20:08:51 UTC（= 12/03 05:08 JST）、comment id 3563131。原文: "A follow-up on the two checkpoints named above (casmi26-fp-models-v2): their author's lineage file marks the binding between the published command and these specific checkpoints as unproven. For a team using them unchanged, would a retrain with the published scripts that matches within a reasonable delta be the evidence you expect?"
- 要旨: prvsiyan の casmi26-fp-models-v2 の 2 つの checkpoint（`fp_single_s2.pt`・`fp_merged_m1.pt`。同じ題の Amjath S の 11/19 の問い〈comment id 3557002〉が名指ししたもの）は、作者の lineage の記録で「公開したコマンドとこの checkpoint の結び付きは証明されていない」とされている。そのまま使うチームにとって、公開のスクリプトで学び直して reasonable delta の範囲で合うことが、主催者の求める証拠になるか
- 主催者の回答: **無い**（12/04 18:04 JST。commentCount 7 のうち主催者の返信は 11/22 の 2 件〈3558022・3558024〉で、どちらも追いの問いより前。3558024 の原文は §8.3 の問い 1 の行）
- 当たる部品: 行 10（prvsiyan の FP モデル）。T・版 1 が v4g の写し `casmi26-fp-models-v2/` で読み、F セル 32 の Engine 2 の特徴になる（§1.1 の表）。S は開かない（§1.1）
- 読み（こちらの読み。判定は変えない）: 行 10 は 764288 の名指しと同じく「可（条件つき）。回答待ち」のまま。T・版 1 の判定は、もともと行 8・9 で危険（不可）なので変わらない。S には当たらない

**12/05 の新しい題**（12/05 夕 追記、#365。12/05 18:10 JST に `kaggle competitions topics show enveda-CASMI26-molecule-id-mass-spectra/<id>` を表の形と `--format json` で読んだ）

- **765140**（Uais Amangeldi、2026-12-05 06:44:25 UTC、「LightGBM checkpoint on inaccesible dataset」）: commentCount 0（主催者の回答なし）
  - 問い（要旨）: V66AG の写しの系統（isomer-fusion の 0.521 など）が使う analog ranker の `analog_ranker3.txt` は、重みがノートの出力として公開されているが、学習のコードとデータは開けなくなったデータセットにある（説明には train.parquet の held-out の分子で学習したとある）。このチェックポイントは「学習コードと許可データがある」の要件を満たすか、自分で学び直すべきか
  - 当たる部品: どの候補にも当たらない見込み。版 1 のノート（PR #318 の `kernels/casmi26-ttp-ownfp-lgbm/notebook.ipynb`、sha256 `966b2efa…`）で `analog_ranker` は 0 件、FROZEN_B64 を 1 段復号した凍結（375,401 B）でも 0 件（12/05 18:1x JST に grep）。T のノートは grep していない（#317 issuecomment-7435073548 のレビューは、版 1 と T の違いを外側セル 0 の 1 行・セル 4 の 2 行・内側セル 37 だけとしている。T も 0 件の見込みだが未確認）。S は §1.1 の部品の表に無い
  - 読み（こちらの読み）: 750330 id 3558024 の一般の答え（公開の checkpoint は使えるが、学習コードと許可データを用意し再現できる責任は使う側）と同じ問いの具体例。判定は変えない
- **765106**（Charlotte Deng、2026-12-05 02:32:27 UTC、「External Data & Pretrained Model Disclosure」）: commentCount 0（主催者の回答なし）。問いではなく、書き手が自分の解法の外部データ・事前学習済みモデル（UltraMS・DreaMS・ICEBERG 2.1・GLACIER・PubChem/PubChemLite・COCONUT ほか）を開示する投稿。750330 にも同じ書き手の誘導のコメント（id 3564441、2026-12-05 02:37 UTC）がある
  - 本文は「December 7 (23:59 UTC) external data and pretrained model disclosure deadline」と書くが、規則・Overview の Timeline・主催者の題に開示の締切の記述は見当たらない（765066 と同じ。#365 issuecomment-7431108622）。公式の文面では未確認のまま。§10 の 12/7 は私たちが決めた区切りで、この締切とは別
  - 当たる部品: なし（開示の投稿で、判定に当たる主催者の答えではない）
- **765066**（12/04 23:09 UTC、MassSpecGym で事前学習した重み・CC BY-NC のデータ・Enveda-180）: commentCount 0。要約は #365 issuecomment-7431108622（12/05 昼）。この文書には今回足す
- **750330** の commentCount は 7 → 9。増えた 2 件は参加者のもの（Aravindhan Chandran id 3564178、2026-12-04 14:59 UTC、TIMS-Bench・ISDB を使えるかの問い／Charlotte Deng id 3564441、765106 への誘導）。主催者の最後の返信は 11/22 のまま

**回答待ちの題**（2026-12-04 01:23〜01:31 JST の commentCount。主催者の返事がまだ無いもの。L46: 毎回の段 1 でこの一覧の commentCount を読み直し、増えていたら開いてこの節に足す）

- 764288: commentCount 0。名指しの 6 データセット（§1.1）。当たる候補: T・版 1・S
- 764475: commentCount 0。公開の重み・事前学習済みのモデル・ライセンスの無い資産・MIST（§8.3）。当たる候補: T・版 1・S
- 762314: commentCount 2（削除 1、参加者 1）。0.509 の入力のファイルごとの可否 Q1〜Q8（上）。当たる候補: T・版 1。S には直接は当たらない
- 763617: commentCount 0。scorer-v2（Kaggle のライセンス欄が unknown）。当たる候補: T・版 1
- 764183: commentCount 0。賞の確認で、作り直して得た private のスコアで採点するのか失格にするのか。「reasonable delta」の幅。確認がメダルにも及ぶか。当たる候補: すべて
- 763883: commentCount 0。PubChem の構造だけの候補表（CID–SMILES の書き出しから自前で作る場合）。当たる部品: 行 15 の pubchem-tier の代わり（S の実行に要る部品、§1.1）
- 750330 の 12/02 20:08 UTC の追いの問い（dead_signals_lab）: commentCount 7。fp-models-v2 を公開のスクリプトで学び直し、reasonable delta の範囲で合えば証拠になるか。主催者の最後の返信は 11/22 02:58 UTC。当たる部品: 行 10（T・版 1）。詳しくは上の「750330 の追いの問い」
- 761272 の 12/02 20:08 UTC の追いの問い（dead_signals_lab）: commentCount 2。公開ノートから改変したコードも 3.6.b に入るか。主催者の返信は 11/23 17:39 UTC の 1 件だけ。当たる部品は数えていない
- 一覧から外したもの: 762228（commentCount 0、MIST の checkpoint）。どの候補も MIST を使わない（§8.3 の問い 4）

## 9. 結果を見る前に固定したこと・未確認の点

- 固定したこと（この文書の commit の時点で、照会 fold CV の点は 1 つも計算されていない。#317 issuecomment-7339911859）
  - 候補の順（V2 → V1+ → V1 → T）
  - 2 本目 = S
  - 区切り 12/11 23:59 JST（COMPLETE と、入力の版の記録・S の突き合わせ）。自前の部品のコードの置き場所は各提出の前
  - 帯の外のときの出し直しの条件（§3.1）
  - 帯 −0.08 と比べる相手
  - 凍結 12/12
  - オーナーに聞く日 12/12
- 未確認（12/11 23:59 JST までに埋める）
  - S の提出ノートと commit の突き合わせ（§1）→ **12/03 済み**（§1.1）。v2 プールの配布元と v4g の写しが同じバイトかは未確認
  - 764288 への主催者の答え（毎回の段 1 で読む）
  - 764475 への主催者の答え（同じく毎回の段 1 で読む。§8.3）
  - 762314・763617・764183・763883 と、750330・761272 の 12/02 の追いの問いへの主催者の答え（§8.4 の回答待ちの一覧。毎回の段 1 で commentCount を読み直す）
  - TTP の後段の scorer-v2・x1full・vt0・vtlp・combiner・rr8 の重みの再現性の判定（#312 の表は「見つからない」までで、A6 の点検は未実施）
    - **12/04 夜 更新**（§8.4）: vt0・vtlp は生成・学習のコードが公開された（MIT、12/01、作者が書いた穴あり）。判定は未確認のまま。x1full の学習ノートは取れなかった。scorer-v2・combiner・rr8 は未確認のまま
  - NPX・E180X が読む knowledge table・panel-benchmark、VT の `ranker_0.pkl`、F の S1（hengck23）の判定
  - 段 3 の包みをリポジトリに入れること（§1。§2 の 4 の条件。V1・V1+ の提出の前に済ませる）
  - V1 の提出の時間の実測（B5）
- この文書は、#195 B4 の文面とオーナーの決定の一部と違う（§8.1 の (a)〜(f)）。違いはオーナーの確定（Q0）で解く
- 回答待ちが残ったままの扱いと、12/12 にオーナーに出す形は §10（12/7 の確定形）に書いた

## 10. 12/7 の確定形（12/04 夕、#365）

この節は、主催者の回答待ちが残ったままでも 12/12 に推奨を出せるように、扱いを先に決めておくもの。ここで新しく決めるのは「回答が無いときの読み方」と「12/12 に出す形」だけで、§2〜§6 の規則の数（−0.02・−0.08・区切りの日時）と候補の順は変えない。12/06〜07 の回は、(i) の commentCount を読み直して、新しい回答の有無だけを足す。

**12/04 夕の時点の状態**（この節を書く前に確かめたこと）

- V1+ は候補から外れた: #352 の判定は**不採**（#352 issuecomment-7350954527、2026-12-02 15:48 UTC = 12/03 00:48 JST）。§3 の規則（`verdict3` が採用のときだけ候補）どおり。したがって 1 本目の候補の順は V2 → V1 → T（戻り先）になる
- V2: 版 2 の段 1 は他プロジェクトの MLX 待ち（見張り 85685 は 12/05 12:01 JST に時間切れ）。12/7 12:00 JST の打ち切りまでに照会 fold CV が回らなければ、§3 のとおり候補から外れる。ここでは結果を先取りしない
- V1: 未提出（12/04 18:0x JST の `kaggle competitions submissions` で、最新の提出は 59130845〈11/30、#314 の診断〉。版 1 の提出は無い）。提出の条件は §2・§3.1 のまま
- 依存（L43: 提出・提出予定のカーネルの kernel-metadata で、12/04 18:0x JST に取り直した）
  - T: `kaggle kernels pull taichiiiii/casmi26-ttp-baseline -m` → dataset_sources 15 件、kernel_sources `popwenman/casmi26-scorer-train-v80`、model_sources なし。§1・§8.3 と同じ集合
  - 版 1: PR #318 head `5ec8c6f`（今も同じ head）の `kernels/casmi26-ttp-ownfp-lgbm{,-v400}/kernel-metadata.json` → dataset_sources 16 件（T の 15 件 ＋ `taichiiiii/casmi26-v1-ranker-local`）、kernel_sources は v80 と `taichiiiii/casmi26-fpnet06-aprime-fp16`、model_sources なし
  - S: `kaggle kernels pull taichiiiii/casmi26-ranker-submit -m` → dataset_sources 6 件（pubchem-tier・attributed-v4g・fold-safe-fpnet・pubchem-popularity-prior・rdkit wheel・`taichiiiii/casmi26-ranker-code`）、kernel_sources・model_sources なし
  - 実行の経路（どのファイルを開き、並びに効くか）は §1.1 の 2 つの表のまま（S は 12/03 に c86647d の行番号で追った。T・版 1 は `lineage-reproducibility.md` §2 の「使われる場所」で、F のコードは追い直していない）

### (i) 回答待ちの題の一覧（最後に確かめた日時: 2026-12-05 18:10〜18:12 JST〈765140・765106・750330・763617・763883 は `topics show`、ほかは `topics list -s recent` の 1 ページ目の commentCount〉。12/04 18:04〜18:05 JST の取得の後の変化は下の「12/05 夕 追記」。12/07 00:00〜00:04 JST の読み直しは §12 (1)）

確かめ方（この段落と下の 764288〜761272 の各行は 12/04 18:04〜18:05 JST の取得のまま。12/05 の取得の結果は下の「12/05 夕 追記」）: `kaggle competitions topics show enveda-CASMI26-molecule-id-mass-spectra/<id> --format json` で各題を読み、`topics list -s recent --format json` の 1 ページ目（20 題）で新しい題・新しい返信を探した。主催者（Marie Killian・David Healey）の新しい返信は、12/04 01:31 JST の前回の取得の後には 1 件も無かった。

- 764288（名指しの 6 データセット、§1.1）: commentCount 0。当たる候補: T・版 1・S
- 764475（公開の重み・事前学習済みのモデル・ライセンスの無い資産・MIST、§8.3）: commentCount 0。当たる候補: T・版 1・S
- 762314（0.509 の入力のファイルごとの可否 Q1〜Q8、§8.4）: commentCount 2（削除 1、参加者 Edwin Hauwert 1）。主催者の回答なし。当たる候補: T・版 1
- 750330 の追いの問い（comment id 3563131、§8.4）: commentCount 7。主催者の最後の返信は 11/22 02:58 UTC で、追いの問いへの返信なし。当たる候補: T・版 1（行 10）
- 763617（scorer-v2）: commentCount 0。当たる候補: T・版 1
- 764183（賞の確認で作り直して採点か失格か、reasonable delta の幅、確認の範囲）: commentCount 0。当たる候補: すべて
- 763883（PubChem の構造だけの候補表）: commentCount 0。当たる部品: 行 15 の代わり（S の実行に要る部品）
- 761272 の追いの問い（comment id 3563130、公開ノートから改変したコード）: commentCount 2。主催者の返信は 11/23 17:39 UTC の 1 件（3558585）だけ。当たる部品は数えていない
- **12/05 夕 追記**（§3.1 の追記と同じく、12/06〜07 の回の範囲の外の追記）
  - 765140（analog ranker の checkpoint の学習コードが開けないデータセットにある、§8.4）: 投稿 2026-12-05 06:44:25 UTC、commentCount 0（前回の commentCount: 一覧に無かった〈前回の取得の後の投稿〉）。主催者の回答なし。当たる候補: なし（版 1 のノート・凍結に `analog_ranker` 0 件、§8.4）。答えは 750330 id 3558024 の読みの具体例になるので一覧に置く
  - 765106（外部データ・事前学習済みモデルの開示の投稿、§8.4）: 投稿 2026-12-05 02:32:27 UTC、commentCount 0（前回: 一覧に無かった）。主催者の回答なし。問いではないが、本文の「12/7 23:59 UTC の開示の締切」が主催者に確かめられるかを見るために置く（公式の文面では未確認）。当たる候補: なし
  - 765066（MassSpecGym の重み・CC BY-NC・Enveda-180、§8.4）: 投稿 2026-12-04 23:09:55 UTC、commentCount 0（前回: 一覧に無かった）。要約は #365 issuecomment-7431108622
  - 750330: commentCount 7 → 9（参加者の 2 件、§8.4）。追いの問い 3563131 への主催者の返信は無いまま
  - ほかの題の commentCount は前回と同じ: 764288・764475・762314・764183・761272 は `topics list -s recent` の 1 ページ目、763617・763883 は `topics show` で読んだ（どちらも 0）
- 一覧に入れないもの
  - 762228（MIST の checkpoint、commentCount 0）・764547（前駆体の質量、commentCount 0）: どの候補にも当たらない（§8.3 の問い 4、§8.4）
  - 745134 の 12/03 19:24 UTC の参加者の追いの問い（comment id 3563811、MARINA-DB を学習データに使えるか）: どの候補も MARINA-DB を読まない（3 候補の dataset_sources に無い）
  - 764460・755319・764820・764804・764763 の 12/03〜04 のコメント・題: どれも参加者のもので、主催者の返信は無い

### (ii) 回答が無いまま 12/12 を迎えた場合の扱い

- **回答の無い問いは、規則が変わったとはみなさない。** 判定は §1・§1.1・§8.3 の今の判定（`rules-and-deps.md` §2.1 の読み方）のままで、根拠は既にある主催者の一般の答え（745841 id 3533343、748882 id 3538202、750330 id 3558024、754292 id 3550245、756893 id 3553098、761460 id 3560886、751373 id 3545025）だけ
- 各候補の資格の読み
  - **T**: 危険（不可）のまま。行 8・9（Engine 2 が読む、754292・756893 の一般の答え）で決まっていて、回答待ちの題（764288・764475・762314・750330・763617）の答えは、行 8・10 などを緩める向き（762314 の Q3・Q6、750330 の追いの問い）にも働きうるが、回答が無い間はこの判定のまま。役割は §3.1 の 1 本目の戻り先だけ
  - **版 1（V1）**: 危険（不可）のまま（T から行 1・2 を除いただけ、§1）。回答待ちの題の当たり方は T とほぼ同じ（762314 の Q1 では行 3A・3B・4 が残る）。それでも 1 本目の候補に残るのは、根拠がオーナーの方針だけだから（§3。手元の検証にも再現性にも根拠は無い）。§2 の 1〜4 を 12/11 23:59 JST までに満たすことが条件
  - **S**: §2.1 の判定で危険の行を持たない、のまま。ただし 764288（v4g・pubchem-tier の名指し）・764475 の問い 1（行 17 の fold-safe FPNet）と問い 3（ライセンスの欄が `other`・`unknown` の資産）は、答えしだいで S を危険にしうる。回答が無い間は、750330 id 3558024（学習コードと許可データがあれば公開の checkpoint を使える。行 17 の学習コードはキットにある）と 761460（使わないファイルは再現しなくてよい）で読み、2 本目に残す。条件は §2 の 4（入力の版・取得日の記録、12/11 23:59 JST）と、行 6 の v2 プールの「版か取得日の記録」（3545025）
- **どの順で外すか**
  - 回答待ちを理由に候補を外すことはしない。外すのは、§2 の 1〜4 を満たせなかったときと、主催者の回答で判定が「危険」に変わったときだけ。そのときの移り先は §3・§3.1（1 本目: V2 → V1 → T）と §4（2 本目: S、使えなければ Q2）のまま
  - オーナーが 12/12 に「回答待ちの危険のある候補を外す」を選んだ場合に外す順は、危険の重い順に **T → 版 1 → S**
    - 根拠は再現性だけ（Public は使わない）: T は危険（不可）の行 8・9 に加えて行 1・2 も回答待ち（762314 Q1）に当たる。版 1 は T から行 1・2 を除いたもの。S は §2.1 で危険の行を持たない唯一の候補
    - V2（12/7 12:00 JST までに採用になった場合だけの候補）は版 1 と同じ形の危険を持つ（§1）ので、外すときは版 1 と同じ位置で一緒に外す
    - T と版 1（と V2）を両方外すと、1 本目に置ける候補が無くなる。その場合に 1 本目をどうするか（S だけにする・新しい構成を作る）は、この文書では決めず Q0 で聞く

### (iii) 回答が来た場合に読み替える節

回答が来たら、まず §8.4 に原文・日時・comment id を足し、次の節の「主催者の答えによる分かれ」のどちらに当たるかを書く。規則の数と候補の順は読み替えない（§8.2 の「聞かないこと」）。

- 764288 → §1.1 の「§1 の判定の見直し」と「主催者の答えによる分かれ」、§4 の 12/03 追記、§8.2 Q2 の 12/03 追記。`rules-and-deps.md` §2.2 の行 6〜10・15・19
- 764475 → §8.3 の「主催者の答えによる分かれ」、§8.2 Q2 の 12/03 夕 追記
- 762314 → §8.4 の 762314 の「当たる部品」と vt0・vtlp の「判定への影響」、§1 の T・V1 の内訳（行 1・2・3A・3B・4・8・9・10・11a〜c）
- 750330 の追いの問い → §8.4 の「750330 の追いの問い」、§1.1 の行 10 の見直し
- 763617 → §1 の「生成コードが見つからない」の scorer-v2、§9 の未確認
- 764183 → §0 の再現性の判定の決め方と §2 の 4（「reasonable delta」の幅が判定の読みに入る）、§8.4 の vt0・vtlp の判定
- 763883 → §1.1 の「pubchem の段と v4g を外した S」と行 15
- 761272 の追いの問い → §2 の 4（自前の部品のコードの置き場所。版 1 のノートは TTP を元にしている）
- 答えで S が危険になったら → §1.1 の S の代わり（新しい提出が要る）と §8.2 Q2。作るか・出すかはオーナーの判断で、12/12 の凍結の後は作らない（§6）

### (iv) 12/12 の凍結と、オーナーに出す 2 本の候補の形

- **凍結**: 12/12 00:00 JST から新しい開発をしない（§6、#195 B12）。12/11 23:59 JST までに、各候補の §2 の 4 の記録（コードの置き場所の commit、入力の版か取得日、モデル・ランカーの sha256）を提出の Issue にそろえる。12/12 に (i) の題をもう一度読み直し、その時点の状態を Q0 に添える
- **オーナーに出す形**（12/12 JST、1 回、§8.2 の Q0・Q2・Q3 と同じ問いの中で）。どちらも **Public で選ばない**（Public は §5 の −0.08 の確認だけ。S 0.282・T 0.511 は参考として添え、選択には使わない）
  - **(1) 手元の検証で最良の自前の構成**（1 本目）: 候補の順は V2 → V1 → T（V1+ は #352 の不採で外れた）。手元の検証（照会 fold CV）が根拠になるのは V2 と V1 の上下だけで、V1・T の上下には手元の検証の根拠が無い（§3、§8.1 の (c)）
    - V2 を V1 より上に置く根拠: **手元の検証**（照会 fold CV の事前登録 `fpnet-v2-prereg.md`。採用のときだけ）
    - V1 を T より上に置く根拠: **オーナーの方針**だけ（11/22 の枠、11/26 の決定 3、11/29 の指示。§3）
    - T を戻り先に置く根拠: **この文書の規則**（11/26 の決定 3〈オーナーの方針〉の戻り先を 1 本目に当てはめた新しい規則で、オーナーの決定そのものではない。§3.1、§8.1 の (b)。Q0 で確かめる）
  - **(2) 再現性を満たす構成**（2 本目）: S
    - 根拠: **再現性**（§2.1 で危険の行を持たない唯一の候補）と**オーナーの方針**（11/22 の決定 1 の「再現できる枠」）。手元の検証で次点として選んだものではない（§4、§8.1 の (d)）
  - 各候補について出すもの: 提出の ref と COMPLETE の記録、ノートの版と commit、依存（上の kernel-metadata の集合と §1.1 の実行の経路）、モデル・ランカーの sha256、再現性の判定、(i) の回答待ちのうち当たる題とその時点の commentCount、並びの根拠の種類（手元の検証／再現性／オーナーの方針）
  - ルーティン 15「CV が良いもの ＋ 性格の違うもの」との関係: (1) が CV の良いもの（ただし CV で並ぶのは V2・V1 の間だけ）、(2) は再現性の要件を満たすことで性格が違う。両者が食い違うところは、オーナー 11/22 の決定（Private で決まる・床＋再現できる枠）をルーティンより優先する
- （**12/06 朝 注記**: 次の 1 行は §11 (2) で置き換えた。元の文は残す）
- #369（c3 の候補源 CH2）は、§3 の候補の順に無い。判定が採用になっても、この文書の規則では最終の候補に足さない。足すには版 1 との組み合わせの新しい提出が要り、12/12 の凍結の後（§6: 新しい開発・提出をしない）では作れないので、12/12 の Q0 では選べない。足すかどうかをオーナーに聞くなら、凍結の前（12/11 の昼の提出の区切りより前）に別の問いとして出す（この文書では決めない）
- 返事が無いまま締切に近づいたときは §8.2 の Q3 のまま（12/13 18:00 JST にもう一度だけ聞く。事前の許可も確定も無いまま、こちらから最終を選ばない）

## 11. オーナー 12/06 の指示「自前を既定」の反映（12/06 朝、#365、カード t_70e32021）

この節は、オーナー 12/06 の指示を §3・§10 (iv) の既定の候補と、写しに戻す条件として写すもの。規則の数（−0.02・−0.08・0.431・区切りの日時）、§2 の 1〜4 の条件、1 本目の候補の順（V2 → V1 → T。出典は §10 (iv)〈§3 の順から V1+ を除き、§3.1 の戻り先 T を足した順〉。12/7 の追記で出典を直した）は変えない。書いた時点（2026-12-06 07:3x〜08:0x JST）で読めた事実: V1（59382970）は COMPLETE・Public 0.473、V1 ＋ CH2 の commit run（`taichiiiii/casmi26-ttp-ownfp-lgbm-ch2` version 1、12/06 05:20 JST に push）は `kaggle kernels status` で QUEUED、V1 ＋ CH2 の提出はまだ無い（Public は無い）。

### (1) 原文と扱い
- 原文（オーナー 2026-12-06）: 「自前学習したものを積極的に使用して下さいね」
  - 記録: `workspace/casmi_daily/owner_approval_2026-11-30.md` の「追加の指示 2026-12-06」20 行（リポジトリの外）
- 扱い（同 21 行）: 自前学習の部品を既定にする。写しへ戻すのは、壊れている（−0.08 より悪い）か規則違反のときだけ。使わないなら理由を書く。最終 2 本の確定は引き続きオーナーに伺う
- この文書での読み
  - §3 の「V1 系統を T より上に置く根拠はオーナーの方針だけ」に、12/06 の指示が方針の根拠として 1 つ加わる。手元の検証・再現性の根拠が無いことは変わらない（§3、§8.1 (e)）
  - 12/06 の指示は、事前に決めた手元の検証の不採（#350）をくつがえす根拠にはしない（こちらの読み。下の (2) の #337、Q0 で確かめる）

### (2) 既定の候補（1 本目）
- **V2 の扱い（順は変えない）**: V2 が 12/7 12:00 JST までに `fpnet-v2-prereg.md` の規則で採用になり、§2 の 1〜4 を満たした場合は、§3 のとおり V2 を先に見る（V2 も自前学習の FPNet）。下の既定は、V2 が候補にならないときの V1 の位置のもの。V1 ＋ CH2 は V1 の位置を替えるだけで（#387 (f)）、順は V2 → V1（条件を満たせば V1 ＋ CH2）→ T。#387 (e) の push・提出の優先（版 1 → V2 → 版 1 ＋ CH2）も変えない
- **既定 = V1（版 1、ref 59382970、COMPLETE、Public 0.473）**
  - 帯（§5、相手 T 0.511）: 0.473 ≥ 0.431 で「壊れていない」
  - 自前学習の部品: FPNet A′-fp16（kernel_sources `taichiiiii/casmi26-fpnet06-aprime-fp16`）と、A′ の出力で学び直した LightGBM 4 本（`taichiiiii/casmi26-v1-ranker-local`）
  - 依存（L43。PR #391 head `e2e3410` の `kernels/casmi26-ttp-ownfp-lgbm/kernel-metadata.json` を 12/06 07:4x JST に読んだ）: dataset_sources 16 件 = T の 15 件 ＋ `casmi26-v1-ranker-local`、kernel_sources = `popwenman/casmi26-scorer-train-v80` ＋ `casmi26-fpnet06-aprime-fp16`、model_sources なし。§10 の 12/04 の取得（PR #318 head `5ec8c6f`）と同じ集合
- **V1 ＋ CH2 に既定を替える条件**（すべて。#387 issuecomment-7415162791 (d)(e)(f) の条件のまま）
  - #387 (e) 5 の配線の関門（OWN_FPNET・OWN_RANKER・OWN_CH2 の行と CH2_T4REC の 1 行）と B5 ≤ 16,200 s を満たす
  - 提出が 12/11 12:00 JST まで（#387 (e) の区切り）で、採点が COMPLETE
  - 帯: Public ≥ Public(V1) − 0.08 = **0.393**（#387 (d)）、かつ Public ≥ **0.431**（#387 (f) の推奨の線、§3・§5 の V1 系統の線）
  - §2 の 1〜4
  - V1 と V1 ＋ CH2 の間の選びに Public の差は使わない（0.473 との上下を見ない）。根拠は #369 の照会 fold CV の採用（c3 +0.02815 [+0.02281, +0.03378]）と 12/06 の指示（CH2 は自前の候補源と、CH2 の行で学び直した自前のランカーを足す）
  - 依存（同じ head の `kernels/casmi26-ttp-ownfp-lgbm-ch2/kernel-metadata.json`）: dataset_sources 16 件 = T の 15 件 ＋ `casmi26-v1ch2-ranker-local`、kernel_sources は V1 と同じ、model_sources なし。CH2 のコードはノートに埋め込み（`scripts/submit/make_ttp_ownfp_lgbm_ch2_kernel.py` 14 行）。V1 との違いは dataset 1 件の入れ替え（`casmi26-v1-ranker-local` → `casmi26-v1ch2-ranker-local`、どちらも自前のランカー）だけで、件数は 16 件のまま
  - 条件を 1 つでも満たさなければ既定は V1 のまま（V1 ＋ CH2 は診断の提出として記録だけ）。T には戻らない
- **#387 (f) との違い（拘束力のある事前登録の上書き）**: #387 issuecomment-7415162791 は拘束力のある事前登録で、(f) は「12/11 12:00 JST より前に別の問いで聞く。返事が無いまま 12/11 12:00 JST を過ぎたら #365 の規則のまま（V2 → V1 → T）で、推奨どおりには替えない」としていた。この節は、オーナー 12/06 の指示（`owner_approval_2026-11-30.md` 21 行）を根拠に (f) を上書きする（12/06 の指示を V1 ＋ CH2 の既定の根拠にしたのは**こちらの読み**。原文は「自前学習したものを積極的に使用して下さいね」で V1 ＋ CH2 を名指ししていない。Q0 で確かめる。12/7 の追記で足した）: 上の条件を満たしたときの V1 ＋ CH2 を推奨の既定にし、返事が無いときに V1 のままにする戻りを取り消す。別の問いは立てず、12/12 の Q0 の中で確かめる（確定はオーナー）。この上書きは #365 と #387 にコメントで記録する。#387 (f) の「問いに必ず書く違い・限界」の 3 点（違いは 2 つ・TTP の後段での効きは測っていない・帯の相手を版 1 にしたこと）は Q0 にそのまま書く。この書き替えは V1 の Public（0.473）を見た後、V1 ＋ CH2 の Public を見る前に書いた。数（0.393・0.431）は変えていない
- §10 (iv) の最後の「#369 は §3 の候補の順に無い。……この文書では決めない」は、この (2) で置き換える（元の文は残す）
- **59130845（#337、Public 0.499）は候補にしない**
  - 中身: kernel `taichiiiii/casmi26-ttp-ownscorer-full` version 1（PR #337 head `c633452f`、draft）。T の v80 スコアラー（`OURS_BUNDLE`）を、#314 で自前学習した full 1 本（sanpier kit を同じ構成・設定・train.parquet だけで学び直したもの。PR #337 の `docs/research/ttp-scorer-swap.md` 6・219 行）に替えた 1 点の診断提出（#314 issuecomment-7263911229、結果 7271557727）
  - 依存（L43。`c633452f` の `kernels/casmi26-ttp-ownscorer/kernel-metadata.json` を 12/06 07:4x JST に読んだ）: dataset_sources 15 件で T（同じ commit の `kernels/casmi26-ttp-baseline/kernel-metadata.json`）と集合が一致、kernel_sources なし（v80 を外した）、model_sources `taichiiiii/casmi26-own-scorer/PyTorch/full/1`
  - 実行の経路: `OURS_BUNDLE` はセル 7 の `_swap_to_ours`（20 行）で選ばれ、(a) セル 7 62〜77 行の neural_ours、(b) セル 7 81 行の外の候補の点、(c) セル 23 8 行の VT_CFG の 3 本目に入る（`ttp-scorer-swap.md` 50〜68 行）。ほかのセルは T とバイト一致（PR #337 本文）
  - 理由 1（手元の検証）: 結果の前に固定した #350 の判定が**不採**（#350 issuecomment-7260297839: enveda_v1 −0.0616 [−0.1004, −0.0239]、v3_c2n −0.0294 [−0.0708, +0.0120]、v3_c1 −0.0086 [−0.0404, +0.0230]）。#350 本文 57〜59 行「不採: Public の帯にかかわらず、最終の構成に自前スコアラーの差し替えを入れない」。12/06 の「使わないなら理由を書く」の理由はこれ
  - 理由 2（再現性）: 依存は T と同じ 15 件なので、F の行 8・9 と TTP の extlib-gnps-full・FR 3-25 の危険（不可）を T と同じに持つ。自前にしたのは v80（§1 の行 20「可〈条件つき〉」）だけで、危険は減らない
  - 理由 3（組み合わせ）: V1・V1 ＋ CH2 は今も v80 を読む（上の kernel_sources）。V1 に自前スコアラーを足した構成は、照会 fold CV も commit run も事前登録も無く、12/12 の凍結（§6）までに作らない
  - 0.499 が V1 の 0.473 より高いことは選びに使わない（§0・§5）

### (3) 写しに戻す条件
- 「写しに戻す」= 1 本目を T（59069840）にすること。戻すのは次のどちらかのときだけ
  - **壊れている**: V1 の Public < **0.431**（= T 0.511 − **0.08**、§5）。V1 は 0.473 なので、いまは戻さない。V1 ＋ CH2 が (2) の帯の外のときは V1 に留まり、T には戻らない（#387 (d)・(f)）
  - **規則違反**: 主催者の回答で、自前の部品（A′-fp16・自前のランカー・CH2）が使えないと決まったとき
    - F・TTP から受け継いだ部品（§1 の行 8・9、extlib-gnps-full、FR 3-25 など）で不可になった場合は、T も同じ理由で当たるので、写しに戻しても解決しない。その場合は §10 (ii) の外す順と §8.2 の Q0 で扱う
- −0.08 は `owner_approval_2026-11-30.md` 21 行（12/06 の扱い）と §5 の値で同じ。ここで変えない
- §3.1 の区切り（12/11 23:59 JST に COMPLETE が無ければ T）は、V1 が既に COMPLETE なので当たらない。出し直しの規則（§3.1）は変えない

### (4) オーナーに伺うこと
- 最終 2 本の確定は、これまでどおり 12/12 の Q0（§8.2）でオーナーに伺う。この節の既定は推奨で、確定ではない
- Q0 に足すこと: 12/06 の指示の反映（1 本目の既定 = V1、(2) の条件を満たせば V1 ＋ CH2）、#337 を入れない理由（(2)）、#387 (f) の違い・限界の 3 点、§3 の「片方だけを提出する」との違い（V1 と V1 ＋ CH2 を両方出すこと。2 本の間の選びに Public は使わない、#387 (f)）、#387 (f) を上書きしたこと（(2)）、(1) の読み（12/06 の指示で #350 の不採をくつがえさない）
- 2 本目は §4 のまま S（再現性の枠）
  - S の並びに効く学習済みの重みは fold-safe FPNet（§1 の行 17、dmitriigluzdov）で、自前学習ではない
  - 12/06 の指示は 1 本目の既定にだけ写す。自前学習の部品を持つ候補（V1・V1 ＋ CH2・#337）は、どれも 1 本目と同じ危険（不可）を持つので、2 本目の「再現性の枠」を満たさない（§4）。この読みも Q0 で確かめる

## 12. 12/7 の追記（2026-12-07 00:0x JST、#365、カード t_976db72a）

この節は、§10 の前置き「12/06〜07 の回は、(i) の commentCount を読み直して、新しい回答の有無だけを足す」と、#365 issuecomment-7447086911 の決定（#366 のマージは 12/7 の回に主催者の新しい回答を確かめてから判断する。残った nit 2 件は 12/7 の回の追記で直す）によるもの。規則の数（−0.02・−0.08・0.393・0.431・区切りの日時）、§2 の 1〜4 の条件、候補の順（1 本目 V2 → V1〈§11 (2) の条件を満たせば V1 ＋ CH2〉→ T、2 本目 S）は変えない。

### (1) §10 (i) の読み直し（取得 2026-12-07 00:00:03〜00:01:04 JST）

確かめ方: 各題を `kaggle competitions topics show enveda-CASMI26-molecule-id-mass-spectra/<id> --format json` で読み（題の間を 4 s 空けた）、全コメントの `authorName` に主催者（Marie Killian・David Healey）がいるか、12/05 の取得の後（2026-12-05 09:10 UTC 以降）のコメントが誰のものかを見た。「前回」は §10 (i) の 12/05 18:10〜18:12 JST の値。

- 764288（名指しの 6 データセット）: 前回 0 → 今 0。主催者の発言なし
- 764475（公開の重み・事前学習済みのモデルほか）: 0 → 0。主催者の発言なし
- 762314（0.509 の入力のファイルごとの可否）: 2 → 2。最後のコメントは 2026-12-03 10:43 UTC（参加者）。主催者の発言なし
- 750330 の追いの問い（comment id 3563131）: 9 → 11。増えた 2 件はどちらも参加者（sixer srinath 3564620、2026-12-05 12:51 UTC。Se Xi 3564649、2026-12-05 14:14 UTC、GNPS/MassIVE 由来のスペクトルと NIST の制限の問い）。主催者の最後の発言は 11/22 02:58 UTC（Marie Killian 3558024）のままで、3563131 への返信なし（11 件は #365 issuecomment-7454713737 の 12/06 17:4x〜17:5x JST の読みと同じ。時刻は訂正コメント 7454715235 による）
- 763617（scorer-v2）: 0 → 0。主催者の発言なし
- 764183（賞の確認で作り直して採点か失格か）: 0 → 0。主催者の発言なし
- 763883（PubChem の構造だけの候補表）: 0 → 0。主催者の発言なし
- 761272 の追いの問い（comment id 3563130）: 2 → 2。主催者の発言は 11/23 17:39 UTC の 3558585 だけのまま
- 765140（analog ranker の checkpoint）: 0 → 1。増えた 1 件は参加者（Edwin Hauwert 3564557、2026-12-05 10:23 UTC、「失格の理由になると思うが、主催者が決めること」の趣旨）。主催者の発言なし
- 765106（開示の投稿）: 0 → 0。主催者の発言なし
- 765066（MassSpecGym の重みほか）: 0 → 0。主催者の発言なし

一覧に無い新しい主催者の回答の探し方（取得 2026-12-07 00:01:09〜00:04:15 JST）:

- `topics list -s recent --format json -p 1〜4` の 80 題（12/05 09:10 UTC 以降に立った題は 31。ほとんどが参加者の「External Data & Pretrained Models Disclosure」の投稿）。題の投稿者で主催者の名は `davidhealeyenveda`（750330・741359）だけ（Marie Killian の username は確かめていないので、この数え方は David Healey の題についてだけ言える）
- 主催者が立てた 741359（Welcome、15 件）は最後のコメントが 2026-11-12 で、主催者のコメントなし。765292（"Data Disclosure" forum posts、前回 一覧に無い → 4 件）は 4 件とも参加者
- 一覧の 1〜3 ページのコメントのある題から、上の一覧に無く 12/05 前後に動きのありそうなものを選んだ 12 題（1〜3 ページのコメントのある題のうち 760105・756912・763616・762928・762842・761952 は開いていない）（740671・765368・765419・765316・748524・765273・755319・765258・764804・764820・745134・764460）を `topics show` で読んだ。12/05 09:10 UTC 以降のコメントは 8 件で、すべて参加者。主催者の発言は 745134 の 10/14〜11/17 の 5 件（Marie Killian）だけで、新しいものは無い
- 結論: **12/05 の取得の後、主催者の新しい発言は見つからなかった**（`topics show` で読んだ 25 題〈(i) の 11 題・741359・765292・上の 12 題〉と一覧 4 ページの範囲で。全題は読んでいない）

### (2) §10 (iii) の当てはめ
- 新しい主催者の回答が無いので、(iii) の読み替えは当たらない。扱いは §10 (ii)（回答の無い問いは規則が変わったとはみなさない）のまま
- 規則の数・候補の順を変える必要のある内容は無い。#366 のマージを止める理由（計画 2026-12-06 夜 項目 2 の手順 6）は当たらない
- 12/7 23:59 UTC は登録とチームの合流の締切で、開示の締切ではない（#365 issuecomment-7454713737）。この読み直しでも、主催者が開示を求めた発言は無かった

### (3) 7447086911 の nit 2 件の直し（commit 565dc95）
- nit (a): §11 の前置きの「1 本目の候補の順（V2 → V1 → T、§3・§10 (iv)）」の出典を、§10 (iv)（§3 の順 V2 → V1+ → V1 から V1+ を除き、§3.1 の戻り先 T を足した順）に直した
- nit (b): §11 (2) の「#387 (f) との違い」に、12/06 の指示を V1 ＋ CH2 の既定の根拠にしたのは**こちらの読み**（原文は V1 ＋ CH2 を名指ししていない。Q0 で確かめる）と添えた

### (4) V2 の 12/7 12:00 JST の打ち切り
- 事実だけ: 2026-12-07 00:0x JST の時点で、V2 の照会 fold CV は回っていない（このマシンに版 2 の段 1・CV のプロセスは無い〈`ps`〉、見張り 85685 は動いていない、#315 の最後のコメントは 2026-12-01 22:52 UTC で V2 の CV の結果は無い）
- 12:00 JST の打ち切りの記録（§3 のとおり候補から外れるかどうか）は、12:00 の後の回が書く。ここでは先取りしない

## 13. 12/07 00:07 JST 以降の #365 の記録への参照（2026-12-08 夕、#443、カード t_251b0e99）

この節は参照の一覧だけで、**この記録では何も決めない**。規則の数・§2 の 1〜4 の条件・候補の順は変えず、§0〜§12 の文も変えない。各コメントの中身はここに写さないので、原文を読む。1 行の要約は原文から書いたもので、要約と原文が食い違うときは原文が正しい。

- 範囲: #365 のコメントのうち、このファイルを最後に変えた commit 4401841（2026-12-07 00:07:30 JST）より後に投稿されたもの全部（2026-12-08 17:59 JST に `gh api repos/…/issues/365/comments` で数えて 10 件。投稿者はすべて taichiiiiiiii）
- 日時は各コメントの `created_at`（UTC）と、それに 9 時間を足した JST。どのコメントも `updated_at` は `created_at` と同じ（編集されていない）

1. 2026-12-06 15:13:40 UTC（2026-12-07 00:13:40 JST）[7459668647](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7459668647): §10 (i) の読み直し（12/05 の取得の後、主催者の新しい回答は無し。読んだのは 25 題と一覧 4 ページの範囲で、全題ではない）、§12 の追記と nit 2 件の直し、PR #366 のマージ（merge cbd5f88）の記録
2. 2026-12-06 15:13:48 UTC（2026-12-07 00:13:48 JST）[7459670547](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7459670547): 直前のコメント 7459668647 の見出し「12/7 夜 #2」を「12/06 夜 #2」に直す訂正（中身は変わらない）
3. 2026-12-06 15:56:23 UTC（2026-12-07 00:56:23 JST）[7460289932](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7460289932): 版 1 ＋ CH2（59431552）が COMPLETE・Public 0.468 で帯の内（壊れていない）。#387 7447087103 の条件をすべて満たすので、§11 (2) により 1 本目の V1 の位置の推奨の既定は V1 ＋ CH2（確定は 12/12 の Q0）とした記録
4. 2026-12-06 21:40:35 UTC（2026-12-07 06:40:35 JST）[7465457981](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7465457981): 12/12 Q0 の下書き（何も決めていない）: 規則が今の事実で出す形、候補ごとの §2 の 1〜4、手元の検証・再現性・Public（参考）の表
5. 2026-12-07 03:03:43 UTC（2026-12-07 12:03:43 JST）[7470413464](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7470413464): V2 の 12/7 12:00 JST の打ち切りの記録（§12 (4) が「12:00 の後の回が書く」としたもの）: 照会 fold CV は回っておらず、§3 のとおり V2 は 1 本目の候補から外れる
6. 2026-12-07 08:47:29 UTC（2026-12-07 17:47:29 JST）[7476694262](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7476694262): Q0 の下書きへの追記（決めない）: 候補の順に無い変種「L ＋ 自前の部品（#422）」の行と、主催者 12/07 の回答 2 件（764288 comment 3565256・762314 comment 3565261）の原文
7. 2026-12-07 15:17:22 UTC（2026-12-08 00:17:22 JST）[7486579743](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7486579743): 主催者の発言を全題で数えた記録（決めない）: 計 126 件（コメント 123・題の本文 3）、2026-12-07 以降（UTC）は 2 件で、どちらも 7476694262 に記録済み
8. 2026-12-07 20:27:01 UTC（2026-12-08 05:27:01 JST）[7495132142](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7495132142): 最終候補（V1 ＋ CH2・V1・T・S と、候補の順に無い L）ごとの B5（時間）・B11（推論の工学）の確認表（読むだけ、決めない）
9. 2026-12-08 02:18:32 UTC（2026-12-08 11:18:32 JST）[7503187576](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7503187576): 締切の後の事実（チーム統合の公式の締切 12/7 23:59 UTC を過ぎ統合はしていない、開示は投稿していない）と、参加者の題 765862・765815 の GPU の待ち行列の遅れの報告の記録（決めない）
10. 2026-12-08 02:29:24 UTC（2026-12-08 11:29:24 JST）[7503476608](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/365#issuecomment-7503476608): 7495132142 の「見つけていない」20 セルの追記（読むだけ、決めない）: 埋めた 0、一部 4、残る 16

## 14. オーナー 12/08 夜の回答「(a) 銅を優先」による追補（2026-12-09 00:30 JST、#365）

オーナーに 3 択で伺い（(a) T 0.511 ＋ 59130845 0.499 ／(b) T ＋ 版 1＋CH2 ／(c) 版 1＋CH2 ＋ 版 1）、回答は「a」。あわせて「再度計画を立てて、進めて下さい」（#365 issuecomment-7521032718）。その後、Discord で「推奨でどんどん進めて下さい」（Issue のコメントは無い。記録は運用側の owner_approval_2026-11-30.md の 12/09 の項）。
再計画は独立レビュー（Claude Opus、別セッション）で FAIL → FAIL → PASS（3 回目、条件つき）。この節は、上の節のうち変える所だけを書く。書いていない所は変えない。

### 14.1 変える所（理由はすべてオーナーの (a)）
| 節 | 元の決まり | 追補 |
|---|---|---|
| §0 | 写しを順位のために出し直さない。Public で選ばない | 公開系統 e160 版 2（jnliang、.ipynb sha256 `373dbb42…2ffb`）の写しを **1 本だけ**出す（候補 A）。系統の選びには (a) に従って Public を使う。kozykappa（近傍 8→12 の定数）と sanpier（Public の採点から正解を読み解く作り）は出さない（公開ノート表 11・13 番の判断は変えない） |
| §2 の 2（B5） | 見える 400 分子の実測 × 1.24 ≤ 16,200 s | A には当てない。代わりに 32,400 s（9 h）から作った線: e160 の時刻の関門（14.3）のどれでも「経過（または所要）× 1.24 ≤ 閾値 × 0.9」。飛ばされた・打ち切られた段が 1 つでもあれば提出しない。全体の 7.26 h は補助の線 |
| §2 の 4 | 入力の版とコードの置き場所の記録（期限 12/11 23:59 JST） | A にも当てる |
| §3・§4 | 1 本目 = 版 1 系、2 本目 = S | 既定は **T 59069840 ＋ 59130845**（オーナーの名指し）。A の採点の後は (a) の「Public の上位 2 本」をそのまま当て、推奨は A ＋ T。A の Public が T（0.511）以下なら既定に戻す。S は外す |
| §6 | 凍結 12/12 00:00 JST、12/12〜14 の提出は 0 | 変えない。A の push は 12/10 15:00 JST まで、提出は 12/11 12:00 JST まで。出し直しは時間内なら 1 回まで |
| §8 | 伺いは 12/12 に 1 回 | A の採点が出た時点（見込み 12/10〜11）に前倒し。返事の期限は 12/14 12:00 JST。返事が無ければ T ＋ 59130845。画面での選択は 12/14 18:00 JST まで（手段はオーナーに伺う。選択の印のスクリーンショットを #365 に残す） |
| §10 (iv)・§11 (2)(4) | 59130845 は候補にしない ほか | オーナーが名指ししたので、59130845 を既定の 2 本目に置く |

### 14.2 変えないこと・正直に書くこと
- **写しで銅に入ることはほぼ見込めない。** 順位表（2026-12-08T15:04:25 UTC、順位の付く 7,134 チーム）で、上位 10% の 713 位は 0.531 の同点 835 チーム（174〜1008 位）の中にある。同点は先に出した順（一般の決まり。このコンペの規則の文面では未確認）なので、今から出す写しは塊の後ろに付く。0.531 のチームは 0.526〜0.527 の版も 2 本目に選べる。A を出す価値は期待順位の改善（自チームは 2,410 位）で、銅ではない。
- 失格になった提出は外れ、他方は残る（753502 id 3558037）。T・59130845・A は 3 本とも、主催者 12/07 の回答（作り方のコードと許されたデータが要る）に当たる重みを持つ同じ級の危険。A を足して増える危険は小さい。
- A は自前で学習した部品を含まない。12/06 夕の「自前で学習し直せる改善を毎回最低 1 件」は凍結まで満たせない（外部の事実: 凍結まで約 72 h に対し、FPNet の学び直しは MPS 21.46 h〈#441〉＋段 1 ＋ commit run 4〜9 h ＋待ち 1〜12 h ＋採点 約 7 h で、検証もできない）。止めてよいかは、最終 2 本の伺いと一緒に聞く。
- A のノートは非公開で push する（他人のノートの写しを自分の名前で公開しない）。コードは 1 バイトも変えない。

### 14.3 e160 版 2 の時刻の関門（コードから列挙、2026-12-09）
探し方: コードセル 39 個、その中に base64/base85 で埋め込まれたモジュール 31 個（lzma 25、zlib 1、そのまま 4、凍結パイプラインのノート 1〈コードセルごとに分けて読む〉）、文字列リテラルとして持たれている Python の原文 2 個（セル 8・11 のモジュールの中）の計 117 個の原文を対象に、時間に関わる語を正規表現で grep した。当たった 111 行の全文と正規表現は `docs/research/final-selection-rule/e160_time_gates.txt`。下の表はその要約。独立レビュー 2 回の指摘（セル 10・11・12・23・33・36、凍結ノート）を取り込んだ。**これで全部とは言い切れない**（当たるかは grep の語に依存する）。提出の前の関門 f は、この表と txt の全行に当てる。

| 場所 | 名前 | 値 |
|---|---|---|
| セル 1 | TIME_GUARD_HOURS | 7.5 h（これを過ぎると任意の段を飛ばす） |
| セル 1 | N1C_DL1_SESSION_S / P5_TAIL_SESSION_S / FR325_SESSION_S | 8.2 h / 8.6 h / 8.4 h（二度代入は最後に効く値） |
| セル 1 | APRIOR_SESSION_S / NPX_SESSION_S / UNIQ_SESSION_S / E180X_SESSION_S | 8.65 h / 8.72 h / 8.75 h / 8.80 h |
| セル 1 | 段ごとの上限 N1C_DL1 / P5_TAIL / FR325 / APRIOR / UNIQ / UNIQ_FP / NPX / E180X | 1,800 / 5,400 / 2,400 / 1,500 / 1,800 / 1,200 / 1,200 / 900 s |
| セル 10（と 8 のモジュール） | 残り時間での分岐（リテラル）と PHYSICAL_POST_SECONDS | 8.55 h。残りが 180 s 未満なら飛ばす（skipped_due_to_runtime_budget）。apply の max_seconds = min(1,500 s, 残り − 120 s)。超えた分子は reason=time_budget で元のまま |
| セル 12（と 11 のモジュール） | 公開リランカーの time_budget | 8.65 h から残りを計算し、240 s 未満なら飛ばす（skipped_because_of_kaggle_runtime）。time_budget = min(960 s, 残り − 180 s)。モジュール側の既定は 900 s |
| セル 15 | N1C_DL1_SESSION_S の関門 | **働かない**（参照する SESSION_START がノートのどこにも定義されておらず、経過がいつも 0。定義されているのは NB_T0 だけ） |
| セル 23 | NPF のセッションの関門（リテラル）と _NPF_CAP_S | 8.7 h。cap = min(1,200 s, 残り − 400 s) |
| セル 19〜24 のモジュール | 各段の「残りが少なければ飛ばす」線 | FR325 300 s、APRIOR 450 s、UNIQ 300 s、NPX 450 s、NPF 600 s、E180X 180 s 未満で飛ばす。P5 tail に高速版の上限 1,800 s |
| セル 33 | VT overlay のセッションの関門と BUDGET_S | 8.75 h − 900 s（実質 8.5 h）。BUDGET_S = min(6,000 s, 残り)。段の上限で最大。中のランナーに STALL_S 900 s。残りが 600 s 以下なら assert で止まる |
| セル 36（e160 本体の融合） | セッションの関門と ICEBERG・GLACIER の予算 | 8.75 h − 300 s から残りを計算。残りが 240 s 未満で rerun のとき、段ごと飛ばす（skipped_session_guard）。予算 _bgt = rerun なら min(1,500 s, max(120 s, (残り − 360 s) × 0.45))、rerun でなければ 240 s。**commit run（rerun でない）と採点の再実行で予算が違うので、commit run の出力は再実行の出力と同じにならない** |
| セル 32 | analog の子プロセス | timeout 900 s |
| 凍結パイプライン（セル 6 の中のノート。コードセルの番号で 20・22・24・31） | エンジンの子プロセスと ICE・GL・N1 の予算 | eng_runner・pc_runner は timeout 4 h。GL_BUDGET 4,000 s。N1_BUDGET は rerun なら 1,200 s、でなければ 600 s。ICE_BUDGET の代入は 300 しか見つからない（本番の値は未確認） |
| セル 32 | ANALOG_MAX_HOURS / ANALOG_END_HOURS / ANALOG_LOOP_CAP_S | 6.5 h / 7.25 h / 2,700 s |

### 14.4 入力（2026-12-08T15:14 UTC に API で取得）
データセット 23 件とカーネル 1 件（popwenman/casmi26-scorer-train-v80）は、すべて公開。データセットの最終更新は、最も新しいもので 2026-12-03T08:01:39 UTC（jnliang/casmi26-scorer-v11-isomercross）で、e160 のノートの最後の実行 2026-12-06T20:04 UTC より前。ライセンスは CC BY-NC-SA 4.0 が 8、CC0 が 6、Other が 6、Unknown が 2、Apache 2.0 が 1。作者がどの版を付けて実行したかは、最終更新の日付だけでは確かめられない（版が 2 以上のデータセットが 8 件）。作者の出力との行ごとの一致（1 位 396/400 以上）で確かめる。取れなければ同じコードの ozertuu 版 228 の出力、それも取れなければ採点の後に「A の Public が 0.526 − 0.08 を下回れば選ばない」で確かめる。

### 14.5 push の前後に必ず行うこと（計画 §5 と同じ）
- push の直前に、入力 24 件を正確な ref で取り直し、14.4 の版・更新日から変わっていないことを確かめる。変わっていれば push しない。
- push の直前に `kaggle quota` を記録する。残りが 18 h を下回れば、出し直しの予備は無いものとして記録する。
- 作者の出力（submission.csv とログ）は push の前に取り、取れたかどうかを記録する。
- push の後に、ノートが非公開であることを確かめ、#365 に記録する。
