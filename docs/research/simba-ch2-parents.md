# 調査: SIMBA の編集距離の予測で CH2 の親を選び直す案（#369 の次の段）

Issue #388（親 #3）。カード 2026-12-04 夜 項目 3（F2: 成果の出ている手法の入力の調査）。**学習・推論・インストールはしていない**（文書だけ）。採否はしない。

## 要点
- 今の CH2 の候補源（#369、判定 adopt）の親は「Engine.analogs の先頭 100（スペクトルの類似の順）のうち an_sim ≥ 0.3 の先頭 6」（`stage3_ch2.py` の `parents_of`、`gen_min_sim`・`gen_n_analog`）。到達は c3 の 112 / 3,449（`c3-ch2-edit-reach.md`）
- SIMBA（Piedrahita Giraldo et al., bioRxiv 2026）は、2 本の MS/MS から「部分構造の編集距離」（0〜4 と ≥5 の 6 クラス）と MCES 距離（0〜40）を予測する双子の transformer。親を「スペクトルが似ている」順ではなく「構造が 1 編集で近いと予測される」順で選ぶ道具の候補になる
- ただし、**模型より先に測るべき天井と、模型の要らない比較の腕がある**: CH2 の編集で作る候補は、質量の窓 max(0.004 Da, 10 ppm) を通らなければ捨てられる。つまり届く親は「中性の質量 = 照会の質量 ∓ CH2（14.01565 Da）」の親だけ。この質量の条件で親を選ぶ規則（下の A0、模型なし）と、正解を使った天井（C_100・C_lib）を先に数え、天井と A0 の差が MDE に届かなければ SIMBA を学習しない、という順にする（§6）
- 配布の重み（Zenodo 15275257）は **CC BY-NC 4.0** で、MassSpecGym（FPNet の split の np 構造の 90.2% と重なる。TC の照会 fold との重なりは未測定。§3）で学習しているので、照会 fold の CV に使うと漏れる恐れがある。使うなら CASMI train で照会 fold ごとに自前で学習する（コードは Apache-2.0）
- 付加イオン: 配布の模型・前処理は単一電荷のプロトン化体（[M+H]+）だけ。train の 52.16%、可視の test のスペクトルの 79.1%（959 / 1,213）、可視の test の分子の 366 / 400 が [M+H]+ を 1 本以上持つ（§4、今回数えた）
- 費用: 正解ラベル（MCS の計算）が支配的で、論文は 2 億 0511 万組のラベルを計算した（論文に計算機の記載は無い。コードの `tools/slurm/*.slurm.sh` と既定の num_nodes 10・num_workers 60 から、クラスタで計算したとみられる）。手元では組を絞っても数時間〜の CPU と MPS の学習が要る見込み（どれも未測定。§6 の手順 0 と試しで測る）。12/11 昼の凍結までに版 1 ＋ CH2 の提出の段取り（#387）と並べて回せるかは、手順 0 の結果で決める

## 1. 出典
### 開いて確かめたもの（2026-12-05 00:0x〜00:2x JST）
1. **Piedrahita Giraldo JS, Da Silva KM, Zare Shahneh MR, Wang M, Laukens K, De Vijlder T, Bittremieux W. "Learning interpretable structural similarity from tandem mass spectra for small molecule analog discovery." bioRxiv 2026.06.17.733050（v1、2026-06-23 掲載、査読前）。** DOI: https://doi.org/10.64898/2026.06.17.733050
   - PDF（https://www.biorxiv.org/content/10.64898/2026.06.17.733050v1.full.pdf）を web_extract で本文・方法・補足図の説明まで全 16 ページ読んだ（独立レビューでは同じ URL の web_extract が base64 しか返さず、curl で PDF〈16 ページ〉を落としてローカルで本文を読んで数値を照合した）。HTML の全文のページと headless のブラウザは Cloudflare に止められた（429・"Attention Required"）。Wayback には写しが無かった
   - プレプリントのライセンス: CC BY 4.0（PDF の各ページの表記と bioRxiv API の `license: cc_by`）
2. **bioRxiv API**: https://api.biorxiv.org/details/biorxiv/10.64898/2026.06.17.733050（題・著者・掲載日・ライセンス）
3. **コード** https://github.com/bittremieuxlab/simba（既定ブランチ dev、shallow clone の HEAD `ed28c05658a6b886f9854d4fd1a4a4395009b1f5`、2026-06-30。読むだけ、インストールはしていない）
   - LICENSE: Apache License 2.0（ファイルの先頭で確認）。`pyproject.toml`: `requires-python = ">=3.11,<3.12"`、`numpy>=1.24.0,<2.0`、torch・pytorch-lightning・depthcharge・myopic_mces など
   - README（raw、dev）: 配布の模型は MassSpecGym で学習、"positive ionization mode for protonated adducts"。性能の目安（Apple M3 Pro 36 GB で 10 万スペクトルの埋め込み約 1 分、1 照会 × 10 万で約 10 秒）は README の記載で、こちらでは測っていない
   - `simba/core/data/loaders/loaders.py` 250〜265 行: ionmode が positive、adduct が `M+`・`[M+H]+`・`M+H` のスペクトルだけを通す（adduct の欄が無ければ警告して通す）
   - `simba/configs/model/simba_default.yaml`: transformer d_model 256・5 層・8 head、編集距離は `n_classes: 6`、MCES は `max_value: 40`、`threshold: 20`。`simba/configs/preprocessing/default.yaml`: `use_only_protonized_adducts: true`、scaffold の SHA-256 で 10 バケットに分ける（train 8・val 1・test 1）
   - `simba/core/chemistry/edit_distance/edit_distance.py` 716〜771 行: 編集距離は `rdFMCS.FindMCS` の MCS と「MCS から出る結合」の数。Tanimoto < 0.2 は 666（遠い）、**重原子 > 40（`GetNumAtoms() > 40`）は NaN**、MCS が両方の分子の半分未満なら NaN
4. **Zenodo 15275257**（API https://zenodo.org/api/records/15275257）: 題 "SIMBA models"、2025-04-24、**license cc-by-nc-4.0**。ファイル `best_model_20250422_only_massspecgym.ckpt`（52,763,790 B）、`MassSpecGym.mgf`（281,832,568 B）、`casmi2022_spec_df.pkl`（304,627 B）
5. **MassSpecGym の HF データセットカード**（API https://huggingface.co/api/datasets/roman-bushuiev/MassSpecGym）: `cardData.license = mit`
6. **競技データ**: `train.parquet` の `adduct`・`ingest_lib` の 2 列と `test.parquet`（可視）の `adduct`・`molecule_id` を読んで数えた（§4。読むだけ、peak footprint 87 MB）

### 開き直していないもの・未確認
- 主催者の回答 757307「MassSpecGym and MIST models are fine」: `docs/research/mist-massspecgym.md` の記録による（今回は開き直していない）。SIMBA の重み・CC BY-NC の重みを使ってよいかの主催者の回答は**無い**（探していない）
- 論文の補足図 1〜4 の数値は図の説明文の値だけ（図そのものの値は読めない）
- 「CH2 を 1 つ挿入・削除した組の編集距離が SIMBA の定義で 1 になるか」は**未確認**（MCS の取り方で 1〜2 になりうる。§6 の手順 0 で #369 の 112 組を RDKit だけで数える）
- CASMI の付加イオンの構成（[M+Na]+、多量体など）での SIMBA の性能: 論文に無い

## 2. 論文の本文の数値（PDF から）
- 学習データ: NIST20 1,026,712 ＋ MassSpecGym 231,104 スペクトル → 前処理（InChI/SMILES あり、単一電荷のプロトン化の前駆体だけ、強度 1% 未満の除去、上位 100 ピーク、前駆体 ±0.1 m/z の除去、6 ピーク未満の除去、√強度 → L2 正規化）の後 **328,555 スペクトル・42,774 化合物**
- 分割: Murcko scaffold で train 80% / val 10% / test 10%（262,316 / 34,491 / 31,748 スペクトル）。組の数 train **205,114,315**、val 3,716,098、test 3,670,290
- ラベル: MCES は myopic MCES 1.0.1、閾 20（20 未満は厳密、以上は近似）、上限 40。編集距離は「MCS から出る結合の数の和」。組の除外: Tanimoto（RDKit 2048 bit）< 0.2、重原子 > 60、MCS がどちらかの分子の 50% 未満（**コードは重原子 > 40 で NaN**。§1-3。食い違いの理由は未確認）。RDKit 2023.9.4
- 模型: 双子の transformer（Depthcharge 0.3.2、5 ブロック、隠れ 256）、前駆体の m/z を先頭のトークンにし、その出力を埋め込みにする。編集距離の頭は 6 クラスの順序つき分類（二乗で減る soft target の交差エントロピー、頻度の逆数で抜き出し）、MCES の頭は埋め込みの cosine を 0〜40 に線形で直した回帰（対数風の変換と 10 ビンの重み）。2 つの損失は不確かさの重み（Kendall et al.）で合わせる。前駆体の m/z に最大 1% の一様ノイズ、ピークを最大 10% 落とす増強
- 結果（NIST20 ＋ MSG の模型、test の組）: MCES の Spearman **0.93**、編集距離の 6 クラスの釣り合わせた正解率 **50%**。MSG だけの公開模型（7,013 万 5,880 組で学習）: Spearman **0.89**、正解率 **42%**（補足図 1）
- analog の検索（CASMI 2022 の 158 スペクトルのうち、ライブラリにある化合物を除いた **132** 照会、NIST20 ＋ MSG ライブラリ）: 上位 10 の中の最良の正規化 MCES の中央値 SIMBA **0.17**・DreaMS 0.15・MS2DeepScore 0.19・Spec2Vec 0.21・modified cosine 0.23。正規化 MCES 0.3 で 2 値にした ROC の FPR 5% での TPR: SIMBA **70%**・DreaMS 36%・MS2DeepScore 47%・Spec2Vec 25%・modified cosine 18%。GNPS ライブラリ（53,618 スペクトル）では中央値 SIMBA 0.18・DreaMS 0.20、TPR SIMBA 62%・DreaMS 30%（補足図 2）
- 読み（こちらの解釈）: 論文の評価は「上位 10 の中に構造の近い analog があるか」で、**1 編集の差の親を先頭 6 に入れられるか**を直接は測っていない。6 クラスの正解率 42〜50% は、0 と 1 を分ける力が十分かをこの数からは言えない（混同行列の図の値は読めない）

## 3. 学習データとライセンス
- コード: **Apache-2.0**（使う・改変する・解と一緒に出すことができる）
- 配布の重み（Zenodo 15275257）: **CC BY-NC 4.0**。競技の解への組み込みの可否は主催者に確かめていない。この案では**配布の重みを使わない**（下の漏れの理由もある）
- 配布の重みの学習データ MassSpecGym: **MIT**（HF のカード）。主催者 757307 は MSG と MIST の模型は問題ないとしている（既存の記録）
- 漏れ: `mist-massspecgym.md` の測定では、MSG（train ∪ val ∪ test の和）は v3_c1 の正解と 1 構造、v3_c2 と 0 構造しか重ならないが、FPNet の `split.parquet` の np（265 構造）の **90.2%**、hold（55,102 構造）の 10.3% が MSG にある。TC の照会 fold（c1・c2・c3）の構造と MSG の重なりは**未測定**だが、同じ np 寄りの構造が多いので重なる前提で扱う → 配布の重みは TC の照会 fold CV には使わない。v3 での参考の値にとどめる
- 自前の学習に使うのは競技の `train.parquet` だけ（外部データなし）。コード（Apache-2.0）と学習の手順を解と一緒に出せば、再現性の決まりを満たせる見込み（主催者の基準 756893 との照合は、使う段になったら別に行う）

## 4. 付加イオンの制約
- 配布の模型・前処理は単一電荷のプロトン化体だけ（論文の前処理 (ii)、loaders.py、`use_only_protonized_adducts: true`）。`spectrum_processing.py` 58 行に "This assumes [M+H]x charged ions" の TODO がある。模型の入力に付加イオンの欄は既定で使わない（`use_adduct: false`）
- 競技のデータ（2026-12-05 00:1x に数えた）:
  - train 2,539,608 スペクトルのうち `[M+H]+` 1,324,585（**52.16%**）。次は `[M-H]-` 18.34%、`[2M+Na]+` 7.48%、`[M+Na]+` 7.01%、`[2M+H]+` 3.62%。enveda-180 では `[M+H]+` 51.01%
  - 可視の test 1,213 スペクトルのうち `[M+H]+` 959（**79.1%**）、`[M-H]-` 193、`[M+CH2O2-H]-` 31、`[M+Na]+` 22。分子では **366 / 400** が `[M+H]+` を 1 本以上持つ（可視の test。隠された test の構成は分からない）
- 案での扱い: SIMBA の入力は照会の `[M+H]+` のスペクトル（複数あれば各々で予測し、最小の予測距離を取る規則を前もって固定する）。`[M+H]+` を持たない照会は今の親（an_sim の先頭 6）のまま（fallback）。親の側（ライブラリのスペクトル）も `[M+H]+` だけを使う。c3 の照会のうち `[M+H]+` を持つ数は**未測定**（手順 0 で数える）
- 自前で学習するときに付加イオンを広げる（`use_adduct: true` で [M+Na]+ なども入れる）案は、配布の設定と違う形になる。最初は配布と同じ [M+H]+ だけにし、広げるかは手順 0 の「[M+H]+ を持たない c3 照会の数」を見てから別に決める（決めるのは数を見る前の事前登録で）

## 5. 照会 fold で漏れの無い自前の学習の設計
- 単位: TC の照会 fold（nplib・syn・np・plusk）ごとに 1 本。fold k の模型は、fold k の照会の構造（canonical key、別名を含む）を学習の組から**すべて**除いた train の構造だけで学習する。#369 のランカーと同じく、v3 用の模型は v3 のキーの群を除いて別に学習する（v3 に full-train の模型を使わない）
- 入力: `train.parquet` の `[M+H]+` のスペクトル（列 ms2_mzs・ms2_normalized_intensities・precursor_mz・adduct・normalized_smiles だけを row group ごとに読む。全部読むと約 33 GB になるため）。前処理は論文と同じ（§2）
- 組とラベル: 全組は無理（論文の 2 億組。上の要点のとおり、クラスタとみられる）。この用途で要るのは「親の候補（質量 = 照会 ∓ CH2 の窓、§6）の中で 0〜2 編集の近さを見分ける」ことなので、組を (i) |Δ質量| が CH2 の窓に入る組をすべて、(ii) 同じ数の無作為の組（Tanimoto の制限なし。< 0.2 の組はコードのとおり 666 = ≥5 のクラスのラベルになり、遠い組の例として学習に入る）に絞る。(i) の組の数は手順 0 で数える（未測定）。ラベルは SIMBA のコードの関数（`simba_solve_pair_edit_distance`・`simba_get_edit_distance`、MCES は myopic MCES）をそのまま使う。コードの扱いは: Tanimoto < 0.2 は除外ではなく 666（遠い = ≥5 のクラス）、重原子 > 40 は NaN、MCS の原子数が**両方**の分子の原子数 // 2 未満なら NaN、MCS が 2 原子未満なら NaN。論文とは 2 か所食い違う（重原子の上限 60 と 40、MCS の 50% を「どちらか」で落とすか「両方」で落とすか）。どちらもコードの扱いに合わせ（ラベルを作るのはコードなので）、NaN になる組の割合を記録する（CASMI の np の照会は大きい分子が多い見込みで、ここで落ちる割合が大きければ案自体を止める理由になる）
- 学習の設定: 模型の形は `simba_default.yaml` のまま（d_model 256・5 層・8 head、編集距離 6 クラス、MCES 上限 40）、最適化は `training/default.yaml` のまま（Adam lr 1e-4・batch 128・勾配の clip 1.0）。ハイパラの探索はしない（`simba-sweep` は使わない）。コードが実際に読む設定と、読まない設定を分けて書く（clone `ed28c056` を grep して確かめた）:
  - コードが常に行うもの: 頻度の逆数での抜き出し（`simba/workflows/training.py` 280〜322 行、`SimilarityWeightSampler` と `CustomWeightedRandomSampler`。論文の設定と同じ）と、学習の組ごとに確率 0.5 での増強（`multitask_dataset.py` 20・367 行の `prob_aug=0.50`）。増強 `augment()`（`augmentation.py` 25〜46 行）が呼ぶのは順に: `normalize_max`、`peak_augmentation_removal_noise`（確率 0.5、基準ピークの最大 1% の無作為の閾より弱いピークを落とす）、`peak_augmentation_max_peaks`、`add_false_precursor_masses_positives`（確率 0.2、前駆体の質量に ±1% の一様ノイズ。**2 本とも 1 本目の質量から作る**ので、その組では 2 本の前駆体の質量の差が消える）、`random_peak_dropout`（確率 0.5、上限のピーク数〈max_num_peaks〉の幅に 0 で埋めた配列の枠の int(10%) を無作為に 0 にする。埋めた 0 の枠も対象なので、実際に落ちるピークの数はスペクトルごとに変わる）、`masking_metadata`（確率 0.5 で ionmode と電荷・adduct・ce・ion_activation を群ごとに確率 0.5 で 0 にし、残りの 0.5 ではすべてを 0 にする。precursor_mass は消さない。既定の設定〈`use_adduct`・`use_ion_mode`・`use_ce` が false〉ではこれらを模型が読まないので、この用途には効かない）。コメントアウトされているのは `add_noise_to_precursor_mass`（28 行）と `add_false_precursor_masses_negatives` など。論文の「前駆体の最大 1% のノイズ」「ピークの最大 10% を落とす」は、それぞれ上の 2 つにあたり、違いは確率と形（ピークは埋めた配列の枠の 10%、質量は 2 本とも 1 本目から）だけ。どれもコードのまま使う
  - 記録（この用途での注意、変えない）: 親の選び直しでは「2 本の前駆体の質量の差 = ±CH2」が大事な手がかりだが、上の `add_false_precursor_masses_positives` は学習の組の約 10%（0.5 × 0.2）でその差を消す。変えるとコードの設定から外れるので、このまま使い、効き目は §6 の腕の比較で見る（ここを結果を見て変えることはしない）
  - `training/default.yaml` にあるが、どの .py からも読まれない欄: `data.val_split`・`data.test_split`・`data.max_spectra_train`・`_val`・`_test`・`sampling.use_resampling`・`augmentation.enabled`・`augmentation.intensity_scale`・`augmentation.peak_removal_prob`。これらは設定しても効かないので、上書きの対象にしない
  - train / val / test の分け方は、SIMBA の前処理（`workflows/preprocessing.py` 139 行 → `TrainUtils.train_val_test_split_bms`、`preprocessing.n_buckets`・`train_buckets`・`val_buckets`・`test_buckets`、既定は scaffold のハッシュで 10 バケット・val [8]・test [9]。ただしスペクトルに `fold` の欄があれば、`force_scaffold_split: true` でない限りハッシュを使わずその欄で分ける）で決まる。既定のままだと学習の構造の約 10% が SIMBA の test に取られるので、**分け方は自前で作る**（ここで固定）: 試験の集合 = 照会 fold そのもの。学習の構造は scaffold のハッシュで、内部の検証（val）2%・SIMBA の test 1%・残りをすべて学習（train）に分ける。SIMBA の test を空にしないのは、前処理が train・val・test のすべてに `TrainUtils.get_unique_spectra` を呼び（`workflows/preprocessing.py` 169〜174 行）、空の split ではログの `len(all_spectra) / len(unique_smiles)`（`train_utils.py` 261 行）が 0/0 で止まるため（コードを読んで確かめた。走らせてはいない）。SIMBA の test 1% の値は記録だけで、判断には使わない。この分け方は各スペクトルの `fold` の欄（train / val / test）として前処理に渡す（`force_scaffold_split: false` のまま。`train_utils.py` 97〜114 行が `fold` の欄で分ける）。理由は漏れの決まりと収束の決まり（結果を見て選んだものではない）
  - 上書きするのは: `preprocessing.max_spectra_train`・`_val`・`_test` = 使うスペクトルの全部（既定は 10,000・1,000,000・1,000,000。train の 10,000 は試し用。資源の決まりで決める）、`hardware.accelerator: mps`（資源）、停止の規則（下）
  - 停止: 決まった step ごとに内部の検証を測り、K 回続けて改善が x% 未満なら止める・ReduceLROnPlateau・最良の内部検証の checkpoint を残す・学習曲線を保存・再開できる形（プロジェクトの収束の決まり。コードの `early_stopping_patience` は既定 0〈無効〉なので自前で足す。N・K・x と上限 step は学習の前に Issue に書いて固定する。照会 fold・v3・LB は見ない）
- 資源の決まり: ローカルの MPS（PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6、LOW=0.5）、重いジョブは 1 本だけ、memory_pressure の空きで起動を判断し memguard で守る。Python 3.11・numpy < 2 の別の venv（uv）が要る（今の .venv は使えない見込み。作るのは使う段になってから）
- 埋め込みの使い方: 照会と親の候補をそれぞれ埋め込み、編集距離の頭で (予測の最頻クラス, 期待値) を出す。並べる鍵は「編集距離の期待値 → MCES の予測 → an_sim」の順（論文は MCES を主、編集距離を同点の解消に使ったが、この用途は 1 編集の近さが目的なので編集距離を主にする。この順は測る前に固定し、結果を見て入れ替えない）

## 6. 測り方と費用の見込み
### 腕（比べる相手は今の CH2 = #369 で adopt になった形）
- **A0（模型なし）**: 親 = 先頭 100 の analogs のうち、中性の質量が「照会の質量 ∓ 14.01565 Da」の窓（CH2 の候補の受け入れと同じ max(0.004 Da, 10 ppm)）に入るもの、an_sim の順、先頭 6、sim ≥ 0.3 の下限は付けない。A0 は「質量で届きうる親だけを選ぶ」新しい規則と「下限を外す」ことの 2 つを含むので、**下限なしを A0 の定義としてここで固定し、下限ありと下限なしの 2 形を測って比べたり選んだりはしない**（定数を結果で選ばないため。窓を通らない親の CH2 の候補はどうせ捨てられるので、下限は質量の条件を満たす親を落とす働きしかしない）
- **S1**: A0 と同じ集合を SIMBA の予測で並べ、先頭 6（A0 と違うのは窓に入る親が 7 本以上ある照会だけ）
- **S2**: 親の候補を先頭 100 の外（ライブラリ全体の、質量の窓に入る構造）に広げ、SIMBA の予測で並べて先頭 6
- 候補の生成・受け入れ（ch2_edit.py sha256 d687d067…76c5、standardize → score_key → 重複除去 → 質量の窓 → 指紋）、親あたり 60・照会あたり 150 の上限、段 1〜3 の作り直しは #369 と同じにする。1 点だけ #369 と違う: 生成の候補は親の an_sim をランカーの特徴 `sim` として持つ（`stage3_ch2.py` の `gen_ch2`、`psim = an_sim[an_sid.index(psid)]`）が、S2 の先頭 100 の外の親には an_sim が無い。S2 ではこの親の `sim` を、照会と親のスペクトルの類似を Engine.analogs と同じ関数で計算し直した値にする（ここで固定。欠損や 0 の固定値にはしない）

### 手順 0（正解を使う天井。記録だけで採否に使わない。学習の前に行う）
- C_100: 先頭 100 の analogs のどれかから CH2 の 1 編集で正解（canonical key）が作れる c3 照会の数
- C_lib: ライブラリ全体の構造のどれかから作れる c3 照会の数
- reach(A0): A0 の到達の数（模型なしで測れる）
- そのほか: c3 照会のうち `[M+H]+` を持つ数、#369 の到達 112 組（親, 正解）の SIMBA の定義での編集距離の分布（RDKit だけで数える）、S2 の学習の組 (i) の数、MCS の 1 組あたりの秒（1,000 組の試し）
- **止める規則（数える前にこの文書で固定）**: 1 照会の到達の上がりは #369 の値で約 0.877 / 3,449 ≈ 0.00025（c3 の MRR）。この 0.877 は an_sim ≥ 0.3 の親から届いた照会の値で、A0・S2 の親（an_sim が低いか無い）から届く照会では低いかもしれない。そのため下の 31 照会は**楽観寄りの線**（届いても順位が低ければ、31 を越えても MDE に届かないことがある）。CV c3 の差の 95% 区間の半分の幅は約 0.0055（[+0.02281, +0.03378]）で、MDE ≈ 2.8 × 0.0028 ≈ **0.0078 ≈ 31 照会**。そこで
  - C_100 − reach(A0) < 31 なら S1 は作らない（並べ方を完璧にしても先頭 100 の中では MDE に届かない）
  - C_lib − max(reach(A0), 112) < 31 なら S2 も作らず、SIMBA の学習はしない
  - A0 が今の 112 より 31 以上多く届けば、A0 自体を #369 と同じ規則（下）で測る別の事前登録を出す（模型が要らない）

### 段 1〜3 の判定（作る場合。#369 の事前登録 issuecomment-7372638901 と同じ規則・同じ照会）
- TC の照会 fold CV で c1（2,251）・c2（4,691）・c3（漏れ 78 を除く 3,449）: 3 組すべてで (腕 − 今の CH2) の 95% CI 下限 ≥ −0.02、1 組以上で下限 > 0
- c3 の到達の数と、届いた照会のうち上位 25 の数（新しく届いた照会だけと全体の両方）
- C1: v3_c1 の差の下限 ≥ −0.02。C2: v3_c2 の上位 25 の数が腕 ≥ 今の CH2。v3 は A′ が正解を学習で見ている（v3_c1 193/200・v3_c2 197/200）ので、#369 と同じく「2 腕の間の害の点検」としてだけ読む
- c1・c2 の害は損の照会を (a) 新しい候補が正解の上、(b) 既存の入れ替え、(c) 25 位の外、(d) 模型の違いだけ、に分けて数える（#369 の事後の分析と同じ分け方）

### 費用の見込み（どれも未測定。手順 0 と試しで測ってから計画に入れる）
- 手順 0: CPU。#369 の到達の走り（親 6 本、3,527 照会）は、12/03 朝が 386 s・peak footprint 3.85 GB（`c3-ch2-edit-reach.md`）、12/03 夜の順位の走りが 425.65 s・3.82 GB（`pollers/c3edit/` の夜の結果の記録）。C_100 は親が最大 100 本だが、質量の窓で先に絞るので編集を当てる親は少ない見込み → 1 時間未満の見込み。C_lib は質量の索引を引くだけなら同じ程度
- ラベル（MCS）: 1 組あたりの秒が未測定。仮に 20 ms・500 万組なら CPU 約 28 h（8 並列で約 3.5 h）。NP の大きい分子で FindMCS が長引く恐れがあり、時間の上限を付ける（上限で切れた組は NaN として数える）
- 学習: 1 fold あたりの MPS の時間は未測定（模型は 5 層・256 の小さい transformer。Zenodo の checkpoint は 52.8 MB）。照会 fold 4 本 ＋ v3 用 1 本 = 5 本。他のプロジェクトの MLX が動いている間は起動しない
- 推論: README の目安では 10 万スペクトルの埋め込みが約 1 分（M3 Pro）。train の `[M+H]+` は 132 万スペクトルなので、1 模型あたり十数分の見込み（未検証）
- 日程: 凍結（12/11 昼）までに、版 1 ＋ CH2 の提出の段取り（#387）と GPU・ローカルの資源を取り合う。手順 0（CPU 1 時間未満の見込み、未測定）だけを先に行い、止める規則に当たらなかった場合に限って学習の事前登録を出す。凍結までに S2 の CV が終わらない見込みが高ければ、提出の候補にはしない（記録として残す）

## 7. 次（提案。この PR ではしない）
- 手順 0 のスクリプトと事前登録（上の止める規則をそのまま写す）を別のカードで行う。CPU だけ、学習なし
- A0 は模型の要らない構造の変更なので、SIMBA より先に結果が出る。SIMBA の価値は「先頭 100 の外（S2）」にあるかどうかで決まる

## 記録
- 読んだ版: SIMBA dev `ed28c056`（clone はリポジトリの外の scratch、インストールなし）、bioRxiv v1 PDF
- 学習・推論・インストール 0、提出 0、Kaggle への push 0、GPU 0
