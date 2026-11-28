# 調査: GLACIER の合成スペクトルで FPNet の学習データを増やす案 — 漏れの条件と費用（#329）

計画 2026-11-29 朝 項目 6（日報 Q5・C3 の続き）。**版 3（版 2 の後）の候補にするかを決める材料**で、版 2（#315、`fpnet-v2-prereg.md` で固定）には入れない。学習・生成・GPU は使っていない。ローカルの数え上げ 1 本（11 s、最大 RSS 1.27 GB）だけ。

印: **確認** = 一次資料（論文の本文・表、ファイル、こちらの集計）を開いて確かめた。**未確認** = 資料が見つからない、または今回は確かめていない。**推測** = こちらの読み。

## 出典

1. H. Liu, R. Bushuiev, I. Lightheart, M. Manjrekar, A. Bushuiev, M. Lederbauer, F. Jozefov, Y. Wang, S. Hassoun, J. Sivic, J. Taylor, R. Wang, D. Healey, T. Pluskal, C. W. Coley, "MassSpecGym in the Wild: Uncovering and Correcting Evaluation Pitfalls in AI-Driven Molecule Discovery", arXiv:2606.19624v2（v1 2026-06-17、v2 2026-10-29）。https://arxiv.org/abs/2606.19624v2 ・ https://arxiv.org/html/2606.19624v2 。ライセンス **CC BY 4.0**（abs ページの license リンクと HTML の表記、**確認**）。著者名は abs ページの `citation_author` から（**確認**）。著者に主催側の David Healey（Enveda）が入っている（**確認**。主催者回答 742991・744338・745841 の回答者と同じ名前）
   - 読んだ範囲: HTML 版の全文（タグを外して 129,847 文字）のうち §4.2（Table 1 を含む）、付録 A.2.1・A.2.2、§6.1 の MIST 4M-aug の段落、§7、付録 A.5。Table 3・5 の数値の行は読んだが、この文書では使わない
2. 既存の調べ: `docs/research/glacier-iceberg-provenance.md`（#86。ms-pred の設定・学習コード・Kaggle の重み・主催者回答 748882 の当てはめ）、`outputs/research/msg_overlap.json`（`scripts/research/msg_overlap.py`。v3 と MassSpecGym の重なり）
3. Kaggle の GLACIER の写し `data/ext/v4g/casmi26-glacier/README.md`（v4g 写しの中、**確認**）と、#86 が読んだ `ahmedberatozer/casmi26-glacier` の `README.md`・`LICENSE-NOTICE.txt`・`MANIFEST.json`
4. 生成の速さ: `docs/experiments/runs_2026-11-28_noon/e2e_timing_302_v4.{md,json}`（#302 版 4、Tesla T4、1 回の実測）
5. 今回の数え上げ: `scripts/research/glacier_aug_counts.py` → `docs/research/glacier-aug-counts.json`（実行ログは下）

## (a) 論文の設定 1〜4 の定義と数値（Table 1 の見出しと本文・付録 A.2 から）

Table 1 の見出し（原文）: 「Leakage from Synthetic Spectrum Augmentation. "GLACIER Split" denotes the MassSpecGym partition used to train GLACIER, while "Augmented Data Source" denotes the molecules that GLACIER generates synthetic spectra for. Setting 5 reports MIST performance without synthetic data augmentation. Retrieval uses the formula-based candidate set (i.e., w/ bonus). Inflated results are marked in gray.」（**確認**）

| # | GLACIER の学習（GLACIER Split） | 合成する分子（Augmented Data Source） | MIST spec2fp Tanimoto | MIST 検索 HR@1 |
|---|---|---|---|---|
| 1 | MSG Train + Val. + Test | MSG-4M + MSG Test | 0.475 | 47.01% |
| 2 | MSG Train + Val. + Test | MSG-4M | 0.449 | 43.42% |
| 3 | MSG Train | MSG-4M + MSG Test | 0.447 | 43.16% |
| 4 | MSG Train | MSG-4M | 0.433 | 40.31% |
| 5 | MIST（拡張なし） | — | 0.262 | 9.57% |

（数値はすべて Table 1 の行から、**確認**。評価は MassSpecGym の test、式で絞った候補 = bonus 付きの検索）

本文と付録 A.2 の定義（**確認**）:
- 漏れの無い GLACIER（設定 3・4）: 「Trained only on MassSpecGym training-set spectrum–structure pairs, with all test and validation molecules excluded」。対の GLACIER（設定 1・2）: train・val・test の 231,104 対すべてで学習（「solely to construct an adversarial leakage scenario」）。対の模型は val も学習に入れ、補った衝突エネルギーのスペクトルも含む（A.2.1 最終段落）
- 合成する分子: 基本の池は MassSpecGym v1.0 の 400 万の未ラベル分子（「excludes molecules within MCES distance 2 of the test set」）から MIST の式の範囲外の 2 構造を除いた **3,922,525 分子**。test を混ぜた池は MSG test の 2,998 構造を足す
- 条件: 1 分子あたり衝突エネルギー 5 つ（0〜100 eV を 5 eV 刻みから重複なしで抽出）× 装置 2（Orbitrap、QTOF）× 付加イオン 2（[M+H]+、[M+Na]+）= **20 本**、計 **78,450,500 対**（test を混ぜると 78,510,460）
- GLACIER の学習: 5 層 Graphormer（hidden 256）、AdamW、有効 batch 32、lr 4e-4、最大 200 epoch・最小 20・patience 5、対照学習の微調整なし、1 本約 2 時間（RTX PRO 6000）
- MIST の学習（A.2.2）: 実測 194,119 対に合成を混ぜ、1 batch = 合成 8,192 ＋ 実測 300、478,850 step（合成の池を 50 周）、1 本約 12 時間。設定 4 の模型が「MIST 4M-aug」
- 本文の読み: 「only Setting 4 … is leakage-free」。設定 2 と 3 の上乗せは同じくらい（43.42% と 43.16%、設定 4 から +3.11・+2.85 pt）＝ **合成器の学習側の漏れ（設定 2）と、合成する分子の漏れ（設定 3）は同じ程度に効く**
- 著者の推奨（原文の要約ではなく文の言い換え）: 元の分割を守る合成器だけを使う。合成する分子から test の分子を除く。test の構造の情報で合成の池を選ばない（FRIGID の例: test に似た PubChem 分子を選んだ拡張で 18.29% → 修正後 9.05%）
- 付記: §7 は MassSpecGym v1.5 で「officially retrained data-safe versions of … ICEBERG, GLACIER」を出すと書く。その重みの置き場・ライセンスはこの文書では開いていない（**未確認**）

この競技に当てはめるときの注意（**推測**）: 9.57% → 40.31% は、実測 19.4 万対だけで学習した MIST に 7,800 万本を足した比べ。こちらの FPNet（TC 06、版 1）は学習に残る構造 270,304・スペクトル 2,409,534 本（`fpnet-v2-prereg.md` (d)）で、実測が既に 12 倍ある。合成の規模も、下の費用から 100 万本程度（論文の 1/78）になる。**論文の上がり幅がこちらに移るとは言えない**。

## (b) GLACIER の重みの学習分割

- Kaggle の写し（`casmi26-glacier/README.md`、**確認**）: 「ms-pred `glacier.JointModel`, MassSpecGym checkpoint」とだけ書く。**学習の分割（train だけか、val・test を含むか）は README・付属のファイルに見つからない**
- `ahmedberatozer/casmi26-glacier` の `LICENSE-NOTICE.txt`（#86 で確認）: 上流 ms-pred の旧リンク（`GLACIER_checkpoint.zip -> best.ckpt`）の保存し直し。ここにも分割の記載は**見つからない**
- 上流の学習コード（ms-pred commit 708148c2、#86 で確認）: `configs/glacier/joint_train_msg.yaml` は `split-name: split.tsv`。`train_joint.py` は split の train で学習、val の `val_loss` で best.ckpt を選び、test は `trainer.test` の評価だけ。つまり**コードの作りは「train で学習・val で選ぶ」**。ただし配布された旧チェックポイントの学習に使われた split.tsv そのもの、行数（MSG simulation 部分集合 119,029 行か、全 231,104 行か）は**未確認**
- 論文（出典 1）の「漏れの無い GLACIER」は著者らが学習し直したもの（**確認**: A.2.1 は「We train two GLACIER variants」）。こちらが使う Kaggle の写し（旧リンク）とは別物と読む（**推測**: 同じファイルである記録も、違う記録も見ていない）。Kaggle の写しが設定 3・4 の「MSG Train」に当たるかは言えない
- この文書での扱い: **GLACIER は MSG の train ∪ val を見た（少なくとも val は選択に使った）とみなし、保守的には MSG 全行（test を含む）を見たとみなす**。下の (c)・(e) の数はこの 2 通りで出す

## (c) 除いた後の COCONUT の構造の数（実行ログつき）

スクリプト: `scripts/research/glacier_aug_counts.py`（`fpnet_v2_counts.py` の `truth_files`・`truth_keys`・`expand_by_canon` を流用）。2026-11-29 08:16 JST に実行（レビューの指摘で MSG の鍵を別名まで広げた後の 2 回目。1 回目は 08:10 頃）、rc 0、10.96 s、最大 RSS 1,269,645,312 B。出力 `docs/research/glacier-aug-counts.json`。

COCONUT の定義は 2 通り:
- (P) pool の定義: v2-pool `pool_meta` の src ∈ {2,3} の正準の鍵 462,261（SMILES があるので GLACIER にそのまま渡せる。**拡張に使うのはこちら**）
- (C) 元データ: `outputs/engine2_fp_retrain/work/ext/coconut_csv-09-2026.csv` の standard_inchi_key 先頭 14 文字 479,721 鍵（生の鍵。正準の鍵は train にある構造だけ引ける。補助の確認）

除く構造は生の鍵・正準の鍵の両方で判定し、train の構造で同じ正準の鍵を持つ別名もまとめて除いた。

| 段階（順に除く） | (P) 分子 | (P) のうち MSG train∪val | (P) のうち MSG 全行 | (C) 分子 |
|---|---|---|---|---|
| COCONUT 全体 | 462,261 | — | — | 479,721 |
| − TC split の train 以外（np・nplib・syn・plusk・twin、5,597 鍵） | 460,745 | 13,725 | 14,671 | 478,168 |
| − v3 の正解（v3_c1・v3_c2・v3_c2n の truth.csv と drop_keys.txt、613 鍵。enveda_v1 は次の dev の段で除く） | 460,559 | 13,623 | 14,559 | 477,985 |
| − dev の正解（ラベル付きホールドアウト 71 集合、6,818 鍵） | 458,975 | 12,632 | 13,507 | 476,391 |
| − 見える test の正解（400 鍵） | **458,975** | 12,632 | 13,507 | 476,391 |
| さらに − fold-safe split の hold と np（55,927 鍵。v3 で測る版 3 の場合） | **454,706** | 10,275 | 10,971 | 472,049 |

- 見える test を除いた段（458,975）の (P) の内訳: src 2（COCONUT だけ）436,512、src 3（train にもある）22,463
- 見える test の正解は COCONUT に 0 件で、段は減らない（`fpnet-v2-prereg.md` (d) と同じ）
- 「MSG train∪val」の列は、GLACIER がその構造の実測を学習で見た可能性がある分子の数。拡張の池の側にあるのは漏れではない（評価の構造ではない）が、記録として出す。MSG の鍵は train の別名（同じ正準の鍵）まで広げて照合した。src 2（COCONUT にだけある）の行は生の鍵が分からず正準の鍵だけで照合したので、この列は下限

実行ログ（抜粋、`/usr/bin/time -l` つき）:

```
"pool_coconut_keys": 462261, "coconut_csv_unique_ik14": 479721,
"msg_folds": {"test": 2998, "train": 22746, "val": 3185}, "msg_train_val": 27293, "msg_all": 30501,   (別名まで広げた鍵の数)
"n_keys": {"query_folds": 5597, "v3": 613, "dev": 6818, "visible": 400, "foldsafe_hold_np": 55927}
pool_def: 462261 → 460745 → 460559 → 458975 → 458975 → (foldsafe) 454706
csv_def:  479721 → 478168 → 477985 → 476391 → 476391 → (foldsafe) 472049
"seconds": 10.7
       10.96 real        10.68 user         0.28 sys
          1269645312  maximum resident set size
```

### 評価側の構造と MSG の重なり（論文の設定 2 型の漏れの道）

論文の設定 2 と 4 の差（+3.11 pt）は「合成器が評価の構造の実測を学習で見た」だけで出る上乗せ。こちらで評価に使う構造と MSG の重なり（同じ実行、**確認**。MSG の鍵は別名まで広げ、評価の構造は生の鍵・正準の鍵の両方で照合）:

| 評価側 | 構造 | MSG train∪val と重なる | MSG 全行と重なる | 重ならない（保守的） |
|---|---|---|---|---|
| 照会 fold np | 250 | 226 | 236 | 14 |
| 照会 fold nplib | 3,000 | 1,056 | 1,166 | 1,834 |
| 照会 fold plusk | 600 | 169 | 200 | 400 |
| 照会 fold syn | 1,500 | 0 | 0 | 1,500 |
| twin | 156 | 106 | 126 | 30 |
| fold-safe hold ∪ np | 55,367 | 5,497 | 6,160 | 49,207 |
| v3_c1 / v3_c2 / enveda_v1 / v3_c2n（今の truth.csv の行、JSON の `v3_truth_rows`） | 200 / 200 / 200 / 195 | 1 / 0 / 0 / 110 | 1 / 0 / 0 / 121 | 199 / 200 / 200 / 74 |

- 参考: #86 の `msg_overlap.json`（drop_keys の 200 鍵が母数、別名は広げていない）では v3_c2n の重なりは 106（保守的 117）、enveda_v1 は 202 中 0。母数と照合の仕方が違うだけで、どちらでも v3_c2n の残りは 100 未満

→ **照会 fold の np は 250 中 236 が MSG にあり、GLACIER の拡張を測る集合として使えない**（14 しか残らない）。twin も 156 中 126。nplib・plusk は 1/3 前後が重なる。

## (d) 生成の費用

#302 版 4 の実測（T4、1 回、dev の pool 候補 4,000 本）: **10.094 ms/本、固定費 29.67 s**。「本」= GLACIER の 1 回の予測（分子 × 付加イオン × 装置 × 衝突エネルギーの 1 組）。式 = 本数 × 10.094 ms ＋ 29.67 s（`glacier_aug_counts.py` の `cost_t4`、**計算**）:

- 10 万本: **0.29 h**、100 万本: **2.81 h**
- (P) の最後の段 458,975 分子 × 論文と同じ 20 条件 = 9,179,500 本: **25.75 h**（fold-safe 版 454,706 分子: 25.51 h）
- 上流の MSG 版 GLACIER の宣言（[M+H]+ だけ、#86）に合わせて 10 条件（5 CE × 2 装置）: 4,589,750 本 **12.88 h**
- さらに QTOF だけ（隠れテストは timsTOF、ランナーでは QTOF の印）5 条件: 2,294,875 本 **6.44 h**

言えないこと・追加の費用（**未確認**）:
- 10.094 ms は dev の pool 候補の分子の大きさの分布での値。COCONUT の天然物は重い分子が多く、ランナーの batch の規則（B × N_atoms² ≤ bs × 1600）で遅くなりうる。実際の ms/本は小さな試し（例 1 万本）で測ってから計画する
- GPU の週の枠は 30 h を全プロファイルと共有、同時 2 本。全 COCONUT × 20 条件（25.75 h）は 1 週の枠をほぼ使い切るので、**この形では無理**
- 置き場: Kaggle の private dataset の残りは 121 MB 程度（2026-11-19）。100 万本を上位 100 ピーク × (m/z, 強度) float32 で持つと約 0.8 GB で入らない。生成はカーネルの出力に置き、学習のカーネルに `kernel_sources` でつなぐ形になる（推測）
- ローカルでの生成: Kaggle CPU 4 スレッドで 100.42 ms/本（#302 版 3）。この Mac の MPS・CPU の速さは測っていない。#314 が重いジョブの枠を使っている間は動かさない
- FPNet の学習の延び: 合成を混ぜると 1 step の中身が増える。版 1 A′ の学習の見込み（6.9〜14.4 h、T4）にどれだけ足されるかは未測定

## (e) v3 で測れる条件と、測る案

### v3 で測れる条件
- v3（v3_c1・v3_c2・v3_c2n・enveda_v1）の正解は **すべて fold-safe split の hold**（truth.csv の行で v3_c1 200/200、v3_c2 200/200、v3_c2n 195/195、enveda_v1 200/200。JSON の `v3_truth_rows`、**確認**）
- だから v3 で測れるのは、版 3 の FPNet が **fold-safe（fold-safe split の hold と np の 55,367 構造を実測からも拡張の池からも除く。池は 454,706 分子）** で学習されたときだけ。版 1・版 2 の FPNet（TC split の train = v3 の正解を含む）では v3 で採否を決めない
- さらに GLACIER が v3 の正解の実測を見ていないこと: MSG train∪val との重なり（truth.csv の行、別名まで広げた）で v3_c1 1、v3_c2 0、enveda_v1 0、v3_c2n 195 中 110（保守的 121）。#86 と同じ事前の規則（残り 100 未満は測定不能）で **v3_c2n は測定不能**（残り 85、保守的 74。#86 の数え方でも 94・83）。4 集合がそろわないので、v3 は「記録」にしかならず、v3 だけでは採用を決められない（#86 の GLACIER の段と同じ結論）
- 下流（v3 の局所評価 `scripts/local_eval/run.py --stages score,prior,frag`）は fold0 の模型の logits で動く。版 3 の fold-safe FPNet の logits に差し替え、拡張なし（同じ fold-safe の版 3 の学習を合成なしで）との 1 点の差で読む

### そうでない場合（版 3 を TC split で学習する場合）: 照会 fold CV
- 項目 8 の道具（照会 fold で分けたランカー CV）で、拡張あり・なしの FPNet の logits から作ったランカーを比べる
- 読む集合は **MSG 全行と重ならない照会の構造だけ**（保守的。syn 1,500、nplib 1,834、plusk 400。np は 14 で読まない）。重なる構造の値は別に出し、差が大きければ設定 2 型の漏れの印として記録する
- 拡張の池からは照会 fold・v3・dev・見える test の正解を除く（(c) の 458,975 分子）。池の選び方に評価の構造の情報を使わない（論文の推奨。COCONUT は「天然物」という公式の Data ページの記述だけで選ぶ）
- (答えの出所 × 参照の有無) の組ごとに値を分けて出す（共通の決まり）

### 残る危うさ（記録）
- 池から除くのは同じ構造（生・正準・別名）だけで、論文の MSG-4M のような「MCES 2 以内の近い構造を除く」はしていない。照会 fold の正解に近い COCONUT の類縁体が池に入ると、照会 fold CV は隠れテストより甘く読める可能性がある（隠れテストの類縁体が池にどれだけあるかは分からない）。測る前に、照会の正解ごとに池の中の最も近い Tanimoto の分布を数えて記録する案を版 3 の事前登録に入れる
- 再現性: 合成スペクトルを学習に使うと、最終提出の自前 FPNet が GLACIER の重みに依存する。#86 の 748882 A1 の未充足 2 点（配布チェックポイントとの照合、推論の包みのライセンス）が、この案でも残る
- 規模の差: 論文は 1 batch に合成 8,192 ＋ 実測 300（合成が 96%）。こちらの合成の比率は未定で、比率は版 3 の事前登録で 1 つに決めて動かさない（ハイパラの探索をしない）

## 版 3 の候補にするか（材料のまとめ、決めるのは ②）

- 規則: GLACIER は主催者が名指しで承認（744338・745841）。ただし 748882 の条件 2 点は未充足（#86）
- 漏れの条件: 池から評価の構造を除くのは数で済む（(c)、池は 45 万分子残る）。合成器の学習側の漏れ（設定 2 型）は、MSG と重ならない評価の構造だけで読めば避けられるが、np の照会 fold（14 残り）と twin（30 残り）は使えない。v3 は v3_c2n が測定不能
- 費用: 全 COCONUT × 20 条件は 25.75 h で週の枠に入らない。100 万本（例: 池から seed 固定で 10 万分子 × 10 条件）なら 2.81 h ＋ 学習。ms/本は COCONUT で測り直しが要る
- 期待の効果: 論文の +30.7 pt は実測 19.4 万対の MIST の値で、実測が 12 倍あるこちらの FPNet に移る根拠は無い（未測定）
- 推奨（**推測**、② の判断材料）: 版 2 の結果を読む前に版 3 の形を決めない。候補には残し、先に安い確認 2 つ（COCONUT 1 万本での ms/本、照会の正解と池の最も近い Tanimoto の分布）を行う
