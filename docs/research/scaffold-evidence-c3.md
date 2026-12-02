# 骨格の証拠を c3 の生成候補の並びに使えるか（MADGEN ほか）

Issue #372（親 #3）。計画 `plan_2026-12-03_dawn.md` 項目 3（F2、日報 Q5・C5）。関連: #369（c3 の取りこぼしの段ごとの分解）、#367 / PR #368（c3 の候補生成の出典）。

**この文書では何も測っていない。** 論文の数字は著者の値で、こちらでは測っていない。TC のコードについて書いたことは、手元の写しを読んで確かめたもの。測り方は §5 に書いた。提出 0、Kaggle への push 0。

## 0. 既読の確認（手順 1）

2026-12-03 06:36 JST に確かめた。

- `git grep -l 2501.01950` を origin/main と開いている PR の全ブランチ（`gh pr list --state open`）の全体にかけた。当たりは 0 件。`madgen`（大文字小文字を区別しない）も 0 件で、MADGEN は未読だった
- JESTR（arXiv:2411.14464）は既読: `contrastive-alignment.md` 出典 4–5、`isomer-negatives.md` §1.4。今回は候補集合の定義を確かめるためだけに開いた
- NAP（doi:10.1371/journal.pcbi.1006089）は既読: #105、`net-propagation.md` 出典 1。今回は Fusion / Consensus の式と数字を本文で読み直した
- PR #368 の `c3-candidate-generation-sources.md` は ModiFinder・MINE・BioTransformer・V66AG・mathleteutd を扱う。この文書ではそれらを読み直さず、§4 で参照するだけにする

## 1. 開いて読んだ出典

1. **MADGEN の本文**: Wang Y, Chen X, Liu L, Hassoun S. "MADGEN: Mass-Spec attends to De Novo Molecular generation." arXiv:2501.01950v4（2025-04-29。README によれば ICLR 2025、https://openreview.net/forum?id=78tc3EiUrN）。HTML 版 https://arxiv.org/html/2501.01950v4（sha256 `58b18b91…`）を、スキルの方法（タグを外し、数式は alttext に置き換え）で付録 A.1〜A.4 まで全文読んだ。本文のライセンスは CC BY 4.0
2. **MADGEN のコード**: https://github.com/HassounLab/MADGEN 。最新のコミットは `0099dcbd`（2025-09-23）で、LICENSE は MIT（GitHub API とファイル本体で確かめた）。読んだのは README、`data/msgym/raw/preprocess_rank.py`（sha256 `93bd0100…`）、`scaffold_retrieval/cand_rank_msg.py`（`4c3ef913…`）、`scaffold_retrieval/dataset.py` の `get_atom_scaffold`・`load_cand_test_data`（`5260508e…`）、`scaffold_retrieval/params_msg.yaml`
3. **NAP**: da Silva RR ほか. "Propagating annotations of molecular networks using in silico fragmentation." *PLoS Comput Biol* 14(4): e1006089 (2018)。doi:10.1371/journal.pcbi.1006089。全文は Europe PMC の XML（PMC5927460、CC BY 4.0、sha256 `79a56316…`）で読んだ
4. **JESTR**: Kalia A ほか. arXiv:2411.14464v3（HTML、sha256 `2244a577…`、CC BY-SA 4.0）。読んだのは候補集合の定義と MassSpecGym の数字だけ
5. **TC のコード**（手元の写し `workspace/casmi_daily/pollers/s1local/a/work/analysis/`。Kaggle の dataset とバイト一致かは確かめていない。PR #368 §5 と同じ扱い）
   - `fe_v4/fams/analog_struct.py`（sha256 `23112192…`）
   - `fe_v4/fams/isomer.py`
   - `fe_v4/chemfeat.py`（sha256 `8fedf317…`）
   - `v1fe/code/casmi/engine.py`（`analogs` の後の analog 特徴、l.306〜333）
   - `fe_v4/ranker_v4b.json`（`fams` と `features` 160 個）

## 2. MADGEN（出典 1・2）

### 2.1 仕組み

- **段 1、骨格の検索**（§3.1、付録 A.1.1）: スペクトルを MLP（`MLP_BIN`、ビン化したもの）で、候補の Murcko 骨格を GNN で埋め込み、CLIP / JESTR 型の対照学習で揃える。候補ごとに cosine の点を出す
  - 本文: 「目標の分子を除いた候補集合の上で並べる。したがって真の骨格が集合に無いこともある」
  - 本文: 上位 k の候補の骨格を頻度で集計し、「組成式ごとに」最も多い骨格を予測とする
- **oracle**（§3.1）: 正解の分子から RDKit で骨格を取る表で、いつも正しい骨格を返す。段 2 だけを評価するための理想化
- **段 2、骨格から始める生成**（§3.2）: 原子の集合は組成式で決まる（§3.2.1）。骨格の結合は固定し、残りの原子をつなぐ辺を、離散の Markov bridge（RetroBridge 由来、T = 50〜100 段）で生成する
  - スペクトルはピークごとのトークンにし、self-attention を通してから、cross-attention と classifier-free guidance（ノード側）で条件づける
  - 生成した分子は「モデルの確率の性質で」並べる（§4.2）。README の例では 1 照会あたり `--n_samples 50` / `100`

### 2.2 数字（表 2、著者の値）

oracle と予測の骨格での top-1 正解率（括弧の中は top-10）と、骨格の検索の正解率 SPA:

- **NIST23**: oracle 49.0%（65.5%）、予測 4.6%（7.3%）。差は top-1 で 44.4 ポイント、比は約 10.7 倍。SPA 40.3%
- **CANOPUS**: oracle 18.7%（22.2%）、予測 2.10%（2.39%）。差 16.6 ポイント、約 8.9 倍。SPA 17.7%
- **MassSpecGym**: oracle 10.5%（12.4%）、予測 1.31%（1.54%）。差 9.19 ポイント、約 8.0 倍。SPA 13.2%
- 既存の de novo 手法（Spec2Mol・MSNovelist・SMILES / SELFIES Transformer）は 3 つのデータすべてで top-1 0.0%（同じ表 2）

そのほかの表:

- **表 3（アブレーション）**: スペクトルの符号化と条件づけを変えると、正解率は 4.30% → 13.0% → 42.5% → 49.0%（CFG はノード側）と上がる。表の注にデータ名は無い。最良の 49.0% と Tanimoto 0.694 が、表 2 の NIST の oracle（49.0%）と同じ設定と見られる（推定）
- **表 1**: 1 分子あたりの「骨格の外の原子」の平均は NIST23 6.6、CANOPUS 8.5、MassSpecGym 10.9。§4.5 / 図 3 によると、この数が多いほど正解率が下がる

本文の食い違い（読んだまま書く）:

- §4.3 は「CANOPUS が骨格の外の原子が最も多い」と書くが、表 1 では MassSpecGym の 10.9 が最も多い
- §5 は「MassSpecGym で 2.10% と 1.31%」と書くが、表 2 では 2.10% は CANOPUS の予測の値

### 2.3 候補集合と評価の定義（表の注・本文・コードから）

- **骨格の検索の候補**（§4.2）
  - NIST23 と CANOPUS は、組成式で PubChem から取った分子
  - MassSpecGym は、ベンチマークが組成式で用意した 256 分子。目標は除く
  - コードでも確かめた: `load_cand_test_data` は、候補の一覧から照会の InChIKey を `remove` する。候補の分子は `get_atom_scaffold`（RDKit `GetScaffoldForMol`）で骨格にしてから点を付ける
- **SPA（予測の骨格の作り方。コード `preprocess_rank.py` で確かめた）**
  1. 照会ごとに、上位 k = 30 の候補を骨格にする
  2. **正解の分子の組成式ごとに、テストのすべての照会をまたいで**骨格の出現数を数える
  3. 最も多い骨格を、その組成式のすべての照会の予測にする
  - つまり予測の骨格は照会ごとではなく、テストの集合全体での組成式単位の多数決（トランスダクティブ）。同じ組成式の照会はすべて同じ骨格を受け取る。本文の「組成式ごとに最も多い骨格」はこのことを指す
  - SPA は、この予測が正解の Murcko 骨格（canonical SMILES）と一致する割合
- **生成の正解率**: 生成した上位 k 分子に正解が入る割合。InChIKey で照合する（README）。決まった候補集合の中で並べる評価ではないので、MRR@25 とは比べられない
- **分割**: NIST23 と CANOPUS は「骨格ごとの分割」（骨格はそれぞれの分割にしか無い、§4.1）、MassSpecGym はベンチマークの MCES 分割。したがって NIST / CANOPUS の oracle は、**学習で見ていない骨格**を与えられて残りを組み立てる設定になる

### 2.4 この競技との関係（読み）

- **oracle でも MassSpecGym の top-1 は 10.5% しかない**。正しい骨格を渡しても、残りの原子のつなぎ方（側鎖・置換の位置）で 9 割近くを外す。これは 11 月の analog-edit の「届いても 1 位にならない」（スキルの記録: 漏れの無い fold 0 の z で、到達 約 50%、1 位 約 3%）と同じ形をしている。骨格が合っていることは必要だが、それだけでは 1 位にならない
  - ただし MADGEN の数字は生成の正解率で、こちらは候補の並べ替えなので、量としては比べない
- 予測の骨格の SPA（13〜40%）は、テストの集合全体での組成式単位の多数決を含む。照会ごとの骨格の推定の性能としては読めない
- c3 では、親（ライブラリの近傍）の骨格が「骨格の候補」に当たる。#369 の (B)（近い構造が親にある、301 照会）は「骨格がほぼ当たった親がある」設定で、MADGEN の oracle に近い。その oracle でも top-1 が低いので、(B) の照会で並びの手当てが要ることは MADGEN の結果とも合う（推定。こちらの c3 での値は §5 で測る）

### 2.5 規則での扱い・再現性・計算量

- **コード**: MIT（3.6.c に合う）
- **重み**: README は Zenodo（records/17115068）に MSGym と CANOPUS の checkpoint があると書く。中身は開いていない（未確認）
  - MSGym の重みは MassSpecGym で学習している。#361 の記録では、TC の照会の正解の 36.8% が MassSpecGym の train ∪ val にある。重みをそのまま使うと、照会の正解を学習で見たモデルになる（漏れ）
- **学習し直す場合**: 段 2 は付録 A.2 で 2,000 エポック・Markov bridge 100 段、GPU 前提（README も CUDA）。新しい生成モデルの学習は playbook G8 の範囲外で、オーナーの 12/01 の指示「基本的にはLocalないで学習を行い、Kaggleでは提出のみにして下さい。」とも重い。今回の候補にしない
- **段 1 だけを自前で学習する場合**: スペクトルと骨格の対照学習。新しい 2 塔の NN になるので、これも G8 の範囲外。予測の骨格の精度（SPA 13〜40%）は FPNet の候補の並び（c3 の照会 fold CV）より強いとは読めない
- **推論の計算量**: 段 2 は 1 照会あたり 50〜100 本の生成 × 50〜100 段の GNN の評価（README の例と §4.2）。分子ごとの時間は本文に無い（未確認）

## 3. NAP の Fusion / Consensus（出典 3）と、TC にすでにあるもの（出典 5）

### 3.1 NAP（読み直した点だけ）

- **Fusion の点**（Methods、MetFusion の式）: `S_c = α·f_c + (1−α)·Σ_j sig(m_j · t_cj)`
  - f_c は MetFrag の点、m_j は隣のノード j のライブラリ一致の cosine、t_cj は候補 c と隣の構造の Tanimoto（CDK extended 指紋）。既定値は α = 0.3、β = −9、γ = 0.6（MetFusion で最適化した値）
  - **Consensus の点**は同じ式で、隣のライブラリ一致の構造の代わりに、隣のノードの上位 n_first 個の候補との Tanimoto の最大を使う
- **数字**（NIST17 [M+H]+ の 5,467 スペクトル。cosine ≥ 0.6 の相手があるものだけ）: 正解の順位の平均（中央値）は、MetFrag だけで 14.7（5）、Fusion で 4.7（1）、Consensus（Fusion の後）で 6.3（2）。無作為は 23（12）
  - 1 位の正解は「29.0% 増」（Fusion）・「19.8% 増」（Consensus）と書かれている。基準が相対か点かは本文から読み切れない（未確認）
- **骨格・分類の読み**（Fig 3）: Fusion の 1 位が正解と同じ ClassyFire の Class に入るのは 84%、MetFrag だけでは 44%。「正解が外れても、構造の型は当てる」という結果で、型より細かい位置の当て分けは示していない
- **ライセンス**: NAP のコード（GitHub DorresteinLaboratory/NAP_ProteoSAFe）の license は GitHub API で "Other"（NOASSERTION）。本体は確かめていない（未確認）。使うのは式の考え方だけで、自前で書く

### 3.2 TC のランカー v4b にすでにあるもの（コードで確かめた）

骨格の一致を c3 の特徴にする案を、TC のランカーにすでに入っているものと突き合わせた。

- `ranker_v4b.json` の `fams` は derivation, frag2, analog_struct, model_views, fragnet の 5 つ。**isomer の族は入っていない**（組成式の群 `fg_*`、Tanimoto の近傍 `nb*`、別の骨格の競合 `dsc_*`、`knn_*`、Murcko 骨格の群 `sc_*`・`gs_*` を含む族。既定で出すのは 8 特徴）
- base の analog 特徴（v1 `engine.py` l.306〜333）: `ap`、`a1`、`best_tan`、`mean_tan`、`ap_sum` など。候補と近傍 100 件の Tanimoto を `an_sim^4` で重みづけしたもので、NAP の Fusion と同じ考え方。v4b の 160 特徴に `best_tan`（gain 11 位）がある。`gen_parent_sim`・`gen_parent_tan`（生成の親との類似）も 160 特徴に入っている（gain の上位 30 には無い）
- **`analog_struct` の族**（v4b で 13 特徴）
  - 元素のグラフ（元素だけ、結合はすべて単結合、H・電荷・芳香族・立体は無視）の 2-core（環と linker、外向きの原子を除く Murcko 骨格に当たる）を「core」とする
  - 近傍の上位 15 件との「core の一致」「generic core の一致」「環の系の Jaccard」などを `an_sim^4` で重みづけした特徴。部分構造の包含（`sub_*`・`subf_*`）だけは上位 5 件（KSUB）・重み `an_sim` の最大
  - v4b に入っているのは `st_rank`（構造の合成点の順位、gain 14 位）、`st_ap`、`st_gap`、`st_fgap`、`sc_gen_wsum`（generic core の一致の重みつきの割合）、`rs_jac_wmean`、`sub_ca_max`、`sub_ac_max`、`subf_ca_max`、`subf_ac_max`、`fx_max`、`fd_wmean`、`dr_ring_wabs`。厳密な core の一致（`sc_el_*`）は入っていない
- **生成の候補では親を除く**（`analog_struct.py` l.453〜456）: `use[i, sid == parent_sid[i]] = False` とエンジンの `use` と同じ仕組みで、生成の候補の特徴から、その候補を生んだ親（donor）を外している。つまり「生成の候補の骨格が自分の親の骨格と同じか」は、今の特徴には**入っていない**。入っているのは、親以外の近傍との骨格の一致と、親との Tanimoto（`gen_parent_tan`）だけ
- **RDKit の Murcko 骨格のハッシュは書き方に左右される**（`analog_struct.py` l.53〜57 の作者の記録）: 同じ構造の train の SMILES と COCONUT の SMILES（2,576 key から 1,500 組）で、`chemfeat` の Murcko 骨格のハッシュが一致したのは 18.5%（generic 31.7%）だけ。原因は互変異性の書き方（train の `C(O)=N`・`c(O)n` と COCONUT の `C(=O)N`・`c(=O)[nH]`）。元素のグラフの core は 100% 一致した
  - #369 の段の定義は RDKit の `GetScaffoldForMol` を `train_structs` の SMILES にかけたもの。正解と親が同じ train の書き方なら影響は小さい見込みだが、確かめていない（未確認）

**まとめ**: 「近傍との骨格の一致」は TC のランカーにすでに入っている。NAP の Fusion / Consensus の骨格版と言える。新しく足せる余地は 2 つ。

- (i) 生成の候補と**その親**の core の一致。今は donor を外すので入っていない
- (ii) 同じ親から出た兄弟（同じ core）の中での順位。MADGEN の oracle で残る「位置の問題」がここに当たる

## 4. 手法ごとの整理

### M1. 生成の候補と親の core の一致（自前、規則だけ）

- **効く段**: c3 の生成候補の並び
- **規則での扱い**: 自前のコード（RDKit は BSD）、学習なし。G8 の範囲内
- **計算量**: 1 候補あたり `analog_struct.graph_record` を 1 回（作者の記録で 1 照会あたり平均 24 ms、最大 293 ms）。親の core は事前に計算した表（`res/analog_struct/train_*`）を引くだけで済む
- **効く見込み（推定）**: 小さい
  - CH2 の挿入・削除や O-メチル化のように側鎖だけを変える編集では、兄弟の生成候補はみな親と同じ core を持つので、この特徴では区別できない（MADGEN の oracle の残りと同じ問題）
  - 区別できるのは、環を変える編集（配糖化・脱糖。糖の環が core に入る）の候補と、窓の候補（親を持たない）の間だけ
  - 生成の候補にしか値が無いので、「生成の候補かどうか」（`is_gen`）の別の形として、型の近道になるおそれがある（スキルの pitfall: 参照の有無の列は近道になる）
- **測り方**: §5.1〜5.3

### M2. 近傍との骨格の一致（NAP の Fusion / Consensus の骨格版）

- すでに v4b の `analog_struct` に入っている（§3.2）。新しい作業は無い
- **効く段**: 並び（c1・c2・c3 のすべての候補。生成の候補では親を除いた近傍が相手）
- **規則での扱い**: TC のコード（扱いは `rules-and-deps.md` の TC の項に従う。ライセンスの確認はこの文書ではしていない）。学習なし
- **計算量**: 既存の段 2 に含まれる（作者の記録で 1 照会あたり平均 24 ms）
- **測り方**: 新しい測定は不要。§5.2 の分解で、正解が 1 位を逃した照会でのこの族の値を出せば、既存の特徴で取れていない部分が分かる
- 厳密な core の一致（`sc_el_*`）が v4b から外されている理由は、作者の記録をまだ読んでいない（`eval_analog_struct_v4_*.log`、未確認）

### M3. MADGEN の段 1（スペクトルから骨格を検索する学習モデル）

- **効く段**: 並び（候補の骨格への点）
- **規則での扱い**: コードは MIT。公開の重みは MassSpecGym で学習しているので漏れがあり（§2.5）、学習し直すと新しい NN になる（G8 の範囲外）
- **計算量**: 学習は GPU。推論は骨格の候補ごとに GNN 1 回
- 期待: 低い。SPA はトランスダクティブな集計込みの値。こちらの FPNet の点を骨格の群ごとに集計する特徴（isomer の族の `sc_*`）が、同じ考えを学習なしで実現している。ただし isomer の族は v4b に入っていない
- **今回は候補にしない**

### M4. MADGEN の段 2（骨格から始める生成）

- **効く段**: 生成（候補源）
- **規則での扱い**: G8 の範囲外（新しい生成モデルの学習）。公開の重みは漏れがある
- **計算量**: 1 照会あたり 50〜100 本 × 50〜100 段の生成
- oracle でも MassSpecGym の top-1 は 10.5% で、並びの問題は残る
- **候補にしない**

### M5. 同じ core の兄弟の中での区別（MADGEN の oracle で残る部分）

- **効く段**: 並び
- 骨格の特徴ではなく「位置」の証拠が要る
- **規則での扱い**: 自前の規則（ModiFinder の考え方の書き直し、既存の MetFrag-lite の断片化）なら学習なしで G8 の範囲内。ModiFinder のコードは使わない（PR #368 §2.3）
- **計算量**: PR #368 §2.3 の推定と同じ。親 1 つにつき断片化 1 回（深さ 2）と整列 1 回。MetFrag-lite の既存の測定（5 holdout で 228 s・5.49 GiB）と同じ程度の見込み（未測定）
- **測り方**: §5.2 の分解で「同じ core の兄弟に負けた照会」の数が決まってから事前登録する。採否は §5.3 と同じ規則で、v3 は §5.4 と同じ
- 既存のもの
  - derivation の `dg_rank_site`（v4b の gain 3 位）
  - frag2・fragnet の断片の説明
- PR #368 に挙がったもの
  - ModiFinder の考え方（前駆体の差だけずれたピークを部分構造に割り当てて、位置を順位づけする。コードは学術用ライセンスで使えないので、考え方だけ）
- 骨格の特徴を作る前に、§5.2 の分解で、正解が 1 位を逃す相手が同じ core の兄弟か、別の core かを数えて決める

## 5. 手元での測り方（事前登録の材料。この項目では測らない）

### 5.1 TC の c3 照会で、正解の core が親の core と一致する割合（正解を使う。CPU 数分の見込み）

- **対象**: #369 と同じ 3,527 照会（s1full k0・k1 の 4 シャード）
  - 正解の別名が近傍・親にある照会（近傍 78・親 75）は除いた数も並べる
  - 段 A のうち別名を写しただけの 43 照会も別に出す
- **定義**: core は `analog_struct.graph_record` の元素のグラフの core（書き方に左右されない、§3.2）。RDKit の Murcko 骨格（#369 と同じ）も並べる。親は ctx の `an_sid` の先頭から `an_sim ≥ 0.3` の最大 6 件（#369 と同じ）
- **出すもの**
  - 「正解の core = どれかの親の core」の割合と、「= 最上位の親の core」の割合。全体と、#369 の段（A / B / C / D / E）ごと
  - B は Murcko 骨格の一致を定義に含むので、RDKit の骨格では 100% になる（確かめのため）
- **読み**: 段 A（到達した照会）で、正解の core が親と同じ割合が高く、かつ兄弟もほとんど同じ core なら、M1 は区別の役に立たない

### 5.2 到達した照会での骨格の一致の特徴の効き（正解を使う）

- **対象**: 段 A（437、別名の写しを除くと 394）と、項目 2 の CH2 の挿入・削除で届いた 112 照会（#369 のコメント。項目 2 は fz の再現が規則で不合格だったので、順位は使わず、到達した照会の一覧だけを使う）
- **出すもの**
  - 照会ごとの、生成の候補のうち親と core が同じものの割合（ラベルを使わない値。先に出す）
  - 正解とそれ以外での M1 の値の割合（正解 vs 負例の率）
  - 照会 fold CV の OOF の点（#352 の対照）で正解が 1 位でない照会を、1 位の候補の種類で分ける: 正解と同じ core の兄弟／別の core の生成の候補／窓の候補。同じ組成式か別の組成式かも分ける（スキル step 7 の分け方）
- **読み**
  - 1 位が「同じ core の兄弟」に偏るなら、骨格の特徴（M1・M2）では直らない。M5（位置の証拠）を先にする
  - 「別の core」が多いなら、M1 を事前登録する
- **近道の点検**: M1 は生成の候補にしか値が無い。c1・c2・c3 の型ごとに正解と負例の率を出し、型で率が決まってしまうなら使わない

### 5.3 照会 fold CV の採否（M1 を作る場合）

- M1 を v4b の特徴に足した変種と対照を、同じカーネル・同じ照会で比べる。#352 と同じ規則で、c1・c2・c3 のすべてで差の 95% 区間の下限 ≥ −0.02、かつ 1 組以上で下限 > 0 のときだけ採用する。測り直しの出口は作らない
- ハイパラ（ランカーの設定、親の数 6、閾値 0.3、上限 150）は変えない

### 5.4 v3_c1 の害と v3_c2 の到達

- **v3_c1（害）**: 正解がプールにある型。M1 は生成の候補にしか値が無いので、窓の正解には効かない。生成の候補を足した並び（`--keep-truth` の側）で MRR の差の 95% 区間の下限 ≥ −0.02 を見る
- **v3_c2（到達）**: M1 は並びの特徴で候補を増やさないので、到達は定義により変わらない。順位だけを、fold-safe の logits（`scripts/cv/local_fold0_logits.py`）と窓の上位 25 件＋生成の候補で出す
- v3 の対照（v3_c1 0.8535 / v3_c2 0.0000）は変わらない。版 1（A′）とランカーは v3 の正解を含む train で学習しているので、v3 では版 1 の採否を決めない

## 6. 結論（推奨）

- **MADGEN の生成（M4）と骨格の検索の学習（M3）は採らない**: G8 の範囲外で、公開の重みには漏れがある。oracle の骨格でも MassSpecGym の top-1 は 10.5% にとどまる（表 2）
- **MADGEN から得た読み**: 骨格が当たっても、残りの原子のつなぎ方で外す。c3 の「届いても 1 位にならない」を骨格の特徴で直せるかは、正解が負けた相手が同じ core の兄弟か別の core かで決まる
- **TC のランカー v4b には、近傍との骨格の一致がすでにある**（`analog_struct` の 13 特徴、§3.2）。骨格の特徴として足せる余地は「生成の候補とその親の core の一致」（M1）だけ。同じ core の兄弟の中での区別（§3.2 の (ii)）は骨格の特徴ではなく、M5（位置の証拠）の範囲
- **次の一手**: §5.1・§5.2 の分解（正解を使う診断、CPU 数分、学習なし）を事前登録してから回す。M1 の特徴を作るか、M5（位置の証拠）に進むかは、その分解の結果で決める

## 7. 未確認（開いていない・確かめていないもの）

- MADGEN
  - OpenReview の査読と議論
  - Zenodo の checkpoint と前処理済みデータの中身
  - `scaffold_retrieval/run.log`
  - 表 3 のデータ名（注に無い。NIST の oracle と推定）
  - 生成 1 本あたりの時間
- MassSpecGym の本文（256 候補の定義は MADGEN §4.2 の記述によるもので、今回は開いていない）
- MetFusion の元論文（Gerlich & Neumann 2013）と、ChemWalker（`net-propagation.md` で既読）
- NAP のコードのライセンス本体、Fig 2B の「29.0% 増」の基準
- MIST・ICEBERG の骨格の扱い（今回は開いていない）
- TC の `eval_analog_struct_v4_*.log`（`sc_el_*` を v4b から外した理由）
- TC の手元の写しが Kaggle の dataset とバイト一致か
- #369 の Murcko 骨格（RDKit）と元素のグラフの core が、c3 の照会でどれだけ食い違うか
