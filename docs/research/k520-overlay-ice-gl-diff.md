# 調査: 0.520（kozykappa v66ag + overlay + ICE+GL）と baseline T のセル単位の差分（#376）

計画 `plan_2026-12-03_eve.md` 項目 2（routine 段 2 の続き、F3）。親 #3。関連: #361（予測スペクトルの族）、#363（78 Arms の差分）、#367（V66AG の analog チャネル）、#365（最終 2 本）。

印: **確認** = こちらでファイル・コード・一覧を見て確かめた。**主張** = 作者の説明・データセットの説明文だけ。**推定** = 読んだ事実からの見込み。**未確認** = 確かめていない。

この文書のためにしたこと: ノートの JSON を読み、セルを取り出してハッシュを取った。圧縮されたセルは解凍して中のハッシュの assert と照らした。Kaggle には一覧とメタデータを読みに行っただけ。計算・学習・push・提出は 0。

## 結論（先に）

- **K は V66AG（josepedrosolano/casmi26-v66ag）に 2 つの後処理のセルを足したもの**（確認）。V66AG の 33 セルのうち 32 セルが K の中にバイト単位で同じ形である（21 セルは lzma + base85 で詰めてあり、解凍後の sha256 がセルの中の assert と V66AG のセルの両方と一致）。残りの 1 セル（V66AG セル 30、analog チャネル）は K32 として残っていて、1 行だけ違う。読み込み先が、K が新しく足したセル 31 の書き出すファイルになっている。K が新しく足したセルは次の 4 つ。
  - セル 35「overlay」: 式の合意と文献の人気で上位 25 を並べ替える規則。重みは手で決めた定数
  - セル 36「ICE+GL」: 同じ式の群の中の `z(1/(i+1)) + 0.5·z(ICE) + 0.5·z(GL)`（exp355 と同じ後処理を overlay の後で実行）
  - セル 0: markdown（クレジット）
  - セル 31: analog の 5 ファイル（V66AG の公開 Output の写し、と作者は書いている）を sha256 の assert つきで書き出す
- **T と V66AG（＝ K の土台）はほぼ全部の段で違う**（確認）。中身が同じ T のセルは 24 セルのうち 3 セル。T4（固定のソース〈凍結の 0.465 のパイプライン本体を含む〉）は非 ASCII の文字を除いて一致、T9 はバイト一致、T6 は末尾の改行 1 つだけ違う。1 行違いが 1 セル（T5）。残り 20 セルのうち T2・T3（図）は T だけにある。18 セルは、同じ名前の段（mass prior、N-1c、ExtLib、P5 tail、FR 3-25、APRIOR、UNIQ、NPX、E180X、VT）でも行の一致率（Jaccard）が 0.06〜0.92 で、書き直されている。段の中の定数や実装の違いは**一行ずつは読んでいない**
- **V66AG にあって T に無い段**（確認、フラグと呼び出しの行を下の表 B に）: 正負イオンの中性質量の合意（Dual-Mode Mass Sync）、NPF（生合成の系統の事前分布、カーネルの中で LightGBM を学習）、analog チャネル（`ANALOG_MODE='dump'`。候補を書き出すだけで、VT × analog の合意のボーナスを通して効く）、VT の「親のスペクトルの証拠」（PS、`vt_pid.npy`）
- **乗り換えない**（計画の決定を維持）。理由は Public ではなく次の 3 つ（§5）:
  - K 自身の追加は手の定数つきの後処理 2 つで、取り入れれば定数を写すことになる
  - 土台の V66AG は T とほぼ全段が違う。乗り換えると、T の上に組んだ版 1 の配線と #365 の依存の点検をやり直すことになる
  - V66AG で新しく増えた学習済みの部品は、どれも公開の部品（analog_ranker3 は学習コードが見つからない、NPF は公開のコード）で、自前のモデルではない
- **判断に効く新しい事実が 2 つ**（次の ② へ回す。§5.3）:
  1. `ishankarnick/casmi26-vt-training-code`（MIT、12/01 公開）に vt0・vtlp・vtpid の生成と学習のコードがあると、データセットの説明が主張している。ファイル一覧は確認した。中身は読んでいない。T も vt0・vtlp を使うので、#365 の T の依存の評価（`isomer-evidence-features.md` の「生成のスクリプトは見つからない」）が変わりうる
  2. VT の「親のスペクトルの証拠」は、学習を使わない規則（modified cosine、対応ピーク ≥ 4）で、親の train のスペクトルと照会を比べる。c3（#369）や編集の位置（#374）の自前の候補源・証拠の発想として近い。写すのではなく、自前の段 3 の族の案として検討の対象になる
- **#361 への示唆**（§6）: rerank_multi では、大きさ 2 の群の順は**決して変わらない**（コードで確認。作者の「2 つの群では入れ替わらない」と合う）。効くのは大きさ 3 以上の群だけ。#361 の族 `fwgl`（群の最大との差・群の中の順位・群の中の z、重みは LightGBM に任せる）は、この欠けを持たない（推定）。生の類似度・群の大きさ・被覆の数を足すかどうかは、#361 で測る前に決める候補として残す。定数 0.5 は写さない。採否は #361 のとおり照会 fold CV の c1・c2・c3 で読み、v3_c1・v3_c2 は使わない（計画の文言と食い違う。§6.3）

## 1. 出典（開いたもの）

| 物 | 取得 | sha256 |
|---|---|---|
| K の notebook `casmi26-lb-0-520-v66ag-overlay-ice-gl.ipynb`（37 セル: markdown 1 ＋ code 36） | `kaggle kernels pull -m`（12/03 16:07、日報の段 2）。`workspace/casmi_daily/research_eve/k520/` に写した | `f7c0e515faacfb752ad1adc488e42614086b25a911372a509b36d4cf83810afe` |
| K の `kernel-metadata.json` | 同上 | `ea62a5e88f4f83998298de8b82e432dcba46e16d48a3fe2fae1cb66ac200b1c5` |
| V66AG の notebook `casmi26-v66ag.ipynb`（33 セル、すべて code） | 12/02 の取得（#367 と同じファイル）を `research_eve/k520/v66ag/` に写した | `e9e35c495980edbed410fe831fa6674f434782ebc4a67bb327ddb1c60b0cf100` |
| T の notebook `casmi26-ttp-baseline.ipynb`（24 セル、すべて code） | `workspace/casmi_daily/nb_base_312/`（#312） | `1ce6058f70fdc660c0b4f7e8a21883954f11c5fe4af60c0db7842dc6b27d1205` |
| `gl_fuse.py`（rerank_multi・_z） | クローンの `outputs/local_eval/glacier_l60/env/pkg/gl_fuse.py`（#242・#361 と同じ） | `ea390f5f29705c015f39c509cc2b86e6a360d0bb90db61c87c507068f38ae58e` |
| `ishankarnick/casmi26-vtpid` | `kaggle datasets files --page-size 100`、`kaggle datasets metadata` | — |
| `ishankarnick/casmi26-vt-training-code` | `kaggle datasets files`、`kaggle datasets metadata`（中身は落としていない） | — |
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` | `kaggle datasets files --page-size 200 --csv`（2 ページ、237 ファイル） | — |

注意: V66AG の notebook は 12/02 に取得したもの。K の markdown は「V66AG V1（scriptVersionId 376615142）」をクレジットしているが、手元のファイルがその版かは**未確認**。手元の版と K の中身は 32 セルで一致する。

## 2. 方法

1. 各セルの source を連結して sha256 を取った。K の「Upstream V66AG code cell N, stored losslessly」のセルは、`b85decode` → `lzma.decompress` で中身を取り出した。中身の sha256 がセルの中の assert と一致することを確かめ、その sha256 で V66AG のセルと照らした
2. T の 1 行目には文字化けがある（`# в”Ђв”Ђ Configuration …`。UTF-8 の罫線を cp1251 で読み直した形）。T は kozykappa の原本とバイト一致（#312）なので、原本からこうなっていた。文字化けはコメントと表示用の文字列（T5 の `В·`・`в–¶` など）にあり、処理には関わらない。そのため T と V66AG は、**非 ASCII の文字を除いた**うえでのハッシュの一致で照らした
3. 一致しないセルには、行の集合の Jaccard 係数（空白を除いた行の一致）がいちばん高い相手を「近いセル」として付けた。対応づけの手がかりで、中身が同じという意味ではない
4. 足された・替わったセルは、全行を読んで、フラグの値と、定義した関数の呼び出しの行を確かめた

スクリプトと出力はリポジトリの外: `workspace/casmi_daily/research_eve/k520/celldiff2.py`（K ↔ V66AG、`celldiff_K_vs_V.json`）、`celldiff3.py`（T ↔ V66AG、`celldiff_T_vs_V.json`）。取り出したセルは `cells/`・`cellsT/` にある。

## 3. 表 A: K と V66AG（K の作者が足した・替えたもの）

V66AG と中身が同じ 32 セル（確認。K のセル番号 → V66AG のセル番号）: K1→V0、K2→V1（詰め）、K3–K5→V2–V4、K6–K9→V5–V8（詰め）、K10→V9、K11→V10（詰め）、K12→V11、K13–K15→V12–V14（詰め）、K16→V15、K17–K24→V16–V23（詰め）、K25→V24、K26→V25（詰め）、K27–K28→V26–V27、K29–K30→V28–V29（詰め）、K33→V31（詰め）、K34→V32。metadata の `dataset_sources`・`kernel_sources`・`model_sources`・`docker_image`（`sha256:fc720c…`）も、V66AG の `dataset_sources` にある空の文字列 `""` を除けば同じ（id・title・keywords は違う）。

| K のセル | 1 行目 | 中身の sha256（先頭 12） | submission.csv に効くか（根拠の行） | 構造 / 定数・後処理 | 生成コード | 学習し直せるか |
|---|---|---|---|---|---|---|
| K0（markdown） | `## 0.517 + formula-consensus overlay + ICE+GL (guarded H1N1)` | 889c8476b2ce | 効かない（markdown） | — | — | — |
| K31（新） | `# Files published in the exact scored notebook's Output tab.` | 96b53fc4ffca | 間接。`analog_core.py`・`analog_fpnet.py`・`analog_gen.py`・`frag_rescore.py`・`analog_ranker3.txt` の 5 個を sha256 の assert つきで `/kaggle/working/_v66ag_public_analog_input/` に書き出し、K32 が読む | 部品の置き場所の変更（構造は V66AG と同じ） | K0 の説明では V66AG の公開 Output のバイト写し（**主張**、Output とは照らしていない）。`analog_ranker3.txt`（LightGBM）の学習コードは K・V66AG の中に見つからない（#367 と同じ） | ランカー 3 は不可（学習コードが見つからない）。#367 の記録どおり、学習に使ったライブラリが TC の照会の正解を含みうる |
| K32（V66AG セル 30 から 1 行変更） | `import collections, json, math, os, time`（analog チャネル） | c836071d45aa | 間接。`ANALOG_ON = True`（l.9）、`ANALOG_MODE = 'dump'`（l.17）なので、候補を `analog_cands.json` に書き出すだけで、自分では並びを変えない（l.122 と l.177 が dump の分岐）。書き出した候補は K34 が読む | 違いは l.72 の 1 行: `analog_core.py` の読み先が `/kaggle/input/**` の glob から K31 の書き出し先に変わった | 同上 | 同上 |
| K35（新） | `"""Bounded shortlist rerankers; inputs contain no query labels."""` | 321b8a1be1d4 | **効く**。l.144 で `apply_overlay('formula_consensus', …)` を呼び、submission.csv を tmp → `replace` で書き換える（l.134–138） | **定数・後処理**。上位 25 の各候補の点 = `−log1p(i) + 1.35·signal`。signal = `0.75·質量の一致（5 ppm のガウス）+ 0.50·上位 10 の式の合意 + 1.10·docs`。docs = `0.46·PubMed の引用 + 0.31·LOTUS + 0.13·PubChem の substance 数 + 0.10·出どころの数`（l.28–46）。1 位を替えられるのは 2〜4 位（`j > 3` なら元の 1 位に戻す、l.48–57）。モデルは無い | このセル全体がコード。入力は `casmi26-v2-pool/pool_meta.parquet`、`casmi26-pubchem-popularity-prior` の `pubchemlite_annotations.parquet` と `pool_lsid/lpmid/lotus_refs/np/src_mask.npy`、`casmi26-v4b-models/code/casmi/chem.py`（l.90–97）。どれも T がすでに mount しているデータセットにある | 学習が無い。重みは手の定数で、取り入れれば定数を写すことになる（禁止） |
| K36（新） | `# ===== Forward MS/MS Isomer Fusion v2 (guarded), run after the overlay =====` | 464e97650e02 | **効く（条件つき）**。`/kaggle/input` の下に `gl_runner.py`（パスに glacier）と `fuse.py`（パスに iceberg）があるときだけ動く（l.135–138）。K の `dataset_sources` に ahmedberatozer の glacier・iceberg は無いが、`casmi26-attributed-v4g-reproduction-assets` の中に `casmi26-glacier/gl_runner.py`・`gl_fuse.py`（7,533 B）・`casmi26-iceberg/fuse.py`（8,349 B）・`casmi26-iceberg/wheels/*.whl.ice` がある（一覧で確認）。並べ替えは l.209–211、書き出しは l.225–229。例外はすべて捕まえて元のまま（l.234–235） | **定数・後処理**（exp355 と同じ `rerank_multi`、λ 0.5/0.5、min_covered 2、top 25、基の点 1/(i+1)、名目 1,500 s ずつ、8.75 h − 300 s の守り）。GLACIER の入力の既定は H1N1（l.4、#361 §2 と同じ代理の規則） | gl_fuse.py は v4g assets の中の版と手元の版のサイズが同じ（7,533 B）。sha256 は照らしていない。ICEBERG・GLACIER の重みとライセンスは #86 のとおり未了 | 予測器そのもの（ICEBERG・GLACIER）は公開の重み。学習し直すのは #361 の範囲外（MassSpecGym の漏れ、#361 §6） |

K の作者の commit run について: Python 3.13 の画像では ICE+GL の wheel（cp312）が入らず `reranked=0/400` になり、採点の再実行では凍結パイプラインが先に ice_site を作るので動く、と書いている（write-up topic 764460、日報 Q2。**主張**）。K35 には try/except が無いので、例外が出ればそのセルで止まる（推定。挙動は確かめていない）。

## 4. 表 B: T と V66AG（＝ K の土台）

| T のセル | 1 行目（非 ASCII を除く） | T の sha256（先頭 12） | 近い K のセル（V66AG） | 行の Jaccard | T だけの行 / K だけの行 | 読み |
|---|---|---|---|---|---|---|
| T0 | `# Configuration` | 46243fcc394d | K1（V0） | 0.166 | 21 / 105 | V66AG は全段の定数を 1 セルに集めた（`ENABLE_N1C`・`ENABLE_N1C_DL1`・`ENABLE_DUAL_MODE_MASS_SYNC`・`EXTLIB_*`・`APRIOR_*`・`UNIQ_*`・`NPX_*`・`E180X_*` ほか）。`COMMIT_MODE` は T が `'fast'`、K が `'smoke'` |
| T1 | `# Session: paths, run mode, …` | 5f407becd265 | K2（V1） | 0.377 | 35 / 56 | 実行の枠組み |
| T2 | `# House style for our own figures …` | a39902b5293e | — | 0.0 | — | T だけ（図） |
| T3 | `FIELD = {} …` | ba245c0619ca | — | 0.0 | — | T だけ（図） |
| T4 | `# Pinned sources (generated; hidden in the viewer)` | 4f2e1794c802 | K6（V5） | **非 ASCII を除いて一致** | 0 / 0 | 固定の 8 モジュールと凍結の 0.465 のパイプライン（`FROZEN_SHA256 d1e757c2…`）は同じ |
| T5 | `# Stage machinery: …` | 43ebebd1ac4f | K7（V6） | 0.986 | 1 / 2 | 違いは 1 行（l.84。モデルの glob から `sample_submission` を除く条件を足した） |
| T6 | `from pathlib import Path` | 0323f9663d87 | K8（V7） | 1.0（ハッシュは不一致） | 0 / 0 | 違いは末尾の改行 1 つだけ（T 27,312 字、V66AG 27,311 字） |
| T7 | `BUNDLE = materialise_sources()` | db86020784ff | K9（V8） | 0.351 | 36 / 51 | |
| T8 | `import sys, traceback` | bf1a5c4eb583 | K10（V9） | 0.339 | 7 / 30 | |
| T9 | `from pathlib import Path` | bf3e40abb1b4 | K11（V10） | **バイト一致** | 0 / 0 | |
| T10 | `import traceback` | ad49c2840a20 | K12（V11） | 0.6 | 2 / 12 | |
| T11–T13 | v8 mass prior / `LIB_MAX = {}` / v8 mass rank-1 + RR8 | ae77c4d456d2・1d12fe1bfc88・4ee19d4a3304 | K13（V12） | 0.059・0.409・0.066 | — | V66AG は 3 セルを「Stages 5 & 6」の 1 セル（約 490 行）にまとめた |
| T14 | `_NNET_NOTEBOOK = True`（N-1c、腕 "D"） | 4df534788d14 | K15（V14、N-1c D-L1） | 0.237 | 332 / 238 | 同じ系統の網（train の固定ノード＋編集の質量）。V66AG は K14（試験の中の網＋timsTOF の質量の守り）と K15 の 2 セルに分けた |
| T15 | `# ===== 0.500 APEX OVERLAY: DUAL-BAND EXTERNAL …` | 858927ae71dc | K17（V16） | 0.228 | 115 / 295 | V66AG は付加イオンを考える ExtLib2 を持つが、`ENABLE_EXTLIB2 = False`（K1） |
| T16 | `# What each layer did in this run …` | 8b27439af6ea | K25（V24） | 0.333 | 14 / 38 | 記録 |
| T17 | P5 tail（H-A-130 s5） | f7d17ec46ce3 | K18（V17） | 0.499 | 111 / 79 | |
| T18 | FR 3-25（Arsokan fp5） | aff91dc94d9c | K19（V18） | 0.428 | 110 / 148 | |
| T19 | APRIOR | 235053c0b6cd | K20（V19） | 0.333 | 118 / 128 | |
| T20 | `_UNIQ_NOTEBOOK = True` | 18773a91c722 | K21（V20） | 0.364 | 160 / 260 | |
| T21 | NPX | b0e6567fa97c | K22（V21） | 0.201 | 124 / 191 | Jaccard では K23（NPF、0.204）がわずかに上。名前で K22 に対応づけた |
| T22 | E180X | 052b505cb285 | K24（V23） | 0.302 | 93 / 83 | |
| T23 | `# ===== VIRTUAL NATURAL-PRODUCT TIER (casmi26-vt0) =====` | 9a09ff2cfb61 | K33（V31） | 0.915 | 5 / 7 | 下の「VT の違い」 |

V66AG にあって T に対応するセルが無いもの（全行を読んで、フラグと呼び出しを確かめた）:

| K のセル | 段 | フラグ・呼び出し（確認） | 構造 / 定数 | 生成コード | 学習し直せるか | 天然物（隠れテスト）に効く見込み |
|---|---|---|---|---|---|---|
| K14 | Omni-Adduct N-1c（試験の中の分子の網＋timsTOF の質量の守り） | `ENABLE_N1C = True`（K1）、呼び出しは K14 l.164 | 構造（網の証拠）。T も N-1c を持つ（T14）ので、新しいのは実装と分け方 | セルの中 | 学習なし | 推定: T14 と同じ種類の証拠 |
| K16 | Dual-Mode Consensus Neutral Mass Sync（[M+H]+ と [M−H]− の中性質量の合意、2〜25 位、1 位は守る） | `ENABLE_DUAL_MODE_MASS_SYNC = True`、`DUAL_MODE_MAX_PPM = 3.0`（K1）、呼び出しは K16 l.88 | 定数つきの規則（質量の証拠） | セルの中 | 学習なし | 正負の両方を持つ分子だけ。割合は数えていない |
| K23 | NPF（生合成の系統の事前分布、2〜25 位） | `_NPF_ON = True`（l.13）、呼び出しは l.200 `npf_run(…)` | 構造（新しい事前分布）。λ 0.35・γ 1.5 は定数 | セルの中。カーネルの中で、知識の表（`natural_products.parquet` の `np_pathway`）で LightGBM の多クラスを学習し、enveda-np-examples の 250 の正解の系統の比を使う（セルの冒頭のコメントによる。学習の部分のコードは一行ずつは読んでいない。実行もしていない） | 可（公開のコードで、毎回カーネルの中で学習する）。ただし公開の部品で、自前のモデルではない。#363（D2、§4.2）がすでに版 1 の段 3 の族 `npf` として測る案を書いている（ここでは新しい案を足さない） | 主張: 隠れテストに近い 250 の系統の比で寄せる。TC の fold np はこの 250 と同じ構造なので、ローカルで測ると漏れる（スキルの記録） |
| K32・K34 | analog チャネル（dump）＋ VT × analog の合意 | K32 `ANALOG_MODE = 'dump'` → K34 `AGREE_ON = True`、`AGREE_W = 0.5`、呼び出しは K34 l.96 `_vt_agree()`。VT の層が動いた分子だけ、analog も出した VT の候補に `0.5·(1 + clip(pred,−3,3)/3)` を足し、VT の規則で併合し直す | 構造（候補の合意の証拠）＋定数 | analog_ranker3 の学習コードは見つからない（#367） | 不可 | 主張: c3 型（プールに無い答え）の候補の合意 |
| K33（VT の違い） | VT の層＋**親のスペクトルの証拠（PS）** | `VT_CFG` に `'PS': {'w': 1.0, 'minm': 4, 'gate': False}`、`vt_pid.npy` を読む（l.50–51）。T の `'K': 100, 'NEURAL_K': 80` は無い（runner の既定 50 / 40、#363 D3）。埋め込みの `vt_core.py`（T 689e6af7… → K 7f1c1b64…）・`vt_runner.py`（bef1ac18… → 0e55f149…）が違い、`vt_kit_features.py`・`vt_kit_model.py` は同じ | 構造（新しい証拠）。VT の行（親 ＋ 変換 1 回）の親が train にスペクトルを持つとき、照会と親のスペクトルを modified cosine（前駆体の差だけずらしたピークも数える。±0.02 Da、対応ピーク ≥ 4、上位 60 ピークの √強度、[M+H]+・[M−H]−）で比べ、`prior += 1.0·類似度` を窓全体に足してから K で切る（`vt_core.ps_evidence` と呼び出し側）。`gate` が False なので、runner は最後に `s` から `w·ps` を引き戻す（`vt_runner.py` l.268–271、コメント「order only」）。つまり PS が効くのは層の窓の中の順と K での切り方だけで、パイプラインの答えとの比べには入らない | `vt_pid.npy` の作り方は `casmi26-vt-training-code` の `export_pid.py`（説明文の**主張**。一覧で存在は確認、中身は未読） | 学習なし（規則） | 推定: c3 型（親 ＋ 1 変換で届く答え）の順位に効く。親が train にスペクトルを持つ割合は数えていない |

VT の層は T と K の両方にある（vt0・vtlp）。違うのは PS と K / NEURAL_K だけ（`vt_core.py` の差分で確かめた範囲）。

## 5. 乗り換えの判断（Public は根拠にしない）

### 5.1 判断: baseline を K（または V66AG）に乗り換えない

1. **K の作者が足した 2 つは、定数つきの後処理**（表 A）。overlay の重み（0.46/0.31/0.13/0.10、0.75/0.50/1.10、1.35、「2〜4 位だけ」）と ICE+GL の 0.5/0.5 は、どれも作者が決めた定数。取り入れれば定数を写すことになり、ハイパラを触らない決まりに反する。どちらにも学習したモデルは無い
2. **土台が T とほぼ全部違う**（表 B: 24 セルのうち中身が同じなのは 3〈末尾の改行だけの違いを含む〉、1 行違いが 1）。こちらの版 1（PR #318 の `casmi26-ttp-ownfp-lgbm`・`-v400`）は T の上に組んであり、T と同じ docker_image に固定してある（日報 Q2）。乗り換えると、版 1 の配線、#317 の B5（時間）の見積もり、#365 の依存の点検をすべてやり直すことになる。締切（12/14）までの残りで見合わない（推定）
3. **V66AG で増えた学習済みの部品はどれも公開の部品**。analog_ranker3 は学習コードが見つからず、学習に使ったデータに漏れの疑いもある（#367）。NPF は公開のコードで、カーネルの中で学習する。どちらも、オーナーの方針の「(b) 自前で設計したモデル」には当たらない
4. **再現性の面でも依存が増える**。T と比べて、K（と V66AG）は `casmi26-vtpid`（CC-BY-NC-SA-4.0）と、V66AG の Output の写し（analog の 5 ファイル、ランカー 3 の学習コードは見つからない）を足している

### 5.2 Public について
K のページの 0.520 と T の 0.511 の差 +0.009 は、Public 1 回の SE（約 ±0.035、日報 Q2）より小さい。判断には使っていない。

### 5.3 判断を変えうる事実（次の ② に回す。この項目では決めない）
- **vt の生成と学習のコードが公開された**: `ishankarnick/casmi26-vt-training-code`（ライセンス MIT、2026-12-01 作成）。一覧で確認したファイル: `build_tier.py`、`export_pid.py`、`export_tier.py`、`gens.py`、`lp_feat.py`、`lprior.py`、`make_e1.py`、`merge_tier.py`、`pool_cid.py`、`pub.py`、`tf_logodds.py`、`tier_pc.py`、`vt_core.py`、`lprior_split_keys.npz`、`model_g1.txt`、`mlp_m1/m3/m4.pt`、`specbench_keys.parquet`、`tier0_tf_logodds.npy`、`log_*.txt` 8 個、`README.md`、`LICENSE`。説明文では、vt0（4,770 万の仮想の構造）・vtlp（`vt_lp_e1.npy`）・vtpid を作ったコードで、主催者の決まり（discussion 748882）に合わせて出したと書いている（**主張**）。`docs/research/isomer-evidence-features.md` の vt0 の行（「生成のスクリプトは … 見つからない」）は、それより前の時点の記録で、その後に公開された。T は vt0・vtlp を使うので、#365 の T の依存の評価が変わりうる。中身（入力の版が固定されているか、seed、出力の再現）は読んでいない
- **親のスペクトルの証拠（PS）は、学習を使わない新しい証拠**。c3 の候補源（#369）や編集の位置のずれたピーク（#374）と同じ「親のスペクトルとの比較」の発想。写すのではなく、自前の段 3 の族（親の train のスペクトルとの modified cosine と、対応ピークの数を列にし、重みはランカーに任せる）として検討の候補になる。測るなら、#361 と同じ共通の規則で照会 fold CV の c1・c2・c3 の 3 組で読む。v3_c2 は採否に使わず、漏れの点検の記録だけにする（漏れの点検: 親が照会自身や正解の別名であるものを除く）

## 6. #361（予測スペクトルの族の設計）への示唆

### 6.1 観察: rerank_multi では大きさ 2 の群は並びが変わらない（コードで確認）
`gl_fuse._z` は群の中の標本標準偏差（ddof 1）で z を作り、値が 2 未満・標準偏差 0 なら 0 にする。大きさ 2 の群では次のとおり。
- 基の点 1/(i+1) は 2 つで必ず違うので、z(rank) は上の候補が +1/√2、下が −1/√2
- 各シミュレータの z は、2 候補とも予測があって値が違えば ±1/√2、そうでなければ 0（被覆が 2 未満の予測器は足さない、rerank_multi の `if c >= 2`）
- 上の候補と下の候補の合計の差 = 2·(1/√2)·(1 + 0.5·s_ICE + 0.5·s_GL)、s ∈ {+1, 0, −1}。これが負になることは無い。0 になるのは両方のシミュレータが rank と逆（s = −1, −1）のときだけ。そのときは 1e-9 の格子で丸めた同点を、元の順で崩す（`sorted(key=(-fused, k))`）
- だから**大きさ 2 の群では順位は決して入れ替わらない**。12/03 夕の日報の言い方（「同点は両方が逆のときだけ」）と合う。作者の「z が必ず同点」は不正確（日報 C3 の記述のとおり）

効くのは大きさ 3 以上の群だけ。ただし TC の段 1 の窓では、上位 25 の最大の群の大きさの中央値が 23（#361 §3、k0・k1 の 10,469 照会）。大きさ 2 の群が占める割合は TC でも隠れテストでも数えていない。

### 6.2 族の列についての示唆（#361 の設計は変えない）
#361 §6 の事前登録の案は GLACIER だけの族 `fwgl` の 3 列（`fwgl_gap` = 群の最大との差、`fwgl_rank` = 群の中の順位、`fwgl_z` = 群の中の z〈母標準偏差〉）で、重みは段 3 の LightGBM（既定のハイパラ）が学ぶ。K の 0.5/0.5 のような定数は置かない。この点で #361 の設計は K の後処理と違い、この文書はそれを変えない。
- 6.1 の観察から言えること: 群の中の z だけでは、大きさ 2 の群は ±1（母標準偏差）か 0 の 2 値しか持たない。#361 の `fwgl_gap`・`fwgl_rank` は生の類似度の差と順位を持つので、この情報の欠けは起きない（推定）
- 追加の候補（#361 で事前登録する前に決めることで、この文書では決めない）: 生の類似度そのもの、群の大きさ、群の中で予測のある候補の数（被覆の数）。足すなら、#361 の Issue で測る前に列を固定し、レビューを通す
- 欠けの扱いは #361 §6 のとおり（予測が無い候補・群の大きさ 1 は NaN。MassSpecGym の学習側に正解が入る照会は、学習の行で族を照会ごと NaN にする）

### 6.3 測り方（この項目では測らない）
族にするなら、#361 の事前登録のとおり、照会 fold CV の c1（プールにあり・他の参照あり）、c2（プールにあり・参照なし）、c3（プールに無し）で測る。採否は共通の規則（3 組すべてで下限 ≥ −0.02、1 組以上で下限 > 0）で、MassSpecGym の学習側に入らない照会で読む。

v3_c1・v3_c2 について: 計画（項目 2 の v3 の行）は「照会 fold CV の c1・c2・c3 と v3_c1・v3_c2（#361 の事前登録）で測る」と書いている。しかし #361 の文書（l.17・l.162）と #363（§4）は、**v3_c1・v3_c2 を採否に使わない**と決めている。版 1 の段 3 の族は、v3 の正解を含む train で学習した部品の上にあるからである（計画の共通の決まりの v3 の行と同じ理由）。この文書は #361 の決まりに従う。v3_c1・v3_c2 は採否に使わない。使うとしても、#361 で事前に決めた記録だけの点検にとどめる。計画の文言とのこの食い違いは、#376 に書いて次の ② に渡す。

## 7. ishankarnick/casmi26-vtpid

- ファイル（`kaggle datasets files --page-size 100`、確認）: `vt_pid.npy` 1 個、190,809,696 B、作成 2026-11-27 07:11:39
- ライセンス（`kaggle datasets metadata`、確認）: **CC-BY-NC-SA-4.0**（vt0 と同じ）
- 説明文（**主張**）: vt0 の `vt_mass.npy` の各行に int32 が 1 つ。その仮想の構造を作った親（casmi26-v2-pool の `pool_meta.parquet` の pid）。98.9% の行は親が 1 つで、残りは親のうちの 1 つを入れてある。プールだけから作ったので NIST のデータを含まない。作ったスクリプトは `casmi26-vt-training-code` の `export_pid.py`
- この競技での可否: NC のライセンスの扱いは vt0・MassBank harmonized と同じ問題で、#365 の依存の点検の範囲。この文書では決めない

## 8. 読んでいないもの・確かめていないもの

- T と V66AG で同じ名前の段（mass prior、N-1c、ExtLib、P5 tail、FR 3-25、APRIOR、UNIQ、NPX、E180X）の中の、一行ずつの違い（定数の違いか、実装の違いか）
- V66AG の Output の 5 ファイルと K31 の中身の照合。手元の V66AG が、K がクレジットする版（scriptVersionId 376615142）かどうか
- v4g assets の `gl_fuse.py`・`fuse.py` と、手元の版の sha256 の照合（サイズだけ一致）
- `casmi26-vt-training-code` の中身
- K の採点の再実行で ICE+GL・overlay・PS が実際に何分子を変えたか（作者の数字はページにも出力にも見ていない）
