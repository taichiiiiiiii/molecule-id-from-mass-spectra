# 調査: 同じ式の異性体を分ける証拠（文献と 160 列の測定、#417）

計画 2026-12-07 朝 項目 4（カード t_dc769704）。親 #3。関連: #399（issuecomment-7460525915）、#413（族 cons の不採）。
**読むだけ**: 学習 0、採否 0、提出 0、GPU 0。v3 は開いていない。測ったのは照会 fold CV の rows（版 1 ＋ CH2）の列の値だけ。

印の意味:
- **確認**: 原文・API の応答・こちらの出力を今回読んだ
- **主張**: 著者の申告で、こちらでは再現していない
- **既読**: 前の docs で読んだ記録があり、今回は開いていない
- **未確認**: 今回は確かめていない

## 0. なぜ調べるか

- #399 の 164 照会では、段 3 ランカーの 1 位が正解と同じ分子式の異性体だった照会が 156（0.951）あった（issuecomment-7460525915）。164 照会は「対照で正解が 2〜25 位、jointmol の列でだけ正解が 1 位」の照会
- 族 cons（#413）は不採だった。この週は §7 の決まりがあるので、新しい族は定義しない（§4）
- そこで次の 2 つを 1 つの文書に記録する。次の機会の材料、または最終の選びの説明に使う
  - (1) 文献: 異性体を分ける入力・表現
  - (2) いまの 160 列のうち、同じ式の候補どうしで値が変わる列の数え

## 1. 測定（値を見る前に Issue #417 本文で固定した測り方）

### 1.1 入力と手順

- rows: `pollers/c3stage3/out/run2/variant/rows/rows_{0,1,2,3}.npz`（CV の 4 本だけ。v3 の `rows_1xx` は読まない）と、同じ dir の `feats/` の 5 族（analog_struct・derivation・frag2・fragnet・model_views）
  - 列は `pollers/c3stage3/out/v1ch2_ranker/ranker_v4b.json` の features と名前・順が一致した（160 列。一致しなければ止める作り）
- 候補の分子式: `feats/ids` の pid から構造を引き、RDKit の `CalcMolFormula` で計算した
  - pid ≥ 0: `pool_meta.parquet` の smiles
  - 生成の候補（pid < 0）: ctx の `smiles_gen`
  - RDKit で読めない構造は 0 件だった
  - 参考として、pool の formula 列・ctx の formula_gen とも照合した。不一致はどちらも 0（pool 961,931 候補、生成 180,363 候補）
- (a) 全照会: 照会ごとに、同じ分子式の候補が 2 つ以上ある群（以下「式の群」）を作る。列ごとに「群の中で一定でない式の群の数 / 式の群の数」を数える
  - 一定 = 群の全行が float32 で同じ値。NaN どうしは同じ値として扱う
  - 正解は使わない
- (b) #399 の 164 照会: ランカーの 1 位と正解の分子式が同じ照会について、列ごとに「両者が同じ値の照会の数」を数える
  - ランカーの 1 位: 対照（版 1 ＋ CH2）の CV の点が群で最大の行
  - 正解: 正解の行が複数なら、点が最大の行
  - 照会の一覧と 1 位・正解の pid は `cache/scratch/c399_jm164/out/jm164_per_query.csv` を使い、pid の一致を assert した。この csv は `jm164.py`（sha256 e1223bce…4a661）の出力（sha256 69a4e8d5…0b12）
  - 対照の点から作り直した rr が `judge_out/control/per_query.csv` と全照会で一致することも assert した
- スクリプト: `scripts/research/isomer_cols.py`。出力は `docs/research/isomer-evidence/isomer_cols.json`（§5）

### 1.2 (a) 全照会の数え

- 照会 10,469、行 1,142,294。式の群は 35,624（式の群に入る行 1,124,422、式の群を持つ照会 10,277）
  - 型ごとの式の群: c1 7,275、c2 16,027、c3 12,322
  - 群の大きさ: 2 が 6,579、3 が 3,784、…、26 以上が 9,584（全部は json の `group_size_hist`）
- **割合が 1% 未満の列: 38**（割合 0 が 37 列と、`mass_ppm` 0.17%）
- 割合の帯ごとの列の数（160 列の内訳）:
  - = 0: 37
  - 0 < 割合 < 1%: 1
  - 1% ≤ 割合 < 50%: 33
  - 50% ≤ 割合 < 99%: 56
  - 99% ≤ 割合 < 100%: 12
  - = 100%: 21
- 割合 0 の 37 列（式の群の中で一度も値が変わらない）:
  - lib_grp_max、ap_grp_max、top_sim、top_sim_np、n_analog_hi
  - fz_grp_ent、fz_grp_gap
  - el_c、el_n、el_o、el_sum
  - sf_int、sf_cnt、sf_top10、sf_gap
  - formula_share、n_formula、formula_is_top
  - n_heavy、n_cand、n_query、n_pos、n_neg、target_mass、q_npeaks
  - agree_lib、agree_ap、n_gen
  - xs_max、xs_mean、xs_merged、xs_gap、xs_rank、xs_z、xs_top、xs_grp_gap
  - derivation__dp_iso_n_hit
- 読むときの注意（解釈ではなく、数から言えること）
  - 「一定でない」は、その列が異性体の区別に役立つことを意味しない
  - 例: `el_c`・`el_n`・`el_o`・`el_sum` は 35,624 群すべてで一定だが、`el_rank` は 35,624 群すべてで一定でない。つまり `el_rank` の値は、同じ式の中で元素の数以外の何かで決まっている。何で決まるかは今回は確かめていない（未確認）

### 1.3 (b) #399 の 164 照会

- ランカーの 1 位と正解の分子式が同じ照会: **156 / 164**。#399 の (ii) の 156 と同じ数。#399 は pool の formula 列と formula_gen で数え、こちらは RDKit で数えた
- 156 照会での「1 位と正解が同じ値」の数ごとの列の数（160 列の内訳）:
  - 156 / 156（どの照会でも同じ値）: 37 列。(a) で割合 0 の 37 列と同じ集合（表の両方の欄で確かめられる）
  - 100〜155: 32
  - 1〜99: 59
  - 0（どの照会でも違う値）: 32
- (a) の割合が 99% 以上なのに (b) で同じ値の照会がある列: `best_tan` 4、`fp_bits` 4。その他の 99% 以上の 31 列は 0

### 1.4 経路 ap と、誤った 1 位を推す件との関係（数だけ）

- #399 の (i)（issuecomment-7460525915）: 164 照会で、経路 ap は有効が 164 照会。正解が ap で 1 位なのは 11、ランカーの 1 位が ap で 1 位なのは 62
- 今回の数え:
  - `ap` は (a) の割合 99.92%（35,595 / 35,624 群）。(b) で 1 位と正解が同じ値の照会は 0 / 156
  - `ap_gap` も同じく 99.92% と 0 / 156
  - `ap_rank` は 100% と 0 / 156
  - `ap_grp_max` と `agree_ap` は割合 0 で、156 / 156 が同じ値
- ap の列は、同じ式の候補どうしでもほぼ必ず値が違う。そのうえで、164 照会では ap が正解より誤った 1 位の方を多く 1 位にしている（62 対 11）。この 2 つの数を並べて記録するだけで、ap の重みや族の定義には使わない

### 1.5 160 列すべての表

ranker_v4b.json の features の順。「一定でない群」の分母は式の群 35,624。(b) の分母は 156 照会。

| # | 列 | 一定でない群 | 割合 | (b) 同じ値の照会（/156） |
|---|---|---|---|---|
| 1 | `lib_max` | 28,561 | 80.17% | 93 |
| 2 | `lib_mean` | 28,567 | 80.19% | 93 |
| 3 | `lib_top3` | 28,563 | 80.18% | 93 |
| 4 | `lib_nspec` | 28,098 | 78.87% | 94 |
| 5 | `lib_cos` | 27,769 | 77.95% | 99 |
| 6 | `lib_max_rank` | 35,624 | 100.00% | 0 |
| 7 | `lib_gap` | 27,898 | 78.31% | 96 |
| 8 | `lib_grp_max` | 0 | 0.00% | 156 |
| 9 | `lib_hit` | 20,618 | 57.88% | 100 |
| 10 | `lib_same_adduct` | 26,972 | 75.71% | 97 |
| 11 | `ap` | 35,595 | 99.92% | 0 |
| 12 | `a1` | 35,595 | 99.92% | 0 |
| 13 | `best_tan` | 35,582 | 99.88% | 4 |
| 14 | `top_tan` | 35,596 | 99.92% | 0 |
| 15 | `mean_tan` | 35,600 | 99.93% | 0 |
| 16 | `ap_rank` | 35,624 | 100.00% | 0 |
| 17 | `ap_gap` | 35,595 | 99.92% | 0 |
| 18 | `ap_grp_max` | 0 | 0.00% | 156 |
| 19 | `top_sim` | 0 | 0.00% | 156 |
| 20 | `ap_np` | 33,432 | 93.85% | 6 |
| 21 | `best_tan_np` | 33,426 | 93.83% | 7 |
| 22 | `top_sim_np` | 0 | 0.00% | 156 |
| 23 | `ap_np_gap` | 33,432 | 93.85% | 6 |
| 24 | `ap_sum` | 35,600 | 99.93% | 0 |
| 25 | `n_analog_hi` | 0 | 0.00% | 156 |
| 26 | `tan_zero_shift` | 14,001 | 39.30% | 75 |
| 27 | `fz` | 35,624 | 100.00% | 0 |
| 28 | `fz_z` | 35,624 | 100.00% | 0 |
| 29 | `fz_rank` | 35,624 | 100.00% | 0 |
| 30 | `fz_gap` | 35,624 | 100.00% | 0 |
| 31 | `fz_norm` | 35,624 | 100.00% | 0 |
| 32 | `fz_top` | 9,732 | 27.32% | 87 |
| 33 | `fz_softmax` | 33,711 | 94.63% | 0 |
| 34 | `fz_grp_ent` | 0 | 0.00% | 156 |
| 35 | `fz_grp_gap` | 0 | 0.00% | 156 |
| 36 | `fz_single` | 35,624 | 100.00% | 0 |
| 37 | `fz_single_gap` | 35,624 | 100.00% | 0 |
| 38 | `fz_merged` | 35,624 | 100.00% | 0 |
| 39 | `fz_merged_gap` | 35,624 | 100.00% | 0 |
| 40 | `fp_cos` | 35,624 | 100.00% | 0 |
| 41 | `fp_tan` | 35,614 | 99.97% | 0 |
| 42 | `fp_ll` | 35,624 | 100.00% | 0 |
| 43 | `fp_ll_gap` | 35,624 | 100.00% | 0 |
| 44 | `el_c` | 0 | 0.00% | 156 |
| 45 | `el_n` | 0 | 0.00% | 156 |
| 46 | `el_o` | 0 | 0.00% | 156 |
| 47 | `el_sum` | 0 | 0.00% | 156 |
| 48 | `el_rank` | 35,624 | 100.00% | 0 |
| 49 | `fr_int` | 30,870 | 86.66% | 79 |
| 50 | `fr_int_mean` | 33,467 | 93.95% | 67 |
| 51 | `fr_cnt` | 31,228 | 87.66% | 81 |
| 52 | `fr_top10` | 29,323 | 82.31% | 114 |
| 53 | `fr_strict` | 30,069 | 84.41% | 80 |
| 54 | `fr_rank` | 35,600 | 99.93% | 0 |
| 55 | `fr_gap` | 30,870 | 86.66% | 79 |
| 56 | `fr_z` | 30,870 | 86.66% | 79 |
| 57 | `fr_n` | 34,978 | 98.19% | 29 |
| 58 | `sf_int` | 0 | 0.00% | 156 |
| 59 | `sf_cnt` | 0 | 0.00% | 156 |
| 60 | `sf_top10` | 0 | 0.00% | 156 |
| 61 | `sf_rank` | 35,600 | 99.93% | 0 |
| 62 | `sf_gap` | 0 | 0.00% | 156 |
| 63 | `formula_share` | 0 | 0.00% | 156 |
| 64 | `n_formula` | 0 | 0.00% | 156 |
| 65 | `formula_is_top` | 0 | 0.00% | 156 |
| 66 | `mass_ppm` | 60 | 0.17% | 155 |
| 67 | `mass_ppm_rank` | 35,624 | 100.00% | 0 |
| 68 | `n_heavy` | 0 | 0.00% | 156 |
| 69 | `fp_bits` | 35,581 | 99.88% | 4 |
| 70 | `n_cand` | 0 | 0.00% | 156 |
| 71 | `n_query` | 0 | 0.00% | 156 |
| 72 | `n_pos` | 0 | 0.00% | 156 |
| 73 | `n_neg` | 0 | 0.00% | 156 |
| 74 | `target_mass` | 0 | 0.00% | 156 |
| 75 | `q_npeaks` | 0 | 0.00% | 156 |
| 76 | `lib_x_fz` | 28,466 | 79.91% | 93 |
| 77 | `ap_x_fz` | 35,600 | 99.93% | 0 |
| 78 | `agree_lib` | 0 | 0.00% | 156 |
| 79 | `agree_ap` | 0 | 0.00% | 156 |
| 80 | `fr_x_fz` | 35,190 | 98.78% | 3 |
| 81 | `is_gen` | 5,283 | 14.83% | 112 |
| 82 | `gen_parent_sim` | 5,318 | 14.93% | 109 |
| 83 | `gen_steps` | 5,283 | 14.83% | 112 |
| 84 | `gen_parent_tan` | 5,457 | 15.32% | 88 |
| 85 | `n_gen` | 0 | 0.00% | 156 |
| 86 | `gen_rank_fz` | 5,132 | 14.41% | 112 |
| 87 | `xs_max` | 0 | 0.00% | 156 |
| 88 | `xs_mean` | 0 | 0.00% | 156 |
| 89 | `xs_merged` | 0 | 0.00% | 156 |
| 90 | `xs_gap` | 0 | 0.00% | 156 |
| 91 | `xs_rank` | 0 | 0.00% | 156 |
| 92 | `xs_z` | 0 | 0.00% | 156 |
| 93 | `xs_top` | 0 | 0.00% | 156 |
| 94 | `xs_grp_gap` | 0 | 0.00% | 156 |
| 95 | `derivation__dg_min_steps` | 5,193 | 14.58% | 117 |
| 96 | `derivation__dg_n_combo` | 5,187 | 14.56% | 119 |
| 97 | `derivation__dg_n_sib` | 5,268 | 14.79% | 114 |
| 98 | `derivation__dg_rank_site` | 5,329 | 14.96% | 100 |
| 99 | `derivation__dg_rank_sup` | 5,199 | 14.59% | 118 |
| 100 | `derivation__dg_sib_rank` | 5,325 | 14.95% | 104 |
| 101 | `derivation__dg_site_logfr` | 5,329 | 14.96% | 100 |
| 102 | `derivation__dg_tf_logfr` | 5,273 | 14.80% | 112 |
| 103 | `derivation__dg_zd_only` | 2,529 | 7.10% | 145 |
| 104 | `derivation__dj_rank_sim` | 5,248 | 14.73% | 114 |
| 105 | `derivation__dj_rank_site_der` | 5,447 | 15.29% | 76 |
| 106 | `derivation__dp_best_sim` | 2,509 | 7.04% | 120 |
| 107 | `derivation__dp_best_sim_nz` | 1,486 | 4.17% | 134 |
| 108 | `derivation__dp_hit` | 2,509 | 7.04% | 124 |
| 109 | `derivation__dp_iso_n_hit` | 0 | 0.00% | 156 |
| 110 | `derivation__dp_iso_nz_gap` | 1,430 | 4.01% | 141 |
| 111 | `derivation__dp_rank_sim` | 5,387 | 15.12% | 94 |
| 112 | `derivation__dp_site_logfr` | 2,509 | 7.04% | 112 |
| 113 | `derivation__dp_zd_only` | 1,354 | 3.80% | 141 |
| 114 | `frag2__cov_grp_gap` | 29,500 | 82.81% | 80 |
| 115 | `frag2__cov_rank` | 29,500 | 82.81% | 80 |
| 116 | `frag2__cov_vs_lead` | 29,502 | 82.81% | 80 |
| 117 | `frag2__covw1` | 29,500 | 82.81% | 80 |
| 118 | `frag2__dl_sup_gap` | 9,531 | 26.75% | 151 |
| 119 | `frag2__excl_gain` | 32,302 | 90.67% | 87 |
| 120 | `frag2__excl_loss` | 31,839 | 89.38% | 77 |
| 121 | `frag2__grp_gap` | 33,465 | 93.94% | 66 |
| 122 | `frag2__grp_rank` | 33,465 | 93.94% | 66 |
| 123 | `frag2__llr_vs_lead` | 30,118 | 84.54% | 99 |
| 124 | `frag2__mix_grp_gap` | 33,614 | 94.36% | 62 |
| 125 | `frag2__mix_rank` | 33,614 | 94.36% | 62 |
| 126 | `frag2__mix_vs_lead` | 33,612 | 94.35% | 62 |
| 127 | `analog_struct__dr_ring_wabs` | 26,992 | 75.77% | 100 |
| 128 | `analog_struct__fd_wmean` | 5,316 | 14.92% | 109 |
| 129 | `analog_struct__fx_max` | 4,263 | 11.97% | 125 |
| 130 | `analog_struct__rs_jac_wmean` | 29,103 | 81.69% | 102 |
| 131 | `analog_struct__sc_gen_wsum` | 12,608 | 35.39% | 100 |
| 132 | `analog_struct__st_ap` | 29,779 | 83.59% | 62 |
| 133 | `analog_struct__st_fgap` | 29,779 | 83.59% | 62 |
| 134 | `analog_struct__st_gap` | 29,779 | 83.59% | 62 |
| 135 | `analog_struct__st_rank` | 29,779 | 83.59% | 62 |
| 136 | `analog_struct__sub_ac_max` | 9,427 | 26.46% | 110 |
| 137 | `analog_struct__sub_ca_max` | 8,270 | 23.21% | 114 |
| 138 | `analog_struct__subf_ac_max` | 4,235 | 11.89% | 93 |
| 139 | `analog_struct__subf_ca_max` | 4,555 | 12.79% | 100 |
| 140 | `model_views__fzABD_gap` | 35,624 | 100.00% | 0 |
| 141 | `model_views__fzABD_rank` | 35,624 | 100.00% | 0 |
| 142 | `model_views__fzD_gap` | 35,624 | 100.00% | 0 |
| 143 | `model_views__fzD_rank` | 35,624 | 100.00% | 0 |
| 144 | `model_views__fzD_z` | 35,624 | 100.00% | 0 |
| 145 | `model_views__rank_spread` | 33,944 | 95.28% | 35 |
| 146 | `model_views__rank_worst` | 35,264 | 98.99% | 13 |
| 147 | `fragnet__fn_fc_rank` | 35,215 | 98.85% | 4 |
| 148 | `fragnet__fn_gap` | 35,133 | 98.62% | 5 |
| 149 | `fragnet__fn_grp_gap` | 35,133 | 98.62% | 5 |
| 150 | `fragnet__fn_grp_rank` | 35,133 | 98.62% | 5 |
| 151 | `fragnet__fn_pk_rank` | 33,574 | 94.25% | 45 |
| 152 | `fragnet__fn_rank` | 35,133 | 98.62% | 5 |
| 153 | `fragnet__fn_raw_gap` | 35,212 | 98.84% | 4 |
| 154 | `fragnet__fn_raw_grp_gap` | 35,212 | 98.84% | 4 |
| 155 | `fragnet__fn_raw_rank` | 35,212 | 98.84% | 4 |
| 156 | `fragnet__fn_raw_vs_lead` | 35,212 | 98.84% | 4 |
| 157 | `fragnet__fn_score` | 35,133 | 98.62% | 5 |
| 158 | `fragnet__fn_score_max` | 34,040 | 95.55% | 7 |
| 159 | `fragnet__fn_sp_rank` | 35,007 | 98.27% | 6 |
| 160 | `fragnet__fn_vs_lead` | 35,133 | 98.62% | 5 |

## 2. 文献（異性体の区別に関わる手法）

台帳 `papers-index.md` での既読の照合を先に行った。arXiv 番号・DOI・題名・呼び名で `git grep -i`（origin/main の docs 全体）を引いた結果:

- MassFormer・SCARF: 台帳の行は 0。ほかの論文の表の数値として名前が出るだけ（`fragment-isomer-ranking.md:92`、`np-domain-shift.md:10`）
- 3DMolMS・FIORA・PMC12909378: 0 件
- この 5 本を台帳の 118〜122 に足した

ライセンスと規則上の危険は #365 §1（`final-selection-rule.md` §1）の分類で書く: 可 / 可（条件つき）/ 危険（説明だけ）/ 危険（不可）/ 未確認。NIST 由来の学習は規則 750330・744470 で不可（`rules-and-deps.md`）。

### 2.1 一覧

**MassFormer**（arXiv:2111.04824v3、Nat Mach Intell doi:10.1038/s42256-024-00816-8）
- 今回の確認: 開いて確かめた。arXiv HTML v3 を取得し、§2.5、§4.2 の特徴の表、Data/Code Availability を読んだ
- 使う入力: 2D のグラフ（元素・次数・水素数・混成など）。立体・配座・3D 座標は使わない（本文「do not include any stereochemical, conformer, or 3D coordinate information」）
- 異性体についての記述（主張）
  - CASMI 2016 の正イオン 124 照会で、top-1 は FP .34、CFM .25。本文によると MassFormer はほかの指標ではおおむね首位だが、CASMI の top-1 では FP より下（同じ表の pCASMI の top-1 でも FP .19 が MassFormer より上）
  - この候補は主催者が ChemSpider から質量の近い化合物を引いたもので、同じ式の異性体だけの集合ではない
  - pCASMI では候補の立体を除き、立体異性体をまとめた
- 規則上の危険: 学習データは NIST20 なので、配布の重みは**危険（不可）**。コードは BSD-2-Clause（本文の Code Availability）
- 自前で学び直せるか: 可能性はある（train だけで学ぶ GPU 学習）。凍結 12/12 までの計画は無い

**SCARF**（arXiv:2303.06470v3、Goldman ほか）
- 今回の確認: 開いて確かめた。arXiv HTML v3 の §4.3 Retrieval と §4.1 を読んだ
- 使う入力: 分子グラフ → 断片の分子式の集合（prefix tree）→ 強度
- 異性体についての記述（主張）
  - 正解と同じ前駆体の式を持つ PubChem の異性体のうち、Tanimoto の高い 49 を偽物にした検索を行った
  - NIST20 で top-1 18.7%・top-5 54.1%
  - NPLIB1 では「cosine の良さと検索の順位が相関しない」と著者が書いている
- 規則上の危険: 主な結果は NIST20 で、その重みは**危険（不可）**。NPLIB1（GNPS 由来）版の重みの配布は未確認。論文は CC BY-SA 4.0
- 自前で学び直せるか: ms-pred の実装（#118 の記録では MIT）で train から学び直す形なら可能性はある。計画は無い

**3DMolMS**（Bioinformatics 39(6) btad354、doi:10.1093/bioinformatics/btad354、PMC10281859）
- 今回の確認: 開いて確かめた。Europe PMC の全文 XML で、要旨・データの表・Availability を読んだ
- 使う入力: 3D の配座（原子の座標と属性）。配座を入力にするのは今回の 5 本のうちこれだけ
- 異性体についての記述（主張）
  - 「異性体」という語は本文に 0 回（`isomer` の検索で 0）。同じ式の候補での検索の数値は無い
  - 学んだ表現を保持時間・CCS の予測に移せると要旨にある
- 規則上の危険: 学習データは NIST20 と Agilent PCDL なので、重みは**危険（不可）**（NIST20 だけで不可に当たる。PCDL の公開の条件は未確認）。論文は CC BY 4.0、コードは GitHub（ライセンスは未確認）
- 自前で学び直せるか: 未確認
- 補足: 見える test の列（`test.parquet`）には保持時間も CCS も無い（確認）。その経路はこの競技では入力が無い

**FIORA**（Nat Commun doi:10.1038/s41467-025-57422-4。bioRxiv 10.1101/2024.04.22.590551）
- 今回の確認: **未確認**（Crossref で題名・ライセンス〈CC BY 4.0〉だけ取った。本文は開いていない）
- 使う入力: 題名によると「1 回の開裂の局所の近傍」から予測する
- 異性体についての記述・規則上の危険・自前で学び直せるか: すべて未確認

**ICEBERG**（arXiv:2304.13136）
- 今回の確認: 既読（`isomer-rerank.md` #118、`isomer-evidence-features.md` #276、台帳 32）
- 使う入力: 分子グラフから断片の木を自己回帰で作る
- 異性体についての記述（主張、既読の記録から）
  - Tanimoto の高い PubChem の異性体 49 を候補にした NIST20 の top-1: InChIKey 分割で 36.0、Scaffold 分割で 27.9
  - NPLIB1 では top-1 が次点より 9 ポイント上
- 規則上の危険: MassSpecGym 版は主催者が名指しで承認していて**可**（744338・745841、`glacier-iceberg-provenance.md`）。NIST 版は不可
- 自前で学び直せるか: ms-pred（MIT）。学び直しの計画は無い

**FraGNNet**（arXiv:2404.02360）
- 今回の確認: 既読（#118、台帳 33「保留」）
- 使う入力: 組合せで作った断片の DAG に確率を載せる
- 異性体についての記述（主張、#118 の表 2）: 上と同じ 49 の偽物で、NIST20 の top-1 が InChIKey 分割 36.0・Scaffold 分割 30.3
- 規則上の危険: NIST 学習の重みは**危険（不可）**
- 自前で学び直せるか: 許可されたデータで作り直せば可能性はある（台帳 33）。凍結までの計画は無い

**CFM-ID 4.0**（doi:10.1093/nar/gkac383、10.1021/acs.analchem.1c01465）
- 今回の確認: 既読（台帳 53・89「不採」）
- 使う入力: 規則と確率で開裂を組み合わせる
- 異性体についての記述（主張）: MassFormer の CASMI 2016 の表で top-1 .25（上）
- 規則上の危険: 既定の重みの出所が未確認で、**未確認**（台帳 89）
- 自前で学び直せるか: 今は計画しない（台帳 89）

**MetFrag（統計学習版）**（doi:10.1186/s12859-019-2954-7）
- 今回の確認: 既読（台帳 95、#276）
- 使う入力: 断片の部分構造の指紋と、m/z の対応の事後確率
- 異性体についての記述: 考え方を fragnn と H3 群に使ったが、fragnn は v3 で不採（台帳 95）
- 規則上の危険: 式から自前で書く形なら**可**。コードはライセンスのファイルが見当たらず、写さない
- 自前で学び直せるか: 自前で書いた（fragnn）

**MAGMa**（doi:10.5702/massspectrometry.s0033）
- 今回の確認: 既読（台帳 105「参照」）
- 使う入力: 部分構造の断片を観測ピークに割り当てる
- 異性体についての記述: MetFrag-lite と同じ形で、証拠が増えない見込み（台帳 105）
- 規則上の危険: 手法を自前で書く形なら**可**
- 自前で学び直せるか: 学習の無い規則の方法

**MARASON**（arXiv:2502.17874）
- 今回の確認: 既読（台帳 37「不採」）
- 使う入力: 参照スペクトルとのグラフの照合で検索を補う
- 異性体についての記述: #276 で読んだアブレーション
- 規則上の危険: NIST の事前学習の擬似ラベルを含み、**危険（不可）**（台帳 37）
- 自前で学び直せるか: GPU で新しい NN を学ぶことになり、不採（台帳 37）

**Kreutzer 2026**（PMC12909378、doi:10.1007/s00216-025-06303-2）
- 今回の確認: 開いて確かめた（Europe PMC の全文 XML を取得し、キーワードと序論の冒頭を確かめた。序論と結論は 12/07 朝 ① の report Q5 で読んだ）
- 使う入力: 分子のネットワーク、conformal 予測、指紋の模型
- 異性体についての記述: 内分泌かく乱物質の毒性の優先づけの論文で、**構造の同定・順位づけの手法ではない**（report Q5 と一致）
- 規則上の危険: 該当しない（不採）。CC BY 4.0
- 自前で学び直せるか: 該当しない

### 2.2 文献から言えること（数と記述だけ）

- 同じ式の候補での検索の数値は、どれも NIST20 か NPLIB1 の、Tanimoto の高い異性体 49 を偽物にした設定のもの（主張）
  - 順方向の予測の top-1 はそこで 18〜36%
  - SCARF の著者は、NPLIB1 では cosine の良さと検索の順位がそろわないと書いている
- 規則で使えると確かめられている順方向の予測の重みは、ICEBERG と GLACIER の MassSpecGym 版だけ（主催者の承認、`glacier-iceberg-provenance.md`）。GLACIER は 0.487 系統に入っている（台帳 41）。ICEBERG をいまの段 3 の列で使っているかは、今回は確かめていない
- 残りは NIST 由来の重みか、重みの出所が未確認。使うには train から学び直す必要がある（GPU 学習。凍結 12/12 までの計画には無い）
- 立体・配座を入力にするのは 3DMolMS だけ。指標は立体を除いて照合する（746878「Metric Update (RemoveStereochemistry)」、`rules-and-deps.md`）。なので、ここで言う同じ式の異性体は構造異性体（位置異性体など）を指す（推定。#399 の 156 照会の中の内訳は数えていない）

## 3. 族 cons の不採・§7 との関係

- §7 の出典: 族 cons の事前登録 `docs/research/cons-prereg.md` §7（#413 issuecomment-7459293476 に貼られた c19bac2 の写し）。不採の後は「原因分析だけ」で、「別の族の定義を同じ週に作り直さない」
- cons は 12/07 朝の判定で不採になった（#413）
- 凍結は 12/12（`final-selection-rule.md` §6・§10）
- だからこの文書は、§1 の数えも §2 の表も、族の定義・列の選び・重みには使わない

## 4. 結論

- (a) 160 列のうち、同じ式の候補どうしで一度も値が変わらない列は 37、割合が 1% 未満の列は 38。99% 以上の群で値が変わる列は 33
- (b) #399 の 164 照会のうち、1 位と正解が同じ式の照会は 156。そのうち、どの照会でも 1 位と正解が同じ値の列は 37、どの照会でも違う値の列は 32
- 文献: 同じ式の候補を分ける順方向の予測のうち、規則で使えると確かめられている重みは ICEBERG と GLACIER の MassSpecGym 版だけ（§2.2）。表の 4 本（ICEBERG・FraGNNet・MassFormer・SCARF）のうち ICEBERG 以外は、train からの学び直しが要る
- **この測定に基づく族は今週作らない。次に族を作って同じ dev の CV で判定するときは、この 164 照会の数え（dev の正解を使った）を見たことを開示する**

## 5. 再現

- 実行（クローン、head d42a2ee）:
  ```
  POLL=/Users/taichi/.hermes/profiles/massspec/workspace/casmi_daily/pollers
  .venv/bin/python scripts/research/isomer_cols.py --arm $POLL/c3stage3/out/run2/variant \
    --v4b $POLL/c3stage3/out/v1ch2_ranker/ranker_v4b.json --pool $POLL/s1local/a/work/pool_meta.parquet \
    --control $POLL/jointmol/judge_out/control \
    --jm164 /Users/taichi/.hermes/profiles/massspec/cache/scratch/c399_jm164/out/jm164_per_query.csv --out <out.json>
  ```
- 出力: `docs/research/isomer-evidence/isomer_cols.json`
  - sha256 1eb9cc1fb0447ac7b1372fd58b110697f1975bdc3bc9d1dcacbabfc1ed888c94
  - head d42a2eea…、`scripts_dirty` false、script sha256 8055b361…
  - 入力の sha256（rows 4 本・ranker_v4b.json・pool_meta・対照の per_query.csv と fold 5 本・jm164_per_query.csv）は json の `inputs` にある
- 資源: 18.5 s、peak memory footprint 2,175,781,360 B（`/usr/bin/time -l`）
- **1 回目の走り（head 486ce95）の peak footprint は 44,578,927,088 B だった**
  - 原因: `ranker_query_fold_cv.load_rows` の族の読み込みが、群ごとに npz の F を読み直す。各スライスがファイル全体の配列を握ったまま残る
  - 起動前の関門（memory_pressure の空き 36%）は通っていたが、計画の見込み（peak 2 GB 前後）を大きく超えた。走りは 61.5 s で rc 0 だった
  - 対策: 族を 1 ファイルにつき 1 回だけ読む `load_rows_lean` に替えた（commit d42a2ee。`R.load_rows` と同じ値になることを合成データのテストで確かめた）
  - 1 回目と 2 回目の出力は、head・script の sha256・秒・peak の 4 つ以外はすべて一致した
- 計算の確かめ方（レビュー向け）: json の `columns` の各列の `noncon_groups`・`b_equal_in_samef` が §1.5 の表と一致する。表は json から機械的に作った
