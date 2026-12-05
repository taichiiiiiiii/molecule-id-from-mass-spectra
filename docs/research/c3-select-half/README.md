# #392 選ぶ半分の数え（出力の写し）

`scripts/research/c3_select_half_count.py` の出力（`outputs/local_eval/c3select/`）から、レビューと記録に要るものだけを写した。定義は `docs/research/analog-search-metric.md`（#393）§3.1・§3.2 の 1・§4。**確かめる半分（1,761 照会）は行数を数えただけで、ctx・スペクトル・近い構造は計算していない。**

- `sel_queries.csv`: 選ぶ半分の照会 1,766（shard・gid・sid・fold）。sha256 `6b4f2ff8c2bc926cdd03d7df2da51f4ae79629e50e22bc55ecfe5a7ad0c62b57`
- `report_per_query.csv`: 照会ごとの天井（C_all・C_win）と各指標の R_100・R_6・最初の近い構造の順位（選ぶ半分だけ）
- `report.json`: fold ごとの数、M0 に対する McNemar の正確検定（片側、R_100）、選びの規則の出力
- `prep_run.json`・`m1_run*.json`・`m23_run.json`: 入力の sha256、秒、max RSS、excluded_keys の assert の結果

## 実行（12/05 12:45〜12:57 JST、クローン `/Users/taichi/work/molecule-id-dev`、.venv の python、CPU）
- `prep`（照会の一覧・近い構造・天井・M0。#369 の `n_near_an`・`leak_an` と 1,766 照会すべてで一致を assert）45.1 s、max RSS 1,429,667,840 B
- `kitfp`（kit の指紋が無い 363 構造を RDKit 2026.03.3 の `features.structure` で作る）363/363 成功
- `m1 --limit 20`（§4 の 20 照会の測り）0.311 s/照会、見込み 9.1 分 → `m1 --limit 0` 325.0 s、max RSS 1,740,931,072 B
- `m23`（起動の中で excluded_keys の assert: 選ぶ半分の正解の鍵 raw・canonical の 1,818 個がすべて `excluded_keys.txt` 5,598 個の中、欠け 0）148.2 s、max RSS 3,030,138,880 B（2.82 GiB）
- 使えるスペクトル（kit の peaks で 3 本以上）の無い照会 10 は、M2・M3 の一覧が空（届かないとして数えた）

## 指標の作りで決めたこと（文書の定義の範囲で、数える前に）
- M0 は ctx の 100 件から正解・別名を除いた順（埋め直しはできない。正解か別名が 100 件の中にあった照会は 38）。M1〜M3 は除いてから上位 100 を取る
- M1 は `Engine.analogs` と同じ照会の併合（極性ごと）・代表（構造・極性・ライブラリごとに n_clean 最大）・上位 400 本 → 構造の最大。窓だけを外し、点はずれなしのエントロピー類似度（`spectra.search` kind=0）
- M2 は照会のスペクトルごとの cos（Z·M）の平均、M3 は fp_head のロジットのスペクトル平均の sigmoid と Morgan 2,048 ビットの連続 Tanimoto。どちらも窓 ±200 Da で、照会と同じ極性の代表を持つ構造だけを並べる（C_win と同じ集合）
- 構造の指紋は kit の `cache_v80/fingerprints.npy`（`structures.parquet` の inchikey14 → scorer_key で引く）、無い 363 構造だけ `kitfp` の段で作った
