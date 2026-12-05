# #387 (b) 版 1 ＋ CH2 の段 3 ランカーの全行学習（2026-12-05 昼）

- 何: 版 1 の段 3（v4b LightGBM 4 本・160 列、seeds 0–3、500 rounds）を、CH2 つきの全 train の段 1 の行（run2/variant）で学び直した。事前登録 #387 issuecomment-7415162791 (b)、実装の独立レビュー PASS issuecomment-7424936199（head cd17aab）
- 起動前の記録: #387 issuecomment-7430200040（群 10,469・行 1,142,294・has_truth 7,491 の assert、`v1_ranker_full.py` sha256 `875ae70a…ff5c`、関門の値）
- 学習の commit: cd17aab。コマンドは `train.log` の起動前の記録と同じ（memguard_run.sh、MIN_FREE_PCT=15、`--threads 4`、`--n-ctx` 既定 92）
- 結果（`v1_ranker_full_report.json`・`train.log`）: exit 0、wall 123.39 s（`/usr/bin/time` real 124.25 s）、maximum resident set size 4,540,170,240 B、peak memory footprint 4,280,537,024 B、学習の行 821,749（has_truth 7,491 群）
- ランカー: `ranker_v4b.pkl` sha256 `61d5b8ff7939ab485afdd165aa494273f3e977a369a1abda41f1083ef73ee1c4`（14,304,689 B）、sidecar `ranker_v4b.json` sha256 `a01f45b5…b7af`（版 1 の sidecar と鍵・features が同じで train_rows・train_groups だけ違う）
- 私的 dataset: `taichiiiii/casmi26-v1ch2-ranker-local`（MANIFEST.json・ranker_v4b.json・ranker_v4b.pkl。ダウンロードし直した 3 ファイルの sha256 が手元と一致）。MANIFEST.json の sha256 `bc56a398531b77d9224d397f2af6133a5ca8452c79323846e6fc6fa945b84998`
- この模型は v3・CV に使わない（全行学習。事前登録 (b)）
- ノート: `python scripts/submit/make_ttp_ownfp_lgbm_ch2_kernel.py --ranker-ds taichiiiii/casmi26-v1ch2-ranker-local --ranker-sha256 61d5b8ff7939ab485afdd165aa494273f3e977a369a1abda41f1083ef73ee1c4` → `kernels/casmi26-ttp-ownfp-lgbm-ch2/`（送る大きさ 998,178 B、frozen sha256 `e4ec07ac…8971`）。`tests/test_ch2_t4rec.py::test_committed_ch2_kernel_matches_generator` で固定
