# TC 06（A′-fp16 のレシピ）のローカル MPS の速さとメモリ（#441）

- 目的: 自前の FPNet（A′ の次の版）をローカル MPS で学び直す道があるかを、実測の数で判断できるようにする（2026-12-08 夕 項目 1）。**この文書では何も決めない**。40,000 step の本番の学習は起動していない。push・提出・GPU はすべて 0
- 関連: #317（A′ = 版 1a。起動前の記録 [issuecomment-7510931042](https://github.com/taichiiiiiiii/molecule-id-from-mass-spectra/issues/317#issuecomment-7510931042)、独立レビュー 3 回目で PASS のあと 2026-12-08 17:28:06 JST に投稿。起動は 17:28:21）、`docs/research/fp-objective-mismatch.md` §4.4（134 行「同じスクリプト・同じ精度で 500 step の試走が先」）
- 記録の置き場所（リポジトリの外）: `~/.hermes/profiles/massspec/workspace/casmi_daily/pollers/tc06mps/`（`prep.py`・`launch.py`・`run_fp16.log` sha256 `cd2bded4…8874`・`result.json` sha256 `8b4efa36…951c`）

## (a) 公式文書（PyTorch 2.15。2026-12-08 に開いた）
- torch.amp（https://docs.pytorch.org/docs/2.15/amp.html）: fp16 の混合精度の学習は `torch.autocast` と `torch.amp.GradScaler` を組で使うのが通常。autocast は forward と損失だけを包み、backward は外で行う。GradScaler は損失に scale を掛けて fp16 の勾配の underflow を防ぎ、optimizer の step の前に unscale する（inf/NaN のときに step を飛ばして scale を下げる動きは、このページではなく GradScaler の説明・`fpnet06_fp16_edits.py` の docstring による）。`device_type` の例として挙がっているのは 'cuda'・'cpu'・'mtia'・'maia'・'xpu' と「and so on」で、MPS の op ごとの扱いの表は、このページでは見つけていない（ページ全文で "mps" を検索して 0 件）
- 手元の torch 2.15.0 のソース（`torch/amp/grad_scaler.py` 353 行）: `unscale_` は scale が `mps:0` にあるときだけ逆数を float64 を経ずに計算する分岐を持つ。つまり GradScaler は MPS を想定している。文書の明記ではなく、ソースからの確認
- MPS backend（https://docs.pytorch.org/docs/2.15/notes/mps.html）: `mps` は Metal（MPS Graph と MPS のカーネル）で GPU の学習を行う装置。tensor と module を `mps` に移すだけで動く。macOS 15.0 以上が必要
- MPS の環境変数（https://docs.pytorch.org/docs/2.15/mps_environment_variables.html）: `PYTORCH_MPS_HIGH_WATERMARK_RATIO` は割り当ての合計の上限（既定 1.7、1.0 = `recommendedMaxWorkingSetSize`、0.0 = 上限なし）。超えると OOM で落ちる。`PYTORCH_MPS_LOW_WATERMARK_RATIO` は柔らかい上限（既定 1.4〈unified〉）で、超えると GC や command buffer の早めの commit を行う。試走ではプロジェクトの決まりどおり 0.6 と 0.5 にした
- 小さな確かめ（学習ではない、`probe_mps_fp16.py`）: torch 2.15.0 の MPS で、fp16 の autocast・`scaled_dot_product_attention`・`GradScaler('mps')` の scale / unscale_ / step / update が 16×8 の Linear で通った（出力 `dtypes torch.float16 torch.float16`、`scaler ok scale 65536.0`）

## (b) 入力と写し
- TC 06 `data/s1local/tc/scripts/06_train_fpnet.py` sha256 `20ae6ca4…3057`。A′-fp16 の編集の list（`origin/feat/317-fpnet06-fp16:scripts/train/fpnet06_fp16_edits.py`、sha256 `32b9ff11…c2a5`）は `git show` で読んで exec した（写していない）。できた fp16 の写しの sha256 `a5fd363c…da43` は、Kaggle の A′-fp16 の report（`aprime_report.json` の tc_06_sha256・fp16_edits_sha256・fp16_copy_sha256）と 3 つとも一致した
- その上に MPS の編集を 5 つ当てた。各編集はちょうど 1 回当たることを assert している。内容は、`dev` を mps にする、学習の autocast を mps にする、GradScaler を mps にする、step 0 の始まりと 25 step ごとの時刻の print、500 step か step 0 から 720 s の早い方で抜ける 1 行。写し `fpnet06_mps.py` の sha256 は `cdfb42c3…ef52`、行数は 107 → 110。損失・lr の式・bs 256・40,000 step の lr の予定・EMA・seed・merge_p は変えていない。評価を走らせないため `--val_every 1000000` を渡した
- 上流の `cuda` の決め打ち（`grep -n "cuda" scripts/06_train_fpnet.py casmi/*.py`）:
  - `06_train_fpnet.py:25`（dev）・`:62`（学習の autocast）と、fp16 の写しの 33 行（GradScaler）: 編集で mps にした
  - `casmi/traindata.py:162`（window_mrr〈VAL〉の bf16 autocast 'cuda'）: 試走では呼ばれない。**本番の 40,000 step では 2,000 step ごとに呼ばれるので、MPS で通るか・時間はどれだけかは測っていない**
  - `casmi/fpnet.py:165–169・180・190・194・204`（推論用）・`casmi/xenc.py`: 06 からは呼ばれない
- 入力 9 本（生成器 `origin/feat/317-fpnet06-fp16:scripts/train/make_fpnet06_aprime_kernel.py` 45 行 SPEC_FILES 5 ＋ 46 行 POOL_FILES 4。12/02 の照合 `pollers/s1local/c317_1202_t179_inputs.md` 6〜14 行と、バイト数と sha256 がすべて一致）:
  - SPEC_FILES `spec_off.npy` — `クローン/data/casmi26-spec-cache/cache/spec_off.npy` — 20,317,000 B — `af2be108…8e6c` — 一致
  - SPEC_FILES `spec_mz.npy` — `クローン/data/casmi26-spec-cache/cache/spec_mz.npy` — 532,912,560 B — `482332fe…342b` — 一致
  - SPEC_FILES `spec_it.npy` — `クローン/data/casmi26-spec-cache/cache/spec_it.npy` — 532,912,560 B — `9e127f00…cc23` — 一致
  - SPEC_FILES `spec_meta.parquet` — `クローン/data/casmi26-spec-cache/cache/spec_meta.parquet` — 54,036,239 B — `4f968592…4376` — 一致
  - SPEC_FILES `split.parquet` — `元のフォルダ/data/ext/lineage_audit/split.parquet` — 9,641,941 B — `d05a2f9f…9656` — 一致
  - POOL_FILES `train_structs.parquet` — `元のフォルダ/data/ext/v4g/casmi26-v2-pool/train_structs.parquet` — 23,306,834 B — `f20aa1ca…3656` — 一致
  - POOL_FILES `pool_meta.parquet` — `元のフォルダ/data/ext/v4g/casmi26-v2-pool/pool_meta.parquet` — 36,692,358 B — `82b8c403…6bb0` — 一致
  - POOL_FILES `pool_fp.npy` — `元のフォルダ/data/ext/v4g/casmi26-v2-pool/pool_fp.npy` — 908,986,707 B — `f02d91ee…55e8` — 一致
  - POOL_FILES `fp_bits.npy` — `元のフォルダ/data/ext/v4g/casmi26-v2-pool/fp_bits.npy` — 41,032 B — `c3869e86…8677` — 一致
- A′-fp16 の kernel（11/29 19:04 push）が mount した版と同じかどうかは**未確認**。A′-fp16 の report は入力の sha256 を残しておらず、12/02 の照合の相手は 11/30 の k0 の push のときの README・MANIFEST の写しだった。Kaggle からの取得はしていない
- 学習の曲線の初めの行は Kaggle の A′-fp16 とほぼ同じだった（step 0 の bce は両方 0.6975、step 200 の bce は 0.5887 と 0.5887、ctr は 4.0510 と 4.0514）。ただし同じ乱数の列かは確かめていない

## (c) 試走の数（fp16 ＋ GradScaler。精度は A′-fp16 と同じ）
- 起動 2026-12-08 17:28:21、終了 2026-12-08 17:40:29。rc 0（正常終了）。memguard による kill も、起動器による打ち切りも無かった。fp16 は受け付けられたので、fp32 の走りは無い
- 関門（起動の直前に 1 回）: memory_pressure の空き 88%、3 GiB 以上の他の python は 0 → 開いていた
- データの読み込み（起動から step 0 の始まりまで）: 3.5 s（main の始まりからでは 2.8 s）
- 止まった点: 720 s の打ち切りで **373 step**（500 step には 127 届かなかった。計画の見込み「0.25 it/s 前後なら約 180 step」より速かった）
- **速さ（step 50 より後の 25 step の窓 12 個、計った step の数 300）: 中央値 0.5177 step/s、最速 0.5188、最遅 0.5172**
- 窓ごとの step/s: 50→75 0.5188、75→100 0.5173、100→125 0.5176、125→150 0.5178、150→175 0.5173、175→200 0.5177、200→225 0.5172、225→250 0.5180、250→275 0.5176、275→300 0.5179、300→325 0.5172、325→350 0.5184
- peak memory footprint（`/usr/bin/time -l`）: **20,079,103,600 B（18.7 GiB）**。maximum resident set size は 3,536,109,568 B。計画の見込み 10〜14 GB を上回った
- 試走中の 1 分ごとの記録（13 回。うち子の python が見えた 12 回の値）: memory_pressure の空きは 54〜56%（起動直後の 1 回目〈子が出る前〉は 88%）。子の footprint は 18.69〜18.70 GiB。swap は total = 5120.00M  used = 3713.06M  free = 1406.94M  (encrypted)（試走中に変わらなかった）。RSS 512 MiB 以上の他の python は pid 13393 0.99 GiBだけ（Hermes の本体）
- GradScaler: 飛ばした step は 0、scale は 65536 のまま（`FP16 final scale 65536.0 scale_min 65536.0 skipped 0`）。06 の「non-finite loss, skip」は 0 回
- 参考: Kaggle T4 の A′-fp16 は 1.441 it/s（report の it_per_s）。MPS はその 0.36 倍（T4 が 2.78 倍速い）

## (d) T_40k と足し算（読み方は起動前の記録で固定したもの）
- **T_40k = 40,000 / 0.5177 = 77,269 s = 21.46 h**（最速の窓なら 21.42 h、最遅なら 21.48 h）
- 残り = 提出の区切り 2026-12-11 12:00 JST − 2026-12-08 17:50 JST = **66.17 h**（起点は文書を書いた時刻として 17:50 に固定した。試走の終了 17:40:29 を起点にすると約 0.16 h 長く、結論は変わらない）
- (A) 提出用 1 本（全 train、v3 には使わない）= T_40k ＋ 組み直し・テスト・レビュー 3〜5 h（report_2026-12-08_eve.md 63 行）＋ commit run と待ち 4〜21 h 超（同 57 行）= **下限 28.5 h、上限 47.5 h**
- (B) v3 で測る fold-safe 1 本 ＋ 提出用 1 本（v3 の判定の所要は未測定なので除いた和）= 2 × T_40k ＋ 3〜5 h ＋ 4〜21 h = **下限 49.9 h、上限 68.9 h**
- 規則の当てはめ: (A) の上限 47.5 h ≤ 残り 66.17 h → **(A) は収まる → 幅を添えてオーナーに例外として伺う**。(B) は上限 68.9 h > 残り 66.17 h → **(B) は上限で収まらない → 「v3 で測らずに入れる」道（(A)）しか無い**
- 足し算に入っていないもの（事実として書く。規則は変えない）:
  - 本番の VAL（2,000 step ごとに 20 回。traindata.py 162 行の autocast 'cuda' を MPS で通す扱いも決まっていない）の MPS での時間は測っていない
  - 新しい FPNet で段 1 のバンクの行を作る道は、`fp-objective-mismatch.md` §4.4（135 行）の時点で「いま採用された道が無い」。「組み直し 3〜5 h」に段 1 が入るかは、report 63 行の根拠（#422 の実績）を見直していない
  - 速さは共用の Mac のこの時刻の混み具合（空き 54〜56%、他の重い python 0）での値で、ほかのジョブが重なれば遅くなりうる。本番は 21.5 h のあいだ約 19 GiB を占め、その間は他の重いジョブを置けない（重いジョブは同時に 1 本）
  - 「待ち 21 h 超」の上限は 21 h ちょうどとして足した

### 作り直した FPNet を v3 で測る案（記録。実行するかは決めていない）
- fold-safe の版: fold 0 と v3 の正解の構造を学習から除いて 06 を回す。それを v3 で、版 1a の A′ を使う対照と比べる。全 train で学習した版は v3 に使わない（A′ は v3 の正解を学習で見ている。v3_c1 193/200・v3_c2 197/200、README 183 行）
- C1 = v3_c1 の MRR の差の 95% 区間の下限 ≥ −0.02（`analog-search-metric.md` §3.4、101 行）。C2 = v3_c2 の上位 25 の到達。候補源は替えないので、差は 0 のままのはずで、それを確かめるだけ
- 報告は、答えの出所 × 参照の有無のすべての組み合わせで行う: c1（プールにあり・他の参照あり）、c2（プールにあり・参照なし = enveda_v1 型）、c3（プールに無し・参照なし）、v3_c1、v3_c2。「プールに無いが参照あり」は、ライブラリの構造がプールに入る作りなので組として無い（確かめていない。`neutral-loss-match.md` §5 と同じ扱い）
- 検出できる大きさかの見込み（L62）: v3_c1 の 200 分子で、版 1・A′ の判定の区間の幅は約 0.016（README 182 行、Δ −0.00784 [−0.01675, −0.00051]）。半幅は約 0.008。C1 は「下限 ≥ −0.02」という害の点検なので、−0.02 に近い損は見える。改善の側は、差がおよそ +0.008 より小さいと 0 と区別できない見込みで、FPNet の作り直しで期待する大きさ（未測定）がそれを超えるかは分からない。小さな改善を見るなら照会 fold CV（c1 2,251・c2 4,691 照会。版 1 の区間の幅は約 0.004、README 179〜180 行）の方が向いている
- 道の分け方: (A)（v3 で測らない提出用 1 本）を取るかはオーナーが判断する。v3 での判定は、(B) が収まるとき（今回の数では上限 68.9 h > 残り 66.17 h で収まらない）か、凍結の後の研究としてだけ行う
