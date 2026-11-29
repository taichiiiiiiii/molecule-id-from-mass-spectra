# TTP baseline のニューラルスコアラーを自前のものに替える経路（#314）

対象: TTP baseline `taichiiiii/casmi26-ttp-baseline` v1（#312。kozykappa/casmi26-from-0-501-to-0-511-npx-e180x-vt とバイト一致、
notebook sha256 `1ce6058f…`、`kernels/casmi26-ttp-baseline/notebook.ipynb` にコミット）。
差し替えるもの: kernel_sources `popwenman/casmi26-scorer-train-v80` の `final_model.pt`（ノートの中では `OURS_BUNDLE`）。
差し替え先: #314 で自前で学習した sanpier kit のスコアラー（同じ構成・同じ設定）。

読んだ場所の書き方: 「cell N L」はノートのセル N のソースの L 行目。セル 4 の `MODULES[...]` に埋め込まれたモジュール、
セル 6 の `_post`、セル 23 の `_VT_FILES` は、それぞれ取り出したファイルの行番号で書く。取り出しは `ast.literal_eval`
（`_VT_FILES` は base64 を復号）で行った。凍結パイプライン（セル 4 の `FROZEN_B64`）の復号後の sha256 は `d1e757c2…`
で、`FROZEN_SHA256` と一致した。作者の最新版（11/29 10:09 JST に pull したもの）も同じ sha256 だった。

## 1. 結論（日報 Q3 の未読 2 点）

- **ranker_0.pkl はニューラルスコアラーの点を入力にしない（確かめた）。**
  - セル 23（VT）37 行とセル 20（UNIQ）293 行は、`ranker_0.pkl` を `find(...)` / `_vt_find(...)` で探す。ただし、
    使うのはそのディレクトリ（`.parent` / `dirname`）だけ。
    - `vt_runner.py` 15 行で `V3MOD` として受け取り、90 行で `fpnet_*.pt` を 2 本読む。VT の中で V3MOD を使うのはここだけ
    - UNIQ の埋め込みランナーも、そのディレクトリの `fpnet_*.pt` を読むだけ
    - pkl を開くコード（`pickle`・`joblib`・`lightgbm`）は、vt_runner・vt_core・UNIQ のどこにも無い
  - pkl そのものも開いて確かめた
    - ファイル: `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` の `casmi26-v3-models/ranker_0.pkl`
      （14,162,986 B、sha256 `b7d5e5bf…`）
    - pickletools で GLOBAL 命令が 0 個（dict・list・str だけで、読み込んでもコードは走らない）ことを確かめてから読んだ
    - 中身は `{features, params, rounds, boosters}`。boosters は LightGBM のモデル文字列 4 本
    - `lgb.Booster(model_str=...).feature_name()` は 88 列で、`features` と同じ並び
      - 列は lib_*、ap_*、fz_*、fp_*、el_*、fr_*、sf_*、formula、gen_*、xs_* など
      - ニューラルスコアラー（neural_*）の列は 0 個
  - 凍結パイプラインでも、pkl は場所の目印にしか使わない（レビュー 1 回目の指摘で直した。最初は「凍結パイプラインが開く」と書いていた）
    - 内側ノートのセル 26 68 行は `V3MOD = os.path.dirname(find('…/ranker_0.pkl'))` で、ディレクトリを取るだけ
    - V3MOD を使うのはセル 34 11 行だけで、PubChem チャネルの `pc_runner.py` に渡す。pc_runner はそこから `fpnet_*.pt` を読む
    - 外側のノートにも内側のノートにも、ranker_0.pkl を開くコードは無い
      （内側セル 37 24 行の `pickle.load` は別のファイルで、V4MOD の v4b ランカー）
  - 凍結パイプラインには `final_model.pt`・`scorer-train`・`neural` の文字列が 1 つも無い（復号した内側ノートを grep した）
    - 1 回目は cell 7 42 行の `run_public_pipeline()` の中で、`runner.py` が別プロセスで実行する
      （`MODULES['runner.py']` 13–17 行）。neural の点はその後で作る（cell 7 60 行）
    - cell 17（P5 tail）は、neural の点ができた後に、同じ凍結のセル 2–38（28・32・34 を除く。SKIP = (28, 32, 34)）と 39 を実行し直す
      - なので時間の順番だけでは言えない。言えるのは上の grep からで、凍結のコードが neural の点を読まないことによる
      - Engine 1 の学習済みランカー（v4b）も、neural の点を読まない
- **build_consensus の重みは固定の定数（確かめた）。**
  - cell 5 166–190 行の `build_consensus()` は `consensus.build_variants` を呼ぶ
    - 重みは `consensus.py` 25–31 行の `PRESETS`（V0〜V4 の w_top・w_mid・rescue の数字）
    - 提出に使う `CUSTOM` は cell 0 9 行の `dict(w_top=0.25, w_mid=0.75, rescue=0)`、`RRF_OFFSET = 3.0`（cell 0 11 行）
  - 並べ方は `consensus.py` 38–48 行の `leader_safe_order`
    - 1/(k+b) + w/(k+n) の固定重みの RRF。b は baseline の順位、n はニューラルの点の順位
    - 学習した部品は無い
  - 174–178 行の検査（V1 が公開 0.466 の `submission.apply(weight=0.25)` と行ごとに同じ）も、同じ evidence を読む
    固定の式どうしの比較。点が変わっても、この検査は成り立つ

## 2. 依存の図（OURS_BUNDLE → 3 か所 → 下流）

```
popwenman/casmi26-scorer-train-v80 final_model.pt
  └─ cell 7 14–22, 40: _swap_to_ours → OURS_BUNDLE (/kaggle/working/ours_bundle: kit の model.py/features.py/config.json + final_model.pt + config_used.json)
       ├─ (a) cell 7 62–77: score_final_lists(BUNDLE=OURS) → neural_ours.parquet
       │        neural_score = 0.5·z(公開 kit 16 epoch) + 0.5·z(OURS)、cos/fp/std は単純平均 [固定の重み]
       │        → neural_candidate_features.parquet
       │            ├─ build_consensus: CUSTOM 0.25/0.75 の RRF [固定] → variants/submission_V2.csv, _CUSTOM.csv
       │            ├─ cell 8 physical（cell 6 _post 103–166）: 閾値は neural_sd の単位 (.08, .22) と、neural_cos +.003・neural_fp −.012 の絶対値 [固定・学習なし]
       │            ├─ cell 11 v8 mass（16 行）: molecule_id・smiles だけを読む（点は読まない）
       │            └─ cell 12 Variant M（179–190, 67）: ニューラルの順位 nr を 1/(3+br) + 0.75/(3+nr) + POP_W·… に入れる [固定]
       ├─ (b) cell 7 81: score_outside_candidates(BUNDLE=OURS)（cell 5 130–151）→ outsider_neural_features.parquet
       │        ├─ consensus: rescue > 0 のときだけ使う。CUSTOM は rescue 0 なので使わない
       │        ├─ cell 8 physical: allow_tail（_post 82, 152, 187–188）[固定]
       │        └─ cell 12: OUTSIDER_FILL（139–147）で空いた枠を点の順に埋める [固定]
       └─ (c) cell 23 8: VT_CFG['NEURAL'] = [scorer-v2-model ×0.125, x1full ×0.375, OURS_BUNDLE/final_model.pt ×0.15]
                vt_runner 182–211 → vt_core.neural_rerank 248–264: s + Σ w·z(score)、上位 NEURAL_K=80 の中だけ並べ替える [固定の重み]
                config は config_used.json を優先して読む（vt_runner 188）

学習済みの部品で、上の出力（ニューラルの点・その順位）を入力にするもの: 無い
  - provenance（combiner_all.pkl、cell 9–10）: cell 0 22 行が PROVENANCE = False、cell 10 8 行で止まる
  - rr8（学習済みの異性体リランカー、cell 13）: cell 0 39–42 行が V8 = 'MASS' なので RR8 = False、cell 13 69 行で止まる
  - FR 3–25（fr_model.pt、cell 18）: 入力はスペクトルと候補の断片の特徴。リストへの混ぜ方は key = −rank + W·z の固定の式（15 行）
  - APRIOR（cell 19 57–102）・NPX（cell 21 64–89）: ノートの中で LightGBM を学習する。入力は候補の構造の特徴だけで、
    ラベルも train の構造表から作る。ニューラルの点は入らない
  - ranker_0.pkl: §1 のとおり、どこでも開かれない（場所の目印だけ）
  - cell 14（N-1c）・15（ExtLib）・17（P5 tail）・20（UNIQ）・22（E180X）は、neural で並べ替わった submission.csv の順番を読む
    - 使うのは、固定の式（例: N-1c は −log rank + λ·z）か、neural ではない入力の学習済みモデル（FPNet、v4b ランカー）
    - VT・UNIQ の fpnet_*.pt も入力はスペクトルだけ
```

- 補足（handle の大文字・小文字）: `model_sources` の `PyTorch` の書き方を push の API が受け付けるかは、Model がまだ無いので確かめていない。上げた後に `kaggle models instances versions files` と commit run の `OWN_SCORER ok` の行で確かめ、必要なら小文字にする（mount のパスとの照合は小文字にしてから行うので、どちらの書き方でも当たる）
- 補足: #314 の Issue 本文では、combiner_all.pkl と rr8 を下流の交絡に挙げていた。
  - この設定（PROVENANCE=False、V8='MASS'）では、どちらも動かない
  - なので、その交絡は無い。この訂正は #314 に書く
- 残る結合（学習したものではないが、分布に依存するもの）
  - (i) physical（cell 6 `_post` 119、166 行）の `neural_cos +.003`・`neural_fp −.012` は、絶対値の閾値。
    自前のモデルの cos・fp の目盛りが v80 と違えば、動く分子の数が変わる
  - (ii) z 化した混ぜ方（(a)・(c)）では、鋭さの違いがそのまま重みの違いになる
  - (iii) (b) の外の候補の点は OURS だけの生の値（cell 7 78・81 行。0.5/0.5 の z の混ぜ方を通らない）
    - cell 6 `_post` 165 行は、外の候補の生の neural_score を、リストの候補の混ぜた neural_score ＋ .22·neural_sd と比べる
      （目盛りの違うものどうし）
    - 166 行も、OURS だけの cos・fp を、平均した cos・fp と比べる
    - cell 12 の OUTSIDER_FILL も、OURS の生の点で並べる
    - つまり (b) は 100 % 自前のモデルで、生の目盛りが変われば、入る外の候補の数が変わる
    - 診断のときは `spectral_parallax_report.json` の tail の変更数を見る
  - どれも固定の式の上で起きることで、学び直す部品は無い。読み方の交絡として §5 に書く

## 3. 決定: 単独の差し替え（full 1 本を OURS_BUNDLE の位置に）

- 下流に、ニューラルの点を入力にする学習済みの部品は無い（§2）
  - なので、組で学び直す必要は無い
  - 計画（L1・L12）の分岐のうち「単独の差し替え」を選ぶ
- 入れるもの: 自前の **full**（`run_all.sh` の最後の単位）。kit の既定どおり、内部検証の 10 % で best epoch を決め、
  全分子で refit したもの。fold の 5 本の平均は使わない。理由は次のとおり（点では選んでいない。まだ点は無い）
  1. v80 は全分子で学習した 1 本。同じ意味のものは full（#314 の 11/28 のレビュー「必須 2」で、主な比較を full にすると決めてある）
  2. 5 本の平均を入れると、z 化の前に点がなめらかになり、鋭さが変わる。それが (a)(c) の固定の重みの意味を変える（交絡が 1 つ増える）
  3. 5 本の平均は (a)(b)(c) の 3 か所それぞれで推論を 5 回にする。そのためには `neural_scores.py` と VT のコードを変える必要があり、
     「1 か所の置き換え」にならない。時間も TIME_GUARD（7.5 h）に近づく
  - fold のモデルの使い道は OOF（fold の外の予測）と、v3 の測り方（§5）
- 混ぜ方は TTP のまま、変えない
  - (a) の 0.5/0.5
  - (c) の 0.15
  - 公開 kit（16 epoch）の側、scorer-v2-model・x1full も変えない
- 置き場所: private Kaggle Model `taichiiiii/casmi26-own-scorer`、framework PyTorch、variation `full`、version 1
  - 約 12 MB なので dataset にも入る。ただし private dataset の枠に余裕がないので、Model にする（#314 の計画どおり）

## 4. 生成器 `scripts/submit/make_ttp_ownscorer_kernel.py`

- 土台: `kernels/casmi26-ttp-baseline/notebook.ipynb`。sha256 `1ce6058f…` を assert する
- 置き換えは 1 か所
  - cell 7 20 行 `_own = [h for h in _hits if 'scorer-train-v80' in str(h)] …` を 6 行の塊に替える。中身は次のとおり
    - `'casmi26-own-scorer/pytorch/full/' in str(h).lower()` で選ぶ
    - ちょうど 1 本であることを assert する
    - final_model.pt の sha256 が固定の値であることを assert する
    - `OWN_SCORER ok <path> <sha>` を print する
  - 置き換えはノートの JSON の生の文字列の上で行う。当たるのが 1 回だけであることを assert する
- 止める理由: 元のコードは、v80 が見つからないとき例外を出さない
  - ほかに付いている bundle があれば、そちらに黙って落ちる（cell 7 21–22 行）。無ければ、`OURS_BUNDLE` = 公開 kit の bundle に戻る（23–25 行）
    - いまの dataset_sources では公開 kit になる（テストの偽の木でも同じ）
  - 公開 kit に戻ると、(a) は z(公開) を 2 回足すことになり、「差し替えたつもりで公開のまま」の提出になる
  - `_swap_to_ours` は commit run でも必ず呼ばれる（cell 7 40 行）。なので、置き場所や sha が違えば commit run のうちに止まる。
    採点の rerun の枠は使わない
- 変わらないこと
  - (a)(b)(c) はどれも `OURS_BUNDLE` を通る。なので、ほかのセルは 1 バイトも変えない
  - VT は `config_used.json` を読む。自前の `config_used.json` と kit の `config.json` の違いは 6 つのキーだけで、
    どれも構造に関わらない（epochs、holdout_hours、refit_hours、output、train_path、work）
  - fold 0 の出力で確かめたこと
    - `model.py`・`features.py`・`config.json` の sha256 は、ノートの `MODEL_PINS` と一致した
    - `final_model.pt` は `{'state_dict', 'epoch': 51, 'stage': 'full_refit'}` で、kit の読み込み（`neural_scores.py` 14–15 行）と同じ形
- metadata の変更は 4 つのキーだけ
  - `id`・`title` を `taichiiiii/casmi26-ttp-ownscorer-full` にする
  - `kernel_sources` から v80 を外す
  - `model_sources` を `["taichiiiii/casmi26-own-scorer/PyTorch/full/1"]` にする
  - docker・machine_shape・dataset_sources は変えない
- テスト（`tests/test_ttp_ownscorer_kernel.py`）
  - 生のバイトの差が、置き換えた 1 行と新しい塊の中にだけあること
  - セル 7 以外のセルとノートの metadata が同じであること
  - 全コードセルが `compile()` を通ること
  - push で送る大きさが 1,000,000 B 未満であること（sha を埋めた今の出力は 978,370 B、土台は 977,970 B）
  - `_swap_to_ours` を偽の `/kaggle/input` の上で動かす
    - 自前があれば選ばれる
    - 自前が無ければ AssertionError（元のセルなら公開 kit に戻る、ということも同じ木で確かめる）
    - sha が `PENDING` や違う値なら AssertionError
- 今の出力は自前 full の sha256 `f89dce3e…`（Model から落として一致を確かめた値、11/30、#314）を埋め込んでいる（生成器の `SCORER_SHA256`）

### 上げる手順（#314 の ALL_DONE の後。この回では行わない）

1. `scorer_train/models/foldfull/training_result.json`（学習ループの TAG が `fold$F` なので full の出力はこの名前） で、次の 3 つを確かめる
   - `wall_seconds` がある
   - `time_budget_exhausted=false`（holdout・refit とも）
   - best_epoch を記録する
2. 上げるもの: `final_model.pt`・`config_used.json`・`training_result.json` を scratch の外の 1 つのディレクトリに写し、sha256 を記録する
3. Model を作る: `kaggle models init -p <dir>` で雛形を作り、次の値を入れて `kaggle models create -p <dir>` を実行する
   - slug: `casmi26-own-scorer`
   - private
   - ライセンス: kit の Apache-2.0 に合わせる
4. instance を作る: `kaggle models instances init -p <dir>` で雛形を作り、次の値を入れて
   `kaggle models instances create -p <dir>` を実行する
   - variation: `full`
   - framework: PyTorch
5. 確かめる
   - `kaggle models instances versions files taichiiiii/casmi26-own-scorer/PyTorch/full/1` で、名前と大きさを見る
   - `kaggle models instances versions download taichiiiii/casmi26-own-scorer/pytorch/full/1 -p <tmp>` で落とし、
     展開して sha256 が 2. の値と一致するかを見る（framework は小文字）
6. `python scripts/submit/make_ttp_ownscorer_kernel.py --scorer-sha256 <2. の値>` で作り直す
   - `--check` とテストを通す
   - push の前に `kaggle quota` と、自分の GPU カーネルすべての状態を Issue に記録する
   - commit run のログに `OWN_SCORER ok` が 1 行、`OURS BUNDLE READY … from /kaggle/input/models/…/full/1` が出ることを確かめる
   - VT の smoke（12 分子）の `[vt] scorers` の 3 本目が `/kaggle/working/ours_bundle/final_model.pt` であることを確かめる
   - commit run は `COMMIT_MODE='fast'` なので (a)(b) は走らない。(a)(b) が動くのは採点の rerun だけ
     （`OWN_SCORER ok` は commit でも出る。L9・L13 の確認はここまで）

## 5. 事前登録（結果の前に固定。#314 にも同じものを書く）

- 変えるもの: TTP baseline の OURS_BUNDLE（v80）を、自前の full に替える。これだけ（§3・§4）
- 比べる相手: 同じ系統の親。つまり #312 の TTP baseline の Public の点（ref 59069840、11/29 12:30 JST でまだ PENDING）
  - 前提: #312 の点が再現の帯（0.501〜0.521）に入ってから、この提出を出す
  - 帯の外なら、#312 の原因分析が先。この提出は出さない
- 帯（オーナー 11/22 の決まり。#314 の本文の ±0.035 の読み方は、この登録で置き換える。どちらも結果の前に書いたもの）
  - Δ = 自前版 − baseline
  - Δ < −0.08: 「壊れている」。配線（OWN_SCORER の行、VT の scorers、`neural_ours.parquet` の分布）から原因を探す
  - −0.08 ≤ Δ ≤ +0.08: 決めない（部品を入れる・外すの判断をしない）。「end-to-end で動き、時間内に終わり、ひどく壊れてはいない」とだけ読む
  - Δ > +0.08: 記録する。それだけでは採用しない
  - どの帯でも、重み（0.5/0.5、0.15）・epoch・設定を選び直さない。もう一度出すこともしない（ハイパラの禁止）
- 読み方の交絡（§2 の (i)(ii)(iii)）: 下流に学習した部品は無い。ただし、physical の絶対値の閾値、z の混ぜ方の鋭さ、(b) の生の目盛りは残る
  - 診断 1 回では「重みが弱い」と「目盛りの違い」を分けられない
- v3 で測る場合の条件（この提出の採否には使わない）
  - fold 0 のモデル（`models/fold0/final_model.pt`）だけを使う
  - v3_c1・v3_c2 の正解 200 + 200 は、`structures.parquet` の fold_identity を scorer_key（無ければ inchikey14）で
    引くと、すべて fold 0 だった（11/29 に数えた）。fold 0 のモデルの学習・内部検証・refit からは、fold 0 が外れている
    （`train_fold.py` 102–107 行、`fold_audit.json`）
  - full と fold 1〜4 は v3 に使わない（v3 の正解を学習している）
  - いまの v3 のローカルパイプライン（`scripts/local_eval/run.py`）には、このスコアラーの段が無い
    - 測るには段を足す PR が別に要る（この回では作らない）
    - 版 1a・版 2 の部品は v3 の正解を含むので、v3 では採否を決めない（共通の決まり）
- 本番と同じ意味の行か（L13）
  - スコアラーの入力は 2 つだけ: 照会スペクトル（ピーク、前駆体・adduct・mode・CE のメタ）と、候補の Morgan 2048 bit
    - kit の `train.py` 37–58 行（Data・batch）
    - `features.py` の `peaks`・`metadata`・`structure`
    - 推論の `neural_scores.py` 35–47 行
  - ライブラリの参照スペクトルや参照の有無の列は入らない。なので「学習で正解の参照を隠しているか」は、このモデルには当てはまらない
    （隠す対象の入力が無い）
  - 学習と本番で意味が違いうる点は 1 つ。full は train の全構造を正例として覚えている
    - 隠しテストの class 1 の答え（train に別の機器のスペクトルがある構造）は、full では「見た構造」になる
    - v80 も全データの 1 本なので、この点で v80 と自前の full の意味は同じ
    - fold のモデルは fold の構造を見ていないので、class 2・3 型（見ていない構造）の意味になる
  - L9（提出前に同じ条件か）
    - 自前の full は v80 と同じ kit の構成・設定・データ（train.parquet だけ）で学習している
    - 違いは 3 つ: MPS の fp32、seed、時間の上限を 48 h にしたこと（上限が効かないようにするため）
    - 推論のコードは同じ（§4）

## 出典
- ノート: https://www.kaggle.com/code/kozykappa/casmi26-from-0-501-to-0-511-npx-e180x-vt
  （作者 kozykappa、Kaggle の公開ノート。11/29 10:09 JST に pull したものは sha256 `1ce6058f…` で、#312 で push したコピーと同じ）
- 学習の元: https://www.kaggle.com/code/popwenman/casmi26-scorer-train-v80（sanpier/casmi-spectrum-model-v1、Apache-2.0）
- ranker_0.pkl: https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets（CC-BY-NC-SA-4.0）
- 自前の学習: #314（`scripts/scorer_own/train_fold.py`・`run_all.sh`、ブランチ `scorer-own-5fold` 8751706）
