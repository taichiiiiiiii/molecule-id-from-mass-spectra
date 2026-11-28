# FPNet 版 2 の事前登録（Issue #315、#317 版 1a を対照に 1 回）

計画 2026-11-29 朝 項目 5。PR #316 §5 の案を、#315 の独立レビュー（2026-11-28T16:49Z、FAIL）の「直すこと 1〜5」と #317 の決定（版 1 = A′、版 2 は版 1 を対照に 1 回）に合わせて作り直した。**この文書は学習・push・提出をしない。** 版 2 の学習カーネルは push の手前で止め、親（次の ②）のレビューに回す（L14）。

数え上げと検出力の数値は、この PR のスクリプトの実行で出したもの:
- `scripts/research/fpnet_v2_counts.py` → `outputs/local_eval/fpnet_v2_counts.json`（写し `docs/research/fpnet-v2-counts.json`、sha256 `0e18fb1a…`。実行 約 7 s、ピーク RSS 0.88 GB）
- `scripts/research/fpnet_v2_power.py` → `outputs/local_eval/fpnet_v2_power.json`（写し `docs/research/fpnet-v2-power.json`、sha256 `dffe8a34…`。6.3 s、ピーク RSS 0.13 GB）
- 判定に使う集合の固定: `docs/research/fpnet-v2-required-sets.json`（項目 8 の道具が読む）

## 指摘 1〜5 の対応表

| 指摘（#315 16:49Z） | 直したこと | 節 |
|---|---|---|
| 1. 評価は照会構造の fold で分けたランカー CV（fold の外の MRR、rk_f* の割り方に固定） | fold = identity-disjoint folds の `fold_identity`（rk_f* と同じ割り方）。5,350 照会構造すべてに付く（欠け 0）。fold の外の MRR@25 を型 4・組 3 ごとに出す。道具は項目 8（t_bcdb20f1）が作る | (b)・(g) |
| 2. 対照は版 1（TC 06 の再現、A と同じ外し方） | 対照 = **版 1a**（A′ をバンクと推論の両方に使う組）。版 2 との差は FPNet の学習の 2 点だけ | (a)・(c) |
| 3. NP を半分にする前に、外したあとに残る COCONUT の構造の数を数える。1/2 は自分で決めた値と書く | 学習に残る COCONUT の構造 25,364（組 35,779・スペクトル 693,045）。v3・dev の正解・見える test を除くと 23,477。1/2 は自分で決めた値（点で選ばない）と明記 | (a)・(d) |
| 4. 相対特徴は v4b にある（fzD_*・fzABD_*）→ 作り直して置き換えると書く | 新しい列は足さない。**ただし前提を 1 つ訂正**: `fzD_*` は DreamsFP（fe_D）の値で FPNet の値ではない（`fe_v4/fams/model_views.py`）。FPNet の点のクエリ内相対特徴は、エンジンのバンクから作る基本 94 列の `fz_rank`・`fz_z`・`fz_gap` ほか。版 2 ではバンクを版 2 の FPNet に替え、これらを版 2 の値で作り直して置き換える。model views（A・B・D）は版 1a と同じく作者のまま | (e) |
| 5. focal の根拠の書き方、NP の差の結論 | focal の +4.3 pt は「BCE だけ」対「focal だけ」の比較で、順位の損失が主のいまの FPNet で補助の項を替えた効果の根拠にはならない、と書き直した。NP の AUC −0.039 は np_v2 という集合の差と分けられない（NP 199 分子は全部 np_v2）ので「伸びしろは NP 側にある」とは言えない、と直した | (f) |

## (a) 土台と、版 1 との差（2 点だけ）

土台 = TC `scripts/06_train_fpnet.py`（`ahmedberatozer/casmi26-training-code`）を既定のまま。版 1（A′）と同じ:
- `--holdout np,nplib,syn,plusk,twin`（TC の split、学習スペクトル 2,409,534、`count_block` で再計算して一致）、`--steps 40000`、bs 256、lr 3e-4、wd 0.05、betas (0.9, 0.98)、warmup 2,000 → cosine で 2%、clip 1.0、bf16 autocast、d 512・8 層・8 head、K 63、順位の損失の点 (f·z − 平均)/√10226、merge_p 0.5、EMA 0.999、seed 7、val_every 2,000、保存 = np の検証（0.5 np + 0.5 np-merged）が最良の EMA 重み
- 損失 = BCE ＋ 1.0 × 候補の交差エントロピー ＋ 0.1 × 元素の MSE

版 2 で変える 2 点（ほかは 1 文字も変えない）:
1. **NP を半分にする抽出**。TC の `Data.sample_ids(B)` は「半分をスペクトルから一様、半分を（構造, 極性）の組から一様」。版 2 は `ids = concat(元の sample_ids(B − B//2), NP の組から一様に B//2 組を選び各組から 1 本)`。NP の組 = 学習に残る構造（fold == train）のうち、正準の鍵が v2-pool `pool_meta` の src ∈ {2,3}（COCONUT）にある構造の（構造, 極性）の組 35,779 個。
   - 割合 1/2 は**自分で決めた値**（TC の抽出が半分ずつの形なので、それに揃えた）。点を見て選んだ値ではなく、結果を見て変えない
   - NP の判定に pool_meta を使う理由: TC の pool の作り方そのもので、Kaggle では `casmi26-v2-pool` にあり COCONUT の CSV（700 MB）を上げなくて済む。COCONUT の CSV との突き合わせは (d)
   - いまの抽出での NP の割合: スペクトル単位 28.8%、組単位 9.8% → バッチの約 19.3%。版 2 は約 59.6%（= 0.5 × 100% + 0.5 × 19.3%）。40,000 step で NP の組 1 つあたり平均約 171 回引かれる（= 40,000 × (128 + 128 × 0.193) / 35,779。いまは約 55 回 = 40,000 × 256 × 0.193 / 35,779、約 3 倍）
   - 実装は TC のファイルを書き換えず、ラッパーで `Data` を継承して `sample_ids` だけを上書きする（スキルの決まり）
2. **BCE の項を focal loss（γ = 2）に置き換える**。`lb = mean((1 − p_t)^γ · BCE(z, y))`、p_t = y·σ(z) + (1 − y)·(1 − σ(z))、平均の取り方は BCE と同じ（バッチ × 10,226 ビット）。γ = 2 は Lin ら 2017（Focal Loss for Dense Object Detection, ICCV、arXiv:1708.02002）の既定。α（クラスの重み）は使わない（Lin らの最良は α 0.25 との組だが、α は定数の重みなので入れない。入れると変える点が 3 つになる）。順位の項と元素の項はそのまま。focal は損失の大きさを小さくするので、BCE の項と順位の項の釣り合いも変わる。これは focal に含まれる性質として受け入れ、係数で合わせ直さない（合わせ直すと調整になる）

EMA 0.999 は TC 06 にあり版 1 と共通（PR #316 §5 の「変更点 3」は差ではないので消した）。

両方に共通で、判定の読み方に効く性質（結果の前に書いておく）:
- TC 06 は保存する重みを **np の検証**（fold np の構造）で選ぶ。fold np はランカーの照会の型の 1 つなので、CV の np 型の値は両方とも少し楽観になる。版 1a・版 2 で同じ規則なので差の比べには入るが、np 型の水準は割り引いて読む
- FPNet は各 1 本（seed 7）。CV の区間は照会の揺れだけで、学習の 1 回ごとの揺れは入らない。採用は「この版 2 の 1 本が、この版 1a の 1 本より良い」という意味で、seed をまたいだ効果の証明ではない

## (b) 評価: 照会構造の fold で分けたランカー CV

- 照会: TC `fe_v4/simulate_v1ctx.py` の既定（folds np, nplib, syn, plusk、regimes c1, c2, c3、seed 21、qlibs 2）。版 1a と版 2 で同じ照会（引き方は構造ごとの RNG でバンクに依らない、#317 §3）
- fold: `casmi26-identity-disjoint-validation-folds/structures.parquet` の `fold_identity`（0〜4、identity_group 単位。rk_f* と同じ割り方）。inchikey14 で結ぶと 5,350 構造すべてに付き、同じ正準の鍵が 2 つの fold にまたがる例は 0（数え直しのコマンドは Issue のログ）。structures.parquet は同じ inchikey14 が 2 行以上ある（別名の行、1,756 行）が、どの inchikey14 も fold は 1 つなので inchikey14 ごとに 1 行にしてから結ぶ。fold ごとの構造数は np 45〜55、nplib 583〜620、syn 293〜314、plusk 107〜132
- 各 fold k について、fold k 以外の照会で v4b の設定のまま LightGBM 4 本（lambdarank、label_gain [0,1]、truncation 30、500 本、lr 0.03、seed 0〜3、v4b の json から読む）を学び、fold k の照会を採点する。正解が候補に無い照会は rr = 0 として数える
- 出す値: 型 4・組 3 ごとの fold の外の MRR@25 と件数、(版 2 − 版 1a) の差と 95% 区間（照会構造 sid を単位にした対応のある bootstrap、2,000 回、seed 0、百分位）
- 道具: 項目 8（t_bcdb20f1）の `scripts/train/ranker_query_fold_cv.py`（まだ無い）。この文書の集合の定義は `docs/research/fpnet-v2-required-sets.json` に置き、道具はそれを読む
- v3 では採否を決めない: 版 1a・版 2 の部品（FPNet）は照会 fold 以外の train 全体で学習し、v3 の正解（595 鍵のうち学習に残る構造に当たるもの）を含むため

## (c) 対照 = 版 1a

- 版 1a = A′（TC 06 既定、上の (a) の土台そのもの）をエンジンのバンク（段 1）と推論の両方に使い、段 1〜3 を作り直した v4b LightGBM 4 本（#317、16:49Z の決定）
- 版 2 = 版 2 の FPNet を同じ位置（段 1 のバンクと推論）に使い、段 1〜3 を同じ手順で作り直したもの
- model views（fe_A・fe_B・fe_D）は両方とも作者のまま。違いは FPNet の学習の 2 点（と、それにより作り直される下流の値）だけ
- 版 1a の rows・CV が無いと版 2 は判定できない（版 1a が先）

## (d) COCONUT の構造の数（指摘 3）

`scripts/research/fpnet_v2_counts.py`（2026-11-29 07:4x JST に実行）。COCONUT の判定を 2 通り並べた: pool の定義（正準の鍵が pool_meta の src ∈ {2,3}、462,261 鍵）と、元データ `outputs/engine2_fp_retrain/work/ext/coconut_csv-09-2026.csv`（699,943,510 B、738,827 行、standard_inchi_key 先頭 14 文字で 479,721 鍵。生の鍵と正準の鍵の両方で突き合わせ）。

学習に残る構造（TC split の fold == train、270,304 構造・2,409,534 スペクトル・364,451 組）のうち:

| 段階 | pool の定義（構造 / 組 / スペクトル） | CSV の定義 | どちらか |
|---|---|---|---|
| 学習に残る ∩ COCONUT | 25,364 / 35,779 / 693,045 | 24,615 / 34,566 / 693,089 | 25,836 / 36,334 / 702,817 |
| − v3 の正解（v3_c1・v3_c2・v3_c2n、595 鍵） | 25,175 / 35,513 / 688,523 | 24,436 / 34,315 / 688,620 | 25,647 / 36,068 / 698,295 |
| − dev の正解（ラベル付きホールドアウト 71 集合の truth.csv、6,818 鍵） | 23,477 / 33,045 / 634,890 | 22,841 / 32,000 / 635,890 | 23,946 / 33,595 / 644,577 |
| − 見える test の正解（400 鍵） | 23,477 / 33,045 / 634,890 | 22,841 / 32,000 / 635,890 | 23,946 / 33,595 / 644,577 |

- 2 つの定義の重なり（学習に残る構造）: 両方 24,143、pool だけ 1,221、CSV だけ 472
- 見える test の正解は `sub_test/truth.csv` が鍵の空のダミー（`CCO`）なので、train との完全一致の表 `outputs/test_library_match.parquet`（400 行、best_cos ≥ 0.9999…）の best_key を使った。400 鍵は train の 400 構造（fold train 395・syn 5）に当たり、COCONUT に入るものは 0（見える test は enveda-180 の合成品）。だから最後の段で数は減らない
- 除く判定は生の鍵・正準の鍵の両方で行い、同じ正準の鍵を持つ構造（互変異性体の別名）もまとめて除いた
- **版 2 の抽出に使う集合は 1 行目（pool の定義 25,364 構造・35,779 組）**。v3・dev の正解は版 1 も学習に入れているので、版 2 だけ外すと差が 3 点になる。2〜4 行目は「それらを外しても NP の組は 33,045 残る（92%）」ことの確認で、外さない
- 「dev の正解」= `outputs/holdouts`・`data/holdouts`・`outputs/local_eval` の下の truth.csv のうち v3・sub_test 以外の 71 集合（名前の一覧は json の `truth_sets.dev`）
- 入力の sha256: split `d05a2f9f…`、train_structs `f20aa1ca…`、pool_meta `82b8c403…`、test_library_match `3566dc81…`（全桁は json の `inputs`）

## (e) FPNet の点のクエリ内相対特徴（指摘 4）

- **新しい列は足さない**（L13: 学習と推論で意味が変わる列を足さない。PR #316 §5 の「相対特徴を足す」はやめる）
- 訂正: 指摘 4 の「fzD_rank・fzD_z・fzD_gap・fzABD_* を自前 FPNet の値で作り直す」は前提が一部違う。`fe_v4/fams/model_views.py`（`casmi26-v4b-models` の code）を読むと、`fz{A,B,D}_*` は model views の A（fe_A = 作者の FPNet A）・B（fe_B）・D（fe_D = DreamsFP）それぞれの f·z、`fzABD_*` は 3 本の平均、`rank_spread`・`rank_worst` は 3 本の順位の幅。v4b が読むのはこのうち `fzABD_gap`・`fzABD_rank`・`fzD_gap`・`fzD_rank`・`fzD_z`・`rank_spread`・`rank_worst` の 7 列（`ranker_v4b.json` の features）。`fzD_*` は DreamsFP の値で、どの FPNet を学び直しても変わらない
- 版 2 で作り直して置き換えるのは、エンジンのバンク（段 1）から作る基本 94 列のうち FPNet の点から作る列: `fz`・`fz_z`・`fz_rank`・`fz_gap`・`fz_norm`・`fz_top`・`fz_softmax`・`fz_grp_ent`・`fz_grp_gap`・`fz_single`・`fz_single_gap`・`fz_merged`・`fz_merged_gap`・`fp_cos`・`fp_tan`・`fp_ll`・`fp_ll_gap`・`lib_x_fz`・`ap_x_fz`・`fr_x_fz`・`gen_rank_fz`、および FPNet の元素の頭の予測との差 `el_c`・`el_n`・`el_o`・`el_sum`・`el_rank`（`casmi/engine.py` 66〜79 行の FEATURES と 390〜393 行）。クエリ内の相対化の列は `fz_z`・`fz_rank`・`fz_gap`・`fz_*_gap`・`fz_softmax`・`fz_grp_*`・`gen_rank_fz`・`el_rank`。列の名前と式は変えず、値だけが版 2 のバンクの値になる。候補の生成（`EngineCfg(generate=True)`）がバンクの点を使うなら候補の集合も変わりうる（未確認。版 1a でも同じ）
- model views の A を版 2 の FPNet に替えて `fzABD_*`・`rank_*` も作り直す案は、版 1a が作者の A を使うので、替えると差が 3 点目になる。版 2 では替えない。別の比べとして後で出すなら別の Issue にする

## (f) focal の根拠と NP の差の結論（指摘 5）

- focal の根拠（書き直し）: De Waele ら（arXiv:2602.16507v2 表 1）の HR@1 53.01 → 57.30 は、損失を「BCE だけ」から「focal だけ」に替えた比べ。いまの FPNet は順位の損失（候補の窓での交差エントロピー）が主で、BCE は補助の項。補助の項を focal に替えたときの効果を示す数値は見つけていない。**版 2 の focal は効果の根拠がある改善ではなく、確かめる仮説**。γ は Lin らの既定 2 で、De Waele らが検証で選んだ γ ではない
- NP の差（書き直し）: fold-safe の logits 1,600 分子で、分子ごとの AUC は NP 0.8058（199 分子）対 非 NP 0.8451（1,401 分子）、差 −0.0393（`docs/research/fpnet-training-analysis_bitq.json` の `by_np`、PR #316 のブランチ）。ただし NP の 199 分子はすべて np_v2 の分子（`by_set_np`: np_v2 の NP 199・非 NP 1、ほかの集合の NP 0）で、NP であることと np_v2 という集合の作り方（照会のスペクトル、付加イオン、CE など）の差を分けられない。だから「伸びしろは NP 側にある」「NP を増やせば NP の AUC が上がる」は言えない。言えるのは「np_v2 の分子で指紋の当たりが悪い」まで。NP を半分にする抽出は、その差を学習データの偏りの側から縮められるかを確かめる仮説
- 独立レビューに bitq.json の NP の AUC（0.8058・0.8451・−0.0393、n 199・1,401）を数え直させる（手順 3）

## (g) 判定の規則（1 回だけ、使う・使わないを結果の前に固定）

必要な集合（`docs/research/fpnet-v2-required-sets.json`）:
- ① 型 4 = **np, nplib, syn, plusk**。TC `simulate_v1ctx.py` の `--folds` 既定が `np,nplib,syn,plusk`、起動の `launch_sim1x.sh` も上書きしない。**twin は照会に入らない**（コードで確かめた。twin は FPNet の学習から外すだけ）
- ② (答えの出所 × 参照の有無) の 3 組 = rows の `regime` 列で作れる（代わりの型は要らない）:
  - c1 = プールにあり・参照あり（`Ctx.args`: その照会のライブラリの、その構造のスペクトルだけ隠す。ほかのライブラリの参照は残る。2 ライブラリ以上の構造だけ）
  - c2 = プールにあり・参照なし（その構造の全スペクトルを隠し、正解はプールに残る。enveda_v1 型、過去に −0.155 を出した組）
  - c3 = 外部の候補だけ（全スペクトルを隠し、正解をプールから外す `drop_pid`。正解はエンジンの生成の候補でだけ届く）。注意: ここでの「外部」は生成の候補で、PubChem の層ではない。TC の照会の作り方にある組はこれだけなので、これを 3 組目とする（レビューで認められなければ判定しない）
- 判定: 7 集合すべてで (版 2 − 版 1a) の 95% 区間の下限 ≥ −0.02、かつ 1 つ以上で下限 > 0 なら**採用（帯つき診断提出へ進む）**。そうでなければ**不採用**（版 1 で固定）。値を変えて学習し直さない。2 点のどちらが効いたかは分けない
- 欠け: 7 集合のどれか 1 つでも rows に無い（件数 0）なら判定しない ＝ 不採用（欠けを採用の理由にしない。judge_holdout.py #249 と同じ）
- 提出の帯（採用のときだけ、1 回）: 比べる相手は版 1a の提出の Public（版 1a が未提出なら TTP baseline #312）。差が −0.08 より悪ければ「壊れている」→ 原因を調べ、入れ替えない。±0.08 の内側では Public で入れ替えを決めない（オーナー 11/22）。採否は上の CV の規則で決まっていて、Public で覆さない（Private が決める）
- 採否の規則はオーナーが 11/26 に決めたもの（#228・#177、#249）で、ここでは変えない

### 検出力（L4、結果の前に計算）

`scripts/research/fpnet_v2_power.py`。前提はこの 1 つ: 真の効果が 7 集合すべてで一様に δ。
- 件数（照会の数の上限、付加イオンの ok を無視。下限との差は全体で 15,724〜15,773 対 作者の記録 15,701、0.5% 以内）: np 1,250 照会 / 250 構造、nplib 9,636 / 3,000、syn 3,000 / 1,500（c1 は 0: enveda-180 だけの構造は 1 ライブラリ）、plusk 1,887 / 600、c1 3,382 / 1,691、c2 7,041 / 5,350、c3 5,350 / 5,350
- Δrr の sd: 版 1a と版 2 の差はまだ無く、試走の Δ も無いので、**dev の版 A の Δrr の sd で代える**（`outputs/local_eval/judge_dryrun_dev_1128/judge.json` の区間の幅から sd = (hi − lo)/(2·1.96)·√n）: dev 型 a 0.1537、b 0.1710、c 0.2401、d 0.0858、e 0.2328。組への割り当て（主）: c1 ← a、c2 ← d、c3 ← c と e の大きい方。感度: 全部 0.0858（最小）・全部 0.2401（最大）
- 構造の中の照会の相関 ρ: 主 = ρ 1（1 つの構造の照会はすべて同じ向きに動く。保守側）、副 = ρ 0
- 区間は正規近似、MC 20,000 回、seed 0。型と組は同じ構造を共有するので独立を仮定していない

| sd | ρ | δ = 0 | δ = +0.01 | **δ = +0.02** | δ = +0.03 |
|---|---|---|---|---|---|
| 主（a/d/c,e） | 1 | 0.079 | 0.903 | **0.993** | 1.000 |
| 全部 最小 | 1 | 0.114 | 1.000 | **1.000** | 1.000 |
| 全部 最大 | 1 | 0.029 | 0.386 | **0.719** | 0.903 |
| 主 | 0 | 0.144 | 1.000 | **1.000** | 1.000 |
| 全部 最大 | 0 | 0.124 | 0.991 | **1.000** | 1.000 |

- **+0.02 のときの採用の確率は 0.72〜1.00（主 0.993）で、50%（自分で決めた線）を上回る**。よって改訂の規則の案は出さない（計画の (g) の条件どおり）
- δ = 0 のときに採用される確率（誤採用）は 0.03〜0.14。7 集合のどれか 1 つで下限 > 0 になれば通るため。規則はオーナーのものなので変えず、この値を記録だけする
- 使った sd は版 A（GLACIER などの列を足したランカー）と対照の差で、FPNet を替えるとほぼ全照会の特徴が変わるので sd はもっと大きいかもしれない（最大の行が目安）。また区間は照会の揺れだけで、FPNet の学習 1 回ごとの揺れは入らない（(a) の末尾）

### 打ち切りの期日（L2）
- **12/7（JST）までに照会 fold CV を回せなければ（版 2 の FPNet の学習、段 1〜3 の rows、または版 1a の rows が揃わなければ）、版 2 は出さず版 1 で固定する**
- CV を回して規則で不採用なら、そのとおり不採用（期日とは別）

## (h) GPU の見積もりと今週の残り

- 版 2 の FPNet: TC 06 の 40,000 step。fpnet06-speed は配線の status が ok でなかったので push していない（#317 06:01 のコメント）→ 実測なし。幅は **6.9〜14.4 h**（6.9 h = 1.61 it/s〈#82 のキットのレシピ、T4 fp16〉で 40,000 step、14.4 h = #82 の 82,855 step の実測。TC 06 は bf16 autocast で、T4 は bf16 の演算器を持たないので遅くなる見込みがあり、上の側を見ておく）。NP の抽出と focal の追加の計算は小さい見込み（試走で測る）。12 h の上限を超えたら TC 06 の `--resume`（`_last.pt` に EMA・opt を保存）で 2 セッションに分ける
- 段 1（版 2 のバンクで 15,701 照会）: **12.1〜13.3 h**（#317 §4、#88 の試走 2 からの見積もり。同時 2 本の上限との整合は未確認）。段 2 は CPU 1.0〜1.5 h、段 3 は CPU 10〜15 分
- 版 2 の合計の GPU: **約 19.0〜27.7 h**。T4 は 1 本あたり実時間とほぼ同じに数えられる（#317 05:42 の訂正、約 1 倍）
- 今週の残り: `kaggle quota` 2026-11-29 07:39 JST で GPU used 2.30 h / remaining **27.70 h**、refresh 2026-12-05T00:00Z（09:00 JST）。版 1a（A′ 6.9〜14.4 h ＋ 段 1 12.1〜13.3 h、約 19.0〜27.7 h）が先に入るので、**版 2 は今週の枠には入らない → 12/05 の refresh の後に回す**
- 期日 12/7 との関係: 12/05 09:00 に FPNet を push、上限側で 14.4 h → 12/05 23:30 ごろ、段 1 の上限側 13.3 h → 12/06 13:00 ごろ、段 2・3 と CV が CPU で約 2 h → 12/06 夕方。待ち行列（過去に QUEUED が 4 h 以上）が入ると 12/7 を超えうる。そのときは打ち切りの規則どおり版 1 で固定する

## (i) 版 2 のノート・学習カーネルの作り方（push の直前で止める）

前提: PR #318（`make_fpnet06_speed_kernel.py`）が main に入り、版 1 の A′ の学習カーネルの生成スクリプト（`make_fpnet06_aprime_kernel.py`、#317 05:38 のコメントの「4 点だけ変える」形、まだ無い）ができていること。

1. `scripts/train/make_fpnet06_v2_kernel.py` を A′ の生成スクリプトから作る。違いは次だけ: (1) slug `taichiiiii/casmi26-fpnet06-v2`、出力 `fpnet_v2.pt` (2) TC の `06_train_fpnet.py` を直接は書き換えず、ラッパー `fpnet06_v2.py` を埋め込む: `traindata.Data` を継承して `sample_ids` を (a) のとおり上書き（NP の組 = fold == train かつ pool_meta src ∈ {2,3} の（構造, 極性）の組）、`06_train_fpnet.py` の `lb = F.binary_cross_entropy_with_logits(z, ypos)` の 1 行だけを focal に替えた写しを、文字列の置き換え（ちょうど 1 か所に当たることを assert）で作る (3) report に NP の組の数（35,779 になること）と、最初の 10 バッチの NP の割合（約 0.6）を書く
2. 生成の時点の確かめ: 埋め込んだコードの `compile()`、送るソース < 1,000,000 B、TC 06 との差分が上の 2 か所だけであること（diff を PR に貼る）、ハイパラの引数が A′ と同じこと（assert）
3. ローカルの単体テスト（CPU、合成データ）: NP の抽出がバッチの半分を NP の組から取ること、focal が γ = 0 で BCE と一致すること、`(1 − p_t)^2` の値の手計算との一致
4. ここで止める。push のコマンド・`kaggle quota`・見積もりを #315 に書き、親（②）の独立レビューの PASS と、版 1a の CV（rows）ができてから push する
5. 段 1〜3 は版 1a と同じ生成スクリプト（#317 の `make_v4b_retrain_ownfp_kernel.py`）にバンクのパスだけを替えて使う（`engine_bank_gate` は holdout に np, nplib, syn, plusk を含むバンクだけを通す。版 2 の FPNet はこの条件を満たす）

## 危険と、結果の前に決めた読み方
- NP を 59.6% にすると、合成品（syn・nplib の非 NP）の点が下がりうる → 型ごとに −0.02 の門で見る
- NP の組 1 つあたり約 171 回引かれる（いまの約 55 回の約 3 倍）。過学習の兆しは TC 06 の VAL（np・nplib・syn の窓の MRR）の推移で記録する（重みの選び方は TC 06 のまま変えない）
- focal で確率のずれ（PR #316 §3 (c)）が大きくなりうる。確率から作る列（fp_cos・fp_tan）の分布を版 1a と並べて記録する（列は選ばない）

## 範囲外
- 学習・push・提出 0。GPU 0 h。ハイパラは TC 06・v4b の既定のまま
- 出典: TC `scripts/06_train_fpnet.py`・`scripts/04_make_split.py`・`casmi/traindata.py`・`README.md` §2.1/§2.3、`fe_v4/simulate_v1ctx.py`・`fe_v4/evalfe.py`・`fe_v4/ranker_v4b.json`、`casmi26-v4b-models` の `code/fe_v4/fams/model_views.py`、PR #316（`fpnet-training-analysis.md`・`_bitq.json`）、#315・#317 のコメント、Lin ら arXiv:1708.02002、De Waele ら arXiv:2602.16507v2
