# 調査: スペクトル網の 2 ホップ（M5）で c3 の親を探す（#395）

Issue #395（親 #3）。計画 `plan_2026-12-05_noon.md` 項目 2（F2・C3、定常の調査 1 件）、カード t_c71367e2。関連: #392（近傍の検索の指標。PR #393 の `docs/research/analog-search-metric.md`、この文書を書いた時点で PR #393 は draft、読んだ head は 0a0af05）、#380（`docs/research/np-modification-deltas.md` §5 の推奨 1）、#369（PR #370）。

**この文書では c3 照会について何も数えていない。** 確かめる半分（`sha256(str(sid))` が奇数の c3 照会）は見ていない。選ぶ半分も数えていない。学習・推論・インストール・Kaggle への push・提出はいずれも 0。§4 の数は、ライブラリの代表スペクトルの数（照会に依存しない）と、照会ではないライブラリのスペクトル 6 本を使った検索の秒の測定だけである。

## 0. 問い
- #380 §4.2・§5 の 1: np の選ぶ半分 82 照会のうち、届いていない 49 照会の 34（D 12、E2 で近傍にも無い 22）は、近傍 100 件（`an_sid`）に「近い構造」（正解と同じ Murcko 骨格かつ Tanimoto ≥ 0.85）が無い
- #392（PR #393）は、近傍を選ぶ**指標**を替える案 M1〜M4 を挙げた。ここでは、指標を替えずに**網をもう 1 段たどる**案（照会の近傍の、さらにライブラリの中の近傍）を M5 として足せるかを決める
- 狙い: 照会のスペクトルとは似ていないが、近傍のライブラリのスペクトルとは似ている構造（例: 照会と近傍の両方の類縁体で、照会からは 2 段離れたもの）を、親の候補に入れる

## 1. 出典と可否（印: ◎ 本文を開いて読んだ／○ 要旨・要約だけ／△ 未確認）

既読の確認: DEEPNET-LLM（`762558`）・NAP（`pcbi.1006089`、"Network Annotation Propagation"）・MolNetEnhancer（`metabo9070144`）・GNPS（`nbt.3597`）・ConCISE の語と DOI を `git grep -il` で origin/main と全部のリモートのブランチの `docs/` にかけた（12/05 11:5x JST）。DEEPNET-LLM と ConCISE はどこにも無く（DEEPNET-LLM はリポジトリの外の日報 `report_2026-12-05_noon.md` Q5 だけ）、**NAP・GNPS・MolNetEnhancer は既に読まれていた**: `network-propagation.md`（#105）、`net-propagation.md`（#160）、`scaffold-evidence-c3.md`、`diagnostic-reporters.md`。下の 2〜4 は、それらの記録を確かめたうえで、M5 に関わる段落だけを今回の全文で読み直したもの。

### 1.0 既にある網の調査との関係（M5 は何が新しいか）
- #105（`network-propagation.md`）: NAP・GNPS を読み、**問い合わせ同士の網**（nbz: 相互最近傍で隣のロジットを混ぜる）を v3 で測って不採用（v3_c1 −0.0175 [−0.0308, −0.0063]、同 §5）。読み: 問い合わせ同士は構造が無関係な組が多い（相互最近傍の組の正解の Tanimoto の中央値 0.242〜0.315）
- #150（lfus。結果は `diagnostic-reporters.md` 69 行・`nn-fingerprint-baselines.md` 118 行、類縁検索の設定〈±200 Da・上位 100〉は `net-propagation.md` 56 行の記録）: **ライブラリの類縁体からの伝播**（NAP の Fusion 型、`casmi.library` の ±200 Da・上位 100）を縮小版の**並べ替え**に足し、v3_c2n −0.0387 [−0.0752, −0.0050] で不採用
- #160（`net-propagation.md`）: 0.495 の公開ノートの網（N-1c D-L1、(C) は隣の**テストの問い合わせ**の 1 段目の並べ替え後の上位 5 をもう一度伝える 2 段の伝播）と ChemWalker（ランダムウォークで直接の隣より先へ伝える）を読み、自前の ncon の案では「2 段の伝播」をやらないことにした（同 §6「やらないこと」）
- `scaffold-evidence-c3.md` §3: TC のランカーには、候補と近傍 100 件の Tanimoto を `an_sim⁴` で重み付けした特徴（`ap`・`best_tan` ほか、v1 `engine.py` の特徴）が既にあり、NAP の Fusion と同じ考え方
- **M5 の違い**: 上のどれも、網を**既にある候補の並べ替えの証拠**（点・特徴）に使った。M5 は網を**候補を作る段**（c3 の derive の親を選ぶ段、`engine.py` 178 行）に使い、測るのは並べ替えの MRR ではなく「近い構造が親の候補に入るか」（到達、§3）。網はテストの問い合わせ同士ではなく**ライブラリの中**（構造の分かった train のスペクトル同士）で、0.495 の D-L1 (C) の写しでもない。ただし lfus の教訓（類縁体の多い家族の構造に引っ張られる。`nn-fingerprint-baselines.md` 122 行の点検 2）は、M5 を候補源として入れた後の害（§3 の 6 の c1・c2 の判定）で同じ向きに出うる

1. ◎ **Melnik AV, Semenov A, Roberts A, …, Boginski V, Aksenov AA. "DEEPNET-LLM: Highly accurate structure prediction of unknown metabolites from mass spectra via their molecular neighborhoods." bioRxiv 2026.10.28.762558 (2026-11-03). doi:10.64898/2026.10.28.762558、PMC13780521。** Europe PMC の全文 XML で、Results の「Constructing the propagation neighborhood」、Methods の「Construction of the propagation neighborhood」、Table 3、Data/code access を読んだ。補足（Supplementary Table 1 ほか）は読んでいない
   - 伝播の近傍の作り方（Methods）: GNPS の公開スペクトルをクラスタにした 840 万本を HNSW-MS で索引し、照会に似た上位 **k = 25** 本が ego network（1 次の近傍）。各 1 次の近傍を GNPS 全体の Molecular Community Network（MCN、全域木の形で強い辺だけ残した網）の中に置き、そこから **n = 2** ホップ外へ広げる。ego network とこの広げた分の和が「propagation neighborhood」。広げる網は「全部の辺を残した網（最も密）」か「MCN（疎で保守的）」のどちらでもよいと Results に書く
   - 数（著者の数）: 公開されたことの無い 900 標品（2,249 スペクトル。本文は "never been publicly released"）で top-1 84.7%（95% CI 83.2–86.1%、完全 InChIKey）。網だけ（1 次の注釈つきの近傍と、2 次の近傍への辺の質量差）で約 80%、スペクトルだけでは 0%。「n = 2 を超えてホップを足しても良くならなかった」
   - Table 3（1,000 照会 × 3 seeds、GNPS の網の統計）: 1 次（k = 25）で注釈つきの近傍が 1 つ以上ある照会 77.70%。**2 ホップで cosine ≥ 0.7 の近傍は平均 650.41 個**（1 次は 3.64 個）、2 ホップ以内に注釈が 1 つ以上ある照会 98.13%
   - 読み（こちらの読み。測っていない）: 2 ホップで近傍の数が 2 桁増えるので、**順位を付けて上位を切る規則が要る**。DEEPNET-LLM はそこを LLM の推論に任せている
   - この競技で使えるか: **方法そのものは使えない**（LLM の API が要り、提出ノートはネット不可。近傍の注釈の補強に NIST 2023 を使う設定がある。NIST は不可〈750330〉）。使うのは「網を 2 段たどって候補を集める」考えだけ
   - ライセンス: 論文 CC BY-ND 4.0（全文 XML の license）。コード: Data/code access の段落に「github.com/Melin2012/ego-mol-llm , Apache-2.0. The code is open source and released under an LGPL-3 license.」と **同じ段落で Apache-2.0 と LGPL-3 が食い違う**。リポジトリは `gh api repos/Melin2012/ego-mol-llm` が **404 Not Found**（12/05 11:4x JST）で、開けなかった → ライセンスは **未確認（△）**。コードは使わない
2. ◎ **da Silva RR, Wang M, Nothias LF, van der Hooft JJJ, Caraballo-Rodríguez AM, Fox E, Balunas MJ, Klassen JL, Lopes NP, Dorrestein PC. "Propagating annotations of molecular networks using in silico fragmentation." *PLoS Comput Biol* 14(4): e1006089 (2018). doi:10.1371/journal.pcbi.1006089、PMC5927460。** Europe PMC の全文 XML で、Introduction の後半、Results の「Construction of network Fusion and network Consensus in NAP」「Benchmarking NAP with a standard library」と、Methods の指紋の段落・コードの置き場を読んだ。S1 Text は読んでいない
   - 要点: 網のノード（スペクトル）ごとに MetFrag の候補の一覧を作り、**直接の近傍**（1 ホップ）のノードの注釈（ライブラリの一致＝Fusion、または近傍の候補の上位 n-first 件＝Consensus）との構造類似（CDK の extended 指紋、Tanimoto）で、候補を並べ直す。Fusion の後に Consensus を回すと、「並べ直した点を使って注釈を more distant neighboring nodes へ伝える」（＝段を重ねると 2 ホップ以上に伝わる）
   - 数（著者の数）: NIST17 の [M+H]+ 5,467 本の網で、正解の順位の平均が MetFrag だけ 14.7 → Fusion 4.7、Fusion の後の Consensus 6.3（中央値 5 → 1、2）。cosine < 0.7 の辺だけの部分網（1,734 本）でもほぼ同じ。n-first（既定 10）は「研究ごとに合わせる」と著者が書く
   - 読み: NAP は**候補を作らない**（候補は MetFrag の構造 DB から）。近傍の構造は「並べ直しの証拠」で、M5 のように「近傍の近傍の構造そのものを親の候補にする」のとは役割が違う。ただし「スペクトル網の近さ → 構造の近さ」を 1 ホップ・段を重ねた伝播の両方で使える、という根拠になる
   - ライセンス: 論文 CC BY 4.0。コード DorresteinLaboratory/NAP_ProteoSAFe は `gh api` の license が NOASSERTION（Other）。使わない（考えだけ）
3. ◎ **Wang M, Carver JJ, Phelan VV, …, Bandeira N. "Sharing and community curation of mass spectrometry data with Global Natural Products Social Molecular Networking." *Nat Biotechnol* 34(8): 828–837 (2016). doi:10.1038/nbt.3597、PMC5321674（著者原稿）。** PMC の HTML で、本文の Molecular Networking の節と Online Methods の「Variable Dereplication」「Molecular Network Construction」を読んだ。補足は読んでいない
   - 網の作り方（Online Methods）: 同じスペクトルを MSCluster でまとめ、まとめたスペクトル同士を modification tolerant な一致（前駆体の差 δ だけずらしたピークの組も許す。TC の `hybrid_sim` と同じ系統）で照合し、閾値を超えた組を辺にする。**辺は「B が A の上位 K に入り、かつ A が B の上位 K に入る」ときだけ残す**（相互の上位 K）
   - 数（著者の数）: 公開 272 データセットで、注釈の無いノードの平均 35.2% が cosine 0.8 以内で他のスペクトルにつながる（0.65 の探索的な網では全ノードの 44.7%）。「近傍の参照スペクトルがあれば同定できる」と書く
   - 読み: 網をたどって注釈を伝えるのは、GNPS では**人が網を見て行う**（自動の伝播の手順は書かれていない）。M5 の「相互の上位 K」は使わない（新しい定数 K が要るので。§2.2）
   - ライセンス: PMC の著者原稿。コードは CCMS の GitHub とだけあり、使わない
4. ○ **Ernst M, Kang KB, Caraballo-Rodríguez AM, Nothias LF, Wandy J, Chen C, Wang M, Rogers S, Medema MH, Dorrestein PC, van der Hooft JJJ. "MolNetEnhancer: Enhanced Molecular Networks by Integrating Metabolome Mining and Annotation Tools." *Metabolites* 9(7): 144 (2019). doi:10.3390/metabo9070144、PMC6680503。** 全文 XML の要旨・NAP に触れる段落・Code Availability だけを読んだ
   - 要点（要旨）: 分子網・MS2LDA の部分構造・NAP や DEREPLICATOR の in silico の注釈・ClassyFire の化学分類を合わせ、**分子族（網の連結成分）ごと**に化学分類を集計して網に載せる
   - 読み: 伝播の単位が「連結成分ごと」で、ホップの数で切らない。候補の構造を作るものではないので、M5 の直接の先行例ではない（化学分類で親の候補を絞る案は、この文書では扱わない）
   - ライセンス: 論文 CC BY 4.0。コード madeleineernst/pyMolNetEnhancer は `gh api` で MIT。使わない
5. ○ **Borelli TC ほか. "Improving annotation propagation on molecular networks through random walks: introducing ChemWalker." *Bioinformatics* 39(3): btad078 (2023). doi:10.1093/bioinformatics/btad078。** 今回は開いていない。#160（`net-propagation.md` 出典 4・§1）の記録の引用だけ: NAP が「ライブラリの一致の直接の隣」までしか伝えないのに対し、スペクトルの網と候補構造の類似で重みを付けたグラフ上のランダムウォークで、直接つながっていないノードにも伝える。NIST の 555 スペクトルの網で、上位 10 候補の分類では NAP と統計的に区別できない（主張）。多段の伝播の先行例だが、これも候補を作らず並べ替える方法
6. △ **Quinlan ZA, Koester I, Aron AT, Petras D, Aluwihare LI, Dorrestein PC, Nelson CE, Wegley Kelly L. "ConCISE: Consensus Annotation Propagation of Ion Features in Untargeted Tandem Mass Spectrometry Combining Molecular Networking and Metabolite Structure Prediction." *Metabolites*。** DEEPNET-LLM の参考文献 11 に名前があるだけで、開いていない（巻・号・DOI も確かめていない）

### 1.1 可否のまとめ
- 外部のコード・モデル・データは**何も使わない**。M5 は TC のエンジンの既存の関数（§2.1）とライブラリ（train のスペクトル）だけで作る。学習は無い → 照会 fold の正解を見たモデルによる漏れは起きない。漏れの心配は「ライブラリの中の正解とその別名を、1 段目と 2 段目の両方で隠すこと」だけ（§2.3）
- 出典が支えるのは「スペクトル網の近さは構造の近さを伝える、2 ホップまで広げると注釈が届く照会が増える（DEEPNET-LLM Table 3、GNPS の網で 77.70% → 98.13%）」まで。**TC の c3 で 2 ホップ先に近い構造があるかは、どの出典も答えていない**（GNPS の網の密度・注釈の状況は CASMI の train のライブラリと違う）

## 2. M5 の定義案と漏れの点検

### 2.1 使う関数（今の TC の `an_sid`・`an_sim` と同じもの）
読んだ写しは PR #393 §1 と同じ `~/.hermes/profiles/massspec/workspace/casmi_daily/pollers/s1local/a/work/analysis/` の下（Kaggle の dataset の版とバイト一致かは確かめていない、#367 §5 と同じ）。sha256 は先頭 8 桁。CRLF のファイル（`engine.py`・`simulate_v1ctx.py`）も含め、行番号は `grep -n` で数えた。
- 1 段目（= M0）: `v1fe/code/casmi/engine.py`（`d914bf9d`）の `Engine.analogs`（127〜171 行）。照会のスペクトルを極性ごとに `merge_spectra`（`spectra.py`〈`e2481761`〉307 行）で 1 本にまとめ（130〜135 行）、代表スペクトル（`_reps`、114〜124 行: (構造, 極性, ライブラリ) ごとにきれいにしたピークが最多の 1 本、質量順）のうち target ± `analog_win`（200 Da、`library.py`〈`21ee24de`〉23 行）を `searchsorted` で切り（139〜140 行）、`exclude_sid`・`exclude` で隠し（143〜151 行）、同じ極性の代表に `spmod.search_shift`（`spectra.py` 293〜304 行、中で `hybrid_sim` 204 行〜）をかける（157〜162 行。ずれ = target − 代表の構造の質量、160 行）。極性ごとに上位 4·`n_analog` = 400 本（164〜165 行）、構造ごとの最大（166〜169 行）、上位 `n_analog` = 100 構造（170 行。`EngineCfg.n_analog` 36 行）
- ctx の `an_sid`・`an_sim`: `fe_v4/hooks_v1.py`（`d0cb1e37`）の `install`（49〜55 行）が `E.analogs` の戻り値を `E._last_an` に残し、`fe_v4/v1engine.py`（`90745469`）の `context()` が 104 行で読み、114 行で `an_sid`・`an_sim` に書く
- 親: `engine.py` 178 行 `parents = [a for a in analogs if a[1] >= cfg.gen_min_sim][:cfg.gen_n_analog]`（`gen_min_sim` 0.3・`gen_n_analog` 6、43〜44 行）。リポジトリの外の `pollers/c3reach/c3_decompose.py`（sha256 `6c5902e9…`）の `parents_from`（39〜47 行）が同じ規則を ctx から再現している
- c3 の隠し方: `fe_v4/simulate_v1ctx.py`（`11948e11`）の `Ctx.args`（106〜113 行）。c3 では 111 行 `exclude = L.sid == sid; ex_sid, ex_lib = sid, -1` で、**正解の sid（その全ライブラリのスペクトル）だけ**を隠す。正解の別名（canonical key が同じ別の sid）は隠さない（#369 の漏れの節: 近傍に別名がある照会 78。`c3_decompose.py` 99 行の `leak_an`）
- 照会の極性: 行の meta に `qidx`（照会のスペクトルの番号の list）と `target` がある（`simulate_v1ctx.py` の meta の dict 190〜195 行のうち、`qidx` は 191 行、`target` は 192 行）。照会の極性の集合は `L.mode[qidx]` で再現できる

### 2.2 M5 の定義（学習なし、新しい定数なし）
既存の定数（`n_analog` 100、4·`n_analog` 400、`analog_win` 200 Da、`gen_min_sim` 0.3、`gen_n_analog` 6、`SearchCfg` の点の設定）だけを使う。
1. **種（1 段目）**: その照会の ctx の `an_sid`・`an_sim` から、**正解の別名を除いた後**に、親の規則（`an_sim ≥ 0.3` の先頭 6 件、`parents_from` と同じ）で選んだ構造 s₁…s_m（m ≤ 6）。別名を先に除くのは §2.3 の理由
   - 種を「親の 6 件」にする理由: 新しい k を作らないため（DEEPNET-LLM の k = 25 は彼らの設定で、TC の定数ではない）。親は「生成に使ってよいほど似ている」とエンジンが既に決めた構造
   - 種が 0 件の照会（`an_sim ≥ 0.3` が無い。#369 の E1）では M5 は空
2. **種のスペクトル**: 種 s の代表スペクトル（`_reps` と同じ規則で選んだ (s, 極性, ライブラリ) ごとの 1 本）のうち、**照会の極性**（`L.mode[qidx]` の集合）と同じ極性のものを、極性ごとに `merge_spectra` で 1 本にまとめる（照会を `analog_query = 'merged'` でまとめるのと同じ扱い、`engine.py` 130〜135 行）。`L.prep(..., cfg.search)` で前処理する（`engine.py` 154 行と同じ）
3. **2 段目の検索**: 候補は**照会の** target ± 200 Da の代表（`engine.py` 139〜142 行と同じ切り方。窓を照会に合わせるので、M5 の天井は M0・M2・M3 と同じ C_win）。隠すのは §2.3 の集合。点は `spmod.search_shift(qm, qp, cidx, shift, …)` で、**ずれ = 種 s の構造の質量 − 代表の構造の質量**（`L.struct_mass[s] − rmass`。1 段目の 160 行の「target」を種の質量に置き換えたもの）。種 s 自身の代表は候補から除く（自分自身との一致を数えない）
4. **点と並べ方**: 候補の構造 c の点 = max over 種 s（an_sim(q, s) × sim₂(s, c)）。種ごと・極性ごとに sim₂ の上位 400 本を取り（164〜165 行と同じ。種の中では an_sim が定数なので、積の順と sim₂ の順は同じ）、構造ごとの最大（166〜169 行と同じ）を全部の種にわたってとり、点の降順（同点は sid の昇順）で上位 100 構造（170 行と同じ）。これを M5 の一覧とする（M0 の構造と重なってよい）
   - 積にする理由: 2 段の経路の強さを、定数を足さずに 1 つの数にする最も単純な形（NAP も近傍の注釈を構造類似で重み付けする）。「sim₂ だけで並べる」「経路の min」などの別案は、選ぶ半分を見る前のここで 1 つに決め、**別案を数えて選ぶことはしない**（ハイパラ調整の禁止）
5. **併合 M0 ∪ M5**: PR #393 §2.3 の交互の併合（M0 と M5 の一覧を 1 件ずつ交互に取り、重複を飛ばして 100 件）。§3 の R_6 はこの併合の先頭 6 件で数える

### 2.3 漏れの点検（数える前に assert。PR #393 §3.1 の excluded_keys の assert と同じ形）
c3 照会 q ごとに、正解の sid を t、正解の canonical key（`train_structs.key`）を K として、別名の集合 A(q) = { sid : key[sid] == K }（t を含む）を作る（#369 の `c3_decompose.py` 99 行と同じ鍵の比べ方）。
- **1 段目の隠し方は 2 段目に自動では効かない**: `Engine.analogs` の `exclude_sid`・`exclude`（143〜151 行）は M0 の呼び出しの引数で、M5 の 2 段目は自前で `search_shift` を呼ぶので、同じ隠しを明示的に渡す必要がある。さらに、1 段目の隠しは t だけで、別名は隠していない（`simulate_v1ctx.py` 111 行）
- **別名を種から除く理由**: 別名（例: 立体だけ違う同じ構造）を種にすると、その 2 段目の近傍は「正解の構造そのもののライブラリの近傍」になり、照会のスペクトルからは届かないはずの正解の近い構造を、正解の情報で集めることになる。ctx の `an_sid` には別名が入りうる（#369 で近傍に別名がある照会 78）
- assert（1 つでも落ちたら、その照会ではなく **M5 全体を数えない**）:
  1. 種の集合 ∩ A(q) = ∅
  2. 2 段目の候補の代表の sid ∩ A(q) = ∅（候補を切った後の配列で確かめる。`L.sid == t` のスペクトルが代表に残っていないことも含む）
  3. M5 の一覧 ∩ A(q) = ∅、かつ M0 ∪ M5 の一覧 ∩ A(q) = ∅（M0 も PR #393 §3.1 のとおり別名を除いて数え直す）
  4. 照会の極性の集合が `L.mode[qidx]` から作られ、正解の他のスペクトル（照会に選ばれなかった t のスペクトル）を種のスペクトルに使っていない（種 ∌ t は 1 で保証。種のスペクトルは種の sid の代表だけから作る）
- 照会 fold の他の構造: TC の照会 fold CV の c3 行は、ライブラリから正解の sid だけを隠し、同じ fold の他の構造は残す（`simulate_v1ctx.py` 111 行）。M5 も M0 と同じくこれに従う（fold の他の構造を新たに隠さないし、新たに使えるようにもしない）
- **上の assert は c3 用**。§3 の 6 で M5 を候補源に入れた後は c1・c2 の行でも M5 が動く。c1 の隠し方は (正解の sid, 照会のライブラリ) だけ（`simulate_v1ctx.py` 109 行）で、正解の他のライブラリのスペクトルは残り、`an_sid` に正解自身が入りうる（クラス 1 型の性質で、漏れではない）。c1・c2 では、2 段目にも `Ctx.args`（106〜113 行）の `exclude`・`exclude_sid`・`exclude_lib` を 1 段目と同じ形で渡す（`engine.py` 143〜151 行と同じ隠し）。c1・c2 で種に正解や別名を許すか、assert をどの形にするかは、§3 の 6 の事前登録で決める（この文書では決めない）
- 学習するモデルが無いので、PR #393 §3.1 の「foldq の `excluded_keys.txt` に正解の鍵があるか」に当たる点検は M5 には要らない。上の 1〜4 がその代わり
- v3: M5 は学習が無いので、M1 と同じく v3_c2 でも読める（PR #393 §3.4）。ただし v3_c2 には ctx が無いので、1 段目から自前で回す（`c3-candidate-generation-sources.md` §4.2 の形）

## 3. 測り方（事前に固定する。この回は数えない）
PR #393 §3.1 の定義（照会 3,527、選ぶ半分 1,766 = `sha256(str(sid))` が偶数、近い構造 = 同じ Murcko 骨格かつ Tanimoto ≥ 0.85〈`train_fp_sel` 先頭 10,226 ビット〉、正解と別名を全部の指標から除く）をそのまま使う。
1. **数えるもの（選ぶ半分）**: R_100(M5)・R_6(M5)・R_100(M0 ∪ M5)・R_6(M0 ∪ M5) を fold ごと（np・nplib・syn・plusk）に。あわせて記録だけ: 種が 0 件の照会の数、最初の近い構造の順位の分布、#380 の 34 照会（np の選ぶ半分で近傍 100 件に近い構造が無いもの）のうち M5 で届く数（判定には使わない）
2. **入れる指標の選び（PR #393 §3.2 の 1 に M5 を足す）**: 候補は M1・M2・M3・M0 ∪ M2・M0 ∪ M3 に **M5・M0 ∪ M5** の 2 つを足した 7 つ。どれも M0 に対し、照会ごとの「R_100 で届く／届かない」の対で、b = Mx でだけ届く照会、c = M0 でだけ届く照会として、b > c の片側の McNemar の正確検定（二項検定 b ~ Bin(b + c, 0.5) の上側、片側 5%）。**有意なもののうち R_100 が最大のもの**を 1 つ選ぶ。どれも有意でなければ候補源は作らず記録して止める
   - 同点の決め方（**PR #393 §3.2 の 1 への追加**。#393 には同点の規則が無い。データを見ずにここで決めたもので、#392 の独立レビューで合意してから使う）: R_100 が同じなら R_6 が大きい方、それも同じなら次の順で前のもの: M1 < M2 < M3 < M0 ∪ M2 < M0 ∪ M3 < M5 < M0 ∪ M5（#393 で定義された指標を先に、その中では単独の指標を併合より先に。M5 の 2 つは最後）
   - 正確検定の目安（計算で決まる値）: c = 0 なら b ≥ 5 で p = 0.5⁵ ≈ 0.031 < 0.05。b + c が大きいときは b − c ≈ 1.645·√(b + c) 程度の差が要る
   - 多重の比較: 候補が 5 → 7 に増える。選ぶ半分の検定は「選び」のためのふるいで、採用の判定は PR #393 §3.3（この文書の §3 の 6）の確かめる半分（照会 fold CV）で行うので、選ぶ半分では補正をしない（PR #393 §3.2 と同じ扱い）。候補の数（7）を判定の記録に書く
3. **M5 が遅れて着いたとき（順番の固定）**: 項目 5（カード t_392479b2）が天井と M0〜M3 を先に数え、終わった指標ごとに #392 に記録する。
   - M5 の定義（この文書の PASS の head）を #392 に書き足して独立レビューを通した後でなければ、M5 を数えない
   - **区切りは「選ぶ半分の数が #392 に 1 つでも出る前か」**: 天井・M0〜M3 のどの指標の選ぶ半分の数も #392 に記録される前（かつ数えた本人がまだ見ていない間）に、M5 の定義が #392 で独立レビューを PASS していれば、M5・M0 ∪ M5 を上の 7 つの候補に入れて 1 回だけ選ぶ
   - 選ぶ半分の数が 1 つでも先に出ていたら（判定がまだ書かれていなくても）、M5 は 7 つの候補に入れない。M0〜M3 の数を見た後に候補の集合を広げると、数を見てからの選び直しと同じになるため。この場合 M5 は「2 つ目の候補源の案」の道に回し、M0 に対する同じ検定を別に記録したうえで、別の事前登録（§3 の 6 の形）を通すまで入れない。項目 5 の選び（M0〜M3 からの 1 つ）はそのまま
   - どちらの場合も、M5 の定義はこの文書で M5 の数を見る前に固定し、数を見た後で種の数・並べ方・窓を変えない
4. **確かめる半分**: PR #393 §3.2 の 2 と同じ。選んだ後に 1 回だけ数え、判定には使わない（判定は PR #393 §3.3、この文書の §3 の 6）
5. **天井の読み**: M5 の窓は照会の target ± 200 Da なので、上限は C_win − R_100(M0)（M2・M3 と同じ）。PR #393 §3.2 の 3 の出口（C_win − R_100(M0) と C_all − R_100(M0) がどちらも 0 なら近傍の検索の問題ではない）は M5 にもそのまま当てる
6. **入れた後の判定**: PR #393 §3.3（照会 fold CV の c1・c2・c3、すべての組で 95% 区間の下限 ≥ −0.02 かつ 1 組以上で下限 > 0、c3 は確かめる半分だけ）と §3.4（v3_c1 の害、v3_c2 の到達）。M5 の親への入れ方は PR #393 §3.5 の第一案と同じく、`an_sim` と尺度が違う点（積）に 0.3 の閾値を当てない形を事前登録のレビューで決める

## 4. 費用
### 4.1 測ったもの（照会に依存しない数。12/05 11:5x JST、元のフォルダの `.venv` の python、読んだ写しの `casmi` パッケージ）
- 測りのコード: `~/.hermes/profiles/massspec/cache/scratch/twohop/measure_395.py`（リポジトリの外。scratch なので 24 時間使われないと消える。中身はこの節の手順どおり）
- ライブラリ: スペクトル 2,539,608、構造 275,810（`train_structs.parquet`）、代表（(構造, 極性, ライブラリ) ごと、`_reps` と同じ規則）445,686。正イオンの代表 306,429（258,761 構造、構造あたり 1.184 本）、負イオンの代表 139,257（113,160 構造、1.231 本）。代表のピークの数の中央値 70・平均 103.5
- **窓 ± 200 Da の大きさ**（各代表の構造の質量を中心にした窓の中の同じ極性の代表の数。照会の target ではなく代表の質量で数えた近似）: 正 中央値 283,542・p90 285,207（全体 306,429 の約 93%）、負 中央値 122,366・p90 123,327（全体 139,257 の約 88%）。**今の ± 200 Da の窓は、ライブラリのほぼ全体を見ている**（M5 の 2 段目の 1 回の検索も、ほぼ全体への照合になる）
- `search_shift` の 1 回の秒: 正イオンの代表からランダムに選んだ 6 本（**照会ではないライブラリのスペクトル**、`numpy.random.default_rng(0)`）を問い合わせに、その質量 ± 200 Da の同じ極性の代表（263,006〜285,245 本）に `search_shift` をかけて **0.11〜0.20 s / 回**（numba 12 スレッド、numba のキャッシュ済み）。この測りの python 全体で maximum resident set size 1.57 GB、peak memory footprint 1.49 GB（`spec_mz.npy`・`spec_it.npy` 各 533 MB を読み込むため）
### 4.2 見込み（未測定）
- 2 段目の検索の回数 = 照会あたり Σ(極性) 種の数 ≤ 6 回（照会が 1 極性なら ≤ 6、両極性なら ≤ 12）。上の秒から照会あたり ≤ 約 1.2 s（1 極性、12 スレッド）
- 選ぶ半分 1,766 照会: すべてが 1 極性なら 2 段目の検索だけで約 35 分（12 スレッド）。両極性の照会はその分（照会あたり最大 2 倍）増え、merge・前処理・ctx の読み込み・近い構造の判定の時間は入っていない（どれも未測定）。共用の Mac の決まりで 4 スレッドにするなら、numba の並列が線形に落ちると仮定して約 3 倍（仮定、未測定）。確かめる半分も同じ大きさ
- 2 段目の近傍の数: 種ごと・極性ごとに上位 400 本 → 照会あたり最大 6 × 400 = 2,400 本 → 構造ごとの最大で上位 100。DEEPNET-LLM Table 3 の「2 ホップで cosine ≥ 0.7 が平均 650 個」と同じく、2 段目の候補は多く、上位 100 で切る並べ方（積）が結果を決める
- メモリ: スペクトルの配列で約 1.5 GB（測った値）＋ 近い構造の判定の指紋（`train_fp_sel` 275,810 × 10,226 ビット ≈ 353 MB。#393 §4 と同じ考え方で、#393 は `structures.parquet` の 277,566 行で 355 MB）＋ ctx の pickle（4 シャードで 1 ファイルずつ読む。`s1full_k0` の ctx は 2 シャード 46 ファイルで 2.4 GB）。peak は 3 GiB 未満の見込み。重いジョブには当たらないが、走らせる前に memory_pressure を確かめる
- 速くする手（定義を変えないもの。使う前にテストが要る）: 2 段目の点 sim₂(s, c) は照会に依存しない（ずれは種と候補の質量だけで決まる）。同じ種を持つ照会をまとめ、種ごとに「全部の同じ極性の代表」への点を 1 回だけ計算して、照会ごとにその窓で切ってから上位 400 本を取れば、照会ごとに計算するのと同じ結果になる。使うなら、使い回しあり／なしの M5 の一覧が一致することをテストで確かめてから。種の数（重なりの多さ）は数えていない
- GPU 0、Kaggle 0、学習 0、インストール 0。次の回の測るカード（項目 5 の続き）に収まる大きさ

## 5. 未確認のもの
- DEEPNET-LLM のコードのリポジトリ（404）とそのライセンス（論文の中で Apache-2.0 と LGPL-3 が食い違う）、補足の表
- NAP の S1 Text（n-first の図、cosine < 0.7 の部分網の結果の詳細）
- GNPS の網の作り方の補足（Supplementary Table 8 の設定）
- MolNetEnhancer の本文（要旨と一部の段落だけ）、ConCISE（開いていない）
- 読んだ `engine.py`・`library.py`・`spectra.py` が、Kaggle の dataset の版とバイト一致か（#367 §5・PR #393 §5 と同じ）
- 4 スレッドでの `search_shift` の秒（12 スレッドでだけ測った）
