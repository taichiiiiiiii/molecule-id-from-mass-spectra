"""Engine 1 ランカー ranker_v4b.pkl の作り直し（版 1、配線）の部品。

標準ライブラリだけで書く（numpy は関数の中で import）。生成するノートにこのソースをそのまま 1 セルとして埋め込み、
同じ関数をローカルのテストでも使う。

作者の手順（TC README §2.3）:
  段 1 simulate_v1ctx.py（seed 21、folds np,nplib,syn,plusk、regimes c1,c2,c3、6 シャード、**エンジンのバンク = FPNet A**）
  段 2 build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet
  段 3 train_v4_ranker.py --fams derivation,frag2,analog_struct,model_views,fragnet --only v4b_only.txt
       --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 12
FPNet A は folds np,nplib,syn,plusk,twin を学習から外している（TC README §2.1）。段 1 のクエリはこの 4 fold の構造なので、
エンジンのバンクにとってクエリは「見ていない構造」。推論（v4n）ではバンクを fpnet_full1 に替えるが、テストの構造も
見ていないので、特徴の意味（見ていない構造に対する f·z）は学習と推論で揃う。
"""
import hashlib
import json

# 作者の段 1 のクエリの fold（TC README §2.3）と、FPNet A が学習から外した fold（TC README §2.1）
SIM_FOLDS = ("np", "nplib", "syn", "plusk")
A_HOLDOUT_FOLDS = ("np", "nplib", "syn", "plusk", "twin")
STAGE2_FAMS = "ids,derivation,frag2,analog_struct,model_views,fragnet"
STAGE3_FAMS = "derivation,frag2,analog_struct,model_views,fragnet"
STAGE3_ARGS = ["--rounds", "500", "--lr", "0.03", "--seeds", "0,1,2,3", "--threads", "12"]
N_FEATURES = 160
N_BOOSTERS = 4
N_ROUNDS = 500


def engine_bank_gate(bank):
    """段 1 のエンジンのバンクに使ってよいか（L13: 学習と推論で特徴の意味を揃える）。

    bank: dict(name, holdout_folds=[...] または None（全 train で学習）)。
    作者の手順どおり、段 1 のクエリの fold（SIM_FOLDS）をすべて学習から外したバンクだけを通す。
    戻り値 (ok, reason)。
    """
    hold = bank.get("holdout_folds")
    if hold is None:
        return False, (f"{bank.get('name')}: 全 train で学習したバンク。段 1 のクエリ構造 {SIM_FOLDS} を学習で見ているので、"
                       "f·z 系の特徴が推論（見ていない構造）と別の意味になる（L13）")
    miss = [f for f in SIM_FOLDS if f not in hold]
    if miss:
        return False, f"{bank.get('name')}: 段 1 のクエリの fold {miss} を学習から外していない"
    return True, "ok"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _compare_exact(ref, new, out):
    """features・meta・y・g の完全一致（compare_rows と compare_rows_v2 で共通）。out に書き足し、same_shape を返す。"""
    out.update(features_equal=list(ref["features"]) == list(new["features"]),
               shape_ref=list(ref["X"].shape), shape_new=list(new["X"].shape))
    mr, mn = ref["meta"], new["meta"]
    cols = ["gid", "sid", "regime", "qlib", "n_query", "n_cand", "has_truth", "truth_gen", "n_gen"]
    out["meta_n"] = [int(len(mr)), int(len(mn))]
    same_meta = len(mr) == len(mn)
    if same_meta:
        for c in cols:
            if c not in mr or c not in mn:
                same_meta = False
                out.setdefault("meta_diff_cols", []).append(f"missing:{c}")
            elif not (mr[c].astype(str).values == mn[c].astype(str).values).all():
                same_meta = False
                out.setdefault("meta_diff_cols", []).append(c)
        qa = [list(map(int, q)) for q in mr["qidx"]]
        qb = [list(map(int, q)) for q in mn["qidx"]]
        if qa != qb:
            same_meta = False
            out.setdefault("meta_diff_cols", []).append("qidx")
    out["meta_equal"] = bool(same_meta)
    same_shape = ref["X"].shape == new["X"].shape
    out["y_equal"] = bool(same_shape and (ref["y"] == new["y"]).all())
    out["g_equal"] = bool(same_shape and (ref["g"] == new["g"]).all())
    return same_shape


def _diff_mask(ref_X, new_X, rtol, atol):
    """|ref − new| と許容の外のセル。片方だけが NaN・inf のセル、符号の違う inf も外れにする（NaN > tol は False に
    なって素通りするため、#317 配線 v2 のレビュー）。両方が同じ inf、両方が NaN のセルは差 0 として扱う。"""
    import numpy as np
    a = ref_X.astype(np.float64)
    b = new_X.astype(np.float64)
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
        bad = d > atol + rtol * np.abs(a)
    same_nonfinite = (np.isnan(a) & np.isnan(b)) | (np.isinf(a) & (a == b))
    bad |= ~np.isfinite(d) & ~same_nonfinite
    d = np.where(same_nonfinite, 0.0, d)
    return d, bad


def compare_rows(ref, new, rtol=1e-4, atol=1e-5):
    """段 1 の rows（npz の X,y,g,features と meta の DataFrame）を比べる（配線 v1 の判定。記録のため残す）。

    ref/new: dict(X, y, g, features, meta)。整数・ラベル・並びは完全一致、X は float32 の許容差で比べる
    （Kaggle は実行ごとに CPU が違い、ロジット由来の列が 1e-6 程度ずれる）。
    外れた列の一覧は切らない（#317: v1 は [:20] で切っていて、実際の列数が見えなかった）。
    """
    import numpy as np
    out = {}
    same_shape = _compare_exact(ref, new, out)
    if same_shape:
        d, bad = _diff_mask(ref["X"], new["X"], rtol, atol)
        out["X_max_abs_diff"] = float(d.max()) if d.size else 0.0
        out["X_n_out_of_tol"] = int(bad.sum())
        out["X_cols_out_of_tol"] = [str(ref["features"][j]) for j in np.flatnonzero(bad.any(0))]
        out["X_bit_identical"] = bool((ref["X"] == new["X"]).all())
    out["ok"] = bool(out["features_equal"] and out["meta_equal"] and out["y_equal"] and out["g_equal"]
                     and same_shape and out.get("X_n_out_of_tol", 1) == 0)
    return out


# ---- 配線 v2（#317 issuecomment-7248063565 §4。判定は結果の前に固定） ----
# TC v1 エンジン engine.py の merged ビューは `ad = max(set(adducts), key=adducts.count)`（356 行）で付加イオンを
# 選ぶ。同じ極性で一番多い付加イオンが同数で並ぶと、選択は str のハッシュ順（PYTHONHASHSEED）で決まる。
MAX_QUERY_SPECTRA = 16      # engine.py EngineConfig.max_query_spectra（run() は spectra[:16] だけを使う）
FRAG_MAX_CAND = 600         # engine.py の frag_max_cand。n_cand がこれ以下なら fr_* は merged ビューに依存しない
# merged ビュー（z_merged・elm）に依存しうる 26 列（§3）: fz* 9、fz_merged* 2、fp_cos/tan/ll/ll_gap 4、el_* 5、
# *_x_fz・agree_*・gen_rank_fz 6。判定には使わず、記録だけ（組ごと）
MERGED_DEP_COLS = (
    "fz", "fz_z", "fz_rank", "fz_gap", "fz_norm", "fz_top", "fz_softmax", "fz_grp_ent", "fz_grp_gap",
    "fz_merged", "fz_merged_gap",
    "fp_cos", "fp_tan", "fp_ll", "fp_ll_gap",
    "el_c", "el_n", "el_o", "el_sum", "el_rank",
    "lib_x_fz", "ap_x_fz", "agree_lib", "agree_ap", "fr_x_fz", "gen_rank_fz",
)
# merged ビューに依存しない 68 列（§4 判定 4）。94 列からの残り。並びは rows の features の並び
MERGED_INDEP_COLS = (
    # L 節と A 節（FEATURES の先頭 26 列）
    "lib_max", "lib_mean", "lib_top3", "lib_nspec", "lib_cos", "lib_max_rank", "lib_gap", "lib_grp_max", "lib_hit",
    "lib_same_adduct", "ap", "a1", "best_tan", "top_tan", "mean_tan", "ap_rank", "ap_gap", "ap_grp_max", "top_sim",
    "ap_np", "best_tan_np", "top_sim_np", "ap_np_gap", "ap_sum", "n_analog_hi", "tan_zero_shift",
    # single ビュー
    "fz_single", "fz_single_gap",
    # F 節（n_cand ≤ FRAG_MAX_CAND のときだけ merged ビューに依存しない）
    "fr_int", "fr_int_mean", "fr_cnt", "fr_top10", "fr_strict", "fr_rank", "fr_gap", "fr_z", "fr_n",
    "sf_int", "sf_cnt", "sf_top10", "sf_rank", "sf_gap",
    "formula_share", "n_formula", "formula_is_top", "mass_ppm", "mass_ppm_rank",
    "n_heavy", "fp_bits", "n_cand", "n_query", "n_pos", "n_neg", "target_mass", "q_npeaks",
    "is_gen", "gen_parent_sim", "gen_steps", "gen_parent_tan", "n_gen",
    # xscorer が無い設定では全部 0（試走 1）。0 でなくなれば許容の外として扱う
    "xs_max", "xs_mean", "xs_merged", "xs_gap", "xs_rank", "xs_z", "xs_top", "xs_grp_gap",
)
FRAG_COLS = ("fr_int", "fr_int_mean", "fr_cnt", "fr_top10", "fr_strict", "fr_rank", "fr_gap", "fr_z", "fr_n")
XS_COLS = tuple(c for c in MERGED_INDEP_COLS if c.startswith("xs_"))
assert len(MERGED_DEP_COLS) == 26 and len(set(MERGED_DEP_COLS)) == 26
assert len(MERGED_INDEP_COLS) == 68 and len(set(MERGED_INDEP_COLS)) == 68
assert not set(MERGED_DEP_COLS) & set(MERGED_INDEP_COLS)
assert set(FRAG_COLS) <= set(MERGED_INDEP_COLS) and len(XS_COLS) == 8


def tied_merged_adduct_groups(meta, spec_meta, max_q=MAX_QUERY_SPECTRA):
    """段 1 の群（meta の 1 行 = 1 群）のうち、merged ビューの付加イオンが同点になる群。

    meta: rows_*_meta.parquet（gid, sid, qidx）。spec_meta: casmi26-spec-cache の spec_meta.parquet
    （sid, mode, adduct_ix。index が qidx の行番号。RangeIndex のまま読めば位置と同じ）。
    engine.py と同じく照会スペクトルの先頭 max_q 本を極性（mode 1 / -1）ごとに分け、adduct_ix の数の最大が
    2 つ以上で並ぶ極性があれば同点（adduct は ADDUCT_LIST[adduct_ix] なので数え方は同じ）。
    戻り値: {gid: 組のキー}。キーは '+1:0,4' のように極性と並んだ adduct_ix（両極性なら '|' でつなぐ）。gid の昇順。
    """
    import numpy as np
    from collections import Counter
    ids = spec_meta.index
    sid_a = spec_meta["sid"].to_numpy()
    mode_a = spec_meta["mode"].to_numpy()
    adi_a = spec_meta["adduct_ix"].to_numpy()
    out = {}
    for r in meta.itertuples(index=False):
        q = [int(i) for i in list(r.qidx)[:max_q]]
        pos = ids.get_indexer(q)
        assert (pos >= 0).all(), ("qidx not in spec_meta", int(r.gid))
        assert (sid_a[pos] == int(r.sid)).all(), ("qidx sid mismatch", int(r.gid))
        key = []
        for md in (1, -1):
            al = [int(a) for a, m in zip(adi_a[pos], mode_a[pos]) if int(m) == md]
            if not al:
                continue
            c = Counter(al)
            best = max(c.values())
            tied = sorted(k for k, v in c.items() if v == best)
            if len(tied) > 1:
                key.append(f"{'+' if md > 0 else '-'}1:" + ",".join(map(str, tied)))
        if key:
            out[int(r.gid)] = "|".join(key)
    return dict(sorted(out.items()))


def compare_rows_v2(ref, new, tied_gids, rtol=1e-4, atol=1e-5, frag_max_cand=FRAG_MAX_CAND):
    """配線 v2 の行単位の比べ（#317 7248063565 §4 の判定 2〜4。判定 1 はカーネルの側で見る）。

    ref/new: dict(X, y, g, features, meta)（g は meta の gid）。tied_gids: {gid: 組のキー}（tied_merged_adduct_groups の
    戻り値）または gid の並び。X は位置どおりに比べる（候補のキーで並べ替えない）。
      判定 2: features・meta・y・g の完全一致（features は 68 + 26 列の分け方と一致することも）
      判定 3: 同点の無い群の X が 94 列すべて許容（rtol/atol）の中。ビット単位で同じかも記録
      判定 4: 同点の群でも merged ビューに依存しない 68 列が許容の中（n_cand の最大が frag_max_cand を越えたら
              fr_* 9 列を外して記録する）
    26 列は記録だけ（同点の群の組ごとに、外れた群・行・列・セルの数）。外れた列の一覧は切らない。
    """
    import numpy as np
    if not isinstance(tied_gids, dict):
        tied_gids = {int(u): "unknown" for u in tied_gids}
    tied_gids = {int(k): str(v) for k, v in tied_gids.items()}
    out = dict(rtol=rtol, atol=atol)
    same_shape = _compare_exact(ref, new, out)
    F = [str(f) for f in ref["features"]]
    out["cols_partition_ok"] = bool(sorted(F) == sorted(MERGED_INDEP_COLS + MERGED_DEP_COLS))
    n_cand_max = max(int(ref["meta"]["n_cand"].max()), int(new["meta"]["n_cand"].max()))
    fr_dropped = n_cand_max > frag_max_cand
    judged = [c for c in MERGED_INDEP_COLS if not (fr_dropped and c in FRAG_COLS)]
    out.update(n_cand_max=n_cand_max, frag_max_cand=frag_max_cand, fr_dropped=bool(fr_dropped),
               n_indep_cols_judged=len(judged))
    g = np.asarray(ref["g"])
    present = set(int(u) for u in np.unique(g)) if g.size else set()
    out["tied_gids"] = sorted(tied_gids)
    out["tied_gids_missing"] = sorted(set(tied_gids) - present)
    comparable = bool(same_shape and out["features_equal"] and out["g_equal"] and out["cols_partition_ok"])
    out["comparable"] = comparable
    if comparable:
        d, bad = _diff_mask(ref["X"], new["X"], rtol, atol)
        bit = ref["X"] == new["X"]
        col = {f: j for j, f in enumerate(F)}
        ji = np.array([col[c] for c in judged], int)
        jd = np.array([col[c] for c in MERGED_DEP_COLS], int)
        is_tied = np.isin(g, np.array(sorted(tied_gids), dtype=g.dtype)) if tied_gids else np.zeros(len(g), bool)
        un = ~is_tied

        def cols_out(mask_rows, js):
            b = bad[mask_rows][:, js]
            return [F[js[k]] for k in np.flatnonzero(b.any(0))], int(b.sum())

        u_cols, u_cells = cols_out(un, np.arange(len(F)))
        out["untied"] = dict(n_groups=int(len(np.unique(g[un]))), n_rows=int(un.sum()), n_cells_out_of_tol=u_cells,
                             cols_out_of_tol=u_cols,
                             groups_out_of_tol=sorted(int(u) for u in np.unique(g[un][bad[un].any(1)])),
                             max_abs_diff=float(d[un].max()) if un.any() else 0.0,
                             bit_identical=bool(bit[un].all()))
        t_cols, t_cells = cols_out(is_tied, ji)
        dep_cols, dep_cells = cols_out(is_tied, jd)
        out["tied"] = dict(n_groups=int(len(np.unique(g[is_tied]))), n_rows=int(is_tied.sum()),
                           indep_n_cells_out_of_tol=t_cells, indep_cols_out_of_tol=t_cols,
                           indep_bit_identical=bool(bit[is_tied][:, ji].all()),
                           dep_n_cells_out_of_tol=dep_cells, dep_cols_out_of_tol=dep_cols,
                           dep_bit_identical=bool(bit[is_tied][:, jd].all()))
        sets = {}
        for u, k in tied_gids.items():
            m = g == u
            s = sets.setdefault(k, dict(gids=[], n_rows=0, indep_n_cells_out_of_tol=0, dep_n_cells_out_of_tol=0,
                                        dep_groups_out_of_tol=[], dep_n_rows_out_of_tol=0, dep_cols_out_of_tol=set(),
                                        dep_groups_bit_identical=[]))
            s["gids"].append(u)
            s["n_rows"] += int(m.sum())
            s["indep_n_cells_out_of_tol"] += int(bad[m][:, ji].sum())
            bd = bad[m][:, jd]
            s["dep_n_cells_out_of_tol"] += int(bd.sum())
            if bd.any():
                s["dep_groups_out_of_tol"].append(u)
            s["dep_n_rows_out_of_tol"] += int(bd.any(1).sum())
            s["dep_cols_out_of_tol"].update(MERGED_DEP_COLS[k2] for k2 in np.flatnonzero(bd.any(0)))
            if bit[m][:, jd].all():
                s["dep_groups_bit_identical"].append(u)
        for s in sets.values():
            s["n_groups"] = len(s["gids"])
            s["dep_n_groups_out_of_tol"] = len(s["dep_groups_out_of_tol"])
            s["dep_cols_out_of_tol"] = [c for c in MERGED_DEP_COLS if c in s["dep_cols_out_of_tol"]]
        out["tied_sets"] = dict(sorted(sets.items()))
        jx = np.array([col[c] for c in XS_COLS], int)
        out["xs_all_zero"] = dict(ref=bool((ref["X"][:, jx] == 0).all()), new=bool((new["X"][:, jx] == 0).all()))
        out["X_nonfinite"] = dict(ref=int((~np.isfinite(ref["X"])).sum()), new=int((~np.isfinite(new["X"])).sum()))
        out["X_max_abs_diff"] = float(np.nanmax(d)) if d.size else 0.0
        out["X_n_out_of_tol"] = int(bad.sum())
        out["X_cols_out_of_tol"] = [F[j] for j in np.flatnonzero(bad.any(0))]
        out["X_bit_identical"] = bool(bit.all())
    j2 = bool(out["features_equal"] and out["meta_equal"] and out["y_equal"] and out["g_equal"] and same_shape
              and out["cols_partition_ok"] and not out["tied_gids_missing"])
    j3 = bool(comparable and out["untied"]["n_cells_out_of_tol"] == 0)
    j4 = bool(comparable and out["tied"]["indep_n_cells_out_of_tol"] == 0)
    out["judge"] = dict(j2_exact=j2, j3_untied_all_cols=j3, j4_tied_indep_cols=j4)
    out["ok"] = bool(j2 and j3 and j4)
    return out


def check_ranker(own, ref_json_features, ref_pkl=None):
    """作り直したランカー（RankerBag.save の dict）が配布の ranker_v4b.pkl と同じ形式・同じ特徴の並びか。"""
    out = dict(keys=sorted(own.keys()))
    feats = list(own.get("features", []))
    out["n_features"] = len(feats)
    out["features_equal_ranker_v4b_json"] = feats == list(ref_json_features)
    out["n_boosters"] = len(own.get("boosters", []))
    out["rounds"] = own.get("rounds")
    out["boosters_are_model_strings"] = all(isinstance(s, str) and s.startswith("tree") for s in own.get("boosters", []))
    if ref_pkl is not None:
        out["keys_equal_ref"] = sorted(ref_pkl.keys()) == out["keys"]
        out["features_equal_ref_pkl"] = feats == list(ref_pkl["features"])
        pr, po = dict(ref_pkl.get("params", {})), dict(own.get("params", {}))
        out["params_diff"] = {k: [pr.get(k), po.get(k)] for k in sorted(set(pr) | set(po)) if pr.get(k) != po.get(k)}
    out["ok"] = bool(out["n_features"] == N_FEATURES and out["features_equal_ranker_v4b_json"]
                     and out["n_boosters"] == N_BOOSTERS and out["rounds"] == N_ROUNDS and out["boosters_are_model_strings"]
                     and (ref_pkl is None or (out["keys_equal_ref"] and out["features_equal_ref_pkl"])))
    return out


def group_mrr(scores, y, g, k=25):
    """群ごとの正解の順位から MRR@k と 1 位の率（正解のある群だけ）。記録用。"""
    import numpy as np
    rr, top1, n = [], 0, 0
    for u in np.unique(g):
        m = g == u
        if y[m].sum() == 0:
            continue
        s = scores[m]
        order = np.argsort(-s, kind="mergesort")
        pos = np.flatnonzero(y[m][order] > 0)
        r = int(pos[0]) + 1
        rr.append(1.0 / r if r <= k else 0.0)
        top1 += int(r == 1)
        n += 1
    return dict(groups=n, mrr=(sum(rr) / n) if n else None, top1=(top1 / n) if n else None)


# 段 3 の失敗の読み分け（レビュー F4）: 40 構造の切片が小さいことによる失敗（fold・検証の分割、空の群、
# LightGBM のデータ不足）か、配線（パス・import・列の欠け）の失敗か。どちらにも当たらなければ unknown
_SLICE_SIGNS = ("fold", "valid", "split", "n_splits", "empty", "no positive", "at least", "too few", "not enough",
                "zero-size", "min_data", "groups", "Number of samples", "cannot be greater")
_WIRING_SIGNS = ("No such file", "FileNotFoundError", "ModuleNotFoundError", "ImportError", "KeyError",
                 "NameError", "AttributeError", "not found", "Permission denied")


def classify_stage3_failure(log):
    """段 3 の標準出力の末尾から失敗の種類を返す: dict(kind=slice_size|wiring|unknown, matched=[...], last_error)。"""
    lines = [ln for ln in (log or "").splitlines() if ln.strip()]
    err = next((ln for ln in reversed(lines) if "Error" in ln or "Exception" in ln), lines[-1] if lines else "")
    tail = "\n".join(lines[-60:])
    w = [s for s in _WIRING_SIGNS if s in tail]
    sl = [s for s in _SLICE_SIGNS if s.lower() in tail.lower()]
    kind = "wiring" if w else ("slice_size" if sl else "unknown")
    return dict(kind=kind, matched=w or sl, last_error=err[-500:])


def dumps(o):
    return json.dumps(o, ensure_ascii=False, indent=1, default=str)
