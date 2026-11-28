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


def compare_rows(ref, new, rtol=1e-4, atol=1e-5):
    """段 1 の rows（npz の X,y,g,features と meta の DataFrame）を比べる。

    ref/new: dict(X, y, g, features, meta)。整数・ラベル・並びは完全一致、X は float32 の許容差で比べる
    （Kaggle は実行ごとに CPU が違い、ロジット由来の列が 1e-6 程度ずれる）。
    """
    import numpy as np
    out = dict(features_equal=list(ref["features"]) == list(new["features"]),
               shape_ref=list(ref["X"].shape), shape_new=list(new["X"].shape))
    mr, mn = ref["meta"], new["meta"]
    cols = ["gid", "sid", "regime", "qlib", "n_query", "n_cand", "has_truth", "truth_gen", "n_gen"]
    out["meta_n"] = [int(len(mr)), int(len(mn))]
    same_meta = len(mr) == len(mn)
    if same_meta:
        for c in cols:
            if c in mr and c in mn and not (mr[c].astype(str).values == mn[c].astype(str).values).all():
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
    if same_shape:
        d = np.abs(ref["X"].astype(np.float64) - new["X"].astype(np.float64))
        tol = atol + rtol * np.abs(ref["X"].astype(np.float64))
        bad = d > tol
        out["X_max_abs_diff"] = float(d.max()) if d.size else 0.0
        out["X_n_out_of_tol"] = int(bad.sum())
        out["X_cols_out_of_tol"] = [str(ref["features"][j]) for j in np.flatnonzero(bad.any(0))][:20]
        out["X_bit_identical"] = bool((ref["X"] == new["X"]).all())
    out["ok"] = bool(out["features_equal"] and out["meta_equal"] and out["y_equal"] and out["g_equal"]
                     and same_shape and out.get("X_n_out_of_tol", 1) == 0)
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
