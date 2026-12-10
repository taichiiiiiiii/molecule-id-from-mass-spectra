"""#317 版 1a の本番（段 1〜3 を全量で回す）の部品。

標準ライブラリだけで書く（numpy・pandas は関数の中で import）。生成するノートにこのソースをそのまま 1 セルとして
埋め込み、同じ関数をローカルのテストでも使う。

写した元（PR #318 のブランチ、commit 99734ee の `scripts/train/v4b_retrain.py`。#318 は未マージなので import できない）:
  SIM_FOLDS, A_HOLDOUT_FOLDS, STAGE2_FAMS, STAGE3_FAMS, STAGE3_ARGS, N_FEATURES, N_BOOSTERS, N_ROUNDS,
  engine_bank_gate, check_ranker, group_mrr, _SLICE_SIGNS, _WIRING_SIGNS, classify_stage3_failure, dumps
  （中身は 1 文字も変えていない。配線だけに要る compare_rows / compare_rows_v2 / tied_merged_adduct_groups などは写さない）
新しく足したもの: シャードの割り振り（3 カーネル × 2 シャード）、段 1 の env（PYTHONHASHSEED=0）、時間の見込み（E1・E2）、
シャードの出力の点検、族の覆いの点検。

作者の手順（TC README §2.3）:
  段 1 simulate_v1ctx.py（seed 21、folds np,nplib,syn,plusk、regimes c1,c2,c3、6 シャード）
  段 2 build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet
  段 3 train_v4_ranker.py --fams derivation,frag2,analog_struct,model_views,fragnet --only v4b_only.txt
       --rounds 500 --lr 0.03 --seeds 0,1,2,3 --threads 12
版 1a: 段 1 のエンジンのバンクを自前 A′（TC 06 既定、np,nplib,syn,plusk,twin を学習から外す）にする。それ以外は作者のまま。
"""
import hashlib
import json

# ---- 99734ee:scripts/train/v4b_retrain.py から写した部分（ここから） ----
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
# ---- 写した部分（ここまで） ----


# ---- シャードの割り振り（3 カーネル × 2 シャード同時） ----
NSHARD = 6                                   # 作者と同じ（launch_sim1x.sh の NSHARD 既定）
SHARD_PLAN = ((0, 1), (2, 3), (4, 5))        # カーネル k → シャード (2k, 2k+1)
SHARD_GPU = (0, 1)                           # カーネルの中の 1 本目 → GPU 0、2 本目 → GPU 1
STAGE1_HASHSEED = "0"                        # #317 7248063565 §5 の推奨で決定（結果の前、issuecomment-7250613655 (iii)）
# 作者の記録（v1fe_sim1x/log_*.txt）の構造数 892×4＋891×2。カーネルの中で split から数え直して照合する
EXPECTED_SHARD_STRUCTS = (892, 892, 892, 892, 891, 891)
TOTAL_STRUCTS = 5350
TOTAL_QUERIES = 15701                        # 作者の記録（TC fe_v4/after_sim1x_d2.log）


def shard_sids(sorted_sids, shard, nshard=NSHARD):
    """simulate_v1ctx.py 146〜147 行と同じ間引き（sids は fold で選んで昇順にしたもの）。"""
    return list(sorted_sids)[shard::nshard]


def check_cover(sorted_sids, plan=SHARD_PLAN, nshard=NSHARD):
    """割り振りが全構造をちょうど 1 回ずつ覆うか。戻り値 dict(ok, n, n_assigned, dup, missing, per_kernel, per_shard)。"""
    shards = [s for ks in plan for s in ks]
    seen = {}
    per_shard = {}
    for s in shards:
        got = shard_sids(sorted_sids, s, nshard)
        per_shard[s] = len(got)
        for x in got:
            seen[x] = seen.get(x, 0) + 1
    allv = list(sorted_sids)
    dup = sorted(x for x, c in seen.items() if c > 1)
    missing = sorted(set(allv) - set(seen))
    ok = (sorted(shards) == list(range(nshard)) and not dup and not missing and len(set(allv)) == len(allv)
          and sum(per_shard.values()) == len(allv))
    return dict(ok=bool(ok), n=len(allv), n_assigned=sum(per_shard.values()), dup=dup[:20], n_dup=len(dup),
                missing=missing[:20], n_missing=len(missing), per_shard=per_shard,
                per_kernel=[sum(per_shard[s] for s in ks) for ks in plan])


def shard_args(shard, nshard=NSHARD):
    return ["--shard", str(int(shard)), "--nshard", str(int(nshard))]


def stage1_env(base_env, tc_env, gpu, hashseed=STAGE1_HASHSEED):
    """段 1 の子プロセスの env: 作者の TC_ENV ＋ GPU 1 枚 ＋ PYTHONHASHSEED（版 1a で固定）。"""
    env = dict(base_env)
    env.update(tc_env)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONHASHSEED"] = str(hashseed)
    return env


# ---- 時間の見込み（T4、式は結果の前に固定: #317 issuecomment-7250613655） ----
E1_TOTAL_H = (12.1, 13.3)       # #317 の記録（#88 試走 2、s = 1.199–1.316、3 カーネル × 2 シャード同時の合計）
WIRING_STAGE1_S = 895.0         # 配線 v1 の段 1 の実測（40 構造、準備の時間を含む）
WIRING_STRUCTS = 40
FIXED_S = 72.7 + 8.1            # 配線 v2: 照合まで 72.7 s（verify の step 時刻）＋ parity 8.1 s（81.1 − 73.0）
STAGE2_S_PER_QUERY = 62.3 / 200  # 配線 v2: 段 2 の 62.3 s ÷ 200 照会（--procs 3）
STAGE2_WAIT_S = 65.0            # build_feats は書いてから 60 秒以内の ctx を飛ばすので待つ
KERNEL_LIMIT_H = 11.0           # Kaggle の 12 h に 1 h の余り


def kernel_estimate(n_structs, n_kernels=len(SHARD_PLAN)):
    """1 カーネルの見込み（h）。E1 = E1 の上の端 ÷ カーネルの数、E2 = 895 s ÷ 40 × 構造数 ÷ 2（2 シャード同時）。
    段 1 = max(E1, E2)。合計 = 段 1 ＋ 固定 ＋ 段 2（照会の見込み = 15,701 × 構造数 ÷ 5,350）。"""
    e1 = E1_TOTAL_H[1] / n_kernels
    e2 = WIRING_STAGE1_S / WIRING_STRUCTS * n_structs / 2 / 3600
    q = TOTAL_QUERIES * n_structs / TOTAL_STRUCTS
    s2 = (STAGE2_S_PER_QUERY * q + STAGE2_WAIT_S) / 3600
    fx = FIXED_S / 3600
    st1 = max(e1, e2)
    return dict(n_structs=int(n_structs), e1_h=round(e1, 3), e2_h=round(e2, 3), stage1_h=round(st1, 3),
                stage2_h=round(s2, 3), fixed_h=round(fx, 3), total_h=round(st1 + s2 + fx, 3),
                within_limit=bool(st1 + s2 + fx <= KERNEL_LIMIT_H))


def plan_estimate(per_kernel_structs=None):
    """3 カーネルの見込み。push は 2 本 → 1 本目が終わってから 3 本目（同時 2 本の上限）。
    stage1_upper_h = max(E1 の上の端, E2 の合計)（計画の「段 1 の上限」）、quota_need_h = 各カーネルの合計の和（段 2・固定を含む）。"""
    if per_kernel_structs is None:
        per_kernel_structs = [sum(EXPECTED_SHARD_STRUCTS[s] for s in ks) for ks in SHARD_PLAN]
    ks = [kernel_estimate(n, len(per_kernel_structs)) for n in per_kernel_structs]
    t = [k["total_h"] for k in ks]
    e2_sum = sum(k["e2_h"] for k in ks)
    stage1_upper = max(E1_TOTAL_H[1], e2_sum)
    first_end = min(t[0], t[1])
    wall = max(max(t[0], t[1]), first_end + t[2])
    return dict(kernels=ks, e2_sum_h=round(e2_sum, 3), stage1_upper_h=round(stage1_upper, 3),
                quota_need_h=round(sum(t), 3), quota_gate_h=round(max(stage1_upper, sum(t)) + 1.0, 3),
                wall_h=round(wall, 3), third_push_after_h=round(first_end, 3),
                all_within_limit=all(k["within_limit"] for k in ks))


# ---- 出力の点検（段 1 のシャード、段 3 の前の族の覆い） ----
def check_shard_output(meta, done_sids, expected_sids, shard):
    """シャードの段 1 の出力が全構造を処理したか。meta: rows_<s>_meta.parquet（DataFrame）、done_sids: done ファイルの sid。
    構造によっては照会が 0 件（正解がプールに無い・ライブラリが無い）なので、構造の数は done ファイルで見る。"""
    exp = set(int(x) for x in expected_sids)
    done = [int(x) for x in done_sids]
    out = dict(shard=int(shard), n_expected=len(exp), n_done=len(set(done)), n_done_lines=len(done),
               n_queries=int(len(meta)), n_structs_with_queries=int(meta.sid.nunique()) if len(meta) else 0)
    out["done_equal_expected"] = set(done) == exp
    out["meta_sids_subset"] = bool(set(int(s) for s in meta.sid.unique()) <= exp) if len(meta) else True
    out["shard_col_ok"] = bool((meta["shard"] == int(shard)).all()) if len(meta) else True
    out["gid_unique"] = bool(meta.gid.is_unique) if len(meta) else True
    out["regime"] = {str(k): int(v) for k, v in meta.regime.value_counts().items()} if len(meta) else {}
    out["fold"] = {str(k): int(v) for k, v in meta.fold.value_counts().items()} if len(meta) else {}
    out["ok"] = bool(out["done_equal_expected"] and out["meta_sids_subset"] and out["shard_col_ok"] and out["gid_unique"]
                     and len(meta) > 0)
    return out


def check_family_cover(meta_ugs, fam_ugs):
    """段 3 の前: すべての群（ug）が各族にあるか。train_v4_ranker.py は族の ug の積集合に無い群を黙って落とすので、
    欠けがあれば止める。fam_ugs: {fam: set(ug)}。"""
    mu = set(int(u) for u in meta_ugs)
    per = {}
    for f, us in fam_ugs.items():
        us = set(int(u) for u in us)
        per[f] = dict(n=len(us), missing=len(mu - us), extra=len(us - mu))
    ok = bool(per) and all(v["missing"] == 0 and v["extra"] == 0 for v in per.values())
    return dict(ok=ok, n_groups=len(mu), per_family=per)


def sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()
