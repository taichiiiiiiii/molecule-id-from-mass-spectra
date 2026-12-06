#!/usr/bin/env python3
"""#317 版 1 の段 3（v4b LightGBM 4 本）を、照会 fold CV の対照と同じ道で、fold を分けずに全照会の行で学習する。

    python scripts/train/v1_ranker_full.py --rows <rows_0.npz> <rows_1.npz> <rows_2.npz> <rows_3.npz> \
        --family-dir outputs/local_eval/s3local_fams --out outputs/local_eval/v1_ranker_full \
        [--expect-load-hashes <EQCHECK の control の hashes の JSON>]

学習の道（対照 = s3_1fold.py・s3ownsc_judge.py の照会 fold CV と同じ。変えるのは「fold で分けない」ことだけ）:
- ハイパラ: ranker_query_fold_cv.load_v4b_hparams（ranker_v4b.json の sha256 と params・rounds 500・seeds 0〜3 を assert）。
  変えるのは num_threads 12 -> 4 だけ（共用 Mac の資源の決まり。時間にだけ効く）。
- 族と列: ranker_v4b.json の fams（5 族）と only、並びが ranker_v4b.json の features（160 列）と一致することを assert。
- 行: ranker_query_fold_cv.load_rows。load_family だけを 1 ファイル 1 回読みの load_family_once に差し替える（値は同じ。
  元の load_family は群ごとに z["F"] を展開し直してメモリが膨らむ）。load_family_once の写し元（同じ本体）:
    workspace/casmi_daily/pollers/s3local/s3_1fold.py   sha256 9bab4b4685ec2c98d1da17792874178eb72924670f44b3870cd84a3e2ade8372
    workspace/casmi_daily/pollers/s3ownsc/s3ownsc_judge.py sha256 2e84108b237bf01f629471c64e39cc88722cee53fedc957c3821beb3a9091bbd
  等しさは tests/test_v1_ranker_full.py（合成の npz で元の関数と一致）と、本番の冒頭の equal_check（族ごとに最初と最後の npz）。
- 学習に使う群: 対照の fold の train と同じく has_truth の群だけ（全群のうち正解が 1 行以上ある群）。
- 学習: ranker_query_fold_cv.fit_bag（群の中の並べ替え seed 0 → seed ごとに lgb.train）。本体は呼ぶだけで変えない。
保存の形: TC casmi/ranker.py RankerBag.save と同じ dict（features・params・rounds・boosters = model_to_string() の list）。
提出ノートは pickle.load → RK['features']・RK['boosters'] → lgb.Booster(model_str=…) で読む。
点（rr・MRR）は計算しない（学習の行に正解がある群の点は意味がない）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ranker_query_fold_cv as R  # noqa: E402

THREADS = 4
ORIG_LOAD_FAMILY = R.load_family   # 差し替え前の関数（equal_check の比較相手。main の終わりに戻す）


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_family_once(fdir):
    """R.load_family と同じ戻り値（{ug: F の切り出し}, names）。F をファイルごとに 1 回だけ読む。"""
    d, names = {}, None
    for f in sorted(Path(fdir).glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        nm = [str(x) for x in z["names"]]
        names = names or nm
        assert nm == names, f
        off = np.r_[0, np.cumsum(z["n"])]
        F = z["F"]
        for i, u in enumerate(z["ug"]):
            d[int(u)] = F[off[i]:off[i + 1]]
    return d, names or []


def same_family(a, b):
    (d0, n0), (d1, n1) = a, b
    return n0 == n1 and d0.keys() == d1.keys() and all(
        d0[u].dtype == d1[u].dtype and d0[u].shape == d1[u].shape and np.array_equal(d0[u], d1[u], equal_nan=True)
        for u in d0)


def equal_check(family_dir, fams, orig, tmp_parent):
    """族ごとに最初と最後の npz だけの一時 dir で、元の load_family と load_family_once が同じ値を返すことを確かめる。"""
    import tempfile
    res = {}
    for fam in fams:
        allf = sorted(Path(family_dir, fam).glob("*.npz"))
        files = [allf[0]] + ([allf[-1]] if len(allf) > 1 else [])
        with tempfile.TemporaryDirectory(dir=str(tmp_parent)) as td:
            for f in files:
                (Path(td) / f.name).symlink_to(f.resolve())
            ok = same_family(orig(td), load_family_once(td))
        res[fam] = dict(files=[f.name for f in files], equal=bool(ok))
        assert ok, fam
    return res


def load_hashes(X, y, ug, names, meta):
    """s3ownsc_judge.load_hashes と同じ定義（対照の EQCHECK の値と比べる）。"""
    h = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    return dict(X=h(np.ascontiguousarray(X).tobytes()) + f":{X.dtype}:{X.shape}",
                y=h(np.ascontiguousarray(y).tobytes()) + f":{y.dtype}",
                ug=h(np.ascontiguousarray(ug).tobytes()) + f":{ug.dtype}", names=h(json.dumps(names).encode()),
                meta=h(meta.reset_index().to_csv(index=False).encode()))


def truth_rows(y, ug):
    """has_truth の群の行のマスクと群の数（対照の tr_g = (fold != k) & has_truth の fold を外した版）。"""
    gu, st, en = R.group_bounds(ug)
    has_truth = np.array([y[s:e].max() > 0 for s, e in zip(st, en)])
    return np.repeat(has_truth, en - st), int(len(gu)), int(has_truth.sum())


def train_full(X, y, ug, names, params, rounds, seeds):
    """全行（has_truth の群）で fit_bag。戻り値は booster の list と学習の行マスク。"""
    tr, n_groups, n_truth = truth_rows(y, ug)
    bag = R.fit_bag(X[tr], y[tr], ug[tr], params, rounds, seeds, names)
    return bag, tr, n_groups, n_truth


def bag_dict(boosters, names, params, rounds):
    """TC RankerBag.save と同じ形の dict。"""
    return dict(features=list(names), params=dict(params), rounds=int(rounds),
                boosters=[b.model_to_string() for b in boosters])


def load_like_notebook(path):
    """提出ノート（凍結セル 37）と同じ読み方: pickle.load → RK['features']・RK['boosters'] → Booster(model_str)。"""
    import lightgbm as lgb
    RK = pickle.load(open(path, "rb"))
    assert len(RK["features"]) == 160 and len(RK["boosters"]) == 4, (len(RK["features"]), len(RK["boosters"]))
    return list(RK["features"]), [lgb.Booster(model_str=s) for s in RK["boosters"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--family-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=THREADS)
    ap.add_argument("--n-ctx", type=int, default=92, help="族ごとの ctx の npz の本数（4 シャード = 92）")
    ap.add_argument("--expect-load-hashes", default=None,
                    help="対照の読み込みの hashes（JSON 文字列またはファイル）。読んだ X・y・ug・names・meta がこれと同じことを assert")
    a = ap.parse_args(argv)
    assert a.threads == THREADS, "スレッドは 4 に固定（資源の決まり）"
    import lightgbm as lgb
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    rep = dict(issue=317, started=time.strftime("%F %T"), pid=os.getpid(), script=str(Path(__file__).resolve()),
               script_sha256=sha256_file(__file__), module_sha256=sha256_file(R.__file__),
               versions=dict(python=platform.python_version(), numpy=np.__version__, lightgbm=lgb.__version__),
               platform=platform.platform(), phases={})

    def mark(name, t):
        rep["phases"][name] = round(time.time() - t, 2)
        print(f"{time.strftime('%T')} phase {name} {rep['phases'][name]}s", flush=True)

    t = time.time()
    params, rounds, seeds = R.load_v4b_hparams()
    v4b = json.load(open(R.V4B_JSON))
    fams = list(v4b["fams"])
    only = [x.strip() for x in v4b["only"].split(",") if x.strip()]
    run_params = dict(params); run_params["num_threads"] = a.threads
    rep.update(params_v4b=params, params_run=run_params, rounds=rounds, seeds=list(seeds), fams=fams,
               v4b_json_sha256=sha256_file(R.V4B_JSON), deviation="num_threads 12 -> 4（資源の決まり。時間にだけ効く）",
               rows_inputs={str(p): sha256_file(p) for p in a.rows},
               meta_inputs={str(p).replace(".npz", "_meta.parquet"): sha256_file(str(p).replace(".npz", "_meta.parquet"))
                            for p in a.rows})
    mark("hparams", t)
    t = time.time()
    rep["load_family_equal_check"] = equal_check(a.family_dir, fams, ORIG_LOAD_FAMILY, out)
    mark("equal_check", t)
    try:
        R.load_family = load_family_once
        _train_and_save(a, rep, out, fams, only, v4b, run_params, rounds, seeds, mark, T0, lgb)
    finally:
        R.load_family = ORIG_LOAD_FAMILY


def _train_and_save(a, rep, out, fams, only, v4b, run_params, rounds, seeds, mark, T0, lgb):
    t = time.time()
    rep["family_inputs"] = {f"{fam}/{q.name}": sha256_file(q) for fam in fams
                            for q in sorted(Path(a.family_dir, fam).glob("*.npz"))}
    assert len(rep["family_inputs"]) == a.n_ctx * len(fams), len(rep["family_inputs"])
    X, y, ug, names, meta = R.load_rows(a.rows, a.family_dir, fams, only)
    assert names == list(v4b["features"]), "feature layout differs from ranker_v4b.json features"
    hs = load_hashes(X, y, ug, names, meta)
    rep["load_hashes"] = hs
    if a.expect_load_hashes:
        s = a.expect_load_hashes
        exp = json.load(open(s)) if os.path.exists(s) else json.loads(s)
        assert hs == exp, ("読んだ行が対照と同じでない", hs, exp)
        rep["load_hashes_equal_control"] = True
    rep["n_nonfinite_X"] = int((~np.isfinite(X)).sum())
    mark("load", t)
    t = time.time()
    bag, tr, n_groups, n_truth = train_full(X, y, ug, names, run_params, rounds, seeds)
    rep.update(n_rows=int(len(y)), n_groups=n_groups, n_groups_has_truth=n_truth, train_rows=int(tr.sum()),
               train_pos=int(y[tr].sum()), n_features=len(names))
    mark("fit", t)
    assert len(bag) == len(seeds)
    d = bag_dict(bag, names, run_params, rounds)
    pkl = out / "ranker_v4b.pkl"
    with open(str(pkl) + ".tmp", "wb") as f:
        pickle.dump(d, f)
    os.replace(str(pkl) + ".tmp", pkl)
    side = dict(source="scripts/train/v1_ranker_full.py (#317 版 1)", fams=fams, only=v4b["only"], params=run_params,
                rounds=rounds, seeds=",".join(str(s) for s in seeds), features=list(names),
                train_rows=rep["train_rows"], train_groups=n_truth, v4b_json_sha256=rep["v4b_json_sha256"],
                lightgbm=lgb.__version__)
    (out / "ranker_v4b.json").write_text(json.dumps(side, indent=1, ensure_ascii=False) + "\n")
    # 読み戻し（ノートと同じ読み方）と予測が有限であること（学習の行の先頭シャード 0。点は計算しない）
    t = time.time()
    feats, bs = load_like_notebook(pkl)
    assert feats == list(names)
    sh0 = (ug // 10_000_000) == int(ug.min() // 10_000_000)
    s = np.mean([b.predict(X[sh0], num_threads=a.threads) for b in bs], axis=0)
    rep["predict_shard0_rows"] = int(sh0.sum()); rep["predict_shard0_finite"] = bool(np.isfinite(s).all())
    assert rep["predict_shard0_finite"]
    mark("readback_predict", t)
    rep["ranker_sha256"] = sha256_file(pkl); rep["ranker_bytes"] = pkl.stat().st_size
    rep["wall_s"] = round(time.time() - T0, 2)
    rep["ru_maxrss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rep["finished"] = time.strftime("%F %T"); rep["status"] = "ok"
    p = out / "v1_ranker_full_report.json"
    json.dump(rep, open(str(p) + ".tmp", "w"), indent=1, ensure_ascii=False)
    os.replace(str(p) + ".tmp", p)
    print("V1_RANKER_FULL_DONE", json.dumps({k: rep[k] for k in ("wall_s", "phases", "train_rows", "n_groups_has_truth",
                                                                 "ranker_sha256", "ranker_bytes")}), flush=True)


if __name__ == "__main__":
    main()
