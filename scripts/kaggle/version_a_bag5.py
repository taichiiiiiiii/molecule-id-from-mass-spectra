#!/usr/bin/env python3
"""
Issue #320: 版 A（#308、81 列）の 5 組のバギングの分岐（bag5）。既定の提出の形は fold 0 の 1 本のまま（version_a.py）。

モデルの組 k（FPNet fold k と天然物らしさのモデル fold k、k = 0〜4）ごとに、#308 と同じ段（base = e2e_timing.py →
GLACIER → N1 → rank_a）を 1 本の流れとして <out>/flow<k>/ に流し、最後に 5 本の上位 25 を 1 つにまとめる（#320 に固定）:
  まとめ方  5 本の上位 25（cand_key で重複を除いた後）の候補の和集合で、分子の中の順位の平均（その流れの 25 位以内に
            無い候補は 26 位）。同点は fold 0 の流れの順位（無ければ 26）、次に cand_key の昇順。SMILES はその鍵が
            現れる一番小さい k の流れのもの。上位 25 を出す
埋め込みの既存の .py は変えない（変えると fold0 のノートがバイト一致しない）。流れ k の前に、ノートの中の配置のリンク
data/ext/foldsafe/fpnet_fold0.pt と outputs/local_eval/np_likeness/model_fold0.txt を fold k のファイルに張り替える
（リンクでないものは張り替えずに止める。sha256 は FPNET_SHA・NP_SHA に固定）。表の model_fold・np_model_fold の列は 0 の
まま（ID の列でランカーの特徴ではない）なので、実際に使ったモデルは流れごとの記録の sha256 で示す。

- 流れ 0 が終わった時点で <out>/submission.csv を流れ 0 の結果で置き換え、5 本すべて終われば、まとめたもので置き換える
  （どちらも tmp → mrr25.validate_submission → os.replace）
- GLACIER の予測は (smiles, adduct, instr, ce) だけで決まるので、流れの間で <out>/gl_memo.pkl に使い回す（新しく予測
  するのは和集合の分だけ）。N1 の参照の library のキャッシュ（test に依らない）は <out>/nbr_cache を共有する
- --skip-glacier（時間測定用、#320 の Kaggle CPU のカーネル）: GLACIER の予測の行は作って和集合の本数を数えるが、予測と
  15 列は作らない（has_gl = 0、他は NaN で形だけ通す。この出力は何にも使わない）。外挿は #320 に固定した式

    python scripts/kaggle/version_a_bag5.py --test <test.parquet> --sample <sample_submission.csv> \\
        --ranker64 <ranker_submit.txt> --features64 <features.json> --ranker-a <ranker_version_a.txt> \\
        --features-a <features_version_a.json> --np-dir <np_model_fold{k}.txt の dir> --out-dir <dir> \\
        [--t0 <epoch>] [--deadline <epoch>] [--device cuda] [--limit N] [--skip-glacier] [--gl-pkg ..] [--gl-site ..]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ("scripts/local_eval", "scripts/features", "scripts/ranker", "scripts/validate", "scripts/bench",
           "scripts/kaggle"):
    sys.path.insert(0, str(ROOT / _p))

import version_a as VA  # noqa: E402

NAME = VA.NAME
K = VA.K
ABSENT = K + 1                     # 25 位以内に無い候補の順位
N_FLOWS = 5
TARGET_N = 400                     # 外挿の分子の数（#320）
GL_MS_PER_JOB = 10.094             # #302 の版 4（T4）の ms/本
GL_FIXED_SECS = 29.67              # #302 の版 4 の固定費（子のプロセス 1 回）
FP_LINK = "data/ext/foldsafe/fpnet_fold0.pt"
NP_LINK = "outputs/local_eval/np_likeness/model_fold0.txt"
NP_NAME = "np_model_fold{k}.txt"
FPNET_SHA = {0: "ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0",
             1: "1739d5683fa94fd73fe3b37db98ac364cb5dfdc22ad5bea9789be9c48d7cadc4",
             2: "257062cb6ece333226027de6e313792e7b364517adf42a05e0df950b8e27bbe2",
             3: "ac61125ef34415d857d58a115e017e0af2aede044e3a5d524029dd1364cbd58c",
             4: "ad0b2a43343287f7deb4334c4ad766e8aa236d7f0bbeb91e3702910ee49aabe7"}
NP_SHA = {0: "fc3cf78fb451faf24cece28446cbb47690bc7ad5665c71db6ea9c137a409dd93",
          1: "ef87e32222af06c9a30245d21b2088da71e2c4e231573f3c44d772052f8db1ad",
          2: "3fc3ee73e007f20f1fcc432795b48fddaf4d0de7c5195b3a5dca2b5bef983092",
          3: "ece562ea220eec85cb4cc2556361c2e709e076aa850004ff093d28a4bafbe55f",
          4: "88566d03599abebd45ffabb93746967014dfb7d5495bf6f1d3a024d46a284823"}
Deadline = VA.Deadline
tag = VA.tag
sha256_file = VA.sha256_file


# ---------------------------------------------------------------- まとめ方（純粋な関数、テストあり）
def combine(flows: list, k: int = K, absent: int = ABSENT) -> list:
    """flows[i] = 流れ i の上位の [(cand_key, smiles), ...]（順位の順、鍵は重複なし）。#320 に固定したまとめ方で
    上位 k の [(cand_key, smiles)] を返す。flows[0] が fold 0 の流れ（同点の 1 つ目の決め手）。"""
    assert len(flows) >= 1
    pos, smi = [], {}
    for f in flows:
        f = list(f)[:k]
        keys = [key for key, _s in f]
        assert len(set(keys)) == len(keys), "流れの中で鍵が重複している"
        pos.append({key: r for r, key in enumerate(keys, 1)})
        for key, s in f:
            smi.setdefault(key, s)

    def sort_key(key):
        return (sum(p.get(key, absent) for p in pos), pos[0].get(key, absent), key)
    out, seen = [], set()
    for key in sorted(smi, key=sort_key):
        if smi[key] in seen:          # 違う鍵で同じ SMILES（起きない想定）。後のものを飛ばす
            continue
        seen.add(smi[key])
        out.append((key, smi[key]))
        if len(out) >= k:
            break
    return out


def mean_ranks(flows: list, k: int = K, absent: int = ABSENT) -> dict:
    """記録用: 鍵ごとの順位の平均。"""
    pos = [{key: r for r, (key, _s) in enumerate(list(f)[:k], 1)} for f in flows]
    keys = {key for p in pos for key in p}
    return {key: sum(p.get(key, absent) for p in pos) / len(pos) for key in keys}


def ranked_key_lists(oof, k: int = K) -> dict:
    """evaluate.ranked_lists と同じ並べ方（score の降順、同点は row の順、cand_key で重複を除く）で [(key, smiles)]。"""
    d = oof.sort_values(["set", "molecule_id", "score", "row"], ascending=[True, True, False, True], kind="mergesort")
    out = {}
    for (_s, mid), g in d.groupby(["set", "molecule_id"], sort=False):
        seen, lst = set(), []
        for key, s in zip(g["cand_key"], g["cand_smiles"]):
            if key in seen:
                continue
            seen.add(key)
            lst.append((str(key), str(s)))
            if len(lst) >= k:
                break
        out[str(mid)] = lst
    return out


def write_checked(rows: dict, ids: list, out_csv: Path) -> dict:
    """rows[id] = SMILES の並び（空なら CCO）。tmp → validate_submission → os.replace。"""
    from mrr25 import validate_submission
    tmp = out_csv.with_name(out_csv.name + ".tmp")
    n_fb = 0
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for m in ids:
            lst = list(rows.get(m) or [])[:K]
            if not lst:
                lst, n_fb = [VA.FALLBACK], n_fb + 1
            w.writerow([m, ";".join(lst)])
    with open(tmp, newline="") as f:
        got = validate_submission(list(csv.reader(f)), expected_ids=set(ids))
    n_c = [len(v) for v in got.values()]
    assert len(got) == len(ids) and min(n_c) >= 1 and max(n_c) <= K
    os.replace(tmp, out_csv)
    return dict(fallback_cco=n_fb, n_cand_min=min(n_c), n_cand_max=max(n_c), sha256=sha256_file(out_csv))


def read_submission(p: Path) -> dict:
    with open(p, newline="") as f:
        r = list(csv.reader(f))
    return {row[0]: row[1].split(";") for row in r[1:]}


# ---------------------------------------------------------------- 外挿（#320 に固定）
def extrapolate(wall_secs: float, n_mols: int, n_union_jobs: int, n_children: int = N_FLOWS) -> dict:
    """非 GLACIER = W × 400/n × 1.24。GLACIER = (U × 400/n × 10.094 ms ＋ 29.67 s × 子の数) × 1.24。"""
    assert n_mols > 0
    f = TARGET_N / n_mols
    non_gl = wall_secs * f * VA.SPEC_RATIO
    gl = (n_union_jobs * f * GL_MS_PER_JOB / 1000.0 + GL_FIXED_SECS * n_children) * VA.SPEC_RATIO
    total = non_gl + gl
    return dict(wall_secs=round(wall_secs, 1), n_molecules=n_mols, factor=round(f, 4), n_union_jobs=n_union_jobs,
                spec_ratio=VA.SPEC_RATIO, non_glacier=round(non_gl, 1), glacier=round(gl, 1), total=round(total, 1),
                gate=VA.GATE, limit=VA.LIMIT, margin_to_gate=round(VA.GATE - total, 1), verdict=VA.verdict_of(total))


# ---------------------------------------------------------------- リンクの張り替え
def relink(root: Path, k: int, fp_dir: Path, np_dir: Path) -> dict:
    """fold0 の場所のリンクを fold k のファイルへ（sha256 を確かめてから、tmp のリンク → os.replace）。"""
    rec = {}
    for name, link, src, exp in (("fpnet", root / FP_LINK, fp_dir / f"fpnet_fold{k}.pt", FPNET_SHA[k]),
                                 ("np", root / NP_LINK, np_dir / NP_NAME.format(k=k), NP_SHA[k])):
        if not link.is_symlink():
            raise RuntimeError(f"{link} がリンクでない（張り替えない）")
        got = sha256_file(src)
        if got != exp:
            raise RuntimeError(f"{src} の sha256 {got} が fold {k} の {exp} と違う")
        tmp = link.with_name(link.name + ".bag5_tmp")
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        os.symlink(src, tmp)
        os.replace(tmp, link)
        assert Path(os.readlink(link)) == src and sha256_file(link) == exp
        rec[name] = dict(src=str(src), sha256=got)
    return rec


def job_keys(jobs) -> set:
    """glacier_l60.run_shards が predict_fn に渡すのと同じ鍵 (smiles, adduct, instr, ce)。"""
    return set(zip(jobs.smiles.astype(str), jobs.adduct.astype(str), jobs.instr.astype(str), jobs.ce.astype(float)))


# ---------------------------------------------------------------- GLACIER の予測（子のプロセス、使い回しつき）
def memo_fn(fn, memo: dict, counter: dict):
    """fn(keys) を、memo に無い鍵だけで呼ぶ。fn が上限で止まれば（finished = False）その stats をそのまま返す。"""
    import numpy as np

    def g(keys):
        new = [x for x in dict.fromkeys(keys) if x not in memo]
        stats = {}
        if new:
            p, fl, stats = fn(new)
            if stats.get("finished", True) is False:
                return [None] * len(keys), np.zeros(len(keys), np.int8), stats
            for x, pp, ff in zip(new, p, fl):
                memo[x] = (pp, int(ff))
        counter["n_new"] = counter.get("n_new", 0) + len(new)
        counter["n_keys"] = counter.get("n_keys", 0) + len(keys)
        preds = [memo[x][0] for x in keys]
        fail = np.array([memo[x][1] for x in keys], np.int8)
        return preds, fail, dict(stats, n_new=len(new), n_keys=len(keys))
    return g


def gl_child(a) -> int:
    """<out>/glacier/<part>/jobs_in.parquet を、memo（--gl-memo）を使い回して予測する。rc 0 完了、2 上限。"""
    import pandas as pd
    import e2e_timing_v3 as V3
    import e2e_timing_v4 as V4
    import glacier_l60 as GL
    t0 = time.time()
    gl_root = Path(a.out_dir) / "glacier"
    gpu = V4.require_device(a.device)
    pkg = Path(a.gl_pkg) if a.gl_pkg else V3.find_glacier_pkg()
    sys.path.insert(0, str(pkg))
    import gl_runner as GR

    def log(*x):
        print(time.strftime("%H:%M:%S"), *x, flush=True)
    if a.gl_install:
        GR.install_site(GR.find_wheels(str(pkg), a.gl_wheels), str(a.gl_site), log)
    fn = GL.make_predict_fn(pkg, Path(a.gl_site), os.cpu_count() or 1, log, device=a.device,
                            deadline=a.deadline if a.deadline else float("inf"))
    t_load = round(time.time() - t0, 2)
    mp = Path(a.gl_memo)
    memo = pickle.loads(mp.read_bytes()) if mp.is_file() else {}
    n_memo0 = len(memo)
    counter: dict = {}
    parts = {}
    for part in ("pool", "tier"):
        j = pd.read_parquet(gl_root / part / "jobs_in.parquet")
        parts[part] = dict(jobs=j, n_L=None, n_mols_no_cov=None)
    try:
        prec = VA.predict_parts(gl_root, parts, memo_fn(fn, memo, counter), log)
    except Deadline as e:
        print("TAG " + json.dumps(dict(stage="gl_child_stopped", error=repr(e))), flush=True)
        return 2
    tmp = mp.with_name(mp.name + ".tmp")
    tmp.write_bytes(pickle.dumps(memo, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, mp)
    try:
        import rdkit
        rd = rdkit.__version__
    except ImportError:
        rd = None
    rec = dict(gpu=gpu, pkg=str(pkg), install_load_secs=t_load, parts=prec, rdkit=rd, n_memo_before=n_memo0,
               n_memo_after=len(memo), n_new=counter.get("n_new", 0), n_keys=counter.get("n_keys", 0),
               secs=round(time.time() - t0, 2))
    (gl_root / "gl_child.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- 1 本の流れ
def stream(cmd, log_path: Path) -> int:
    with open(log_path, "w") as lg:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            lg.write(line)
        return p.wait()


def run_flow(a, k: int, out: Path, fp_dir: Path, union: set, check_deadline) -> tuple[dict, dict]:
    """流れ k。戻り値 = (記録, 分子ごとの [(key, smiles)])。"""
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    fd = out / f"flow{k}"
    if fd.exists():
        shutil.rmtree(fd)
    fd.mkdir(parents=True)
    rec: dict = dict(k=k, stages={})
    ts = time.time()
    rec["models"] = relink(ROOT, k, fp_dir, Path(a.np_dir))
    rec["stages"]["relink"] = round(time.time() - ts, 2)
    # base（#288 の段そのまま）
    check_deadline(f"flow{k}.base")
    ts = time.time()
    cmd = [sys.executable, "-u", "scripts/kaggle/e2e_timing.py", "--test", str(a.test), "--sample", str(a.sample),
           "--ranker", str(a.ranker64), "--features", str(a.features64), "--out-dir", str(fd / "base"),
           "--pubchem-workers", str(a.pubchem_workers), "--pubchem-check", "0"]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    rc = stream(cmd, fd / "base.log")
    if rc != 0:
        raise RuntimeError(f"flow{k} の base（e2e_timing.py）が rc {rc}")
    bt = json.loads((fd / "base/timing.json").read_text())
    rec["stages"]["base"] = round(time.time() - ts, 2)
    rec["base"] = dict(stages=bt["stages"], n_molecules=bt["n_molecules"], table_rows=bt["table_rows"],
                       submission64_sha256=bt["submission_sha256"])
    ed = ROOT / f"outputs/local_eval/{NAME}"
    tab_p = ed / "features.parquet"
    tab = pd.concat([pd.read_parquet(tab_p), pd.read_parquet(ed / "parts_cc" / f"{NAME}.parquet")], axis=1)
    rec["features_sha256"] = sha256_file(tab_p)
    ids = [str(x) for x in pd.read_csv(ROOT / f"data/holdouts/{NAME}/sample_submission.csv").molecule_id]
    # glacier
    check_deadline(f"flow{k}.glacier")
    ts = time.time()
    jobs = VA.build_gl_jobs(tab[VA.TAB_COLS])
    keys_k = set().union(*(job_keys(d["jobs"]) for d in jobs.values()))
    n_before = len(union)
    union |= keys_k
    rec["gl_keys"] = dict(n_jobs=int(sum(len(d["jobs"]) for d in jobs.values())), n_keys=len(keys_k),
                          n_new_in_union=len(union) - n_before, n_union=len(union))
    if a.skip_glacier:
        for c in VA.GL_COLS:
            tab[c] = 0 if c == "has_gl" else np.nan
        rec["glacier"] = "skipped（時間測定用。has_gl = 0・他は NaN）"
    else:
        gl_root = fd / "glacier"
        for part, d in jobs.items():
            (gl_root / part).mkdir(parents=True, exist_ok=True)
            d["jobs"].to_parquet(gl_root / part / "jobs_in.parquet", index=False)
        site_ready = Path(a.gl_site).is_dir() and k > 0
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--gl-child", "--out-dir", str(fd),
               "--device", a.device, "--deadline", str(a.deadline), "--gl-site", str(a.gl_site),
               "--gl-memo", str(out / "gl_memo.pkl")]
        cmd += ([f"--gl-pkg={a.gl_pkg}"] if a.gl_pkg else []) + ([f"--gl-wheels={a.gl_wheels}"] if a.gl_wheels else []) \
            + ([] if a.gl_install and not site_ready else ["--no-gl-install"])
        rc = stream(cmd, fd / "glacier.log")
        if rc == 2:
            raise Deadline(f"flow{k} の GLACIER の予測が上限の時刻で止まった")
        if rc != 0:
            raise RuntimeError(f"flow{k} の GLACIER の子のプロセスが rc {rc}")
        child = json.loads((gl_root / "gl_child.json").read_text())
        tab, mrec = VA.add_gl_columns(tab, NAME, gl_root, fd)
        if not a.keep_work:
            for part in jobs:
                shutil.rmtree(gl_root / part / "shards", ignore_errors=True)
        rec["glacier"] = dict(child={x: child.get(x) for x in ("gpu", "install_load_secs", "rdkit", "n_memo_before",
                                                              "n_memo_after", "n_new", "n_keys", "secs")},
                              n_has_gl1=mrec.get("n_has_gl1"), n_has_gl0=mrec.get("n_has_gl0"))
    rec["stages"]["glacier"] = round(time.time() - ts, 2)
    # n1（参照の library のキャッシュは流れの間で共有）
    check_deadline(f"flow{k}.n1")
    ts = time.time()
    (out / "nbr_cache").mkdir(parents=True, exist_ok=True)
    os.symlink(out / "nbr_cache", fd / "nbr_cache")
    tab, nrec = VA.add_n1_columns(tab, NAME, tab_p, fd)
    rec["stages"]["n1"] = round(time.time() - ts, 2)
    rec["n1"] = dict(n_rows=nrec["n_rows"], n_nan=nrec["n_nan"], check=nrec["check"])
    # rank_a（#308 と同じ関数）＋ 鍵つきの並び（CSV と一致を確かめる）
    check_deadline(f"flow{k}.rank_a")
    ts = time.time()
    rrec = VA.rank_and_write(tab, Path(a.ranker_a), Path(a.features_a), ids, fd / "submission.csv")
    feats = tuple(json.loads(Path(a.features_a).read_text()))
    bst = lgb.Booster(model_file=str(a.ranker_a))
    oof = tab[["set", "molecule_id", "cand_key", "cand_smiles"]].copy()
    oof.insert(0, "row", np.arange(len(tab)))
    oof["score"] = bst.predict(tab[list(feats)].to_numpy(np.float64))
    lists = ranked_key_lists(oof, K)
    sub = read_submission(fd / "submission.csv")
    for m in ids:
        want = [s for _k, s in lists.get(m, [])] or [VA.FALLBACK]
        assert sub[m] == want, f"flow{k} の鍵つきの並びが rank_a の CSV と違う（{m}）"
    (fd / "ranked_keys.json").write_text(json.dumps(lists, ensure_ascii=False))
    rec["stages"]["rank_a"] = round(time.time() - ts, 2)
    rec["rank_a"] = rrec
    return rec, lists


# ---------------------------------------------------------------- 全体
def run(a) -> dict:
    import pandas as pd
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = a.t0 or time.time()
    rep = dict(issue=320, models="bag5", t0=t0, deadline=a.deadline, device=a.device, limit=a.limit,
               skip_glacier=bool(a.skip_glacier), cpu_count=os.cpu_count(), python=sys.version.split()[0],
               code_commit=os.environ.get("CASMI_CODE_COMMIT"), flows={}, completed=[], submission=None,
               stopped_at=None, error=None)
    tp = out / "version_a_bag5_timing.json"

    def save():
        rep["wall_from_t0"] = round(time.time() - t0, 1)
        tmp = tp.with_name(tp.name + ".tmp")
        tmp.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
        os.replace(tmp, tp)

    def check_deadline(stage):
        if a.deadline and time.time() > a.deadline:
            raise Deadline(f"{stage} の前に上限の時刻を過ぎた")

    fp_link = ROOT / FP_LINK
    if not fp_link.is_symlink():
        raise RuntimeError(f"{fp_link} がリンクでない（bag5 はリンクを張り替えて流す）")
    fp0_src = Path(os.readlink(fp_link))
    np0_src = Path(os.readlink(ROOT / NP_LINK))
    fp_dir = Path(a.fp_dir) if a.fp_dir else fp0_src.parent
    rep["fp_dir"], rep["np_dir"] = str(fp_dir), str(a.np_dir)
    save()
    union: set = set()
    all_lists: list = []
    cur = "flow0"
    try:
        for k in range(N_FLOWS):
            cur = f"flow{k}"
            ts = time.time()
            rec, lists = run_flow(a, k, out, fp_dir, union, check_deadline)
            rec["secs"] = round(time.time() - ts, 2)
            rep["flows"][str(k)] = rec
            rep["completed"].append(cur)
            all_lists.append(lists)
            if k == 0:      # 流れ 0 の結果（fold0 の版 A と同じ段）をまず提出の形に
                shutil.copy(out / "flow0/submission.csv", out / "submission.csv.flow0")
                os.replace(out / "submission.csv.flow0", out / "submission.csv")
                rep["submission"] = "flow0"
            save()
            tag(cur, secs=rec["secs"], wall_from_t0=rep["wall_from_t0"], n_union=len(union))
        cur = "combine"
        check_deadline(cur)
        ts = time.time()
        ids = [str(x) for x in pd.read_csv(ROOT / f"data/holdouts/{NAME}/sample_submission.csv").molecule_id]
        rows, n_union_c, n_top1_same, n_set_same = {}, [], 0, 0
        comb_keys = {}
        for m in ids:
            fl = [lst.get(m, []) for lst in all_lists]
            c = combine(fl)
            comb_keys[m] = c
            rows[m] = [s for _k, s in c]
            n_union_c.append(len({key for f in fl for key, _s in f}))
            if c and fl[0] and c[0][0] == fl[0][0][0]:
                n_top1_same += 1
            if {key for key, _s in c} == {key for key, _s in fl[0]}:
                n_set_same += 1
        wrec = write_checked(rows, ids, out / "submission.csv")
        (out / "combined_keys.json").write_text(json.dumps(comb_keys, ensure_ascii=False))
        rep["submission"] = "bag5"
        rep["combine"] = dict(secs=round(time.time() - ts, 2), **wrec, n_molecules=len(ids),
                              union_size_min=min(n_union_c), union_size_max=max(n_union_c),
                              union_size_mean=round(sum(n_union_c) / len(n_union_c), 2),
                              top1_same_as_flow0=n_top1_same, top25_set_same_as_flow0=n_set_same)
        rep["completed"].append(cur)
        wall = time.time() - t0
        n_mols = rep["flows"]["0"]["base"]["n_molecules"]
        rep["gl_union_jobs"] = len(union)
        if a.skip_glacier:
            rep["extrapolation"] = extrapolate(wall, n_mols, len(union))
        else:
            rep["judge"] = VA.judge(wall)
        save()
        tag("verdict", **(rep.get("extrapolation") or rep.get("judge")))
        return rep
    except Deadline as e:
        rep["stopped_at"], rep["error"] = cur, repr(e)
        save()
        tag("stopped", at=cur, error=repr(e), wall_from_t0=rep["wall_from_t0"], submission=rep["submission"])
        raise
    except Exception as e:
        rep["error"] = f"{cur}: {e!r}"[:2000]
        save()
        tag("error", at=cur, error=rep["error"], submission=rep["submission"])
        raise
    finally:
        # リンクを fold 0 に戻す（ノートの中の配置を元のままに）
        for link, src in ((ROOT / FP_LINK, fp0_src), (ROOT / NP_LINK, np0_src)):
            if link.is_symlink() and Path(os.readlink(link)) != src:
                tmp = link.with_name(link.name + ".bag5_tmp")
                if tmp.is_symlink() or tmp.exists():
                    tmp.unlink()
                os.symlink(src, tmp)
                os.replace(tmp, link)
        if not a.keep_work:
            shutil.rmtree(out / "nbr_cache", ignore_errors=True)
            (out / "gl_memo.pkl").unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for x in ("test", "sample", "ranker64", "features64", "ranker_a", "features_a"):
        ap.add_argument("--" + x.replace("_", "-"), type=Path)
    ap.add_argument("--np-dir", type=Path, help="np_model_fold{k}.txt（k = 0〜4）の dir")
    ap.add_argument("--fp-dir", type=Path, default=None, help="既定: fold0 のリンクの先の dir")
    ap.add_argument("--gl-child", action="store_true", help="内部用: GLACIER の予測だけを行う子のプロセス")
    ap.add_argument("--gl-memo", default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-glacier", action="store_true", help="時間測定用: GLACIER の予測と 15 列を作らない")
    ap.add_argument("--pubchem-workers", default="auto")
    ap.add_argument("--gl-pkg", default=None)
    ap.add_argument("--gl-site", default="/kaggle/working/gl_site")
    ap.add_argument("--gl-wheels", default=None)
    ap.add_argument("--no-gl-install", dest="gl_install", action="store_false")
    ap.add_argument("--keep-work", action="store_true")
    a = ap.parse_args(argv)
    if a.gl_child:
        return gl_child(a)
    miss = [x for x in ("test", "sample", "ranker64", "features64", "ranker_a", "features_a", "np_dir")
            if getattr(a, x) is None]
    if miss:
        ap.error(f"必要な引数が無い: {miss}")
    try:
        run(a)
    except Deadline:
        return 2
    except Exception:
        import traceback
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
