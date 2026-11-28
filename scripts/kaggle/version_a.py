#!/usr/bin/env python3
"""
Issue #308: 版 A（81 列）を提出の形で端から端まで通す（Kaggle GPU T4 のノートの中で実行する。提出はしない）。

段（#308 に push の前に固定。順に実行し、段が終わるたびに <out>/version_a_timing.json を書き直す）:
  base     scripts/kaggle/e2e_timing.py（#288 のノートの段そのまま: prepare・logits・pubchem・qrows・features・cc・rank）。
           rank の 64 列の submission は <out>/base/submission.csv（提出の候補にしない。形と時間の記録だけ）
  glacier  base の表の行から GLACIER の予測の行（glacier_l60.select_rows・build_jobs、pool と tier）→ 予測（device は
           --device、cuda が使えなければ止める）→ add_glacier_match.run_set ＋ glacier_match.relativize_masked で 15 列。
           予測だけは子のプロセス（--gl-child）で行う: GLACIER の site は rdkit を入れ替えるので（gl_runner.setup_env）、
           n1・rank_a の段を動かすこのプロセスに読み込まない
  n1       neighbour_ref.run_set（mode hide_rule。test は何も隠さない）→ add_neighbour_ref.check_part・add_columns で 2 列
  rank_a   81 列のランカー（features_sha256 = exp016）→ cand_key で重複を除いた上位 25 → <out>/submission.csv
           （tmp に書いて mrr25.validate_submission を通してから os.replace。途中で止まれば呼び出し側の fallback のまま）

上限: --deadline（time.time() の値）を段の間で確かめ、過ぎていれば止める（rc 2）。GLACIER の予測は deadline を受け取って
自分で止まる。段の途中の打ち切りは呼び出し側（ノートのセル）が子のプロセスの組を止めて行う。
wall_from_t0 = time.time() − --t0（ノートの最初のセルの開始）。判定 = wall_from_t0 × 1.24 を 16,200 / 32,400 と比べる。

    python scripts/kaggle/version_a.py --test <test.parquet> --sample <sample_submission.csv> \\
        --ranker64 <ranker_submit.txt> --features64 <features.json> \\
        --ranker-a <ranker_version_a.txt> --features-a <features_version_a.json> --out-dir <dir> \\
        [--t0 <epoch>] [--deadline <epoch>] [--device cuda] [--limit N] [--gl-pkg <dir>] [--gl-site <dir>] [--no-gl-install]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ("scripts/local_eval", "scripts/features", "scripts/ranker", "scripts/validate", "scripts/bench",
           "scripts/kaggle"):
    sys.path.insert(0, str(ROOT / _p))

NAME = "sub_test"                  # e2e_timing.NAME（何も隠さない holdout）
K = 25
FALLBACK = "CCO"
SPEC_RATIO = 1.24                  # 1,500 / 1,213（#302 の B5 の直し）
GATE = 16_200.0
LIMIT = 32_400.0
VA_FEATURES_SHA = "720557d172d7edde14726b907eb554e54777ac98043c4386146be64a56febe6b"   # exp016
GL_COLS = ("gl_cos_mean", "gl_cos_max", "gl_ent_mean", "gl_ent_max", "has_gl", "gl_cos_mean_dmean", "gl_cos_mean_z",
           "gl_cos_mean_dmax", "gl_cos_mean_softmax", "gl_cos_mean_sd", "gl_ent_mean_dmean", "gl_ent_mean_z",
           "gl_ent_mean_dmax", "gl_ent_mean_softmax", "gl_ent_mean_sd")
N1_COLS = ("nbr_ms_mean", "nbr_tani_mean")
STAGES = ("base", "glacier", "n1", "rank_a")
TAB_COLS = ["set", "molecule_id", "cand_key", "cand_smiles", "is_tier", "ctrl_rank"]


class Deadline(RuntimeError):
    """上限の時刻を過ぎた。"""


def tag(stage: str, **kw) -> None:
    print("TAG " + json.dumps(dict(stage=stage, **kw), ensure_ascii=False, default=str), flush=True)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verdict_of(total: float, gate: float = GATE, limit: float = LIMIT) -> str:
    if total <= gate:
        return "関門内"
    if total <= limit:
        return "上限内・関門外"
    return "上限外"


def judge(wall_from_t0: float) -> dict:
    """#308 に固定した判定: 実測の合計 × 1.24 を 3 段階に。"""
    t = wall_from_t0 * SPEC_RATIO
    return dict(wall_from_t0=round(wall_from_t0, 1), spec_ratio=SPEC_RATIO, scaled=round(t, 1), gate=GATE, limit=LIMIT,
                margin_to_gate=round(GATE - t, 1), verdict=verdict_of(t))


# ---------------------------------------------------------------- 段: glacier
def build_gl_jobs(tab, root: Path = ROOT) -> dict:
    """表（base の features.parquet の TAB_COLS）から pool・tier の予測の行。dev の glacier_l60.stage_list と同じ選び方・区分・順。"""
    import numpy as np
    import glacier_l60 as GL
    mols = tab[["set", "molecule_id"]].drop_duplicates().copy()
    mols["molecule_id"] = mols.molecule_id.astype(str)
    out = {}
    for part in ("pool", "tier"):
        L = GL.select_rows(tab, part)
        nL = L.groupby(["set", "molecule_id"]).size().rename("n_L").reset_index()
        m = mols.merge(nL, on=["set", "molecule_id"], how="left").fillna({"n_L": 0})
        m["n_L"] = m.n_L.astype(np.int64)
        jobs, m2, n_spec = GL.build_jobs(root, m, L)
        out[part] = dict(jobs=jobs, n_L=int(len(L)), n_spec=int(n_spec), n_mols_no_cov=int((m2.n_cat_r == 0).sum()))
    return out


def predict_parts(gl_root: Path, parts: dict, predict_fn, log=print) -> dict:
    """parts[part]['jobs'] を gl_root/<part>/ に jobs.parquet と shard で書く（glacier_l60.run_shards と同じ形）。
    predict_fn の stats が finished = False（上限）なら Deadline。"""
    import glacier_l60 as GL

    def fn(keys):
        preds, fail, stats = predict_fn(keys)
        if stats.get("finished", True) is False:
            raise Deadline("GLACIER の予測が上限の時刻で止まった")
        return preds, fail, stats
    rec = {}
    for part, d in parts.items():
        od = gl_root / part
        od.mkdir(parents=True, exist_ok=True)
        jp = od / "jobs.parquet"
        d["jobs"].to_parquet(jp, index=False)
        js = sha256_file(jp)
        t0 = time.time()
        res = GL.run_shards(od, d["jobs"], fn, GL.SHARD_SIZE, None, log, jobs_sha256=js)
        assert res["n_done"] == res["n_shards"], res
        rec[part] = dict(n_jobs=int(len(d["jobs"])), n_L=d["n_L"], n_mols_no_cov=d["n_mols_no_cov"],
                         n_shards=res["n_shards"], secs=round(time.time() - t0, 2), jobs_sha256=js)
    return rec


def add_gl_columns(tab_full, holdout: str, gl_root: Path, work: Path):
    """add_glacier_match.run_set（pool ＋ tier）と relativize_masked で 15 列を足す（dev の dev_b8_cc_gl2 と同じ関数・同じ点検）。"""
    import numpy as np
    import pandas as pd
    import add_glacier_match as AGM
    import glacier_match as GM
    parts = work / "parts_gl"
    parts.mkdir(parents=True, exist_ok=True)
    sp = parts / f"{holdout}.in.parquet"
    key = tab_full[AGM.KEY_COLS].copy()
    key["molecule_id"] = key.molecule_id.astype(str)
    key.reset_index(drop=True).to_parquet(sp, index=False)
    for p in (parts / f"{holdout}.parquet", parts / f"{holdout}.json"):
        if p.exists():
            p.unlink()            # 古い結果を使わない
    rec = json.loads(Path(AGM.run_set((holdout, sp, parts, gl_root / "pool", AGM.mz_tol(), gl_root / "tier")))
                     .read_text())
    new = pd.read_parquet(parts / f"{holdout}.parquet")
    assert len(new) == len(tab_full)
    added = list(AGM.NEW_COLS) + [f"{c}_{s}" for c in GM.REL_SRC for s in ("dmean", "z", "dmax", "softmax", "sd")]
    assert tuple(added) == GL_COLS, added
    assert not set(added) & set(tab_full.columns)
    out = pd.concat([tab_full.reset_index(drop=True), new], axis=1)
    out = GM.relativize_masked(out, ["set", "molecule_id"])
    assert list(out.columns) == list(tab_full.columns) + added
    h1 = out.has_gl.to_numpy() == 1
    g = out[added].drop(columns=["has_gl"]).to_numpy(np.float64)
    assert np.isfinite(g[h1]).all(), "has_gl = 1 の行に NaN/inf"
    assert np.isnan(g[~h1]).all(), "has_gl = 0 の行に値がある"
    rec.update(n_has_gl1=int(h1.sum()), n_has_gl0=int((~h1).sum()))
    return out, rec


# ---------------------------------------------------------------- 段: n1
def add_n1_columns(tab_full, holdout: str, table_path: Path, work: Path):
    """neighbour_ref.run_set（hide_rule）→ add_neighbour_ref.check_part・add_columns で 2 列（dev と同じ関数・同じ点検）。"""
    import pandas as pd
    import add_neighbour_ref as ANR
    import neighbour_ref as NR
    cache = work / "nbr_cache"
    cache.mkdir(parents=True, exist_ok=True)
    out = work / "n1" / f"{holdout}.parquet"
    rec = NR.run_set(holdout, table_path, out, cache, "hide_rule")
    part = pd.read_parquet(out)
    df, checks = ANR.add_columns(tab_full, {holdout: part})
    rec["check"] = checks[0]
    return df, rec


# ---------------------------------------------------------------- 段: rank_a
def rank_and_write(tab, model_path: Path, features_path: Path, ids: list, out_csv: Path) -> dict:
    """81 列で並べ、cand_key で重複を除いた上位 25 を out_csv に（tmp → 形式の点検 → os.replace）。"""
    import lightgbm as lgb
    import numpy as np
    import lambdarank_oof as LR
    from evaluate import ranked_lists
    from mrr25 import validate_submission
    feats = tuple(json.loads(Path(features_path).read_text()))
    assert len(feats) == 81 and LR.features_sha256(feats) == VA_FEATURES_SHA, "特徴の一覧が exp016 と違う"
    bst = lgb.Booster(model_file=str(model_path))
    assert tuple(bst.feature_name()) == feats, "モデルの特徴の一覧が features_version_a.json と違う"
    X = tab[list(feats)].to_numpy(np.float64)
    base_idx = [i for i, f in enumerate(feats) if f not in GL_COLS and f not in N1_COLS]
    assert len(base_idx) == 64
    assert np.isfinite(X[:, base_idx]).all(), "64 列に NaN/inf"
    assert not np.isinf(X).any(), "inf がある"
    sc = bst.predict(X)
    assert np.isfinite(sc).all(), "ランカーの点に NaN/inf"
    oof = tab[["set", "molecule_id", "cand_key", "cand_smiles"]].copy()
    oof.insert(0, "row", np.arange(len(tab)))
    oof["score"] = sc
    lists = {str(mid): lst for (_s, mid), lst in ranked_lists(oof, K).items()}
    tmp = out_csv.with_name(out_csv.name + ".tmp")
    n_rank = n_fb = 0
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for m in ids:
            lst = (lists.get(m) or [])[:K]
            if lst:
                n_rank += 1
            else:
                lst, n_fb = [FALLBACK], n_fb + 1
            w.writerow([m, ";".join(lst)])
    with open(tmp, newline="") as f:
        got = validate_submission(list(csv.reader(f)), expected_ids=set(ids))
    n_c = [len(v) for v in got.values()]
    assert len(got) == len(ids) and min(n_c) >= 1 and max(n_c) <= K
    os.replace(tmp, out_csv)
    nan = {c: int(np.isnan(tab[c].to_numpy(np.float64)).sum()) for c in GL_COLS + N1_COLS}
    return dict(ranker=n_rank, fallback_cco=n_fb, n_cand_min=min(n_c), n_cand_max=max(n_c), n_rows=int(len(tab)),
                n_nan_score=0, nan_gl_n1=nan, features_sha256=LR.features_sha256(feats),
                ranker_sha256=sha256_file(model_path), submission_sha256=sha256_file(out_csv), lightgbm=lgb.__version__)


# ---------------------------------------------------------------- 段: glacier の予測（子のプロセス）
def gl_child(a) -> int:
    """<out>/glacier/<part>/jobs_in.parquet を予測して shard に書き、<out>/glacier/gl_child.json に記録する。
    rc 0 = 完了、2 = 上限の時刻で止まった。GLACIER の site（rdkit を入れ替える）はこのプロセスにだけ読み込む。"""
    import pandas as pd
    import e2e_timing_v3 as V3
    import e2e_timing_v4 as V4
    import glacier_l60 as GL
    t0 = time.time()
    gl_root = Path(a.out_dir) / "glacier"
    gpu = V4.require_device(a.device)
    pkg = Path(a.gl_pkg) if a.gl_pkg else V3.find_glacier_pkg()
    site = Path(a.gl_site)
    sys.path.insert(0, str(pkg))
    import gl_runner as GR

    def log(*x):
        print(time.strftime("%H:%M:%S"), *x, flush=True)
    if a.gl_install:
        GR.install_site(GR.find_wheels(str(pkg), a.gl_wheels), str(site), log)
    fn = GL.make_predict_fn(pkg, site, os.cpu_count() or 1, log, device=a.device,
                            deadline=a.deadline if a.deadline else float("inf"))
    t_load = round(time.time() - t0, 2)
    parts = {}
    for part in ("pool", "tier"):
        j = pd.read_parquet(gl_root / part / "jobs_in.parquet")
        parts[part] = dict(jobs=j, n_L=int(j[["molecule_id", "cand_rank"]].drop_duplicates().shape[0]), n_mols_no_cov=None)
    try:
        prec = predict_parts(gl_root, parts, fn, log)
    except Deadline as e:
        print("TAG " + json.dumps(dict(stage="gl_child_stopped", error=repr(e))), flush=True)
        return 2
    try:
        import rdkit
        rd = rdkit.__version__
    except ImportError:
        rd = None
    rec = dict(gpu=gpu, pkg=str(pkg), install_load_secs=t_load, parts=prec, rdkit=rd, secs=round(time.time() - t0, 2))
    (gl_root / "gl_child.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- 全体
def run(a) -> dict:
    import pandas as pd
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = a.t0 or time.time()
    rep = dict(issue=308, t0=t0, deadline=a.deadline, device=a.device, limit=a.limit, cpu_count=os.cpu_count(),
               python=sys.version.split()[0], code_commit=os.environ.get("CASMI_CODE_COMMIT"), stages={},
               stage_order=list(STAGES), completed=[], stopped_at=None, error=None)
    tp = out / "version_a_timing.json"

    def save():
        rep["wall_from_t0"] = round(time.time() - t0, 1)
        tmp = tp.with_name(tp.name + ".tmp")
        tmp.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
        os.replace(tmp, tp)

    def check_deadline(stage):
        if a.deadline and time.time() > a.deadline:
            raise Deadline(f"{stage} の前に上限の時刻を過ぎた")

    def done(stage, ts, **kw):
        rep["stages"][stage] = dict(secs=round(time.time() - ts, 2), **kw)
        rep["completed"].append(stage)
        save()
        tag(stage, secs=rep["stages"][stage]["secs"], wall_from_t0=rep["wall_from_t0"])

    save()
    cur = "base"
    try:
        # 1) base（#288 のノートと同じ e2e_timing.py）
        check_deadline(cur)
        ts = time.time()
        cmd = [sys.executable, "-u", "scripts/kaggle/e2e_timing.py", "--test", str(a.test), "--sample", str(a.sample),
               "--ranker", str(a.ranker64), "--features", str(a.features64), "--out-dir", str(out / "base"),
               "--pubchem-workers", str(a.pubchem_workers), "--pubchem-check", "0"]
        if a.limit:
            cmd += ["--limit", str(a.limit)]
        with open(out / "base.log", "w") as lg:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                print(line, end="", flush=True)
                lg.write(line)
            rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"base（e2e_timing.py）が rc {rc}（base.log を見る）")
        bt = json.loads((out / "base/timing.json").read_text())
        done("base", ts, stages=bt["stages"], n_molecules=bt["n_molecules"], table_rows=bt["table_rows"],
             pubchem_workers=bt["pubchem_workers"], submission64_sha256=bt["submission_sha256"])
        ed = ROOT / f"outputs/local_eval/{NAME}"
        tab_p = ed / "features.parquet"
        tab = pd.concat([pd.read_parquet(tab_p), pd.read_parquet(ed / "parts_cc" / f"{NAME}.parquet")], axis=1)
        ids = [str(x) for x in pd.read_csv(ROOT / f"data/holdouts/{NAME}/sample_submission.csv").molecule_id]
        # 2) glacier
        cur = "glacier"
        check_deadline(cur)
        ts = time.time()
        jobs = build_gl_jobs(tab[TAB_COLS])
        gl_root = out / "glacier"
        for part, d in jobs.items():
            (gl_root / part).mkdir(parents=True, exist_ok=True)
            d["jobs"].to_parquet(gl_root / part / "jobs_in.parquet", index=False)
        t_jobs = round(time.time() - ts, 2)
        # 予測は子のプロセスで（GLACIER の site は rdkit を入れ替えるので、n1・rank_a の段のプロセスに読み込まない）
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--gl-child", "--out-dir", str(out),
               "--device", a.device, "--deadline", str(a.deadline), "--gl-site", str(a.gl_site)]
        cmd += (["--gl-pkg", str(a.gl_pkg)] if a.gl_pkg else []) + (["--gl-wheels", a.gl_wheels] if a.gl_wheels else []) \
            + ([] if a.gl_install else ["--no-gl-install"])
        with open(out / "glacier.log", "w") as lg:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                print(line, end="", flush=True)
                lg.write(line)
            rc = p.wait()
        if rc == 2:
            raise Deadline("GLACIER の予測が上限の時刻で止まった（子のプロセス）")
        if rc != 0:
            raise RuntimeError(f"GLACIER の予測の子のプロセスが rc {rc}（glacier.log を見る）")
        child = json.loads((gl_root / "gl_child.json").read_text())
        gpu, t_load, prec = child["gpu"], child["install_load_secs"], child["parts"]
        for part in prec:
            prec[part].update(n_L=jobs[part]["n_L"], n_mols_no_cov=jobs[part]["n_mols_no_cov"])
        tm = time.time()
        tab, mrec = add_gl_columns(tab, NAME, gl_root, out)
        if not a.keep_work:        # 予測の shard（400 分子で約 100 MB）は列を作った後は要らない。jobs.parquet は残す
            import shutil
            for part in prec:
                shutil.rmtree(gl_root / part / "shards", ignore_errors=True)
        n_jobs = sum(v["n_jobs"] for v in prec.values())
        done("glacier", ts, gpu=gpu, child_rdkit=child.get("rdkit"), child_secs=child.get("secs"), jobs_secs=t_jobs, install_load_secs=t_load, match_secs=round(time.time() - tm, 2),
             parts=prec, n_jobs=n_jobs, jobs_per_mol=round(n_jobs / max(1, len(ids)), 2),
             match={k: mrec.get(k) for k in ("n_rows", "n_molecules", "n_molecules_covered", "n_has_gl1", "n_has_gl0",
                                             "n_has_gl0_tier", "n_pairs", "n_pairs_tier", "secs")})
        # 3) n1
        cur = "n1"
        check_deadline(cur)
        ts = time.time()
        tab, nrec = add_n1_columns(tab, NAME, tab_p, out)
        import rdkit
        nrec["rdkit"] = rdkit.__version__
        if not a.keep_work:        # 近傍のキャッシュ（参照の指紋など数百 MB）は出力に残さない
            import shutil
            shutil.rmtree(out / "nbr_cache", ignore_errors=True)
        done("n1", ts, rdkit=nrec["rdkit"], secs_inner=nrec["secs"], secs_total=nrec["secs_total"], n_rows=nrec["n_rows"],
             n_nan=nrec["n_nan"], check=nrec["check"])
        # 4) rank_a
        cur = "rank_a"
        check_deadline(cur)
        ts = time.time()
        rrec = rank_and_write(tab, Path(a.ranker_a), Path(a.features_a), ids, out / "submission.csv")
        done("rank_a", ts, **rrec)
        rep["judge"] = judge(time.time() - t0)
        save()
        tag("verdict", **rep["judge"])
        return rep
    except Deadline as e:
        rep["stopped_at"] = cur
        rep["error"] = repr(e)
        save()
        tag("stopped", at=cur, error=repr(e), wall_from_t0=rep["wall_from_t0"])
        raise
    except Exception as e:
        rep["error"] = f"{cur}: {e!r}"[:2000]
        save()
        tag("error", at=cur, error=rep["error"])
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path)
    ap.add_argument("--sample", type=Path)
    ap.add_argument("--ranker64", type=Path)
    ap.add_argument("--features64", type=Path)
    ap.add_argument("--ranker-a", type=Path)
    ap.add_argument("--features-a", type=Path)
    ap.add_argument("--gl-child", action="store_true", help="内部用: GLACIER の予測だけを行う子のプロセス")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--t0", type=float, default=0.0, help="ノートの最初のセルの開始（time.time()）。0 = この起動の時刻")
    ap.add_argument("--deadline", type=float, default=0.0, help="time.time() の値。0 = 上限なし")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="手元の rehearsal 用: 先頭 N 分子だけ")
    ap.add_argument("--pubchem-workers", default="auto")
    ap.add_argument("--gl-pkg", default=None, help="既定: /kaggle/input の gl_runner.py を sha256 で探す")
    ap.add_argument("--gl-site", default="/kaggle/working/gl_site")
    ap.add_argument("--gl-wheels", default=None)
    ap.add_argument("--no-gl-install", dest="gl_install", action="store_false", help="手元の rehearsal: 入れ済みの site")
    ap.add_argument("--keep-work", action="store_true", help="GLACIER の shard と近傍のキャッシュを消さない")
    a = ap.parse_args(argv)
    if a.gl_child:
        return gl_child(a)
    miss = [k for k in ("test", "sample", "ranker64", "features64", "ranker_a", "features_a") if getattr(a, k) is None]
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
