"""#317 版 1a の本番の生成器（make_v4b_stage1_full_kernel.py）と部品（v4b_stage1_full.py）のテスト。

T1: 4 つのノートの compile() と、送るソース < 1,000,000 B（計画の 3 つ ＋ 段 3・CV の CPU カーネル）
T2: シャードの割り振りが全構造をちょうど 1 回ずつ覆う
T3: 段 1 の env に PYTHONHASHSEED=0 が入る
T4: 1 カーネルの見込み（E1・E2 の大きい方 ＋ 段 2 ＋ 固定）が 11 h 以下
ほか: 配線（99734ee）との差がすべて 6 つの区分に入る、写した関数が 99734ee と同じ、A′ の sha256 を入れても変わるのは 1 行だけ。
"""
import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import make_v4b_stage1_full_kernel as mk  # noqa: E402
import v4b_stage1_full as vf  # noqa: E402

KDIRS = list(mk.S1_DIRS) + [mk.S3_DIR]
SLUGS = list(mk.S1_SLUGS) + [mk.S3_SLUG]
COPIED = ["SIM_FOLDS", "A_HOLDOUT_FOLDS", "STAGE2_FAMS", "STAGE3_FAMS", "STAGE3_ARGS", "N_FEATURES", "N_BOOSTERS",
          "N_ROUNDS", "engine_bank_gate", "check_ranker", "group_mrr", "_SLICE_SIGNS", "_WIRING_SIGNS",
          "classify_stage3_failure", "dumps"]
# 99734ee:scripts/train/v4b_retrain.py の上の 15 個のソース（ast の区切り）を "\n\n" でつないだものの sha256
COPIED_SHA256 = "6a5564d1ea42322dbe1537ad07612d8f503873ef50e7ae2a7a34346e2d4bc1a5"


def _committed(d):
    return json.loads((d / "notebook.ipynb").read_text()), json.loads((d / "kernel-metadata.json").read_text())


def _exp_from(nb):
    """コミットしたノートの定数セルから EXP_DATA・EXP_CODE・EMBED_SOURCES を読む（CI には配布元の記録が無い）。"""
    src = mk._src(nb["cells"][3])
    g = {"json": json}
    exec(src, g)
    return g["EXP_DATA"], g["EXP_CODE"], g["EMBED_SOURCES"]


def _segs(src):
    t = ast.parse(src)
    d = {}
    for n in t.body:
        if isinstance(n, ast.FunctionDef):
            d[n.name] = ast.get_source_segment(src, n)
        elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            d[n.targets[0].id] = ast.get_source_segment(src, n)
    return d


# ------------------------------------------------------------------ T1
@pytest.mark.parametrize("d", KDIRS, ids=lambda d: d.name)
def test_t1_compile_and_size(d):
    nb, meta = _committed(d)
    assert mk.base.check(nb) == 4
    assert mk.source_bytes(nb) < 1_000_000
    assert meta["is_private"] is True and meta["id"] in SLUGS


def test_t1_committed_equals_generator():
    nb0, _ = _committed(mk.S1_DIRS[0])
    exp = _exp_from(nb0)
    for k, d in enumerate(mk.S1_DIRS):
        nb, meta = _committed(d)
        assert mk.build_s1(k, exp) == (nb, meta)
    nb, meta = _committed(mk.S3_DIR)
    assert mk.build_s3(exp) == (nb, meta)


def test_t1_embedded_modules_and_cv_source():
    for d in KDIRS:
        nb, _ = _committed(d)
        assert mk._src(nb["cells"][1]) == mk.base.module_source()
        assert mk._src(nb["cells"][2]) == (ROOT / "scripts/train/v4b_stage1_full.py").read_text()
    nb, _ = _committed(mk.S3_DIR)
    g = {"json": json}
    exec(mk._src(nb["cells"][3]), g)
    assert g["CV_SRC"].encode() == mk.CV_PY.read_bytes()
    assert g["CV_SRC_SHA256"] == hashlib.sha256(mk.CV_PY.read_bytes()).hexdigest()
    assert set(g["CV_DOCS"]) == set(mk.CV_DOCS)
    for rel, txt in g["CV_DOCS"].items():
        assert txt.encode() == (ROOT / rel).read_bytes()
    # CV の道具が読むハイパラの記録は v4b のまま（sha256 固定）
    assert hashlib.sha256(g["CV_DOCS"]["docs/research/v4b/ranker_v4b.json"].encode()).hexdigest() == \
        "739825276686cf4d40937f3704e37dd5742f17f871fdf06f71b21afd6e2ea9ef"


def test_metadata_shapes():
    for k, d in enumerate(mk.S1_DIRS):
        _, m = _committed(d)
        assert m["enable_gpu"] is True and m["machine_shape"] == "NvidiaTeslaT4"
        assert m["kernel_sources"] == ["taichiiiii/casmi26-fpnet06-aprime-fp16"]
        assert m["dataset_sources"] == mk.base.DATASETS
        assert m["title"].replace(" ", "-") == m["id"].split("/")[1]
    _, m = _committed(mk.S3_DIR)
    assert m["enable_gpu"] is False and "machine_shape" not in m
    assert m["kernel_sources"] == list(mk.S1_SLUGS)
    assert m["dataset_sources"] == mk.base.DATASETS + [mk.FOLDS_DATASET]
    assert m["title"].replace(" ", "-") == m["id"].split("/")[1]


# ------------------------------------------------------------------ 配線との差（手順 3）
@pytest.mark.parametrize("i", range(4), ids=lambda i: SLUGS[i])
def test_diff_vs_wiring_only_allowed(i):
    fp_w = json.loads(mk.FINGERPRINT.read_text())
    assert hashlib.sha256(mk.wiring_head().encode()).hexdigest() == fp_w["head_sha256"]
    nb, meta = _committed(KDIRS[i])
    runner = mk._src(nb["cells"][-1])
    head_new = runner[:mk._STAGE_MARK.search(runner).start()]
    kind = "s3" if SLUGS[i] == mk.S3_SLUG else "s1"
    diffs = mk.diff_vs_wiring(mk.fingerprint(nb, meta), fp_w, head_new, mk.wiring_head(), kind)
    cats = {d["category"] for d in diffs}
    assert cats <= set(mk.CATEGORIES)
    # 段 2・段 3 を起こす行は配線と同じ文字列（ハイパラ・族・引数を変えていない）
    fp = mk.fingerprint(nb, meta)
    for ln in fp["cmd_lines"]:
        if "simulate_v1ctx.py" not in ln:
            assert ln in fp_w["cmd_lines"], ln
    rec = json.loads(mk.DIFF_OUT.read_text())["diffs"][SLUGS[i]]
    exp = diffs + mk.BODY_NOTES[kind] + ([dict(kind="stage1_env", new="stage1_env(os.environ, TC_ENV, gpu)（PYTHONHASHSEED=0）",
                                              category="hashseed")] if kind == "s1" else [])
    assert all(n["category"] in mk.CATEGORIES for n in mk.BODY_NOTES[kind])
    assert rec == json.loads(json.dumps(exp))


def test_diff_vs_wiring_rejects_unlisted_change():
    fp_w = json.loads(mk.FINGERPRINT.read_text())
    nb, meta = _committed(mk.S1_DIRS[0])
    runner = mk._src(nb["cells"][-1])
    head_new = runner[:mk._STAGE_MARK.search(runner).start()]
    bad = json.loads(json.dumps(nb))
    bad["cells"][-1]["source"] = runner.replace("'--procs', '3']", "'--procs', '2']")
    with pytest.raises(AssertionError):
        mk.diff_vs_wiring(mk.fingerprint(bad, meta), fp_w, head_new, mk.wiring_head(), "s1")
    fp = mk.fingerprint(nb, meta)
    fp["consts"]["STAGE3_ARGS"] = "x"
    with pytest.raises(AssertionError):
        mk.diff_vs_wiring(fp, fp_w, head_new, mk.wiring_head(), "s1")


def test_wiring_fingerprint_matches_git_object():
    try:
        nbb = subprocess.run(["git", "show", "99734ee:kernels/casmi26-v4b-retrain-ownfp/notebook.ipynb"], cwd=ROOT,
                             capture_output=True, check=True).stdout
        mb = subprocess.run(["git", "show", "99734ee:kernels/casmi26-v4b-retrain-ownfp/kernel-metadata.json"], cwd=ROOT,
                            capture_output=True, check=True).stdout
    except Exception:
        pytest.skip("commit 99734ee が手元に無い（CI の浅い checkout）")
    fp_w = json.loads(mk.FINGERPRINT.read_text())
    assert fp_w["source"]["notebook_sha256"] == hashlib.sha256(nbb).hexdigest()
    got = mk.fingerprint(json.loads(nbb), json.loads(mb))
    assert {k: v for k, v in fp_w.items() if k != "source"} == json.loads(json.dumps(got))


def test_copied_functions_same_as_99734ee():
    new = _segs((ROOT / "scripts/train/v4b_stage1_full.py").read_text())
    assert hashlib.sha256("\n\n".join(new[n] for n in COPIED).encode()).hexdigest() == COPIED_SHA256
    try:
        old = subprocess.run(["git", "show", "99734ee:scripts/train/v4b_retrain.py"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout
    except Exception:
        pytest.skip("commit 99734ee が手元に無い（CI の浅い checkout）")
    o = _segs(old)
    assert all(o[n] == new[n] for n in COPIED)


def test_parity_and_hash_probe_same_as_wiring():
    fp_w = json.loads(mk.FINGERPRINT.read_text())
    seg = lambda v: hashlib.sha256(repr(v).encode()).hexdigest()
    assert fp_w["consts"]["PARITY_SRC"] == seg(mk.PARITY_SRC)
    assert fp_w["consts"]["HASH_PROBE_SRC"] == seg(mk.HASH_PROBE_SRC)
    assert fp_w["consts"]["PARITY_TOL"] == seg(mk.PARITY_TOL)


def test_tc_args_only_engine_bank_changed():
    diff = [(a, b) for a, b in zip(mk.base.TC_ARGS, mk.TC_ARGS_1A) if a != b]
    assert diff == [("work/fpnet_a.pt", "work/fpnet_aprime.pt")]
    assert len(mk.base.TC_ARGS) == len(mk.TC_ARGS_1A)
    assert "--max_structs" not in mk.TC_ARGS_1A + mk.TRIAL_ARGS_1A
    i = mk.TC_ARGS_1A.index("--folds")
    assert mk.TC_ARGS_1A[i + 1] == "np,nplib,syn,plusk"   # twin は照会に入らない


def test_aprime_sha256_changes_only_one_line():
    nb0, _ = _committed(mk.S1_DIRS[0])
    exp = _exp_from(nb0)
    sha = "ab" * 32
    for build in (lambda s: mk.build_s1(1, exp, s), lambda s: mk.build_s3(exp, s)):
        a, ma = build(None)
        b, mb = build(sha)
        assert ma == mb
        for ca, cb in zip(a["cells"], b["cells"]):
            if ca == cb:
                continue
            la, lb = mk._src(ca).splitlines(), mk._src(cb).splitlines()
            d = [(x, y) for x, y in zip(la, lb) if x != y]
            assert len(la) == len(lb) and len(d) == 1 and d[0][0].startswith("APRIME = ") and sha in d[0][1]
    assert "'sha256': 'PENDING'" in mk._src(nb0["cells"][3])


def test_aprime_matches_fp16_report_contract():
    """A′-fp16（PR #343 の make_fpnet06_fp16_kernel.py、push 済み v1）が書く名前と、段 1 の照合が読む名前が合う。

    #343 の生成器: OUT_PT = '/kaggle/working/out/fpnet_aprime.pt'、report = out/aprime_report.json、
    REP['weights'][<ファイル名>]['sha256']、TRAIN_ARGS に '--holdout', 'np,nplib,syn,plusk,twin'（ap.TRAIN_ARGS と同じ）。
    """
    b = mk.aprime_bank(None)
    assert b["kernel"] == "taichiiiii/casmi26-fpnet06-aprime-fp16"
    assert b["file"] == "fpnet_aprime.pt"
    assert ",".join(b["holdout_folds"]) == "np,nplib,syn,plusk,twin"
    assert "_ar = ap.parent / 'aprime_report.json'" in mk.S1_STAGE
    assert "(_arj.get('weights') or {}).get(APRIME['file'])" in mk.S1_STAGE
    assert "_ta[_ta.index('--holdout') + 1].split(',')" in mk.S1_STAGE
    # 旧 A′（bf16、`casmi26-fpnet06-aprime`）の slug はノートにもう出てこない（fp16 の slug の部分文字列としてだけ）
    for d in mk.S1_DIRS:
        txt = (d / "notebook.ipynb").read_text() + (d / "kernel-metadata.json").read_text()
        assert txt.count("casmi26-fpnet06-aprime") == txt.count("casmi26-fpnet06-aprime-fp16") > 0


def test_aprime_bank_passes_gate():
    ok, why = vf.engine_bank_gate(mk.aprime_bank(None))
    assert ok, why
    assert not vf.engine_bank_gate(dict(name="full", holdout_folds=None))[0]


# ------------------------------------------------------------------ T2
def test_t2_cover_synthetic_author_counts():
    sids = np.sort(np.random.default_rng(0).choice(275810, 5350, replace=False))
    c = vf.check_cover(sids)
    assert c["ok"] and c["n_assigned"] == 5350 and c["n_dup"] == 0 and c["n_missing"] == 0
    assert tuple(c["per_shard"][s] for s in range(6)) == vf.EXPECTED_SHARD_STRUCTS
    assert c["per_kernel"] == [1784, 1784, 1782]
    # 各シャードは simulate_v1ctx.py 147 行と同じ間引き
    for s in range(6):
        assert vf.shard_sids(sids, s) == list(sids[s::6])


def test_t2_cover_detects_bad_plans():
    sids = list(range(100))
    assert not vf.check_cover(sids, plan=((0, 1), (2, 3), (4, 4)))["ok"]       # シャード 5 が無く 4 が 2 回
    assert not vf.check_cover(sids, plan=((0, 1), (2, 3)))["ok"]               # シャード 4・5 が無い
    assert not vf.check_cover(sids + [5])["ok"]                                # 構造の重複
    assert vf.check_cover(sids)["ok"]


def test_t2_cover_real_split():
    p = ROOT / "data/ext/lineage_audit/split.parquet"
    if not p.exists():
        pytest.skip("TC の split.parquet が手元に無い（CI）")
    s = pd.read_parquet(p, columns=["sid", "fold"])
    assert int((s.fold == "twin").sum()) == 156
    sids = np.sort(s[s.fold.isin(list(vf.SIM_FOLDS))].sid.values)
    c = vf.check_cover(sids)
    assert c["ok"] and c["n"] == vf.TOTAL_STRUCTS
    assert tuple(c["per_shard"][k] for k in range(6)) == vf.EXPECTED_SHARD_STRUCTS
    twin = set(s[s.fold == "twin"].sid)
    assert not twin & set(int(x) for x in sids)


# ------------------------------------------------------------------ T3
def test_t3_stage1_env_hashseed(tmp_path):
    env = vf.stage1_env(dict(os.environ, PYTHONHASHSEED="random"), mk.base.TC_ENV, 1)
    assert env["PYTHONHASHSEED"] == "0" and env["CUDA_VISIBLE_DEVICES"] == "1"
    assert all(env[k] == v for k, v in mk.base.TC_ENV.items())
    p = subprocess.run([sys.executable, "-c", mk.HASH_PROBE_SRC], env=env, capture_output=True, text=True, check=True)
    got = json.loads(p.stdout.strip().splitlines()[-1])
    assert got["PYTHONHASHSEED"] == "0" and got["hash_randomization"] == 0
    # 同じ str の hash が 2 つのプロセスで同じ（同点の付加イオンの解き方が固定される理由）
    h = [subprocess.run([sys.executable, "-c", "print(hash('[M+H]+'))"], env=env, capture_output=True, text=True).stdout
         for _ in range(2)]
    assert h[0] == h[1]


@pytest.mark.parametrize("d", mk.S1_DIRS, ids=lambda d: d.name)
def test_t3_stage1_notebooks_use_hashseed_env(d):
    nb, _ = _committed(d)
    assert mk.check_hashseed_in_stage1(nb)
    runner = mk._src(nb["cells"][-1])
    # 段 1 を起こす Popen は envs[s] だけを使う（ほかの env で起こさない）
    assert runner.count("subprocess.Popen(cmd") == 1 and "env=envs[s]" in runner
    assert vf.STAGE1_HASHSEED == "0"


# ------------------------------------------------------------------ T4
def test_t4_kernel_estimate_formula_and_limit():
    k = vf.kernel_estimate(1784)
    assert k["e1_h"] == round(13.3 / 3, 3)
    assert k["e2_h"] == round(895.0 / 40 * 1784 / 2 / 3600, 3)
    assert k["stage1_h"] == max(k["e1_h"], k["e2_h"])
    q = 15701 * 1784 / 5350
    assert abs(k["stage2_h"] - (62.3 / 200 * q + 65) / 3600) < 1e-3
    assert k["total_h"] <= 11.0 and k["within_limit"]
    est = vf.plan_estimate()
    assert est["all_within_limit"]
    assert [x["n_structs"] for x in est["kernels"]] == [1784, 1784, 1782]
    assert est["stage1_upper_h"] == max(13.3, est["e2_sum_h"])
    assert est["quota_gate_h"] >= est["quota_need_h"] + 1.0
    assert json.loads(mk.DIFF_OUT.read_text())["estimate"] == est
    assert not vf.kernel_estimate(4000)["within_limit"]   # 1 カーネルに寄せすぎると 11 h を越える


# ------------------------------------------------------------------ 出力の点検
def test_check_shard_output():
    meta = pd.DataFrame(dict(gid=[0, 1, 2], shard=[3, 3, 3], sid=[9, 9, 15], regime=["c1", "c2", "c3"],
                             fold=["np", "np", "syn"]))
    ok = vf.check_shard_output(meta, ["9", "15", "21"], [9, 15, 21], 3)   # 21 は照会 0 件でも done に入る
    assert ok["ok"] and ok["n_structs_with_queries"] == 2
    assert not vf.check_shard_output(meta, ["9", "15"], [9, 15, 21], 3)["ok"]
    assert not vf.check_shard_output(meta.assign(shard=2), ["9", "15", "21"], [9, 15, 21], 3)["ok"]
    assert not vf.check_shard_output(meta.assign(gid=[0, 0, 2]), ["9", "15", "21"], [9, 15, 21], 3)["ok"]


def test_check_family_cover():
    assert vf.check_family_cover([1, 2], {"a": {1, 2}, "b": {1, 2}})["ok"]
    r = vf.check_family_cover([1, 2, 3], {"a": {1, 2, 3}, "b": {1, 2}})
    assert not r["ok"] and r["per_family"]["b"]["missing"] == 1
    assert not vf.check_family_cover([1], {})["ok"]


def test_s3_reads_reports_and_cv_wiring():
    nb, _ = _committed(mk.S3_DIR)
    r = mk._src(nb["cells"][-1])
    assert "one('stage1_report.json'" in r and "check_family_cover(" in r
    assert "'cv', '--rows'] + rows_files" in r and "'--fams', STAGE3_FAMS" in r
    assert "Path('/kaggle/working') / 'ranker_v4b.pkl'" in r
    # CV の道具の定数のパス（ROOT からの相対）に合わせて置く
    cv = mk.CV_PY.read_text()
    assert 'STRUCTS = ROOT / "data/ext/v4g/casmi26-v2-pool/train_structs.parquet"' in cv
    assert 'FOLDS = ROOT / "data/ext/panel/casmi26-identity-disjoint-validation-folds/structures.parquet"' in cv
    assert "data/ext/v4g/casmi26-v2-pool/train_structs.parquet" in r
    assert "Q / 'data/ext/panel' / FOLDS_DATASET.split('/')[1] / 'structures.parquet'" in r
