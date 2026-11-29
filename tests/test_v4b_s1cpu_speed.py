"""#317 段 1 を Kaggle CPU で回す実行時パッチの速さと一致の測定（2026-11-30 朝 項目 5）のテスト。"""
import ast
import difflib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import make_sim1_trial_kernel as base  # noqa: E402
import make_v4b_s1cpu_speed_kernel as gen  # noqa: E402
import make_v4b_stage1_full_kernel as s1f  # noqa: E402
import s1cpu_speed as sc  # noqa: E402

TC_SIM = Path(os.environ.get("TC_SIM_PATH", "/Users/taichi/.hermes/profiles/massspec/cache/scratch/tc317cpu/fe_v4/simulate_v1ctx.py"))
SPLIT = ROOT / "data" / "ext" / "lineage_audit" / "split.parquet"
TRIAL1_META = ROOT / "outputs" / "local_eval" / "own_scorer_qfold" / "trial1" / "out" / "rows_0_p000_meta.parquet"


def _src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


# ---------------------------------------------------------------- パッチ
def _fake_sim():
    lines = [f"# line {i}\r\n" for i in range(1, 151)]
    lines[30] = "    mod.autocast_dtype = (lambda o: (lambda device='cuda': o(device)))(_o)\r\n"
    lines[138] = "    " + sc.CPU_EDITS[0][0].decode() + "\r\n"
    lines[139] = "    " + sc.CPU_EDITS[1][0].decode() + "\r\n"
    lines[141] = "    " + sc.CPU_EDITS[2][0].decode() + "\r\n"
    return "".join(lines).encode()


def test_patch_cpu_changes_only_three_lines_and_keeps_crlf(monkeypatch):
    src = _fake_sim()
    monkeypatch.setattr(sc, "SIM_SHA256", sc.sha256_bytes(src))
    out, rec = sc.patch_cpu(src)
    assert rec["hits"] == [1, 1, 1] and rec["changed_lines"] == [139, 140, 142]
    assert out.count(b"'cuda'") == 1 and out.count(b"device='cpu'") == 3
    assert b"torch.float32, bank.dtype" in out and b"torch.float16" not in out
    assert out.count(b"\r\n") == src.count(b"\r\n")
    a, b = src.decode().splitlines(), out.decode().splitlines()
    assert [i for i, (x, y) in enumerate(zip(a, b)) if x != y] == [138, 139, 141]


def test_patch_cpu_refuses_other_bytes(monkeypatch):
    src = _fake_sim()
    with pytest.raises(AssertionError):
        sc.patch_cpu(src)                      # sha256 が TC の版と違う
    # sha256 を合わせても、置き換え先が 2 回出るファイルは止まる
    dup = src.replace(b"# line 5\r\n", b"    " + sc.CPU_EDITS[2][0] + b"\r\n")
    monkeypatch.setattr(sc, "SIM_SHA256", sc.sha256_bytes(dup))
    with pytest.raises(AssertionError):
        sc.patch_cpu(dup)


@pytest.mark.skipif(not TC_SIM.exists(), reason="TC の simulate_v1ctx.py が手元に無い（CI）")
def test_patch_cpu_on_real_tc_file():
    out, rec = sc.patch_cpu(TC_SIM.read_bytes())
    assert rec["changed_lines"] == [139, 140, 142] and rec["hits"] == [1, 1, 1]
    assert rec["out_sha256"] == "5f8668ccade8d8d63fe542c934809c9f5ddf4373de8ccbd41db2d9ccf6f46985"
    compile(out.decode(), "simulate_v1ctx_cpu.py", "exec")


# ---------------------------------------------------------------- ノート
def test_notebook_compiles_under_1mb_and_cpu_metadata():
    nb, meta = gen.build()
    assert base.check(nb) == 4
    assert s1f.source_bytes(nb) < 1_000_000
    assert meta["id"] == gen.SLUG and meta["enable_gpu"] is False and "machine_shape" not in meta
    assert meta["dataset_sources"] == base.DATASETS and meta["kernel_sources"] == []


def test_committed_kernel_matches_generator():
    nb, meta = gen.build()
    assert json.loads((gen.KDIR / "notebook.ipynb").read_text()) == json.loads(json.dumps(nb))
    assert json.loads((gen.KDIR / "kernel-metadata.json").read_text()) == meta


def test_runner_differs_from_trial1_only_by_registered_edits():
    nb, _ = gen.build()
    code = [_src(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert code[0] == base.module_source() and code[1] == gen.module_source()
    runner = code[3]
    old = base.RUNNER.lstrip("\n").splitlines(keepends=True)
    new = runner.splitlines(keepends=True)
    diff = list(difflib.ndiff(old, new))
    removed = [ln[2:] for ln in diff if ln.startswith("- ")]
    added = [ln for ln in diff if ln.startswith("+ ")]
    # 消える行 = 置き換えの元の行（見出し・BUDGET・REPORT・timeout・cmd・log の 6 行。「# 5. 段 1」は残る）
    exp_removed = []
    for o, _n, _c in gen.RUNNER_EDITS:
        if o == "    # 5. 段 1\n":
            continue
        exp_removed += [ln for ln in old if o in ln]
    assert sorted(removed) == sorted(exp_removed) and len(removed) == 6, removed
    assert len(added) == 6 + len(gen.PATCH_BLOCK.splitlines(keepends=True)), added
    for _, n, _c in gen.RUNNER_EDITS:
        assert n in runner
    assert "simulate_v1ctx_cpu.py'] + TC_ARGS + TRIAL_ARGS" in runner
    assert runner.index("patch_cpu(") < runner.index("    # 5. 段 1\n") < runner.index("simulate_v1ctx_cpu.py'] +")


def test_consts_keep_trial1_args_and_only_slug_changes():
    nb, _ = gen.build()
    consts = _src(nb["cells"][3])
    t1 = _src(json.loads((gen.TRIAL1_DIR / "notebook.ipynb").read_text())["cells"][2])
    d = [ln for ln in difflib.ndiff(t1.splitlines(), consts.splitlines()) if ln[:2] in ("- ", "+ ")]
    assert d == ["- SLUG = 'taichiiiii/casmi26-v4b-sim1-trial'", f"+ SLUG = {gen.SLUG!r}"]
    vals = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(consts).body
            if isinstance(n, ast.Assign) and isinstance(n.value, (ast.List, ast.Dict, ast.Constant))}
    assert vals["TRIAL_ARGS"] == ["--shard", "0", "--nshard", "6", "--max_structs", "40"]
    assert vals["TC_ARGS"][vals["TC_ARGS"].index("--engine_models") + 1] == "work/fpnet_a.pt"
    assert "--no_ctx" not in vals["TC_ARGS"]


def test_notebook_globals_shared_with_sim1_trial_have_same_values():
    import sim1_trial
    for k in ("TOTAL_QUERIES", "TOTAL_STRUCTS"):
        assert getattr(sim1_trial, k) == getattr(sc, k)


@pytest.mark.skipif(not (SPLIT.exists() and TRIAL1_META.exists()), reason="split / 試走 1 の meta が手元に無い（CI）")
def test_forty_structures_selected_like_trial1():
    """simulate_v1ctx.py の選び方（folds の sid を並べ、[shard::nshard][:max_structs]）で 40 構造 = 試走 1 の 40 構造。"""
    sp = pd.read_parquet(SPLIT, columns=["sid", "fold"])
    sids = np.sort(sp[sp.fold.isin("np,nplib,syn,plusk".split(","))].sid.values)[0::6][:40]
    m = pd.read_parquet(TRIAL1_META)
    assert sc.sha256_bytes(TRIAL1_META.read_bytes()) == sc.TRIAL1_META_SHA256
    assert len(sids) == 40 and sorted(set(m.sid.astype(int))) == sorted(int(s) for s in sids)


# ---------------------------------------------------------------- 速さ・一致・判定
def _report(sec=4000.0, structs=40, wall=4020.0, t_patch=80.0):
    return dict(summary=dict(seconds=sec, structs=structs, source="done 行"), stage1=dict(wall_s=wall),
                steps=[dict(name="verify", t=70.0), dict(name="cpu_patch", t=t_patch)])


def test_speed_estimate_formula_and_limit():
    meta = pd.DataFrame(dict(n_cand=[100] * 200))
    s = sc.speed_estimate(_report(), meta)
    assert sc.KAPPA_STRUCT == pytest.approx((36099 / 5350) / (641 / 40))
    assert s["s_per_struct"] == 100.0 and s["s_per_cand"] == 4000.0 / 20000
    assert s["e1_s"] == pytest.approx(100.0 * sc.KAPPA_STRUCT * 1784) and s["raw_e1_s"] == 100.0 * 1784
    assert s["e2_s"] == pytest.approx(0.2 * 100 * 15701 * 1784 / 5350)
    assert s["fixed_s"] == pytest.approx(80.0 + 20.0)
    assert s["est_s"] == pytest.approx(max(s["e1_s"], s["e2_s"]) + 100.0)
    assert s["limit_s"] == 12 * 3600 * 0.8 and s["ok"] is False and s["kernels_needed_all"] >= 2
    fast = sc.speed_estimate(_report(sec=400.0, wall=420.0), meta)
    assert fast["ok"] is True and "kernels_needed_all" not in fast


@pytest.mark.skipif(not TRIAL1_META.exists(), reason="試走 1 の rows が手元に無い（CI）")
def test_judge_on_trial1_itself_calibrates_the_gate(tmp_path):
    """試走 1（T4）を CPU の出力の代わりに入れると: 一致は入り、補正つきの速さは入る（6.76 h）、計画の式そのままだと
    T4 でも入らない（11.5 h > 9.6 h）。補正を入れた理由の記録（結果の前に固定）。"""
    import s1cpu_judge
    r = s1cpu_judge.judge(TRIAL1_META.parent, TRIAL1_META.parent)
    assert r["agree"]["ok"] and r["agree"]["untied"]["n_groups"] == 173 and r["agree"]["untied"]["n_cells_out"] == 0
    assert r["speed"]["ok"] and r["speed"]["est_h"] == pytest.approx(6.759, abs=0.01)
    assert not r["speed"]["raw_ok"] and r["speed"]["raw_est_h"] == pytest.approx(11.513, abs=0.01)
    assert r["decision"]["route"] == "cpu"


def test_speed_estimate_without_progress():
    s = sc.speed_estimate(dict(summary=dict(seconds=None, structs=0)), None)
    assert s["ok"] is False and s["reason"] == "no_progress"


def _make(n_groups=6, per=5):
    from s1cpu_speed import ID_COLS
    feats = list(ID_COLS) + ["fz", "lib_max"]
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(n_groups), per).astype(np.int32)
    X = rng.uniform(0, 1, (len(g), len(feats))).astype(np.float32)
    y = np.zeros(len(g), np.int8); y[::per] = 1
    meta = pd.DataFrame(dict(gid=np.arange(n_groups), sid=np.arange(n_groups), regime="c1", qlib=1, n_query=1,
                             n_cand=per, has_truth=1, truth_gen=0, n_gen=0,
                             qidx=[[i] for i in range(n_groups)]))
    return dict(X=X, y=y, g=g, features=feats, meta=meta)


def test_compare_identical_passes_and_tied_groups_are_separate():
    a = _make(); b = _make()
    b["X"] = b["X"].copy()
    j = b["features"].index("fz")
    b["X"][b["g"] == 5, j] += 0.5            # 同点の群だけが大きく違っても判定に入らない
    r = sc.compare_cpu_t4(a, b, tied_gids=(5,))
    assert r["ok"] and r["untied"]["n_groups"] == 5 and r["tied"]["n_cells_out"] == 5


def test_compare_fails_on_column_fraction_and_top1():
    a = _make(); b = _make()
    b["X"] = b["X"].copy()
    j = b["features"].index("lib_max")
    b["X"][:2, j] += 1.0                    # 2/30 行 > 1% の外れ
    r = sc.compare_cpu_t4(a, b, tied_gids=())
    assert not r["ok"] and r["untied"]["cols_over"] == ["lib_max"] and r["judge"]["ii_top1_fz_ge_min"]
    c = _make(); c["X"] = c["X"].copy()
    jf = c["features"].index("fz")
    for u in range(6):                       # 群ごとに fz の 1 位を入れ替える
        m = np.flatnonzero(c["g"] == u)
        c["X"][m, jf] = c["X"][m, jf][::-1]
    r2 = sc.compare_cpu_t4(a, c, tied_gids=())
    assert not r2["judge"]["ii_top1_fz_ge_min"]


def test_compare_one_sided_nan_is_out_and_misaligned_fails():
    a = _make(); b = _make()
    b["X"] = b["X"].copy()
    b["X"][0, b["features"].index("lib_max")] = np.nan
    r = sc.compare_cpu_t4(a, b, tied_gids=())
    assert r["untied"]["n_cells_out"] == 1
    c = _make(); c["X"] = c["X"].copy()
    c["X"][0, c["features"].index("mass_ppm")] += 1e-7    # 候補の性質の列がずれたら並びが違うとみなす
    r2 = sc.compare_cpu_t4(a, c, tied_gids=())
    assert not r2["ok"] and r2["reason"] == "not_aligned"
    assert r2["align"]["id_cols_not_identical"] == ["mass_ppm"]


def test_decide_needs_both():
    assert sc.decide(dict(ok=True), dict(ok=True))["route"] == "cpu"
    assert sc.decide(dict(ok=True), dict(ok=False))["route"] == "gpu"
    assert sc.decide(dict(ok=False), dict(ok=True))["route"] == "gpu"


def test_tied_gids_pinned():
    assert len(sc.TIED_GIDS) == 27 and list(sc.TIED_GIDS) == sorted(set(sc.TIED_GIDS))
