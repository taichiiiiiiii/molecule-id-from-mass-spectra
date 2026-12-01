"""#317 段 1 のローカル（MPS）測定: パッチの生成器と判定のテスト（12/02 朝 項目 1）。"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import s1local_judge as J  # noqa: E402
import s1local_patch as P  # noqa: E402

TC_SIM = ROOT / "data" / "s1local" / "tc" / "fe_v4" / "simulate_v1ctx.py"
TC_F6 = ROOT / "data" / "s1local" / "tc" / "v1fe_code_casmi" / "fpnet6.py"


def fake_sim():
    """上流と同じ行番号に置き換えの対象を置いた偽の simulate_v1ctx.py（CRLF、'cuda' は 4 回）。"""
    lines = [f"# line {i}" for i in range(1, 224)]
    lines[30] = "    " + P.SIM_EDIT_B31[0].decode()
    lines[138] = "    " + P.SIM_EDITS_A[0][0].decode()
    lines[139] = "    " + P.SIM_EDITS_A[1][0].decode()
    lines[141] = "    " + P.SIM_EDITS_A[2][0].decode()
    return ("\r\n".join(lines) + "\r\n").encode()


def fake_f6():
    lines = [f"# line {i}" for i in range(1, 300)]
    lines[256] = "        " + P.FPNET6_EDITS_B[0][0].decode()
    lines[266] = "        " + P.FPNET6_EDITS_B[1][0].decode()
    return ("\r\n".join(lines) + "\r\n").encode()


def test_patch_a_three_lines():
    src = fake_sim()
    assert src.count(b"'cuda'") == 4
    out, rec = P.patch_sim(src, "a", check_sha=None)
    assert rec["hits"] == [1, 1, 1]
    assert rec["changed_lines"] == [139, 140, 142]
    assert rec["n_diff_lines"] == 6
    assert out.count(b"'cuda'") == 1
    assert b"fpnet6.ModelBank(em, device='mps')" in out
    assert b"MODELS_FE, [], device='cpu')" in out
    assert b"assert bank.dtype in (torch.float16, torch.float32)" in out
    assert out.count(b"\r\n") == src.count(b"\r\n")


def test_patch_b_adds_line31_and_fpnet6():
    out, rec = P.patch_sim(fake_sim(), "b", check_sha=None)
    assert rec["changed_lines"] == [31, 139, 140, 142]
    assert rec["n_diff_lines"] == 8
    assert b"torch.float16 if device == 'mps' else" in out
    o6, r6 = P.patch_fpnet6(fake_f6(), check_sha=None)
    assert r6["changed_lines"] == [257, 267]
    assert b"device in ('cuda', 'mps')" in o6
    assert b"torch.autocast(self.device, dtype=self.dtype)" in o6


def test_patch_refuses_double_hit():
    src = fake_sim().replace(b"# line 5\r\n", P.SIM_EDITS_A[1][0] + b"\r\n")
    with pytest.raises(AssertionError):
        P.patch_sim(src, "a", check_sha=None)


def test_patch_refuses_wrong_sha():
    with pytest.raises(AssertionError):
        P.patch_sim(fake_sim(), "a")


@pytest.mark.skipif(not TC_SIM.exists(), reason="TC の写しはローカルにだけある")
def test_patch_real_upstream():
    out, rec = P.patch_sim(TC_SIM.read_bytes(), "a")
    assert rec["changed_lines"] == [139, 140, 142]
    out_b, rec_b = P.patch_sim(TC_SIM.read_bytes(), "b")
    assert rec_b["changed_lines"] == [31, 139, 140, 142]
    o6, r6 = P.patch_fpnet6(TC_F6.read_bytes())
    assert r6["changed_lines"] == [257, 267]
    ns = {}
    compile(out.decode(), "simulate_v1ctx_local.py", "exec")
    compile(out_b.decode(), "simulate_v1ctx_local.py", "exec")
    compile(o6.decode(), "fpnet6.py", "exec")
    del ns


def test_run_env_and_argv():
    env = P.run_env({"PYTHONPATH": "/x", "PYTHONHASHSEED": "7"}, "/rd")
    assert env["PYTHONHASHSEED"] == "0"
    assert env["PYTHONPATH"].split(":")[0] == "/rd"
    assert env["OMP_NUM_THREADS"] == "2" and env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "0.6"
    assert env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] == "0.5"
    argv = P.stage1_argv("py")
    assert argv[1] == "work/analysis/fe_v4/simulate_v1ctx_local.py"
    i = argv.index("--engine_models")
    assert argv[i + 1] == "work/fpnet_aprime.pt"
    assert argv[-6:] == ["--shard", "0", "--nshard", "6", "--max_structs", "40"]


def test_first_sids_matches_upstream_rule():
    split = pd.DataFrame(dict(sid=np.arange(100)[::-1], fold=["np", "twin", "syn", "x"] * 25))
    s = J.first_sids(split, n=5)
    ok = np.sort(split[split.fold.isin(["np", "syn"])].sid.values)
    assert s == [int(x) for x in ok[0::6][:5]]


def _rows(order_new=None, perturb=None, nan_new=None):
    F = list(J.L29_COLS) + list(J.INT_COLS) + [f"c{i}" for i in range(86 - len(J.INT_COLS))]
    assert len(F) == 94
    rng = np.random.default_rng(0)
    groups = [0, 1, 2]
    X, y, g, ctx = [], [], [], {}
    for u in groups:
        n = 5
        x = rng.normal(size=(n, 94)).astype(np.float32)
        for c in J.INT_COLS:
            x[:, F.index(c)] = np.arange(n)
        x[:, F.index("fz")] = np.arange(n)[::-1]      # 1 位 = 候補 0
        X.append(x); y.append((np.arange(n) == 0).astype(np.int8)); g.append(np.full(n, u, np.int32))
        ctx[u] = dict(keys=[f"p{u * 10 + i}" for i in range(n)], z_s=np.zeros(3), z_m=np.zeros(3))
    meta = pd.DataFrame(dict(gid=groups, sid=[1, 1, 2], fold="np", src=1, regime="c1", qlib=9,
                             qidx=[[1, 2], [3], [4]], ppm=0.5, target=100.0, seed=21, n_query=[2, 1, 1],
                             n_cand=5, has_truth=1, truth_gen=0, n_gen=0))
    ref = dict(X=np.concatenate(X), y=np.concatenate(y), g=np.concatenate(g), features=F, meta=meta)
    new = dict(X=ref["X"].copy(), y=ref["y"].copy(), g=ref["g"].copy(), features=F, meta=meta.copy())
    nctx = {u: dict(v) for u, v in ctx.items()}
    if order_new is not None:          # 群 0 の候補の順を入れ替える
        perm = np.array(order_new)
        idx = np.flatnonzero(new["g"] == 0)
        new["X"][idx] = ref["X"][idx][perm]
        new["y"][idx] = ref["y"][idx][perm]
        nctx[0] = dict(ctx[0], keys=[ctx[0]["keys"][i] for i in perm])
    if perturb is not None:
        col, frac_rows = perturb
        j = F.index(col)
        new["X"][:frac_rows, j] += 1.0
    if nan_new is not None:
        new["X"][0, F.index(nan_new)] = np.nan
    return ref, new, ctx, nctx


def test_compare_identical_and_reordered():
    ref, new, rc, nc = _rows(order_new=[4, 3, 2, 1, 0])
    c = J.compare(ref, new, rc, nc, {})
    assert c["judge"] == dict(i_exact=True, ii_cols=True, iv_top1=True)
    assert c["per_group"]["order_differs"] == [0]
    assert c["untied"]["n_cells_out"] == 0


def test_compare_col_over_and_l29_ignored():
    ref, new, rc, nc = _rows(perturb=("c0", 1))      # 15 行のうち 1 行 = 6.7% > 1%
    c = J.compare(ref, new, rc, nc, {})
    assert c["judge"]["ii_cols"] is False and c["untied"]["cols_over_judged"] == ["c0"]
    ref, new, rc, nc = _rows(perturb=("mean_tan", 15))   # L29 の列は記録だけ
    c = J.compare(ref, new, rc, nc, {})
    assert c["judge"]["ii_cols"] is True and c["untied"]["l29_frac"]["mean_tan"] == 1.0


def test_compare_one_sided_nan_is_out_and_tied_excluded():
    ref, new, rc, nc = _rows(nan_new="c1")
    c = J.compare(ref, new, rc, nc, {})
    assert c["untied"]["frac_by_col"]["c1"] > 0
    c2 = J.compare(ref, new, rc, nc, {0: "+1:0,4"})     # 群 0 を同点にすると判定から外れる
    assert "c1" not in c2["untied"]["frac_by_col"] and c2["tied"]["n_cells_out"] == 1


def test_compare_int_col_and_keyset():
    ref, new, rc, nc = _rows()
    new["X"][2, ref["features"].index("n_heavy")] += 1
    c = J.compare(ref, new, rc, nc, {})
    assert c["judge"]["i_exact"] is False and c["per_group"]["int_bad"] == {"n_heavy": [0]}
    ref, new, rc, nc = _rows()
    nc[1] = dict(nc[1], keys=["p99"] + nc[1]["keys"][1:])
    c = J.compare(ref, new, rc, nc, {})
    assert c["per_group"]["keyset_bad"] == [1] and c["judge"]["i_exact"] is False


def test_top1_disagree():
    ref, new, rc, nc = _rows()
    j = ref["features"].index("fz")
    for u in (0, 1):
        idx = np.flatnonzero(new["g"] == u)
        new["X"][idx[4], j] = 99.0
    c = J.compare(ref, new, rc, nc, {})
    assert c["top1_fz_untied"]["agree"] == 1 and c["judge"]["iv_top1"] is False


def test_tied_groups_copy():
    spec = pd.DataFrame(dict(sid=[5, 5, 5, 5], mode=[1, 1, 1, -1], adduct_ix=[0, 4, 4, 2]))
    meta = pd.DataFrame(dict(gid=[0, 1], sid=[5, 5], qidx=[[0, 1], [0, 1, 2]]))
    assert J.tied_merged_adduct_groups(meta, spec) == {0: "+1:0,4"}


def test_local_seconds_and_timetable():
    log = "  shard 0: 30/40 structs, 150 queries, 800s (5.3s/q, ETA 1h)\n  shard 0: 40/40 structs, 200 queries, 1160s (5.8s/q, ETA 0h)\n"
    s = J.local_seconds(log)
    assert s == dict(structs=40, of=40, queries=200, seconds=1160.0)
    start = dt.datetime(2026, 12, 2, 8, 0, tzinfo=J.JST)
    t = J.timetable(1.0, start)
    assert t["shard_h"] == round(11349 / 3600, 2)
    # 1.2 + 8 × 3.1525 + 4 × 0.2835 = 27.56 h → 12/03 11:33 ごろ、12/07 12:00 より前
    assert t["iii"] is True and t["k2_fits"] is True
    slow = J.timetable(20.0, start)
    assert slow["iii"] is False
    j = J.judge(dict(judge=dict(i_exact=True, ii_cols=True, iv_top1=True)), s, 19 * 10 ** 9, start)
    assert j["r"] == 1.0 and j["ok"] is True
    j = J.judge(dict(judge=dict(i_exact=True, ii_cols=True, iv_top1=True)), s, 21 * 10 ** 9, start)
    assert j["judge"]["memory"] is False and j["ok"] is False


def test_top1_one_sided_nonfinite_counts_as_disagree():
    ref, new, rc, nc = _rows()
    j = ref["features"].index("fz")
    new["X"][new["g"] == 2, j] = np.nan
    c = J.compare(ref, new, rc, nc, {})
    assert c["top1_fz_untied"]["n"] == 3 and c["top1_fz_untied"]["disagree"] == [2]


def test_k2only_timetable():
    start = dt.datetime(2026, 12, 2, 8, 0, tzinfo=J.JST)
    t = J.timetable_k2only(10.0, start)
    assert t["k2_fits"] is True and len(t["items"]) == 5
    assert J.timetable(10.0, start)["iii"] is False
