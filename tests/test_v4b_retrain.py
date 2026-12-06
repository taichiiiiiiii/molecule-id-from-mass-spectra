import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import v4b_retrain as vr  # noqa: E402


def test_gate_rejects_full_train_bank():
    ok, why = vr.engine_bank_gate(dict(name="fpnet_final", holdout_folds=None))
    assert not ok and "L13" in why


def test_gate_rejects_partial_holdout_and_accepts_author_holdout():
    assert not vr.engine_bank_gate(dict(name="x", holdout_folds=["np", "nplib"]))[0]
    assert vr.engine_bank_gate(dict(name="A", holdout_folds=list(vr.A_HOLDOUT_FOLDS)))[0]


def _rows(seed=0, n=30):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    g = np.repeat(np.arange(3), n // 3).astype(np.int32)
    y = (rng.random(n) < 0.2).astype(np.int8)
    meta = pd.DataFrame(dict(gid=[0, 1, 2], sid=[5, 5, 7], regime=["c1", "c2", "c3"], qlib=[1, 1, 2], n_query=[1, 2, 1],
                             n_cand=[10, 10, 10], has_truth=[1, 0, 1], truth_gen=[0, 0, 0], n_gen=[1, 2, 3],
                             qidx=[[1], [2, 3], [4]]))
    return dict(X=X, y=y, g=g, features=["a", "b", "c", "d"], meta=meta)


def test_compare_rows_identical_and_float_tolerance():
    a, b = _rows(), _rows()
    assert vr.compare_rows(a, b)["ok"]
    b["X"] = b["X"] * (1 + 1e-6)
    r = vr.compare_rows(a, b)
    assert r["ok"] and not r["X_bit_identical"]
    b["X"][0, 1] += 1.0
    r = vr.compare_rows(a, b)
    assert not r["ok"] and r["X_cols_out_of_tol"] == ["b"]


def test_compare_rows_detects_query_change():
    a, b = _rows(), _rows()
    b["meta"].at[1, "qidx"] = [2, 9]
    r = vr.compare_rows(a, b)
    assert not r["ok"] and "qidx" in r["meta_diff_cols"]


def test_check_ranker_format():
    feats = [f"f{i}" for i in range(160)]
    own = dict(features=feats, params={"lr": 0.03}, rounds=500, boosters=["tree\nversion=v4"] * 4)
    ref = dict(features=feats, params={"lr": 0.03, "num_threads": 12}, rounds=500, boosters=["tree"] * 4)
    r = vr.check_ranker(own, feats, ref)
    assert r["ok"] and r["params_diff"] == {"num_threads": [12, None]}
    own2 = dict(own, features=feats[::-1])
    assert not vr.check_ranker(own2, feats, ref)["ok"]


def test_group_mrr():
    s = np.array([3, 2, 1, 1, 2, 3.0]); y = np.array([0, 1, 0, 1, 0, 0]); g = np.array([0, 0, 0, 1, 1, 1])
    r = vr.group_mrr(s, y, g)
    assert r["groups"] == 2 and abs(r["mrr"] - (0.5 + 1 / 3) / 2) < 1e-12 and r["top1"] == 0


def test_generated_notebook_compiles(tmp_path):
    import make_v4b_retrain_ownfp_kernel as mk
    import make_sim1_trial_kernel as base
    spec = tmp_path / "README.md"
    rows = "\n".join(f"| cache/{n} | 1,000 | {'a' * 64} |" for n in ("spec_off.npy", "spec_mz.npy", "spec_it.npy",
                                                                   "spec_meta.parquet", "split.parquet"))
    spec.write_text(rows + "\n")
    v4g = tmp_path / "v4g.json"
    v4g.write_text(json.dumps(dict(files={f"v2_pool/{n}": dict(bytes=1, sha256="b" * 64) for n in (
        "train_structs.parquet", "pool_meta.parquet", "pool_fp.npy", "fp_bits.npy", "pool_frag_off.npy",
        "pool_frag_mass.npy", "train_fp_sel.npy")})))
    files = {f"code/casmi/m{i}.py": "c" * 64 for i in range(17)}
    files.update({f"code/fe_v4/{n}": "d" * 64 for n in ("ctxlib.py", "v1engine.py", "hooks_v1.py", "derive6.py",
                                                       "fragcaps.py", "chemfeat.py")})
    files.update({n: "e" * 64 for n in ("fe_A.pt", "fe_B.pt", "fe_D.pt")})
    v4b = tmp_path / "v4b.json"
    v4b.write_text(json.dumps(dict(files=files)))
    nb, meta = mk.build(spec, v4g, v4b)
    assert base.check(nb) == 4
    assert meta["is_private"] is True and meta["id"] == "taichiiiii/casmi26-v4b-retrain-ownfp"
    assert mk.source_bytes(nb) < 1_000_000
    src = "".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert "MODE = 'wiring'" in src and "OWN_SIM_BANK = None" in src
    assert "--engine_models', 'work/fpnet_a.pt'" in src   # 配線は作者と同じバンク
    # F1: 参照の表の照合が段 1 より前、F2: res の既存パスを消す、F3: 許容 1e-3
    assert src.index("trial1 ref meta sha256 mismatch") < src.index("simulate_v1ctx.py'] + TC_ARGS")
    assert "shutil.rmtree(_res)" in src and "PARITY_TOL = 0.001" in src
    assert meta["kernel_sources"][1] == "taichiiiii/casmi26-v4b-sim1-trial/1"
    pickle.dumps(meta)


def test_classify_stage3_failure():
    assert vr.classify_stage3_failure("x\nValueError: n_splits=4 cannot be greater than the number of groups")["kind"] == "slice_size"
    assert vr.classify_stage3_failure("FileNotFoundError: No such file: feats/x.npz")["kind"] == "wiring"
    assert vr.classify_stage3_failure("Segmentation fault")["kind"] == "unknown"


def test_speed_kernel_compiles_and_saves_no_weights():
    import make_fpnet06_speed_kernel as sp
    nb, meta = sp.build()
    src = "".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    compile(src, "<speed>", "exec")
    assert meta["is_private"] is True and meta["enable_gpu"] is True
    assert "'--steps', str(STEPS)" in src and "/tmp/discard" in src and "/kaggle/working/out/fpnet" not in src
    import re
    ns = {"re": re}
    exec(re.search(r"def parse_steps.*?(?=\ntry:)", sp.RUNNER, re.S).group(0), ns)
    log = "step 0 bce 1 ctr 1 top1 0 el 1 lr 0 5s 9 spec/s\nstep 200 bce 1 ctr 1 top1 0 el 1 lr 0 105s 9 spec/s\n" \
          "step 400 bce 1 ctr 1 top1 0 el 1 lr 0 205s 9 spec/s\n"
    assert ns["rate"](ns["parse_steps"](log)) == 2.0


def test_swap_variants():
    sys.path.insert(0, str(ROOT / "scripts" / "submit"))
    import make_ttp_ownfp_lgbm_kernel as sw
    aprime_fp16 = "b078997018e573cc99dfc527432e656ce8d9d30f12dc4398e8248915bd9da0b8"
    assert sw.DEFAULT_VARIANT == "1a" and sw.INFER_FPNET["1a"]["sha256"] == aprime_fp16
    assert "casmi26-fpnet06-aprime-fp16/out/fpnet_aprime.pt" in sw.new_bank() and aprime_fp16 in sw.new_bank()
    b = sw.new_bank(variant="1b")
    assert "fpnet_full1prime.pt" in b and "PENDING_full1prime" in b and "fpnet_final.pt" not in b


# ---- 配線 v2（#317 issuecomment-7248063565 §4） ----
GOLDEN_TIE = ROOT / "tests" / "golden" / "v4b_trial1_tie_inputs.json"
TRIAL1_META_LOCAL = Path.home() / ".hermes/profiles/massspec/workspace/casmi_daily/rca317_20261129/trial1_rows_0_p000_meta.parquet"
SPEC_META_LOCAL = ROOT / "data/casmi26-spec-cache/cache/spec_meta.parquet"
FEATURES_94 = [
    "lib_max", "lib_mean", "lib_top3", "lib_nspec", "lib_cos", "lib_max_rank", "lib_gap", "lib_grp_max", "lib_hit",
    "lib_same_adduct", "ap", "a1", "best_tan", "top_tan", "mean_tan", "ap_rank", "ap_gap", "ap_grp_max", "top_sim",
    "ap_np", "best_tan_np", "top_sim_np", "ap_np_gap", "ap_sum", "n_analog_hi", "tan_zero_shift", "fz", "fz_z",
    "fz_rank", "fz_gap", "fz_norm", "fz_top", "fz_softmax", "fz_grp_ent", "fz_grp_gap", "fz_single", "fz_single_gap",
    "fz_merged", "fz_merged_gap", "fp_cos", "fp_tan", "fp_ll", "fp_ll_gap", "el_c", "el_n", "el_o", "el_sum", "el_rank",
    "fr_int", "fr_int_mean", "fr_cnt", "fr_top10", "fr_strict", "fr_rank", "fr_gap", "fr_z", "fr_n", "sf_int", "sf_cnt",
    "sf_top10", "sf_rank", "sf_gap", "formula_share", "n_formula", "formula_is_top", "mass_ppm", "mass_ppm_rank",
    "n_heavy", "fp_bits", "n_cand", "n_query", "n_pos", "n_neg", "target_mass", "q_npeaks", "lib_x_fz", "ap_x_fz",
    "agree_lib", "agree_ap", "fr_x_fz", "is_gen", "gen_parent_sim", "gen_steps", "gen_parent_tan", "n_gen",
    "gen_rank_fz", "xs_max", "xs_mean", "xs_merged", "xs_gap", "xs_rank", "xs_z", "xs_top", "xs_grp_gap",
]   # 試走 1 の rows_0_p000.npz の features（TC v1 エンジンの FEATURES）


def _golden_tie_inputs():
    d = json.loads(GOLDEN_TIE.read_text())
    meta = pd.DataFrame(d["meta"])
    sm = pd.DataFrame([dict(row=int(k), sid=v[0], mode=v[1], adduct_ix=v[2]) for k, v in d["spec_rows"].items()])
    sm = sm.set_index("row").astype({"sid": "int64", "mode": "int8", "adduct_ix": "int16"})
    return d, meta, sm


def test_column_partition_68_26():
    assert len(vr.MERGED_INDEP_COLS) == 68 and len(vr.MERGED_DEP_COLS) == 26
    assert sorted(vr.MERGED_INDEP_COLS + vr.MERGED_DEP_COLS) == sorted(FEATURES_94) and len(FEATURES_94) == 94
    # 68 列は rows の features の並びのまま
    assert list(vr.MERGED_INDEP_COLS) == [f for f in FEATURES_94 if f in vr.MERGED_INDEP_COLS]
    # §4: FEATURES の先頭 26 列（L 節・A 節）、fz_single*、xs_* は 68 列の側。*_x_fz・agree_*・gen_rank_fz は 26 列の側
    assert set(FEATURES_94[:26]) <= set(vr.MERGED_INDEP_COLS)
    assert {"fz_single", "fz_single_gap", "fp_bits"} <= set(vr.MERGED_INDEP_COLS)
    assert all(c.startswith(("fz", "fp_", "el_")) or c.endswith("_x_fz") or c.startswith("agree_") or c == "gen_rank_fz"
               for c in vr.MERGED_DEP_COLS)
    assert len(vr.FRAG_COLS) == 9 and len(vr.XS_COLS) == 8


def test_tied_groups_trial1_are_the_fixed_27():
    import make_v4b_retrain_ownfp_kernel as mk
    d, meta, sm = _golden_tie_inputs()
    assert d["source"]["meta_sha256"] == mk.TRIAL1["meta_sha256"]
    tied = vr.tied_merged_adduct_groups(meta, sm)
    assert tuple(tied) == mk.TIED_GIDS and len(tied) == 27
    assert int(meta[meta.gid.isin(list(tied))].n_cand.sum()) == 2626
    assert int(meta[~meta.gid.isin(list(tied))].n_cand.sum()) == 14964 and len(meta) - len(tied) == 173
    from collections import Counter
    c = Counter(tied.values())
    assert len(c) == 7 and c["+1:0,4"] == 11 and c["-1:6,8"] == 5 and c["+1:0,4,5"] == 3 and c["+1:0,1"] == 2
    assert tied[101] == "+1:0,1" and c["+1:0,5|-1:8,9"] == 2


def test_tied_groups_golden_matches_real_files():
    import hashlib
    import pytest
    if not (TRIAL1_META_LOCAL.exists() and SPEC_META_LOCAL.exists()):
        pytest.skip("試走 1 の meta / spec_meta が手元に無い（CI）")
    d, meta_g, sm_g = _golden_tie_inputs()
    assert hashlib.sha256(SPEC_META_LOCAL.read_bytes()).hexdigest() == d["source"]["spec_meta_sha256"]
    meta = pd.read_parquet(TRIAL1_META_LOCAL)
    sm = pd.read_parquet(SPEC_META_LOCAL, columns=["sid", "mode", "adduct_ix"])
    assert vr.tied_merged_adduct_groups(meta, sm) == vr.tied_merged_adduct_groups(meta_g, sm_g)


def test_tied_groups_rule_first16_and_polarity():
    # 照会 17 本: 先頭 16 本では [M+H]+ 8 本・[M+Na]+ 8 本で同点、17 本目は数えない
    sm = pd.DataFrame(dict(sid=[7] * 20, mode=[1] * 17 + [-1] * 3, adduct_ix=[0] * 8 + [4] * 8 + [4] + [6, 8, 6]))
    meta = pd.DataFrame(dict(gid=[0, 1, 2], sid=[7, 7, 7],
                             qidx=[list(range(17)), [17, 18, 19], [0, 8, 17, 18]]))
    t = vr.tied_merged_adduct_groups(meta, sm)
    # 群 0: 先頭 16 本で 8:8 の同点。群 1: 負 [6,8,6] は 6 が多い → 同点なし。群 2: 正 0,4 が 1:1、負 6,8 が 1:1
    assert t == {0: "+1:0,4", 2: "+1:0,4|-1:6,8"}
    import pytest
    with pytest.raises(AssertionError):
        vr.tied_merged_adduct_groups(pd.DataFrame(dict(gid=[0], sid=[9], qidx=[[0]])), sm)


def _rows94(seed=0):
    rng = np.random.default_rng(seed)
    sizes = [5, 4, 6, 3]           # gid 10..13
    g = np.concatenate([np.full(n, 10 + i, np.int64) for i, n in enumerate(sizes)])
    X = rng.normal(size=(len(g), 94)).astype(np.float32)
    F = list(FEATURES_94)
    X[:, [F.index(c) for c in vr.XS_COLS]] = 0.0
    y = np.zeros(len(g), np.int8); y[[0, 6]] = 1
    meta = pd.DataFrame(dict(gid=[10, 11, 12, 13], sid=[1, 1, 2, 2], regime=["c1", "c2", "c3", "c1"], qlib=[0] * 4,
                             n_query=[2, 2, 1, 3], n_cand=sizes, has_truth=[1, 1, 0, 0], truth_gen=[0] * 4,
                             n_gen=[0] * 4, qidx=[[1, 2], [3, 4], [5], [6, 7, 8]]))
    return dict(X=X, y=y, g=g, features=F, meta=meta)


def _copy(r):
    return dict(X=r["X"].copy(), y=r["y"].copy(), g=r["g"].copy(), features=list(r["features"]), meta=r["meta"].copy())


TIED_SYN = {11: "+1:0,4", 13: "-1:6,8"}


def test_compare_rows_v2_identical_and_dep_cols_only_recorded():
    a = _rows94()
    r = vr.compare_rows_v2(a, _copy(a), TIED_SYN)
    assert r["ok"] and r["untied"]["bit_identical"] and r["untied"]["n_groups"] == 2 and r["untied"]["n_rows"] == 11
    assert r["tied"]["n_rows"] == 7 and r["xs_all_zero"] == dict(ref=True, new=True) and not r["fr_dropped"]
    # 同点の群（gid 11）の 26 列だけが変わる → ok のまま、組ごとに記録
    b = _copy(a)
    F = a["features"]
    m11 = a["g"] == 11
    for c in vr.MERGED_DEP_COLS:
        b["X"][m11, F.index(c)] += 1.0
    r = vr.compare_rows_v2(a, b, TIED_SYN)
    assert r["ok"] and r["judge"] == dict(j2_exact=True, j3_untied_all_cols=True, j4_tied_indep_cols=True)
    s = r["tied_sets"]["+1:0,4"]
    assert s["dep_groups_out_of_tol"] == [11] and s["dep_n_rows_out_of_tol"] == 4 and s["dep_n_cells_out_of_tol"] == 4 * 26
    assert s["dep_cols_out_of_tol"] == list(vr.MERGED_DEP_COLS)          # 切らない（26 > 20）
    assert r["tied_sets"]["-1:6,8"]["dep_groups_bit_identical"] == [13]
    assert len(r["X_cols_out_of_tol"]) == 26 and not r["X_bit_identical"]


def test_compare_rows_v2_judgements_fail():
    a = _rows94()
    F = a["features"]
    # 判定 3: 同点の無い群の、merged ビューに依存する列でも外れたら NG（H4）
    b = _copy(a); b["X"][a["g"] == 10, F.index("fz")] += 1.0
    r = vr.compare_rows_v2(a, b, TIED_SYN)
    assert not r["ok"] and not r["judge"]["j3_untied_all_cols"] and r["untied"]["groups_out_of_tol"] == [10]
    assert r["untied"]["cols_out_of_tol"] == ["fz"]
    # 判定 4: 同点の群の 68 列（lib_max）が外れたら NG
    b = _copy(a); b["X"][a["g"] == 13, F.index("lib_max")] += 1.0
    r = vr.compare_rows_v2(a, b, TIED_SYN)
    assert not r["ok"] and r["judge"]["j3_untied_all_cols"] and not r["judge"]["j4_tied_indep_cols"]
    assert r["tied"]["indep_cols_out_of_tol"] == ["lib_max"] and r["tied_sets"]["-1:6,8"]["indep_n_cells_out_of_tol"] == 3
    # xs_* が 0 でなくなったら外れ
    b = _copy(a); b["X"][a["g"] == 11, F.index("xs_max")] = 0.5
    r = vr.compare_rows_v2(a, b, TIED_SYN)
    assert not r["judge"]["j4_tied_indep_cols"] and not r["xs_all_zero"]["new"]
    # 許容の中（1e-6 の相対）は ok、ただしビット単位では違うと記録
    b = _copy(a); b["X"] = b["X"] * np.float32(1 + 1e-6)
    r = vr.compare_rows_v2(a, b, TIED_SYN)
    assert r["ok"] and not r["untied"]["bit_identical"]
    # 判定 2: y・meta・features
    b = _copy(a); b["y"][1] = 1
    assert not vr.compare_rows_v2(a, b, TIED_SYN)["judge"]["j2_exact"]
    b = _copy(a); b["meta"].at[2, "qidx"] = [9]
    r = vr.compare_rows_v2(a, b, TIED_SYN)
    assert not r["ok"] and "qidx" in r["meta_diff_cols"]
    b = _copy(a); b["features"] = F[::-1]
    r = vr.compare_rows_v2(a, b, TIED_SYN)
    assert not r["ok"] and not r["comparable"]
    # 同点の一覧に rows に無い群があれば NG
    assert not vr.compare_rows_v2(a, _copy(a), {**TIED_SYN, 99: "x"})["ok"]
    # 列の分け方が 94 列と合わなければ比べない
    c = _copy(a); c["features"] = F[:-1] + ["other"]
    d = _copy(c)
    assert not vr.compare_rows_v2(c, d, TIED_SYN)["cols_partition_ok"]


def test_compare_rows_v2_frag_cols_dropped_above_600():
    a = _rows94()
    F = a["features"]
    b = _copy(a); b["X"][a["g"] == 11, F.index("fr_int")] += 1.0
    assert not vr.compare_rows_v2(a, b, TIED_SYN)["ok"]
    a2, b2 = _copy(a), _copy(b)
    a2["meta"]["n_cand"] = [5, 601, 6, 3]; b2["meta"]["n_cand"] = [5, 601, 6, 3]
    r = vr.compare_rows_v2(a2, b2, TIED_SYN)
    assert r["fr_dropped"] and r["n_indep_cols_judged"] == 59 and r["ok"]


def test_compare_rows_v1_lists_all_cols():
    a = _rows94(); b = _copy(a)
    b["X"][:, :30] += 1.0
    assert len(vr.compare_rows(a, b)["X_cols_out_of_tol"]) == 30


def test_generated_notebook_wiring_v2(tmp_path):
    import make_v4b_retrain_ownfp_kernel as mk
    nb, _ = _build_nb(tmp_path)
    src = "".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    compile(src, "<v4b>", "exec")
    assert f"TIED_GIDS = {mk.TIED_GIDS!r}" in src and len(mk.TIED_GIDS) == 27
    i_stage1 = src.index("simulate_v1ctx.py'] + TC_ARGS")
    run1 = src.index("p = subprocess.run(cmd, cwd=str(R), env=env")
    # (c) 同点の一覧の照合は段 1 より前で、違えば tie_list_mismatch
    assert src.index("tie_list_mismatch") < i_stage1 and "tied_merged_adduct_groups(_ref_meta_df, _sm)" in src
    # (b) 段 1 と同じ env の子でハッシュの設定を記録（段 1 の起動より前）
    assert src.index("HASH_PROBE_SRC], cwd=str(R), env=env") < run1 and "sys.flags.hash_randomization" in src
    # (e) PYTHONHASHSEED を決めない（v1 と同じ env）
    assert "env = dict(os.environ, **TC_ENV, CUDA_VISIBLE_DEVICES='0')" in src
    assert "'PYTHONHASHSEED':" not in src and "PYTHONHASHSEED=" not in src.replace("PYTHONHASHSEED=os.environ", "")
    assert "PYTHONHASHSEED" not in json.dumps(mk.base.TC_ENV)
    # (a) rows を out/ に写す（比べる前）
    assert src.index("shutil.copy2(sim / _n, OUT / _n)") < src.index("compare_rows_v2(load_rows(ref_npz")
    # (d) 判定 1〜4
    assert "REPORT['judge_v2'] = dict(j1_other_checks=j1, **cmp['judge'])" in src
    assert "compare_rows(load_rows" not in src


def _build_nb(tmp_path):
    import make_v4b_retrain_ownfp_kernel as mk
    spec = tmp_path / "README.md"
    rows = "\n".join(f"| cache/{n} | 1,000 | {'a' * 64} |" for n in ("spec_off.npy", "spec_mz.npy", "spec_it.npy",
                                                                   "spec_meta.parquet", "split.parquet"))
    spec.write_text(rows + "\n")
    v4g = tmp_path / "v4g.json"
    v4g.write_text(json.dumps(dict(files={f"v2_pool/{n}": dict(bytes=1, sha256="b" * 64) for n in (
        "train_structs.parquet", "pool_meta.parquet", "pool_fp.npy", "fp_bits.npy", "pool_frag_off.npy",
        "pool_frag_mass.npy", "train_fp_sel.npy")})))
    files = {f"code/casmi/m{i}.py": "c" * 64 for i in range(17)}
    files.update({f"code/fe_v4/{n}": "d" * 64 for n in ("ctxlib.py", "v1engine.py", "hooks_v1.py", "derive6.py",
                                                       "fragcaps.py", "chemfeat.py")})
    files.update({n: "e" * 64 for n in ("fe_A.pt", "fe_B.pt", "fe_D.pt")})
    v4b = tmp_path / "v4b.json"
    v4b.write_text(json.dumps(dict(files=files)))
    return mk.build(spec, v4g, v4b)


def test_hash_probe_reports_env(tmp_path):
    import os
    import subprocess
    import make_v4b_retrain_ownfp_kernel as mk
    for seed, rnd in (("0", 0), (None, 1)):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
        if seed is not None:
            env["PYTHONHASHSEED"] = seed
        o = json.loads(subprocess.run([sys.executable, "-c", mk.HASH_PROBE_SRC], env=env, capture_output=True,
                                      text=True, check=True).stdout.strip().splitlines()[-1])
        assert o["PYTHONHASHSEED"] == seed and o["hash_randomization"] == rnd


def test_compare_rows_v2_nonfinite_is_out_of_tol():
    # レビュー major: NaN > tol は False なので、片方だけが NaN のセルを明示的に外れにする
    a = _rows94()
    F = a["features"]
    b = _copy(a); b["X"][a["g"] == 10, F.index("lib_max")] = np.nan
    r = vr.compare_rows_v2(a, b, TIED_SYN)
    assert not r["ok"] and not r["judge"]["j3_untied_all_cols"] and r["X_nonfinite"] == dict(ref=0, new=5)
    b = _copy(a); b["X"][a["g"] == 11, F.index("n_cand")] = np.inf
    r = vr.compare_rows_v2(a, b, TIED_SYN)
    assert not r["judge"]["j4_tied_indep_cols"] and r["judge"]["j3_untied_all_cols"]
    # 両方が同じ位置で NaN・同じ inf なら差 0
    a2 = _copy(a); a2["X"][0, F.index("lib_max")] = np.nan; a2["X"][1, F.index("ap")] = -np.inf
    r = vr.compare_rows_v2(a2, _copy(a2), TIED_SYN)
    assert r["ok"] and r["X_max_abs_diff"] == 0.0
    b = _copy(a2); b["X"][1, F.index("ap")] = np.inf
    assert not vr.compare_rows_v2(a2, b, TIED_SYN)["ok"]
    # v1 の compare_rows も同じ
    b = _copy(a); b["X"][0, 0] = np.nan
    assert not vr.compare_rows(a, b)["ok"]


def test_compare_rows_v2_missing_meta_column():
    a = _rows94()
    b = _copy(a); b["meta"] = b["meta"].drop(columns=["regime"])
    r = vr.compare_rows_v2(a, b, TIED_SYN)
    assert not r["ok"] and not r["judge"]["j2_exact"] and "missing:regime" in r["meta_diff_cols"]
