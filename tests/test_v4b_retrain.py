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
    assert sw.DEFAULT_VARIANT == "1a" and sw.INFER_FPNET["1a"]["sha256"] == "PENDING_Aprime"
    assert "fpnet_aprime.pt" in sw.new_bank() and "PENDING_Aprime" in sw.new_bank()
    b = sw.new_bank(variant="1b")
    assert "fpnet_full1prime.pt" in b and "PENDING_full1prime" in b and "fpnet_final.pt" not in b
