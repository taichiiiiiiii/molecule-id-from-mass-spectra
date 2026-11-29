"""#187 (a) 版 1a の段 3 に付加イオンの族 adll を足す変種（make_v4b_s3_adll_kernel.py・adll_family.py）のテスト。"""
import difflib
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
import adll_family as AF  # noqa: E402
import adduct_ll_queryfold as AQ  # noqa: E402
import make_v4b_s3_adll_kernel as mv  # noqa: E402
import ranker_query_fold_cv as cvt  # noqa: E402

mk = mv.mk


def _committed():
    return (json.loads((mv.KDIR / "notebook.ipynb").read_text()), json.loads((mv.KDIR / "kernel-metadata.json").read_text()))


def _base():
    nb, _ = _committed()
    return mk.build_s3(mv.exp_from(nb))


# ---------------------------------------------------------------- 写したファイルと生成物
@pytest.mark.parametrize("rel", sorted(mv.COPIED_SHA256))
def test_copied_files_are_byte_identical_to_source_prs(rel):
    assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == mv.COPIED_SHA256[rel]


def test_committed_equals_generator_and_compiles():
    nb, meta = _committed()
    assert mv.build(mv.exp_from(nb)) == (nb, meta)
    assert mk.base.check(nb) == 5
    assert mk.source_bytes(nb) < 1_000_000


def test_only_planned_cells_and_metadata_change():
    nb, meta = _committed()
    bnb, bmeta = _base()
    assert [c["cell_type"] for c in nb["cells"]] == ["markdown"] + ["code"] * 5
    for i in (1, 2, 3):   # 2 つのモジュールと定数のセルは #339 と同じ
        assert nb["cells"][i] == bnb["cells"][i]
    assert {k for k in meta if meta[k] != bmeta.get(k)} == {"id", "title", "competition_sources"}
    assert meta["id"] == mv.SLUG and meta["is_private"] is True and meta["enable_gpu"] is False
    assert meta["kernel_sources"] == bmeta["kernel_sources"] and meta["dataset_sources"] == bmeta["dataset_sources"]
    assert meta["competition_sources"] == [mv.COMP]


def test_runner_diff_is_exactly_the_edits():
    nb, _ = _committed()
    bnb, _ = _base()
    base_r, new_r = mk._src(bnb["cells"][4]), mk._src(nb["cells"][5])
    assert mv.apply_edits(base_r) == new_r
    d = list(difflib.ndiff(base_r.splitlines(keepends=True), new_r.splitlines(keepends=True)))
    removed = sorted(x[2:] for x in d if x.startswith("- "))
    exp_removed = sorted(sum(([ln for ln in old.splitlines(keepends=True) if ln not in new.splitlines(keepends=True)]
                              for _, old, new, _ in mv.EDITS), []))
    assert removed == exp_removed
    # ハイパラ（段 3 の引数・CV の道具）は元のまま: 段 3・CV を起こす行の数は元と同じで、変種の行は adll_stage の中だけ
    for s in ("train_v4_ranker.py', '--no_lock', '--fams', STAGE3_FAMS", "'cv', '--rows'] + rows_files"):
        assert base_r.count(s) == new_r.count(s) == 1


def test_adll_cell_modules_match_repo_bytes():
    nb, _ = _committed()
    src = mk._src(nb["cells"][4])
    g = {}
    exec(src.split("# ---- #187 adll: モジュール")[0], g)
    mods = {rel: (s, sha) for rel, s, sha in g["ADLL_MODULES"]}
    assert set(mods) == {"scripts/research/adduct_ll_queryfold.py", "scripts/train/adll_family.py"}
    for rel, (s, sha) in mods.items():
        assert s.encode("utf-8") == (ROOT / rel).read_bytes()
        assert hashlib.sha256(s.encode("utf-8")).hexdigest() == sha
    assert "def adll_stage(" in src and "ADLL_DONE = ('compared', 'stopped_l13')" in src


def test_predictor_settings_are_pr344_defaults():
    assert AQ.LGB_PARAMS == {"objective": "binary", "seed": 0, "verbose": -1, "num_threads": 6}
    assert AQ.NUM_ROUNDS == 100
    assert tuple(AQ.LABELS) == AF.LABELS
    assert tuple(AQ.HOLD_FOLDS) == ("np", "nplib", "syn", "plusk", "twin")


# ---------------------------------------------------------------- 族の定義
def test_libs_and_names():
    assert AF.ENVEDA_LIBS == (0, 9)
    assert list(AF.COLS) == sorted(AF.COLS)
    assert AF.ONLY == ("adll:adll", "adll:adll_gap", "adll:adll_rank")
    assert AF.feature_layout_ok(["a", "b"] + list(AF.RANKER_NAMES), ["a", "b"])
    assert not AF.feature_layout_ok(list(AF.RANKER_NAMES) + ["a", "b"], ["a", "b"])


def test_pred_fold_deterministic_and_balanced():
    keys = [f"K{i:013d}" for i in range(5000)]
    f = np.array([AF.pred_fold(k) for k in keys])
    assert f.min() == 0 and f.max() == 4
    assert np.array_equal(f, [AF.pred_fold(k) for k in keys])
    assert np.bincount(f).min() > 900
    assert AF.pred_fold("ABC") == int(hashlib.sha256(b"ABC").hexdigest(), 16) % 5


def test_query_labels():
    assert AF.query_labels(["[M+H]+", "[M+K]+", "[M+H]+"]).tolist() == [1, 0, 0, 0]
    assert AF.query_labels(["[M-H]-", "[M+CH2O2-H]-", "[M+Na]+"]).tolist() == [0, 1, 1, 1]
    assert AF.query_labels([]).tolist() == [0, 0, 0, 0]


def test_family_block_values_rank_gap_and_nan():
    y = np.array([1, 0, 0, 1])
    P = np.array([[0.9, 0.1, 0.1, 0.5], [0.5, 0.5, 0.5, 0.5], [0.9, 0.1, 0.1, 0.5], [np.nan, 0.1, 0.1, 0.1],
                  [1.0, 0.0, 0.0, 1.0]])
    F = AF.family_block(y, P, True)
    ll = lambda p: sum(yi * np.log(pi) + (1 - yi) * np.log(1 - pi) for yi, pi in zip(y, np.clip(p, 1e-6, 1 - 1e-6)))
    i_ll, i_gap, i_rank = (AF.COLS.index(c) for c in ("adll", "adll_gap", "adll_rank"))
    for r in (0, 1, 2, 4):
        assert F[r, i_ll] == pytest.approx(ll(P[r]), rel=1e-5)
    assert np.isnan(F[3]).all()
    # 行 4 が最大（p が 1/0 でも 1e-6 で切るので有限）→ 1 位。行 0 と 2 は同点 → どちらも 2 位（最小の順位）。行 1 は 4 位
    assert F[:, i_rank][[4, 0, 2, 1]].tolist() == [1, 2, 2, 4]
    assert F[4, i_gap] == 0 and F[0, i_gap] == pytest.approx(F[0, i_ll] - F[4, i_ll])
    assert np.isfinite(F[[0, 1, 2, 4]]).all()


def test_family_block_non_enveda_is_all_nan():
    F = AF.family_block([1, 0, 0, 0], np.full((3, 4), 0.5), False)
    assert F.shape == (3, 3) and np.isnan(F).all()
    assert AF.family_block([1, 0, 0, 0], np.zeros((0, 4)), True).shape == (0, 3)


def test_family_npz_is_read_by_cv_tool_with_nan(tmp_path):
    b1 = AF.family_block([1, 0, 0, 0], np.array([[0.9, 0.1, 0.1, 0.1], [0.2, 0.1, 0.1, 0.1]]), True)
    b2 = AF.family_block([1, 0, 0, 0], np.full((3, 4), 0.5), False)
    AF.write_family_npz(tmp_path / "ctx_s0_c000.npz", [7, 9], [b1, b2])
    d, names = cvt.load_family(str(tmp_path))
    assert names == list(AF.COLS) and set(d) == {7, 9}
    assert np.allclose(d[7], b1) and np.isnan(d[9]).all() and d[9].shape == (3, 3)


def test_training_set_and_oof(tmp_path):
    st = pd.DataFrame(dict(inchikey14=[f"I{i:013d}" for i in range(40)], key=[f"K{i:013d}" for i in range(40)],
                           rawkey=[f"R{i:013d}" for i in range(40)], sid=range(40)))
    st["fold"] = ["np"] * 5 + ["syn"] * 5 + ["train"] * 30
    st.loc[39, "key"] = st.key[2]          # 別名: 照会 fold の構造と同じ scorer_key → 外す
    tr, keys, cnt = AF.training_set(st, st.inchikey14, AQ.exclusion, AQ.HOLD_FOLDS)
    assert len(tr) == 29 and cnt["excluded"] == 11 and cnt["hit_scorer_key_not_raw"] == 1 and cnt["leak_check"] == dict(raw=0, key=0, rawkey=0)
    assert not set(keys) & set(st.key[:10])

    class FakeB:
        def __init__(self, n):
            self.n = n

        def predict(self, X):
            return np.full(len(X), self.n / 100.0)

    class FakeLgb:
        seen = []

        @staticmethod
        def Dataset(X, label, free_raw_data=True):
            FakeLgb.seen.append(len(X))
            return (X, label)

        @staticmethod
        def train(params, ds, num_boost_round):
            return FakeB(len(ds[0]))

    X = np.zeros((len(keys), 3), np.float32)
    Y = np.zeros((len(keys), 4))
    models, tk, folds = AF.fit_predictors(X, Y, keys, {}, 1, lgb=FakeLgb)
    for k in range(5):
        assert tk[k] == {kk for kk, f in zip(keys, folds) if f != k}
        assert all(AF.pred_fold(kk) != k for kk in tk[k])
    # どの学習の構造も、自分を含まない模型で採点される。含む模型を渡すと止まる
    assert AF.check_oof(list(keys) + [None, "NEWKEY0000000"], tk)["n_bad"] == 0
    bad = {k: set(keys) for k in range(5)}
    with pytest.raises(AssertionError):
        AF.check_oof(list(keys), bad)
    P = AF.predict(models, list(keys[:3]) + [None], np.zeros((4, 3)), np.array([True, False, True, True]))
    assert np.isnan(P[1]).all() and np.isnan(P[3]).all() and np.isfinite(P[[0, 2]]).all()


def _l13_df():
    rows = []
    for t in ("np", "syn"):
        for q in range(40):
            ug = hash((t, q)) % 10**9
            for j in range(5):
                rows.append(dict(ug=ug, fold=t, regime="c1", y=1.0 if j == 0 else 0.0, finite=True, in_pred_train=(j == 3),
                                 adll_rank=float(j + 1)))
    return pd.DataFrame(rows)


def test_l13_counts_and_gate_pass():
    c = AF.l13_counts(_l13_df())
    assert c["np|c1"]["n_queries"] == 40 and c["np|c1"]["truth_top1_by_adll"] == 1.0
    assert c["all|all"]["in_pred_train_truth"] == 0.0 and c["np|c1"]["in_pred_train_decoy"] == 0.25
    g = AF.l13_gate(c, 0.99)
    assert g["ok"] and g["reasons"] == []


def test_l13_gate_stops():
    df = _l13_df()
    df.loc[(df.fold == "syn") & (df.y == 0) & (df.ug % 3 == 0), "finite"] = False   # 偽物だけ NaN
    c = AF.l13_counts(df)
    g = AF.l13_gate(c, 0.99)
    assert not g["ok"] and any(r.startswith("G1 syn|c1") for r in g["reasons"])
    assert not AF.l13_gate(AF.l13_counts(_l13_df()), 0.90)["ok"]                     # G2
    df2 = _l13_df(); df2.loc[df2.y > 0, "in_pred_train"] = True
    assert any(r.startswith("G0") for r in AF.l13_gate(AF.l13_counts(df2), 0.99)["reasons"])
    small = _l13_df(); small = small[small.ug.isin(small.ug.unique()[:10])].copy()   # 照会 < 30 のセルは G1 に使わない
    small.loc[small.y == 0, "finite"] = False
    assert not any(r.startswith("G1") for r in AF.l13_gate(AF.l13_counts(small), 0.99)["reasons"])


def test_src_class_and_provenance_record():
    src = np.array([1, 2, 3, 0])
    assert [AF.src_class(p, src) for p in (-1, 0, 1, 2, 3)] == ["gen", "pool_train_only", "pool_coconut_only", "pool_both",
                                                                "pool_other"]
    df = pd.DataFrame(dict(ug=[1, 1, 1, 2, 2], fold="np", regime="c1", y=[1, 0, 0, 1, 0], finite=[True, True, False, True, True],
                           in_pred_train=[False, True, False, False, False], src=["pool_both", "pool_train_only", "gen", "pool_both",
                                                                                   "pool_coconut_only"],
                           adll=[-1.0, -0.5, np.nan, -2.0, -3.0], adll_rank=[2.0, 1.0, np.nan, 1.0, 2.0]))
    pr = AF.l13_provenance(df)
    assert pr["np"]["pool_train_only|in_pred_train=True"]["decoy_above_truth"] == 1.0
    assert pr["np"]["pool_coconut_only|in_pred_train=False"]["decoy_above_truth"] == 0.0
    assert pr["np"]["gen|in_pred_train=False"]["nan_decoy"] == 1.0
    assert pr["np"]["pool_both|in_pred_train=False"]["n_truth_rows"] == 2 and set(pr) == {"np", "all"}


def test_save_predictors(tmp_path):
    class M:
        def __init__(self, s):
            self.s = s

        def model_to_string(self):
            return self.s

    models = {k: [M(f"{k}{j}") for j in range(4)] for k in range(5)}
    r = AF.save_predictors(tmp_path / "p.pkl", models, {k: {"a"} for k in range(5)})
    import pickle
    b = pickle.load(open(tmp_path / "p.pkl", "rb"))
    assert r["n_models"] == 20 and b["labels"] == list(AF.LABELS) and b["models"][3][2] == "32"
    assert r["sha256"] == hashlib.sha256((tmp_path / "p.pkl").read_bytes()).hexdigest()


def test_kernel_exits_are_the_preregistered_ones():
    nb, _ = _committed()
    src = mk._src(nb["cells"][4])
    for s in ("rep['status'] = 'stopped_l13'", "rep['status'] = 'stopped_time'", "rep['status'] = 'compared_stage3_failed'",
              "need = 1.5 * (float(REPORT['cv_run']['wall_s']) + float(REPORT['stage3']['wall_s']))",
              "AF.save_predictors(Path('/kaggle/working') / 'adll_predictors.pkl', models, tk)"):
        assert src.count(s) >= 1, s
    assert src.count("shutil.copytree(fd, OUT / 'feats_adll')") == 1
    runner = mk._src(nb["cells"][5])
    assert runner.count("REPORT['status'] = 'adll_' + str(REPORT['adll'].get('status'))") == 1
