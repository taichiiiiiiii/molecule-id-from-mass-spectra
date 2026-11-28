"""Issue #308: 版 A の提出の形のノート（生成・送信サイズ・compile・fallback と打ち切り）と、版 A の段の部品・学習の型。"""
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


MKA = _load("make_version_a_kernel", "scripts/kaggle/make_version_a_kernel.py")
VA = _load("version_a", "scripts/kaggle/version_a.py")
TR = _load("train_submit_ranker", "scripts/kaggle/train_submit_ranker.py")
DM = _load("version_a_devmatch", "scripts/kaggle/version_a_devmatch.py")
FRAG = "data/ext/frag/frag_rescore.py"   # git の外。CI では代わりの小さなファイルで作る
DEVMATCH_JSON = ROOT / "docs/experiments/runs_2026-11-29_night/version_a_devmatch_308.json"


def _root(tmp_path) -> Path:
    r = tmp_path / "repo"
    for f in MKA.CODE_FILES:
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        src = ROOT / f
        if src.is_file():
            shutil.copy(src, r / f)
        else:
            assert f == FRAG, f"リポジトリに無いコード: {f}"
            (r / f).write_text("def score_molecule(spectra, smiles, cfg=None, cache=None):\n    return [None] * len(smiles)\n")
    return r


# ---------------------------------------------------------------- ノート
def test_notebook_size_compile_and_roundtrip(tmp_path):
    r = _root(tmp_path)
    nb, info = MKA.build_notebook(r, commit="abc")
    assert info["push_bytes"] < MKA.MK.MAX_PUSH_BYTES == 1_000_000
    assert sorted(info["manifest"]) == sorted(MKA.CODE_FILES)
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 2
    for c in code:
        compile("".join(c["source"]), "<cell>", "exec")
        assert c["outputs"] == [] and c["execution_count"] is None
    setup = "".join(code[0]["source"])
    blob = setup.split('BLOB = "', 1)[1].split('"', 1)[0]
    files = MKA.MK.unpack(blob)
    for f in MKA.CODE_FILES:
        assert files[f] == (r / f).read_bytes()
    for must in ("scripts/kaggle/version_a.py", "scripts/features/add_glacier_match.py", "scripts/features/neighbour_ref.py",
                 "scripts/kaggle/e2e_timing.py", "scripts/features/relativize.py", "scripts/bench/glacier_counts.py"):
        assert must in files
    assert 'find("ranker_version_a.txt")' in setup and "MANIFEST_version_a.json" in setup
    assert MKA.run_params(nb) == dict(commit="abc", deadline_secs=16200)


def test_size_and_compile_gates_fire(tmp_path, monkeypatch):
    r = _root(tmp_path)
    monkeypatch.setattr(MKA.MK, "MAX_PUSH_BYTES", 1000)
    with pytest.raises(AssertionError, match="送信サイズ"):
        MKA.build_notebook(r, commit="abc")
    monkeypatch.undo()
    (r / "scripts/kaggle/version_a.py").write_text("def broken(:\n")
    with pytest.raises(SyntaxError):
        MKA.build_notebook(r, commit="abc")


def test_kernel_metadata():
    m = MKA.kernel_metadata()
    assert m["enable_gpu"] is True and m["is_private"] is True and m["enable_internet"] is False
    assert m["machine_shape"] == "NvidiaTeslaT4" and m["docker_image"] == MKA.MK.DOCKER_IMAGE
    assert m["competition_sources"] == ["enveda-CASMI26-molecule-id-mass-spectra"]
    for s in ("ahmedberatozer/casmi26-glacier", "ahmedberatozer/casmi26-iceberg", "taichiiiii/casmi26-e2e-timing-inputs",
              "taichiiiii/casmi26-version-a-inputs", "dmitriigluzdov/casmi26-fold-safe-fpnet"):
        assert s in m["dataset_sources"]
    assert "id_no" not in m


@pytest.mark.skipif(not (ROOT / FRAG).is_file(), reason="frag_rescore.py は手元の data/ext にだけある")
def test_committed_kernel_matches_generator():
    d = ROOT / "kernels/version_a"
    assert json.loads((d / "kernel-metadata.json").read_text()) == MKA.kernel_metadata()
    nb = json.loads((d / "notebook.ipynb").read_text())
    assert MKA.MK.push_bytes(nb) < MKA.MK.MAX_PUSH_BYTES
    assert nb == MKA.build_notebook(**MKA.run_params(nb))[0]


def test_setup_extra_checks_inputs(tmp_path):
    d = tmp_path / "inp"
    d.mkdir()
    for f in MKA.INPUT_FILES:
        (d / f).write_text(f)
    man = dict(files={f: hashlib.sha256(f.encode()).hexdigest() for f in MKA.INPUT_FILES})
    (d / MKA.INPUTS_MANIFEST).write_text(json.dumps(man))
    scope = dict(find=lambda pat: d / pat, json=json, hashlib=hashlib)
    exec(MKA.SETUP_EXTRA, scope)
    assert scope["INPA"] == d
    (d / "features_version_a.json").write_text("changed")
    with pytest.raises(AssertionError, match="sha256"):
        exec(MKA.SETUP_EXTRA, dict(find=lambda pat: d / pat, json=json, hashlib=hashlib))


def _run_cell(tmp_path, child_src: str, deadline_secs: int):
    """RUN のセルを /kaggle/working の代わりに tmp で実行する（子の version_a.py は child_src に差し替え）。"""
    work = tmp_path / "working"
    work.mkdir()
    comp = tmp_path / "comp"
    comp.mkdir()
    pd.DataFrame(dict(molecule_id=["m1", "m2", "m3"], smiles="X")).to_csv(comp / "sample_submission.csv", index=False)
    rr = tmp_path / "repo"
    (rr / "scripts/kaggle").mkdir(parents=True)
    (rr / "scripts/kaggle/version_a.py").write_text(child_src)
    src = (MKA.RUN.replace("__COMMIT__", "t").replace("__DEADLINE__", str(deadline_secs))
           .replace("__GRACE__", str(MKA.GRACE_SECS)).replace("/kaggle/working", str(work)))
    import subprocess
    scope = dict(T0=time.time(), COMP=comp, INP=tmp_path, INPA=tmp_path, R=rr, Path=Path, json=json, os=os,
                 subprocess=subprocess, sys=sys, time=time)
    exec(compile(src, "<run>", "exec"), scope)
    return work


def _sub(p: Path):
    with open(p, newline="") as f:
        return list(csv.reader(f))


def test_run_cell_fallback_and_kill(tmp_path):
    # 子が孫を作って眠り続ける → 2 s で子のプロセスの組ごと止まり、fallback の submission が残る
    child = ("import subprocess, sys, time\n"
             "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
             "open(sys.argv[sys.argv.index('--out-dir') + 1] + '/grandchild.pid', 'w').write(str(g.pid))\n"
             "print('child up', flush=True)\n"
             "time.sleep(60)\n")
    t = time.time()
    work = _run_cell(tmp_path, child, 2)
    assert time.time() - t < 30
    rows = _sub(work / "submission.csv")
    assert rows == [["molecule_id", "smiles"], ["m1", "CCO"], ["m2", "CCO"], ["m3", "CCO"]]
    st = json.loads((work / "version_a_status.json").read_text())
    assert st["killed_at"] is not None and st["submission"] == "fallback_cco" and st["rc"] != 0
    gpid = int((work / "grandchild.pid").read_text())
    time.sleep(0.5)
    try:
        os.waitpid(gpid, os.WNOHANG)
    except ChildProcessError:
        pass
    with pytest.raises(ProcessLookupError):
        os.kill(gpid, 0)


def test_run_cell_success_replaces_fallback(tmp_path):
    child = ("import json, sys\n"
             "o = sys.argv[sys.argv.index('--out-dir') + 1]\n"
             "assert '--device' in sys.argv and sys.argv[sys.argv.index('--device') + 1] == 'cuda'\n"
             "open(o + '/submission.csv', 'w').write('molecule_id,smiles\\nm1,C\\nm2,C\\nm3,C\\n')\n"
             "json.dump(dict(completed=['base', 'glacier', 'n1', 'rank_a'], judge=dict(verdict='関門内')),"
             " open(o + '/version_a_timing.json', 'w'))\n")
    work = _run_cell(tmp_path, child, 60)
    assert _sub(work / "submission.csv")[1] == ["m1", "C"]
    st = json.loads((work / "version_a_status.json").read_text())
    assert st["rc"] == 0 and st["killed_at"] is None and st["submission"] == "version_a"


# ---------------------------------------------------------------- 判定
def test_judge_bands():
    assert VA.judge(16_200 / 1.24)["verdict"] == "関門内"
    assert VA.judge(16_201 / 1.24)["verdict"] == "上限内・関門外"
    assert VA.judge(32_400 / 1.24)["verdict"] == "上限内・関門外"
    assert VA.judge(32_401 / 1.24)["verdict"] == "上限外"
    assert VA.judge(1000.0)["scaled"] == 1240.0


# ---------------------------------------------------------------- 段の部品
def test_predict_parts_raises_on_deadline(tmp_path):
    jobs = pd.DataFrame(dict(row=[0, 1], set="s", molecule_id="m", cand_rank=[0, 1], cand_key=["a", "b"],
                             smiles=["C", "CC"], adduct="[M+H]+", instr="QTOF", ce=20.0))

    def fn(keys):
        return [None] * len(keys), np.zeros(len(keys), np.int8), dict(finished=False)
    with pytest.raises(VA.Deadline):
        VA.predict_parts(tmp_path / "gl", {"pool": dict(jobs=jobs, n_L=2, n_mols_no_cov=0)}, fn, log=lambda *a: None)

    def ok(keys):
        return [(np.array([50.0], np.float32), np.array([1.0], np.float32))] * len(keys), np.zeros(len(keys), np.int8), {}
    rec = VA.predict_parts(tmp_path / "gl2", {"pool": dict(jobs=jobs, n_L=2, n_mols_no_cov=0)}, ok, log=lambda *a: None)
    assert rec["pool"]["n_jobs"] == 2 and (tmp_path / "gl2/pool/jobs.parquet").is_file()


def _toy_table(feats, n_mol=3, n_c=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_mol):
        for c in range(n_c):
            rows.append(dict(set="sub_test", molecule_id=f"m{m}", cand_key=f"k{c % (n_c - 2)}", cand_smiles=f"S{m}_{c}"))
    t = pd.DataFrame(rows)
    for f in feats:
        t[f] = rng.normal(size=len(t))
    return t


def _toy_model(tmp_path, feats):
    import lightgbm as lgb
    t = _toy_table(feats, n_mol=20, n_c=10, seed=1)
    y = np.zeros(len(t))
    y[::10] = 1
    ds = lgb.Dataset(t[list(feats)].to_numpy(np.float64), label=y, group=[10] * 20, feature_name=list(feats))
    bst = lgb.train(dict(objective="lambdarank", verbose=-1, seed=0, min_data_in_leaf=2), ds, num_boost_round=3)
    mp, fp = tmp_path / "m.txt", tmp_path / "f.json"
    bst.save_model(str(mp))
    fp.write_text(json.dumps(list(feats)))
    return mp, fp


def test_rank_and_write(tmp_path):
    feats = TR.submit_features("version_a")
    mp, fp = _toy_model(tmp_path, feats)
    t = _toy_table(feats)
    t.loc[t.index[:5], "gl_cos_mean"] = np.nan        # GLACIER・N1 の列の NaN は許す
    t.loc[t.index[:5], "nbr_ms_mean"] = np.nan
    ids = ["m0", "m1", "m2", "m9"]
    out = tmp_path / "submission.csv"
    rec = VA.rank_and_write(t, mp, fp, ids, out)
    rows = _sub(out)
    assert [r[0] for r in rows[1:]] == ids and rows[-1][1] == "CCO"
    assert rec["ranker"] == 3 and rec["fallback_cco"] == 1 and rec["n_cand_max"] <= 25
    assert rec["nan_gl_n1"]["gl_cos_mean"] == 5 and rec["features_sha256"] == VA.VA_FEATURES_SHA
    for r in rows[1:4]:
        assert len(r[1].split(";")) == 25
    t2 = t.copy()
    t2.loc[t2.index[0], "fz"] = np.nan                 # 64 列の NaN は止める
    with pytest.raises(AssertionError, match="64 列"):
        VA.rank_and_write(t2, mp, fp, ids, tmp_path / "s2.csv")
    assert not (tmp_path / "s2.csv").exists()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(list(feats)[:-1] + ["fz"]))
    with pytest.raises(AssertionError, match="exp016"):
        VA.rank_and_write(t, mp, bad, ids, tmp_path / "s3.csv")


# ---------------------------------------------------------------- 学習の型
def test_version_a_training_kind_is_exp016():
    f = TR.submit_features("version_a")
    assert len(f) == 81 and TR.VA_FEATURES_SHA == VA.VA_FEATURES_SHA
    assert f[:64] == TR.submit_features("e2e_274")
    assert f[64:79] == VA.GL_COLS and f[79:] == VA.N1_COLS
    ids, rec = TR.exclude_ids("version_a")
    assert rec["sha256"].startswith("e6c37541") and rec["n"] == 528 == len(ids)
    assert TR.exclude_ids("e2e_274") == (set(), None)
    assert TR.KINDS["version_a"]["table_sha"].startswith("4eb2dadc")


def test_training_refuses_other_table(tmp_path):
    t = tmp_path / "t.parquet"
    pd.DataFrame(dict(a=[1])).to_parquet(t)
    with pytest.raises(AssertionError, match="表の sha256"):
        TR.main(["--kind", "version_a", "--table", str(t), "--out-dir", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()


def test_glacier_runs_in_child_process():
    """GLACIER の site は rdkit を入れ替えるので、n1・rank_a を動かすプロセスには読み込まない（#308 のレビュー）。"""
    import inspect
    src = inspect.getsource(VA.run)
    assert "--gl-child" in src and "import gl_runner" not in src and "make_predict_fn" not in src
    assert "import gl_runner" in inspect.getsource(VA.gl_child)
    run = MKA.RUN
    assert '"--deadline", str(DEADLINE - __GRACE__)' in run and MKA.GRACE_SECS == 120


def test_train_mask_excludes_molecules():
    df = pd.DataFrame(dict(set=["s"] * 6, molecule_id=["a", "a", "b", "b", "c", "c"], query_fold=[1, 1, 2, 2, 0, 0],
                           type=["a", "a", "e", "e", "b", "b"]))
    assert TR.train_mask(df).tolist() == [True, True, False, False, False, False]
    assert TR.train_mask(df, {"s\ta"}).tolist() == [False] * 6


# ---------------------------------------------------------------- dev との突き合わせ
def test_compare():
    assert DM.compare([1.0, np.nan], [1.0 + 1e-13, np.nan])["ok"]
    assert not DM.compare([1.0], [1.0 + 1e-9])["ok"]
    assert not DM.compare([1.0, 2.0], [1.0, np.nan])["ok"]
    assert not DM.compare([1.0], [1.1])["ok"]


def test_devmatch_record_is_current():
    """手元で回した dev との突き合わせの記録が、今の version_a.py のものであり、17 列すべて一致していること。"""
    rep = json.loads(DEVMATCH_JSON.read_text())
    assert rep["version_a_sha256"] == hashlib.sha256((ROOT / "scripts/kaggle/version_a.py").read_bytes()).hexdigest()
    assert rep["all_match"] is True and rep["same_base64"] is True
    assert sorted(rep["columns"]) == sorted(VA.GL_COLS + VA.N1_COLS)
    assert all(v["ok"] and v["same_nan"] for v in rep["columns"].values())
    assert all(v["same"] for v in rep["jobs"].values())
    assert len(rep["molecules"]) >= 2
