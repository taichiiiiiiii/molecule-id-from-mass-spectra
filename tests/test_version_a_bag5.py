"""Issue #320: 版 A の 5 組のバギングの分岐（bag5）。既定 fold0 のノートのバイト一致・まとめ方・送信サイズ・リンクの張り替え。"""
import base64
import csv
import hashlib
import importlib.util
import io
import json
import lzma
import os
import shutil
import sys
import time
import zipfile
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
B5 = _load("version_a_bag5", "scripts/kaggle/version_a_bag5.py")
FRAG = "data/ext/frag/frag_rescore.py"   # git の外。コミットしたノートの塊から取り出す
COMMITTED = ROOT / "kernels/version_a"


def _committed_blob_files() -> dict:
    nb = json.loads((COMMITTED / "notebook.ipynb").read_text())
    src = "".join(nb["cells"][1]["source"])
    blob = src.split('BLOB = "', 1)[1].split('"', 1)[0]
    with zipfile.ZipFile(io.BytesIO(lzma.decompress(base64.b85decode(blob)))) as z:
        return {n: z.read(n) for n in z.namelist()}


def _root(tmp_path, with_bag5=True) -> Path:
    """CODE_FILES（＋ bag5 のファイル）を tmp の repo に写す。frag_rescore.py はコミットしたノートの塊のもの。"""
    r = tmp_path / "repo"
    blob = _committed_blob_files()
    for f in MKA.CODE_FILES + ([MKA.BAG5_FILE] if with_bag5 else []):
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        if f == FRAG:
            (r / f).write_bytes(blob[FRAG])
        else:
            shutil.copy(ROOT / f, r / f)
    return r


# ---------------------------------------------------------------- (i) 既定 fold0 のノートが #308 のノートとバイト一致
def test_default_fold0_notebook_is_byte_identical_to_308(tmp_path):
    r = _root(tmp_path)
    nb_c = json.loads((COMMITTED / "notebook.ipynb").read_text())
    p = MKA.run_params(nb_c)
    assert "models" not in p                          # #308 のノートには MODELS の行が無い
    nb, info = MKA.build_notebook(r, **p)             # 既定 models = fold0
    assert json.dumps(nb, indent=1, ensure_ascii=False) == (COMMITTED / "notebook.ipynb").read_text()
    assert MKA.BAG5_FILE not in info["manifest"]
    nb2, _ = MKA.build_notebook(r, models="fold0", **p)
    assert nb2 == nb
    assert json.dumps(MKA.kernel_metadata(), indent=2) == (COMMITTED / "kernel-metadata.json").read_text()
    assert MKA.kernel_metadata("fold0") == MKA.kernel_metadata()


def test_main_default_writes_identical_kernel(tmp_path, monkeypatch):
    r = _root(tmp_path)
    p = MKA.run_params(json.loads((COMMITTED / "notebook.ipynb").read_text()))
    monkeypatch.setattr(MKA, "code_commit", lambda root=None: p["commit"])
    monkeypatch.setattr(MKA, "ROOT", r)
    orig = MKA.build_notebook
    monkeypatch.setattr(MKA, "build_notebook", lambda **kw: orig(r, **kw))
    out = tmp_path / "k"
    assert MKA.main(["--out-dir", str(out)]) == 0
    assert (out / "notebook.ipynb").read_bytes() == (COMMITTED / "notebook.ipynb").read_bytes()
    assert (out / "kernel-metadata.json").read_bytes() == (COMMITTED / "kernel-metadata.json").read_bytes()


# ---------------------------------------------------------------- (iii) 送信サイズ・compile・中身
@pytest.mark.parametrize("models", ["bag5", "bag5_timing"])
def test_bag5_notebook_size_compile_and_contents(tmp_path, models):
    r = _root(tmp_path)
    nb, info = MKA.build_notebook(r, commit="abc", models=models)
    assert info["push_bytes"] < MKA.MK.MAX_PUSH_BYTES == 1_000_000
    assert sorted(info["manifest"]) == sorted(MKA.CODE_FILES + [MKA.BAG5_FILE])
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        compile("".join(c["source"]), "<cell>", "exec")
    setup, run = "".join(code[0]["source"]), "".join(code[1]["source"])
    files = MKA.MK.unpack(setup.split('BLOB = "', 1)[1].split('"', 1)[0])
    assert files[MKA.BAG5_FILE] == (r / MKA.BAG5_FILE).read_bytes()
    assert 'find("MANIFEST_bag5_np.json")' in setup and 'find("ranker_version_a.txt")' in setup
    assert "scripts/kaggle/version_a_bag5.py" in run and '"--np-dir", str(NP5)' in run
    assert MKA.run_params(nb) == dict(commit="abc", deadline_secs=16200, models=models)
    if models == "bag5_timing":
        assert '"--device", "cpu"' in run and '["--limit", "40", "--skip-glacier"]' in run
    else:
        assert '"--device", "cuda"' in run and "] + []" in run
    nb2, _ = MKA.build_notebook(r, **MKA.run_params(nb))
    assert nb2 == nb


def test_bag5_size_gate_fires(tmp_path, monkeypatch):
    r = _root(tmp_path)
    monkeypatch.setattr(MKA.MK, "MAX_PUSH_BYTES", 1000)
    with pytest.raises(AssertionError, match="送信サイズ"):
        MKA.build_notebook(r, commit="abc", models="bag5")


def test_bag5_metadata():
    m = MKA.kernel_metadata("bag5")
    t = MKA.kernel_metadata("bag5_timing")
    assert m["id"] == "taichiiiii/casmi26-version-a-bag5" and m["enable_gpu"] is True
    assert m["machine_shape"] == "NvidiaTeslaT4"
    assert t["id"] == "taichiiiii/casmi26-version-a-bag5-timing" and t["enable_gpu"] is False
    assert "machine_shape" not in t
    for x in (m, t):
        assert x["is_private"] is True and x["enable_internet"] is False and "id_no" not in x
        assert x["dataset_sources"] == MKA.SOURCES + [MKA.NP5_DS]
        assert "dmitriigluzdov/casmi26-fold-safe-fpnet" in x["dataset_sources"]   # FPNet fold 0〜4 は公開のもの
        assert x["docker_image"] == MKA.MK.DOCKER_IMAGE
    with pytest.raises(AssertionError):
        MKA.kernel_metadata("bag3")


# ---------------------------------------------------------------- (ii) まとめ方
def _f(*keys):
    return [(k, "S" + k) for k in keys]


def test_combine_mean_rank_with_absent_26():
    # a: 1,1,2,26,26 → 56 ; b: 2,2,1,1,1 → 7 ; c: 26,26,26,2,2 → 82 ; d: 3,26,26,26,26 → 107
    flows = [_f("a", "b", "d"), _f("a", "b"), _f("b", "a"), _f("b", "c"), _f("b", "c")]
    got = B5.combine(flows)
    assert [k for k, _ in got] == ["b", "a", "c", "d"]
    assert got[0] == ("b", "Sb")
    mr = B5.mean_ranks(flows)
    assert mr["b"] == 7 / 5 and mr["a"] == 56 / 5 and mr["c"] == 82 / 5 and mr["d"] == 107 / 5


def test_combine_ties_flow0_rank_then_key():
    # x と y は和が同じ（1+26 = 26+1）。fold 0 の流れの順位で x が先
    flows = [_f("x"), _f("y"), [], [], []]
    assert [k for k, _ in B5.combine(flows)] == ["x", "y"]
    # 和も fold 0 の順位も同じ（どちらも flow 0 に無い）→ 鍵の昇順
    flows = [[], _f("q"), _f("p"), [], []]
    assert [k for k, _ in B5.combine(flows)] == ["p", "q"]


def test_combine_truncates_to_25_and_treats_rank_over_25_as_absent():
    many = _f(*[f"k{i:02d}" for i in range(30)])
    flows = [many] * 5
    got = B5.combine(flows)
    assert len(got) == 25 and [k for k, _ in got] == [f"k{i:02d}" for i in range(25)]
    # 26 位以降（k25〜k29）はどの流れでも 26 位扱い = 25 位以内に無いのと同じ
    assert "k25" not in dict(got)


def test_combine_smiles_from_lowest_flow_and_empty_cases():
    flows = [[], [("a", "SA1")], [("a", "SA2")], [], []]
    assert B5.combine(flows) == [("a", "SA1")]
    assert B5.combine([[], [], [], [], []]) == []
    with pytest.raises(AssertionError, match="重複"):
        B5.combine([[("a", "S"), ("a", "S")], [], [], [], []])
    # 違う鍵で同じ SMILES は後のものを飛ばす
    assert B5.combine([[("a", "S"), ("b", "S")], [], [], [], []]) == [("a", "S")]


def test_write_checked_fallback_and_ids(tmp_path):
    out = tmp_path / "s.csv"
    rec = B5.write_checked({"m1": ["CC", "CCC"], "m2": []}, ["m1", "m2"], out)
    with open(out, newline="") as f:
        rows = list(csv.reader(f))
    assert rows == [["molecule_id", "smiles"], ["m1", "CC;CCC"], ["m2", "CCO"]]
    assert rec["fallback_cco"] == 1 and rec["n_cand_max"] == 2
    assert not out.with_name("s.csv.tmp").exists()


def test_ranked_key_lists_matches_evaluate():
    sys.path.insert(0, str(ROOT / "scripts/ranker"))
    from evaluate import ranked_lists
    rng = np.random.default_rng(0)
    n = 200
    oof = pd.DataFrame(dict(row=np.arange(n), set="s", molecule_id=rng.integers(0, 5, n).astype(str),
                            cand_key=rng.integers(0, 40, n).astype(str), score=rng.integers(0, 10, n).astype(float)))
    oof["cand_smiles"] = "S" + oof.cand_key
    a = ranked_lists(oof, 25)
    b = B5.ranked_key_lists(oof, 25)
    assert {m: lst for (_s, m), lst in a.items()} == {m: [s for _k, s in v] for m, v in b.items()}


# ---------------------------------------------------------------- 外挿（#320 に固定した式）
def test_extrapolate_formula():
    e = B5.extrapolate(1000.0, 40, 5000)
    assert e["non_glacier"] == round(1000 * 10 * 1.24, 1)
    assert e["glacier"] == round((5000 * 10 * 10.094 / 1000 + 29.67 * 5) * 1.24, 1)
    assert e["total"] == round(e["non_glacier"] + e["glacier"], 1)
    assert e["verdict"] == ("関門内" if e["total"] <= 16200 else "上限内・関門外" if e["total"] <= 32400 else "上限外")
    assert B5.extrapolate(100.0, 40, 0)["verdict"] == "関門内"
    assert B5.extrapolate(2000.0, 40, 0)["verdict"] == "上限内・関門外"
    assert B5.extrapolate(3000.0, 40, 0)["verdict"] == "上限外"


# ---------------------------------------------------------------- リンクの張り替え
def test_relink_checks_sha_and_refuses_real_files(tmp_path, monkeypatch):
    fp, npd, r = tmp_path / "fp", tmp_path / "np", tmp_path / "repo"
    fp.mkdir(), npd.mkdir()
    sha_fp, sha_np = {}, {}
    for k in range(5):
        (fp / f"fpnet_fold{k}.pt").write_bytes(b"fp%d" % k)
        (npd / f"np_model_fold{k}.txt").write_bytes(b"np%d" % k)
        sha_fp[k] = hashlib.sha256(b"fp%d" % k).hexdigest()
        sha_np[k] = hashlib.sha256(b"np%d" % k).hexdigest()
    monkeypatch.setattr(B5, "FPNET_SHA", sha_fp)
    monkeypatch.setattr(B5, "NP_SHA", sha_np)
    for link, src in ((r / B5.FP_LINK, fp / "fpnet_fold0.pt"), (r / B5.NP_LINK, npd / "np_model_fold0.txt")):
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src, link)
    rec = B5.relink(r, 3, fp, npd)
    assert (r / B5.FP_LINK).read_bytes() == b"fp3" and (r / B5.NP_LINK).read_bytes() == b"np3"
    assert rec["fpnet"]["sha256"] == sha_fp[3] and rec["np"]["sha256"] == sha_np[3]
    (fp / "fpnet_fold2.pt").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="sha256"):
        B5.relink(r, 2, fp, npd)
    (r / B5.FP_LINK).unlink()
    (r / B5.FP_LINK).write_bytes(b"real file")       # リンクでないもの（元のフォルダの実体など）は張り替えない
    with pytest.raises(RuntimeError, match="リンクでない"):
        B5.relink(r, 1, fp, npd)
    assert (r / B5.FP_LINK).read_bytes() == b"real file"


def test_pinned_model_sha_match_local_files():
    for k in range(5):
        p = ROOT / f"data/ext/foldsafe/fpnet_fold{k}.pt"
        q = ROOT / f"outputs/local_eval/np_likeness/model_fold{k}.txt"
        if not (p.is_file() and q.is_file()):
            pytest.skip("モデルは手元の data/ext・outputs にだけある")
        assert hashlib.sha256(q.read_bytes()).hexdigest() == B5.NP_SHA[k]
    assert len(B5.FPNET_SHA) == len(B5.NP_SHA) == 5


# ---------------------------------------------------------------- GLACIER の予測の使い回し
def test_memo_fn_predicts_only_new_keys():
    calls = []

    def fn(keys):
        calls.append(list(keys))
        return [(np.array([1.0]), np.array([len(k[0])], float)) for k in keys], np.zeros(len(keys), np.int8), {}
    memo, cnt = {}, {}
    g = B5.memo_fn(fn, memo, cnt)
    k1, k2, k3 = ("C", "a", "i", 20.0), ("CC", "a", "i", 20.0), ("CCC", "a", "i", 40.0)
    p, f, s = g([k1, k2, k1])
    assert calls == [[k1, k2]] and s["n_new"] == 2 and len(p) == 3 and p[0] is p[2]
    p, f, s = g([k2, k3])
    assert calls[-1] == [k3] and s["n_new"] == 1 and cnt == dict(n_new=3, n_keys=5)
    g([k1, k3])
    assert len(calls) == 2                        # 全部 memo にあれば呼ばない

    def stop(keys):
        return [None] * len(keys), np.zeros(len(keys), np.int8), dict(finished=False)
    p, f, s = B5.memo_fn(stop, {}, {})([k1])
    assert s["finished"] is False


# ---------------------------------------------------------------- RUN_BAG5 のセル
def _run_cell(tmp_path, child_src: str, models: str, deadline_secs: int = 60):
    work = tmp_path / "working"
    work.mkdir()
    comp = tmp_path / "comp"
    comp.mkdir()
    pd.DataFrame(dict(molecule_id=["m1", "m2"], smiles="X")).to_csv(comp / "sample_submission.csv", index=False)
    rr = tmp_path / "repo"
    (rr / "scripts/kaggle").mkdir(parents=True)
    (rr / "scripts/kaggle/version_a_bag5.py").write_text(child_src)
    timing = models == "bag5_timing"
    extra = json.dumps(["--limit", "40", "--skip-glacier"] if timing else [])
    src = (MKA.RUN_BAG5.replace("__COMMIT__", "t").replace("__MODELS__", models)
           .replace("__DEADLINE__", str(deadline_secs)).replace("__GRACE__", str(MKA.GRACE_SECS))
           .replace("__DEVICE__", "cpu" if timing else "cuda").replace("__EXTRA__", extra)
           .replace("/kaggle/working", str(work)))
    import subprocess
    scope = dict(T0=time.time(), COMP=comp, INP=tmp_path, INPA=tmp_path, NP5=tmp_path, R=rr, Path=Path, json=json,
                 os=os, subprocess=subprocess, sys=sys, time=time)
    exec(compile(src, "<run>", "exec"), scope)
    return work


CHILD = ("import json, sys\n"
         "o = sys.argv[sys.argv.index('--out-dir') + 1]\n"
         "open(o + '/submission.csv', 'w').write('molecule_id,smiles\\nm1,C\\nm2,C\\n')\n"
         "json.dump(dict(completed=['flow0', 'flow1', 'flow2', 'flow3', 'flow4', 'combine'], submission='bag5',\n"
         "               argv=sys.argv), open(o + '/version_a_bag5_timing.json', 'w'))\n")


def test_run_bag5_cell_success(tmp_path):
    work = _run_cell(tmp_path, CHILD, "bag5")
    st = json.loads((work / "version_a_bag5_status.json").read_text())
    assert st["rc"] == 0 and st["submission"] == "bag5" and st["models"] == "bag5"
    assert (work / "submission.csv").read_text().splitlines()[1] == "m1,C"
    argv = json.loads((work / "version_a_bag5_timing.json").read_text())["argv"]
    assert argv[argv.index("--device") + 1] == "cuda" and "--skip-glacier" not in argv


def test_run_bag5_cell_partial_keeps_flow0(tmp_path):
    child = ("import json, sys\n"
             "o = sys.argv[sys.argv.index('--out-dir') + 1]\n"
             "json.dump(dict(completed=['flow0'], submission='flow0'), open(o + '/version_a_bag5_timing.json', 'w'))\n"
             "sys.exit(2)\n")
    work = _run_cell(tmp_path, child, "bag5")
    st = json.loads((work / "version_a_bag5_status.json").read_text())
    assert st["rc"] == 2 and st["submission"] == "flow0"


def test_run_bag5_timing_cell_keeps_fallback(tmp_path):
    work = _run_cell(tmp_path, CHILD, "bag5_timing")
    # 時間測定の出力は timing/ に。/kaggle/working/submission.csv は fallback の CCO のまま（全 id）
    assert (work / "submission.csv").read_text().splitlines() == ["molecule_id,smiles", "m1,CCO", "m2,CCO"]
    assert (work / "timing/submission.csv").is_file()
    st = json.loads((work / "version_a_bag5_status.json").read_text())
    assert st["submission"].startswith("fallback_cco")
    argv = json.loads((work / "timing/version_a_bag5_timing.json").read_text())["argv"]
    assert argv[argv.index("--device") + 1] == "cpu" and "--skip-glacier" in argv
    assert argv[argv.index("--limit") + 1] == "40"


# ---------------------------------------------------------------- 天然物のモデルの dataset
def test_build_np5_inputs(tmp_path, monkeypatch):
    src = tmp_path / "src"
    sha = {}
    for k in range(5):
        p = src / MKA.NP5_SRC.format(k=k)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"model%d" % k)
        sha[k] = hashlib.sha256(b"model%d" % k).hexdigest()
    monkeypatch.setattr(B5, "NP_SHA", sha)
    rec = MKA.build_np5_inputs(tmp_path / "ds", root=src)
    man = json.loads((tmp_path / "ds" / MKA.NP5_MANIFEST).read_text())
    assert sorted(man["files"]) == [f"np_model_fold{k}.txt" for k in range(5)]
    assert json.loads((tmp_path / "ds/dataset-metadata.json").read_text())["id"] == MKA.NP5_DS
    assert set(rec["expected_listing"]) == set(man["files"]) | {MKA.NP5_MANIFEST}
    # SETUP_BAG5 のセルがこの dataset を確かめる
    scope = dict(find=lambda pat: tmp_path / "ds" / pat, json=json, hashlib=hashlib)
    exec(MKA.SETUP_BAG5, scope)
    assert scope["NP5"] == tmp_path / "ds"
    (tmp_path / "ds/np_model_fold2.txt").write_bytes(b"x")
    with pytest.raises(AssertionError, match="sha256"):
        exec(MKA.SETUP_BAG5, dict(find=lambda pat: tmp_path / "ds" / pat, json=json, hashlib=hashlib))


@pytest.mark.parametrize("models", ["bag5", "bag5_timing"])
def test_committed_bag5_kernels_match_generator(tmp_path, models):
    d = ROOT / f"kernels/version_a_{models}"
    assert json.loads((d / "kernel-metadata.json").read_text()) == MKA.kernel_metadata(models)
    nb = json.loads((d / "notebook.ipynb").read_text())
    p = MKA.run_params(nb)
    assert p["models"] == models
    assert nb == MKA.build_notebook(_root(tmp_path), **p)[0]
    assert MKA.MK.push_bytes(nb) < MKA.MK.MAX_PUSH_BYTES
