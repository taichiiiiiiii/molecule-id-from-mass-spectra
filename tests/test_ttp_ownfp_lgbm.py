"""版 1 の提出ノート（scripts/submit/make_ttp_ownfp_lgbm_kernel.py、#317・PR #318）の launch-ready の点検。

- 自前のファイルが無ければ止まる・sha256 が違えば止まる・PENDING なら読む前に止まる
- glob はちょうど 1 回（0 回・2 回は止まる）、明示のパスが先
- 送る大きさ < 1,000,000 B、全コードセルが compile できる
- 偽の /kaggle/input で A′-fp16（out/ の下）と s3full のランカーを選ぶ
"""
import base64
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "submit"))
import make_ttp_ownfp_lgbm_kernel as sw  # noqa: E402

KDIR = ROOT / "kernels" / "casmi26-ttp-ownfp-lgbm"
APRIME_FP16 = "b078997018e573cc99dfc527432e656ce8d9d30f12dc4398e8248915bd9da0b8"


def _exec_own(src, fake_root, name):
    """生成した _own_<var>() を、/kaggle/input を fake_root に置き換えて実行する。"""
    src = src.replace("/kaggle/input", str(fake_root))
    m = re.search(rf"def _own_{name}\(\):\n(?:    .*\n)+", src)
    assert m, name
    import glob
    import os
    ns = {"os": os, "glob": glob}
    exec(m.group(0), ns)
    return ns[f"_own_{name}"]


def _put(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_constants_point_to_fp16_and_s3full():
    fp = sw.INFER_FPNET["1a"]
    assert fp == dict(kernel="taichiiiii/casmi26-fpnet06-aprime-fp16", subdir="out/", file="fpnet_aprime.pt",
                      sha256=APRIME_FP16)
    assert sw.RK_KERNEL == "taichiiiii/casmi26-v4b-s3full" and sw.RK_FILE == "ranker_v4b.pkl"


def test_fake_input_selects_explicit_paths(tmp_path):
    w = b"aprime-weights"
    r = b"ranker-pkl"
    ws = _put(tmp_path / "notebooks/taichiiiii/casmi26-fpnet06-aprime-fp16/out/fpnet_aprime.pt", w)
    # 同じカーネルの fpnet_aprime_last.pt は名前が違うので当たらない
    _put(tmp_path / "notebooks/taichiiiii/casmi26-fpnet06-aprime-fp16/out/fpnet_aprime_last.pt", b"last")
    rs = _put(tmp_path / "notebooks/taichiiiii/casmi26-v4b-s3full/ranker_v4b.pkl", r)
    f = _exec_own(sw.new_bank(fpnet_sha=ws), tmp_path, "fpnet")
    assert f() == str(tmp_path / "notebooks/taichiiiii/casmi26-fpnet06-aprime-fp16/out/fpnet_aprime.pt")
    g = _exec_own(sw.new_rk(rs), tmp_path, "ranker")
    assert g() == str(tmp_path / "notebooks/taichiiiii/casmi26-v4b-s3full/ranker_v4b.pkl")


def test_glob_fallback_exactly_once(tmp_path):
    ws = _put(tmp_path / "other/casmi26-fpnet06-aprime-fp16/x/fpnet_aprime.pt", b"w")
    f = _exec_own(sw.new_bank(fpnet_sha=ws), tmp_path, "fpnet")
    assert f() == str(tmp_path / "other/casmi26-fpnet06-aprime-fp16/x/fpnet_aprime.pt")
    _put(tmp_path / "other2/casmi26-fpnet06-aprime-fp16/fpnet_aprime.pt", b"w")
    with pytest.raises(AssertionError, match="glob"):
        f()


def test_missing_own_file_stops(tmp_path):
    f = _exec_own(sw.new_bank(), tmp_path, "fpnet")
    with pytest.raises(AssertionError, match="OWN_FPNET glob"):
        f()
    g = _exec_own(sw.new_rk("0" * 64), tmp_path, "ranker")
    with pytest.raises(AssertionError, match="OWN_RANKER glob"):
        g()


def test_sha_mismatch_stops(tmp_path):
    _put(tmp_path / "notebooks/taichiiiii/casmi26-fpnet06-aprime-fp16/out/fpnet_aprime.pt", b"not-the-weights")
    f = _exec_own(sw.new_bank(), tmp_path, "fpnet")
    with pytest.raises(AssertionError, match="sha256 mismatch"):
        f()


def test_pending_stops_before_reading(tmp_path):
    _put(tmp_path / "notebooks/taichiiiii/casmi26-v4b-s3full/ranker_v4b.pkl", b"r")
    g = _exec_own(sw.new_rk("PENDING"), tmp_path, "ranker")
    with pytest.raises(RuntimeError, match="PENDING"):
        g()


def test_main_refuses_pending_without_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--base", str(tmp_path / "b.ipynb"), "--base-meta", str(tmp_path / "m.json"),
                                      "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit):
        sw.main()
    assert not (tmp_path / "o").exists()


def _frozen_cell37(nb):
    c4 = "".join(nb["cells"][4]["source"])
    m = re.search(r"FROZEN_B64\s*=\s*(['\"])([A-Za-z0-9+/=]+)\1", c4)
    raw = base64.b64decode(m.group(2))
    assert c4.count(hashlib.sha256(raw).hexdigest()) == 1
    inner = json.loads(raw)
    return "".join(inner["cells"][sw.CELL]["source"])


V1_RANKER_SHA = "9327b58082a5a282834fd6190a51cea46dd37a566f4c154784b71c47f2383722"   # v1_ranker_full.py の出力（#317 12/02 夜）


def test_committed_notebook_is_local_ds_smoke():
    """commit 済みのノート = local-ds（私的 dataset の全行学習ランカー、sha256 固定）・A′-fp16・commit run は smoke。"""
    nb = json.loads((KDIR / "notebook.ipynb").read_text())
    meta = json.loads((KDIR / "kernel-metadata.json").read_text())
    assert sw.source_bytes(nb) < 1_000_000
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            s = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            if not s.lstrip().startswith(("!", "%")):
                compile(s, f"<cell{i}>", "exec")
    src = _frozen_cell37(nb)
    compile(src, "<frozen37>", "exec")
    assert src.count(f"assert s == '{APRIME_FP16}'") == 1
    assert "/kaggle/input/notebooks/taichiiiii/casmi26-fpnet06-aprime-fp16/out/fpnet_aprime.pt" in src
    assert f"/kaggle/input/datasets/{LOCAL_DS}/ranker_v4b.pkl" in src
    assert src.count(f"assert s == '{V1_RANKER_SHA}'") == 1 and "PENDING'.startswith" not in src
    assert "casmi26-v4b-s3full" not in src
    assert "casmi26-fpnet-full1" not in src and "fpnet_full1.pt" not in src and "fpnet_final" not in src
    assert meta["id"] == sw.SLUG and meta["is_private"] is True and "id_no" not in meta
    assert meta["kernel_sources"] == ["popwenman/casmi26-scorer-train-v80", "taichiiiii/casmi26-fpnet06-aprime-fp16"]
    assert meta["dataset_sources"][-1] == LOCAL_DS
    # commit run は smoke（外側セル 0 の 1 行）。採点の再実行は IS_RERUN で全段（外側セル 1 の RUN_PIPELINE）
    c0 = "".join(nb["cells"][0]["source"]) if isinstance(nb["cells"][0]["source"], list) else nb["cells"][0]["source"]
    assert c0.count(sw.COMMIT_MODES["smoke"]) == 1 and c0.count("COMMIT_MODE =") == 1
    c1 = "".join(nb["cells"][1]["source"]) if isinstance(nb["cells"][1]["source"], list) else nb["cells"][1]["source"]
    assert "RUN_PIPELINE = IS_RERUN or COMMIT_MODE != 'fast'" in c1
    assert "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))" in c1
    diff = (KDIR / "diff.md").read_text()
    assert "外側で変わったセル: [0, 4]" in diff and V1_RANKER_SHA in diff


def test_build_on_synthetic_base_changes_only_bank_and_ranker(monkeypatch):
    inner = {"cells": [{"cell_type": "code", "source": f"x{i} = {i}\n", "metadata": {}, "outputs": []} for i in range(38)],
             "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    inner["cells"][37]["source"] = ("import os, glob, pickle\n" + sw.OLD_BANK + "L = 1\n" + sw.OLD_RK + "RK_FEATS = 1\n")
    raw = sw.encode_inner(inner)
    sha = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(sw, "BASE_FROZEN_SHA", sha)
    c4 = f"FROZEN_B64 = '{base64.b64encode(raw).decode()}'\nFROZEN_SHA256 = '{sha}'\n"
    base = {"cells": [{"cell_type": "code", "source": [f"y{i} = 0\n"], "metadata": {}, "outputs": []} for i in range(6)],
            "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    base["cells"][4]["source"] = [c4]
    nb, meta, info = sw.build(base, {"id": "a/b", "id_no": 1, "kernel_sources": ["popwenman/casmi26-scorer-train-v80"]},
                              "PENDING")
    assert [i for i in range(6) if "".join(base["cells"][i]["source"]) != "".join(nb["cells"][i]["source"])] == [4]
    src = _frozen_cell37(nb)
    assert sw.OLD_BANK not in src and sw.OLD_RK not in src and "L = 1\n" in src and "RK_FEATS = 1\n" in src
    assert meta["kernel_sources"] == ["popwenman/casmi26-scorer-train-v80", "taichiiiii/casmi26-fpnet06-aprime-fp16",
                                      "taichiiiii/casmi26-v4b-s3full"]
    assert "id_no" not in meta and meta["id"] == sw.SLUG


def test_sha_format_is_checked():
    for bad in ("b0789970", "B" * 64, "x'; import os; '", "0" * 63):
        with pytest.raises(AssertionError, match="64 lowercase hex"):
            sw.new_rk(bad)


def test_main_refuses_pending_fpnet_for_1b(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--base", str(tmp_path / "b.ipynb"), "--base-meta", str(tmp_path / "m.json"),
                                      "--variant", "1b", "--ranker-sha256", "0" * 64, "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit):
        sw.main()
    assert not (tmp_path / "o").exists()


def test_rebuild_with_real_ranker_sha_changes_two_inner_lines():
    """s3 の後の作り直し: 凍結セル 37 で変わるのはランカーの sha が入る 2 行（PENDING の判定と assert）だけ。"""
    a = sw.new_rk("PENDING").splitlines()
    real = "1" * 64
    b = sw.new_rk(real).splitlines()
    assert len(a) == len(b)
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(diff) == 2
    assert diff[0][1] == f"    if '{real}'.startswith('PENDING'):"
    assert diff[1][1] == f"    assert s == '{real}', ('OWN_RANKER sha256 mismatch', p, s)"


# ---- ランカーの入力元（--ranker-source、#317 12/02 夕 項目 5）
LOCAL_DS = "taichiiiii/casmi26-v1-ranker-local"
# e313ae7 の生成器の出力（既定の道が変わっていないことの固定）
E313_RK_PENDING = "b6d5cf00d28939be46542adfb2c84a2c4e0898a2917bfb744e2ae3750085d424"
E313_RK_ONES = "6ed656ce0434bc5e278d36a200b9f1088e9f2db10a04ab3a7a8bd3b9a8aa56d6"
E313_BANK = "cc04d16f55789325e34667d7a4841988e3b53d2c32ae05640d84a2bbce89065f"


def _h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def test_default_ranker_source_is_byte_identical_to_e313():
    assert sw.DEFAULT_RANKER_SOURCE == "kaggle-s3"
    assert _h(sw.new_rk("PENDING")) == E313_RK_PENDING
    assert _h(sw.new_rk("1" * 64)) == E313_RK_ONES
    assert _h(sw.new_rk("1" * 64, "kaggle-s3")) == E313_RK_ONES
    assert _h(sw.new_bank()) == E313_BANK


def test_ranker_sources_table():
    assert sw.RANKER_SOURCES["kaggle-s3"] == dict(kind="kernel", ref=sw.RK_KERNEL, subdir="", file="ranker_v4b.pkl")
    assert sw.RANKER_SOURCES["local-ds"] == dict(kind="dataset", ref=LOCAL_DS, subdir="", file="ranker_v4b.pkl")


def test_local_ds_explicit_path_and_sha(tmp_path):
    rs = _put(tmp_path / f"datasets/{LOCAL_DS}/ranker_v4b.pkl", b"local-ranker")
    # 段 3 のカーネルの出力が同時に在っても読まない
    _put(tmp_path / "notebooks/taichiiiii/casmi26-v4b-s3full/ranker_v4b.pkl", b"s3full-ranker")
    src = sw.new_rk(rs, "local-ds")
    assert f"p = '/kaggle/input/datasets/{LOCAL_DS}/ranker_v4b.pkl'" in src
    assert "casmi26-v4b-s3full" not in src and "/kaggle/input/notebooks" not in src
    g = _exec_own(src, tmp_path, "ranker")
    assert g() == str(tmp_path / f"datasets/{LOCAL_DS}/ranker_v4b.pkl")


def test_local_ds_glob_fallback_and_stops(tmp_path):
    rs = _put(tmp_path / "x/casmi26-v1-ranker-local/v1/ranker_v4b.pkl", b"r")
    g = _exec_own(sw.new_rk(rs, "local-ds"), tmp_path, "ranker")
    assert g() == str(tmp_path / "x/casmi26-v1-ranker-local/v1/ranker_v4b.pkl")
    _put(tmp_path / "y/casmi26-v1-ranker-local/ranker_v4b.pkl", b"r")
    with pytest.raises(AssertionError, match="OWN_RANKER glob"):
        g()


def test_local_ds_only_s3full_present_stops(tmp_path):
    rs = _put(tmp_path / "notebooks/taichiiiii/casmi26-v4b-s3full/ranker_v4b.pkl", b"r")
    g = _exec_own(sw.new_rk(rs, "local-ds"), tmp_path, "ranker")
    with pytest.raises(AssertionError, match="OWN_RANKER glob"):
        g()


def test_local_ds_sha_mismatch_and_pending_stop(tmp_path):
    _put(tmp_path / f"datasets/{LOCAL_DS}/ranker_v4b.pkl", b"other")
    with pytest.raises(AssertionError, match="sha256 mismatch"):
        _exec_own(sw.new_rk("0" * 64, "local-ds"), tmp_path, "ranker")()
    with pytest.raises(RuntimeError, match="PENDING"):
        _exec_own(sw.new_rk("PENDING", "local-ds"), tmp_path, "ranker")()


def _synthetic_base(monkeypatch):
    inner = {"cells": [{"cell_type": "code", "source": f"x{i} = {i}\n", "metadata": {}, "outputs": []} for i in range(38)],
             "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    inner["cells"][37]["source"] = ("import os, glob, pickle\n" + sw.OLD_BANK + "L = 1\n" + sw.OLD_RK + "RK_FEATS = 1\n")
    raw = sw.encode_inner(inner)
    sha = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(sw, "BASE_FROZEN_SHA", sha)
    c4 = f"FROZEN_B64 = '{base64.b64encode(raw).decode()}'\nFROZEN_SHA256 = '{sha}'\n"
    base = {"cells": [{"cell_type": "code", "source": [f"y{i} = 0\n"], "metadata": {}, "outputs": []} for i in range(6)],
            "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    base["cells"][4]["source"] = [c4]
    meta = {"id": "a/b", "id_no": 1, "dataset_sources": ["sanpier/casmi-spectrum-model-v1"],
            "kernel_sources": ["popwenman/casmi26-scorer-train-v80"]}
    return base, meta


def test_build_local_ds_metadata_and_cells(monkeypatch):
    base, meta0 = _synthetic_base(monkeypatch)
    nb, meta, _ = sw.build(base, meta0, "2" * 64, ranker_source="local-ds")
    assert [i for i in range(6) if "".join(base["cells"][i]["source"]) != "".join(nb["cells"][i]["source"])] == [4]
    src = _frozen_cell37(nb)
    assert f"/kaggle/input/datasets/{LOCAL_DS}/ranker_v4b.pkl" in src and "casmi26-v4b-s3full" not in src
    assert meta["dataset_sources"] == ["sanpier/casmi-spectrum-model-v1", LOCAL_DS]
    assert meta["kernel_sources"] == ["popwenman/casmi26-scorer-train-v80", "taichiiiii/casmi26-fpnet06-aprime-fp16"]
    assert meta0["dataset_sources"] == ["sanpier/casmi-spectrum-model-v1"]   # 元の metadata は書き換えない
    nb2, meta2, _ = sw.build(base, meta0, "2" * 64)
    assert "dataset_sources" in meta2 and meta2["dataset_sources"] == meta0["dataset_sources"]
    assert meta2["kernel_sources"][-1] == "taichiiiii/casmi26-v4b-s3full"


@pytest.mark.parametrize("source", ["kaggle-s3", "local-ds"])
def test_main_end_to_end_on_synthetic_base(tmp_path, monkeypatch, source):
    base, meta0 = _synthetic_base(monkeypatch)
    (tmp_path / "b.ipynb").write_text(json.dumps(base))
    (tmp_path / "m.json").write_text(json.dumps(meta0))
    argv = ["x", "--base", str(tmp_path / "b.ipynb"), "--base-meta", str(tmp_path / "m.json"),
            "--ranker-sha256", "3" * 64, "--out", str(tmp_path / "o")]
    if source != "kaggle-s3":
        argv += ["--ranker-source", source]
    monkeypatch.setattr(sys, "argv", argv)
    sw.main()
    nb = json.loads((tmp_path / "o/notebook.ipynb").read_text())
    assert sw.source_bytes(nb) < 1_000_000
    diff = (tmp_path / "o/diff.md").read_text()
    assert ("- ランカーの入力元: local-ds" in diff) == (source == "local-ds")
    src = _frozen_cell37(nb)
    compile(src, "<frozen37>", "exec")
    assert src.count(f"assert s == '{'3' * 64}'") == 1


def test_main_local_ds_refuses_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--base", str(tmp_path / "b.ipynb"), "--base-meta", str(tmp_path / "m.json"),
                                      "--ranker-source", "local-ds", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit):
        sw.main()
    assert not (tmp_path / "o").exists()


def test_main_asserts_size_limit(tmp_path, monkeypatch):
    base, meta0 = _synthetic_base(monkeypatch)
    (tmp_path / "b.ipynb").write_text(json.dumps(base))
    (tmp_path / "m.json").write_text(json.dumps(meta0))
    monkeypatch.setattr(sw, "source_bytes", lambda nb: 1_000_000)
    monkeypatch.setattr(sys, "argv", ["x", "--base", str(tmp_path / "b.ipynb"), "--base-meta", str(tmp_path / "m.json"),
                                      "--ranker-source", "local-ds", "--ranker-sha256", "3" * 64, "--out", str(tmp_path / "o")])
    with pytest.raises(AssertionError):
        sw.main()
    assert not (tmp_path / "o").exists()


# ---- commit run の範囲（--commit-mode、#317 12/02 夜 項目 1）
SMOKE_C0 = ["A = 1\n", "COMMIT_MODE = 'fast'         # 'smoke': commit run validates 12 visible molecules\n", "B = 2\n"]


def _smoke_base(monkeypatch):
    base, meta = _synthetic_base(monkeypatch)
    base["cells"][0]["source"] = list(SMOKE_C0)
    return base, meta


def test_commit_mode_default_is_unchanged(monkeypatch):
    base, meta0 = _smoke_base(monkeypatch)
    nb0, m0, _ = sw.build(base, meta0, "2" * 64, ranker_source="local-ds")
    nb1, m1, _ = sw.build(base, meta0, "2" * 64, ranker_source="local-ds", commit_mode="fast")
    assert sw.DEFAULT_COMMIT_MODE == "fast"
    assert json.dumps(nb0) == json.dumps(nb1) and m0 == m1
    assert nb0["cells"][0]["source"] == SMOKE_C0


def test_commit_mode_smoke_changes_only_that_line(monkeypatch):
    base, meta0 = _smoke_base(monkeypatch)
    nb0, m0, _ = sw.build(base, meta0, "2" * 64, ranker_source="local-ds")
    nb, meta, _ = sw.build(base, meta0, "2" * 64, ranker_source="local-ds", commit_mode="smoke")
    assert m0 == meta
    j = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]  # noqa: E731
    assert [i for i in range(6) if j(nb0["cells"][i]) != j(nb["cells"][i])] == [0]
    a, b = j(nb0["cells"][0]).splitlines(), j(nb["cells"][0]).splitlines()
    d = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(a) == len(b) and d == [(SMOKE_C0[1].rstrip("\n"),
                                       "COMMIT_MODE = 'smoke'        # 'smoke': commit run validates 12 visible molecules")]
    assert j(nb["cells"][4]) == j(nb0["cells"][4])


def test_commit_mode_smoke_needs_the_line(monkeypatch):
    base, meta0 = _synthetic_base(monkeypatch)
    with pytest.raises(AssertionError, match="COMMIT_MODE"):
        sw.build(base, meta0, "2" * 64, commit_mode="smoke")


def test_main_smoke_writes_diff_note(tmp_path, monkeypatch):
    base, meta0 = _smoke_base(monkeypatch)
    (tmp_path / "b.ipynb").write_text(json.dumps(base))
    (tmp_path / "m.json").write_text(json.dumps(meta0))
    monkeypatch.setattr(sys, "argv", ["x", "--base", str(tmp_path / "b.ipynb"), "--base-meta", str(tmp_path / "m.json"),
                                      "--ranker-source", "local-ds", "--ranker-sha256", "3" * 64, "--commit-mode", "smoke",
                                      "--out", str(tmp_path / "o")])
    sw.main()
    diff = (tmp_path / "o/diff.md").read_text()
    assert "外側で変わったセル: [0, 4]" in diff and "'fast' → 'smoke'" in diff


# ---- 400 分子の commit run の版（--commit-mode visible400、#317 12/03 朝 項目 1、事前登録 issuecomment-7358013545）
KDIR400 = ROOT / "kernels" / "casmi26-ttp-ownfp-lgbm-v400"
V1_FROZEN_SHA = "73309f8a87abe9e0e9b7e08353760d90d30a1a826ad665ff9cad944853e0fd10"   # v1（smoke で push した版）の凍結
V400_FROZEN_SHA = "ba1ce76d3237e9db8f93a295434222867277a61209f2b259e938466b951be7bd"
# 事前登録した「変わってよい行」: (セル, 行〈1 始まり〉, 前, 後)
INNER_ALLOWED = [
    (30, 6, "SMOKE_N = 12", "SMOKE_N = 12 if IS_RERUN else 400"),
    (30, 16, "    ICE_BUDGET = 300", "    ICE_BUDGET = 5400"),
    (41, 150, "N1_BUDGET = 1200.0 if IS_RERUN else 600.0", "N1_BUDGET = 1200.0 if IS_RERUN else 1200.0"),
]


def _src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def _load(kdir):
    return json.loads((kdir / "notebook.ipynb").read_text())


def _cellwise_ndiff(cells_a, cells_b):
    """セルごとの difflib.ndiff。変わった行を (セル, 行〈1 始まり〉, 前, 後) で返す（行数が変わる差は assert で落とす）。"""
    import difflib
    assert len(cells_a) == len(cells_b)
    out = []
    for i, (x, y) in enumerate(zip(cells_a, cells_b)):
        assert x["cell_type"] == y["cell_type"] and x.get("metadata") == y.get("metadata"), i
        a, b = _src(x).split("\n"), _src(y).split("\n")
        d = list(difflib.ndiff(a, b))
        minus = [ln[2:] for ln in d if ln.startswith("- ")]
        plus = [ln[2:] for ln in d if ln.startswith("+ ")]
        if not minus and not plus:
            continue
        assert len(a) == len(b), ("line count changed", i)
        pos = [k for k in range(len(a)) if a[k] != b[k]]
        assert [a[k] for k in pos] == minus and [b[k] for k in pos] == plus, ("ndiff vs positional", i)
        out += [(i, k + 1, a[k], b[k]) for k in pos]
    return out


def test_v400_outer_cells_differ_only_in_frozen_lines():
    v1, v4 = _load(KDIR), _load(KDIR400)
    assert v1["metadata"] == v4["metadata"] and v1["nbformat"] == v4["nbformat"]
    ch = _cellwise_ndiff(v1["cells"], v4["cells"])
    assert [(c, ln) for c, ln, _, _ in ch] == [(4, 29), (4, 30)]
    assert ch[0][2] == f"FROZEN_SHA256 = '{V1_FROZEN_SHA}'" and ch[0][3] == f"FROZEN_SHA256 = '{V400_FROZEN_SHA}'"
    assert ch[1][2].startswith("FROZEN_B64 = '") and ch[1][3].startswith("FROZEN_B64 = '")
    # 外側セル 0 は v1 と同じ smoke（COMMIT_MODE の行）
    assert _src(v4["cells"][0]).count(sw.COMMIT_MODES["visible400"]) == 1 == _src(v4["cells"][0]).count("COMMIT_MODE =")
    assert sw.COMMIT_MODES["visible400"] == sw.COMMIT_MODES["smoke"]
    assert json.loads((KDIR400 / "kernel-metadata.json").read_text()) == json.loads((KDIR / "kernel-metadata.json").read_text())


def test_v400_inner_cells_differ_only_in_preregistered_lines():
    i1, i4 = sw.frozen_inner(_load(KDIR)), sw.frozen_inner(_load(KDIR400))
    assert hashlib.sha256(sw.encode_inner(i1)).hexdigest() == V1_FROZEN_SHA
    assert hashlib.sha256(sw.encode_inner(i4)).hexdigest() == V400_FROZEN_SHA
    assert i1["metadata"] == i4["metadata"]
    assert _cellwise_ndiff(i1["cells"], i4["cells"]) == INNER_ALLOWED
    # 版 1 の自前の 2 部品（セル 37: A′-fp16・ランカー 160 列 4 本）は v1 と同じバイト
    assert _src(i1["cells"][sw.CELL]) == _src(i4["cells"][sw.CELL])
    for i, c in enumerate(i4["cells"]):
        if c["cell_type"] == "code" and not _src(c).lstrip().startswith(("!", "%")):
            compile(_src(c), f"<frozen {i}>", "exec")


def test_v400_rerun_values_are_unchanged():
    """採点の再実行（IS_RERUN 真）で使われる値は 3 行とも v1 と同じ。commit（偽）だけが変わる。"""
    import ast
    i4 = sw.frozen_inner(_load(KDIR400))
    for is_rerun, smoke_n, n1 in ((True, 12, 1200.0), (False, 400, 1200.0)):
        ns = {"IS_RERUN": is_rerun}
        exec("SMOKE_N = 12 if IS_RERUN else 400\nN1_BUDGET = 1200.0 if IS_RERUN else 1200.0\n", ns)
        assert ns["SMOKE_N"] == smoke_n and ns["N1_BUDGET"] == n1
    # v1 の再実行の値も同じ（SMOKE_N 12・N1 1200）
    ns = {"IS_RERUN": True}
    exec("SMOKE_N = 12\nN1_BUDGET = 1200.0 if IS_RERUN else 600.0\n", ns)
    assert ns["SMOKE_N"] == 12 and ns["N1_BUDGET"] == 1200.0
    # ICE_BUDGET = 5400 の行は `if not IS_RERUN:` の中にだけある（再実行は通らない）。再実行の値はセル 26 の 5400
    tree = ast.parse(_src(i4["cells"][30]))
    ifs = [n for n in tree.body if isinstance(n, ast.If)]
    assert len(ifs) == 1 and ast.unparse(ifs[0].test) == "not IS_RERUN"
    inside = [ast.unparse(n) for n in ifs[0].body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "ICE_BUDGET"]
    assert inside == ["ICE_BUDGET = 5400"]
    assert not [n for n in tree.body if isinstance(n, ast.Assign) and "ICE_BUDGET" in ast.unparse(n.targets[0])]
    assert "TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, 5400, True" in _src(i4["cells"][26])


def test_generator_edits_reproduce_v400_bytes_from_v1():
    """生成器の置き換え（apply_inner_commit_edits）を v1 の凍結に当てると、commit 済みの v400 のノートとバイト一致。"""
    v1 = _load(KDIR)
    inner = sw.apply_inner_commit_edits(sw.frozen_inner(v1), "visible400")
    raw = sw.encode_inner(inner)
    assert hashlib.sha256(raw).hexdigest() == V400_FROZEN_SHA
    c4 = _src(v1["cells"][4])
    m = re.search(r"FROZEN_B64\s*=\s*'([A-Za-z0-9+/=]+)'", c4)
    c4n = c4.replace(m.group(1), base64.b64encode(raw).decode()).replace(V1_FROZEN_SHA, V400_FROZEN_SHA)
    nb = json.loads(json.dumps(v1))
    nb["cells"][4]["source"] = c4n
    assert json.dumps(nb, ensure_ascii=False, indent=1) + "\n" == (KDIR400 / "notebook.ipynb").read_text()
    assert sw.source_bytes(nb) < 1_000_000


def test_inner_commit_edits_noop_and_strict():
    v1 = _load(KDIR)
    i1 = sw.frozen_inner(v1)
    for mode in ("fast", "smoke"):
        assert sw.encode_inner(sw.apply_inner_commit_edits(json.loads(json.dumps(i1)), mode)) == sw.encode_inner(i1)
    i2 = sw.apply_inner_commit_edits(json.loads(json.dumps(i1)), "visible400")
    with pytest.raises(AssertionError, match="inner commit edit"):   # 2 回目は当たり 0 → 止まる
        sw.apply_inner_commit_edits(i2, "visible400")
    i3 = json.loads(json.dumps(i1))
    i3["cells"][30]["source"].append("SMOKE_N = 12\n")                # 当たり 2 → 止まる
    with pytest.raises(AssertionError, match="inner commit edit"):
        sw.apply_inner_commit_edits(i3, "visible400")


def test_v400_send_size_and_compile():
    nb = _load(KDIR400)
    assert sw.source_bytes(nb) < 1_000_000
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and not _src(c).lstrip().startswith(("!", "%")):
            compile(_src(c), f"<cell{i}>", "exec")
    diff = (KDIR400 / "diff.md").read_text()
    assert "外側で変わったセル: [0, 4]" in diff and V400_FROZEN_SHA in diff and "'fast' → 'smoke'" in diff
    for c, _, a, b in INNER_ALLOWED:
        assert f"  - セル {c}: `{a}` → `{b}`" in diff
