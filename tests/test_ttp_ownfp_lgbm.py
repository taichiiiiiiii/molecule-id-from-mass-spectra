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


def test_committed_notebook_is_launch_ready_draft():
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
    assert "/kaggle/input/notebooks/taichiiiii/casmi26-v4b-s3full/ranker_v4b.pkl" in src
    assert "casmi26-fpnet-full1" not in src and "fpnet_full1.pt" not in src and "fpnet_final" not in src
    assert src.count("'PENDING'.startswith('PENDING')") == 1   # ランカーは s3 の後まで PENDING
    assert meta["id"] == sw.SLUG and meta["is_private"] is True and "id_no" not in meta
    assert "taichiiiii/casmi26-fpnet06-aprime-fp16" in meta["kernel_sources"]
    assert "taichiiiii/casmi26-v4b-s3full" in meta["kernel_sources"]
    assert "taichiiiii/casmi26-fpnet06-aprime" not in meta["kernel_sources"]
    assert "taichiiiii/casmi26-v4b-retrain-ownfp" not in meta["kernel_sources"]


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
