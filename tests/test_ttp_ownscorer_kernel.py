"""#314 make_ttp_ownscorer_kernel の単体テスト（コミット済みの TTP baseline を土台に使う）。"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("make_ttp_ownscorer_kernel", HERE.parent / "scripts" / "submit" / "make_ttp_ownscorer_kernel.py")
K = importlib.util.module_from_spec(spec); sys.modules["make_ttp_ownscorer_kernel"] = K; spec.loader.exec_module(K)

BASE_RAW = (K.BASE_DIR / "notebook.ipynb").read_bytes()


def test_base_is_the_ttp_baseline():
    assert hashlib.sha256(BASE_RAW).hexdigest() == K.BASE_SHA256


def test_committed_output_matches_generator():
    assert K.main(["--check"]) == 0


def test_only_the_marker_line_changes_in_bytes():
    a = BASE_RAW.decode("utf-8")
    b = (K.OUT_DIR / "notebook.ipynb").read_text(encoding="utf-8")
    p = 0
    while a[p] == b[p]:
        p += 1
    s = 0
    while a[-1 - s] == b[-1 - s]:
        s += 1
    old_mid, new_mid = a[p:len(a) - s], b[p:len(b) - s]
    # 共通の前後を除いた残りが、置き換えた 1 行と新しい塊の中にだけ収まる
    assert old_mid in K.json_body(K.OLD) and new_mid in K.json_body(K.new_block(K.SCORER_SHA256))
    assert a.replace(K.json_body(K.OLD), K.json_body(K.new_block(K.SCORER_SHA256))) == b


def test_metadata_changes_only_the_swap():
    base = json.loads((K.BASE_DIR / "kernel-metadata.json").read_text())
    new = json.loads((K.OUT_DIR / "kernel-metadata.json").read_text())
    diff = {k for k in set(base) | set(new) if base.get(k) != new.get(k)}
    assert diff == {"id", "title", "kernel_sources", "model_sources"}
    assert base["kernel_sources"] == [K.V80_KERNEL] and new["kernel_sources"] == []
    assert new["model_sources"] == [K.MODEL_HANDLE] and new["is_private"] is True
    assert new["docker_image"] == base["docker_image"] and new["dataset_sources"] == base["dataset_sources"]


def test_size_and_compile():
    nb = json.loads((K.OUT_DIR / "notebook.ipynb").read_text(encoding="utf-8"))
    assert K.cli_size(nb) < K.SOURCE_LIMIT
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile(K.cell_sources(nb)[i], f"cell_{i}", "exec")


def test_marker_must_hit_once():
    raw = BASE_RAW.decode("utf-8")
    with pytest.raises(AssertionError):
        K.build_notebook(raw.replace(K.json_body(K.OLD), ""), "PENDING")
    with pytest.raises(AssertionError):
        K.build_notebook(raw + K.json_body(K.OLD), "PENDING")
    with pytest.raises(AssertionError):
        K.new_block("abc")


# ---- cell 7 の _swap_to_ours を偽の /kaggle/input の上で動かす ----

def _swap_fn(nb_txt, inp, work):
    src = K.cell_sources(json.loads(nb_txt))[K.CELL]
    body = src[src.index("def _swap_to_ours"):src.index("PUB_BUNDLE = BUNDLE")]
    assert body.count("_P('/kaggle/input')") == 1 and body.count("_P('/kaggle/working/ours_bundle')") == 1
    body = body.replace("_P('/kaggle/input')", f"_P({str(inp)!r})").replace("_P('/kaggle/working/ours_bundle')", f"_P({str(work)!r})")
    assert "_P('/kaggle" not in body
    scope = {}
    exec(compile(body, "cell7_swap", "exec"), scope)
    return scope["_swap_to_ours"]


def _put(d, files):
    d.mkdir(parents=True, exist_ok=True)
    for n, v in files.items():
        (d / n).write_bytes(v)


@pytest.fixture
def tree(tmp_path):
    inp = tmp_path / "input"
    kit = inp / "casmi-spectrum-model-v1" / "kit"
    _put(kit, {"model.py": b"m", "features.py": b"f", "config.json": b"{}", "final_model.pt": b"PUBLIC"})
    _put(inp / "casmi26-scorer-v2-model" / "x", {"final_model.pt": b"SCORERV2", "config_used.json": b"{}"})
    _put(inp / "casmi-scorer-x1full" / "x", {"final_model.pt": b"X1FULL", "config_used.json": b"{}"})
    return tmp_path, inp, kit


OWN = b"OWN-FULL-WEIGHTS"
OWN_SHA = hashlib.sha256(OWN).hexdigest()


def _mount_own(inp):
    _put(inp / "models" / "taichiiiii" / "casmi26-own-scorer" / "pytorch" / "full" / "1",
         {"final_model.pt": OWN, "config_used.json": b"{}"})


def test_new_cell_picks_own_model(tree):
    tmp, inp, kit = tree
    _mount_own(inp)
    fn = _swap_fn(K.build_notebook(BASE_RAW.decode(), OWN_SHA), inp, tmp / "w")
    out = Path(fn(str(kit)))
    assert (out / "final_model.pt").read_bytes() == OWN and (out / "config.json").read_bytes() == b"{}"


def test_new_cell_refuses_silent_fallback(tree):
    tmp, inp, kit = tree   # 自前が無い: 元のコードなら公開 kit の bundle へ黙って戻る
    fn = _swap_fn(K.build_notebook(BASE_RAW.decode(), OWN_SHA), inp, tmp / "w")
    with pytest.raises(AssertionError, match="OWN_SCORER mount"):
        fn(str(kit))


def test_new_cell_checks_sha(tree):
    tmp, inp, kit = tree
    _mount_own(inp)
    for sha in ("PENDING", "0" * 64):
        fn = _swap_fn(K.build_notebook(BASE_RAW.decode(), sha), inp, tmp / "w")
        with pytest.raises(AssertionError, match="sha256 mismatch"):
            fn(str(kit))


def test_base_cell_behaviour_on_same_tree(tree):
    """偽の木が本物の選び方を再現していることの確認: 元のセルは v80 を選び、無ければ公開 kit の bundle へ黙って戻る。"""
    tmp, inp, kit = tree
    fn = _swap_fn(BASE_RAW.decode(), inp, tmp / "w")
    assert Path(fn(str(kit))) == kit   # v80 が無いと OURS_BUNDLE = 公開 kit（例外なし）
    _put(inp / "notebooks" / "popwenman" / "casmi26-scorer-train-v80", {"final_model.pt": b"V80", "config_used.json": b"{}"})
    fn = _swap_fn(BASE_RAW.decode(), inp, tmp / "w2")
    assert (Path(fn(str(kit))) / "final_model.pt").read_bytes() == b"V80"
