"""#421: L（0.524 系統）に自前の部品（A′・学び直した LightGBM・CH2・段 3）を載せる生成器
（scripts/submit/make_l_ownfp_lgbm_ch2_kernel.py）のテスト。CI で動く（ファイルの読み書きと sha256 だけ）。

- L の入力の sha256（ipynb・metadata）、外側セル 7 の本体 5a955edb…、凍結 d1e757c2…（T と同じ）
- 版 1 の内側の編集の当たり数（OLD_BANK 1・OLD_RK 1・visible400 の 3 行各 1）と、その後の凍結 ba1ce76d…
- CH2 の内側の編集 6 本の当たり数 1・1・2・1・1・1（当てる直前の本文で数える）
- 最後の凍結が、提出済みの kernels/casmi26-ttp-ownfp-lgbm-ch2/notebook.ipynb の凍結とバイト一致（0f7ed56e…）
- 外側はセル 7 だけが変わり、セル 7 は blob と本体の sha256 の 2 か所、本体は FROZEN_B64 と FROZEN_SHA256 の 2 か所だけ
- コミットしたノート・metadata が生成器の出力とバイトで同じ、全コードセル・本体・凍結の全セルが compile できる、
  送る大きさ < 1,000,000 B、metadata（id_no 無し、docker は L、自前の 2 つ、ほかは L のまま）
"""
import base64
import copy
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "submit"))
import make_l_ownfp_lgbm_ch2_kernel as M  # noqa: E402
import make_ttp_ownfp_lgbm_ch2_kernel as C  # noqa: E402
import make_ttp_ownfp_lgbm_kernel as G  # noqa: E402

# 出典: e2e3410 の tests/test_ch2_t4rec.py の V1CH2_RANKER_DS・V1CH2_RANKER_SHA（提出済み 59431552 の kernel と同じ値）
V1CH2_RANKER_DS = "taichiiiii/casmi26-v1ch2-ranker-local"
V1CH2_RANKER_SHA = "61d5b8ff7939ab485afdd165aa494273f3e977a369a1abda41f1083ef73ee1c4"
EXPECTED_BYTES = 941_524        # G.source_bytes
EXPECTED_CLI_BYTES = 941_439    # CLI が送る形


def _src(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


@pytest.fixture(scope="module")
def built():
    up_nb, up_meta = M.load_upstream()
    nb, meta, info = M.build(up_nb, up_meta, V1CH2_RANKER_DS, V1CH2_RANKER_SHA)
    return up_nb, up_meta, nb, meta, info


def test_ranker_values_match_ch2_test_source():
    txt = (ROOT / "tests" / "test_ch2_t4rec.py").read_text()
    assert f'V1CH2_RANKER_DS = "{V1CH2_RANKER_DS}"' in txt
    assert f'V1CH2_RANKER_SHA = "{V1CH2_RANKER_SHA}"' in txt


def test_upstream_inputs_pinned():
    assert hashlib.sha256(M.UP_NB.read_bytes()).hexdigest() == M.UP_NB_SHA
    assert hashlib.sha256(M.UP_META.read_bytes()).hexdigest() == M.UP_META_SHA
    up_nb, up_meta = M.load_upstream()
    assert up_meta["id"] == M.UP_REF and up_meta["docker_image"] == M.L_DOCKER
    _c7, _blob, body = M.unpack_body(up_nb)
    assert hashlib.sha256(body).hexdigest() == M.BODY_SHA
    _t, _b64, raw = M.frozen_from_body(body)
    assert hashlib.sha256(raw).hexdigest() == G.BASE_FROZEN_SHA == \
        "d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88"


def test_edit_hit_counts_and_v1_frozen():
    up_nb, _ = M.load_upstream()
    _c7, _blob, body = M.unpack_body(up_nb)
    _t, _b64, raw = M.frozen_from_body(body)
    inner = json.loads(raw)
    s37 = "".join(inner["cells"][G.CELL]["source"])
    assert s37.count(G.OLD_BANK) == 1 and s37.count(G.OLD_RK) == 1
    v400 = G.INNER_COMMIT_EDITS["visible400"]
    assert len(v400) == 3
    for cell, old, _new in v400:
        assert inner["cells"][cell]["source"].count(old) == 1
    M.v1_inner_edits(inner)
    assert hashlib.sha256(G.encode_inner(inner)).hexdigest() == C.BASE_FROZEN_SHA == \
        "ba1ce76d3237e9db8f93a295434222867277a61209f2b259e938466b951be7bd"
    blob, shas = C.ch2_blob()
    edits = C.inner_edits(V1CH2_RANKER_DS, V1CH2_RANKER_SHA, blob, shas)
    hits = []
    for cell, old, new, n in edits:
        hits.append(_src(inner["cells"][cell]).count(old))
        C.apply_inner(inner, [(cell, old, new, n)])
    assert hits == [1, 1, 2, 1, 1, 1]
    assert edits[-1][0] == 50 and edits[-1][1] == C.CELL50_OLD   # 6 本目 = セル 50 の E004_SMOKE_CHECK
    assert G.encode_inner(inner) == M.ch2_kernel_frozen_raw()


def test_final_frozen_equals_submitted_ch2_kernel(built):
    _up, _um, nb, _meta, info = built
    assert info["v1_frozen_sha256"] == C.BASE_FROZEN_SHA
    assert info["new_frozen_raw"] == M.ch2_kernel_frozen_raw()
    assert info["new_frozen_sha256"] == M.CH2_FROZEN_SHA == \
        "0f7ed56eaa64fb9717bbce5aab3e36305133d9cf49fa997db3676696d37047c6"
    _c7, _blob, body = M.unpack_body(nb)
    assert hashlib.sha256(body).hexdigest() == info["new_body_sha256"]
    _t, _b64, raw = M.frozen_from_body(body)
    assert raw == info["new_frozen_raw"]


def test_only_cell7_changes_and_only_two_spots(built):
    up_nb, _um, nb, _meta, _info = built
    assert len(nb["cells"]) == len(up_nb["cells"]) == 45
    changed = [i for i, (a, b) in enumerate(zip(up_nb["cells"], nb["cells"])) if a != b]
    assert changed == [M.BODY_CELL]
    assert {k: v for k, v in nb.items() if k != "cells"} == {k: v for k, v in up_nb.items() if k != "cells"}
    oc7, ob, obody = M.unpack_body(up_nb)
    nc7, nbb, nbody = M.unpack_body(nb)
    norm = lambda c7, b, body: c7.replace(b, "<BLOB>").replace(hashlib.sha256(body).hexdigest(), "<SHA>")  # noqa: E731
    assert norm(oc7, ob, obody) == norm(nc7, nbb, nbody)
    ot, ob64, oraw = M.frozen_from_body(obody)
    nt, nb64, nraw = M.frozen_from_body(nbody)
    normb = lambda t, b64, raw: t.replace(b64, "<B64>").replace(hashlib.sha256(raw).hexdigest(), "<FSHA>")  # noqa: E731
    assert normb(ot, ob64, oraw) == normb(nt, nb64, nraw)
    # COMMIT_MODE（c2）は L のまま 'smoke'（版 1 ＋ CH2 の visible400 の外側の値と同じ）
    c2 = _src(nb["cells"][M.CONFIG_CELL])
    assert c2.count("COMMIT_MODE =") == 1 and c2.count("COMMIT_MODE = 'smoke'") == 1
    assert C.KDIR.joinpath("notebook.ipynb").exists()
    assert G.COMMIT_MODES["visible400"].startswith("COMMIT_MODE = 'smoke'")


def test_committed_kernel_matches_generator(built):
    _up, _um, nb, meta, _info = built
    assert (M.KDIR / "notebook.ipynb").read_text() == json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    assert (M.KDIR / "kernel-metadata.json").read_text() == json.dumps(meta, indent=2) + "\n"


def test_compile_all_cells(built):
    _up, _um, nb, _meta, info = built
    n = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            s = _src(c)
            if not s.lstrip().startswith(("!", "%")):
                compile(s, f"<outer cell {i}>", "exec")
                n += 1
    assert n >= 30
    _c7, _b, body = M.unpack_body(nb)
    compile(body.decode("utf-8"), "<outer cell 7 body>", "exec")
    inner = json.loads(info["new_frozen_raw"])
    for i, c in enumerate(inner["cells"]):
        if c["cell_type"] == "code":
            s = _src(c)
            if not s.lstrip().startswith(("!", "%")):
                compile(s, f"<frozen cell {i}>", "exec")


def test_source_size(built):
    _up, _um, nb, _meta, info = built
    nb2 = json.loads(json.dumps(nb))
    for c in nb2["cells"]:
        if c["cell_type"] == "code":
            c["outputs"] = []
        if isinstance(c["source"], list):
            c["source"] = "".join(c["source"])
    nbytes = len(json.dumps(nb2).encode())
    # CLI（kaggle kernels push）の形: コードセルの outputs を空に、source を連結、json.dumps 既定
    assert nbytes == EXPECTED_CLI_BYTES < 1_000_000
    # G.source_bytes は markdown セルにも "outputs": null を足すので少し大きい（安全側）
    assert info["bytes"] == G.source_bytes(nb) == EXPECTED_BYTES < 1_000_000


def test_metadata(built):
    _up, up_meta, _nb, meta, _info = built
    assert "id_no" not in meta and "id_no" in up_meta
    assert meta["id"] == M.SLUG and meta["is_private"] is True and meta["code_file"] == "notebook.ipynb"
    assert meta["docker_image"] == up_meta["docker_image"] == M.L_DOCKER
    assert meta["dataset_sources"] == up_meta["dataset_sources"] + [V1CH2_RANKER_DS]
    assert meta["kernel_sources"] == up_meta["kernel_sources"] + ["taichiiiii/casmi26-fpnet06-aprime-fp16"]
    same = {k for k in up_meta if k not in ("id", "id_no", "title", "code_file", "is_private",
                                             "dataset_sources", "kernel_sources")}
    assert all(meta[k] == up_meta[k] for k in same)
    assert set(meta) == set(up_meta) - {"id_no"}


def test_tampered_frozen_is_refused():
    up_nb, up_meta = M.load_upstream()
    bad = copy.deepcopy(up_nb)
    c7, blob, body = M.unpack_body(bad)
    t, b64, raw = M.frozen_from_body(body)
    inner = json.loads(raw)
    inner["cells"][37]["source"] = inner["cells"][37]["source"] + ["# x\n"]
    nraw = G.encode_inner(inner)
    nt = t.replace(b64, base64.b64encode(nraw).decode()).replace(hashlib.sha256(raw).hexdigest(),
                                                                hashlib.sha256(nraw).hexdigest())
    nbody = nt.encode()
    nblob = base64.b85encode(lzma.compress(nbody)).decode()
    bad["cells"][7]["source"] = c7.replace(blob, nblob).replace(hashlib.sha256(body).hexdigest(),
                                                                hashlib.sha256(nbody).hexdigest())
    with pytest.raises(AssertionError):
        M.build(bad, up_meta, V1CH2_RANKER_DS, V1CH2_RANKER_SHA)


def test_v1_ranker_ds_refused():
    up_nb, up_meta = M.load_upstream()
    with pytest.raises(AssertionError):
        M.build(up_nb, up_meta, C.V1_RANKER_DS, V1CH2_RANKER_SHA)
    assert re.fullmatch(r"[0-9a-f]{64}", V1CH2_RANKER_SHA)
