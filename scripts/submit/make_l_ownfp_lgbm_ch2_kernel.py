#!/usr/bin/env python3
"""#421: L（omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps、version 2）に、版 1 ＋ CH2（提出済みの
kernels/casmi26-ttp-ownfp-lgbm-ch2、T 土台）と同じ自前の部品（A′・学び直した LightGBM・CH2・段 3）を載せたノートを作る。

    python scripts/submit/make_l_ownfp_lgbm_ch2_kernel.py --ranker-ds <owner/slug> --ranker-sha256 <sha256>

版 1 の生成器（make_ttp_ownfp_lgbm_kernel = G）と CH2 の生成器（make_ttp_ownfp_lgbm_ch2_kernel = C）の編集の一覧・関数を
import して使う（写さない）。G.build() は T の外側セル 4 の生の FROZEN_B64 を前提にするので、G からは OLD_BANK・OLD_RK・
new_bank・new_rk・apply_inner_commit_edits・encode_inner・source_bytes だけを使う。手順:
  1. L の外側セル 7（"Upstream V66AG code cell 5"）の lzma＋base85 の本体を展開（本体の sha256 5a955edb… を照合）
  2. 本体の FROZEN_B64 を復号（凍結の内側ノート、sha256 d1e757c2… = T と同じ）
  3. 版 1 の内側の編集: セル 37 の OLD_BANK → new_bank（1a = A′）・OLD_RK → new_rk（V1_RANKER_SHA、local-ds）、
     visible400 の 3 行（G.apply_inner_commit_edits）。結果の凍結 = 版 1 の visible400 の凍結 ba1ce76d…（assert）
  4. CH2 の内側の編集 6 本（C.inner_edits、当たり数 1・1・2・1・1・1 を C.apply_inner が assert）
  5. できた凍結が、提出済みの kernels/casmi26-ttp-ownfp-lgbm-ch2/notebook.ipynb に埋め込まれた凍結とバイト一致（assert）
  6. 本体の FROZEN_B64 と FROZEN_SHA256 を書き換え（各 1 か所）→ lzma＋base85 に詰め直し → セル 7 の blob と本体の
     sha256 を書き換え（各 1 か所）
外側のほかのセルは変えない。COMMIT_MODE: 版 1 ＋ CH2 の kernel は commit_mode visible400（外側の COMMIT_MODE = 'smoke'
＋内側の 3 行）。L の c2 は既に COMMIT_MODE = 'smoke' なので、その 1 行はそのまま（1 回だけあることを assert）。
L が足した後処理の定数は 1 つも変えない（外側セルは 7 以外バイトのまま）。
metadata: L の docker・dataset_sources・kernel_sources をそのまま、自前の 2 つ（ranker の dataset、A′ の kernel）を足す、
id・title を自分のものに、is_private true、id_no を消す、code_file = notebook.ipynb。
"""
import argparse
import base64
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "submit"))
import make_ttp_ownfp_lgbm_kernel as G  # noqa: E402  版 1 の生成器
import make_ttp_ownfp_lgbm_ch2_kernel as C  # noqa: E402  CH2 の生成器

KDIR = ROOT / "kernels" / "casmi26-l-ownfp-lgbm-ch2"
UP_DIR = KDIR / "upstream"
UP_REF = "omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps"   # current_version_number 2（12/07 の pull）
UP_NB = UP_DIR / "casmi26-lb-0-524-rerank-only-where-it-helps.ipynb"
UP_META = UP_DIR / "kernel-metadata.json"
UP_NB_SHA = "bc7284fff85e56edb35d5b4d99bfe7695326e0f796d867d2829e78baf6fcee6f"
UP_META_SHA = "ab1d62b13e6e8e3f7bc56bc0e47fb7e5cf808d18a8bc56a2f4cdf5399d1c5e52"
L_DOCKER = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
BODY_CELL = 7
BODY_SHA = "5a955edb251c69d3fe49d86568bf3930bc60a64c9fa8c17aa0293553ff545aae"   # L の外側セル 7 の本体（展開後）
CONFIG_CELL = 2
COMMIT_LINE = "COMMIT_MODE = 'smoke'"     # 版 1 ＋ CH2 の visible400 の外側の値と同じ（L は既にこの値）
CH2_KERNEL_NB = C.KDIR / "notebook.ipynb"  # 提出済み（59431552）の版 1 ＋ CH2
CH2_FROZEN_SHA = "0f7ed56eaa64fb9717bbce5aab3e36305133d9cf49fa997db3676696d37047c6"   # その凍結（#387 7444746016）
SLUG = "taichiiiii/casmi26-l-ownfp-lgbm-ch2"
TITLE = "casmi26 l ownfp lgbm ch2"
COMMIT_MODE = "visible400"
RANKER_SOURCE = "local-ds"
B85_RE = re.compile(r"b85decode\('([^']*)'\)")
FROZEN_RE = re.compile(r"FROZEN_B64\s*=\s*(['\"])([A-Za-z0-9+/=]+)\1")


def _src(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


def unpack_body(nb):
    """外側セル 7 の (セルの文字列, blob, 本体の bytes)。"""
    c7 = _src(nb["cells"][BODY_CELL])
    blobs = B85_RE.findall(c7)
    assert len(blobs) == 1, ("cell 7 b85 blob count", len(blobs))
    body = lzma.decompress(base64.b85decode(blobs[0]))
    assert hashlib.sha256(body).hexdigest() in c7 and c7.count(hashlib.sha256(body).hexdigest()) == 1
    return c7, blobs[0], body


def frozen_from_body(body):
    """本体の (文字列, FROZEN_B64 の文字列, 凍結の raw bytes)。FROZEN_SHA256 が本体に 1 回あることを assert。"""
    text = body.decode("utf-8")
    assert text.encode("utf-8") == body
    ms = list(FROZEN_RE.finditer(text))
    assert len(ms) == 1, ("FROZEN_B64 assignment count", len(ms))
    b64 = ms[0].group(2)
    raw = base64.b64decode(b64)
    assert text.count(b64) == 1 and text.count(hashlib.sha256(raw).hexdigest()) == 1
    return text, b64, raw


def ch2_kernel_frozen_raw(path=CH2_KERNEL_NB):
    """提出済みの版 1 ＋ CH2 のノートの外側セル 4 に埋め込まれた凍結の raw bytes。"""
    nb = json.loads(path.read_text())
    c4 = _src(nb["cells"][4])
    m = FROZEN_RE.search(c4)
    assert m is not None
    raw = base64.b64decode(m.group(2))
    assert c4.count(hashlib.sha256(raw).hexdigest()) == 1
    return raw


def v1_inner_edits(inner):
    """版 1 の内側の編集（G.build の凍結の部分と同じ手順・同じ引数: 1a・V1_RANKER_SHA・local-ds・visible400）。"""
    src = "".join(inner["cells"][G.CELL]["source"])
    assert src.count(G.OLD_BANK) == 1 and src.count(G.OLD_RK) == 1, (src.count(G.OLD_BANK), src.count(G.OLD_RK))
    new_src = src.replace(G.OLD_BANK, G.new_bank(None, G.DEFAULT_VARIANT)).replace(
        G.OLD_RK, G.new_rk(C.V1_RANKER_SHA, RANKER_SOURCE))
    compile(new_src, "<frozen cell 37>", "exec")
    inner["cells"][G.CELL]["source"] = new_src
    G.apply_inner_commit_edits(inner, COMMIT_MODE)
    return inner


def build(up_nb, up_meta, ranker_ds, ranker_sha):
    assert G.SHA_RE.fullmatch(ranker_sha), ranker_sha
    assert ranker_ds.startswith("taichiiiii/") and ranker_ds != C.V1_RANKER_DS, ranker_ds
    nb = json.loads(json.dumps(up_nb))
    c7, blob, body = unpack_body(nb)
    assert hashlib.sha256(body).hexdigest() == BODY_SHA
    text, old_b64, raw = frozen_from_body(body)
    assert hashlib.sha256(raw).hexdigest() == G.BASE_FROZEN_SHA, "L frozen differs from d1e757c2"
    inner = json.loads(raw)
    assert G.encode_inner(inner) == raw, "re-encoding the inner notebook is not byte-identical"
    # 3. 版 1
    v1_inner_edits(inner)
    v1_sha = hashlib.sha256(G.encode_inner(inner)).hexdigest()
    assert v1_sha == C.BASE_FROZEN_SHA, ("after v1 edits", v1_sha)
    # 4. CH2
    ch2b, shas = C.ch2_blob()
    edits = C.inner_edits(ranker_ds, ranker_sha, ch2b, shas)
    C.apply_inner(inner, edits)
    new_raw = G.encode_inner(inner)
    new_sha = hashlib.sha256(new_raw).hexdigest()
    # 6. 詰め直し
    new_b64 = base64.b64encode(new_raw).decode()
    assert text.count(old_b64) == 1 and text.count(G.BASE_FROZEN_SHA) == 1
    new_text = text.replace(old_b64, new_b64).replace(G.BASE_FROZEN_SHA, new_sha)
    new_body = new_text.encode("utf-8")
    new_body_sha = hashlib.sha256(new_body).hexdigest()
    new_blob = base64.b85encode(lzma.compress(new_body, preset=9 | lzma.PRESET_EXTREME)).decode()
    assert "'" not in new_blob and "\\" not in new_blob
    assert c7.count(blob) == 1 and c7.count(BODY_SHA) == 1
    new_c7 = c7.replace(blob, new_blob).replace(BODY_SHA, new_body_sha)
    compile(new_c7, "<outer cell 7>", "exec")
    compile(new_text, "<outer cell 7 body>", "exec")
    nb["cells"][BODY_CELL]["source"] = new_c7 if isinstance(up_nb["cells"][BODY_CELL]["source"], str) \
        else new_c7.splitlines(True)
    # COMMIT_MODE（外側 c2）は L のまま。1 回だけあることを確かめる
    c2 = _src(nb["cells"][CONFIG_CELL])
    assert c2.count("COMMIT_MODE =") == 1 and c2.count(COMMIT_LINE) == 1, "c2 COMMIT_MODE line"
    meta = make_meta(up_meta, ranker_ds)
    nbytes = G.source_bytes(nb)
    assert nbytes < C.SIZE_LIMIT, ("kernel source too large", nbytes)
    return nb, meta, dict(v1_frozen_sha256=v1_sha, new_frozen_sha256=new_sha, new_body_sha256=new_body_sha,
                          new_frozen_raw=new_raw, bytes=nbytes, ch2_sha256=shas,
                          inner_edit_hits=[n for (_c, _o, _n, n) in edits])


def make_meta(up_meta, ranker_ds):
    meta = json.loads(json.dumps(up_meta))
    meta["id"] = SLUG
    meta["title"] = TITLE
    meta.pop("id_no", None)
    meta["code_file"] = "notebook.ipynb"
    meta["is_private"] = True
    ds = list(meta.get("dataset_sources") or [])
    assert ranker_ds not in ds
    meta["dataset_sources"] = ds + [ranker_ds]
    ks = list(meta.get("kernel_sources") or [])
    fp = G.INFER_FPNET[G.DEFAULT_VARIANT]["kernel"]
    assert fp not in ks
    meta["kernel_sources"] = ks + [fp]
    return meta


def load_upstream():
    nb_bytes, meta_bytes = UP_NB.read_bytes(), UP_META.read_bytes()
    assert hashlib.sha256(nb_bytes).hexdigest() == UP_NB_SHA
    assert hashlib.sha256(meta_bytes).hexdigest() == UP_META_SHA
    return json.loads(nb_bytes), json.loads(meta_bytes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranker-ds", required=True)
    ap.add_argument("--ranker-sha256", required=True)
    ap.add_argument("--out", type=Path, default=KDIR)
    a = ap.parse_args()
    if a.ranker_sha256.startswith("PENDING"):
        ap.error("ranker sha256 が PENDING（このノートは作らない）")
    up_nb, up_meta = load_upstream()
    nb, meta, info = build(up_nb, up_meta, a.ranker_ds, a.ranker_sha256)
    assert info["new_frozen_raw"] == ch2_kernel_frozen_raw(), "frozen differs from the submitted v1+CH2 kernel"
    assert info["new_frozen_sha256"] == CH2_FROZEN_SHA
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", a.out, "v1 frozen", info["v1_frozen_sha256"], "frozen", info["new_frozen_sha256"],
          "body", info["new_body_sha256"], "bytes", info["bytes"], "hits", info["inner_edit_hits"])


if __name__ == "__main__":
    main()
