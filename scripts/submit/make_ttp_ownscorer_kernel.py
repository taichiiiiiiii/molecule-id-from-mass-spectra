#!/usr/bin/env python3
"""#314: TTP baseline（taichiiiii/casmi26-ttp-baseline、#312）のニューラルスコアラー OURS_BUNDLE を自前の full に替えたノートを作る。

    python scripts/submit/make_ttp_ownscorer_kernel.py [--scorer-sha256 <自前 full の final_model.pt の sha256>] [--check]

土台: kernels/casmi26-ttp-baseline/notebook.ipynb（kozykappa/casmi26-from-0-501-to-0-511-npx-e180x-vt とバイト一致、
sha256 1ce6058f…）。出力: kernels/casmi26-ttp-ownscorer/{notebook.ipynb, kernel-metadata.json}。

変えるのは 1 か所だけ（docs/research/ttp-scorer-swap.md の §4）:
  ノート セル 7 の `_swap_to_ours` 20 行目（OURS_BUNDLE の選び方）。`'scorer-train-v80' in str(h)` の 1 行を、
  自前の private Kaggle Model（taichiiiii/casmi26-own-scorer/PyTorch/full/1）のパスを選ぶ行に替え、
  「ちょうど 1 本見つかる」「final_model.pt の sha256 が固定の値」の assert を足す。
  見つからないとき元のコードは、ほかの bundle か公開 kit の bundle に黙って戻る（例外なし）ので、ここで止める。
  OURS_BUNDLE を読む 3 か所（(a) cell 7 の 0.5·z(public)+0.5·z(ours)、(b) score_outside_candidates、
  (c) cell 23 VT の NEURAL ×0.15）はこの 1 つの変数を通るので、コードは変えずに全部自前になる。
metadata: id・title・code_file と、kernel_sources の popwenman/casmi26-scorer-train-v80 → model_sources の自前 Model。

置き換えは JSON の生の文字列の上で行い（1 回だけ当たることを assert）、他のバイトは変えない。
--scorer-sha256 の既定は SCORER_SHA256（Model から落として一致を確かめた自前 full の値）。'PENDING' を渡すと
commit run のセル 7 で例外を出すノートになる（テスト用。push しない）。
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = ROOT / "kernels" / "casmi26-ttp-baseline"
OUT_DIR = ROOT / "kernels" / "casmi26-ttp-ownscorer"
BASE_SHA256 = "1ce6058f70fdc660c0b4f7e8a21883954f11c5fe4af60c0db7842dc6b27d1205"
SLUG = "taichiiiii/casmi26-ttp-ownscorer-full"
V80_KERNEL = "popwenman/casmi26-scorer-train-v80"
MODEL_HANDLE = "taichiiiii/casmi26-own-scorer/PyTorch/full/1"
# Kaggle Model の mount: /kaggle/input/models/<owner>/<model>/pytorch/<variation>/<version>/<file>（framework は小文字）
MOUNT_KEY = "casmi26-own-scorer/pytorch/full/"
CELL = 7
SOURCE_LIMIT = 1_000_000  # kernels push の上限（CLI が送る形で数える）
# #314 自前 full の final_model.pt（Model taichiiiii/casmi26-own-scorer/PyTorch/full/1 から落として一致を確かめた値、11/30）
SCORER_SHA256 = "f89dce3e5e8baaf5d1fdd0b3ee33282e18d9e5bb787d432eebe32d6f6b0f3029"

OLD = "    _own = [h for h in _hits if 'scorer-train-v80' in str(h)]      # ours: keep the pipeline's scorer fixed when tier scorers are attached\n"


def new_block(scorer_sha: str) -> str:
    assert scorer_sha == "PENDING" or (len(scorer_sha) == 64 and all(c in "0123456789abcdef" for c in scorer_sha)), scorer_sha
    return (f"    _own = [h for h in _hits if '{MOUNT_KEY}' in str(h).lower()]   # #314: own-trained scorer (full) instead of {V80_KERNEL}\n"
            f"    assert len(_own) == 1, ('OWN_SCORER mount', [str(h) for h in _hits])\n"
            f"    import hashlib as _h\n"
            f"    _own_sha = _h.sha256(_own[0].read_bytes()).hexdigest()\n"
            f"    assert _own_sha == '{scorer_sha}', ('OWN_SCORER sha256 mismatch', str(_own[0]), _own_sha)\n"
            f"    print('OWN_SCORER ok', str(_own[0]), _own_sha, flush=True)\n")


def json_body(s: str) -> str:
    """s を JSON の文字列リテラルにしたときの中身（両端の引用符なし）。"""
    return json.dumps(s, ensure_ascii=False)[1:-1]


def cell_sources(nb: dict) -> list[str]:
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]


def cli_size(nb: dict) -> int:
    """kernels push が送る大きさ（出力を空にし、source を 1 本の文字列にして json.dumps の既定）。"""
    nb = json.loads(json.dumps(nb))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"] = []
        if isinstance(c["source"], list):
            c["source"] = "".join(c["source"])
    return len(json.dumps(nb))


def build_notebook(base_raw: str, scorer_sha: str) -> str:
    old_j, new_j = json_body(OLD), json_body(new_block(scorer_sha))
    n = base_raw.count(old_j)
    assert n == 1, f"marker の行が {n} 回見つかった（1 回のはず）"
    out = base_raw.replace(old_j, new_j)
    check_notebook(json.loads(base_raw), json.loads(out), scorer_sha)
    return out


def check_notebook(base: dict, new: dict, scorer_sha: str) -> None:
    a, b = cell_sources(base), cell_sources(new)
    assert len(a) == len(b)
    changed = [i for i in range(len(a)) if a[i] != b[i]]
    assert changed == [CELL], changed
    for i, (ca, cb) in enumerate(zip(base["cells"], new["cells"])):
        if i != CELL:
            assert ca == cb, i
    diff = [l for l in difflib.unified_diff(a[CELL].splitlines(True), b[CELL].splitlines(True), n=0)
            if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    assert [l for l in diff if l.startswith("-")] == ["-" + OLD], diff
    assert [l[1:] for l in diff if l.startswith("+")] == new_block(scorer_sha).splitlines(True), diff
    assert base["metadata"] == new["metadata"]
    for i, c in enumerate(new["cells"]):
        if c["cell_type"] == "code":
            compile(cell_sources(new)[i], f"cell_{i}", "exec")
    size = cli_size(new)
    assert size < SOURCE_LIMIT, size


def build_meta(base_meta: dict) -> dict:
    m = dict(base_meta)
    m.pop("id_no", None)
    assert m["kernel_sources"].count(V80_KERNEL) == 1, m["kernel_sources"]
    assert not m.get("model_sources"), m.get("model_sources")
    m.update(id=SLUG, title=SLUG.split("/")[1], code_file="notebook.ipynb", is_private=True,
             kernel_sources=[k for k in m["kernel_sources"] if k != V80_KERNEL],
             model_sources=[MODEL_HANDLE])
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer-sha256", default=SCORER_SHA256)
    ap.add_argument("--check", action="store_true", help="書かずに、コミット済みの出力と一致するかだけ見る")
    args = ap.parse_args(argv)
    raw_b = (BASE_DIR / "notebook.ipynb").read_bytes()
    assert hashlib.sha256(raw_b).hexdigest() == BASE_SHA256, "土台のノートが TTP baseline と違う"
    nb_txt = build_notebook(raw_b.decode("utf-8"), args.scorer_sha256)
    meta_txt = json.dumps(build_meta(json.loads((BASE_DIR / "kernel-metadata.json").read_text())), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        ok = ((OUT_DIR / "notebook.ipynb").read_text(encoding="utf-8") == nb_txt
              and (OUT_DIR / "kernel-metadata.json").read_text() == meta_txt)
        print("check", "ok" if ok else "DIFFERS")
        return 0 if ok else 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "notebook.ipynb").write_text(nb_txt, encoding="utf-8")
    (OUT_DIR / "kernel-metadata.json").write_text(meta_txt)
    print("wrote", OUT_DIR, SLUG, "scorer_sha256", args.scorer_sha256,
          "cli_size", cli_size(json.loads(nb_txt)), "sha256", hashlib.sha256(nb_txt.encode()).hexdigest()[:16])
    return 0


if __name__ == "__main__":
    sys.exit(main())
