#!/usr/bin/env python3
"""
Issue #308: 版 A（81 列）の提出の形のノートブック（Kaggle GPU T4、提出しない）と、その小さな入力データセットを作る。

make_e2e_timing_kernel.py（#274/#288）・make_e2e_timing_v4_kernel.py（#302）と同じ形:
- コードは 1 つの base85(xz(zip, 無圧縮)) の塊にして埋め込む。セットアップのセルは #288 と同じもの（展開・入力のリンク・
  rdkit）に、版 A の入力（ranker_version_a.txt・features_version_a.json、MANIFEST_version_a.json の sha256）の確かめを足す
- 実行のセルは、最初にトップレベルで正しい形の fallback の submission.csv（sample_submission の id、各行 CCO）を書き、
  scripts/kaggle/version_a.py を新しいセッションの子のプロセスとして動かす。開始（T0）から DEADLINE_SECS を過ぎたら
  子のプロセスの組を止める（PubChem の worker・GLACIER の子を含む）。ランナーには GRACE_SECS 前の時刻を上限として渡す
  （段の間と GLACIER の予測で自分で止まり、stopped_at を書く）。成功すれば version_a.py が submission.csv を置き換える
- 生成のときに、セルと塊の中の .py をすべて compile() し、送信サイズ < 1,000,000 B を assert する
- metadata: enable_gpu true、is_private true、machine_shape NvidiaTeslaT4、#288 と同じ固定のイメージ

    python scripts/kaggle/make_version_a_kernel.py                      # kernels/version_a/ にノートと metadata
    python scripts/kaggle/make_version_a_kernel.py --inputs-dir <dir> \\
        --ranker-dir outputs/local_eval/ranker/submit_version_a_308      # 入力データセットのディレクトリも作る
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, m)
    spec.loader.exec_module(m)
    return m


MK = _load("make_e2e_timing_kernel")
KERNEL_ID = "taichiiiii/casmi26-version-a-e2e"
INPUTS_DS = "taichiiiii/casmi26-version-a-inputs"
GLACIER_DS = "ahmedberatozer/casmi26-glacier"     # gl_runner.py・ckpt/glacier.pt（sha256 は e2e_timing_v3 で確かめる）
ICEBERG_DS = "ahmedberatozer/casmi26-iceberg"     # GLACIER の依存の wheel
SOURCES = MK.SOURCES + [GLACIER_DS, ICEBERG_DS, INPUTS_DS]
MACHINE_SHAPE = "NvidiaTeslaT4"
CODE_FILES = MK.CODE_FILES + [
    "scripts/kaggle/version_a.py",
    "scripts/kaggle/e2e_timing_v3.py", "scripts/kaggle/e2e_timing_v4.py",
    "scripts/features/neighbour_ref.py", "scripts/features/add_neighbour_ref.py",
    "scripts/features/glacier_match.py", "scripts/features/add_glacier_match.py",
    "scripts/bench/glacier_l60.py", "scripts/bench/glacier_counts.py",
]
INPUT_FILES = ("ranker_version_a.txt", "features_version_a.json")
INPUTS_MANIFEST = "MANIFEST_version_a.json"
DEADLINE_SECS = 16_200          # 9 h の 50%（ノートの中の打ち切り。判定の基準ではない）
GRACE_SECS = 120                # ランナーには打ち切りの 120 s 前を上限として渡す（段の間・GLACIER で自分で止まる余裕）
MAX_INPUT_BYTES = 20 * 1024 * 1024

SETUP_EXTRA = r'''
# #308: 版 A の入力（81 列のランカーと特徴の一覧）
INPA = find("ranker_version_a.txt").parent
_ma = json.loads((INPA / "MANIFEST_version_a.json").read_text())
for f, h in _ma["files"].items():
    assert hashlib.sha256((INPA / f).read_bytes()).hexdigest() == h, f"版 A の入力 {f} の sha256 が違う"
print("version_a inputs", INPA, sorted(_ma["files"]))
'''

RUN = r'''
# #308: 版 A を提出の形で端から端まで（提出はしない）。最初に fallback の submission.csv を書く
import csv, signal, threading
OUT = Path("/kaggle/working")
CODE_COMMIT = "__COMMIT__"
DEADLINE = T0 + __DEADLINE__
print("TAG " + json.dumps(dict(stage="code", commit=CODE_COMMIT, deadline_secs=__DEADLINE__)), flush=True)
_ids = [r[0] for r in list(csv.reader(open(COMP / "sample_submission.csv")))[1:]]
with open(OUT / "submission.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["molecule_id", "smiles"])
    for m in _ids:
        w.writerow([m, "CCO"])
print("TAG " + json.dumps(dict(stage="fallback_written", n=len(_ids))), flush=True)
cmd = [sys.executable, "-u", "scripts/kaggle/version_a.py", "--test", str(COMP / "test.parquet"),
       "--sample", str(COMP / "sample_submission.csv"), "--ranker64", str(INP / "ranker_submit.txt"),
       "--features64", str(INP / "features.json"), "--ranker-a", str(INPA / "ranker_version_a.txt"),
       "--features-a", str(INPA / "features_version_a.json"), "--out-dir", str(OUT), "--t0", str(T0),
       "--deadline", str(DEADLINE - __GRACE__), "--device", "cuda", "--pubchem-workers", "auto", "--gl-site", "/kaggle/working/gl_site"]
killed = []
with open(OUT / "version_a.log", "w") as log:
    p = subprocess.Popen(cmd, cwd=R, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                         env=dict(os.environ, CASMI_CODE_COMMIT=CODE_COMMIT))
    def _kill():
        killed.append(time.time() - T0)
        try:
            os.killpg(p.pid, signal.SIGKILL)       # 子のプロセスの組（PubChem の worker を含む）
        except ProcessLookupError:
            pass
    killer = threading.Timer(max(1.0, DEADLINE - time.time()), _kill)
    killer.start()
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line)
    rc = p.wait()
    killer.cancel()
status = dict(rc=rc, killed_at=killed[0] if killed else None, elapsed=round(time.time() - T0, 1))
if (OUT / "version_a_timing.json").is_file():
    _t = json.loads((OUT / "version_a_timing.json").read_text())
    status.update(completed=_t.get("completed"), stopped_at=_t.get("stopped_at"), judge=_t.get("judge"),
                  error=_t.get("error"))
status["submission"] = "version_a" if rc == 0 and status.get("completed", [])[-1:] == ["rank_a"] else "fallback_cco"
(OUT / "version_a_status.json").write_text(json.dumps(status, indent=1, ensure_ascii=False))
print("TAG " + json.dumps(dict(stage="final", **status), ensure_ascii=False), flush=True)
'''


def code_commit(root: Path = ROOT) -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        tracked = [f for f in CODE_FILES if not f.startswith("data/")]
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *tracked], cwd=root, capture_output=True,
                               text=True, check=True).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_notebook(root: Path = ROOT, commit: str | None = None, deadline_secs: int = DEADLINE_SECS):
    commit = commit if commit is not None else code_commit(root)
    assert '"' not in commit and "\\" not in commit
    assert int(deadline_secs) >= 1
    blob, manifest = MK.pack(CODE_FILES, root)
    setup = MK.SETUP.replace("__MANIFEST__", json.dumps(manifest, indent=0)).replace("__BLOB__", blob)
    marker = "os.environ[\"NUMBA_CACHE_DIR\"]"
    assert setup.count(marker) == 1
    setup = setup.replace(marker, SETUP_EXTRA.strip("\n") + "\n" + marker)
    run = RUN.replace("__COMMIT__", commit).replace("__DEADLINE__", str(int(deadline_secs))).replace("__GRACE__", str(GRACE_SECS))
    md = ("# casmi26 version A e2e (#308)\n版 A（81 列: #288 の 64 列 ＋ GLACIER 15 列 ＋ N1 2 列）を提出の形で、見える test を"
          "端から端まで通す（GPU T4）。提出しない。ランカーは dev の全行で学習した配線と時間の確認用の 1 本で、評価には使わない。"
          "最初に fallback の submission.csv を書き、開始から 16,200 s で子のプロセスを止める。")
    nb = dict(nbformat=4, nbformat_minor=5,
              metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
              cells=[MK.cell(md, "markdown"), MK.cell(setup), MK.cell(run)])
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "<cell>", "exec")
    for n, b in MK.unpack(blob).items():
        assert hashlib.sha256(b).hexdigest() == manifest[n]
        if n.endswith(".py"):
            compile(b.decode("utf-8"), n, "exec")
    size = MK.push_bytes(nb)
    assert size < MK.MAX_PUSH_BYTES, f"送信サイズ {size} B が 1 MB 以上"
    return nb, dict(push_bytes=size, blob_chars=len(blob), n_files=len(manifest), manifest=manifest, commit=commit,
                    deadline_secs=int(deadline_secs))


def run_params(nb: dict) -> dict:
    import re
    src = "".join(nb["cells"][-1]["source"])
    return dict(commit=re.search(r'CODE_COMMIT = "([^"]*)"', src).group(1),
                deadline_secs=int(re.search(r"DEADLINE = T0 \+ (\d+)", src).group(1)))


def kernel_metadata() -> dict:
    return dict(id=KERNEL_ID, title="casmi26 version a e2e", code_file="notebook.ipynb", language="python",
                kernel_type="notebook", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                keywords=[], dataset_sources=SOURCES, kernel_sources=[], competition_sources=[MK.COMPETITION],
                model_sources=[], machine_shape=MACHINE_SHAPE, docker_image=MK.DOCKER_IMAGE)


def build_inputs(inputs_dir: Path, ranker_dir: Path) -> dict:
    """入力データセットのディレクトリ（ranker_version_a.txt・features_version_a.json・MANIFEST_version_a.json）。"""
    meta = json.loads((ranker_dir / "meta.json").read_text())
    assert meta["kind"] == "version_a" and meta["n_features"] == 81, meta.get("kind")
    if inputs_dir.exists():
        shutil.rmtree(inputs_dir)
    inputs_dir.mkdir(parents=True)
    for f in INPUT_FILES:
        shutil.copy(ranker_dir / f, inputs_dir / f)
    files = {f: MK.sha256_file(inputs_dir / f) for f in INPUT_FILES}
    sizes = {f: (inputs_dir / f).stat().st_size for f in INPUT_FILES}
    assert files["ranker_version_a.txt"] == meta["model_sha256"]
    assert files["features_version_a.json"] == meta["features_json_sha256"]
    man = dict(issue=308, files=files, sizes=sizes, ranker_meta=meta)
    (inputs_dir / INPUTS_MANIFEST).write_text(json.dumps(man, indent=1, ensure_ascii=False))
    (inputs_dir / "dataset-metadata.json").write_text(json.dumps(
        dict(title="casmi26-version-a-inputs", id=INPUTS_DS, licenses=[dict(name="MIT")]), indent=2))
    total = sum(p.stat().st_size for p in inputs_dir.iterdir())
    assert total <= MAX_INPUT_BYTES, f"入力データセットが 20 MB を超える: {total}"
    listing = {f: sizes[f] for f in INPUT_FILES}
    listing[INPUTS_MANIFEST] = (inputs_dir / INPUTS_MANIFEST).stat().st_size
    return dict(dir=str(inputs_dir), files=files, sizes=sizes, total_bytes=total, expected_listing=listing)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "kernels/version_a")
    ap.add_argument("--inputs-dir", type=Path, default=None)
    ap.add_argument("--ranker-dir", type=Path, default=ROOT / "outputs/local_eval/ranker/submit_version_a_308")
    ap.add_argument("--deadline-secs", type=int, default=DEADLINE_SECS)
    a = ap.parse_args(argv)
    nb, info = build_notebook(deadline_secs=a.deadline_secs)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    (a.out_dir / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(), indent=2))
    rep = dict(kernel=str(a.out_dir), **{k: v for k, v in info.items() if k != "manifest"})
    if a.inputs_dir:
        rep["inputs"] = build_inputs(a.inputs_dir, a.ranker_dir)
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
