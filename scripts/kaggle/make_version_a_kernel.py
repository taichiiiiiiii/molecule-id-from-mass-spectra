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

#320: `--models fold0|bag5|bag5_timing`。既定 fold0 は今までと同じノート（kernels/version_a/ とバイト一致）。
bag5 は scripts/kaggle/version_a_bag5.py（5 組の流れとまとめ）を足し、天然物のモデル fold 0〜4 の private dataset
NP5_DS を確かめるセルと RUN_BAG5 を使う。bag5_timing は Kaggle CPU の時間測定用（GPU なし、先頭 40 分子、
--skip-glacier、出力は /kaggle/working/timing/、提出しない）。

    python scripts/kaggle/make_version_a_kernel.py --models bag5_timing --np-inputs-dir <dir>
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

MODELS = ("fold0", "bag5", "bag5_timing")
BAG5_FILE = "scripts/kaggle/version_a_bag5.py"
NP5_DS = "taichiiiii/casmi26-bag5-np-models"
NP5_MANIFEST = "MANIFEST_bag5_np.json"
NP5_SRC = "outputs/local_eval/np_likeness/model_fold{k}.txt"
BAG5_KERNEL = {"bag5": ("taichiiiii/casmi26-version-a-bag5", "casmi26 version a bag5"),
               "bag5_timing": ("taichiiiii/casmi26-version-a-bag5-timing", "casmi26 version a bag5 timing")}
TIMING_LIMIT = 40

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

SETUP_BAG5 = r'''
# #320: 天然物らしさのモデル fold 0〜4（bag5 の流れ k が使う）
NP5 = find("MANIFEST_bag5_np.json").parent
_m5 = json.loads((NP5 / "MANIFEST_bag5_np.json").read_text())
for f, h in _m5["files"].items():
    assert hashlib.sha256((NP5 / f).read_bytes()).hexdigest() == h, f"bag5 の入力 {f} の sha256 が違う"
print("bag5 np models", NP5, sorted(_m5["files"]))
'''

RUN_BAG5 = r'''
# #320: 版 A の 5 組のバギング（bag5、提出はしない）。最初に fallback、流れ 0 の後に flow0、5 本の後に bag5 の submission.csv
import csv, signal, threading
OUT = Path("/kaggle/working")
CODE_COMMIT = "__COMMIT__"
MODELS = "__MODELS__"
DEADLINE = T0 + __DEADLINE__
OUTB = OUT / "timing" if MODELS == "bag5_timing" else OUT     # 時間測定は先頭の分子だけなので fallback と分ける
OUTB.mkdir(parents=True, exist_ok=True)
print("TAG " + json.dumps(dict(stage="code", commit=CODE_COMMIT, models=MODELS, deadline_secs=__DEADLINE__)), flush=True)
_ids = [r[0] for r in list(csv.reader(open(COMP / "sample_submission.csv")))[1:]]
with open(OUT / "submission.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["molecule_id", "smiles"])
    for m in _ids:
        w.writerow([m, "CCO"])
print("TAG " + json.dumps(dict(stage="fallback_written", n=len(_ids))), flush=True)
cmd = [sys.executable, "-u", "scripts/kaggle/version_a_bag5.py", "--test", str(COMP / "test.parquet"),
       "--sample", str(COMP / "sample_submission.csv"), "--ranker64", str(INP / "ranker_submit.txt"),
       "--features64", str(INP / "features.json"), "--ranker-a", str(INPA / "ranker_version_a.txt"),
       "--features-a", str(INPA / "features_version_a.json"), "--np-dir", str(NP5), "--out-dir", str(OUTB),
       "--t0", str(T0), "--deadline", str(DEADLINE - __GRACE__), "--device", "__DEVICE__", "--pubchem-workers", "auto",
       "--gl-site", "/kaggle/working/gl_site"] + __EXTRA__
killed = []
with open(OUT / "version_a_bag5.log", "w") as log:
    p = subprocess.Popen(cmd, cwd=R, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                         env=dict(os.environ, CASMI_CODE_COMMIT=CODE_COMMIT))
    def _kill():
        killed.append(time.time() - T0)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    killer = threading.Timer(max(1.0, DEADLINE - time.time()), _kill)
    killer.start()
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line)
    rc = p.wait()
    killer.cancel()
status = dict(rc=rc, models=MODELS, killed_at=killed[0] if killed else None, elapsed=round(time.time() - T0, 1))
_t = {}
if (OUTB / "version_a_bag5_timing.json").is_file():
    _t = json.loads((OUTB / "version_a_bag5_timing.json").read_text())
    status.update(completed=_t.get("completed"), stopped_at=_t.get("stopped_at"), error=_t.get("error"),
                  judge=_t.get("judge"), extrapolation=_t.get("extrapolation"), gl_union_jobs=_t.get("gl_union_jobs"))
if MODELS == "bag5_timing":
    status["submission"] = "fallback_cco（時間測定。提出しない）"
elif rc == 0 and (_t.get("completed") or [])[-1:] == ["combine"]:
    status["submission"] = "bag5"
else:
    status["submission"] = _t.get("submission") or "fallback_cco"
(OUT / "version_a_bag5_status.json").write_text(json.dumps(status, indent=1, ensure_ascii=False))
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


def build_notebook(root: Path = ROOT, commit: str | None = None, deadline_secs: int = DEADLINE_SECS,
                   models: str = "fold0"):
    assert models in MODELS, models
    if models != "fold0":
        return build_bag5_notebook(root, commit, deadline_secs, models)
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


def bag5_files() -> list:
    return CODE_FILES + [BAG5_FILE]


def build_bag5_notebook(root: Path, commit: str | None, deadline_secs: int, models: str):
    """#320: bag5（GPU T4）と bag5_timing（Kaggle CPU、GLACIER を除く時間測定）のノート。"""
    files = bag5_files()
    if commit is None:
        commit = code_commit(root)
        if not commit.endswith("+dirty") and commit != "unknown":
            d = subprocess.run(["git", "status", "--porcelain", "--", BAG5_FILE], cwd=root, capture_output=True,
                               text=True).stdout.strip()
            commit += "+dirty" if d else ""
    assert '"' not in commit and "\\" not in commit
    assert int(deadline_secs) >= 1
    blob, manifest = MK.pack(files, root)
    setup = MK.SETUP.replace("__MANIFEST__", json.dumps(manifest, indent=0)).replace("__BLOB__", blob)
    marker = "os.environ[\"NUMBA_CACHE_DIR\"]"
    assert setup.count(marker) == 1
    setup = setup.replace(marker, SETUP_EXTRA.strip("\n") + "\n" + SETUP_BAG5.strip("\n") + "\n" + marker)
    timing = models == "bag5_timing"
    extra = json.dumps(["--limit", str(TIMING_LIMIT), "--skip-glacier"] if timing else [])
    run = (RUN_BAG5.replace("__COMMIT__", commit).replace("__MODELS__", models)
           .replace("__DEADLINE__", str(int(deadline_secs))).replace("__GRACE__", str(GRACE_SECS))
           .replace("__DEVICE__", "cpu" if timing else "cuda").replace("__EXTRA__", extra))
    if timing:
        md = ("# casmi26 version A bag5 timing (#320)\n版 A の 5 組のバギング（bag5）の、GLACIER の予測を除く段（候補・PubChem 層・"
              "特徴・N1・ランカー・まとめ）の時間を Kaggle CPU で、見える test の先頭 40 分子で測る。提出しない。GLACIER の"
              "15 列は has_gl = 0・他は NaN で形だけ通し、GLACIER の予測の行の和集合の本数だけを数える（外挿は #320 の式）。")
    else:
        md = ("# casmi26 version A bag5 (#320)\n版 A（81 列）を FPNet・天然物のモデルの組 k = 0〜4 ごとに 1 本の流れで作り、"
              "5 本の上位 25 を順位の平均（無い候補は 26 位、同点は fold 0 の順位、次に鍵）でまとめる。最初に fallback の"
              " submission.csv、流れ 0 の後に fold0 の流れ、5 本の後にまとめたものに置き換える。開始から 16,200 s で止める。")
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
                    deadline_secs=int(deadline_secs), models=models)


def run_params(nb: dict) -> dict:
    import re
    src = "".join(nb["cells"][-1]["source"])
    p = dict(commit=re.search(r'CODE_COMMIT = "([^"]*)"', src).group(1),
             deadline_secs=int(re.search(r"DEADLINE = T0 \+ (\d+)", src).group(1)))
    m = re.search(r'^MODELS = "([^"]*)"', src, re.M)
    if m:
        p["models"] = m.group(1)
    return p


def kernel_metadata(models: str = "fold0") -> dict:
    assert models in MODELS, models
    if models != "fold0":
        kid, title = BAG5_KERNEL[models]
        m = dict(id=kid, title=title, code_file="notebook.ipynb", language="python", kernel_type="notebook",
                 is_private=True, enable_gpu=models == "bag5", enable_tpu=False, enable_internet=False, keywords=[],
                 dataset_sources=SOURCES + [NP5_DS], kernel_sources=[], competition_sources=[MK.COMPETITION],
                 model_sources=[], docker_image=MK.DOCKER_IMAGE)
        if models == "bag5":
            m["machine_shape"] = MACHINE_SHAPE
        return m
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


def build_np5_inputs(inputs_dir: Path, root: Path = ROOT) -> dict:
    """#320: 天然物らしさのモデル fold 0〜4（np_model_fold{k}.txt）と MANIFEST_bag5_np.json の dataset のディレクトリ。"""
    B5 = sys.modules.get("version_a_bag5") or _load("version_a_bag5")
    if inputs_dir.exists():
        shutil.rmtree(inputs_dir)
    inputs_dir.mkdir(parents=True)
    files = {}
    for k in range(B5.N_FLOWS):
        dst = inputs_dir / B5.NP_NAME.format(k=k)
        shutil.copy(root / NP5_SRC.format(k=k), dst)
        files[dst.name] = MK.sha256_file(dst)
        assert files[dst.name] == B5.NP_SHA[k], f"天然物のモデル fold {k} の sha256 が違う"
    sizes = {f: (inputs_dir / f).stat().st_size for f in files}
    man = dict(issue=320, files=files, sizes=sizes, source=NP5_SRC, note="#241 の fold k のモデル（k = 0〜4）")
    (inputs_dir / NP5_MANIFEST).write_text(json.dumps(man, indent=1, ensure_ascii=False))
    (inputs_dir / "dataset-metadata.json").write_text(json.dumps(
        dict(title="casmi26-bag5-np-models", id=NP5_DS, licenses=[dict(name="MIT")]), indent=2))
    total = sum(p.stat().st_size for p in inputs_dir.iterdir())
    assert total <= MAX_INPUT_BYTES, f"入力データセットが 20 MB を超える: {total}"
    listing = dict(sizes)
    listing[NP5_MANIFEST] = (inputs_dir / NP5_MANIFEST).stat().st_size
    return dict(dir=str(inputs_dir), files=files, total_bytes=total, expected_listing=listing)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", choices=MODELS, default="fold0")
    ap.add_argument("--out-dir", type=Path, default=None, help="既定 kernels/version_a（bag5: _bag5、bag5_timing: _bag5_timing）")
    ap.add_argument("--np-inputs-dir", type=Path, default=None, help="#320: 天然物のモデル fold 0〜4 の dataset の dir も作る")
    ap.add_argument("--inputs-dir", type=Path, default=None)
    ap.add_argument("--ranker-dir", type=Path, default=ROOT / "outputs/local_eval/ranker/submit_version_a_308")
    ap.add_argument("--deadline-secs", type=int, default=DEADLINE_SECS)
    a = ap.parse_args(argv)
    if a.out_dir is None:
        a.out_dir = ROOT / ("kernels/version_a" if a.models == "fold0" else f"kernels/version_a_{a.models}")
    nb, info = build_notebook(deadline_secs=a.deadline_secs, models=a.models)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "notebook.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    (a.out_dir / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(a.models), indent=2))
    rep = dict(kernel=str(a.out_dir), **{k: v for k, v in info.items() if k != "manifest"})
    if a.inputs_dir:
        rep["inputs"] = build_inputs(a.inputs_dir, a.ranker_dir)
    if a.np_inputs_dir:
        rep["np_inputs"] = build_np5_inputs(a.np_inputs_dir)
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
