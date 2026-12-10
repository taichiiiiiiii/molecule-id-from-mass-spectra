"""#317 A′ の学習カーネルの生成器（scripts/train/make_fpnet06_aprime_kernel.py）のテスト。"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import make_fpnet06_aprime_kernel as ap  # noqa: E402

# PR #318 の commit 99734ee の make_fpnet06_speed_kernel.py から写した、speed の版の 06 の起動と metadata（固定）
SPEED_CMD_TAIL = ["--steps", "500", "--out", "/tmp/discard/fpnet_speed.pt"]
SPEED_META = {"id": "taichiiiii/casmi26-fpnet06-speed", "title": "casmi26 fpnet06 speed", "code_file": "notebook.ipynb",
              "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
              "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
              "dataset_sources": ["ahmedberatozer/casmi26-training-code", "ahmedberatozer/casmi26-spec-cache",
                                  "ahmedberatozer/casmi26-v2-pool"],
              "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
SPEED_SPEC_FILES = ("spec_off.npy", "spec_mz.npy", "spec_it.npy", "spec_meta.parquet", "split.parquet")
SPEED_POOL_FILES = ("train_structs.parquet", "pool_meta.parquet", "pool_fp.npy", "fp_bits.npy")


def _src():
    nb, _ = ap.build()
    return "".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")


def _pairs(args):
    assert len(args) % 2 == 0
    return dict(zip(args[0::2], args[1::2]))


def test_compiles_and_push_size():
    compile(_src(), "<aprime>", "exec")
    nb_b, _ = ap.render()
    assert ap.push_size(nb_b) < 1_000_000


def test_args_differ_from_speed_only_in_prereg_points():
    a, s = _pairs(ap.TRAIN_ARGS), _pairs(SPEED_CMD_TAIL)
    assert a == {"--steps": "40000", "--out": "/kaggle/working/out/fpnet_aprime.pt",
                 "--holdout": "np,nplib,syn,plusk,twin"}
    changed = {k for k in set(a) | set(s) if a.get(k) != s.get(k)}
    assert changed == {"--steps", "--out", "--holdout"}
    src = _src()
    # 06 に渡す引数は TRAIN_ARGS だけ（ほかのハイパラを渡していない）
    assert "cmd = [sys.executable, 'scripts/06_train_fpnet.py'] + TRAIN_ARGS" in src
    for hp in ("--bs", "--lr", "--d'", "--layers", "--heads", "--K", "--lam", "--mu", "--warm", "--seed",
               "--val_every", "--ema", "--merge_p", "--resume"):
        assert hp not in src, hp
    assert ap.SPEC_FILES == SPEED_SPEC_FILES and ap.POOL_FILES == SPEED_POOL_FILES
    assert "rdkit==2026.03.3" in src and "/tmp/discard" not in src


def test_metadata_same_as_speed_except_slug():
    _, meta = ap.build()
    assert {k: v for k, v in meta.items() if k not in ("id", "title")} == \
        {k: v for k, v in SPEED_META.items() if k not in ("id", "title")}
    assert meta["id"] == "taichiiiii/casmi26-fpnet06-aprime" and meta["is_private"] is True and meta["enable_gpu"] is True


def test_committed_kernel_matches_generator():
    nb_b, meta_b = ap.render()
    assert (ap.KDIR / "notebook.ipynb").read_bytes() == nb_b
    assert (ap.KDIR / "kernel-metadata.json").read_bytes() == meta_b
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train/make_fpnet06_aprime_kernel.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


FAKE_06 = r'''
import argparse, time
ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int); ap.add_argument('--out'); ap.add_argument('--holdout')
a = ap.parse_args()
print('params 30.1M', flush=True)
print('val sets: np 10 nplib 20 syn 30', flush=True)
for s in (0, 200, 400):
    print(f"step {s} bce 0.1000 ctr 1.0000 top1 0.500 el 0.100 lr 3.00e-04 {s // 2 + 5}s 99 spec/s", flush=True)
print('  VAL step 2000: np 0.4000 np-merged 0.4100 nplib 0.5000 syn 0.6000 <- best', flush=True)
open(a.out, 'wb').write(b'best'); open(a.out.replace('.pt', '_last.pt'), 'wb').write(b'last')
print('  VAL step 4000: np 0.3900 np-merged 0.4000 nplib 0.5000 syn 0.6000', flush=True)
print('HOLDOUT', a.holdout, 'STEPS', a.steps, flush=True)
print('done; best 0.405', flush=True)
'''


def test_runner_end_to_end_with_fake_06(tmp_path):
    inp = tmp_path / "input"; work = tmp_path / "working"; r = tmp_path / "R"
    tc = inp / "tc"; (tc / "scripts").mkdir(parents=True); (tc / "casmi").mkdir()
    (tc / "scripts" / "06_train_fpnet.py").write_text(FAKE_06)
    (inp / "spec").mkdir(); (inp / "pool").mkdir()
    for n in ap.SPEC_FILES:
        (inp / "spec" / n).write_bytes(b"")
    for n in ap.POOL_FILES:
        (inp / "pool" / n).write_bytes(b"")
    src = _src()
    src = src.replace("/kaggle/working", str(work)).replace("Path('/kaggle/input')", f"Path({str(inp)!r})")
    src = src.replace("Path('/tmp/R')", f"Path({str(r)!r})").replace("pip install -q rdkit==2026.03.3", "pip --version")
    assert str(work) in src and str(r) in src
    cell = tmp_path / "cell.py"; cell.write_text(src)
    p = subprocess.run([sys.executable, str(cell)], capture_output=True, text=True, timeout=300)
    assert "FPNET06_APRIME" in p.stdout, p.stdout + p.stderr
    rep = json.loads((work / "out" / "aprime_report.json").read_text())
    assert rep["status"] == "ok" and rep["rc"] == 0 and rep["killed_by_timeout"] is False
    assert [c["step"] for c in rep["curve"]] == [0, 200, 400]
    assert rep["step_times"] == [[0, 5.0], [200, 105.0], [400, 205.0]] and rep["it_per_s"] == 2.0
    assert [v["step"] for v in rep["val"]] == [2000, 4000] and rep["best_val"]["np"] == 0.4
    import hashlib
    assert rep["weights"]["fpnet_aprime.pt"]["sha256"] == hashlib.sha256(b"best").hexdigest()
    assert rep["weights"]["fpnet_aprime_last.pt"]["bytes"] == 4
    assert rep["cmd"][2:] == ap.TRAIN_ARGS[:3] + [str(work) + "/out/fpnet_aprime.pt"] + ap.TRAIN_ARGS[4:]
    assert "HOLDOUT np,nplib,syn,plusk,twin STEPS 40000" in (work / "out" / "fpnet06_aprime.log").read_text()
    assert "APRIME_VAL" in p.stdout and "APRIME_STEP" in p.stdout
