#!/usr/bin/env python3
"""TC scripts/06_train_fpnet.py を Kaggle T4 で 500 step だけ回し、it/s を測るカーネルを作る（Issue #317、案 Y の見積もり）。

    python scripts/train/make_fpnet06_speed_kernel.py

出力: kernels/casmi26-fpnet06-speed/{notebook.ipynb, kernel-metadata.json}

- 06 は作者の既定のまま（bf16 autocast、bs 256、d 512 / 8 層）。変えるのは --steps 500 と --out だけ
  （--holdout は A′ と同じ既定）。val は最後の step で 1 回走るので、it/s は 06 の "step N ... Ts" 行から測る
- 重みは /tmp に書いて最後に消す。/kaggle/working には残さない（使う重みではない）
- 結果: /kaggle/working/out/speed_report.json（it/s、step ごとの時刻、GPU、版）
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KDIR = ROOT / "kernels" / "casmi26-fpnet06-speed"
SLUG = "taichiiiii/casmi26-fpnet06-speed"
DATASETS = ["ahmedberatozer/casmi26-training-code", "ahmedberatozer/casmi26-spec-cache",
            "ahmedberatozer/casmi26-v2-pool"]
STEPS = 500
SPEC_FILES = ("spec_off.npy", "spec_mz.npy", "spec_it.npy", "spec_meta.parquet", "split.parquet")
POOL_FILES = ("train_structs.parquet", "pool_meta.parquet", "pool_fp.npy", "fp_bits.npy")

RUNNER = r'''
import os, sys, re, time, json, shutil, subprocess, shlex
from pathlib import Path
T0 = time.time()
OUT = Path('/kaggle/working/out'); OUT.mkdir(parents=True, exist_ok=True)
R = Path('/tmp/R')
REP = dict(issue=317, slug=SLUG, steps=STEPS, status='started')
def save():
    REP['elapsed_s'] = round(time.time() - T0, 1)
    (OUT / 'speed_report.json').write_text(json.dumps(REP, indent=1, default=str))
def sh(c, t=300):
    try:
        p = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (p.stdout + p.stderr).strip()
    except Exception as e:
        return f'ERR {e!r}'
def parse_steps(text):
    return [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r'^step (\d+) .* (\d+)s \d+ spec/s', text, re.M)]
def rate(pts):
    if len(pts) < 2:
        return None
    (s0, t0), (s1, t1) = pts[1], pts[-1]   # 最初の行（step 0、コンパイル・初回の転送を含む）は外す
    return (s1 - s0) / (t1 - t0) if t1 > t0 else None
try:
    REP['nvidia_smi'] = sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
    REP['pip'] = sh(f'{shlex.quote(sys.executable)} -m pip install -q rdkit==2026.03.3')[-500:]
    REP['torch'] = sh(f'{shlex.quote(sys.executable)} -c "import torch;print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"')
    inp = Path('/kaggle/input')
    def one(pat):
        h = list(inp.rglob(pat)); assert len(h) == 1, (pat, [str(x) for x in h]); return h[0]
    TC = one('06_train_fpnet.py').parent.parent
    SPEC = one('spec_off.npy').parent; POOL = one('pool_fp.npy').parent
    if R.exists():
        shutil.rmtree(R)
    shutil.copytree(TC / 'casmi', R / 'src/casmi'); shutil.copytree(TC / 'scripts', R / 'scripts')
    (R / 'work').mkdir(parents=True)
    for n in SPEC_FILES:
        os.symlink(SPEC / n, R / 'work' / n)
    for n in POOL_FILES:
        os.symlink(POOL / n, R / 'work' / n)
    Path('/tmp/discard').mkdir(exist_ok=True)
    cmd = [sys.executable, 'scripts/06_train_fpnet.py', '--steps', str(STEPS), '--out', '/tmp/discard/fpnet_speed.pt']
    REP['cmd'] = cmd
    env = dict(os.environ, PYTHONPATH=str(R / 'src'), PYTHONIOENCODING='utf-8')
    t1 = time.time()
    p = subprocess.run(cmd, cwd=str(R), env=env, capture_output=True, text=True, timeout=60 * 60)
    txt = p.stdout + p.stderr
    (OUT / 'fpnet06_speed.log').write_text(txt)
    pts = parse_steps(txt)
    REP.update(rc=p.returncode, wall_s=round(time.time() - t1, 1), step_times=pts, it_per_s=rate(pts),
               val_lines=[l for l in txt.splitlines() if 'VAL' in l or 'val sets' in l or 'params' in l], tail=txt[-3000:])
    if REP['it_per_s']:
        REP['est_h_40000_steps'] = round(40000 / REP['it_per_s'] / 3600, 2)
    REP['status'] = 'ok' if p.returncode == 0 and REP['it_per_s'] else 'error'
except Exception:
    import traceback
    REP['status'] = 'error'; REP['error'] = traceback.format_exc()[-3000:]
finally:
    shutil.rmtree('/tmp/discard', ignore_errors=True)   # 重みは残さない
    save()
    print('FPNET06_SPEED', json.dumps({k: REP.get(k) for k in ('status', 'it_per_s', 'est_h_40000_steps', 'rc', 'wall_s')}), flush=True)
'''


def build():
    consts = "\n".join([f"SLUG = {SLUG!r}", f"STEPS = {STEPS!r}", f"SPEC_FILES = {SPEC_FILES!r}",
                        f"POOL_FILES = {POOL_FILES!r}"])
    md = ("# casmi26 FPNet 06 speed（Issue #317）\n\nTC `scripts/06_train_fpnet.py` を作者の既定（bf16 autocast）で "
          f"{STEPS} step だけ回して T4 の it/s を測る。重みは保存しない。生成: `scripts/train/make_fpnet06_speed_kernel.py`。")
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}, code(consts + "\n" + RUNNER.lstrip("\n"))],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    meta = {"id": SLUG, "title": "casmi26 fpnet06 speed", "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "keywords": ["gpu"], "dataset_sources": DATASETS, "kernel_sources": [],
            "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    return nb, meta


def main():
    nb, meta = build()
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile(c["source"], "<cell>", "exec")
    KDIR.mkdir(parents=True, exist_ok=True)
    (KDIR / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", KDIR, file=sys.stderr)


if __name__ == "__main__":
    main()
