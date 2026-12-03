#!/usr/bin/env python3
"""A′: TC scripts/06_train_fpnet.py を作者の既定のまま 40,000 step 学習するカーネルを作る（Issue #317 版 1a、#177）。

    python scripts/train/make_fpnet06_aprime_kernel.py          # kernels/casmi26-fpnet06-aprime/ を書く
    python scripts/train/make_fpnet06_aprime_kernel.py --check  # 書かずに、commit 済みの notebook と一致するか見る

出力: kernels/casmi26-fpnet06-aprime/{notebook.ipynb, kernel-metadata.json}

写した元: PR #318 のブランチ feat/317-ownfp-lgbm-wiring の commit 99734ee の
`scripts/train/make_fpnet06_speed_kernel.py`（DATASETS・SPEC_FILES・POOL_FILES、RUNNER の準備〈pip・copytree・symlink〉、
parse_steps / rate、build() の notebook と kernel-metadata の形）。speed の生成器は #318 にしか無いので、このファイルは
それを import せずに写している。

speed の版から変えたのは事前登録（#317 issuecomment-7245428541）の 4 点だけ:
  1. --steps 40000（TC 06 の既定）
  2. --out /kaggle/working/out/fpnet_aprime.pt（重みを残す。06 は np の検証で最良の EMA をここに、
     最後の model・EMA・opt を fpnet_aprime_last.pt に保存する）
  3. --holdout np,nplib,syn,plusk,twin（TC 06 の既定を引数で明示する）
  4. report（/kaggle/working/out/aprime_report.json）に学習曲線（"step N …" の行）・VAL の行・重みの sha256 を書く
ほかの引数（bs 256、lr 3e-4、d 512 / 8 層、heads 8、K 63、warm 2000、seed 7、val_every 2000、EMA 0.999、bf16 autocast、
wd 0.05）は 06 の既定のまま渡さない。

上の 4 点に付いて必要になった RUNNER 側の変更（学習の引数ではない）:
  - 子プロセスの timeout を 60 分 → 11.5 h（Kaggle の 12 h の制限の内側。超えたら kill して report を書く）
  - 06 の出力を行ごとに `out/fpnet06_aprime.log` に書き、step・VAL の行をカーネルの stdout にも出す
    （`kaggle kernels logs -f` で途中が見える）。各行に RUNNER 側の時刻（子プロセスの起動からの秒）を付けて report に残す
  - VAL の行ごとに report を書き直す（セッションが途中で切れても、そこまでの曲線が残る）
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KDIR = ROOT / "kernels" / "casmi26-fpnet06-aprime"
SLUG = "taichiiiii/casmi26-fpnet06-aprime"
TITLE = "casmi26 fpnet06 aprime"
DATASETS = ["ahmedberatozer/casmi26-training-code", "ahmedberatozer/casmi26-spec-cache",
            "ahmedberatozer/casmi26-v2-pool"]
STEPS = 40000
OUT_PT = "/kaggle/working/out/fpnet_aprime.pt"
HOLDOUT = "np,nplib,syn,plusk,twin"
TRAIN_ARGS = ["--steps", str(STEPS), "--out", OUT_PT, "--holdout", HOLDOUT]
TIMEOUT_S = int(11.5 * 3600)
SPEC_FILES = ("spec_off.npy", "spec_mz.npy", "spec_it.npy", "spec_meta.parquet", "split.parquet")
POOL_FILES = ("train_structs.parquet", "pool_meta.parquet", "pool_fp.npy", "fp_bits.npy")

RUNNER = r'''
import os, sys, re, time, json, shutil, subprocess, shlex, hashlib, threading
from pathlib import Path
T0 = time.time()
OUT = Path('/kaggle/working/out'); OUT.mkdir(parents=True, exist_ok=True)
R = Path('/tmp/R')
REP = dict(issue=317, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started')
def save():
    REP['elapsed_s'] = round(time.time() - T0, 1)
    tmp = OUT / 'aprime_report.json.tmp'
    tmp.write_text(json.dumps(REP, indent=1, default=str)); os.replace(tmp, OUT / 'aprime_report.json')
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
STEP_RE = re.compile(r'^step (\d+) bce (\S+) ctr (\S+) top1 (\S+) el (\S+) lr (\S+) (\d+)s (\d+) spec/s')
VAL_RE = re.compile(r'^\s*VAL step (\d+): np (\S+) np-merged (\S+) nplib (\S+) syn (\S+)( <- best)?')
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
try:
    REP['nvidia_smi'] = sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
    REP['pip'] = sh(f'{shlex.quote(sys.executable)} -m pip install -q rdkit==2026.03.3')[-500:]
    REP['torch'] = sh(f'{shlex.quote(sys.executable)} -c "import torch;print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"')
    inp = Path('/kaggle/input')
    def one(pat):
        h = list(inp.rglob(pat)); assert len(h) == 1, (pat, [str(x) for x in h]); return h[0]
    TC = one('06_train_fpnet.py').parent.parent
    SPEC = one('spec_off.npy').parent; POOL = one('pool_fp.npy').parent
    REP['tc_06_sha256'] = sha256_file(TC / 'scripts/06_train_fpnet.py')
    if R.exists():
        shutil.rmtree(R)
    shutil.copytree(TC / 'casmi', R / 'src/casmi'); shutil.copytree(TC / 'scripts', R / 'scripts')
    (R / 'work').mkdir(parents=True)
    for n in SPEC_FILES:
        os.symlink(SPEC / n, R / 'work' / n)
    for n in POOL_FILES:
        os.symlink(POOL / n, R / 'work' / n)
    cmd = [sys.executable, 'scripts/06_train_fpnet.py'] + TRAIN_ARGS
    REP['cmd'] = cmd
    env = dict(os.environ, PYTHONPATH=str(R / 'src'), PYTHONIOENCODING='utf-8')
    REP.update(curve=[], val=[], other_lines=[])
    save()
    t1 = time.time()
    p = subprocess.Popen(cmd, cwd=str(R), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1)
    killed = threading.Event()
    def _kill():
        killed.set(); p.kill()
    timer = threading.Timer(TIMEOUT_S, _kill); timer.daemon = True; timer.start()
    lines = []
    with open(OUT / 'fpnet06_aprime.log', 'w') as lf:
        for line in p.stdout:
            lf.write(line); lf.flush(); lines.append(line)
            tw = round(time.time() - t1, 1)
            m = STEP_RE.match(line); v = VAL_RE.match(line)
            if m:
                REP['curve'].append(dict(step=int(m.group(1)), bce=float(m.group(2)), ctr=float(m.group(3)),
                                         top1=float(m.group(4)), el=float(m.group(5)), lr=float(m.group(6)),
                                         ts=int(m.group(7)), t_wall=tw))
                print('APRIME_STEP', json.dumps(REP['curve'][-1]), flush=True)
            elif v:
                REP['val'].append(dict(step=int(v.group(1)), np=float(v.group(2)), np_merged=float(v.group(3)),
                                       nplib=float(v.group(4)), syn=float(v.group(5)), best=bool(v.group(6)),
                                       t_wall=tw, line=line.rstrip()))
                print('APRIME_VAL', json.dumps(REP['val'][-1]), flush=True)
                save()
            elif len(REP['other_lines']) < 200:
                REP['other_lines'].append(dict(t_wall=tw, line=line.rstrip()[:500]))
    rc = p.wait(); timer.cancel()
    txt = ''.join(lines)
    pts = parse_steps(txt)
    REP.update(rc=rc, killed_by_timeout=killed.is_set(), wall_s=round(time.time() - t1, 1), step_times=pts,
               it_per_s=rate(pts), tail=txt[-3000:])
    REP['weights'] = {}
    for n in (Path(OUT_PT).name, Path(OUT_PT).name.replace('.pt', '_last.pt')):
        f = OUT / n
        REP['weights'][n] = dict(bytes=f.stat().st_size, sha256=sha256_file(f)) if f.exists() else None
    best = [x for x in REP['val'] if x['best']]
    REP['best_val'] = best[-1] if best else None
    REP['status'] = 'ok' if rc == 0 and not killed.is_set() and REP['weights'].get(Path(OUT_PT).name) else 'error'
except Exception:
    import traceback
    REP['status'] = 'error'; REP['error'] = traceback.format_exc()[-3000:]
finally:
    save()
    print('FPNET06_APRIME', json.dumps({k: REP.get(k) for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', 'weights')}), flush=True)
'''


def build():
    consts = "\n".join([f"SLUG = {SLUG!r}", f"STEPS = {STEPS!r}", f"OUT_PT = {OUT_PT!r}",
                        f"TRAIN_ARGS = {TRAIN_ARGS!r}", f"TIMEOUT_S = {TIMEOUT_S!r}",
                        f"SPEC_FILES = {SPEC_FILES!r}", f"POOL_FILES = {POOL_FILES!r}"])
    md = ("# casmi26 FPNet 06 A′（Issue #317 版 1a）\n\nTC `scripts/06_train_fpnet.py` を作者の既定（bf16 autocast、"
          f"{STEPS} step、holdout `{HOLDOUT}`）で学習し、np の検証で最良の EMA 重みを `{OUT_PT}` に残す。"
          "生成: `scripts/train/make_fpnet06_aprime_kernel.py`。結果は `/kaggle/working/out/aprime_report.json`。")
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}, code(consts + "\n" + RUNNER.lstrip("\n"))],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    meta = {"id": SLUG, "title": TITLE, "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "keywords": ["gpu"], "dataset_sources": DATASETS, "kernel_sources": [],
            "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    return nb, meta


def render():
    """書き出すバイト列（notebook, kernel-metadata）を返す。"""
    nb, meta = build()
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile(c["source"], "<cell>", "exec")
    return (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode(), (json.dumps(meta, indent=2) + "\n").encode()


def push_size(nb_bytes):
    """kernels push が送る大きさの見積もり（outputs は空、source を連結、json.dumps の既定）。1 MB 未満が必要。"""
    nb = json.loads(nb_bytes)
    for c in nb["cells"]:
        if isinstance(c.get("source"), list):
            c["source"] = "".join(c["source"])
        c.pop("outputs", None)
    return len(json.dumps(nb).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    nb_b, meta_b = render()
    assert push_size(nb_b) < 1_000_000, push_size(nb_b)
    if a.check:
        same = (KDIR / "notebook.ipynb").read_bytes() == nb_b and (KDIR / "kernel-metadata.json").read_bytes() == meta_b
        print("match" if same else "DIFFERS", file=sys.stderr)
        sys.exit(0 if same else 1)
    KDIR.mkdir(parents=True, exist_ok=True)
    (KDIR / "notebook.ipynb").write_bytes(nb_b)
    (KDIR / "kernel-metadata.json").write_bytes(meta_b)
    print("wrote", KDIR, "push_size", push_size(nb_b), file=sys.stderr)


if __name__ == "__main__":
    main()
