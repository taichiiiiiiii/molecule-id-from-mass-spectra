#!/usr/bin/env python3
"""族 jointmol（#399）の全件の起動器: ctx 1 本ごとに jointmol.py を子プロセスで順に回す（L50）。止める線は必須の引数（L48）。

    .venv/bin/python scripts/features/run_jointmol.py --fp-limit-gib 5 --pollers <pollers> [--dry-run]

- 対象: <pollers>/c3stage3/out/run2/variant/ctx/ctx_*.pkl（照会 fold CV の rows、92 本、--mode cv）と
  <pollers>/c3stage3/out/run2/v3/variant/ctx/ctx_s10[01]_c000.pkl（v3_c1・v3_c2、--mode v3）。出力は各腕の feats/jointmol/
  （段 3 の他の族と同じ場所。--out-root で変えられる）。出力の npz と json がそろった ctx は飛ばす（再開できる）
- 子 1 本ずつ: /usr/bin/time -l の下で起動し、2 秒ごとに子の木の python の ri_lifetime_max_phys_footprint と memory_pressure の
  空き % を読む。footprint ＞ --fp-limit-gib、または空き ＜ --min-free-pct（既定 15）なら木に TERM → 10 s 後 KILL、exit 6
  （再起動しない）。子の rc ≠ 0 なら exit 5 で止まり、残りを回さない
- 起動の前の関門: memory_pressure の空き ≥ --start-free-pct（既定 20）、swap free ≥ 512 MiB。満たなければ起動せず exit 3
- 記録: <out-root 既定 pollers/jointmol>/launch/summary.json に子ごとの rc・秒・peak footprint
- この起動器は値（MRR・正解）を見ない。段 3 の CV・v3 の判定は別の段（#400 §3.3）
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLONE = HERE.parents[1]
PY = str(CLONE / ".venv/bin/python")
FP_MIN_GIB, FP_MAX_GIB = 3.0, 10.5


def fp_peak(pid):
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    buf = (ctypes.c_uint64 * 64)()
    return int(buf[2 + 28]) if lib.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(4), ctypes.byref(buf)) == 0 else None


def tree(pid):
    ps = subprocess.run(["ps", "-Ao", "pid=,ppid="], capture_output=True, text=True).stdout.split()
    kids = {}
    for a, b in zip(ps[0::2], ps[1::2]):
        kids.setdefault(int(b), []).append(int(a))
    out, st = [], [pid]
    while st:
        x = st.pop()
        for k in kids.get(x, []):
            out.append(k)
            st.append(k)
    return out


def free_pct():
    t = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage:\s*(\d+)%", t)
    return int(m.group(1)) if m else None


def swap_free_mib():
    t = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"free = ([\d.]+)M", t)
    return float(m.group(1)) if m else None


def jobs(pollers: str, out_root: str | None):
    r2 = f"{pollers}/c3stage3/out/run2"
    out = []
    for f in sorted(glob.glob(f"{r2}/variant/ctx/ctx_*.pkl")):
        od = f"{out_root}/variant/feats/jointmol" if out_root else f"{r2}/variant/feats/jointmol"
        out.append(("cv", f, f"{r2}/variant/rows/rows_?_meta.parquet", od))
    for f in sorted(glob.glob(f"{r2}/v3/variant/ctx/ctx_s10[01]_c000.pkl")):
        od = f"{out_root}/v3/variant/feats/jointmol" if out_root else f"{r2}/v3/variant/feats/jointmol"
        out.append(("v3", f, f"{r2}/v3/variant/rows/rows_1*_meta.parquet", od))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp-limit-gib", type=float, required=True)
    ap.add_argument("--pollers", default="/Users/taichi/.hermes/profiles/massspec/workspace/casmi_daily/pollers")
    ap.add_argument("--out-root", default=None, help="既定は run2 の各腕の feats/jointmol")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--min-free-pct", type=int, default=15)
    ap.add_argument("--start-free-pct", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="先頭の N 本だけ（試し）")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not (FP_MIN_GIB <= a.fp_limit_gib <= FP_MAX_GIB):
        print(f"NO-LAUNCH: --fp-limit-gib {a.fp_limit_gib} は {FP_MIN_GIB}〜{FP_MAX_GIB} の外", flush=True)
        return 3
    limit_b = int(a.fp_limit_gib * (1 << 30))
    log_dir = Path(a.log_dir or f"{a.pollers}/jointmol/launch")
    log_dir.mkdir(parents=True, exist_ok=True)
    J = jobs(a.pollers, a.out_root)
    if a.limit:
        J = J[:a.limit]
    work = f"{a.pollers}/s1local/a/work"
    cmds = [(m, f, od, [PY, str(HERE / "jointmol.py"), "--mode", m, "--ctx", f, "--meta-glob", mg, "--work", work,
                        "--out", od]) for m, f, mg, od in J]
    print(f"{len(cmds)} 件（cv {sum(c[0] == 'cv' for c in cmds)}、v3 {sum(c[0] == 'v3' for c in cmds)}）、線 {limit_b} B", flush=True)
    if a.dry_run:
        for c in cmds[:3]:
            print(" ".join(c[3]))
        return 0
    fpct, swf = free_pct(), swap_free_mib()
    if fpct is None or fpct < a.start_free_pct or swf is None or swf < 512:
        print(f"NO-LAUNCH: memory_pressure の空き {fpct}%（≥ {a.start_free_pct}）、swap free {swf} MiB（≥ 512）", flush=True)
        return 3
    env = dict(os.environ, NUMBA_NUM_THREADS="4", OMP_NUM_THREADS="4", VECLIB_MAXIMUM_THREADS="4", PYTHONHASHSEED="0",
               NUMBA_CACHE_DIR=f"{a.pollers}/jointmol/numba_cache")
    summ = dict(fp_limit_bytes=limit_b, started=time.strftime("%F %T"), children=[])
    sp = log_dir / "summary.json"
    rc_all = 0
    for m, f, od, c in cmds:
        bn = Path(f).stem
        if Path(f"{od}/{bn}.npz").is_file() and Path(f"{od}/{bn}.json").is_file():
            summ["children"].append(dict(ctx=f, skipped=True))
            continue
        lg = log_dir / f"{m}_{bn}.log"
        t0 = time.time()
        with open(lg, "w") as fh:
            p = subprocess.Popen(["/usr/bin/time", "-l"] + c, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=True)
        peak, why = 0, None
        while p.poll() is None:
            for k in [p.pid] + tree(p.pid):
                v = fp_peak(k)
                peak = max(peak, v or 0)
            fp_ = free_pct()
            if peak > limit_b:
                why = f"footprint {peak} > {limit_b}"
            elif fp_ is not None and fp_ < a.min_free_pct:
                why = f"memory_pressure の空き {fp_}% < {a.min_free_pct}%"
            if why:
                os.killpg(p.pid, signal.SIGTERM)
                time.sleep(10)
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
                break
            time.sleep(2)
        rc = p.wait()
        summ["children"].append(dict(ctx=f, mode=m, rc=rc, secs=round(time.time() - t0, 1), peak_footprint=peak, stop=why))
        sp.write_text(json.dumps(summ, ensure_ascii=False, indent=1))
        print(f"{bn}: rc {rc} {time.time() - t0:.1f}s peak {peak}" + (f" STOP {why}" if why else ""), flush=True)
        if why:
            rc_all = 6
            break
        if rc != 0:
            rc_all = 5
            break
    summ["finished"] = time.strftime("%F %T")
    summ["rc"] = rc_all
    sp.write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
