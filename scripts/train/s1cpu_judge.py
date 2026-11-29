#!/usr/bin/env python3
"""#317 段 1 の CPU 測定の判定（事前登録のとおり。s1cpu_speed の式をそのまま使う）。

    python scripts/train/s1cpu_judge.py --cpu-out <casmi26-v4b-s1cpu-speed の out/> \\
        --trial1-out <試走 1 の out/> --json <結果の json>
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1cpu_speed as sc  # noqa: E402


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def judge(cpu_out, trial1_out):
    import pandas as pd
    cpu_out, trial1_out = Path(cpu_out), Path(trial1_out)
    rep = json.loads((cpu_out / "trial_report.json").read_text())
    res = dict(cpu_report_sha256=_sha(cpu_out / "trial_report.json"), status=rep.get("status"),
               cpu_patch=rep.get("cpu_patch"), cuda_available=rep.get("cuda_available"),
               stage1=dict((k, (rep.get("stage1") or {}).get(k)) for k in ("returncode", "timed_out", "wall_s", "peak")),
               lscpu_model=next((ln.split(":", 1)[1].strip() for ln in ((rep.get("env_kaggle") or {}).get("lscpu") or "").splitlines()
                                 if ln.startswith("Model name")), None),
               versions=rep.get("versions"), mismatch=rep.get("mismatch"))
    npz, mp = cpu_out / "rows_0_p000.npz", cpu_out / "rows_0_p000_meta.parquet"
    meta = pd.read_parquet(mp) if mp.exists() else None
    res["speed"] = sc.speed_estimate(rep, meta)
    t_npz, t_meta = trial1_out / "rows_0_p000.npz", trial1_out / "rows_0_p000_meta.parquet"
    assert _sha(t_npz) == sc.TRIAL1_NPZ_SHA256 and _sha(t_meta) == sc.TRIAL1_META_SHA256, "試走 1 の rows の sha256"
    if npz.exists() and meta is not None:
        res["cpu_rows_sha256"] = dict(npz=_sha(npz), meta=_sha(mp))
        res["agree"] = sc.compare_cpu_t4(sc.load_rows(t_npz, t_meta), sc.load_rows(npz, mp))
    else:
        res["agree"] = dict(ok=False, reason="no_rows")
    res["decision"] = sc.decide(res["speed"], res["agree"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-out", required=True)
    ap.add_argument("--trial1-out", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    r = judge(a.cpu_out, a.trial1_out)
    Path(a.json).write_text(sc_dumps(r) + "\n")
    print(json.dumps(dict(status=r["status"], speed_ok=r["speed"].get("ok"), est_h=r["speed"].get("est_h"),
                          agree_ok=r["agree"].get("ok"), decision=r["decision"]["route"]), ensure_ascii=False))


def sc_dumps(o):
    return json.dumps(o, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


if __name__ == "__main__":
    main()
