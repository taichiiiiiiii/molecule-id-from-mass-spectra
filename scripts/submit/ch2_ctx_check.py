#!/usr/bin/env python3
"""#387 (c) のテスト (i)(ii) の手元の点検（run2 の変種の ctx を使う。CI には ctx が無いので tests からは skip になる）。

  PYTHONHASHSEED=0 PYTHONPATH=<rdkit 2026.03.3> .venv/bin/python scripts/submit/ch2_ctx_check.py \
      --s1a <pollers/s1local/a> --run2 <pollers/c3stage3/out/run2> [--ctx-name ctx_s0_c000.pkl] [--out report.json]

(i)  CH2 の部分: 変種の rec ごとに、保存した analogs（an_sid・an_sim）と既存の生成の key（rec['key_gen'] の先頭
     n_old 件。n_old = rec['n_gen'] − 変種の build_report の added）を ch2_submit.gen_ch2 に与え、足す候補
     （key・smiles・fp のバイト・parent・combo・raw・順。加えて formula・mass・n_heavy・sim・tan・steps）が rec の末尾の
     CH2 の候補とバイト一致することを確かめる。drop_pid は CV の模擬と同じ（c3 だけ正解の pid）。
(ii) 包みの部分: 偽の generate_rec（rec の既存の生成をそのまま返し、_last_gen にも同じ list を入れる）を
     ch2_submit.install_ch2 で包み、戻り値と E._last_gen が「既存 ＋ CH2」の同じ並び（同じ list）で、元の list が
     変わっていないことを確かめる（exclude_keys は engine.run と同じ窓の key）。
対照の腕の ctx（run2/control/ctx/<同名>）があれば、rec['key_gen'][:n_old] が対照の rec の key_gen と同じことも確かめる。
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1a", required=True)
    ap.add_argument("--run2", required=True)
    ap.add_argument("--ctx-name", default="ctx_s0_c000.pkl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run2 = Path(a.run2).resolve()
    s1a = Path(a.s1a).resolve()
    sys.path.insert(0, str(HERE))
    import ch2_edit
    import ch2_submit as W
    assert hashlib.sha256((HERE / "ch2_edit.py").read_bytes()).hexdigest() == W.CH2_EDIT_SHA256
    os.chdir(s1a)
    sys.path.insert(0, str(s1a / "work" / "analysis" / "v1fe" / "code"))
    import numpy as np
    import pandas as pd
    import rdkit
    import casmi
    assert os.path.abspath(casmi.__file__).startswith(str(s1a)), casmi.__file__
    from casmi import chem, frag as fragmod
    from casmi.engine import EngineCfg
    from casmi.library import Library
    from casmi.pool import Pool
    t0 = time.time()
    L = Library("work"); P = Pool("work", load_frag=False)
    tfp = np.load("work/train_fp_sel.npy", mmap_mode="r")
    skey = pd.read_parquet("work/train_structs.parquet", columns=["sid", "key"]).key.values
    cfg = EngineCfg(generate=True)
    assert (cfg.gen_max_per_parent, cfg.gen_max_total) == (W.CAP_PARENT, W.CAP_TOTAL)
    shard = int(a.ctx_name.split("_")[1][1:])
    meta = pd.read_parquet(run2 / "variant" / "rows" / f"rows_{shard}_meta.parquet")
    mi = {(int(r.shard), int(r.gid)): r for r in meta.itertuples(index=False)}
    rep = json.load(open(run2 / "variant" / "build_report.json"))
    added = {(int(x["shard"]), int(x["gid"])): int(x["added"]) for x in rep["per_query"]}
    ctx_p = run2 / "variant" / "ctx" / a.ctx_name
    recs = pickle.load(open(ctx_p, "rb"))
    ctl_p = run2 / "control" / "ctx" / a.ctx_name
    ctl = {(int(r["shard"]), int(r["gid"])): r for r in pickle.load(open(ctl_p, "rb"))} if ctl_p.exists() else None
    if a.limit:
        recs = recs[:a.limit]
    print("loaded", len(recs), "records", f"{time.time() - t0:.0f}s", "rdkit", rdkit.__version__, flush=True)
    nb = P.nbits
    res = dict(ctx=str(ctx_p), ctx_sha256=None, n_records=len(recs), rdkit=rdkit.__version__,
               ch2_edit_sha256=W.CH2_EDIT_SHA256,
               ch2_submit_sha256=hashlib.sha256((HERE / "ch2_submit.py").read_bytes()).hexdigest(),
               i_match=0, i_fail=[], ii_match=0, ii_fail=[], control_prefix_match=None,
               records_with_ch2=0, ch2_candidates=0, by_regime={})
    ctl_ok = 0
    t1 = time.time()
    for rec in recs:
        gk = (int(rec["shard"]), int(rec["gid"]))
        m = mi[gk]
        reg = str(m.regime)
        drop = int(P.key2pid[skey[int(m.sid)]]) if reg == "c3" else -1
        n_tot = int(rec["n_gen"]); n_add = added[gk]; n_old = n_tot - n_add
        assert n_old >= 0 and len(rec["key_gen"]) == n_tot
        if ctl is not None:
            ctl_ok += int(list(ctl[gk]["key_gen"]) == list(rec["key_gen"][:n_old]))
        target = float(m.target)
        rv = dict(an_sid=rec["an_sid"], an_sim=rec["an_sim"], key_gen=list(rec["key_gen"][:n_old]))
        new, info = W.gen_ch2(rv, target, drop, P, cfg, ch2_edit, L, tfp, chem, fragmod)
        # (i) 足す候補と rec の末尾のバイト一致
        tail = slice(n_old, n_tot)
        got = dict(
            key=[x["key"] for x in new], smiles=[x["smiles"] for x in new],
            fp=np.packbits(np.asarray([x["fp"] for x in new], np.float32).reshape(len(new), nb).astype(np.uint8),
                           axis=1).tobytes(),
            fp_float=np.asarray([x["fp"] for x in new], np.float32).reshape(len(new), nb).tobytes(),
            parent=np.asarray([x["parent"] for x in new], np.int64).tobytes(),
            combo=[x["combo"] for x in new], raw=[x["raw"] for x in new],
            formula=[x["formula"] for x in new],
            mass=np.asarray([x["mass"] for x in new], np.float64).tobytes(),
            n_heavy=np.asarray([x["n_heavy"] for x in new], np.int32).tobytes(),
            sim=np.asarray([x["sim"] for x in new], np.float32).tobytes(),
            tan=np.asarray([x["tan"] for x in new], np.float32).tobytes(),
            steps=np.asarray([x["steps"] for x in new], np.float32).tobytes(),
            gen_order=[x["key"] for x in new])
        want = dict(
            key=list(rec["key_gen"][tail]), smiles=list(rec["smiles_gen"][tail]),
            fp=np.ascontiguousarray(rec["fp_gen"][tail]).tobytes(),
            fp_float=np.unpackbits(rec["fp_gen"][tail], axis=1)[:, :nb].astype(np.float32).tobytes(),
            parent=np.asarray(rec["parent_gen"][tail], np.int64).tobytes(),
            combo=list(rec["combo_gen"][tail]), raw=list(rec["raw_gen"][tail]),
            formula=list(rec["formula_gen"][tail]),
            mass=np.asarray(rec["mass_gen"][tail], np.float64).tobytes(),
            n_heavy=np.asarray(rec["n_heavy_gen"][tail], np.int32).tobytes(),
            sim=np.asarray(rec["gen_sim"][tail], np.float32).tobytes(),
            tan=np.asarray(rec["gen_tan"][tail], np.float32).tobytes(),
            steps=np.asarray(rec["gen_steps"][tail], np.float32).tobytes(),
            gen_order=list(rec["gen_order"][-n_add:]) if n_add else [])
        bad = [k for k in want if got[k] != want[k]]
        if len(new) != n_add:
            bad.insert(0, "count")
        if bad:
            res["i_fail"].append(dict(gid=gk[1], regime=reg, n_new=len(new), n_add=n_add, fields=bad))
        else:
            res["i_match"] += 1
        r = res["by_regime"].setdefault(reg, dict(records=0, with_ch2=0, ch2=0))
        r["records"] += 1; r["with_ch2"] += int(n_add > 0); r["ch2"] += n_add
        res["records_with_ch2"] += int(n_add > 0); res["ch2_candidates"] += n_add
        # (ii) 偽の generate_rec を包む
        base_items = [dict(key=k, smiles=s, parent=int(p)) for k, s, p in
                      zip(rec["key_gen"][:n_old], rec["smiles_gen"][:n_old], rec["parent_gen"][:n_old])]
        E = SimpleNamespace(cfg=cfg, pool=P, L=L, train_fp=tfp, _last_gen=None)
        holder = {}

        def generate_rec(analogs, target, exclude_keys):
            out = list(base_items); holder["out"] = out; E._last_gen = out
            return out
        E.generate = generate_rec
        stats = W.install_ch2(E, ch2_edit, chem, fragmod)
        win0 = P.window(target, cfg.ppm_win)
        win = win0[win0 != drop] if drop >= 0 else win0
        ex = set(P.key[c] for c in win)
        analogs = [(int(s), v, 0.0, False) for s, v in zip(rec["an_sid"], rec["an_sim"])]
        ret = E.generate(analogs, target, ex)
        orig = holder["out"]
        ok2 = (ret is E._last_gen and ret is not orig and len(orig) == n_old
               and all(x is y for x, y in zip(orig, base_items))
               and [x["key"] for x in ret] == list(rec["key_gen"][:n_tot])
               and all(x is y for x, y in zip(ret[:n_old], orig))
               and [x["key"] for x in ret[n_old:]] == got["key"]
               and all(np.array_equal(x["fp"], y["fp"]) for x, y in zip(ret[n_old:], new))
               and stats["calls"] == 1 and stats["n_new"] == n_add and stats["queries_added"] == int(n_add > 0))
        if ok2:
            res["ii_match"] += 1
        else:
            res["ii_fail"].append(dict(gid=gk[1], regime=reg))
    res["seconds_loop"] = round(time.time() - t1, 1)
    res["control_prefix_match"] = None if ctl is None else ctl_ok
    res["ctx_sha256"] = hashlib.sha256(ctx_p.read_bytes()).hexdigest()
    print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    ok = (res["i_match"] == len(recs) and res["ii_match"] == len(recs)
          and (ctl is None or ctl_ok == len(recs)))
    print("CH2_CTX_CHECK", "PASS" if ok else "FAIL", res["i_match"], res["ii_match"], len(recs), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
