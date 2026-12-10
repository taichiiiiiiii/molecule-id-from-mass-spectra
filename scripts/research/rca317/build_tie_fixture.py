"""#317 配線 v2: tests/golden/v4b_trial1_tie_inputs.json を作る（試走 1 の meta と spec_meta の必要な行だけ）。

    .venv/bin/python scripts/research/rca317/build_tie_fixture.py \
        <試走 1 の rows_0_p000_meta.parquet> data/casmi26-spec-cache/cache/spec_meta.parquet

CI に spec_meta.parquet（250 万行）は無いので、試走 1 の 200 群が参照する行（sid, mode, adduct_ix）だけを残す。
同じディレクトリの tie_count.py / tie_sets.py / fzmax_cmp.py は原因分析（#317 issuecomment-7248063565）で使ったものの写し
（パスは分析したときの作業場所のまま）。
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "tests" / "golden" / "v4b_trial1_tie_inputs.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(meta_p, spec_p):
    meta = pd.read_parquet(meta_p, columns=["gid", "sid", "qidx", "n_cand"])
    sm = pd.read_parquet(spec_p, columns=["sid", "mode", "adduct_ix"])
    rows = sorted({int(i) for q in meta.qidx for i in q})
    sub = sm.loc[rows]
    d = dict(source=dict(meta_sha256=sha(meta_p), spec_meta_sha256=sha(spec_p)),
             meta=[dict(gid=int(r.gid), sid=int(r.sid), n_cand=int(r.n_cand), qidx=[int(i) for i in r.qidx])
                   for r in meta.itertuples()],
             spec_rows={str(i): [int(s), int(m), int(a)] for i, s, m, a in
                        zip(sub.index, sub["sid"], sub["mode"], sub["adduct_ix"])})
    OUT.write_text(json.dumps(d, separators=(",", ":")) + "\n")
    print("wrote", OUT, len(d["meta"]), "groups", len(rows), "spec rows", OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
