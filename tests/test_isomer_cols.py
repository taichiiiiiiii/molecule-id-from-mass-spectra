"""scripts/research/isomer_cols.py の小さな部品（#417）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/research"))
import isomer_cols as I  # noqa: E402


def test_nonconstant_cols_nan_equal():
    B = np.array([[1.0, np.nan, np.nan, 2.0, 0.0],
                  [1.0, np.nan, 3.0, 2.5, 0.0]], np.float32)
    assert I.nonconstant_cols(B).tolist() == [False, False, True, True, False]


def test_same_value():
    assert I.same_value(np.float32(1.5), np.float32(1.5))
    assert I.same_value(np.float32("nan"), np.float32("nan"))
    assert not I.same_value(np.float32(1.0), np.float32("nan"))
    assert not I.same_value(np.float32(1.0), np.float32(2.0))


def test_load_rows_lean_matches_R(tmp_path):
    import pandas as pd
    rng = np.random.default_rng(0)
    rows = []
    for shard, gids in ((0, [3, 1]), (1, [2])):
        n = [2, 3] if shard == 0 else [4]
        g = np.repeat(gids, n)
        np.savez(tmp_path / f"rows_{shard}.npz", X=rng.random((len(g), 2)).astype(np.float32),
                 y=(rng.random(len(g)) > 0.5).astype(np.float32), g=g, features=np.array(["a", "b"]))
        pd.DataFrame(dict(gid=gids, shard=shard, n_cand=n)).to_parquet(tmp_path / f"rows_{shard}_meta.parquet")
        rows.append(tmp_path / f"rows_{shard}.npz")
    fam = tmp_path / "feats/famx"
    fam.mkdir(parents=True)
    ugs = [3, 1, 10_000_002]
    ns = [2, 3, 4]
    np.savez(fam / "ctx_s0_c000.npz", ug=np.array(ugs), n=np.array(ns), F=rng.random((9, 3)).astype(np.float32),
             names=np.array(["p", "q", "r"]))
    R = I.R
    want = R.load_rows(rows, family_dir=str(tmp_path / "feats"), fams=["famx"], only=["famx:p", "r"])
    got = I.load_rows_lean(rows, tmp_path / "feats", ["famx"], ["famx:p", "r"])
    assert got[3] == want[3] == ["a", "b", "famx__p", "famx__r"]
    for i in range(3):
        assert np.array_equal(got[i], want[i])
    assert got[4].equals(want[4])
