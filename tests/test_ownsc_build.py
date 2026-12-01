"""scripts/train/ownsc_build.py の単体テスト（#352）。偽の ctx 2 本・偽の kit（features/model）・偽の train/spec_meta で、
族の npz の形式・順序・NaN の扱い・候補の数の一致・照会の対応の assert・再開・点検を確かめる。"""
import argparse
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/train"))
import ownsc_build as B  # noqa: E402
import ownsc_family as O  # noqa: E402

NB = 16
CFG = dict(fp_bits=NB, max_peaks=8, min_peaks=3, temperature=0.1, fp_score_weight=2.0)


def _fp(s):
    rng = np.random.default_rng(abs(hash(s)) % (2 ** 32))
    return (rng.random(NB) < 0.4).astype(np.uint8)


def _structure(smiles, nbits=NB):
    if smiles.startswith("BAD"):
        raise ValueError("Invalid structure")
    return smiles.upper()[:14], smiles, "C", 1.0, _fp(smiles)


def _peaks(mzs, its, prec, max_peaks=8):
    mz = np.asarray(mzs, np.float32); it = np.asarray(its, np.float32)
    out = np.zeros((max_peaks, 4), np.float32); n = min(len(mz), max_peaks)
    out[:n, 0] = mz[:n] / 1000; out[:n, 1] = it[:n]
    return out, n


def _metadata(prec, adduct, mode, ce):
    return np.array([float(prec) / 1000, 0, 0, 1], np.float32), 1


FEAT = types.SimpleNamespace(structure=_structure, peaks=_peaks, metadata=_metadata)


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.wm = torch.randn(NB, 4, generator=g)
        self.ws = torch.randn(4, 4, generator=g)
        self.wp = torch.randn(4, NB, generator=g)

    def encode_molecules(self, F):
        return torch.nn.functional.normalize(F @ self.wm, dim=1)

    def encode_spectra(self, x, lengths, meta, adduct):
        h = x.sum(1) + meta
        return torch.nn.functional.normalize(h @ self.ws, dim=1), torch.sigmoid(h @ self.wp)


POOL = np.array(["pa", "pb", "pc", "BADpool", "pe"], dtype=object)
SEEN = {"PA", "PC", "G1"}


def _setup(tmp_path, n_cand_override=None, bad_sid=False):
    # train / spec_meta: 10 行。行 0-2 は sid 7、3-4 は sid 8（行 4 はピーク 2 本 = 使えない）、5 は sid 9（ピーク 2 本のみ）
    n = 10
    mzs = [[100.0, 150.0, 200.0, 250.0]] * n
    mzs[4] = [100.0, 120.0]; mzs[5] = [80.0, 90.0]
    tr = pd.DataFrame(dict(precursor_mz=np.arange(n) * 10.0 + 300, adduct=["[M+H]+"] * n, ionization_mode=["positive"] * n,
                           collision_energy_ev=[[20.0]] * n, ms2_mzs=mzs,
                           ms2_normalized_intensities=[[1.0] * len(m) for m in mzs], other=list(range(n))))
    tr.to_parquet(tmp_path / "train.parquet")
    sid = np.array([7, 7, 7, 8, 8, 9, 1, 1, 1, 1])
    if bad_sid:
        sid[1] = 99
    pd.DataFrame(dict(sid=sid, precursor_mz=tr.precursor_mz)).to_parquet(tmp_path / "spec_meta.parquet")
    ctxd = tmp_path / "ctx"; ctxd.mkdir()
    r0 = dict(shard=0, gid=0, n_cand=4, pid=np.array([0, -1, 2, 3]), smiles_gen=["g1"], key_gen=["G1"])
    r1 = dict(shard=0, gid=1, n_cand=3, pid=np.array([-1, -1, 1]), smiles_gen=["g2", "BADgen"], key_gen=["G2", "X"])
    r2 = dict(shard=0, gid=2, n_cand=2, pid=np.array([4, 0]), smiles_gen=[], key_gen=[])      # sid 9: スペクトル無し
    pickle.dump([r0, r1], open(ctxd / "ctx_s0_c000.pkl", "wb"))
    pickle.dump([r2], open(ctxd / "ctx_s0_c001.pkl", "wb"))
    nc = [4, 3, 2] if n_cand_override is None else n_cand_override
    meta = pd.DataFrame(dict(gid=[0, 1, 2], shard=[0, 0, 0], sid=[7, 8, 9], regime=["c1", "c2", "c3"],
                             qidx=[[0, 1, 2], [3, 4], [5]], n_cand=nc))
    meta.to_parquet(tmp_path / "rows_0_meta.parquet")
    a = argparse.Namespace(ctx_dir=str(ctxd), meta=[str(tmp_path / "rows_0_meta.parquet")], out=str(tmp_path / "out"),
                           train=str(tmp_path / "train.parquet"), spec_meta=str(tmp_path / "spec_meta.parquet"),
                           files=None, limit_files=0, train_rows_expected=n)
    return a


def _build(a):
    return B.build(a, model=FakeModel().eval(), feat=FEAT, cfg=CFG, seen_keys=SEEN, pool_smiles=POOL)


def test_format_order_nan_and_values(tmp_path):
    a = _setup(tmp_path)
    r = _build(a)
    assert [d["ctx"] for d in r["done"]] == ["ctx_s0_c000", "ctx_s0_c001"]
    z = np.load(tmp_path / "out/feats/ownsc/ctx_s0_c000.npz")
    assert set(z.files) == {"ug", "n", "F", "names"}
    assert list(z["names"]) == sorted(z["names"]) == list(O.NAMES)
    assert z["F"].dtype == np.float32 and z["F"].shape == (7, 3)
    np.testing.assert_array_equal(z["ug"], [0, 1]); np.testing.assert_array_equal(z["n"], [4, 3])
    ax = np.load(tmp_path / "out/aux/ctx_s0_c000.npz")
    s = ax["s"]
    # 照会 0: 候補 pa, g1, pc, BADpool。BADpool だけ NaN
    assert np.isfinite(s[:3]).all() and np.isnan(s[3])
    np.testing.assert_array_equal(ax["seen"][:4], [1, 1, 1, -1])
    # 値は neural_score を直接呼んだものと同じ（行 0-2 のスペクトル、候補の順）
    import pandas as pd2
    tr = pd2.read_parquet(a.train)
    rec = B.spectrum_records(tr.iloc[[0, 1, 2]], FEAT, CFG)
    exp = B.neural_score(FakeModel().eval(), CFG, rec, np.stack([_fp("pa"), _fp("g1"), _fp("pc")]))
    np.testing.assert_allclose(s[:3], exp, rtol=0, atol=0)
    np.testing.assert_allclose(z["F"][:4], O.family_block(s[:4]))
    # 照会 1: g2, BADgen, pb。行 4 はピーク 2 本で使えないが行 3 が使える
    assert np.isfinite(s[4]) and np.isnan(s[5]) and np.isfinite(s[6])
    np.testing.assert_array_equal(ax["seen"][4:], [0, -1, 0])
    # 照会 2（ctx 2 本目）: スペクトルが無いので群の全部が NaN
    z1 = np.load(tmp_path / "out/feats/ownsc/ctx_s0_c001.npz")
    assert np.isnan(z1["F"]).all() and z1["F"].shape == (2, 3)
    assert r["done"][1]["n_queries_no_score"] == 1


def test_resume_skips_done_and_redoes_missing(tmp_path):
    a = _setup(tmp_path)
    _build(a)
    f0 = np.load(tmp_path / "out/feats/ownsc/ctx_s0_c000.npz")["F"].copy()
    r = _build(a)
    assert r["done"] == [] and r["skipped"] == ["ctx_s0_c000.pkl", "ctx_s0_c001.pkl"]
    (tmp_path / "out/feats/ownsc/ctx_s0_c000.npz").unlink()
    r = _build(a)
    assert [d["ctx"] for d in r["done"]] == ["ctx_s0_c000"]
    np.testing.assert_array_equal(np.load(tmp_path / "out/feats/ownsc/ctx_s0_c000.npz")["F"], f0)
    assert not list((tmp_path / "out").rglob("*.tmp*"))


def test_candidate_count_mismatch_stops(tmp_path):
    a = _setup(tmp_path, n_cand_override=[5, 3, 2])
    with pytest.raises(AssertionError):
        _build(a)
    assert not (tmp_path / "out/feats/ownsc/ctx_s0_c000.npz").exists()


def test_spec_sid_mismatch_stops(tmp_path):
    a = _setup(tmp_path, bad_sid=True)
    with pytest.raises(AssertionError):
        _build(a)


def test_candidate_smiles_order():
    rec = dict(pid=np.array([-1, 2, -1, 0]), smiles_gen=["x", "y"])
    assert B.candidate_smiles(rec, np.array(["a", "b", "c"], dtype=object)) == ["x", "c", "y", "a"]
    with pytest.raises(AssertionError):
        B.candidate_smiles(dict(pid=np.array([-1, -1]), smiles_gen=["x"]), np.array(["a"], dtype=object))


def test_check_block_rules():
    s = np.array([1.0, np.nan, 2.0])
    B.check_block(s, O.family_block(s))
    F = O.family_block(s); F[0, 1] = np.nan
    with pytest.raises(AssertionError):
        B.check_block(s, F)


def test_check_partial_record(tmp_path):
    a = _setup(tmp_path)
    _build(a)
    # rows: g は gid、y は正解、fz_z は 94 列のうち 1 列
    g = np.array([0] * 4 + [1] * 3 + [2] * 2); y = np.array([1, 0, 0, 0, 0, 0, 1, 1, 0])
    X = np.zeros((9, 2), np.float32); X[:, 1] = [3, 1, 2, 0, 5, 1, 0, 1, 0]
    np.savez(tmp_path / "rows_0.npz", X=X, y=y, g=g, features=np.array(["fz", "fz_z"]))
    c = argparse.Namespace(out=a.out, meta=a.meta, rows=[str(tmp_path / "rows_0.npz")])
    (Path(a.out) / "feats/ownsc/ctx_s0_c000.tmp123.npz").write_bytes(b"partial")   # 途中で止まった tmp は数えない
    res = B.check(c)
    assert res["partial"] is True and res["n_files"] == 2
    assert res["by_set"]["all"]["n_queries_scored"] == 2      # 照会 2 は点無し
    assert res["by_set"]["c3"]["n_queries_scored"] == 0
    assert (Path(a.out) / "ownsc_check_partial.json").exists()


def test_check_bundle_rejects(tmp_path):
    (tmp_path / "final_model.pt").write_bytes(b"x")
    (tmp_path / "fold_audit.json").write_text('{"fold": "q"}')
    with pytest.raises(B.ModelRejected):
        B.check_bundle(tmp_path)
    sha = B.sha256_file(tmp_path / "final_model.pt")
    assert B.check_bundle(tmp_path, expected=sha) == sha
    (tmp_path / "fold_audit.json").write_text('{"fold": 0}')
    with pytest.raises(B.ModelRejected):
        B.check_bundle(tmp_path, expected=sha)
    assert B.FOLDQ_SHA256.startswith("641bba0e")
