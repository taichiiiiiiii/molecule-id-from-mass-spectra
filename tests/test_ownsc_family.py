"""scripts/train/ownsc_family.py と scripts/scorer_own/train_qfold.py の単体テスト（#352）。
族の 3 列の定義、L13 の AUC と止める規則、3 組の採否、学習から外す鍵（別名を含む）、学習の写しが #314 の kit の
パッチと既定のハイパラを変えていないことを確かめる。torch・rdkit は使わない。"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/train"))
import ownsc_family as O  # noqa: E402


def test_names_sorted_and_three():
    assert list(O.NAMES) == sorted(O.NAMES) and len(O.NAMES) == 3


def test_family_block_values():
    s = np.array([1.0, 3.0, 3.0, 2.0])
    F = O.family_block(s)
    assert F.dtype == np.float32 and F.shape == (4, 3)
    np.testing.assert_allclose(F[:, 0], [-2, 0, 0, -1])          # gap
    np.testing.assert_array_equal(F[:, 1], [4, 1, 1, 3])          # rank: 同点は最小の順位
    z = (s - s.mean()) / s.std()
    np.testing.assert_allclose(F[:, 2], z, rtol=1e-6)


def test_family_block_nan_and_constant():
    F = O.family_block([np.nan, 2.0, 2.0])
    assert np.isnan(F[0]).all()
    np.testing.assert_array_equal(F[1:, 2], [0, 0])
    np.testing.assert_array_equal(F[1:, 1], [1, 1])
    assert np.isnan(O.family_block([np.nan, np.nan])).all()
    assert O.family_block([]).shape == (0, 3)


def test_auc():
    assert O.auc_seen_vs_unseen([3, 4], [True, False]) == 0.0
    assert O.auc_seen_vs_unseen([4, 3], [True, False]) == 1.0
    assert O.auc_seen_vs_unseen([1, 1], [True, False]) == 0.5
    assert O.auc_seen_vs_unseen([1, 2], [True, True]) is None
    # NaN は除く
    assert O.auc_seen_vs_unseen([5, np.nan, 1], [True, False, False]) == 1.0
    rng = np.random.default_rng(0)
    z = rng.normal(size=400); seen = rng.random(400) < 0.5
    a = O.auc_seen_vs_unseen(z, seen)
    brute = np.mean([(x > y) + 0.5 * (x == y) for x in z[seen] for y in z[~seen]])
    assert abs(a - brute) < 1e-12


def test_l13_gate():
    assert O.l13_gate(0.5999)["stop"] is False
    assert O.l13_gate(0.60)["stop"] is True
    assert O.l13_gate(None)["stop"] is True


def _ps(lo, n=100):
    return dict(n_queries=n, lo=lo, hi=lo + 0.05, status="ok")


def test_verdict3():
    base = {t: _ps(-0.5) for t in O.TYPES}        # 型は記録だけ（悪くても判定に効かない）
    v = O.verdict3({**base, "c1": _ps(0.001), "c2": _ps(-0.02), "c3": _ps(-0.01)})
    assert v["decision"] == "adopt"
    assert O.verdict3({**base, "c1": _ps(0.0), "c2": _ps(-0.01), "c3": _ps(-0.01)})["decision"] == "reject"
    assert O.verdict3({**base, "c1": _ps(0.05), "c2": _ps(-0.0201), "c3": _ps(0.01)})["decision"] == "reject"
    assert O.verdict3({**base, "c1": _ps(0.05, n=49), "c2": _ps(0.01), "c3": _ps(0.01)})["decision"] == "reject"
    assert O.verdict3({"c1": _ps(0.05), "c2": _ps(0.01)})["decision"] == "reject"


def test_query_exclusion_keys_alias():
    split = pd.DataFrame(dict(key=["K1", "K2", "K3", "K4"], inchikey14=["I1", "K2", "I3", "I4"],
                              fold=["np", "train", "twin", "plusk"]))
    st = pd.DataFrame(dict(inchikey14=["I1", "X9", "I3", "Z1"], scorer_key=["K1", "I3", "S3", "Z2"]))
    ex = O.query_exclusion_keys(split, st)
    # np・twin・plusk の raw と canonical、I3 を持つ行の別名 X9・S3。train の K2 と無関係の Z は入らない
    assert ex == {"K1", "I1", "K3", "I3", "K4", "I4", "X9", "S3"}
    assert O.QUERY_FOLDS_EXCLUDED == ("np", "nplib", "syn", "plusk", "twin")


TQ = ROOT / "scripts/scorer_own/train_qfold.py"


def test_train_qfold_keeps_314_kit_patches_and_defaults():
    s = TQ.read_text()
    ast.parse(s)
    for a, b in [("ids=np.arange(len(data.mol)) if refit else data.train", "ids=np.r_[data.train,data.val] if refit else data.train"),
                 ("all_ids=np.arange(len(data.mol));pools=", "all_ids=np.sort(np.r_[data.train,data.val]);pools="),
                 ("\"'smiles':['smiles','canonical_smiles']\"", "\"'smiles':['smiles','canonical_smiles','normalized_smiles']\"")]:
        assert a in s and b in s
    assert "cfg.update(train_path=str(TRAIN), work=str(CACHE), epochs=80, holdout_hours=48.0, refit_hours=48.0, external_paths=[])" in s
    # q のときも内部検証は kit の規則（seed + key の sha256 順、val_fraction）
    assert s.count("hashlib.sha256((str(cfg['seed']) + keys[i]).encode()).hexdigest()") == 2
    assert s.count("nv = max(2, int(len(keep) * cfg['val_fraction']))") == 2
    assert "TC_SPLIT_SHA256 = 'd05a2f9f71cffd480b92581c458547f7aeb782436b07af4fbf8f696f96649656'" in s
