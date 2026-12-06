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
