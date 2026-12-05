"""Issue #392: scripts/research/c3_select_half_count.py の純粋な関数（データを読まない）。"""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

P = Path(__file__).resolve().parents[1] / 'scripts/research/c3_select_half_count.py'
spec = importlib.util.spec_from_file_location('c3sel', P)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_half_matches_definition():
    for sid in (0, 1, 6, 55, 232675, 275809):
        even = int(hashlib.sha256(str(sid).encode()).hexdigest(), 16) % 2 == 0
        assert S.half(sid) == ('sel' if even else 'ver')
    assert S.half(np.int64(6)) == S.half(6)


def test_drop_alias_keeps_order():
    assert S.drop_alias([5, 3, 9, 3, 1], {3, 9}) == [5, 1]


def test_interleave_alternates_and_skips_dups():
    assert S.interleave([1, 2, 3], [2, 4, 5], n=100) == [1, 2, 4, 3, 5]
    assert S.interleave([1, 2, 3], [7, 8, 9], n=4) == [1, 7, 2, 8]
    assert S.interleave([], [7, 8], n=5) == [7, 8]
    assert S.interleave([1, 2, 3, 4], [], n=3) == [1, 2, 3]
    out = S.interleave(list(range(100)), list(range(50, 150)), n=100)
    assert len(out) == 100 and len(set(out)) == 100 and out[0] == 0 and out[1] == 50


def test_reached_and_first_rank():
    lst = [10, 11, 12, 13, 14, 15, 16]
    assert S.reached(lst, {16}, 100) and not S.reached(lst, {16}, 6)
    assert S.first_rank(lst, {13, 16}) == 4 and S.first_rank(lst, {99}) is None


def test_top_structures_like_engine():
    sc = np.array([0.9, 0.8, 0.95, 0.1, 0.7], np.float32)
    sids = np.array([1, 1, 2, 3, 4])
    best = S.top_structures(sc, sids, n_spec=3)        # 上位 3 本: 0.95(2), 0.9(1), 0.8(1)
    assert set(best) == {1, 2} and abs(best[1] - 0.9) < 1e-6
    assert S.rank_desc({1: 0.5, 2: 0.9, 3: 0.5}, n=2) == [2, 1]
    assert S.top_structures(np.zeros(0), np.zeros(0, int)) == {}


def test_cont_tanimoto_binary_equals_tanimoto():
    q = np.array([1, 0, 1, 1, 0], float)
    B = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 0, 1], [1, 0, 1, 1, 0]], float)
    t = S.cont_tanimoto(q, B)
    assert np.allclose(t, [2 / 3, 0.0, 1.0])
    assert np.allclose(S.cont_tanimoto(np.zeros(3), np.zeros((2, 3))), 0)


def test_mcnemar_exact_one_sided():
    assert S.mcnemar_greater(0, 0) == 1.0
    assert abs(S.mcnemar_greater(5, 0) - 1 / 32) < 1e-12
    assert abs(S.mcnemar_greater(4, 1) - 6 / 32) < 1e-12
    from scipy.stats import binomtest
    for x, y in ((12, 3), (30, 18), (7, 9)):
        assert abs(S.mcnemar_greater(x, y) - binomtest(x, x + y, 0.5, alternative='greater').pvalue) < 1e-12


def test_choose_rule():
    st = dict(M1=dict(R100=50, p=0.20), M2=dict(R100=60, p=0.01), M3=dict(R100=70, p=0.04), M0uM2=dict(R100=70, p=0.001))
    c = S.choose(st)
    assert c['chosen'] == 'M3' and set(c['significant']) == {'M2', 'M3', 'M0uM2'}   # 同点は CANDIDATES の順
    assert S.choose(dict(M1=dict(R100=99, p=0.05)))['chosen'] is None                # 0.05 は有意でない（p < 0.05）


def test_ceiling_exit_and_excluded():
    assert S.ceiling_exit(10, 12, 10) is False
    assert S.ceiling_exit(10, 10, 10) is True
    assert S.missing_excluded(['A', 'B', 'C'], {'A', 'C'}) == ['B']


@pytest.mark.parametrize('cmd', ['prep', 'kitfp', 'm1', 'm23', 'report'])
def test_cli_has_commands(cmd):
    import argparse  # noqa: F401
    src = P.read_text()
    assert f"'{cmd}'" in src or f"add_parser('{cmd}')" in src
