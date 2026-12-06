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


# ---------------------------------------------------------------- --half と R_parent（#392 事前登録 issuecomment-7440651645 §2）
def test_parents_rule_p0_then_fill_from_interleave():
    an_sid = [10, 11, 12, 13, 14, 15, 16, 17]
    an_sim = [0.9, 0.2, 0.8, 0.31, 0.3, 0.1, 0.05, 0.0]
    # P0 = an_sim ≥ 0.3 の先頭 6（別名 12 は除く）→ [10, 13, 14]。枠の残り 3
    # 併合 interleave(M0=[10,11,13,14,15,16,17], M2=[20,10,21,22,23]) = [10,20,11,21,13,22,14,23,15,16]…
    p0, extra = S.parents_rule(an_sid, an_sim, {12}, [20, 10, 21, 22, 23])
    assert p0 == [10, 13, 14]
    assert extra == [20, 21, 22]
    # P0 が 6 そろえば足さない
    p0, extra = S.parents_rule(list(range(8)), [0.9] * 8, set(), [100, 101])
    assert p0 == list(range(6)) and extra == []
    # 併合の 100 件に入らなかった M2 の後ろ側は使わない（n_list で切る）
    p0, extra = S.parents_rule([1, 2, 3], [0.0, 0.0, 0.0], set(), [7, 8, 9, 10], n_list=4)
    assert p0 == [] and extra == [7, 8]
    # an_sid にある構造は M2 から来ても足さない（M0 の 100 件に無いものだけ）
    p0, extra = S.parents_rule([1, 2], [0.0, 0.0], set(), [2, 1, 5])
    assert extra == [5]
    assert (S.GEN_MIN_SIM, S.GEN_N_ANALOG) == (0.3, 6)


def test_r_parent_counts_groups():
    keys = ['0_1', '0_2', '0_3']
    an = {'0_1': ([1, 2], [0.9, 0.9]), '0_2': ([3, 4], [0.1, 0.1]), '0_3': ([5, 6], [0.5, 0.1])}
    m0 = {'0_1': [1, 2], '0_2': [3, 4], '0_3': [6]}          # 0_3 は 5 が別名（漏れ）
    m2 = {'0_1': [7], '0_2': [8, 9], '0_3': []}
    near = {'0_1': {2}, '0_2': {8}, '0_3': {5}}               # 0_2 は足した親 8 で届く。0_3 の 5 は別名なので P0 に入らない
    fold = {'0_1': 'np', '0_2': 'syn', '0_3': 'syn'}
    leak = {'0_1': 0, '0_2': 0, '0_3': 1}
    r = S.r_parent_counts(keys, an, m0, m2, near, fold, leak)
    assert r['by_group']['all'] == dict(n=3, R_P0=1, R_parent=2)
    assert r['by_group']['syn'] == dict(n=2, R_P0=0, R_parent=1)
    assert r['by_group']['all_no_leak'] == dict(n=2, R_P0=1, R_parent=2)
    assert r['n_queries_with_added_parent'] == 2


def _perq(tmp_path, monkeypatch):
    import pandas as pd
    sids = list(range(40))
    h = [S.half(s) for s in sids]
    df = pd.DataFrame(dict(shard=0, gid=range(40), sid=sids, fold='np'))
    p = tmp_path / 'perq.csv'; df.to_csv(p, index=False)
    monkeypatch.setattr(S, 'PERQ', p)
    monkeypatch.setattr(S, 'N_ALL', 40)
    monkeypatch.setattr(S, 'N_SEL', h.count('sel'))
    monkeypatch.setattr(S, 'N_VER', h.count('ver'))
    return df


def test_load_sel_returns_only_the_chosen_half(tmp_path, monkeypatch):
    df = _perq(tmp_path, monkeypatch)
    ver_sids = {s for s in df.sid if S.half(s) == 'ver'}
    sel = S.load_sel('sel')
    assert set(sel.sid).isdisjoint(ver_sids) and len(sel) == S.N_SEL      # 選ぶ半分は確かめる半分の sid を返さない
    monkeypatch.setattr(S, 'HALF', 'sel')
    assert list(S.load_sel().sid) == list(sel.sid)                         # 既定は sel
    ver = S.load_sel('ver')
    assert set(ver.sid) == ver_sids


def _fake_half_outputs(out, which, sids):
    import pickle
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    keys = [(0, int(s)) for s in sids]
    rows, lists, an, m2 = [], {}, {}, {}
    for (sh, g), s in zip(keys, sids):
        k = f'{sh}_{g}'
        a = [1000 + s, 2000 + s]
        an[(sh, g)] = (np.array(a), np.array([0.1, 0.1]))          # P0 は空 → 足した親が全部
        lists[k] = dict(near=[3000 + s], M0=a)
        m2[k] = [3000 + s]                                           # 足した親が近い構造 → R_parent = 全部、R_P0 = 0
        rows.append(dict(shard=sh, gid=g, sid=s, fold='np', C_win=1, C_all=1, leak_an=0, M0_R100=0, M0_R6=0))
    pd.DataFrame(rows).to_csv(out / 'prep_per_query.csv', index=False)
    (out / 'prep_lists.json').write_text(json.dumps(lists))
    (out / 'm23_lists.json').write_text(json.dumps(dict(M2=m2, M3=m2)))
    (out / 'm1_lists.json').write_text(json.dumps(m2))
    with open(out / f'{which}_meta.pkl', 'wb') as fh:
        pickle.dump(dict(meta={}, an=an), fh)


import json  # noqa: E402

REPORT_KEYS_SEL = {'n', 'complete', 'missing', 'by_fold', 'ceiling_exit', 'mcnemar_R100_vs_M0', 'choice', 'leak_an_queries'}


def test_report_sel_unchanged_and_never_touches_ver(tmp_path, monkeypatch):
    sel_sids = [s for s in range(40) if S.half(s) == 'sel']
    sel_dir = tmp_path / 'sel'; ver_dir = tmp_path / 'ver_never_created'
    _fake_half_outputs(sel_dir, 'sel', sel_sids)
    monkeypatch.setattr(S, 'OUT_BY_HALF', {'sel': sel_dir, 'ver': ver_dir})
    monkeypatch.setattr(S, 'HALF', S.HALF); monkeypatch.setattr(S, 'OUT', S.OUT)   # main() が書き換える global を後で戻す
    S.main(['report'])                                   # 既定 = sel、置き場所 = OUT_BY_HALF['sel']
    res = json.loads((sel_dir / 'report.json').read_text())
    assert set(res) == REPORT_KEYS_SEL                   # 既定 sel の report.json の項目は従来どおり（R_parent なし）
    assert not ver_dir.exists()
    with pytest.raises(AssertionError):                  # 選ぶ半分を確かめる半分の置き場所に書かない
        S.main(['--out', str(ver_dir), 'report'])


def test_report_ver_counts_r_parent_for_both_halves(tmp_path, monkeypatch):
    sel_sids = [s for s in range(40) if S.half(s) == 'sel']
    ver_sids = [s for s in range(40) if S.half(s) == 'ver']
    sel_dir = tmp_path / 'sel'; ver_dir = tmp_path / 'ver'
    _fake_half_outputs(sel_dir, 'sel', sel_sids)
    _fake_half_outputs(ver_dir, 'ver', ver_sids)
    monkeypatch.setattr(S, 'OUT_BY_HALF', {'sel': sel_dir, 'ver': ver_dir})
    monkeypatch.setattr(S, 'HALF', S.HALF); monkeypatch.setattr(S, 'OUT', S.OUT)
    S.main(['--half', 'ver', 'report'])
    res = json.loads((ver_dir / 'report.json').read_text())
    assert set(res) == REPORT_KEYS_SEL | {'half', 'script_sha256', 'R_parent'}
    assert res['half'] == 'ver' and len(res['script_sha256']) == 64
    rp = res['R_parent']
    assert rp['ver']['by_group']['all'] == dict(n=len(ver_sids), R_P0=0, R_parent=len(ver_sids))
    assert rp['sel']['by_group']['all'] == dict(n=len(sel_sids), R_P0=0, R_parent=len(sel_sids))
    assert not (sel_dir / 'report.json').exists()        # 選ぶ半分の置き場所には書かない
    assert set(rp['sel']['inputs_sha256']) == {'prep_per_query.csv', 'prep_lists.json', 'm23_lists.json', 'sel_meta.pkl'}
    with pytest.raises(AssertionError):                  # 確かめる半分は 1 回だけ（2 回目の report は止まる）
        S.main(['--half', 'ver', 'report'])
    fresh = tmp_path / 'ver_fresh'; fresh.mkdir()
    with pytest.raises(AssertionError, match='--limit 0'):   # 確かめる半分の m1 は --limit 0 だけ（出力の無い置き場所で）
        S.main(['--half', 'ver', '--out', str(fresh), 'm1'])
    with pytest.raises(AssertionError, match='既に回した'):   # 出力がある置き場所では 2 回目を止める
        S.main(['--half', 'ver', 'm1', '--limit', '0'])
    with pytest.raises(AssertionError):                  # 確かめる半分を選ぶ半分の置き場所に書かない
        S.main(['--half', 'ver', '--out', str(sel_dir), 'report'])
    # 確かめる半分の出力を選ぶ半分として読むと止まる
    with pytest.raises(AssertionError):
        S.r_parent_from(ver_dir, 'sel')
