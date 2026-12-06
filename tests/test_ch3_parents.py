"""Issue #392 CH3: scripts/research/ch3_parents.py の純粋な関数（データを読まない。CI で走る）。

事前登録 issuecomment-7440651645 §1 の漏れの扱い（#369 3f の 1〜6 をこの引数に合わせた写し）・親の規則・並び・上限・重複除去・
|P0| = 6 で何も変わらないこと・新しい定数が無いことを、小さな偽物の Pool / Library / chem で確かめる。
データを読む版（ctx の記録 c1・c2・c3 でのビット単位の同一性ほか）は tests/test_ch3_parents_data.py（CH3_DATA_TESTS=1 のときだけ）。
"""
import copy
import hashlib
import importlib.util
import inspect
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ch3p', ROOT / 'scripts/research/ch3_parents.py')
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
spec2 = importlib.util.spec_from_file_location('c3sel_for_ch3', ROOT / 'scripts/research/c3_select_half_count.py')
S = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(S)

NB = 8


# ------------------------------------------------------------------------------------------------ 偽物
def cfg_like(**kw):
    sc = types.SimpleNamespace(analog_win=200.0, tol=0.01, ppm_tol=10.0, floor=0.0, topk=10, power=1.0, ent_weight=1.0)
    d = dict(gen_n_analog=6, gen_min_sim=0.3, gen_max_per_parent=60, gen_max_total=150, n_analog=100, gen_tol_da=0.004,
             ppm_win=10.0, ppm_fallback=30.0, max_query_spectra=16, analog_query='merged', search=sc)
    d.update(kw)
    return types.SimpleNamespace(**d)


class FakeChem:
    """smiles 'X<n>' の質量は MASS[s]、key は 'K' + smiles、指紋は n のビット。"""
    def __init__(self, mass):
        self.mass = mass

    def standardize_smiles(self, s):
        return None if s.startswith('bad') else s

    def score_key(self, s):
        return 'K' + s

    def mol_props(self, s):
        return ('F', self.mass.get(s, -1e9), 3)

    def raw_fingerprint(self, s):
        v = np.zeros(NB, np.uint8); v[hash(s) % NB] = 1; v[len(s) % NB] = 1
        return v


class FakePool:
    def __init__(self, keys, mass):
        self.key = np.array(keys, dtype=object); self.mass = np.array(mass, float)
        self.nbits = NB; self.bits = np.arange(NB)

    def window(self, target, ppm):
        tol = target * ppm * 1e-6
        return np.flatnonzero(np.abs(self.mass - target) <= tol)


class FakeCh2:
    def __init__(self, table):
        self.table = table

    def ch2_edits(self, smiles):
        return list(self.table.get(smiles, []))


FRAG = types.SimpleNamespace(fragments_for_smiles=lambda s: np.zeros(1))


def world(n_struct=20, target=300.0):
    """親 sid 0..n_struct-1。親 p の derive の産物は 'D<p>_<j>'、CH2 の産物は 'C<p>_<j>'（質量はどれも target）。"""
    L = types.SimpleNamespace(struct_smiles=[f'P{s}' for s in range(n_struct)], struct_mass=np.full(n_struct, target - 14.0))
    mass = {}
    ch2 = {}
    der = {}
    for p in range(n_struct):
        ch2[f'P{p}'] = [('ins', f'C{p}_{j}') for j in range(3)]
        der[f'P{p}'] = [(f'D{p}_{j}', ('ox',) if j % 2 == 0 else None) for j in range(3)]
        for j in range(3):
            mass[f'C{p}_{j}'] = target; mass[f'D{p}_{j}'] = target
    mass['WIN'] = target
    P = FakePool(['KWIN', 'KOTHER'], [target, target + 5])
    tfp = np.packbits(np.ones((n_struct, NB), np.uint8), axis=1)
    calls = []

    def derive_fn(psmi, delta, tol):
        calls.append(psmi)
        return list(der.get(psmi, []))
    return dict(L=L, chem=FakeChem(mass), P=P, tfp=tfp, ch2=FakeCh2(ch2), derive_fn=derive_fn, calls=calls, target=target)


def run(W, rv, m2, gsim, cfg=None, drop=-1):
    cfg = cfg or cfg_like()
    return M.gen_ch3(rv, m2, gsim, W['target'], drop, W['P'], cfg, W['ch2'], W['L'], W['tfp'], W['chem'], FRAG, W['derive_fn'])


def rv_of(an_sid, an_sim, key_gen=()):
    return dict(an_sid=np.array(an_sid, np.int64), an_sim=np.array(an_sim, np.float32), key_gen=list(key_gen))


# ------------------------------------------------------------------------------------------------ 3f (1): 引数に正解のラベルが無い
def test_1_signatures_have_no_label_args():
    g = list(inspect.signature(M.gen_ch3).parameters)
    assert g == ['rv', 'm2', 'extra_sim', 'target', 'drop_pid', 'P', 'cfg', 'ch2', 'L', 'train_fp', 'chem', 'fragmod', 'derive_fn']
    m = list(inspect.signature(M.m2_list_and_gen_sim).parameters)
    assert m == ['qspec', 'spectra', 'target', 'exclude', 'exclude_sid', 'exclude_lib', 'alias', 'an_sid', 'X']
    for fn in (M.gen_ch3, M.m2_list_and_gen_sim, M.extra_parents, M.struct_set, M.ch2_from_parents, M.derived_from_parents):
        params = set(inspect.signature(fn).parameters)
        assert not (params & set(M.LABEL_ARGS)), fn.__name__
        body = inspect.getsource(fn).split('"""')[-1]
        assert 'truth' not in body and 'skey' not in body, fn.__name__
    assert 'reach' not in inspect.getsource(M.gen_ch3)           # 到達の判定は別の関数（truth_flags）


# ------------------------------------------------------------------------------------------------ 3f (2): ラベルだけ変えても同じ（c1・c2・c3）
@pytest.mark.parametrize('regime,drop', [('c1', -1), ('c2', -1), ('c3', 1)])
def test_2_label_change_does_not_change_candidates(regime, drop):
    W = world()
    rec = dict(rv_of([3, 4], [0.9, 0.5], ['KX']), pid=np.array([0, 1]), regime=regime)
    m2 = [7, 8, 9]
    gsim = {7: 0.2, 8: 0.6, 9: 0.1, 4: 0.5}
    a, ia = run(W, M.rec_view(rec), m2, gsim, drop=drop)
    rec2 = copy.deepcopy(rec); rec2.update(truth_key='KC7_0', truth_pid=0, raw_truth=True)   # ラベルを変える（drop は固定）
    b, ib = run(W, M.rec_view(rec2), m2, gsim, drop=drop)
    for part in ('control_ch2', 'add_i', 'add_ii'):
        assert M.cand_bytes(a[part]) == M.cand_bytes(b[part]), part
    assert ia == ib and a['extra'] == b['extra'] and a['p0'] == b['p0']
    assert a['add_i'] and a['add_ii']                               # 空でない場合で確かめている


# ------------------------------------------------------------------------------------------------ 3f (3): 除外の窓
def test_3_exclude_window_and_drop():
    W = world()
    rv = rv_of([3], [0.9], ['KG1'])
    wk, gk, fb = M.exclude_parts(rv, W['target'], -1, W['P'], cfg_like())
    assert wk == {'KWIN'} and gk == {'KG1'} and not fb
    wk2, _, _ = M.exclude_parts(rv, W['target'], 0, W['P'], cfg_like())   # c3: drop_pid の行を外す
    assert wk2 == set()
    assert M.control_window_keys(W['target'] + 5, -1, W['P'], cfg_like()) == {'KOTHER'}
    # 窓が空なら fallback（対照の窓、Engine.candidates 212〜216 行）。生成の除外は fallback を使わない
    P2 = FakePool(['KA'], [W['target'] * (1 + 20e-6)])
    assert M.control_window_keys(W['target'], -1, P2, cfg_like()) == {'KA'}
    assert M.exclude_parts(rv, W['target'], -1, P2, cfg_like())[0] == set()


# ------------------------------------------------------------------------------------------------ 3f (4): 呼ぶ前に regime で絞らない
def test_4_count_calls_every_query_without_regime_filter():
    src = inspect.getsource(M.cmd_count)
    loop = src.split('for i, r in enumerate(sel.itertuples(index=False)):')[1].split('gen_ch3(')[0]
    assert 'regime ==' not in loop and 'continue' not in loop
    assert 'leak' not in loop                                       # 漏れの照会も呼ぶ（分母から除くのは数えの後）


# ------------------------------------------------------------------------------------------------ 3f (5): rec の写しの欄
def test_5_rec_view_fields_only():
    W = world()
    rec = dict(rv_of([3], [0.9], []), pid=np.array([1]), truth_key='K')
    rv = M.rec_view(rec)
    assert set(rv) == {'an_sid', 'an_sim', 'key_gen'}
    bad = dict(rv); bad['pid'] = rec['pid']
    with pytest.raises(AssertionError):
        run(W, bad, [], {})


# ------------------------------------------------------------------------------------------------ 3f (6): frags
def test_6_frags_not_none():
    W = world()
    out, _ = run(W, rv_of([3], [0.9], []), [7, 8], {7: 0.4, 8: 0.4})
    for part in ('control_ch2', 'add_i', 'add_ii'):
        assert out[part] and all(x['frags'] is not None for x in out[part]), part


# ------------------------------------------------------------------------------------------------ 親の規則
def test_interleave_is_a_copy_of_the_count_script():
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = list(rng.integers(0, 30, rng.integers(0, 12))); b = list(rng.integers(0, 30, rng.integers(0, 12)))
        n = int(rng.integers(1, 15))
        assert M.interleave(a, b, n) == S.interleave(a, b, n=n)


def test_extra_parents_rule():
    cfg = cfg_like()
    an = [1, 2, 3]; m2 = [2, 9, 3, 8, 7, 6, 5, 4, 11]
    # 併合 = 1,2,9,3,8,7,6,5,4,11 → an に無いもの 9,8,7,6,5,4（併合の順）
    assert M.extra_parents(an, m2, 0, cfg) == [9, 8, 7, 6, 5, 4]
    assert M.extra_parents(an, m2, 4, cfg) == [9, 8]
    assert M.extra_parents(an, m2, 6, cfg) == []
    # 併合の n_analog 件に入らなかった M2 の後ろ側は使わない
    an100 = list(range(1000, 1100)); m2b = list(range(50))
    assert M.extra_parents(an100, m2b, 0, cfg) == list(range(6))
    assert M.extra_parents(an100, m2b, 0, cfg_like(n_analog=4)) == [0, 1]


def test_p0_full_changes_nothing():
    W = world()
    rv = rv_of([0, 1, 2, 3, 4, 5, 6], [0.9] * 7, ['KG'])
    out, info = run(W, rv, [10, 11, 12], {10: 0.9, 11: 0.9, 12: 0.9})
    assert out['p0'] == [0, 1, 2, 3, 4, 5] and out['extra'] == [] and out['add_i'] == [] and out['add_ii'] == []
    base, _ = run(W, rv, [], {})
    assert M.cand_bytes(out['control_ch2']) == M.cand_bytes(base['control_ch2'])
    assert W['calls'] == []                                         # 足した親が無ければ derive も呼ばない


def test_control_part_never_changes_with_m2():
    W = world()
    rv = rv_of([3, 4, 5], [0.9, 0.2, 0.5], ['KG'])
    a, _ = run(W, rv, [], {})
    b, _ = run(W, rv, [7, 8, 9, 10], {7: 0.1, 8: 0.2, 9: 0.3, 10: 0.4})
    assert a['p0'] == b['p0'] == [3, 5]                              # an_sim ≥ 0.3 の先頭（4 は 0.2 で外れる）
    assert M.cand_bytes(a['control_ch2']) == M.cand_bytes(b['control_ch2'])
    assert b['extra'] == [7, 8, 9, 10]


# ------------------------------------------------------------------------------------------------ 並び・上限・重複除去
def test_order_fields_and_dedup():
    W = world()
    rv = rv_of([3], [0.9], ['KD7_1'])                               # key_gen にある D7_1 は (i) で足さない
    W['ch2'].table['P7'] = [('ins', 'C3_0'), ('ins', 'D7_0'), ('del', 'C7_9'), ('ins', 'WIN')]
    W['chem'].mass['C7_9'] = W['target']
    out, info = run(W, rv, [7], {7: 0.25})
    assert out['extra'] == [7]
    assert [x['key'] for x in out['control_ch2']] == ['KC3_0', 'KC3_1', 'KC3_2']
    assert [x['key'] for x in out['add_i']] == ['KD7_0', 'KD7_2']    # D7_1 は key_gen にある
    assert [x['combo'] for x in out['add_i']] == [('ox',), ('ox',)]
    assert all(x['raw'] is None and x['steps'] == 1 and x['parent'] == 7 and x['sim'] == 0.25 for x in out['add_i'])
    # (ii): C3_0（対照の CH2 にある）・D7_0（(i) にある）・WIN（窓にある）は足さない
    assert [x['key'] for x in out['add_ii']] == ['KC7_9']
    assert all(x['combo'] is None and x['raw'] is None and x['kind'] in ('ins', 'del') for x in out['add_ii'])
    assert info['n_extra'] == 1 and info['n_add_i'] == 2 and info['n_add_ii'] == 1


def test_caps_i_counts_key_gen_and_ii_counts_control():
    W = world()
    cfg = cfg_like(gen_max_total=4)
    rv = rv_of([3], [0.9], ['KG1', 'KG2', 'KG3'])                   # (i) は 4 − 3 = 1 件まで
    out, _ = run(W, rv, [7, 8], {7: 0.5, 8: 0.5}, cfg=cfg)
    assert [x['key'] for x in out['add_i']] == ['KD7_0']
    rv_full = rv_of([3], [0.9], ['KG1', 'KG2', 'KG3', 'KG4'])
    out2, _ = run(W, rv_full, [7, 8], {7: 0.5, 8: 0.5}, cfg=cfg)
    assert out2['add_i'] == [] and W['calls'].count('P7') == 1      # 枠が無ければ derive を呼ばない
    # (ii): 照会あたり CAP_TOTAL を対照の CH2 と合わせて数える
    old = M.CAP_TOTAL
    try:
        M.CAP_TOTAL = 5
        out3, _ = run(W, rv_of([3], [0.9], []), [7, 8], {7: 0.5, 8: 0.5})
        assert len(out3['control_ch2']) == 3 and len(out3['add_ii']) == 2
    finally:
        M.CAP_TOTAL = old


def test_cap_per_parent_60():
    W = world()
    W['ch2'].table['P7'] = [('ins', f'Z{j}') for j in range(70)]
    for j in range(70):
        W['chem'].mass[f'Z{j}'] = W['target']
    out, _ = run(W, rv_of([3], [0.9], []), [7], {7: 0.5})
    assert len(out['add_ii']) == M.CAP_PARENT == 60


def test_derive_exception_gives_no_products():
    W = world()

    def boom(psmi, delta, tol):
        raise RuntimeError('x')
    out, _ = M.gen_ch3(rv_of([3], [0.9], []), [7], {7: 0.5}, W['target'], -1, W['P'], cfg_like(), W['ch2'], W['L'],
                       W['tfp'], W['chem'], FRAG, boom)
    assert out['add_i'] == [] and out['add_ii']                     # engine.py 184〜187 行と同じ（例外は産物なし）


def test_missing_gen_sim_for_added_parent_raises():
    W = world()
    with pytest.raises(AssertionError):
        run(W, rv_of([3], [0.9], []), [7], {})


# ------------------------------------------------------------------------------------------------ M2 の一覧と gen_sim
def m2_world():
    # 代表: (idx, sid, mass, mode, lib)。構造 0..5、質量の順
    reps = [(0, 0, 150.0, 1, 0), (1, 1, 200.0, 1, 0), (2, 1, 200.0, 1, 3), (3, 2, 250.0, -1, 0), (4, 3, 300.0, 1, 0),
            (5, 4, 350.0, 1, 0), (6, 5, 600.0, 1, 0)]
    rep = dict(idx=np.array([r[0] for r in reps]), sid=np.array([r[1] for r in reps]), mass=np.array([r[2] for r in reps]),
               mode=np.array([r[3] for r in reps], np.int8), lib=np.array([r[4] for r in reps], np.int8))
    Em = np.array([[1.0], [3.0], [3.0], [2.0], [2.0], [9.0]], np.float32)   # 構造の埋め込み（1 次元）
    calls = []

    class SP:
        @staticmethod
        def search_shift(qm, qp, cand, shift, *a):
            calls.append(tuple(int(c) for c in cand))
            return np.array([0.1 * (c + 1) for c in cand])
    L = types.SimpleNamespace(off=None, mz=None, it=None, prep=lambda mm, ii, c: (np.array([1.0]), np.array([1.0])))
    X = types.SimpleNamespace(cfg=cfg_like(), rep=rep, L=L, spmod=SP, merge_spectra=lambda g: (g[0][0], g[0][1]),
                              embed=lambda q: None if q is None else np.array([1.0], np.float32),
                              emb=lambda s: Em[np.asarray(s, np.int64)], have=np.array([True, True, True, True, False, True]))
    return X, calls


SPEC_POS = [dict(mz=np.array([1.0]), it=np.array([1.0]), mode=1)]


def test_m2_mask_polarity_alias_have_and_ties():
    X, calls = m2_world()
    # 窓 300 ± 200 → 構造 0..4（5 は 600 で外）、極性 + → 2 は外（− だけ）、have で 4 は外、alias で 3 は外
    m2, gs, info = M.m2_list_and_gen_sim('q', SPEC_POS, 300.0, None, -1, -1, {3}, [], X)
    assert m2 == [1, 0]
    m2b, _, _ = M.m2_list_and_gen_sim('q', SPEC_POS, 300.0, None, -1, -1, set(), [], X)
    assert m2b == [1, 3, 0]
    # c2 の形: exclude_sid（全ライブラリ）で構造 1 の代表が全部消える
    m2c, _, _ = M.m2_list_and_gen_sim('q', SPEC_POS, 300.0, None, 1, -1, set(), [], X)
    assert m2c == [3, 0]
    # c1 の形: exclude_sid + exclude_lib（ライブラリ 0 だけ）→ 構造 1 はライブラリ 3 の代表で残る
    m2d, _, _ = M.m2_list_and_gen_sim('q', SPEC_POS, 300.0, None, 1, 0, set(), [], X)
    assert m2d == [1, 3, 0]
    # exclude マスク（代表の idx）
    ex = np.zeros(7, bool); ex[[1, 2]] = True
    m2e, _, _ = M.m2_list_and_gen_sim('q', SPEC_POS, 300.0, ex, -1, -1, set(), [], X)
    assert m2e == [3, 0]
    # 同点（構造 3 と 2 は 2.0）は sid の昇順
    X.have[:] = True
    spec_both = SPEC_POS + [dict(mz=np.array([1.0]), it=np.array([1.0]), mode=-1)]
    m2f, _, _ = M.m2_list_and_gen_sim('q', spec_both, 300.0, None, -1, -1, set(), [], X)
    assert m2f == [1, 2, 3, 4, 0]
    # 使えるスペクトルが無い → 空
    m2g, gsg, ig = M.m2_list_and_gen_sim(None, SPEC_POS, 300.0, None, -1, -1, set(), [], X)
    assert m2g == [] and gsg == {} and ig['no_usable_spectrum']


def test_gen_sim_is_max_over_that_structures_reps_and_only_for_head():
    X, calls = m2_world()
    an = [1]                                                         # 構造 1 は M0 にある → 足しうる親ではない
    m2, gs, info = M.m2_list_and_gen_sim('q', SPEC_POS, 300.0, None, -1, -1, set(), an, X)
    assert m2 == [1, 3, 0]
    assert sorted(gs) == [0, 3]                                     # M2 由来（an に無い）だけ
    assert abs(gs[3] - 0.5) < 1e-12 and abs(gs[0] - 0.1) < 1e-12    # 代表 idx 4 → 0.5、idx 0 → 0.1
    assert sorted(calls) == [(0,), (4,)]                            # その構造の同じ極性の代表だけに当てる
    # 構造 1 の 2 つの代表の最大
    calls.clear()
    m2, gs, _ = M.m2_list_and_gen_sim('q', SPEC_POS, 300.0, None, -1, -1, set(), [], X)
    assert abs(gs[1] - 0.3) < 1e-12 and (1, 2) in calls
    # 同じ極性の前処理済みの照会が無い → 0.0（件数を記録）
    X.L.prep = lambda mm, ii, c: (np.zeros(0), np.zeros(0))
    _, gs2, info2 = M.m2_list_and_gen_sim('q', SPEC_POS, 300.0, None, -1, -1, set(), [], X)
    assert all(v == 0.0 for v in gs2.values()) and info2['gen_sim_none'] == len(gs2) > 0


@pytest.mark.parametrize('regime', ['c1', 'c2', 'c3'])
def test_m2_label_change_bit_identical(regime):
    """マスクと別名の集合を固定し、正解のラベル（照会の記録の truth_*）だけを変えても一覧と点が同じ。"""
    X, _ = m2_world()
    args = dict(c1=(None, 1, 0, set()), c2=(None, 1, -1, set()), c3=(None, 1, -1, {1}))[regime]
    rec = dict(an_sid=[0], qidx=[5], target=300.0)
    rec2 = dict(rec, truth_key='ZZ', truth_pid=7, raw_truth=True)
    outs = []
    for r in (rec, rec2):
        m2, gs, info = M.m2_list_and_gen_sim('q', SPEC_POS, r['target'], args[0], args[1], args[2], args[3], r['an_sid'], X)
        outs.append((m2, {k: np.float64(v).tobytes() for k, v in gs.items()}, info))
    assert outs[0] == outs[1]


# ------------------------------------------------------------------------------------------------ 新しい定数が無い・既存の値
def test_no_new_constants():
    for fn in (M.parents_of, M.extra_parents, M.struct_set, M.m2_list_and_gen_sim, M.exclude_parts, M.ch2_from_parents,
               M.derived_from_parents, M.gen_ch3, M.control_window_keys, M.truth_flags):
        assert M.no_new_number_literals(fn) == [], fn.__name__
    assert M.EXISTING == dict(gen_n_analog=6, gen_min_sim=0.3, gen_max_per_parent=60, gen_max_total=150, n_analog=100,
                              analog_win=200.0, derive_max_steps=2)
    assert (M.CAP_PARENT, M.CAP_TOTAL) == (60, 150)
    assert (S.ANALOG_WIN, S.K_TOP) == (200.0, (100, 6))             # 数えのスクリプト（main）の既存の値と同じ


def test_rule_follows_cfg_not_literals():
    W = world()
    rv = rv_of([3, 4], [0.9, 0.9], [])
    out, _ = run(W, rv, [7, 8, 9], {7: 0.1, 8: 0.1, 9: 0.1}, cfg=cfg_like(gen_n_analog=3))
    assert out['p0'] == [3, 4] and out['extra'] == [7]              # gen_n_analog = 3 なら枠の残りは 1
    out2, _ = run(W, rv, [7, 8, 9], {7: 0.1, 8: 0.1, 9: 0.1}, cfg=cfg_like(gen_min_sim=0.95))
    assert out2['p0'] == [] and out2['extra'] == [7, 8, 9]


def test_ch2_edit_copy_is_pinned():
    p = ROOT / 'scripts/research/ch2_edit.py'
    assert hashlib.sha256(p.read_bytes()).hexdigest() == M.CH2_EDIT_SHA256


# ------------------------------------------------------------------------------------------------ 記録用・excluded_keys
def test_truth_flags():
    out = dict(control_ch2=[dict(key='KA')], add_i=[dict(key='KB')], add_ii=[dict(key='KC')])
    rv = dict(key_gen=['KG'])
    assert M.truth_flags(out, rv, {'KW'}, 'KB') == dict(in_control=False, in_added=True, new=True)
    assert M.truth_flags(out, rv, {'KW'}, 'KC')['new']
    assert not M.truth_flags(out, rv, {'KB'}, 'KB')['new']           # 窓にあれば新しくない
    assert not M.truth_flags(out, rv, set(), 'KA')['new'] and not M.truth_flags(out, rv, set(), 'KG')['new']
    assert M.truth_flags(out, rv, set(), 'KZ') == dict(in_control=False, in_added=False, new=False)


def test_excluded_keys_checked_before_model_and_stops():
    assert M.missing_excluded(['a', 'b', 'c'], {'a', 'c'}) == ['b']
    src = inspect.getsource(M.cmd_count)
    i_check = src.index('excluded_keys_check(S, st)'); i_model = src.index('M2Tools(')
    i_engine = src.index('setup_engine()')
    assert i_check < i_engine < i_model
    assert "raise SystemExit" in src[i_check:i_engine] and "reject_excluded_keys_missing" in src[i_check:i_engine]
    s2 = inspect.getsource(M.excluded_keys_check)
    assert 'st.key' in s2 and 'st.rawkey' in s2 and 'shard_specs()' in s2   # raw と canonical、4 シャードの全照会


def test_leak_queries_removed_from_denominator():
    src = inspect.getsource(M.cmd_count)
    assert "nl = df[df.leak == 0]" in src and "n_sel = int(len(nl)); n_new = int(nl.new.sum())" in src
    assert "n_new * 0.877 / n_sel" in src and "value >= 0.0238" in src


def test_count_calls_load_sel_like_its_signature():
    """count が数えのスクリプト（main）の load_sel を引数の数どおりに呼ぶ（レビュー 1 回目の minor）。"""
    import re
    src = inspect.getsource(M.cmd_count)
    calls = re.findall(r'S\.load_sel\(([^)]*)\)', src)
    assert calls, 'load_sel is not called'
    n_params = len(inspect.signature(S.load_sel).parameters)
    for c in calls:
        n_args = len([x for x in c.split(',') if x.strip()])
        assert n_args <= n_params, (c, n_params)
    assert "(sel.sid.map(S.half) == 'sel').all()" in src


def test_smoke_mode_guards_and_never_judges_truth():
    """--smoke: 既定の出力先・負の値を拒む。正解の判定（truth_flags）は smoke でない側でだけ呼び、smoke の記録は秒・peak・件数だけ。"""
    for argv in (['count', '--smoke', '1'], ['count', '--smoke', '-1', '--out', '/nonexistent/x']):
        with pytest.raises(SystemExit):
            M.main(argv)
    src = inspect.getsource(M.cmd_count)
    i_flag = src.index('truth_flags(')
    assert 'if a.smoke else' in src[src.rindex('fl = ', 0, i_flag):i_flag]
    smoke = src[src.index('if a.smoke:  '):src.index("df.to_csv(out / 'count_per_query.csv'")]
    assert 'return' in smoke and 'new' not in smoke.replace('n_extra', '') and 'in_added' not in smoke
    assert "'smoke_report.json'" in smoke and 'count_report.json' not in smoke
