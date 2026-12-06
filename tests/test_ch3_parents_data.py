"""Issue #392 CH3: ctx の記録（k0 shard 0 c000）で ch3_parents.py の漏れの assert とテストを確かめる（ローカルだけ）。

CH3_DATA_TESTS=1、PYTHONHASHSEED=0、PYTHONPATH=<pollers>/s1local/rdkit202603（kernel の RDKit 2026.03.3）で走らせる。
データが無い（CI）か CH3_DATA_TESTS が無いときは skip する。正解は「候補の key に正解があるか」の記録の関数にしか渡さない。
"""
import copy
import importlib.util
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
POLL = Path.home() / '.hermes/profiles/massspec/workspace/casmi_daily/pollers'
pytestmark = pytest.mark.skipif(not (os.environ.get('CH3_DATA_TESTS') == '1' and (POLL / 's1local/a/work').exists()),
                                reason='ローカルのデータが要る（CH3_DATA_TESTS=1）')
spec = importlib.util.spec_from_file_location('ch3p_data', ROOT / 'scripts/research/ch3_parents.py')
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
QROWS = Path(os.environ.get('TMPDIR', '/tmp')) / 'ch3_test_c000_query_rows.parquet'


@pytest.fixture(scope='module')
def W():
    S = M.load_sel_module()
    C = S.load_c3(); st = S.structs(C)
    R = M.setup_engine()
    X = M.M2Tools(S, st, R['E'], R['L'], R['cfg'], R['spmod'], R['merge_spectra'], lazy=True)
    return dict(S=S, st=st, R=R, X=X, amap=S.alias_sets(st.key.values))


@pytest.fixture(scope='module')
def data(W):
    import glob
    import pandas as pd
    shard, meta_p, glob_p = M.shard_specs()[0]
    ctx0 = sorted(glob.glob(glob_p))[0]
    meta = pd.read_parquet(meta_p)
    mi = {(int(r.shard), int(r.gid)): r for r in meta.itertuples(index=False)}
    recs = pickle.load(open(ctx0, 'rb'))
    R = W['R']; P = R['P']; ctx = R['ctx']
    # c000 の c3 には枠の残る記録が無いので、選ぶ半分（sha256(str(sid)) が偶数）の c3 で枠の残る記録を次の ctx から 2 件足す
    extra_c3 = []
    for f in sorted(glob.glob(glob_p))[1:]:
        for rec in pickle.load(open(f, 'rb')):
            m = mi[(int(rec['shard']), int(rec['gid']))]
            if (m.regime == 'c3' and W['S'].half(int(m.sid)) == 'sel'
                    and len(M.parents_of(M.rec_view(rec), R['cfg'])) < R['cfg'].gen_n_analog):
                extra_c3.append(rec)
            if len(extra_c3) == 2:
                break
        if len(extra_c3) == 2:
            break
    recs = list(recs) + extra_c3
    rows = []
    for rec in recs:
        m = mi[(int(rec['shard']), int(rec['gid']))]
        sid = int(m.sid)
        if m.regime == 'c3' and W['S'].half(sid) != 'sel':      # 確かめる半分の c3 照会には触れない（c1・c2 はそのまま）
            continue
        q = dict(sid=sid, regime=str(m.regime), qlib=int(m.qlib), truth_pid=int(P.key2pid[ctx.skey[sid]]))
        rows.append((rec, m, q, ctx.args(q)))
    need = np.unique(np.concatenate([np.asarray(m.qidx, np.int64) for _, m, _, _ in rows]))
    if not QROWS.exists() or not set(need) <= set(pd.read_parquet(QROWS, columns=['row']).row):
        sys.path.insert(0, str(POLL / 's3ownsc/src/scripts/train'))
        import ownsc_build as OB
        OB.extract_query_rows(W['S'].TRAIN, need, QROWS)
    qrows = pd.read_parquet(QROWS).set_index('row', drop=False)
    assert set(need) <= set(qrows.index)
    return meta, rows, qrows, ctx0


def m2_call(W, rec, m, q, args, qrows):
    """照会の記録から正解のラベルを使わない入力だけを取り出して M2 の関数を呼ぶ（alias は c3 だけ、マスクは args のまま）。"""
    R, X = W['R'], W['X']
    qidx = np.asarray(m.qidx, np.int64)
    alias = W['amap'][W['st'].key.values[q['sid']]] if q['regime'] == 'c3' else set()
    return M.m2_list_and_gen_sim(X.qspec_of(qrows, qidx), R['ctx'].spectra(qidx), float(m.target), args['exclude'],
                                 args['exclude_sid'], args['exclude_lib'], alias, rec['an_sid'], X), alias


def gen_call(W, rec, m, args, m2, gsim):
    R = W['R']
    return M.gen_ch3(M.rec_view(rec), m2, gsim, float(m.target), args['drop_pid'], R['P'], R['cfg'], R['ch2'], R['L'],
                     R['tfp'], R['chem'], R['fragmod'], R['derive_fn'])


def test_sid_space_matches_library_structs(W):
    M.assert_sid_space(W['st'], W['R']['L'])


def test_excluded_keys_cover_all_cv_queries(W):
    ek = M.excluded_keys_check(W['S'], W['st'])
    assert ek['n_cv_queries'] == 10469 and ek['by_regime'] == {'c1': 2251, 'c2': 4691, 'c3': 3527}
    assert ek['n_missing'] == 0, ek


def test_derive_path_reproduces_ctx_existing_generation(W, data):
    """(i) の受け入れの関数を対照の親 P0 に当てると、ctx の既存の生成（key・combo・raw・親・gen_tan）がそのまま出る。"""
    R = W['R']; _, rows, _, _ = data
    n = {'c1': 0, 'c2': 0, 'c3': 0}
    for rec, m, q, args in rows:
        if int(rec['n_gen']) == 0 or n[q['regime']] >= 10:
            continue
        R['H']._COMBO.clear()
        rv = M.rec_view(rec)
        p0 = M.parents_of(rv, R['cfg'])
        an = [int(s) for s in rec['an_sid']]
        wk, _, _ = M.exclude_parts(dict(an_sid=[], an_sim=[], key_gen=[]), float(m.target), args['drop_pid'], R['P'], R['cfg'])
        got = M.derived_from_parents(p0, [float(rec['an_sim'][an.index(s)]) for s in p0], float(m.target), R['P'], R['cfg'],
                                     R['L'], R['tfp'], R['chem'], R['fragmod'], R['derive_fn'], wk, R['cfg'].gen_max_total)
        assert [x['key'] for x in got] == list(rec['key_gen']), (q['regime'], m.gid)
        assert [x['combo'] for x in got] == list(rec['combo_gen'])
        assert [x['raw'] for x in got] == list(rec['raw_gen'])
        assert [x['parent'] for x in got] == [int(v) for v in rec['parent_gen']]
        assert np.array_equal(np.array([x['tan'] for x in got], np.float32), np.asarray(rec['gen_tan'], np.float32))
        n[q['regime']] += 1
    assert all(v >= 1 for v in n.values()), n


def test_control_ch2_equals_stage3_gen_ch2(W, data):
    sys.path.insert(0, str(POLL / 'c3stage3'))
    import stage3_ch2 as S3
    R = W['R']; _, rows, _, _ = data
    k = 0
    for rec, m, q, args in rows:
        a, _ = S3.gen_ch2(S3.rec_view(rec), float(m.target), args['drop_pid'], R['P'], R['cfg'], R['ch2'], R['L'], R['tfp'],
                          R['chem'], R['fragmod'])
        out, _ = gen_call(W, rec, m, args, [], {})
        assert M.cand_bytes(out['control_ch2']) == M.cand_bytes(a), m.gid
        k += bool(a)
    assert k >= 1


class _Stop(Exception):
    pass


def test_3_exclude_matches_engine_window(W, data):
    from casmi.engine import Engine
    R = W['R']; _, rows, _, _ = data
    E = Engine(R['L'], R['P'], R['tfp'], R['cfg'], None, verbose=False)
    n = {'c1': 0, 'c2': 0, 'c3': 0}
    for rec, m, q, args in rows:
        if len(rec['an_sid']) == 0 or n[q['regime']] >= 25:
            continue
        an = [(int(s), float(v), float(sh), bool(npf)) for s, v, sh, npf in
              zip(rec['an_sid'], rec['an_sim'], rec['an_shift'], rec['an_np'])]
        cap = {}
        E.analogs = lambda *a_, **k_: an

        def g(analogs, target, exclude_keys):
            cap['ex'] = set(exclude_keys); raise _Stop()
        E.generate = g
        try:
            E.run(R['ctx'].spectra(np.asarray(m.qidx, np.int64)), float(m.target), **args)
        except _Stop:
            pass
        wk, gk, _ = M.exclude_parts(M.rec_view(rec), float(m.target), args['drop_pid'], R['P'], R['cfg'])
        assert cap['ex'] == wk and gk == set(rec['key_gen'])
        n[q['regime']] += 1
    assert all(v >= 1 for v in n.values()), n


def pick(rows, W, data):
    """regime ごとに、枠が残り足した親がある記録を先に（無ければ枠が残る記録）、最大 6 件。"""
    out = {}
    for reg in ('c1', 'c2', 'c3'):
        sub = [r for r in rows if r[2]['regime'] == reg and len(M.parents_of(M.rec_view(r[0]), W['R']['cfg'])) < 6]
        out[reg] = sub[:6] or [r for r in rows if r[2]['regime'] == reg][:2]   # 枠の残る記録が無い regime は先頭 2 件
        assert out[reg], reg
    return out


def test_2_label_change_bit_identical_both_functions(W, data):
    """マスク（args）と別名の集合を固定し、正解のラベルだけを変えても、M2 の一覧と点・足す候補がビット単位で同じ（c1・c2・c3）。"""
    _, rows, qrows, _ = data
    sel = pick(rows, W, data)
    n_extra = {'c1': 0, 'c2': 0, 'c3': 0}
    for reg, lst in sel.items():
        for rec, m, q, args in lst:
            (m2a, gsa, ia), alias = m2_call(W, rec, m, q, args, qrows)
            oa, xa = gen_call(W, rec, m, args, m2a, gsa)
            M.truth_flags(oa, M.rec_view(rec), set(), W['R']['ctx'].skey[q['sid']])   # 記録の関数を間に呼んでも
            rec2 = copy.deepcopy(rec); rec2.update(truth_key='ZZZZZZZZZZZZZZ', truth_pid=123, raw_truth=True)
            mm = m._replace(sid=(int(m.sid) + 1) % len(W['st']), has_truth=1 - int(m.has_truth))
            q2 = dict(q, sid=int(mm.sid))
            qidx = np.asarray(mm.qidx, np.int64)
            m2b, gsb, ib = M.m2_list_and_gen_sim(W['X'].qspec_of(qrows, qidx), W['R']['ctx'].spectra(qidx), float(mm.target),
                                                 args['exclude'], args['exclude_sid'], args['exclude_lib'], alias,
                                                 rec2['an_sid'], W['X'])
            ob, xb = gen_call(W, rec2, mm, args, m2b, gsb)
            assert m2a == m2b and ia == ib, (reg, m.gid)
            assert {k: np.float64(v).tobytes() for k, v in gsa.items()} == {k: np.float64(v).tobytes() for k, v in gsb.items()}
            for part in ('control_ch2', 'add_i', 'add_ii'):
                assert M.cand_bytes(oa[part]) == M.cand_bytes(ob[part]), (reg, m.gid, part)
            assert xa == xb and q2['sid'] != q['sid']
            n_extra[reg] += len(oa['extra']) > 0
    assert n_extra['c3'] >= 1 and sum(n_extra.values()) >= 2, n_extra   # 足した親のある記録で確かめている


def test_4_6_every_query_counts_frags_and_full_p0(W, data):
    """1 ctx の全記録で 2 関数を呼び、regime 別の数が rows の meta と一致（3f (4)）、足した候補の frags が None でない（3f (6)）、
    |P0| = 6 の照会では何も足さない。"""
    meta, rows, qrows, _ = data
    called = {'c1': 0, 'c2': 0, 'c3': 0}
    n_full = 0
    for rec, m, q, args in rows:
        (m2, gs, _), _ = m2_call(W, rec, m, q, args, qrows)
        out, info = gen_call(W, rec, m, args, m2, gs)
        called[q['regime']] += 1
        for part in ('control_ch2', 'add_i', 'add_ii'):
            assert all(x['frags'] is not None for x in out[part])
        if info['n_p0'] == W['R']['cfg'].gen_n_analog:
            assert out['extra'] == [] and out['add_i'] == [] and out['add_ii'] == []
            n_full += 1
        assert all(len(set(x['key'] for x in out[p])) == len(out[p]) for p in ('add_i', 'add_ii'))
        keys_all = [x['key'] for x in out['control_ch2'] + out['add_i'] + out['add_ii']] + list(rec['key_gen'])
        assert len(keys_all) == len(set(keys_all))                  # 重複除去（key_gen・対照の CH2・(i)・(ii) の間）
    mg = meta[meta.gid.isin([int(r[1].gid) for r in rows])]       # rows（選ぶ半分の c3 に絞った後）の meta と一致
    assert called == {r: int((mg.regime == r).sum()) for r in called}
    assert n_full >= 1
