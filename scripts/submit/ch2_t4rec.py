"""#387 (a): T4 の経路の段（記録だけ）。事前登録 issuecomment-7415162791 (a) と 7415175995 の残りの指摘 3 件。

(T) 凍結の内側セル 37 で、commit run の本体の過程（runner.py）のときだけ `V.run`・`rank_score` を包み、呼ばれた順に
    組（番号・target・spectra・候補の key・CH2 の印・段 3 の点）を積む。組は `V.run` の呼び出しの前に作り、例外のときは
    key を空・点を None にして投げ直す。`rank_score` の値は直前の `V.run` の組に付ける（付けたら組を離す）
(C) セル 39 の末尾の記録の段: 入口で積むのを止め、選んだ分子を CPU fp32 の 2 本目の Engine・V1FE（CH2 のラッパーは付ける、
    記録の包みは付けない）で回し直し、包む前の `rank_score` で点を付けて (T) と比べる。MemAvailable < 6 GB なら飛ばす。
    `CH2_T4REC done|failed|skipped` のどれか 1 行を出す。(C) の物と積んだ list は finally で消して gc する
浮動小数の一致は記録だけで、関門にしない（L36・L42）。このモジュールは numpy と標準ライブラリだけを import する。
"""
import gc
import json
import time

import numpy as np

MAX_CH2_MOLS, HEAD_MOLS, MIN_AVAIL_GB = 80, 40, 6.0
REF_VALUES = dict(run2_t4_check_fz_top1="10454/10469 groups (run2/control/build_report.json t4_check_record_only)",
                  ch2_fz_top1_369="200/200 (issuecomment-7359228062)")


class Recorder:
    def __init__(self):
        self.rows, self.active, self.cur = [], True, None


def wrap_run(V, E, rec):
    """(T) の V1FE のインスタンスの `run` を包む（クラスは変えない。(C) の V1FE には付けない）。"""
    orig = V.run

    def run_rec(spectra, target):
        if not rec.active:
            return orig(spectra, target)
        row = dict(i=len(rec.rows), target=float(target), spectra=spectra, keys=[], ch2=[], score=None)
        rec.rows.append(row)
        rec.cur = None
        E._ch2_last_keys = []
        try:
            out = orig(spectra, target)
        except BaseException:
            row.update(keys=[], ch2=[], score=None)
            raise
        keys = [str(k) for k in out[0].key]
        ch2k = set(getattr(E, '_ch2_last_keys', None) or [])
        row.update(keys=keys, ch2=[k in ch2k for k in keys])
        rec.cur = row
        return out

    run_rec._ch2_rec = True
    V.run = run_rec
    return orig


def wrap_rank_score(fn, rec):
    """戻り値は変えない。積むのは rec.active のときだけ。"""
    def rank_score_rec(X, names):
        s = fn(X, names)
        if rec.active and rec.cur is not None:
            rec.cur['score'] = np.asarray(s, np.float64).copy()
            rec.cur = None
        return s

    rank_score_rec._ch2_rec = True
    rank_score_rec.orig = fn
    return rank_score_rec


def mem_available_gb(path):
    with open(path) as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1024 ** 2
    raise ValueError('MemAvailable not in ' + str(path))


def mol_targets(mols):
    """セル 39 と同じ式の target（nm が無い分子は None）。"""
    out = []
    for mid, sub in mols:
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        out.append((mid, float(np.median(nms)) if len(nms) else None))
    return out


def pair_rows(rows, mols):
    """呼ばれた順と target で積んだ組と分子を対応づける。戻り値 ([(mid, row)], 対応しない分子の数〈nm が無い分子を含む〉)。"""
    mt = mol_targets(mols)
    called = [(mid, t) for mid, t in mt if t is not None]
    pairs = [(mid, r) for (mid, t), r in zip(called, rows) if r['target'] == t]
    return pairs, len(mt) - len(pairs)


def select(pairs, mols):
    """(1) (T) で CH2 の候補が 1 件以上の分子（mols の順の先頭 80）、(2) mols の順の先頭 40 分子（対応しない分子は入らない
    ＝数えて除く）。重なりは 1 回。戻り値 [(mid, row, (1) に入るか)]。"""
    s1 = [p for p in pairs if any(p[1]['ch2'])][:MAX_CH2_MOLS]
    head = {str(mid) for mid, _ in mols[:HEAD_MOLS]}
    s2 = [p for p in pairs if str(p[0]) in head]
    ids1 = {id(p[1]) for p in s1}
    seen, out = set(), []
    for p in s1 + s2:
        if id(p[1]) not in seen:
            seen.add(id(p[1])); out.append((p[0], p[1], id(p[1]) in ids1))
    return out


def dedup_order(keys, score):
    """セル 39 と同じ並び: argsort(-score, stable) で key の初出だけ。戻り値 [(key, 点)]。"""
    seen, out = set(), []
    for i in np.argsort(-np.asarray(score), kind='stable'):
        k = keys[i]
        if k not in seen:
            seen.add(k); out.append((k, float(score[i])))
    return out


def _rankdata(a):
    a = np.asarray(a, np.float64)
    o = np.argsort(a, kind='stable'); r = np.empty(len(a)); r[o] = np.arange(1, len(a) + 1)
    for v in np.unique(a):
        m = a == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(x, y):
    if len(x) < 2:
        return None
    rx, ry = _rankdata(x), _rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def compare(t, c):
    """t・c = dict(keys, ch2, score)。分子ごとの比べ（記録だけ）。"""
    dt, dc = dedup_order(t['keys'], t['score']), dedup_order(c['keys'], c['score'])
    kt, kc = {k for k, _ in dt}, {k for k, _ in dc}
    ht = {k for k, f in zip(t['keys'], t['ch2']) if f}
    hc = {k for k, f in zip(c['keys'], c['ch2']) if f}
    st, sc = dict(dt), dict(dc)
    common = sorted(kt & kc)
    rt = {k: i + 1 for i, (k, _) in enumerate(dt)}
    rc = {k: i + 1 for i, (k, _) in enumerate(dc)}
    return dict(same_keys=kt == kc, only_t=len(kt - kc), only_c=len(kc - kt), same_ch2=ht == hc,
                ch2_only_t=len(ht - hc), ch2_only_c=len(hc - ht),
                top1_same=bool(dt and dc and dt[0][0] == dc[0][0]),
                spearman=spearman([st[k] for k in common], [sc[k] for k in common]), n_common=len(common),
                ch2_rank_t={k: rt[k] for k in sorted(ht) if k in rt}, ch2_rank_c={k: rc[k] for k in sorted(hc) if k in rc})


def summarize(per):
    ok = [p for p in per if 'cmp' in p]
    s1 = [p for p in ok if p['in_ch2_set']]
    sp = [p['cmp']['spearman'] for p in ok if p['cmp']['spearman'] is not None]
    rate = lambda xs: (sum(p['cmp']['top1_same'] for p in xs), len(xs))
    return dict(top1_same_all=rate(ok), top1_same_ch2_set=rate(s1),
                spearman_median=float(np.median(sp)) if sp else None, spearman_min=float(np.min(sp)) if sp else None,
                n_keyset_differs=sum(not p['cmp']['same_keys'] for p in ok),
                n_ch2_keyset_differs=sum(not p['cmp']['same_ch2'] for p in ok))


def record_stage(rec, mols, build_c, rank_score_orig, feat_names, out_path, meminfo='/proc/meminfo',
                 min_gb=MIN_AVAIL_GB, log=print):
    """セル 39 の末尾。提出のファイル・BASE には触らない。必ず CH2_T4REC の 1 行を出す（例外は外へ出さない）。"""
    rec.active = False                      # 入口で積むのを止める（後段のセルが rank_score を呼んでも積まない）
    rec.cur = None
    t0 = time.time()
    objs = None
    try:
        avail = mem_available_gb(meminfo)
        if avail < min_gb:
            log(f'CH2_T4REC skipped mem {avail:.2f}', flush=True)
            return dict(status='skipped', mem_gb=avail)
        n_rows = len(rec.rows)
        pairs, n_unmatched = pair_rows(rec.rows, mols)
        sel = select(pairs, mols)
        objs = build_c()
        Vc, Ec = objs['V'], objs['E']
        assert getattr(Ec.generate, '__name__', '') == 'generate_ch2', ('(C) engine lacks the CH2 wrapper', Ec.generate)
        assert not getattr(Vc.run, '_ch2_rec', False), '(C) V1FE must not carry the record wrapper'
        per, n_excl_t, n_err_c = [], 0, 0
        for mid, r, in1 in sel:
            d = dict(molecule_id=str(mid), call=r['i'], in_ch2_set=in1, n_t=len(r['keys']), n_ch2_t=int(sum(r['ch2'])))
            if r['score'] is None:
                n_excl_t += 1; d['excluded'] = 't_no_score'; per.append(d); continue
            try:
                Ec._ch2_last_keys = []
                C, X, F, names, _info = Vc.run(r['spectra'], r['target'])
                kc = [str(k) for k in C.key]
                if not len(kc):
                    raise ValueError('no candidates on the CPU path')
                sc = np.asarray(rank_score_orig(np.concatenate([X, F], 1), list(feat_names) + list(names)), np.float64)
                hk = set(getattr(Ec, '_ch2_last_keys', None) or [])
                d['cmp'] = compare(r, dict(keys=kc, ch2=[k in hk for k in kc], score=sc))
            except Exception as e:
                n_err_c += 1; d['excluded'] = 'c_' + type(e).__name__
            per.append(d)
            assert len(rec.rows) == n_rows, 'the CPU rerun added rows to the T4 list'
        secs = time.time() - t0
        rep = dict(status='done', secs=round(secs, 1), mem_gb=round(avail, 2), n_rows_t=n_rows, n_unmatched=n_unmatched,
                   n_selected=len(sel), n_ch2_set=sum(x[2] for x in sel), n_excluded_t=n_excl_t, n_error_c=n_err_c,
                   summary=summarize(per), reference=REF_VALUES, per_molecule=per)
        with open(out_path, 'w') as f:
            json.dump(rep, f)
        log(f'CH2_T4REC done {len(sel)} secs {secs:.1f}', flush=True)
        return dict(status='done', n=len(sel), secs=secs)
    except Exception as e:
        secs = time.time() - t0
        log(f'CH2_T4REC failed {type(e).__name__} secs {secs:.1f}', flush=True)
        return dict(status='failed', error=repr(e)[:300], secs=secs)
    finally:
        if objs is not None:
            objs.clear()
        objs = Vc = Ec = None
        rec.rows.clear()
        rec.cur = None
        gc.collect()
