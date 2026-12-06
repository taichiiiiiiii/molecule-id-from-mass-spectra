#!/usr/bin/env python3
"""#317 段 1 のローカル（MPS）測定の判定（12/02 朝 項目 1）。規則は測定の前に #317 issuecomment-7324571461 に書いたもの。

  python scripts/train/s1local_judge.py --ref-npz <k0 rows_0.npz> --ref-meta <k0 rows_0_meta.parquet> \
      --ref-ctx <k0 ctx_s0_c000.pkl> --new-dir <root>/work/analysis/v1fe/sim1x --spec-meta <spec_meta.parquet> \
      --split <split.parquet> --stage1-log <runs/<tag>/stage1.log> --run-report <runs/<tag>/report.json> --start <ISO 時刻>

比べる範囲: シャード 0 の最初の 40 構造（k0 の gid 0〜199）。同点の群（merged ビューの付加イオンが同点）は記録だけ。
  (i)  同点でない群で meta の列・y・g・候補のキーの集合・整数の列 11 本が完全一致
  (ii) 同点でない群で L29 の 8 列を除く 86 列それぞれ、許容の外（|a−b| > 1e-3 + 1e-3·|a|）の割合 ≤ 1%
  (iv) 同点でない群で fz の 1 位の候補（キー）の一致率 ≥ 95%
  時間: r = t_local(40 構造) ÷ 1,160 s、S = r × 11,349 s。(iii) は timetable() の版 2 の段 1・段 2 の終わり ≤ 12/07 12:00 JST
  メモリ: footprint のピーク ≤ 20×10⁹ B
numpy・pandas は関数の中で import する。
"""
import argparse
import datetime as dt
import glob
import json
import pickle
import re
import sys
from collections import Counter

# ---- 規則の定数（#317 issuecomment-7324571461）----
SIM_FOLDS = ("np", "nplib", "syn", "plusk")
NSHARD = 6
N_STRUCTS = 40
RTOL = 1e-3
ATOL = 1e-3
MAX_FRAC = 0.01
TOP1_MIN = 0.95
FOOTPRINT_MAX = 20 * 10 ** 9
L29_COLS = ("fz", "fz_merged", "fz_single", "el_sum", "ap_sum", "fz_grp_gap", "fz_grp_ent", "mean_tan")
INT_COLS = ("mass_ppm", "n_heavy", "fp_bits", "target_mass", "is_gen", "n_cand", "n_query",
            "n_pos", "n_neg", "gen_steps", "n_gen")
META_EXACT = ("gid", "sid", "fold", "src", "regime", "qlib", "ppm", "target", "seed", "n_query", "n_cand",
              "has_truth", "truth_gen", "n_gen")
META_RECORD = ("lib_max", "top_sim", "fzmax")
MAX_QUERY_SPECTRA = 16          # engine.py EngineConfig.max_query_spectra（#318 99734ee と同じ）
# 時間
K0_FIRST40_S = 1160.0           # pollers/out_317k0/res/out/sim1_stdout_s0.log 8 行目
K0_SHARD_S = 11349.0            # k0 の 2 シャードの大きい方（sim1_stdout_s0.log の最後の行）
K0_STAGE2_S = 1020.6            # k0 stage1_report.json stage2.wall_s（1 カーネル = 2 シャード分）
OWNSC_H = 1.2                   # #352 ownsc の k0・k1（約 0.57 h × 2）
S3CV_H = 0.25 + 1.03            # #339 の手元の見込み（段 3 約 0.25 h・CV 約 1.03 h、未測定）
DEADLINE = "2026-12-07T12:00:00+09:00"
JST = dt.timezone(dt.timedelta(hours=9))


# ---- #318 99734ee scripts/train/v4b_retrain.py から 1 文字も変えずに写した（ここから） ----
def tied_merged_adduct_groups(meta, spec_meta, max_q=MAX_QUERY_SPECTRA):
    """段 1 の群（meta の 1 行 = 1 群）のうち、merged ビューの付加イオンが同点になる群。

    meta: rows_*_meta.parquet（gid, sid, qidx）。spec_meta: casmi26-spec-cache の spec_meta.parquet
    （sid, mode, adduct_ix。index が qidx の行番号。RangeIndex のまま読めば位置と同じ）。
    engine.py と同じく照会スペクトルの先頭 max_q 本を極性（mode 1 / -1）ごとに分け、adduct_ix の数の最大が
    2 つ以上で並ぶ極性があれば同点（adduct は ADDUCT_LIST[adduct_ix] なので数え方は同じ）。
    戻り値: {gid: 組のキー}。キーは '+1:0,4' のように極性と並んだ adduct_ix（両極性なら '|' でつなぐ）。gid の昇順。
    """
    import numpy as np
    from collections import Counter
    ids = spec_meta.index
    sid_a = spec_meta["sid"].to_numpy()
    mode_a = spec_meta["mode"].to_numpy()
    adi_a = spec_meta["adduct_ix"].to_numpy()
    out = {}
    for r in meta.itertuples(index=False):
        q = [int(i) for i in list(r.qidx)[:max_q]]
        pos = ids.get_indexer(q)
        assert (pos >= 0).all(), ("qidx not in spec_meta", int(r.gid))
        assert (sid_a[pos] == int(r.sid)).all(), ("qidx sid mismatch", int(r.gid))
        key = []
        for md in (1, -1):
            al = [int(a) for a, m in zip(adi_a[pos], mode_a[pos]) if int(m) == md]
            if not al:
                continue
            c = Counter(al)
            best = max(c.values())
            tied = sorted(k for k, v in c.items() if v == best)
            if len(tied) > 1:
                key.append(f"{'+' if md > 0 else '-'}1:" + ",".join(map(str, tied)))
        if key:
            out[int(r.gid)] = "|".join(key)
    return dict(sorted(out.items()))
# ---- 写した部分（ここまで） ----


def first_sids(split, folds=SIM_FOLDS, shard=0, nshard=NSHARD, n=N_STRUCTS):
    """simulate_v1ctx.py 146〜149 行と同じ選び方（fold で選んで昇順 → [shard::nshard] → [:n]）。"""
    import numpy as np
    s = np.sort(split[split.fold.isin(list(folds))].sid.values)
    return [int(x) for x in s[shard::nshard][:n]]


def cand_keys(rec):
    """ctx の 1 群 → 候補のキーの並び（rows の行の順）。pid ≥ 0 はプール、−1 は生成で key_gen を順に。"""
    pid = [int(p) for p in rec["pid"]]
    kg = list(rec["key_gen"])
    out, k = [], 0
    for p in pid:
        if p >= 0:
            out.append(f"p{p}")
        else:
            out.append(f"g:{kg[k]}")
            k += 1
    assert k == len(kg), (k, len(kg))
    assert len(out) == int(rec["n_cand"]), (len(out), rec["n_cand"])
    return out


def load_ctx(paths, gids=None):
    """ctx の pkl（複数）→ {gid: dict(keys, z_s, z_m)}。"""
    out = {}
    for p in paths:
        with open(p, "rb") as fh:
            recs = pickle.load(fh)
        for r in recs:
            g = int(r["gid"])
            if gids is not None and g not in gids:
                continue
            out[g] = dict(keys=cand_keys(r), z_s=r.get("z_s"), z_m=r.get("z_m"))
    return out


def load_rows(npz_path, meta_path):
    import numpy as np
    import pandas as pd
    with np.load(npz_path, allow_pickle=True) as z:
        d = dict(X=z["X"], y=z["y"], g=z["g"], features=[str(f) for f in z["features"]])
    d["meta"] = pd.read_parquet(meta_path)
    return d


def subset(d, gids):
    import numpy as np
    m = np.isin(d["g"], np.array(sorted(gids), dtype=d["g"].dtype))
    meta = d["meta"][d["meta"].gid.isin(list(gids))].reset_index(drop=True)
    return dict(X=d["X"][m], y=d["y"][m], g=d["g"][m], features=d["features"], meta=meta)


def diff_mask(a32, b32, rtol=RTOL, atol=ATOL):
    """許容の外のセル（a = k0）。片方だけ NaN・inf、符号の違う inf も外れ。両方が同じ NaN・inf は外れにしない。"""
    import numpy as np
    a = a32.astype(np.float64)
    b = b32.astype(np.float64)
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
        bad = d > atol + rtol * np.abs(a)
    same_nf = (np.isnan(a) & np.isnan(b)) | (np.isinf(a) & (a == b))
    bad |= ~np.isfinite(d) & ~same_nf
    return bad


def _meta_eq(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return (a == b) or (a != a and b != b)
        except Exception:
            return False
    return a == b


def compare(ref, new, ref_ctx, new_ctx, tied):
    """規則の (i)(ii)(iv) と記録。ref/new は subset 済み（gid 0〜199）。tied: {gid: 組のキー}。"""
    import numpy as np
    out = dict(rtol=RTOL, atol=ATOL, max_frac=MAX_FRAC, top1_min=TOP1_MIN, n_tied=len(tied), tied=tied)
    F = ref["features"]
    out["features_equal"] = F == new["features"]
    gids = sorted(int(u) for u in ref["meta"].gid)
    out["n_groups_ref"] = len(gids)
    out["n_groups_new"] = int(new["meta"].gid.nunique())
    out["gids_equal"] = gids == sorted(int(u) for u in new["meta"].gid)
    untied = [u for u in gids if u not in tied]
    out["n_untied"] = len(untied)
    mr = ref["meta"].set_index("gid")
    mn = new["meta"].set_index("gid")
    per = dict(meta_bad=[], qidx_bad=[], y_bad=[], keyset_bad=[], order_differs=[], int_bad={}, missing=[],
               tied_keyset_bad=[], meta_record_diff={c: [] for c in META_RECORD + ("t_query",)})
    rows_ref, rows_new, rows_g, rows_tied = [], [], [], []
    top1 = dict(n=0, agree=0, disagree=[])
    zrec = dict(z_s=0.0, z_m=0.0)
    jf = {f: j for j, f in enumerate(F)}
    for u in gids:
        if u not in mn.index or u not in new_ctx or u not in ref_ctx:
            per["missing"].append(u)
            continue
        is_t = u in tied
        a, b = mr.loc[u], mn.loc[u]
        for c in META_RECORD + ("t_query",):
            if c in a and c in b and not _meta_eq(a[c], b[c]):
                per["meta_record_diff"][c].append([u, float(a[c]), float(b[c])])
        if not is_t:
            bad = [c for c in META_EXACT if c != "gid" and not _meta_eq(a[c], b[c])]
            if bad:
                per["meta_bad"].append([u, bad])
            if [int(x) for x in a["qidx"]] != [int(x) for x in b["qidx"]]:
                per["qidx_bad"].append(u)
        ka, kb = ref_ctx[u]["keys"], new_ctx[u]["keys"]
        ra = np.flatnonzero(ref["g"] == u)
        rb = np.flatnonzero(new["g"] == u)
        if set(ka) != set(kb) or len(ka) != len(kb) or len(ra) != len(ka) or len(rb) != len(kb):
            per["tied_keyset_bad" if is_t else "keyset_bad"].append(u)
            continue
        if ka != kb:
            per["order_differs"].append(u)
        pos_b = {k: i for i, k in enumerate(kb)}
        ib = rb[[pos_b[k] for k in ka]]          # new の行を ref の候補の順に並べる
        if not is_t:
            if not np.array_equal(ref["y"][ra], new["y"][ib]):
                per["y_bad"].append(u)
            for c in INT_COLS:
                j = jf[c]
                if not np.array_equal(ref["X"][ra, j], new["X"][ib, j], equal_nan=True):
                    per["int_bad"].setdefault(c, []).append(u)
            jz = jf["fz"]
            xa, xb = ref["X"][ra, jz], new["X"][ib, jz]
            fa, fb = bool(np.isfinite(xa).any()), bool(np.isfinite(xb).any())
            if fa or fb:
                top1["n"] += 1
                if fa and fb and int(np.nanargmax(xa)) == int(np.nanargmax(xb)):
                    top1["agree"] += 1
                else:
                    top1["disagree"].append(u)
        for nm in ("z_s", "z_m"):
            za, zb = ref_ctx[u][nm], new_ctx[u][nm]
            if za is not None and zb is not None and np.shape(za) == np.shape(zb) and np.size(za):
                zrec[nm] = max(zrec[nm], float(np.nanmax(np.abs(np.asarray(za, np.float64) - np.asarray(zb, np.float64)))))
        rows_ref.append(ra)
        rows_new.append(ib)
        rows_g.append(np.full(len(ra), u))
        rows_tied.append(np.full(len(ra), is_t))
    out["per_group"] = per
    ia = np.concatenate(rows_ref) if rows_ref else np.zeros(0, int)
    ib = np.concatenate(rows_new) if rows_new else np.zeros(0, int)
    tt = np.concatenate(rows_tied) if rows_tied else np.zeros(0, bool)
    Xa, Xb = ref["X"][ia], new["X"][ib]
    bad = diff_mask(Xa, Xb)
    res = {}
    for name, rows in (("untied", ~tt), ("tied", tt)):
        b = bad[rows]
        frac = b.mean(0) if rows.any() else np.zeros(len(F))
        res[name] = dict(n_rows=int(rows.sum()), n_cells_out=int(b.sum()), _frac=frac,
                         frac_by_col={F[j]: round(float(frac[j]), 6) for j in range(len(F)) if frac[j] > 0},
                         bit_identical=bool((Xa[rows] == Xb[rows]).all()) if rows.any() else True)
    judged = [f for f in F if f not in L29_COLS]
    fu = res["untied"]["frac_by_col"]
    fraw = res["untied"].pop("_frac")
    res["tied"].pop("_frac")
    over = [f for f in judged if float(fraw[F.index(f)]) > MAX_FRAC]
    res["untied"]["n_cols_judged"] = len(judged)
    res["untied"]["cols_over_judged"] = over
    res["untied"]["l29_frac"] = {f: fu.get(f, 0.0) for f in L29_COLS}
    out.update(res)
    out["X_nonfinite"] = dict(ref=int((~np.isfinite(Xa)).sum()), new=int((~np.isfinite(Xb)).sum()))
    out["top1_fz_untied"] = dict(n=top1["n"], agree=top1["agree"], frac=(top1["agree"] / top1["n"]) if top1["n"] else None,
                                 disagree=top1["disagree"])
    out["ctx_views_max_abs_diff"] = zrec
    j_i = bool(out["features_equal"] and out["gids_equal"] and not per["missing"] and not per["meta_bad"]
               and not per["qidx_bad"] and not per["y_bad"] and not per["keyset_bad"] and not per["int_bad"])
    j_ii = bool(len(judged) == 86 and not over and not per["missing"])
    j_iv = bool(top1["n"] > 0 and top1["agree"] / top1["n"] >= TOP1_MIN)
    out["judge"] = dict(i_exact=j_i, ii_cols=j_ii, iv_top1=j_iv)
    return out


_PROG = re.compile(r"shard (\d+): (\d+)/(\d+) structs, (\d+) queries, (\d+)s")


def local_seconds(log_text, n=N_STRUCTS):
    """段 1 の進み具合の行「n/n structs, Q queries, Ts」の T（k0 の 1,160 s と同じ定義）。"""
    hit = None
    for ln in log_text.splitlines():
        m = _PROG.search(ln)
        if m and int(m.group(2)) == n:
            hit = dict(structs=n, of=int(m.group(3)), queries=int(m.group(4)), seconds=float(m.group(5)))
    return hit


def timetable(r, start, slow=1.0, stage2_mult=1.0):
    """重いジョブを 1 本ずつ隙間なく並べた開始と終わり（推定）。slow: Mac が混んだときの倍率（1/3 の速さ = 3.0）。
    S = r × 11,349 s × slow。段 2 は 1 カーネル（2 シャード）1,021 s × stage2_mult（× slow）。"""
    S = r * K0_SHARD_S * slow
    s2 = K0_STAGE2_S * stage2_mult * slow
    items = [("ownsc k0・k1（#352）", OWNSC_H * 3600 * slow)]
    items += [(f"版 1 k2 段 1 シャード {s}", S) for s in (4, 5)]
    items += [(f"版 2 段 1 シャード {s}", S) for s in range(6)]
    items += [("段 2 版 1 k2", s2)] + [(f"段 2 版 2 k{k}", s2) for k in range(3)]
    items += [("段 3・CV 版 1（#339 の見込み）", S3CV_H * 3600 * slow)]
    t = start
    out = []
    for name, sec in items:
        e = t + dt.timedelta(seconds=sec)
        out.append(dict(item=name, start=t.isoformat(timespec="minutes"), end=e.isoformat(timespec="minutes"),
                        hours=round(sec / 3600, 2)))
        t = e
    v2_end = dt.datetime.fromisoformat([x for x in out if x["item"] == "段 2 版 2 k2"][0]["end"])
    k2_end = dt.datetime.fromisoformat([x for x in out if x["item"] == "段 2 版 1 k2"][0]["end"])
    dl = dt.datetime.fromisoformat(DEADLINE)
    return dict(r=r, slow=slow, stage2_mult=stage2_mult, shard_h=round(S / 3600, 2), items=out,
                v2_stage12_end=v2_end.isoformat(timespec="minutes"), deadline=DEADLINE, iii=bool(v2_end <= dl),
                k2_stage12_end=k2_end.isoformat(timespec="minutes"), k2_fits=bool(k2_end <= dl))


def timetable_k2only(r, start, slow=1.0, stage2_mult=1.0):
    """(iii) が偽のときの代わり: 版 2 を外して ownsc → k2 の 2 シャード → k2 の段 2 → 段 3・CV。"""
    S = r * K0_SHARD_S * slow
    items = [("ownsc k0・k1（#352）", OWNSC_H * 3600 * slow), ("版 1 k2 段 1 シャード 4", S), ("版 1 k2 段 1 シャード 5", S),
             ("段 2 版 1 k2", K0_STAGE2_S * stage2_mult * slow), ("段 3・CV 版 1（#339 の見込み）", S3CV_H * 3600 * slow)]
    t = start
    out = []
    for name, sec in items:
        e = t + dt.timedelta(seconds=sec)
        out.append(dict(item=name, start=t.isoformat(timespec="minutes"), end=e.isoformat(timespec="minutes"),
                        hours=round(sec / 3600, 2)))
        t = e
    k2_end = dt.datetime.fromisoformat(out[3]["end"])
    return dict(items=out, k2_stage12_end=out[3]["end"], k2_fits=bool(k2_end <= dt.datetime.fromisoformat(DEADLINE)))


def judge(cmp, secs, fp_peak, start):
    r = secs["seconds"] / K0_FIRST40_S if secs else None
    tt = {}
    if r is not None:
        for slow in (1.0, 3.0):
            for m in (1.0, 3.0):
                tt[f"slow{slow:g}_s2x{m:g}"] = timetable(r, start, slow, m)
                tt[f"k2only_slow{slow:g}_s2x{m:g}"] = timetable_k2only(r, start, slow, m)
    iii = bool(tt) and tt["slow1_s2x1"]["iii"] and tt["slow1_s2x3"]["iii"]
    mem = fp_peak is not None and fp_peak <= FOOTPRINT_MAX
    j = dict(cmp["judge"], iii_time=iii, memory=bool(mem))
    return dict(r=r, t_local=secs, shard_est_s=(r * K0_SHARD_S) if r else None, timetables=tt, footprint_peak=fp_peak,
                judge=j, ok=bool(all(j.values())))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("ref-npz", "ref-meta", "ref-ctx", "new-dir", "spec-meta", "split", "stage1-log", "run-report", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--start", required=True, help="時刻表の開始（ISO、JST）")
    a = ap.parse_args(argv)
    import pandas as pd
    split = pd.read_parquet(a.split, columns=["sid", "fold"])
    sids = first_sids(split)
    ref_all = load_rows(a.ref_npz, a.ref_meta)
    gids = set(int(u) for u in ref_all["meta"][ref_all["meta"].sid.isin(sids)].gid)
    assert gids == set(range(len(gids))), "k0 の最初の 40 構造は gid 0 から連続のはず"
    ref = subset(ref_all, gids)
    new = load_rows(f"{a.new_dir}/rows_0.npz", f"{a.new_dir}/rows_0_meta.parquet")
    assert set(int(s) for s in new["meta"].sid) <= set(sids)
    ref_ctx = load_ctx([a.ref_ctx], gids)
    new_ctx = load_ctx(sorted(glob.glob(f"{a.new_dir}/ctx/ctx_s0_c*.pkl")))
    spec_meta = pd.read_parquet(a.spec_meta, columns=["sid", "mode", "adduct_ix"])
    tied = tied_merged_adduct_groups(ref["meta"], spec_meta)
    tied_new = tied_merged_adduct_groups(new["meta"], spec_meta)
    cmp = compare(ref, new, ref_ctx, new_ctx, tied)
    cmp["tied_new_equal"] = tied_new == tied
    secs = local_seconds(open(a.stage1_log, errors="replace").read())
    rep = json.load(open(a.run_report))
    start = dt.datetime.fromisoformat(a.start)
    if start.tzinfo is None:
        start = start.replace(tzinfo=JST)
    fp = rep.get("footprint_peak_max") or max(rep.get("footprint_peak") or 0, rep.get("time_peak_footprint") or 0) or None
    j = judge(cmp, secs, fp, start)
    out = dict(rule="#317 issuecomment-7324571461", n_structs=len(sids), n_groups=len(gids), compare=cmp, **j,
               run=dict(versions=rep.get("versions"), max_rss=rep.get("max_rss"), footprint_sampled=rep.get("footprint_peak"),
                        time_peak_footprint=rep.get("time_peak_footprint"), wall_s=rep.get("wall_s"),
                        rc=rep.get("rc"), status=rep.get("status")))
    with open(a.out, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(dict(ok=out["ok"], judge=out["judge"], r=out["r"], shard_est_h=(out["shard_est_s"] or 0) / 3600,
                          footprint_peak=out["footprint_peak"]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
