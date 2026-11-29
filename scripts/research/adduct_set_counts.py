"""Issue #187: 分子ごとのクエリのスペクトルが「どの付加イオンの組」で測られたかを数える（読むだけ・採点しない）。

付加イオンの組を構造の証拠にする段（0.498 の公開ノートの APRIOR と同じ種類の証拠）を v3 で測る価値があるかを決める
ための数え上げ。MRR の採点はしない（submission の CSV も truth も読まない）。

集合ごとに（v3_c1 / v3_c2 / enveda_v1 / v3_c2n の test.parquet と可視の test.parquet）:
- 分子ごとの付加イオンの種類の数（1 / 2 / 3 以上の分子の数と割合）、スペクトルの数の平均
- 主な組（付加イオンの文字列を並べた組）の度数（上位 --top 件）
- APRIOR が使う 4 つのラベル（[M+H]+・[M-H]-・[M+CH2O2-H]-・[M+Na]+）の有無の組の度数と、4 つのどれかを持つ分子の割合
- スペクトルの付加イオンごとの度数と、多量体（[2M…・[3M…）の付加イオンを持つ分子の割合
- 極性（正のみ / 負のみ / 両方）、全クエリが timsTOF の分子の割合とスペクトル単位の timsTOF の割合（enveda-180 の測りかたの目安。test.parquet には
  ingest_lib が無いので代わりに instrument_type を使う）

--train を渡すと、train.parquet の enveda-180（構造 = inchikey14）について同じ数え上げと、「同じ分子式の構造どうしで
4 ラベルの組が違う対の割合」（付加イオンの組が同じ分子式の異性体を分けうる度合いの粗い目安。測定の揺れも含む）を出す。
train.parquet は `pq.ParquetFile(p, buffer_size=1<<20, pre_buffer=False)` で row group ごとに 5 列だけ読む。

    .venv/bin/python scripts/research/adduct_set_counts.py --train data/train.parquet \
        --out outputs/local_eval/adduct_set_counts.json
"""
import argparse
import hashlib
import json
import os
from collections import Counter

import numpy as np
import pandas as pd

HOLDOUTS = ("v3_c1", "v3_c2", "enveda_v1", "v3_c2n")
OBS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")   # APRIOR のラベル（ノートの _AP_OBS と同じ並び）
TIMS = "timsTOF"


def polarity(adduct):
    a = str(adduct).strip()
    if a.endswith("+"):
        return "+"
    if a.endswith("-"):
        return "-"
    return "?"


def obs_pattern(adducts):
    """4 ラベルの有無を '1010' のような文字列にする（OBS の並び）。"""
    s = set(adducts)
    return "".join("1" if a in s else "0" for a in OBS)


def summarize(df, key="molecule_id", top=10):
    """df（key・adduct・instrument_type 列）から分子ごとの付加イオンの組の分布を数える。"""
    df = df.assign(adduct=df["adduct"].fillna("").astype(str))
    g = df.groupby(key, sort=True)
    sets = g["adduct"].agg(lambda s: tuple(sorted(set(s))))
    n_spec = g.size()
    n = int(len(sets))
    k = sets.map(len)
    dist = {"1": int((k == 1).sum()), "2": int((k == 2).sum()), "3+": int((k >= 3).sum())}
    frac = {a: round(b / n, 4) if n else None for a, b in dist.items()}
    combos = Counter(" ".join(s) for s in sets)
    pats = Counter(obs_pattern(s) for s in sets)
    pol = Counter("".join(sorted({polarity(a) for a in s})) for s in sets)
    out = dict(
        n_molecules=n,
        n_spectra=int(len(df)),
        spectra_per_molecule_mean=round(float(n_spec.mean()), 3) if n else None,
        n_adduct_types=dist,
        n_adduct_types_frac=frac,
        ge2_frac=round((dist["2"] + dist["3+"]) / n, 4) if n else None,
        top_sets=[[c, int(m)] for c, m in combos.most_common(top)],
        n_distinct_sets=int(len(combos)),
        spectra_by_adduct=[[x, int(m)] for x, m in Counter(df["adduct"]).most_common()],
        has_multimer_frac=round(float(sets.map(lambda s: any(x.startswith("[2M") or x.startswith("[3M")
                                                             for x in s)).mean()), 4) if n else None,
        obs_pattern_order=list(OBS),
        obs_patterns=[[p, int(m)] for p, m in pats.most_common()],
        any_obs_label_frac=round(sum(m for p, m in pats.items() if p != "0000") / n, 4) if n else None,
        polarity={p: int(m) for p, m in sorted(pol.items())},
    )
    if "instrument_type" in df.columns:
        all_tims = g["instrument_type"].agg(lambda s: bool((s.astype(str) == TIMS).all()))
        out["all_timstof_frac"] = round(float(all_tims.mean()), 4) if n else None
        out["spectra_timstof_frac"] = round(float((df["instrument_type"].astype(str) == TIMS).mean()), 4) if n else None
    return out


def same_formula_pairs(struct_formula, struct_pattern):
    """同じ分子式の構造の対のうち、4 ラベルの組が違う対の数と割合（構造 2 つ以上の分子式だけ）。"""
    by_f = {}
    for s, f in struct_formula.items():
        by_f.setdefault(f, Counter())[struct_pattern[s]] += 1
    pairs = same = groups = groups_diff = 0
    for c in by_f.values():
        m = sum(c.values())
        if m < 2:
            continue
        groups += 1
        groups_diff += len(c) >= 2
        pairs += m * (m - 1) // 2
        same += sum(v * (v - 1) // 2 for v in c.values())
    return dict(formula_groups_ge2=groups, formula_groups_with_ge2_patterns=groups_diff,
                pairs=pairs, pairs_diff_pattern=pairs - same,
                pairs_diff_frac=round((pairs - same) / pairs, 4) if pairs else None)


def read_enveda_train(path, lib="enveda-180", batch=8192):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False)
    cols = ["ingest_lib", "inchikey14", "molecular_formula", "adduct", "instrument_type"]
    parts = []
    for b in f.iter_batches(batch_size=batch, columns=cols):
        b = b.filter(pc.equal(b["ingest_lib"], lib))
        if b.num_rows:
            parts.append(b.to_pandas()[cols[1:]])
    df = pd.concat(parts, ignore_index=True)
    return df


# ---------------------------------------------------------------- TC のランカーの照会（#187 の続き、L13 の点検）
# TC `fe_v4/simulate_v1ctx.py` の Ctx.draw の規則を spec_meta から写す（スペクトルも正解も使わない）:
# 照会 fold の構造ごとに、ライブラリを「enveda-np-examples（lib 9）→ NP_PREF → ほか」の順（同順位は乱数）に並べ、先頭 2 つの
# ライブラリから本数 n ~ NQ_DIST のスペクトルを (付加イオン, CE) が重ならないよう優先して選ぶ。c1 はライブラリ 2 つ以上のときだけ、
# c1・c2 は先頭 2 つ、c3 は先頭 1 つのライブラリの照会。付加イオンに未知があるライブラリの照会は捨てる。正解がプールに無い構造は捨てる。
TC_LIBS = ("enveda-180", "pluskal_ms2", "riken", "gnps", "massbank", "mona", "spectraverse", "msdial", "drug_plus",
           "enveda-np-examples", "masaryk")             # casmi/build.py の LIBS の並び（lib の番号）
TC_NQ_DIST = {1: 0.15, 2: 0.22, 3: 0.25, 4: 0.15, 5: 0.08, 6: 0.06, 8: 0.05, 12: 0.03, 16: 0.01}
TC_NP_PREF = (2, 3, 4, 5, 6, 7, 10)
TC_QUERY_FOLDS = ("np", "nplib", "syn", "plusk")
ENVEDA_LIBS = (0, 9)


def _tc_pick(rng, idx, adduct_ix, ce, n):
    """simulate_v1ctx.pick_spectra と同じ選び方（(付加イオン, CE の丸め) が重ならないものを先に）。"""
    if len(idx) <= n:
        return idx
    keys = [(int(adduct_ix[i]), round(float(ce[i]) if not np.isnan(ce[i]) else -1, 0)) for i in idx]
    order = rng.permutation(len(idx))
    seen, chosen = set(), []
    for o in order:
        if keys[o] not in seen:
            seen.add(keys[o])
            chosen.append(idx[o])
        if len(chosen) == n:
            break
    if len(chosen) < n:
        cs = set(chosen)
        chosen += [idx[o] for o in order if idx[o] not in cs][:n - len(chosen)]
    return np.array(chosen)


def tc_queries(sm, fold_of, in_pool, adduct_list, seed=0, regimes=("c1", "c2", "c3"), qlibs=2):
    """sm: spec_meta（sid・lib・adduct_ix・ce_mean）。照会ごとに (sid, fold, regime, qlib, 付加イオンの tuple) を返す。"""
    nq_vals = np.array(list(TC_NQ_DIST))
    p = np.array(list(TC_NQ_DIST.values()))
    nq_p = p / p.sum()
    sid = sm["sid"].to_numpy().astype(np.int64)
    lib = sm["lib"].to_numpy().astype(np.int64)
    aix = sm["adduct_ix"].to_numpy().astype(np.int64)
    ce = sm["ce_mean"].to_numpy().astype(np.float64)
    o = np.argsort(sid, kind="mergesort")
    s_sorted = sid[o]
    known = {i for i, a in enumerate(adduct_list) if a != "<unk>"}
    out = []
    for s in sorted(k for k, f in fold_of.items() if f in TC_QUERY_FOLDS):
        lo, hi = np.searchsorted(s_sorted, s, "left"), np.searchsorted(s_sorted, s, "right")
        idx = np.sort(o[lo:hi])
        libs = np.unique(lib[idx])
        if not in_pool.get(s, False) or len(libs) == 0:
            continue
        rng = np.random.default_rng([int(seed), int(s)])
        pref = sorted(libs, key=lambda l: (0 if l == 9 else 1 if l in TC_NP_PREF else 2, rng.random()))
        per_lib = {}
        for l in pref[:qlibs]:
            q = idx[lib[idx] == l]
            n = int(rng.choice(nq_vals, p=nq_p))
            q = _tc_pick(rng, q, aix, ce, n)
            # TC はここで ppm を rng.choice(ppm_pool) で引く。付加イオンには関係しないので、代わりに 1 回引くだけにする
            # （乱数の消費は TC と同じとは限らない。seed も TC の実行と同じではないので、同じ規則の別の抽選として読む）
            rng.random()
            ok = all(int(aix[i]) in known for i in q)
            per_lib[int(l)] = (q, ok)
        for reg in regimes:
            if reg == "c1" and len(libs) < 2:
                continue
            for l in (pref[:qlibs] if reg in ("c1", "c2") else pref[:1]):
                q, ok = per_lib[int(l)]
                if ok:
                    out.append((int(s), fold_of[s], reg, int(l), tuple(adduct_list[int(aix[i])] for i in q)))
    return out


def summarize_queries(qs):
    """照会を分子と同じように数える（1 照会 = 1 分子）。型ごと・enveda のライブラリか否かで分ける。"""
    res = {}
    groups = {"all": qs}
    for f in TC_QUERY_FOLDS:
        groups[f] = [q for q in qs if q[1] == f]
    groups["enveda_lib"] = [q for q in qs if q[3] in ENVEDA_LIBS]
    groups["other_lib"] = [q for q in qs if q[3] not in ENVEDA_LIBS]
    for f in TC_QUERY_FOLDS:
        groups[f"{f}|enveda_lib"] = [q for q in qs if q[1] == f and q[3] in ENVEDA_LIBS]
    for name, g in groups.items():
        if not g:
            res[name] = dict(n_queries=0)
            continue
        rows = [(i, a) for i, q in enumerate(g) for a in q[4]]
        df = pd.DataFrame(rows, columns=["molecule_id", "adduct"])
        s = summarize(df)
        s["n_queries"] = s.pop("n_molecules")
        s["by_regime"] = dict(Counter(q[2] for q in g))
        s["by_qlib"] = {TC_LIBS[k]: int(v) for k, v in sorted(Counter(q[3] for q in g).items())}
        res[name] = s
    return res


def tc_query_counts(spec_meta, split, structs, pool, adduct_list, seed=0):
    sm = pd.read_parquet(spec_meta, columns=["sid", "lib", "adduct_ix", "ce_mean"])
    sp = pd.read_parquet(split, columns=["sid", "fold"])
    st = pd.read_parquet(structs, columns=["sid", "key"])
    pk = set(pd.read_parquet(pool, columns=["key"])["key"].astype(str))
    in_pool = dict(zip(st.sid.to_numpy().tolist(), st.key.astype(str).isin(pk).tolist()))
    fold_of = dict(zip(sp.sid.to_numpy().tolist(), sp.fold.astype(str).tolist()))
    qs = tc_queries(sm, fold_of, in_pool, adduct_list, seed=seed)
    out = summarize_queries(qs)
    out["_rule"] = ("TC simulate_v1ctx.py Ctx.draw (folds np,nplib,syn,plusk; regimes c1,c2,c3; qlibs 2; "
                    f"default_rng([seed, sid]) with seed={seed}; same rule, not the same draws as the TC run)")
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-dir", default="data/holdouts")
    ap.add_argument("--test", default="data/test.parquet")
    ap.add_argument("--train", default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tc-queries", action="store_true",
                    help="TC のランカーの照会の付加イオンの組も数える（spec_meta・split・train_structs・pool_meta を読む）")
    ap.add_argument("--spec-meta", default="data/casmi26-spec-cache/cache/spec_meta.parquet")
    ap.add_argument("--split", default="data/ext/lineage_audit/split.parquet")
    ap.add_argument("--structs", default="data/ext/v4g/casmi26-v2-pool/train_structs.parquet")
    ap.add_argument("--pool", default="data/ext/v4g/casmi26-v2-pool/pool_meta.parquet")
    ap.add_argument("--code", default="data/casmi26-fpnet-code", help="casmi.chem.ADDUCT_LIST の在り処")
    ap.add_argument("--tc-seed", type=int, default=0, help="照会の抽選の seed（TC の simulate_v1ctx.py の既定は 21）")
    a = ap.parse_args(argv)
    cols = ["molecule_id", "adduct", "instrument_type"]
    res = {"inputs": {}, "sets": {}}
    paths = {h: os.path.join(a.holdout_dir, h, "test.parquet") for h in HOLDOUTS}
    paths["visible_test"] = a.test
    for name, p in paths.items():
        df = pd.read_parquet(p, columns=cols)
        res["inputs"][name] = dict(path=p, sha256=sha256(p))
        res["sets"][name] = summarize(df, top=a.top)
    # 可視の test に現れる付加イオンだけに絞った見かた（可視の test の語彙に無い付加イオンのスペクトルを除く。
    # 除いた結果スペクトルが 0 になる分子は数えない）
    vocab = sorted(x for x, _ in res["sets"]["visible_test"]["spectra_by_adduct"])
    res["visible_vocab"] = vocab
    res["sets_visible_vocab"] = {}
    for name in HOLDOUTS:
        df = pd.read_parquet(paths[name], columns=cols)
        n0 = df["molecule_id"].nunique()
        df = df[df["adduct"].astype(str).isin(vocab)]
        s = summarize(df, top=a.top)
        s["molecules_dropped_no_vocab_spectra"] = int(n0 - s["n_molecules"])
        res["sets_visible_vocab"][name] = s
    if a.train:
        df = read_enveda_train(a.train)
        res["inputs"]["train_enveda180"] = dict(path=a.train, lib="enveda-180")
        s = summarize(df.rename(columns={"inchikey14": "molecule_id"}), top=a.top)
        g = df.assign(adduct=df["adduct"].fillna("").astype(str)).groupby("inchikey14")
        pat = g["adduct"].agg(lambda x: obs_pattern(set(x))).to_dict()
        frm = g["molecular_formula"].first().to_dict()
        s["same_formula"] = same_formula_pairs(frm, pat)
        res["sets"]["train_enveda180"] = s
    if a.tc_queries:
        import sys
        sys.path.insert(0, a.code)
        from casmi import chem
        for p in (a.spec_meta, a.split, a.structs, a.pool):
            res["inputs"][p] = dict(sha256=sha256(p))
        res["tc_queries"] = tc_query_counts(a.spec_meta, a.split, a.structs, a.pool, list(chem.ADDUCT_LIST),
                                            seed=a.tc_seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    for name, s in res["sets"].items():
        print(name, s["n_molecules"], s["n_adduct_types_frac"], "ge2", s["ge2_frac"],
              "tims", s.get("all_timstof_frac"), s.get("same_formula", ""))
    for name, s in res["sets_visible_vocab"].items():
        print("vocab", name, s["n_molecules"], s["n_adduct_types_frac"], "ge2", s["ge2_frac"])


if __name__ == "__main__":
    main()
