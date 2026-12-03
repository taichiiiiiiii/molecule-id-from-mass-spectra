#!/usr/bin/env python3
"""t_0926d121 / #361 F3: hukumjailer/casmi26-timstof-glacier-fold0-np の学習に入る構造（再現）と、
TC の照会 fold（np・nplib・syn・plusk・twin）の重なりを、正解・モデルを使わずに数える。

再現する規則（ノート 9edfd61b… の prepare_enveda_timstof_data、全文はノートのセル 1）:
- structures.parquet をファイル順に読み、gl_runner.canon（VALID_ELEMENTS・RemoveHs・原子 ≤100）を通り、
  canon の重原子 6〜60 のものを mol_info[ik14] に入れる（重複 ik14 は後の行が上書き）
- train.parquet: ionization_mode ∈ {positive,pos,+,1} かつ adduct ∈ {[M+H]+,[M+Na]+,[M+NH4]+,[M-H2O+H]+,[M+H-H2O]+}
  かつ ik14 ∈ mol_info。ファイル順に ik14 ごと先頭 12 行（groupby.head(12)）
- 各行: precursor 有限かつ > 50、NH4 / H2O の付け替え（ピークの切り）、clean_target_peaks（≥3 ピーク）
- fold_identity != 0 の行が学習の記録。学習の構造 = その ik14 の集合
近似: RDKit はローカルの版（ノートは 2025.03 か 2026.03）。gl_runner.canon は ds/gl_runner.py の写しの規則を再実装。
"""
import collections, json, sys, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
from rdkit import Chem, RDLogger, __version__ as RDV
RDLogger.DisableLog("rdApp.*")

C = "/Users/taichi/work/molecule-id-dev/data"
ST = f"{C}/ext/panel/casmi26-identity-disjoint-validation-folds/structures.parquet"
SPLIT = f"{C}/ext/lineage_audit/split.parquet"
TRAIN = f"{C}/train.parquet"
VALID = ["C","N","P","O","S","Si","I","H","Cl","F","Br","B","Se","Fe","Co","As","Na","K"]
VALID_NUM = {Chem.Atom(e).GetAtomicNum() for e in VALID}
MODES = {"positive", "pos", "+", "1"}
ADDS = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+H-H2O]+"}
PROTON, NH4, H2O = 1.007276, 18.033823, 18.010565


def canon(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None: return None
        for a in m.GetAtoms():
            if a.GetAtomicNum() not in VALID_NUM: return None
        m = Chem.RemoveHs(m)
        if m.GetNumAtoms() > 100: return None
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def clean_ok(mz, it, prec):
    if len(mz) == 0: return False
    m = (mz > 0.0) & (mz <= prec + 2.0) & (it > 0.0)
    if not m.any(): return False
    it = it[m]; mx = float(it.max())
    if mx <= 0: return False
    return int(((it / mx) >= 0.002).sum()) >= 3


def instr_family(s):
    if s is None: return 5
    t = str(s).lower()
    if "timstof" in t: return 0
    if any(k in t for k in ("orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive", "ft-icr", "fticr")): return 1
    if "tof" in t: return 2
    if "trap" in t or "qit" in t or "lit" in t: return 3
    if "qq" in t or "quattro" in t or "triple" in t: return 4
    return 5


def main(out):
    t0 = time.time()
    st = pd.read_parquet(ST, columns=["inchikey14", "scorer_key", "alias", "smiles", "fold_identity"])
    mol_info = {}
    n_canon_fail = n_heavy_out = 0
    for ik, smi, fold in zip(st.inchikey14.astype(str), st.smiles.astype(str), st.fold_identity.astype(int)):
        c = canon(smi)
        if c is None: n_canon_fail += 1; continue
        m = Chem.MolFromSmiles(c)
        if m is None: n_canon_fail += 1; continue
        nh = m.GetNumHeavyAtoms()
        if nh < 6 or nh > 60: n_heavy_out += 1; continue
        mol_info[ik] = fold
    t_st = time.time() - t0
    print(f"mol_info {len(mol_info):,} / {len(st):,} rows (canon fail {n_canon_fail}, heavy out {n_heavy_out}) {t_st:.0f}s", flush=True)

    pf = pq.ParquetFile(TRAIN, buffer_size=1 << 20, pre_buffer=False)
    cols = ["inchikey14", "adduct", "ionization_mode", "ingest_lib", "instrument_type", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities"]
    keys_arr = pa.array(sorted(mol_info))
    taken = collections.Counter()
    rec_train = collections.Counter()         # (lib, family) -> spectra, fold != 0
    train_struct = set(); val0_struct = set()
    n_rows = n_mask = n_taken = n_drop = 0
    for b in pf.iter_batches(batch_size=8192, columns=cols):
        n_rows += b.num_rows
        mode = pc.utf8_lower(pc.cast(b.column("ionization_mode"), pa.string()))
        add = pc.utf8_trim_whitespace(pc.cast(b.column("adduct"), pa.string()))
        msk = pc.and_(pc.and_(pc.is_in(mode, pa.array(sorted(MODES))), pc.is_in(add, pa.array(sorted(ADDS)))),
                      pc.is_in(pc.cast(b.column("inchikey14"), pa.string()), keys_arr))
        msk = pc.fill_null(msk, False)
        if not pc.any(msk).as_py(): continue
        bb = b.filter(msk).to_pydict()
        for i in range(len(bb["inchikey14"])):
            n_mask += 1
            ik = str(bb["inchikey14"][i])
            if taken[ik] >= 12: continue
            taken[ik] += 1; n_taken += 1
            ad = str(bb["adduct"][i]).strip(); prec = bb["precursor_mz"][i]
            if prec is None or not np.isfinite(prec) or prec <= 50.0: n_drop += 1; continue
            mz = np.asarray(bb["ms2_mzs"][i] or [], np.float64); it = np.asarray(bb["ms2_normalized_intensities"][i] or [], np.float64)
            if ad == "[M+NH4]+":
                M = prec - NH4; k = (mz < M + PROTON - 1.5) & (it > 0)
                if not k.any(): n_drop += 1; continue
                mz, it, prec = mz[k], it[k], M + PROTON
            elif ad in ("[M-H2O+H]+", "[M+H-H2O]+"):
                M = prec + H2O - PROTON; k = (mz < prec - 1.5) & (it > 0)
                if not k.any(): n_drop += 1; continue
                mz, it, prec = mz[k], it[k], M + PROTON
            if not clean_ok(mz, it, prec): n_drop += 1; continue
            if mol_info[ik] != 0:
                train_struct.add(ik)
                rec_train[(str(bb["ingest_lib"][i]), instr_family(bb["instrument_type"][i]))] += 1
            else:
                val0_struct.add(ik)
    print(f"train.parquet rows {n_rows:,}, masked {n_mask:,}, taken(head12) {n_taken:,}, dropped {n_drop:,} {time.time()-t0:.0f}s", flush=True)

    # canonical expansion (raw ik14 -> scorer_key / split.key, and every raw key sharing that canonical key)
    sp = pd.read_parquet(SPLIT)
    ik2can = {}
    for a, k in zip(st.inchikey14.astype(str), st.scorer_key.astype(str)): ik2can.setdefault(a, set()).add(k)
    for a, k in zip(sp.inchikey14.astype(str), sp.key.astype(str)): ik2can.setdefault(a, set()).add(k)
    train_can = set()
    for a in train_struct: train_can |= ik2can.get(a, set()) | {a}
    fold_of = dict(zip(st.inchikey14.astype(str), st.fold_identity.astype(int)))  # last row wins, like the notebook
    q = sp[sp.fold != "train"].copy()
    res = dict(rdkit_local=RDV, n_structures_rows=int(len(st)), n_mol_info=len(mol_info), canon_fail=n_canon_fail,
               heavy_out=n_heavy_out, train_parquet_rows=n_rows, rows_mask=n_mask, rows_head12=n_taken, rows_dropped=n_drop,
               train_spectra=int(sum(rec_train.values())), train_structures=len(train_struct),
               val_fold0_structures_with_spectra=len(val0_struct), train_spectra_by_family={}, train_spectra_by_lib={},
               per_query_fold={}, seconds=None)
    fam_names = {0: "timsTOF", 1: "Orbitrap/FT", 2: "TOF", 3: "IT", 4: "QQQ", 5: "other"}
    for (lib, fam), n in rec_train.items():
        res["train_spectra_by_family"][fam_names[fam]] = res["train_spectra_by_family"].get(fam_names[fam], 0) + n
        res["train_spectra_by_lib"][lib] = res["train_spectra_by_lib"].get(lib, 0) + n
    tot = dict(n=0, raw=0, canon=0)
    for f, sub in q.groupby("fold"):
        raw = sub.inchikey14.astype(str).isin(train_struct)
        can = raw | sub.key.astype(str).isin(train_can) | sub.inchikey14.astype(str).isin(train_can)
        fi = sub.inchikey14.astype(str).map(fold_of)
        res["per_query_fold"][f] = dict(n_struct=int(len(sub)), in_train_raw=int(raw.sum()), in_train_canon=int(can.sum()),
                                        share_canon=round(float(can.mean()), 4),
                                        fold_identity_counts={str(k): int(v) for k, v in fi.value_counts(dropna=False).items()})
        tot["n"] += len(sub); tot["raw"] += int(raw.sum()); tot["canon"] += int(can.sum())
    res["per_query_fold"]["all"] = dict(n_struct=tot["n"], in_train_raw=tot["raw"], in_train_canon=tot["canon"],
                                        share_canon=round(tot["canon"] / tot["n"], 4))
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
