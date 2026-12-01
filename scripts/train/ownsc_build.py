#!/usr/bin/env python3
"""Issue #352: 族 `ownsc` の npz を、段 1（casmi26-v4b-s1full-k*）の ctx から手元で作る。

    # 族の npz（torch・rdkit 2026.03.3 を PYTHONPATH で前に置く）
    PYTHONPATH=<rdkit 2026.03.3> .venv/bin/python scripts/train/ownsc_build.py build \
        --ctx-dir outputs/local_eval/s1full_k0/ctx/out/sim1x/ctx \
        --meta outputs/local_eval/s1full_k0/rows/out/sim1x/rows_0_meta.parquet \
        --meta outputs/local_eval/s1full_k0/rows/out/sim1x/rows_1_meta.parquet \
        --out outputs/local_eval/ownsc_k0
    # 正解を使わない点検と L13 の AUC（記録だけ。判定は全 6 シャードで 1 回）
    .venv/bin/python scripts/train/ownsc_build.py check --out outputs/local_eval/ownsc_k0 \
        --meta ... --rows outputs/local_eval/s1full_k0/rows/out/sim1x/rows_0.npz --rows ...rows_1.npz

定義（#352 の事前登録のとおり。列の定義は ownsc_family.family_block の 1 か所）:
- モデル: 照会 fold のスコアラー foldq 1 本（final_model.pt の sha256 を FOLDQ_SHA256 で固定、fold_audit.json の fold == 'q'）
- 照会: rows の meta の qidx（spec_meta の行 = train.parquet の行）。`spec_meta.sid[qidx] == meta.sid` と、precursor_mz の
  train と spec_meta の一致を assert する
- 候補: ctx の pid ≥ 0 は pool_meta（sha256 固定）の smiles、pid < 0 は smiles_gen を pid < 0 の位置の順に（TC ctxlib の
  view_from_record と同じ対応）
- 点: kit の neural_score（#350 ownscorer.score_candidates と同じ式。CPU fp32、torch のスレッド 4）。構造が読めない候補は NaN、
  使えるスペクトルが無い照会は群の全部が NaN
- 出力: <out>/feats/ownsc/<ctx>.npz（TC の族の形式、ownsc_family.write_family_npz）と <out>/aux/<ctx>.npz（ug・n・s・seen）。
  ctx 単位で tmp → os.replace。族の npz があればその ctx は飛ばす（再開）。aux を先に、族の npz を最後に書く
- seen: 候補の kit の鍵（features.structure の key）がモデルの学習（train・内部検証・refit）に入った鍵か（key_folds.parquet の
  heldout_q == False）。1 = 見た、0 = 見ていない、-1 = 構造が読めない
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ownsc_family as O  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RDKIT_VERSION = "2026.03.3"
CHECKPOINT = "final_model.pt"
FOLDQ_SHA256 = "641bba0ec497747b5b8fa9c549874bd7ebd870516ff2f50713796615bcadffdf"
POOL_META_SHA256 = "82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0"   # = k0 stage1_report inputs
SPEC_META_SHA256 = "4f968592dc75b9bf2b6256dda394be42bad3cd07fd243ff0078101e066a44376"
DEFAULT_BUNDLE = ROOT / "outputs/local_eval/own_scorer_qfold/models/foldq"
DEFAULT_POOL_META = ROOT / "data/ext/v4g/casmi26-v2-pool/pool_meta.parquet"
DEFAULT_SPEC_META = ROOT / "data/casmi26-spec-cache/cache/spec_meta.parquet"
DEFAULT_TRAIN = ROOT / "data/train.parquet"
QUERY_COLS = ["precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
UG_MULT = 10_000_000          # TC ctxlib: ug = shard * 10_000_000 + gid


class ModelRejected(AssertionError):
    pass


# ---------------------------------------------------------------- 純粋な関数（CI）

def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_bundle(bundle, expected: str | None = None) -> str:
    """foldq の final_model.pt であることを確かめて sha256 を返す。expected は None なら FOLDQ_SHA256（テストで差し替える）。"""
    expected = FOLDQ_SHA256 if expected is None else expected
    sha = sha256_file(Path(bundle) / CHECKPOINT)
    if sha != expected:
        raise ModelRejected(f"foldq の sha256 と違う: {sha}")
    fold = json.loads((Path(bundle) / "fold_audit.json").read_text()).get("fold")
    if fold != "q":
        raise ModelRejected(f"fold_audit.json の fold が {fold!r}（'q' でない）")
    return sha


def ug_of(shard, gid) -> int:
    return int(shard) * UG_MULT + int(gid)


def candidate_smiles(rec: dict, pool_smiles) -> list:
    """ctx の 1 照会の候補の smiles（候補の順）。pid ≥ 0 は pool、pid < 0 は smiles_gen を pid < 0 の位置の順に。"""
    pid = np.asarray(rec["pid"], np.int64)
    gen_i = np.flatnonzero(pid < 0)
    if len(gen_i) != len(rec["smiles_gen"]):
        raise AssertionError(f"生成の候補の数が違う: pid<0 {len(gen_i)} vs smiles_gen {len(rec['smiles_gen'])}")
    out = [None] * len(pid)
    for j in np.flatnonzero(pid >= 0):
        out[j] = pool_smiles[pid[j]]
    for t, j in enumerate(gen_i):
        out[j] = rec["smiles_gen"][t]
    return out


def check_query_alignment(meta, spec_sid, spec_prec, train_prec_of) -> int:
    """meta の各照会で spec_meta.sid[qidx] == sid、train.parquet と spec_meta の precursor_mz の一致を assert。照会の数を返す。"""
    n = 0
    for sid, qidx in zip(meta["sid"].to_numpy(), meta["qidx"]):
        q = np.asarray(list(qidx), np.int64)
        assert len(q) > 0, sid
        assert (spec_sid[q] == sid).all(), (sid, q, spec_sid[q])
        tp = np.array([train_prec_of(int(i)) for i in q], np.float64)
        assert np.allclose(tp, spec_prec[q], rtol=0, atol=1e-6), (sid, q, tp, spec_prec[q])
        n += 1
    return n


def check_block(s, F) -> None:
    """NaN を許すのは点 s が NaN の候補だけ。s が有限なら 3 列とも有限、s が NaN なら 3 列とも NaN。"""
    s = np.asarray(s, np.float64)
    ok = np.isfinite(s)
    assert F.shape == (len(s), 3) and F.dtype == np.float32
    assert np.isfinite(F[ok]).all(), "点が有限の候補で族の列に非有限がある"
    assert np.isnan(F[~ok]).all(), "点が NaN の候補で族の列が NaN でない"


def spectrum_records(g, feat, cfg) -> list:
    """#350 ownscorer.spectrum_records と同じ（kit の neural_scores.py 33–40 行）: 照会のすべてのスペクトルから
    (peaks, n, meta, adduct) を作る。"""
    records = []
    for row in g.itertuples(index=False):
        try:
            pk, n = feat.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz, cfg["max_peaks"])
            if n < cfg["min_peaks"]:
                continue
            m, a = feat.metadata(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev)
            records.append((pk, n, m, a))
        except (ValueError, TypeError):
            continue
    return records


class StructCache:
    """smiles → (kit の鍵, 指紋を packbits したもの) または None（読めない）。指紋は fp_bits ビット。"""

    def __init__(self, feat, nbits: int, max_items: int = 400_000):
        self.feat, self.nbits, self.max_items, self.d = feat, nbits, max_items, {}

    def get(self, s):
        if s not in self.d:
            if len(self.d) >= self.max_items:
                self.d.clear()
            try:
                st = self.feat.structure(s, self.nbits)
                self.d[s] = (st[0], np.packbits(np.asarray(st[-1], np.uint8)))
            except (ValueError, TypeError):
                self.d[s] = None
        return self.d[s]

    def fp(self, packed) -> np.ndarray:
        return np.unpackbits(packed)[:self.nbits]


def neural_score(model, cfg, records, F: np.ndarray) -> np.ndarray:
    """#350 ownscorer.score_candidates と同じ式（kit の neural_scores.py 41–56 行）。F は読めた候補の指紋 (n, fp_bits)。"""
    import torch
    with torch.inference_mode():
        Ft = torch.tensor(F, dtype=torch.float32)
        M = model.encode_molecules(Ft)
        cos_all, fp_all = [], []
        for st in range(0, len(records), 64):
            b = records[st:st + 64]
            x = torch.tensor(np.stack([v[0] for v in b]))
            lengths = torch.tensor([v[1] for v in b], dtype=torch.long)
            meta = torch.tensor(np.stack([v[2] for v in b]))
            adduct = torch.tensor([v[3] for v in b], dtype=torch.long)
            Z, P = model.encode_spectra(x, lengths, meta, adduct)
            cos_all.append((Z @ M.T).numpy()); fp_all.append((P @ Ft.T / cfg["fp_bits"]).numpy())
    cos = np.concatenate(cos_all); fps = np.concatenate(fp_all)
    combined = cos / cfg["temperature"] + cfg["fp_score_weight"] * fps
    assert np.isfinite(combined).all()
    return combined.mean(0).astype(np.float64)


def score_query(model, feat, cfg, records, smiles: list, cache: StructCache, seen_keys: set):
    """1 照会の候補の点 s（float64、読めない候補・スペクトル無しは NaN）と seen（int8: 1/0/-1）。"""
    n = len(smiles)
    s = np.full(n, np.nan)
    seen = np.full(n, -1, np.int8)
    ok = np.zeros(n, bool)
    fps = []
    for j, sm in enumerate(smiles):
        c = cache.get(sm) if sm is not None else None
        if c is None:
            continue
        ok[j] = True
        seen[j] = 1 if c[0] in seen_keys else 0
        fps.append(cache.fp(c[1]))
    if records and fps:
        s[ok] = neural_score(model, cfg, records, np.stack(fps))
    return s, seen


def write_npz_atomic(path: Path, writer) -> None:
    """writer(tmp_path) で書いてから os.replace。np.savez が .npz を足さないよう tmp も .npz で終える。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + f".tmp{os.getpid()}.npz")
    writer(tmp)
    os.replace(tmp, path)


def process_ctx(ctx_path: Path, out: Path, recs: list, meta_by_ug: dict, qrows, model, feat, cfg, cache, seen_keys,
                pool_smiles) -> dict:
    """ctx 1 本の族の npz と aux を書く。qrows は train の行番号 → 行（DataFrame、index = 行番号）。"""
    t0 = time.time()
    base = ctx_path.name[:-4]
    ugs, blocks, ss, seens = [], [], [], []
    n_noscore = 0
    for rec in recs:
        ug = ug_of(rec["shard"], rec["gid"])
        m = meta_by_ug[ug]
        pid = np.asarray(rec["pid"])
        assert len(pid) == int(rec["n_cand"]) == int(m["n_cand"]), (ug, len(pid), rec["n_cand"], m["n_cand"])
        smiles = candidate_smiles(rec, pool_smiles)
        q = np.asarray(list(m["qidx"]), np.int64)
        records = spectrum_records(qrows.loc[q], feat, cfg)
        s, seen = score_query(model, feat, cfg, records, smiles, cache, seen_keys)
        if not np.isfinite(s).any():
            n_noscore += 1
        F = O.family_block(s)
        check_block(s, F)
        ugs.append(ug); blocks.append(F); ss.append(s); seens.append(seen)
    n = np.array([len(b) for b in blocks], np.int64)
    write_npz_atomic(out / "aux" / f"{base}.npz", lambda p: np.savez(
        p, ug=np.asarray(ugs, np.int64), n=n, s=np.concatenate(ss) if ss else np.zeros(0),
        seen=np.concatenate(seens) if seens else np.zeros(0, np.int8)))
    write_npz_atomic(out / "feats" / O.FAMILY / f"{base}.npz", lambda p: O.write_family_npz(p, ugs, blocks))
    allF = np.concatenate(blocks) if blocks else np.zeros((0, 3), np.float32)
    return dict(ctx=base, n_queries=len(ugs), n_rows=int(n.sum()), n_nan_rows=int(np.isnan(allF[:, 2]).sum()),
                n_queries_no_score=n_noscore, seconds=round(time.time() - t0, 2))


def extract_query_rows(train_path, rows: np.ndarray, out_path: Path):
    """train.parquet から行番号 rows（昇順・重複なし）の QUERY_COLS を流し読みで抜き、parquet（列 row 付き）に書く。"""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    rows = np.asarray(rows, np.int64)
    assert (np.diff(rows) > 0).all()
    pf = pq.ParquetFile(train_path, buffer_size=1 << 20, pre_buffer=False)
    parts, off = [], 0
    for b in pf.iter_batches(batch_size=8192, columns=QUERY_COLS):
        lo, hi = np.searchsorted(rows, [off, off + b.num_rows])
        if hi > lo:
            local = rows[lo:hi] - off
            t = pa.Table.from_batches([b]).take(pa.array(local))
            parts.append(t.append_column("row", pa.array(rows[lo:hi])))
        off += b.num_rows
    tab = pa.concat_tables(parts) if parts else None
    assert tab is not None and tab.num_rows == len(rows), (0 if tab is None else tab.num_rows, len(rows))
    assert pc.all(pc.equal(tab.column("row"), pa.array(rows))).as_py()
    tmp = out_path.with_name(out_path.name + f".tmp{os.getpid()}")
    pq.write_table(tab, tmp)
    os.replace(tmp, out_path)
    return off


def load_meta(paths) -> "pd.DataFrame":
    import pandas as pd
    m = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    m["ug"] = [ug_of(s, g) for s, g in zip(m["shard"], m["gid"])]
    assert m["ug"].is_unique
    return m


def load_model(bundle: Path):
    """#350 ownscorer.load_model と同じ（bundle の features.py・model.py・config.json、CPU）。"""
    import importlib.util
    import types
    import torch
    package = "_casmi_ownsc"
    p = types.ModuleType(package); p.__path__ = [str(bundle)]; sys.modules[package] = p
    for name in ["features", "model"]:
        spec = importlib.util.spec_from_file_location(package + "." + name, Path(bundle) / (name + ".py"))
        mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    feat = sys.modules[package + ".features"]
    cfg = json.loads((Path(bundle) / "config.json").read_text())
    model = sys.modules[package + ".model"].SpectrumCandidateModel(cfg).to("cpu")
    ck = torch.load(Path(bundle) / CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model, feat, cfg


def ctx_list(ctx_dir, names=None, limit=0) -> list:
    fs = sorted(Path(p) for p in glob.glob(str(Path(ctx_dir) / "ctx_s*_c*.pkl")))
    if names:
        want = set(names)
        fs = [f for f in fs if f.name in want]
        assert len(fs) == len(want), (sorted(want - {f.name for f in fs}))
    return fs[:limit] if limit else fs


def build(args, model=None, feat=None, cfg=None, seen_keys=None, pool_smiles=None) -> dict:
    """build の本体。テストでは model・feat・cfg・seen_keys・pool_smiles を偽物で渡す（sha256 の点検を飛ばす）。"""
    import pandas as pd
    import pickle
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), args={k: str(v) for k, v in vars(args).items()})
    if model is None:
        from rdkit import rdBase
        if rdBase.rdkitVersion != RDKIT_VERSION:
            raise SystemExit(f"RDKit {rdBase.rdkitVersion} != {RDKIT_VERSION}（学習時と同じ版を PYTHONPATH で前に置く）")
        import torch
        torch.set_num_threads(4)   # kit の neural_scores.score と同じ
        rec.update(checkpoint_sha256=check_bundle(args.bundle), rdkit=rdBase.rdkitVersion, torch=torch.__version__)
        assert sha256_file(args.pool_meta) == POOL_META_SHA256
        assert sha256_file(args.spec_meta) == SPEC_META_SHA256
        model, feat, cfg = load_model(Path(args.bundle))
        kf = pd.read_parquet(Path(args.bundle) / "key_folds.parquet")
        seen_keys = set(kf.key[~kf.heldout_q].astype(str))
        pool_smiles = pd.read_parquet(args.pool_meta, columns=["smiles"]).smiles.to_numpy(object)
    meta = load_meta(args.meta)
    meta_by_ug = {int(u): r for u, r in zip(meta["ug"], meta.to_dict("records"))}
    # 照会の行（全 meta の qidx）を 1 回だけ抜く
    qpath = out / "query_rows.parquet"
    need = np.unique(np.concatenate([np.asarray(list(q), np.int64) for q in meta["qidx"]]))
    if not qpath.exists() or not np.array_equal(pd.read_parquet(qpath, columns=["row"]).row.to_numpy(), need):
        t0 = time.time()
        n_train = extract_query_rows(args.train, need, qpath)
        rec["query_rows_extract_s"] = round(time.time() - t0, 1)
        rec["train_rows"] = int(n_train)
        if getattr(args, "train_rows_expected", None):
            assert n_train == args.train_rows_expected, (n_train, args.train_rows_expected)
    qrows = pd.read_parquet(qpath).set_index("row", drop=False)
    sm = pd.read_parquet(args.spec_meta, columns=["sid", "precursor_mz"])
    if getattr(args, "train_rows_expected", None):
        assert len(sm) == args.train_rows_expected
    prec = qrows["precursor_mz"]
    rec["n_queries_aligned"] = check_query_alignment(meta, sm.sid.to_numpy(), sm.precursor_mz.to_numpy(),
                                                     lambda i: float(prec.loc[i]))
    cache = StructCache(feat, cfg["fp_bits"])
    files = ctx_list(args.ctx_dir, args.files, args.limit_files)
    rec["n_ctx_files"] = len(files)
    log = out / "ownsc_build_log.jsonl"
    done, skipped = [], []
    for f in files:
        if (out / "feats" / O.FAMILY / f"{f.name[:-4]}.npz").exists():
            skipped.append(f.name); continue
        with open(f, "rb") as fh:
            recs = pickle.load(fh)
        r = process_ctx(f, out, recs, meta_by_ug, qrows, model, feat, cfg, cache, seen_keys, pool_smiles)
        del recs
        r["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log, "a") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("OWNSC " + json.dumps(r, ensure_ascii=False), flush=True)
        done.append(r)
    rec.update(done=done, skipped=skipped, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / f"ownsc_build_run_{int(time.time())}.json").write_text(O.dumps(rec))
    return rec


# ---------------------------------------------------------------- 点検（正解を使わない一致と L13。記録だけ）

def spearman(a, b) -> float | None:
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return None
    return float(spearmanr(a[ok], b[ok]).statistic)


def check(args) -> dict:
    """族の npz・aux と rows（y・fz_z）で、照会ごとの ownsc の 1 位と fz の 1 位の一致、群の中の Spearman の中央値、
    L13 の auc_seen_vs_unseen（偽物 y = 0 の ownsc_z、全体と組 c1・c2・c3 ごと）を数える。部分の値は記録だけ。"""
    meta = load_meta(args.meta)
    mug = meta.set_index("ug")
    rows = {}
    for p in args.rows:
        z = np.load(p, allow_pickle=True)
        feats = [str(x) for x in z["features"]]
        g = z["g"]
        assert (np.diff(g) >= 0).all()
        rows[p] = (g, z["y"], z["X"][:, feats.index("fz_z")])
    out = Path(args.out)
    acc = {r: dict(agree=0, nq=0, sp=[], z_dec=[], seen_dec=[], truth_seen=[]) for r in ("all",) + O.REGIMES}
    nfiles = 0
    import re
    done_re = re.compile(r"^ctx_s\d+_c\d+\.npz$")      # tmp（ctx_…tmpPID.npz）は数えない
    for fp in sorted(f for f in (out / "feats" / O.FAMILY).glob("ctx_s*_c*.npz") if done_re.match(f.name)):
        fz = np.load(fp); ax = np.load(out / "aux" / fp.name)
        assert np.array_equal(fz["ug"], ax["ug"]) and np.array_equal(fz["n"], ax["n"])
        names = [str(x) for x in fz["names"]]
        zc = fz["F"][:, names.index("ownsc_z")]
        off = np.r_[0, np.cumsum(fz["n"])]
        nfiles += 1
        for i, ug in enumerate(fz["ug"]):
            m = mug.loc[int(ug)]
            shard, gid = divmod(int(ug), UG_MULT)
            src = [p for p in args.rows if Path(p).name == f"rows_{shard}.npz"]
            assert len(src) == 1, (ug, args.rows)
            g, y, fzz = rows[src[0]]
            a, b = np.searchsorted(g, [gid, gid + 1])
            assert b - a == fz["n"][i] == int(m["n_cand"]), (ug, b - a, fz["n"][i], m["n_cand"])
            zq = zc[off[i]:off[i + 1]].astype(np.float64); sq = ax["s"][off[i]:off[i + 1]]
            seen = ax["seen"][off[i]:off[i + 1]]; yq = y[a:b]; fq = fzz[a:b].astype(np.float64)
            for key in ("all", str(m["regime"])):
                A = acc[key]
                if np.isfinite(zq).any():
                    A["nq"] += 1
                    A["agree"] += int(np.nanargmax(zq) == int(np.argmax(fq)))
                    r = spearman(sq, fq)
                    if r is not None:
                        A["sp"].append(r)
                dec = (yq == 0) & np.isfinite(zq)
                A["z_dec"] += zq[dec].tolist(); A["seen_dec"] += (seen[dec] == 1).tolist()
                A["truth_seen"] += (seen[(yq == 1) & (seen >= 0)] == 1).tolist()
    res = dict(partial=True, note="部分（k0 の 2 シャード）。配線と目安の記録だけ。判定は全 6 シャードで 1 回（#352）",
               n_files=nfiles, by_set={})
    for k, A in acc.items():
        auc = O.auc_seen_vs_unseen(A["z_dec"], A["seen_dec"])
        res["by_set"][k] = dict(n_queries_scored=A["nq"],
                                top1_agree_fz=round(A["agree"] / A["nq"], 4) if A["nq"] else None,
                                spearman_median=round(float(np.median(A["sp"])), 4) if A["sp"] else None,
                                n_decoys=len(A["z_dec"]), decoy_seen_share=round(float(np.mean(A["seen_dec"])), 4) if A["seen_dec"] else None,
                                auc_seen_vs_unseen=None if auc is None else round(auc, 4),
                                truth_seen_share=round(float(np.mean(A["truth_seen"])), 4) if A["truth_seen"] else None,
                                n_truth_scored=len(A["truth_seen"]))
    res["l13_gate_on_partial_record_only"] = O.l13_gate(res["by_set"]["all"]["auc_seen_vs_unseen"])
    (out / "ownsc_check_partial.json").write_text(O.dumps(res))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--ctx-dir", required=True)
    b.add_argument("--meta", action="append", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    b.add_argument("--pool-meta", default=str(DEFAULT_POOL_META))
    b.add_argument("--spec-meta", default=str(DEFAULT_SPEC_META))
    b.add_argument("--train", default=str(DEFAULT_TRAIN))
    b.add_argument("--files", nargs="*", default=None, help="ctx のファイル名（省略で全部）")
    b.add_argument("--limit-files", type=int, default=0)
    b.add_argument("--train-rows-expected", type=int, default=2_539_608)
    c = sub.add_parser("check")
    c.add_argument("--out", required=True)
    c.add_argument("--meta", action="append", required=True)
    c.add_argument("--rows", action="append", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        r = build(a)
        print(json.dumps({k: v for k, v in r.items() if k != "done"}, ensure_ascii=False))
    else:
        print(O.dumps(check(a)))


if __name__ == "__main__":
    main()
