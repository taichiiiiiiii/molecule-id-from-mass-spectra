#!/usr/bin/env python3
"""
Issue #350: v3 の段 `scorer`。自前スコアラー（#314、scorer-train-v80 の構成で自分で学習したもの）の fold 0 だけで、
縮小版の候補窓の各候補に点を付けてキャッシュする。run.py の段 `scorer` がその点を score,prior,frag の後に混ぜる。

    PYTHONPATH=<rdkit 2026.03.3 の dir> .venv/bin/python scripts/local_eval/ownscorer.py --holdout v3_c1 \
        [--bundle outputs/local_eval/own_scorer_fold0] [--out-dir outputs/local_eval/<holdout>]

定義（#350 の事前登録のとおり）:
- モデル: 自前の fold 0 の final_model.pt だけ（sha256 を FOLD0_SHA256 で固定）。full と fold 1〜4 は v3 の正解を学習しているので拒む
- 推論: kit の neural_scores.py と同じ。分子の照会スペクトルをすべて使い（kit の peaks / metadata、ピーク数 < min_peaks は飛ばす）、
  候補の点 = スペクトルごとの cos/temperature + fp_score_weight·fp の平均（= neural_score）。CPU、fp32、torch のスレッドは 4
- 候補の指紋は kit の features.structure（学習と同じ rdkit 2026.03.3 を前に置く。版が違えば止まる）
- 候補 = run.py の visible_window の全行（±10 ppm、pool: remove の集合は drop_keys を除く）。npz の idx は run.py の Pool の添字
- 使えるスペクトルが無い分子は、kit と同じく点無し（npz に分子は入るが候補 0 行）。構造が読めない候補は NaN。
  run.py では、段が受け取る候補に点の無いもの（NaN・欠け）が 1 つでもある分子は対照の並びのまま（kit と同じく分子ごと）
- 出力: <out-dir>/ownscorer_scores.npz（mids, offsets, idx, n。n は float64）と ownscorer_scores.json（記録）

純粋な関数（CI でテストする）は torch・rdkit を import しない。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RDKIT_VERSION = "2026.03.3"   # 学習（#314 run_all.sh の PYTHONPATH）と Kaggle の版
DEFAULT_BUNDLE = ROOT / "outputs/local_eval/own_scorer_fold0"
CHECKPOINT = "final_model.pt"
FOLD0_SHA256 = "333fff62915f686b0b7d7a6a679f32fc7ed33537daabf93772652187cf6a6600"
# v3 の正解（すべて fold 0）を学習しているモデル。v3 では使わない
FORBIDDEN_SHA256 = {
    "57a7fc1b340946f745839fa84f0a0a8e83d27d763326951b28f4035c5738603a": "fold1",
    "78a94bc732705dbfcb15477a68f92dac6ca6ab83cc39d666f59fb9f0d09c1412": "fold2",
    "8a7eacb2f10b5aac7bd682c58757c6d790dfd3069dcfbdfab6a0aa0b5ff16046": "fold3",
    "8f743e370eaea5d8850b5cce35ad71aff2f8a739e038793dc89e89dc9bc52fac": "fold4",
    "f89dce3e5e8baaf5d1fdd0b3ee33282e18d9e5bb787d432eebe32d6f6b0f3029": "full",
}
NPZ_NAME = "ownscorer_scores.npz"


class ModelRejected(AssertionError):
    pass


# ---------------------------------------------------------------- 純粋な関数（CI）

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_bundle(bundle: Path, expected: str | None = None) -> str:
    """bundle の final_model.pt が fold 0 であることを確かめて sha256 を返す。full・fold 1〜4・知らない重みは拒む。
    fold_audit.json があれば fold == 0 も確かめる。expected は None なら FOLD0_SHA256（テストで差し替える）。"""
    expected = FOLD0_SHA256 if expected is None else expected
    sha = sha256_file(Path(bundle) / CHECKPOINT)
    if sha in FORBIDDEN_SHA256:
        raise ModelRejected(f"{FORBIDDEN_SHA256[sha]} のモデルは v3 の正解を学習しているので使わない（{sha}）")
    if sha != expected:
        raise ModelRejected(f"fold 0 の sha256 と違う: {sha}")
    audit = Path(bundle) / "fold_audit.json"
    if audit.exists():
        fold = json.loads(audit.read_text()).get("fold")
        if fold != 0:
            raise ModelRejected(f"fold_audit.json の fold が {fold}")
    return sha


def zscore(x: np.ndarray) -> np.ndarray:
    """平均を引き、母標準偏差で割る。標準偏差 0 なら全部 0。"""
    x = np.asarray(x, np.float64)
    sd = x.std()
    return np.zeros(len(x)) if sd == 0 else (x - x.mean()) / sd


def scorer_mix(rows: list, nmap: dict) -> tuple[list, str]:
    """#350 の式。rows = 対照の最終の並び（score,prior,frag の後の、重複除去した上位 TOPN）の (点, pool 行)。
    対照の点 = −順位（frag の後の点は無いので並びそのもの）。新しい点 = (z(−順位) + z(スコアラーの点)) / 2。
    z は rows の全部（上位 K で切らない）の中で取る。降順、同点は対照の順。
    rows が 2 未満、点の無い候補がある（分子が点無し）、スコアラーの点の標準偏差が 0 のときは rows をそのまま返す。
    返り値: (並べ直した rows, 理由 'mixed' / 'lt2' / 'no_scores' / 'flat')。"""
    if len(rows) < 2:
        return list(rows), "lt2"
    s = np.array([nmap.get(i, np.nan) for _, i in rows], np.float64)
    if not np.isfinite(s).all():
        return list(rows), "no_scores"
    if s.std() == 0:
        return list(rows), "flat"
    zc = zscore(-np.arange(1, len(rows) + 1, dtype=np.float64))
    f = (zc + zscore(s)) / 2
    order = np.argsort(-f, kind="stable")
    return [rows[o] for o in order], "mixed"


def pack64(per_mol: dict) -> dict:
    """sanpier.pack と同じ形（mids, offsets, idx, n）。n は float64 のまま（float32 に丸めて同点を作らない）。"""
    mids = list(per_mol)
    offs = np.zeros(len(mids) + 1, np.int64)
    for j, m in enumerate(mids):
        offs[j + 1] = offs[j] + len(per_mol[m][0])
    idx = np.concatenate([np.asarray(per_mol[m][0], np.int64) for m in mids]) if mids else np.zeros(0, np.int64)
    n = np.concatenate([np.asarray(per_mol[m][1], np.float64) for m in mids]) if mids else np.zeros(0, np.float64)
    return dict(mids=np.array(mids, dtype=object), offsets=offs, idx=idx, n=n)


def load_scores(path: Path) -> dict:
    """npz → {mid: {pool 行: 点}}。"""
    z = np.load(path, allow_pickle=True)
    out = {}
    for j, m in enumerate(z["mids"]):
        a, b = z["offsets"][j], z["offsets"][j + 1]
        out[str(m)] = dict(zip(z["idx"][a:b].tolist(), z["n"][a:b].tolist()))
    return out


def spectrum_records(g, feat, cfg) -> list:
    """kit の neural_scores.py 33–40 行と同じ: 分子のすべてのスペクトルから (peaks, n, meta, adduct) を作る。"""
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


# ---------------------------------------------------------------- 推論（torch・rdkit）

def load_model(bundle: Path):
    """kit の neural_scores.load_model と同じ（bundle の features.py・model.py・config.json、CPU）。"""
    import importlib.util
    import types
    import torch
    package = "_casmi_own"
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


def score_candidates(model, feat, cfg, records, smiles: list, cache: dict) -> np.ndarray:
    """kit の neural_scores.py 41–56 行と同じ式。返り値は候補ごとの neural_score（float64）。
    構造が読めない候補は NaN（窓は段が受け取る上位より広いので、分子ごと落とすのは run.py の側で、段が受け取る候補に
    NaN があるときだけにする。kit は受け取った候補に読めない構造が 1 つでもあれば分子ごと点無し）。"""
    import torch
    ok = np.zeros(len(smiles), bool)
    fp = []
    for j, s in enumerate(smiles):
        if s not in cache:
            try:
                cache[s] = feat.structure(s, cfg["fp_bits"])[-1]
            except (ValueError, TypeError):
                cache[s] = None
        if cache[s] is not None:
            ok[j] = True
            fp.append(cache[s])
    out = np.full(len(smiles), np.nan)
    if not fp:
        return out
    with torch.inference_mode():
        F = torch.tensor(np.stack(fp), dtype=torch.float32)
        M = model.encode_molecules(F)
        cos_all, fp_all = [], []
        for st in range(0, len(records), 64):
            b = records[st:st + 64]
            x = torch.tensor(np.stack([v[0] for v in b]))
            lengths = torch.tensor([v[1] for v in b], dtype=torch.long)
            meta = torch.tensor(np.stack([v[2] for v in b]))
            adduct = torch.tensor([v[3] for v in b], dtype=torch.long)
            Z, P = model.encode_spectra(x, lengths, meta, adduct)
            cos_all.append((Z @ M.T).numpy()); fp_all.append((P @ F.T / cfg["fp_bits"]).numpy())
    cos = np.concatenate(cos_all); fps = np.concatenate(fp_all)
    combined = cos / cfg["temperature"] + cfg["fp_score_weight"] * fps
    assert np.isfinite(combined).all()
    out[ok] = combined.mean(0).astype(np.float64)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--out-dir", default=None, help="既定 outputs/local_eval/<holdout>（run.py の段 scorer が読む）")
    ap.add_argument("--limit", type=int, default=0, help="先頭 N 分子だけ（配線の確かめ用。npz は書かない）")
    args = ap.parse_args()
    from rdkit import rdBase
    if rdBase.rdkitVersion != RDKIT_VERSION:
        raise SystemExit(f"RDKit {rdBase.rdkitVersion} != {RDKIT_VERSION}（学習時と同じ版を PYTHONPATH で前に置く）")
    import pandas as pd
    import torch
    torch.set_num_threads(4)   # kit の neural_scores.score と同じ
    sys.path.insert(0, str(ROOT / "scripts/local_eval"))
    sys.path.insert(0, str(ROOT / "scripts/validate"))
    import library as L
    import run as R
    from mrr25 import read_truth
    t0 = time.time()
    bundle = Path(args.bundle)
    sha = check_bundle(bundle)
    model, feat, cfg = load_model(bundle)
    zf = np.load(R.logits_path(f"{args.holdout}_fold0"), allow_pickle=True)
    targets = {m: float(t) for m, t in zf["__targets__"]}
    truth = read_truth(R.truth_path(args.holdout))
    pool = R.load_pool()
    rule = L.hide_rule(args.holdout)
    hidden = L.drop_keys(args.holdout) if rule.get("pool") == "remove" else set()
    te = pd.read_parquet(ROOT / f"data/holdouts/{args.holdout}/test.parquet")
    te["molecule_id"] = te.molecule_id.astype(str)
    query = {m: g for m, g in te.groupby("molecule_id", sort=False)}
    per_mol, errors, cache, n_rec = {}, [], {}, {}
    mids = [m for m in truth if m in targets]
    if args.limit:
        mids = mids[:args.limit]
    for j, mid in enumerate(mids):
        idx = R.visible_window(pool, targets[mid], hidden)
        try:
            records = spectrum_records(query[mid], feat, cfg)
            if not records:
                raise ValueError("No usable spectra after the training preprocessing filters")
            n_rec[mid] = len(records)
            sc = score_candidates(model, feat, cfg, records, [pool.smiles[i] for i in idx], cache) if len(idx) else np.zeros(0)
            per_mol[mid] = (idx, sc)
        except (ValueError, TypeError) as exc:   # kit と同じ: その分子は点無し
            errors.append(dict(molecule_id=mid, error=str(exc)))
            per_mol[mid] = (np.zeros(0, np.int64), np.zeros(0))
        if (j + 1) % 25 == 0:
            print(f"OWNSCORER {j + 1}/{len(mids)} {time.time() - t0:.0f}s", flush=True)
    rec = dict(holdout=args.holdout, bundle=str(bundle), checkpoint_sha256=sha, rdkit=rdBase.rdkitVersion,
               torch=torch.__version__, n_molecules=len(mids), n_errors=len(errors), errors=errors,
               n_candidates=int(sum(len(v[0]) for v in per_mol.values())),
               n_spectra_used=int(sum(n_rec.values())), secs=round(time.time() - t0, 1))
    if args.limit:
        print(json.dumps(rec, indent=2))
        return
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / f"outputs/local_eval/{args.holdout}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / NPZ_NAME, **pack64(per_mol))
    rec["npz_sha256"] = sha256_file(out_dir / NPZ_NAME)
    (out_dir / "ownscorer_scores.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "errors"}, indent=2))


if __name__ == "__main__":
    main()
