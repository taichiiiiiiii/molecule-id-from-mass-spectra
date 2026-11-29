#!/usr/bin/env python3
"""
Issue #350: v3 の段 `scorer`。自前スコアラー（#314、scorer-train-v80 の構成で自分で学習したもの）の fold 0 だけで、
縮小版の候補窓の各候補に点を付け、score,prior,frag の後の最終の並びの上で混ぜる。

    # 1. 点（torch・rdkit 2026.03.3。outputs/local_eval/<h>/ownscorer_scores.npz と .json）
    PYTHONPATH=<rdkit 2026.03.3 の dir> .venv/bin/python scripts/local_eval/ownscorer.py score --holdout v3_c1
    # 2. 段（--stages score,prior,frag,scorer に当たる。対照を回し直して sha256 を確かめ、
    #    submission_score+prior+frag+scorer.csv と result_… を書く）
    .venv/bin/python scripts/local_eval/ownscorer.py stage --holdout v3_c1
    # 3. 判定（4 集合の区間と #350 の採否。outputs/local_eval/ownscorer_judge.json）
    .venv/bin/python scripts/local_eval/ownscorer.py judge

run.py は kernels/version_a・bag5 に埋め込まれていて #308 とのバイト一致がテストで固定されているので、変えない。
段 2 は run.run(--stages score,prior,frag, dump_ranks=…) の深い順位から対照の最終の並びを取り出して混ぜる。

定義（#350 の事前登録のとおり）:
- モデル: 自前の fold 0 の final_model.pt だけ（sha256 を FOLD0_SHA256 で固定）。full と fold 1〜4 は v3 の正解を学習しているので拒む
- 推論: kit の neural_scores.py と同じ。分子の照会スペクトルをすべて使い（kit の peaks / metadata、ピーク数 < min_peaks は飛ばす）、
  候補の点 = スペクトルごとの cos/temperature + fp_score_weight·fp の平均（= neural_score）。CPU、fp32、torch のスレッドは 4
- 候補の指紋は kit の features.structure（学習と同じ rdkit 2026.03.3 を前に置く。版が違えば止まる）
- 候補 = run.py の visible_window の全行（±10 ppm、pool: remove の集合は drop_keys を除く）。npz の idx は run.py の Pool の添字
- 使えるスペクトルが無い分子は、kit と同じく点無し（npz に分子は入るが候補 0 行）。構造が読めない候補は NaN。
  段 2 では、段が受け取る候補に点の無いもの（NaN・欠け）が 1 つでもある分子は対照の並びのまま（kit と同じく分子ごと）
- 点の出力: outputs/local_eval/<h>/ownscorer_scores.npz（mids, offsets, idx, n。n は float64）と ownscorer_scores.json（記録）

純粋な関数（CI でテストする）は torch・rdkit を import しない（判定の compare は mrr25 を使う）。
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


def cmd_score(args) -> None:
    """npz を作る（torch・rdkit 2026.03.3）。"""
    from rdkit import rdBase
    if rdBase.rdkitVersion != RDKIT_VERSION:
        raise SystemExit(f"RDKit {rdBase.rdkitVersion} != {RDKIT_VERSION}（学習時と同じ版を PYTHONPATH で前に置く）")
    import pandas as pd
    import torch
    torch.set_num_threads(4)   # kit の neural_scores.score と同じ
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
               n_nan=int(sum(int(np.isnan(v[1]).sum()) for v in per_mol.values())),
               n_spectra_used=int(sum(n_rec.values())), secs=round(time.time() - t0, 1))
    if args.limit:
        print(json.dumps(rec, indent=2))
        return
    out_dir = ROOT / f"outputs/local_eval/{args.holdout}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / NPZ_NAME, **pack64(per_mol))
    rec["npz_sha256"] = sha256_file(out_dir / NPZ_NAME)
    (out_dir / NPZ_NAME.replace(".npz", ".json")).write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "errors"}, indent=2))


# ---------------------------------------------------------------- 段（run.py を変えずに、対照の最終の並びの上で混ぜる）
# run.py は kernels/version_a・bag5 などに埋め込まれていて、#308 とのバイト一致がテストで固定されているので変えない。
# 対照の最終の並び（frag の後の重複除去した上位 TOPN）は run.run(..., dump_ranks=...) の深い順位の先頭 min(TOPN, 行数)。
# （deep_list = lists[mid] + 窓の残り。lists[mid] は窓の重複除去した全キーのうち上位 min(TOPN, キー数)）

def head_of_deep(deep: list, topn: int) -> list:
    """深い順位（1 分子分、順位順の pool 行）から、対照の最終の並び（先頭 min(topn, 行数)）を取り出す。"""
    return list(deep[:min(topn, len(deep))])


def read_deep(path: Path) -> dict:
    """run.write_ranks の CSV → {mid: [pool 行, …]}（rank 順）。"""
    import csv
    out: dict = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["molecule_id"], []).append((int(r["rank"]), int(r["pool_row"])))
    for m, v in out.items():
        assert [k for k, _ in v] == list(range(1, len(v) + 1)), m
        out[m] = [i for _, i in v]
    return out


def read_sub(path: Path) -> dict:
    import csv
    with open(path, newline="") as f:
        return {r["molecule_id"]: (r["smiles"].split(";") if r["smiles"] else []) for r in csv.DictReader(f)}


def cmd_stage(args) -> dict:
    """--stages score,prior,frag,scorer に当たるもの。対照を回し直し（sha256 を確かめる）、その最終の並びの全部の中で混ぜる。"""
    import csv
    import run as R
    from mrr25 import calculate_mrr25, read_truth
    h = args.holdout
    t0 = time.time()
    out_dir = ROOT / f"outputs/local_eval/{h}"
    spath = out_dir / NPZ_NAME
    srec = json.loads(spath.with_suffix(".json").read_text())
    assert srec["checkpoint_sha256"] == FOLD0_SHA256, "点が fold 0 のモデルのものでない"
    ssha = sha256_file(spath)
    assert srec["npz_sha256"] == ssha, "npz が記録（json）と違う"
    sscores = load_scores(spath)
    deep_path = out_dir / "ownscorer_ctrl_ranks.csv"
    ctrl = R.run(h, ["score", "prior", "frag"], dump_ranks=deep_path)
    csub = out_dir / "submission_score+prior+frag.csv"
    csha = sha256_file(csub)
    assert csha == CTRL_SHA256[h], f"対照の出力が固定の sha256 と違う: {csha}"
    pool = R.load_pool()
    deep = read_deep(deep_path)
    cpred = read_sub(csub)
    truth = read_truth(R.truth_path(h))
    preds, reasons = {}, {}
    for mid in truth:
        if mid not in deep:
            assert cpred[mid] == [], mid   # 対照でも候補無し（ロジットに無い分子）
            preds[mid] = []
            continue
        head = head_of_deep(deep[mid], R.TOPN)
        assert [pool.smiles[i] for i in head[:R.K]] == cpred[mid], f"{mid}: 深い順位の先頭が対照の submission と違う"
        rows, why = scorer_mix([(0.0, i) for i in head], sscores[mid])
        reasons[why] = reasons.get(why, 0) + 1
        preds[mid] = [pool.smiles[i] for _, i in rows[:R.K]]
    tag = "score+prior+frag+scorer"
    vsub = out_dir / f"submission_{tag}.csv"
    with open(vsub, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["molecule_id", "smiles"])
        for mid, c in preds.items():
            w.writerow([mid, ";".join(c)])
    res = dict(holdout=h, stages=["score", "prior", "frag", "scorer"], n=len(truth),
               mrr25=round(calculate_mrr25(truth, preds), 4), ctrl_mrr25=ctrl["mrr25"], ctrl_sha256=csha,
               sha256=sha256_file(vsub), scorer_npz_sha256=ssha, scorer_checkpoint_sha256=srec["checkpoint_sha256"],
               scorer_reasons=reasons, secs=round(time.time() - t0, 1))
    (out_dir / f"result_{tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


# ---------------------------------------------------------------- 判定（#350 の事前登録）
HOLDOUTS = ("v3_c1", "v3_c2", "v3_c2n", "enveda_v1")
C2 = "v3_c2"
CTRL_SHA256 = {   # 今の main の --stages score,prior,frag（#350 で回し直して一致を確かめた値）
    "v3_c1": "821c05b56b4284c30a63a951a3989c4a6c8b815faecdf163238c2ed561d3ad18",
    "v3_c2": "1b561bc0dfc26adddeef3d001dc454738c9525752f2e112f2ed9b4c4fee175be",
    "v3_c2n": "3a02683a3c51ce91cfe3bb653159b74db095b733beb72447f1ebea8bc114cea4",
    "enveda_v1": "bd5cc28c24ba946c58678de8edaf46d2a7ea7522abfff881d0109048a9ac28a9",
}
MARGIN = -0.02   # 下限の許容
SMALL = 0.02     # 「効いても小さい」の上限


def verdict(sets: dict, c2: str = C2) -> str:
    """sets = {集合: dict(lo, hi, n_changed)}（丸める前の値）。'adopt' / 'reject' / 'wide' / 'halt'（v3_c2 で差が 0 でない）。
    採: すべての集合で lo ≥ −0.02、かつ c2 以外の 1 つ以上で lo > 0。
    不採: 採でなく、どれか 1 つで hi < 0、または c2 以外のすべてで hi < +0.02。区間が広い: それ以外。"""
    assert set(sets) == set(HOLDOUTS) or c2 not in HOLDOUTS, "集合が欠けている"
    if c2 in sets and sets[c2]["n_changed"] != 0:
        return "halt"
    others = [v for k, v in sets.items() if k != c2]
    assert others, "c2 以外の集合が無い"
    if all(v["lo"] >= MARGIN for v in sets.values()) and any(v["lo"] > 0 for v in others):
        return "adopt"
    if any(v["hi"] < 0 for v in sets.values()) or all(v["hi"] < SMALL for v in others):
        return "reject"
    return "wide"


def compare(truth: dict, ctrl: dict, var: dict) -> dict:
    """分子ごとの rr（mrr25.reciprocal_rank(to_key(正解), 上位 25)、net_mde.py と同じ）の差と区間・内訳。"""
    import mrr25
    from evaluate import paired_bootstrap
    mids = sorted(truth)
    keys = {m: mrr25.to_key(truth[m]) for m in mids}
    rc = np.array([mrr25.reciprocal_rank(keys[m], ctrl.get(m, [])) for m in mids])
    rv = np.array([mrr25.reciprocal_rank(keys[m], var.get(m, [])) for m in mids])
    lo, hi = paired_bootstrap(rv, rc)
    d = rv - rc
    top1 = sum(1 for m in mids if (ctrl.get(m) or [None])[0] != (var.get(m) or [None])[0])
    return dict(n=len(mids), mrr_ctrl=float(rc.mean()), mrr_var=float(rv.mean()), diff=float(d.mean()), lo=lo, hi=hi,
                better=int((d > 0).sum()), worse=int((d < 0).sum()), same=int((d == 0).sum()), n_changed=int((d != 0).sum()),
                top1_changed_label_free=top1)


def cmd_judge(args) -> dict:
    from mrr25 import read_truth
    import run as R
    sets = {}
    for h in HOLDOUTS:
        d = ROOT / f"outputs/local_eval/{h}"
        csub, vsub = d / "submission_score+prior+frag.csv", d / "submission_score+prior+frag+scorer.csv"
        assert sha256_file(csub) == CTRL_SHA256[h], f"{h}: 対照の sha256 が違う"
        sets[h] = compare(read_truth(R.truth_path(h)), read_sub(csub), read_sub(vsub))
        sets[h]["var_sha256"] = sha256_file(vsub)
    res = dict(sets=sets, verdict=verdict(sets), rule=dict(margin=MARGIN, small=SMALL, boot="evaluate.paired_bootstrap 2000 回・seed 0・百分位"))
    out = ROOT / "outputs/local_eval/ownscorer_judge.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("score", help="npz を作る（torch・rdkit 2026.03.3）")
    a.add_argument("--holdout", required=True)
    a.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    a.add_argument("--limit", type=int, default=0, help="先頭 N 分子だけ（配線の確かめ用。npz は書かない）")
    b = sub.add_parser("stage", help="対照を回し直して sha256 を確かめ、段 scorer の submission を書く")
    b.add_argument("--holdout", required=True, choices=HOLDOUTS)
    sub.add_parser("judge", help="4 集合の区間と #350 の判定")
    args = ap.parse_args()
    for q in ("scripts/local_eval", "scripts/validate", "scripts/ranker"):
        sys.path.insert(0, str(ROOT / q))
    dict(score=cmd_score, stage=cmd_stage, judge=cmd_judge)[args.cmd](args)


if __name__ == "__main__":
    main()
