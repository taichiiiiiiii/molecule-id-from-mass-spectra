"""Issue #350: 段 scorer（ownscorer.py）の合成データのテスト。torch は使わない（rdkit は mrr25 の to_key だけ）。"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/local_eval"))
sys.path.insert(0, str(ROOT / "scripts/validate"))
import ownscorer as OS  # noqa: E402


# ---------------------------------------------------------------- モデルの拒否

def _bundle(tmp_path, payload: bytes, fold=0):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / OS.CHECKPOINT).write_bytes(payload)
    if fold is not None:
        (tmp_path / "fold_audit.json").write_text(json.dumps({"fold": fold}))
    return tmp_path, hashlib.sha256(payload).hexdigest()


def test_fold0_sha_is_pinned_and_not_forbidden():
    assert len(OS.FOLD0_SHA256) == 64 and OS.FOLD0_SHA256 not in OS.FORBIDDEN_SHA256
    assert sorted(OS.FORBIDDEN_SHA256.values()) == ["fold1", "fold2", "fold3", "fold4", "full"]
    # full は #314 の Model（taichiiiii/casmi26-own-scorer/PyTorch/full/1）と同じ sha
    assert OS.FORBIDDEN_SHA256["f89dce3e5e8baaf5d1fdd0b3ee33282e18d9e5bb787d432eebe32d6f6b0f3029"] == "full"


def test_check_bundle_accepts_expected(tmp_path):
    b, sha = _bundle(tmp_path, b"fold0 weights")
    assert OS.check_bundle(b, expected=sha) == sha


def test_check_bundle_rejects_forbidden(tmp_path, monkeypatch):
    b, sha = _bundle(tmp_path, b"full weights")
    monkeypatch.setitem(OS.FORBIDDEN_SHA256, sha, "full")
    with pytest.raises(OS.ModelRejected, match="full"):
        OS.check_bundle(b, expected=sha)   # 期待の値と同じでも、禁止の sha なら拒む


def test_check_bundle_rejects_unknown_and_other_fold(tmp_path):
    b, sha = _bundle(tmp_path / "a", b"something else")
    with pytest.raises(OS.ModelRejected, match="fold 0 の sha256 と違う"):
        OS.check_bundle(b)
    b, sha = _bundle(tmp_path / "b", b"fold3 weights", fold=3)
    with pytest.raises(OS.ModelRejected, match="fold が 3"):
        OS.check_bundle(b, expected=sha)


def test_default_expected_reads_constant_at_call_time(tmp_path, monkeypatch):
    b, sha = _bundle(tmp_path, b"x")
    monkeypatch.setattr(OS, "FOLD0_SHA256", sha)
    assert OS.check_bundle(b) == sha


# ---------------------------------------------------------------- 式と窓

def _ref_mix(rows, nmap):
    n = len(rows)
    c = -np.arange(1, n + 1, dtype=float)
    s = np.array([nmap[i] for _, i in rows], float)
    f = ((c - c.mean()) / c.std() + (s - s.mean()) / s.std()) / 2
    return [rows[o] for o in sorted(range(n), key=lambda k: (-f[k], k))]


def test_mix_formula_matches_reference():
    rng = np.random.default_rng(0)
    rows = [(float(x), 100 + j) for j, x in enumerate(np.sort(rng.random(40))[::-1])]
    nmap = {i: float(rng.normal()) for _, i in rows}
    got, why = OS.scorer_mix(rows, nmap)
    assert why == "mixed" and got == _ref_mix(rows, nmap)
    assert sorted(got) == sorted(rows)           # 候補の集合は変えない


def test_mix_uses_rank_not_carried_score():
    rows = [(5.0, 1), (100.0, 2), (-3.0, 3)]     # タプルの点（frag の前の prior の点）は使わない
    nmap = {1: 0.0, 2: 0.0, 3: 0.1}
    got, _ = OS.scorer_mix(rows, nmap)
    assert got == _ref_mix(rows, nmap)


def test_mix_window_is_all_rows_not_top_k():
    # 60 候補。z は 60 候補の全部で取る（上位 25 で切ると 26 位以下が動けない）
    rows = [(0.0, j) for j in range(60)]
    nmap = {j: 0.0 for j in range(60)}
    nmap[59] = 1000.0                             # 最下位の候補だけスコアラーの点が飛び抜けて高い
    got, why = OS.scorer_mix(rows, nmap)
    assert why == "mixed" and got == _ref_mix(rows, nmap)
    assert got.index((0.0, 59)) < 25              # 窓の全部で z を取るので上位 25 に入る
    # 上位 25 だけで z を取った場合とは違う並びになる
    top = rows[:25]
    assert OS.scorer_mix(top, nmap)[0] == top     # 上位 25 の中では点が全部同じ → flat でそのまま


def test_mix_ties_keep_control_order():
    rows = [(0.0, 1), (0.0, 2), (0.0, 3), (0.0, 4)]
    nmap = {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}      # 点は順位と逆向きで、z が打ち消し合う → 全部同点
    got, why = OS.scorer_mix(rows, nmap)
    assert why == "mixed" and got == rows


def test_mix_keeps_control_when_unusable():
    rows = [(0.0, 1), (0.0, 2), (0.0, 3)]
    assert OS.scorer_mix(rows[:1], {1: 1.0}) == (rows[:1], "lt2")
    assert OS.scorer_mix(rows, {1: 1.0, 2: 2.0}) == (rows, "no_scores")              # 欠け
    assert OS.scorer_mix(rows, {1: 1.0, 2: float("nan"), 3: 0.0}) == (rows, "no_scores")   # 構造が読めない候補
    assert OS.scorer_mix(rows, {1: 2.0, 2: 2.0, 3: 2.0}) == (rows, "flat")
    assert OS.scorer_mix(rows, {}) == (rows, "no_scores")                              # 使えるスペクトルが無い分子


# ---------------------------------------------------------------- npz の形

def test_pack64_roundtrip_keeps_float64(tmp_path):
    per = {"a": (np.array([3, 1]), np.array([1.0000000001, 2.0])), "b": (np.zeros(0, int), np.zeros(0)),
           "c": (np.array([7]), np.array([np.nan]))}
    np.savez(tmp_path / "x.npz", **OS.pack64(per))
    got = OS.load_scores(tmp_path / "x.npz")
    assert list(got) == ["a", "b", "c"] and got["b"] == {}
    assert got["a"] == {3: 1.0000000001, 1: 2.0}   # float32 に丸めない
    assert np.isnan(got["c"][7])


# ---------------------------------------------------------------- スペクトルの行（kit の neural_scores と同じ選び方）

def test_spectrum_records_uses_every_spectrum_and_kit_filters():
    import pandas as pd

    class Feat:
        @staticmethod
        def peaks(mz, it, prec, max_peaks):
            if len(mz) == 0:
                raise ValueError("No valid peaks")
            return np.zeros((max_peaks, 4)), len(mz)

        @staticmethod
        def metadata(prec, adduct, mode, ce):
            return np.zeros(4), 1

    rows = [dict(ms2_mzs=np.arange(5.0), ms2_normalized_intensities=np.ones(5), precursor_mz=100.0, adduct="[M+H]+",
                 ionization_mode="positive", collision_energy_ev=np.array([20.0])) for _ in range(20)]
    rows[3]["ms2_mzs"] = np.arange(2.0); rows[3]["ms2_normalized_intensities"] = np.ones(2)   # min_peaks 未満
    rows[4]["ms2_mzs"] = np.zeros(0); rows[4]["ms2_normalized_intensities"] = np.zeros(0)     # ValueError
    rec = OS.spectrum_records(pd.DataFrame(rows), Feat, dict(max_peaks=96, min_peaks=3))
    assert len(rec) == 18                         # 16 本で切らない（kit は全部使う）


# ---------------------------------------------------------------- 判定の規則（#350 の事前登録）

def _sets(**kw):
    base = {h: dict(lo=0.0, hi=0.0, n_changed=1) for h in OS.HOLDOUTS}
    base["v3_c2"] = dict(lo=0.0, hi=0.0, n_changed=0)
    for h, v in kw.items():
        base[h] = {**base[h], **v}
    return base


def test_verdict_adopt():
    assert OS.verdict(_sets(v3_c1=dict(lo=0.001, hi=0.05), v3_c2n=dict(lo=-0.02, hi=0.03), enveda_v1=dict(lo=-0.01, hi=0.04))) == "adopt"


def test_verdict_c2_alone_cannot_adopt_and_c2_change_halts():
    assert OS.verdict(_sets(v3_c2=dict(lo=0.1, hi=0.2, n_changed=0),
                            v3_c1=dict(lo=-0.01, hi=0.03), v3_c2n=dict(lo=-0.01, hi=0.03), enveda_v1=dict(lo=-0.01, hi=0.03))) == "wide"
    assert OS.verdict(_sets(v3_c2=dict(n_changed=1), v3_c1=dict(lo=0.05, hi=0.1))) == "halt"


def test_verdict_reject_by_harm_or_small():
    # どれか 1 つで上限 < 0（ほかが良くても）
    assert OS.verdict(_sets(v3_c1=dict(lo=0.01, hi=0.05), enveda_v1=dict(lo=-0.06, hi=-0.001))) == "reject"
    # 3 集合すべてで上限 < +0.02
    assert OS.verdict(_sets(v3_c1=dict(lo=-0.03, hi=0.019), v3_c2n=dict(lo=-0.03, hi=0.0199), enveda_v1=dict(lo=-0.025, hi=0.01))) == "reject"


def test_verdict_wide_and_boundaries():
    assert OS.verdict(_sets(v3_c1=dict(lo=-0.03, hi=0.05), v3_c2n=dict(lo=-0.01, hi=0.01), enveda_v1=dict(lo=-0.01, hi=0.01))) == "wide"
    # 下限ちょうど −0.02 は許す、上限ちょうど 0 は「悪くした」と言わない、ちょうど +0.02 は「小さい」に入らない
    assert OS.verdict(_sets(v3_c1=dict(lo=0.0001, hi=0.04), v3_c2n=dict(lo=-0.02, hi=0.0), enveda_v1=dict(lo=-0.02, hi=0.02))) == "adopt"
    assert OS.verdict(_sets(v3_c1=dict(lo=-0.021, hi=0.02), v3_c2n=dict(lo=-0.02, hi=0.0), enveda_v1=dict(lo=-0.02, hi=0.0))) == "wide"


def test_verdict_requires_all_sets():
    s = _sets(); del s["enveda_v1"]
    with pytest.raises(AssertionError):
        OS.verdict(s)


def test_ctrl_sha_pins():
    assert OS.CTRL_SHA256["v3_c1"].startswith("821c05b5") and OS.CTRL_SHA256["v3_c2"].startswith("1b561bc0")
    assert OS.CTRL_SHA256["v3_c2n"].startswith("3a02683a") and OS.CTRL_SHA256["enveda_v1"].startswith("bd5cc28c")


# ---------------------------------------------------------------- 段: 対照の最終の並びの取り出しと、段の通し（偽の run）

def test_head_of_deep():
    assert OS.head_of_deep(list(range(100)), 60) == list(range(60))
    assert OS.head_of_deep([5, 4, 3], 60) == [5, 4, 3]


def test_read_deep_checks_rank_order(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("molecule_id,rank,pool_row,key,smiles\na,1,7,K,C\na,2,3,K2,CC\nb,1,9,K3,CCC\n")
    assert OS.read_deep(p) == {"a": [7, 3], "b": [9]}
    p.write_text("molecule_id,rank,pool_row,key,smiles\na,2,7,K,C\n")
    with pytest.raises(AssertionError):
        OS.read_deep(p)


def _fake_env(tmp_path, monkeypatch, nmap_a):
    """偽の run モジュール: 分子 a の深い順位は pool 行 0..69（対照の最終の並びは先頭 60）、分子 z はロジットに無い。"""
    import csv
    smiles = [f"C{'C' * j}O" for j in range(70)]
    out = tmp_path / "outputs/local_eval/v3_c1"
    out.mkdir(parents=True)
    (tmp_path / "truth.csv").write_text("molecule_id,smiles\na,CCCCCCCCCCCCCCCCCCCCO\nz,CCO\n")   # 正解 = 行 19

    def fake_run(h, stages, dump_ranks=None):
        assert stages == ["score", "prior", "frag"] and dump_ranks is not None
        with open(dump_ranks, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["molecule_id", "rank", "pool_row", "key", "smiles"])
            for r in range(70):
                w.writerow(["a", r + 1, r, f"K{r}", smiles[r]])
        with open(out / "submission_score+prior+frag.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["molecule_id", "smiles"])
            w.writerow(["a", ";".join(smiles[:25])]); w.writerow(["z", ""])
        return dict(mrr25=0.05)

    fake = types.SimpleNamespace(run=fake_run, load_pool=lambda: types.SimpleNamespace(smiles=smiles), TOPN=60, K=25,
                                 truth_path=lambda h: tmp_path / "truth.csv")
    monkeypatch.setitem(sys.modules, "run", fake)
    monkeypatch.setattr(OS, "ROOT", tmp_path)
    per = {"a": (np.arange(70), np.array([nmap_a.get(i, 0.0) for i in range(70)])), "z": (np.zeros(0, int), np.zeros(0))}
    np.savez(out / OS.NPZ_NAME, **OS.pack64(per))
    (out / "ownscorer_scores.json").write_text(json.dumps(dict(checkpoint_sha256=OS.FOLD0_SHA256,
                                                                npz_sha256=OS.sha256_file(out / OS.NPZ_NAME))))
    return out, smiles


def test_stage_mixes_on_control_final_list(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    nmap = {i: 0.0 for i in range(70)}
    nmap[19] = 50.0    # 正解（対照 20 位）の点が高い
    nmap[65] = 1e6     # 対照の最終の並び（上位 60）の外。混ぜる窓に入らないので上がらない
    out, smiles = _fake_env(tmp_path, monkeypatch, nmap)
    monkeypatch.setitem(OS.CTRL_SHA256, "v3_c1", None)
    with pytest.raises(AssertionError, match="対照の出力"):
        OS.cmd_stage(types.SimpleNamespace(holdout="v3_c1"))   # 対照の sha256 が固定の値と違えば止まる
    monkeypatch.setitem(OS.CTRL_SHA256, "v3_c1", OS.sha256_file(out / "submission_score+prior+frag.csv"))
    res = OS.cmd_stage(types.SimpleNamespace(holdout="v3_c1"))
    sub = OS.read_sub(out / "submission_score+prior+frag+scorer.csv")
    exp = OS.scorer_mix([(0.0, i) for i in range(60)], nmap)[0]
    assert sub["a"] == [smiles[i] for _, i in exp[:25]] and sub["z"] == []
    assert smiles[65] not in sub["a"] and sub["a"][0] == smiles[19]
    assert res["scorer_reasons"] == {"mixed": 1} and res["mrr25"] == 0.5


def test_stage_rejects_npz_of_other_model(tmp_path, monkeypatch):
    out, _ = _fake_env(tmp_path, monkeypatch, {})
    (out / "ownscorer_scores.json").write_text(json.dumps(dict(checkpoint_sha256="f89dce3e", npz_sha256="x")))
    with pytest.raises(AssertionError, match="fold 0"):
        OS.cmd_stage(types.SimpleNamespace(holdout="v3_c1"))
