"""Issue #350: 段 scorer（ownscorer.py の純粋な関数と run.py の段の決まり）の合成データのテスト。torch・rdkit は使わない。"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/local_eval"))
sys.path.insert(0, str(ROOT / "scripts/validate"))
import ownscorer as OS  # noqa: E402
import run as R  # noqa: E402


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


# ---------------------------------------------------------------- run.py の段の決まり

def test_stage_order_only_after_frag():
    R.check_stages(["score", "prior", "frag", "scorer"])
    for bad in (["score", "prior", "scorer", "frag"], ["score", "scorer", "prior", "frag"], ["score", "prior", "scorer"],
                ["score", "prior", "frag", "elem", "scorer"], ["score", "sanpier", "prior", "frag", "scorer"],
                ["score", "prior", "frag", "scorer", "lib"]):
        with pytest.raises(AssertionError, match="scorer"):
            R.check_stages(bad)
    R.check_stages(["score", "prior", "frag"])    # 既定の段は今までどおり通る


def test_dump_ranks_rejected_with_scorer():
    with pytest.raises(ValueError, match="scorer"):
        R.run("v3_c1", ["score", "prior", "frag", "scorer"], dump_ranks="x.csv")


def test_run_mixes_after_frag_in_source():
    # 段の順番: lists（frag の後の dedup・elem の後）を作った後に scorer_mix を呼ぶ
    src = (ROOT / "scripts/local_eval/run.py").read_text()
    i_frag = src.index("rows = frag_rerank(rows")
    i_list = src.index("lists[mid] = dedup(rows, pool, TOPN)")
    i_mix = src.index("OS.scorer_mix(lists[mid], sscores[mid])")
    assert i_frag < i_list < i_mix
