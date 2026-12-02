"""#317 段 1 のずれの下流への影響（ランカーの 1 位の一致）の集計のテスト（12/02 昼 項目 1）。合成の 2 組で確かめる。"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import s1local_downstream as D  # noqa: E402


def test_top1_agree_same_and_different():
    k = ["p1", "p2", "p3"]
    assert D.compare_group(k, [3, 2, 1], k, [3.1, 2, 1])["top1_agree"] is True
    r = D.compare_group(k, [3, 2, 1], k, [1, 2, 3])
    assert r["top1_agree"] is False and r["top_tie"] is False


def test_tie_rule_sets_overlap():
    k = ["p1", "p2", "p3"]
    # ref の最高点が p1・p2 の同点、new は p2 だけ → 重なるので一致、同点あり
    r = D.compare_group(k, [5, 5, 1], k, [4, 6, 1])
    assert r["top1_agree"] is True and r["top_tie"] is True
    # ref 同点 p1・p2、new は p3 → 重ならない
    r = D.compare_group(k, [5, 5, 1], k, [0, 1, 9])
    assert r["top1_agree"] is False and r["top_tie"] is True


def test_match_by_key_not_position():
    # new 側は並びが違うが同じ候補が 1 位
    r = D.compare_group(["a", "b", "c"], [9, 1, 0], ["c", "a", "b"], [0, 9, 1])
    assert r["top1_agree"] is True and r["order_equal"] is False and r["keyset_equal"] is True
    assert r["tau"] == pytest.approx(1.0)
    assert r["score_absdiff_max"] == pytest.approx(0.0)
    assert D.compare_group(["a", "b"], [1.0, 0.5], ["b", "a"], [0.25, 1.5])["score_absdiff_max"] == pytest.approx(0.5)


def test_overlap25_and_small_groups():
    n = 30
    keys = [f"p{i}" for i in range(n)]
    s = np.arange(n, 0, -1).astype(float)
    s2 = s.copy(); s2[0], s2[29] = s[29], s[0]      # 1 位を最下位へ → 上位 25 から 1 つ抜け 1 つ入る
    r = D.compare_group(keys, list(s), keys, list(s2))
    assert r["overlap25"] == pytest.approx(24 / 25)
    r = D.compare_group(keys[:4], [4, 3, 2, 1], keys[:4], [4, 3, 1, 2])
    assert r["overlap25"] == pytest.approx(1.0)       # min(25, n) = 4


def test_kendall_tau_b():
    assert D.kendall_tau_b([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert D.kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert D.kendall_tau_b([1], [1]) is None
    assert D.kendall_tau_b([1, 1, 1], [1, 2, 3]) is None
    scipy = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, 40).astype(float); b = a + rng.integers(0, 3, 40)
    assert D.kendall_tau_b(a, b) == pytest.approx(scipy.kendalltau(a, b).statistic)


def test_summarize_excludes_singletons_and_splits_tied():
    per = {
        0: D.compare_group(["a", "b"], [2, 1], ["a", "b"], [2, 1]),       # 一致
        1: D.compare_group(["a", "b"], [2, 1], ["a", "b"], [1, 2]),       # 不一致（同点の付加イオンの群）
        2: D.compare_group(["a"], [1], ["a"], [5]),                       # 候補 1 件 → 対象外
        3: D.compare_group(["a", "b", "c"], [3, 3, 0], ["a", "b", "c"], [0, 3, 1]),  # 同点の 1 位、重なる → 一致
    }
    s = D.summarize(per, {1})
    assert s["all"]["n_groups"] == 4 and s["all"]["n_eligible"] == 3 and s["all"]["n_single"] == 1
    assert s["all"]["n_top1_agree"] == 2 and s["all"]["top1_rate"] == pytest.approx(2 / 3)
    assert s["all"]["n_top_tie"] == 1
    assert s["tied_adduct"]["n_eligible"] == 1 and s["tied_adduct"]["top1_rate"] == 0.0
    assert s["untied"]["top1_rate"] == pytest.approx(1.0)


def test_verdict_line_and_weak_label():
    s = {"all": {"top1_rate": 0.95}}
    assert D.verdict(s, "decisive")["pass_"] is True
    assert D.verdict({"all": {"top1_rate": 0.9499}}, "decisive")["pass_"] is False
    w = D.verdict(s, "weak")
    assert w["judged"] is False and "pass_" not in w


def test_load_side_builds_ranker_order(tmp_path):
    # rows（2 群）と族 1 つ、ctx 1 本の合成
    feats = ["b1", "famx__f2", "b0", "famx__f1"]
    g = np.array([0, 0, 0, 1, 1])
    X = np.arange(10, dtype=np.float32).reshape(5, 2)      # 基本列 b0, b1
    np.savez(tmp_path / "rows_0.npz", X=X, y=np.zeros(5), g=g, features=np.array(["b0", "b1"]))
    F = np.arange(10, 20, dtype=np.float32).reshape(5, 2)  # 族の列 f1, f2
    (tmp_path / "feats" / "famx").mkdir(parents=True)
    np.savez(tmp_path / "feats" / "famx" / "ctx_s0_c000.npz", ug=np.array([0, 1]), n=np.array([3, 2]), F=F,
             names=np.array(["f1", "f2"]))
    recs = [dict(gid=0, n_cand=3, pid=np.array([5, -1, 7]), key_gen=["KG"]),
            dict(gid=1, n_cand=2, pid=np.array([1, 2]), key_gen=[])]
    with open(tmp_path / "ctx_s0_c000.pkl", "wb") as fh:
        pickle.dump(recs, fh)
    side = D.load_side(tmp_path / "rows_0.npz", tmp_path / "feats", [tmp_path / "ctx_s0_c000.pkl"], feats)
    assert side[0]["keys"] == ["p5", "g:KG", "p7"]
    np.testing.assert_array_equal(side[0]["X"][:, 0], X[:3, 1])     # b1
    np.testing.assert_array_equal(side[0]["X"][:, 1], F[:3, 1])     # famx__f2
    np.testing.assert_array_equal(side[1]["X"][:, 2], X[3:, 0])     # b0
    np.testing.assert_array_equal(side[1]["X"][:, 3], F[3:, 0])     # famx__f1


def test_load_side_rejects_count_mismatch(tmp_path):
    np.savez(tmp_path / "rows_0.npz", X=np.zeros((2, 1), np.float32), y=np.zeros(2), g=np.array([0, 0]),
             features=np.array(["b0"]))
    with open(tmp_path / "c.pkl", "wb") as fh:
        pickle.dump([dict(gid=0, n_cand=3, pid=np.array([1, 2, 3]), key_gen=[])], fh)
    with pytest.raises(AssertionError):
        D.load_side(tmp_path / "rows_0.npz", tmp_path / "feats", [tmp_path / "c.pkl"], ["b0"])
