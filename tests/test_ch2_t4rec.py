"""#387 (a)(c) 第 2 段: T4 の経路の記録の包みと記録の段（scripts/submit/ch2_t4rec.py）、変種の生成器
（scripts/submit/make_ttp_ownfp_lgbm_ch2_kernel.py）のテスト。どれも CI で動く（偽の engine・V1FE・バンク）。

- 包み: 組は V.run の前に作る、例外は key 空・点 None で投げ直す、rank_score の値は直前の組に付く、止めた後は積まない
- 記録の段: (C) の回し直しが (T) の list を増やさない、finally で (C) の物が消える、(C) の Engine に CH2 のラッパーが無ければ
  failed、done・failed・skipped のどれか 1 行だけが出る
- 生成したセル 37・39 の足した部分を偽の scope で exec し、端から端まで（OWN_CH2 の 3 行、CH2_T4REC done、(C) の Engine に
  CH2 のラッパー、後始末、採点の再実行・p5tail の過程では包まない）
- 生成器: 版 1 のノートとの差（difflib で固定）、metadata の差、送る大きさ < 1,000,000 B
- 凍結のセル 50（#387 7435152438 (i)）: 再実行で動く行の本文が直す前と同じ、commit run では 35〜38 行目の assert の代わりに
  E004_SMOKE_CHECK の 2 行を出して進む、39〜40 行目は残る（偽の scope で exec）
"""
import contextlib
import difflib
import gc
import hashlib
import io
import json
import sys
import types
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "scripts" / "submit"
sys.path.insert(0, str(SUB))
import ch2_t4rec as T  # noqa: E402
import make_ttp_ownfp_lgbm_ch2_kernel as VG  # noqa: E402
import make_ttp_ownfp_lgbm_kernel as G  # noqa: E402

NB = 8
FEATURES = ("f0", "f1")


# ------------------------------------------------------------------------------------------------ fakes
class Obj:
    """weakref を付けられる入れ物。"""
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeChem:
    @staticmethod
    def standardize_smiles(s):
        return s

    @staticmethod
    def score_key(s):
        return "K:" + s

    @staticmethod
    def mol_props(s):
        return ("C", 100.0, 3)

    @staticmethod
    def raw_fingerprint(s):
        h = int(hashlib.sha256(s.encode()).hexdigest(), 16)
        return np.array([(h >> i) & 1 for i in range(NB)], np.uint8)


class FakeFrag:
    @staticmethod
    def fragments_for_smiles(s):
        return ("frags", s)


class FakePool:
    nbits = NB
    bits = np.arange(NB)
    key = ["P0", "P1", "P2"]
    mass = np.array([100.0, 100.0005, 300.0])

    def window(self, target, ppm):
        return np.flatnonzero(np.abs(self.mass - target) <= target * ppm * 1e-6)


def make_engine(tag):
    cfg = SimpleNamespace(gen_min_sim=0.5, gen_n_analog=2, gen_tol_da=0.01, ppm_win=10.0,
                          gen_max_per_parent=60, gen_max_total=150)
    L = SimpleNamespace(struct_smiles={1: "CCCCCO", 2: "CCOC(=O)C"})
    train_fp = np.packbits(np.eye(4, NB, dtype=np.uint8), axis=1)
    return Obj(cfg=cfg, pool=FakePool(), L=L, train_fp=train_fp, _last_gen=None, tag=tag)


class FakeV1FE:
    """V1FE の形だけ: 構築で E.generate を記録つきの generate_rec に替える（hooks_v1.install の代わり）。"""
    def __init__(self, E, fe_paths=(), families=(), device="cpu", fail_on=None):
        self.E, self.device, self.fail_on = E, device, fail_on

        def generate_rec(analogs, target, exclude_keys):
            out = [dict(key="G0", smiles="G0", parent=1)]
            E._last_gen = out
            return out
        E.generate = generate_rec

    def run(self, spectra, target):
        if self.fail_on is not None and target == self.fail_on:
            raise RuntimeError("boom")
        an = [(1, 0.9, 0.0, False), (2, 0.4, 0.0, False)] if spectra.get("an", True) else []
        win = {self.E.pool.key[c] for c in self.E.pool.window(target, self.E.cfg.ppm_win)}
        gen = self.E.generate(an, target, win)
        keys = sorted(win) + [g["key"] for g in gen]
        n = len(keys)
        C = SimpleNamespace(key=keys, pid=np.arange(n))
        X = np.tile(np.arange(n, dtype=np.float64)[:, None], (1, 2)) * (1.0 + (self.device == "cpu") * 1e-9)
        F = np.ones((n, 1))
        return C, X, F, ["g0"], dict(lib_max=0.5)


def rank_score_plain(X, names):
    return X[:, 0] * 0.5 - X[:, 1] * 0.0


def make_mols(targets):
    return [(f"m{i}", SimpleNamespace(nm=SimpleNamespace(values=np.array([t, np.nan] if t is not None else [np.nan]))))
            for i, t in enumerate(targets)]


def run_t_loop(V, rank_score, mols, spectra_kw=None):
    """セル 39 のループの呼び方だけを写す（V.run → 候補があれば rank_score、例外は数える）。"""
    n_err = 0
    for mid, t in T.mol_targets(mols):
        if t is None:
            continue
        try:
            C, X, F, names, info = V.run(dict(spectra_kw or {}), t)
            if len(C.pid):
                rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))
        except Exception:
            n_err += 1
    return n_err


def meminfo(tmp_path, gb):
    p = tmp_path / "meminfo"
    p.write_text(f"MemTotal: 32000000 kB\nMemAvailable: {int(gb * 1024 ** 2)} kB\n")
    return str(p)


def capture(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a, **k)
    return r, buf.getvalue().splitlines()


def rec_lines(lines):
    return [ln for ln in lines if ln.startswith("CH2_T4REC")]


# ------------------------------------------------------------------------------------------------ 包み
def setup_t(fail_on=None):
    import ch2_edit
    import ch2_submit as W
    E = make_engine("T")
    V = FakeV1FE(E, device="cuda", fail_on=fail_on)
    W.install_ch2(E, ch2_edit, FakeChem, FakeFrag)
    rec = T.Recorder()
    T.wrap_run(V, E, rec)
    rs = T.wrap_rank_score(rank_score_plain, rec)
    return E, V, rec, rs


def test_wrap_rows_order_exception_and_score():
    E, V, rec, rs = setup_t(fail_on=101.0)
    mols = make_mols([100.0, 101.0, None, 100.0002])
    assert run_t_loop(V, rs, mols) == 1
    assert [r["i"] for r in rec.rows] == [0, 1, 2] and [r["target"] for r in rec.rows] == [100.0, 101.0, 100.0002]
    bad = rec.rows[1]
    assert bad["keys"] == [] and bad["score"] is None and bad["ch2"] == []        # 例外: 組は残り、key 空・点 None
    good = rec.rows[0]
    assert good["keys"][:2] == ["P0", "P1"] and "G0" in good["keys"] and good["score"] is not None
    assert len(good["score"]) == len(good["keys"]) and any(good["ch2"])         # CH2 の候補に印
    flagged = [k for k, f in zip(good["keys"], good["ch2"]) if f]
    assert flagged and all(k.startswith("K:") for k in flagged) and "G0" not in flagged and "P0" not in flagged
    assert rec.cur is None                                                      # rank_score の後は組を離す
    rec.active = False
    n = len(rec.rows)
    V.run({}, 100.0)
    rs(np.ones((3, 2)), ["a", "b"])
    assert len(rec.rows) == n                                                   # 止めた後は積まない


def test_wrap_return_values_unchanged():
    E, V, rec, rs = setup_t()
    X = np.arange(6.0).reshape(3, 2)
    assert np.array_equal(rs(X, ["a"]), rank_score_plain(X, ["a"]))
    assert rs.orig is rank_score_plain and rs._ch2_rec and V.run._ch2_rec


def test_score_without_preceding_run_is_not_attached():
    E, V, rec, rs = setup_t()
    rs(np.ones((2, 2)), ["a"])
    assert rec.rows == []


# ------------------------------------------------------------------------------------------------ 記録の段
def make_build_c(refs, with_ch2=True, with_rec=False, fail=False, n_rows_probe=None, rec=None):
    import ch2_edit
    import ch2_submit as W

    def build_c():
        if fail:
            raise MemoryError("bank")
        bank = Obj(device="cpu")
        E = make_engine("C")
        V = FakeV1FE(E, device="cpu")
        if with_ch2:
            W.install_ch2(E, ch2_edit, FakeChem, FakeFrag)
        if with_rec:
            T.wrap_run(V, E, T.Recorder())
        if n_rows_probe is not None:
            orig = V.run

            def probe(spectra, target):
                n_rows_probe.append(len(rec.rows))
                return orig(spectra, target)
            V.run = probe
        refs.extend(weakref.ref(o) for o in (bank, E, V))
        return dict(bank=bank, L=E.L, E=E, V=V)
    return build_c


def test_stage_done_does_not_grow_t_list_and_frees_c(tmp_path):
    E, V, rec, rs = setup_t()
    mols = make_mols([100.0 + i * 1e-4 for i in range(50)] + [None])
    run_t_loop(V, rs, mols)
    n = len(rec.rows)
    assert n == 50
    refs, probe = [], []
    out = tmp_path / "rec.json"
    r, lines = capture(T.record_stage, rec, mols, make_build_c(refs, n_rows_probe=probe, rec=rec), rs.orig, FEATURES,
                       str(out), meminfo=meminfo(tmp_path, 12))
    assert r["status"] == "done" and rec_lines(lines) == [lines[-1]] and lines[-1].startswith("CH2_T4REC done 50 secs ")
    assert probe and set(probe) == {n}                                          # (C) の回し直しの間 (T) の list は増えない
    gc.collect()
    assert refs and all(w() is None for w in refs)                             # finally で (C) の物が消える
    assert rec.rows == [] and rec.active is False
    rep = json.loads(out.read_text())
    assert rep["n_rows_t"] == 50 and rep["n_unmatched"] == 1 and rep["n_selected"] == 50 and rep["n_ch2_set"] == 50
    s = rep["summary"]
    assert s["top1_same_all"] == [50, 50] and s["n_keyset_differs"] == 0 and s["n_ch2_keyset_differs"] == 0
    assert s["spearman_min"] == pytest.approx(1.0)


def test_stage_selection_caps_and_exclusions(tmp_path):
    E, V, rec, rs = setup_t(fail_on=100.0001)
    tg = [100.0 + i * 1e-4 for i in range(100)]
    mols = make_mols(tg)
    run_t_loop(V, rs, mols)
    for r in rec.rows[90:]:                                                     # 末尾 10 分子は CH2 の印なし
        r["ch2"] = [False] * len(r["ch2"])
    r, lines = capture(T.record_stage, rec, mols, make_build_c([]), rs.orig, FEATURES, str(tmp_path / "r.json"),
                       meminfo=meminfo(tmp_path, 12))
    rep = json.loads((tmp_path / "r.json").read_text())
    # (1) は印のある分子の先頭 80（例外の m1 は印なしで外れる）、(2) 先頭 40 のうち (1) に無いのは m1 だけ
    assert rep["n_ch2_set"] == 80 and rep["n_selected"] == 81
    assert rep["n_excluded_t"] == 1 and [p["molecule_id"] for p in rep["per_molecule"] if "excluded" in p] == ["m1"]


def test_stage_head40_follows_mols_order(tmp_path):
    E, V, rec, rs = setup_t()
    tg = [100.0 + i * 1e-4 for i in range(60)]
    tg[5] = None                                                                # nm の無い分子は先頭 40 の 1 つとして数えて除く
    mols = make_mols(tg)
    run_t_loop(V, rs, mols)
    for r in rec.rows:
        r["ch2"] = [False] * len(r["ch2"])
    capture(T.record_stage, rec, mols, make_build_c([]), rs.orig, FEATURES, str(tmp_path / "h.json"),
            meminfo=meminfo(tmp_path, 12))
    rep = json.loads((tmp_path / "h.json").read_text())
    assert rep["n_ch2_set"] == 0 and rep["n_selected"] == 39 and rep["n_unmatched"] == 1
    assert [p["molecule_id"] for p in rep["per_molecule"]] == [f"m{i}" for i in range(40) if i != 5]


def test_stage_skipped_on_low_memory(tmp_path):
    E, V, rec, rs = setup_t()
    run_t_loop(V, rs, make_mols([100.0]))
    refs = []
    r, lines = capture(T.record_stage, rec, make_mols([100.0]), make_build_c(refs), rs.orig, FEATURES,
                       str(tmp_path / "x.json"), meminfo=meminfo(tmp_path, 5.9))
    assert r["status"] == "skipped" and rec_lines(lines) == ["CH2_T4REC skipped mem 5.90"]
    assert refs == [] and rec.rows == [] and not (tmp_path / "x.json").exists()


@pytest.mark.parametrize("kw,exc", [(dict(with_ch2=False), "AssertionError"), (dict(with_rec=True), "AssertionError"),
                                    (dict(fail=True), "MemoryError")])
def test_stage_failed_lines(tmp_path, kw, exc):
    E, V, rec, rs = setup_t()
    run_t_loop(V, rs, make_mols([100.0]))
    refs = []
    r, lines = capture(T.record_stage, rec, make_mols([100.0]), make_build_c(refs, **kw), rs.orig, FEATURES,
                       str(tmp_path / "x.json"), meminfo=meminfo(tmp_path, 12))
    assert r["status"] == "failed" and len(rec_lines(lines)) == 1
    assert rec_lines(lines)[0].startswith(f"CH2_T4REC failed {exc} secs ")
    gc.collect()
    assert all(w() is None for w in refs) and rec.rows == []


def test_stage_failed_when_meminfo_missing(tmp_path):
    rec = T.Recorder()
    r, lines = capture(T.record_stage, rec, [], make_build_c([]), rank_score_plain, FEATURES, str(tmp_path / "x"),
                       meminfo=str(tmp_path / "nope"))
    assert rec_lines(lines) == [lines[0]] and lines[0].startswith("CH2_T4REC failed FileNotFoundError")


def test_compare_and_spearman():
    t = dict(keys=["a", "b", "c", "a"], ch2=[False, True, False, False], score=np.array([0.1, 0.9, 0.5, 0.95]))
    c = dict(keys=["a", "b", "d"], ch2=[False, True, False], score=np.array([0.9, 0.8, 0.1]))
    d = T.compare(t, c)
    assert d["top1_same"] is True and d["only_t"] == 1 and d["only_c"] == 1 and d["same_ch2"] is True
    assert d["ch2_rank_t"] == {"b": 2} and d["ch2_rank_c"] == {"b": 2} and d["n_common"] == 2
    assert d["spearman"] == pytest.approx(1.0)                                  # 共通の a・b（t は a の重複の最大 0.95）
    assert T.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0) and T.spearman([1], [1]) is None


# ------------------------------------------------------------------------------------------------ 生成器
@pytest.fixture(scope="module")
def built():
    base_nb = json.loads((VG.BASE_DIR / "notebook.ipynb").read_text())
    base_meta = json.loads((VG.BASE_DIR / "kernel-metadata.json").read_text())
    nb, meta, info = VG.build(base_nb, base_meta, "taichiiiii/casmi26-v1ch2-ranker-local", "7" * 64)
    return base_nb, base_meta, nb, meta, info


def _src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def test_variant_size_and_outer_diff(built):
    base_nb, base_meta, nb, meta, info = built
    assert info["bytes"] == G.source_bytes(nb) < 1_000_000
    assert [i for i, (a, b) in enumerate(zip(base_nb["cells"], nb["cells"])) if _src(a) != _src(b)] == [4]
    assert info["ch2_sha256"]["ch2_edit"] == VG.CH2_EDIT_SHA
    for n in VG.CH2_FILES:
        assert info["ch2_sha256"][n[:-3]] == hashlib.sha256((SUB / n).read_bytes()).hexdigest()


def test_variant_metadata_diff(built):
    base_nb, base_meta, nb, meta, info = built
    assert {k for k in set(meta) | set(base_meta) if meta.get(k) != base_meta.get(k)} == {"id", "title", "dataset_sources"}
    assert meta["id"] == "taichiiiii/casmi26-ttp-ownfp-lgbm-ch2" and base_meta["id"] == "taichiiiii/casmi26-ttp-ownfp-lgbm"
    i = base_meta["dataset_sources"].index("taichiiiii/casmi26-v1-ranker-local")
    want = list(base_meta["dataset_sources"]); want[i] = "taichiiiii/casmi26-v1ch2-ranker-local"
    assert meta["dataset_sources"] == want and meta["kernel_sources"] == base_meta["kernel_sources"]


def test_variant_inner_diff_pinned(built):
    base_nb, base_meta, nb, meta, info = built
    a, b = G.frozen_inner(base_nb), G.frozen_inner(nb)
    changed = [i for i, (x, y) in enumerate(zip(a["cells"], b["cells"])) if _src(x) != _src(y)]
    assert changed == [37, 39, 50] and len(a["cells"]) == len(b["cells"])
    # セル 50（#387 7435152438 (i)）: 消える行は 35〜38 行目の 4 行の assert だけ、足す行は E004_SMOKE_CHECK の 1 行だけ
    a50, b50 = _src(a["cells"][50]).splitlines(), _src(b["cells"][50]).splitlines()
    d50 = [ln for ln in difflib.ndiff(a50, b50) if ln[:1] in "+-"]
    assert [ln[2:] for ln in d50 if ln.startswith("-")] == a50[34:38] == VG.CELL50_OLD.splitlines()
    assert [ln[2:] for ln in d50 if ln.startswith("+")] == VG.CELL50_NEW.splitlines()
    assert a50[33] == b50[33] == "        if not full:" and a50[38:] == b50[35:] and a50[:34] == b50[:34]
    assert a50[38:40] == ["            if meta.get('n_mols_covered', 0):",
                          "                assert meta['n_mols_scored'] > 0 and meta['n_scored'] > 0"]   # 39〜40 行目は残す
    # セル 39: 末尾に足すだけ（ループの本体は変えない）
    d39 = [ln for ln in difflib.ndiff(_src(a["cells"][39]).splitlines(), _src(b["cells"][39]).splitlines())
           if ln[:1] in "+-"]
    assert [ln for ln in d39 if ln.startswith("-")] == []
    assert [ln[2:] for ln in d39] == VG.CELL39_ADD.splitlines()
    assert _src(b["cells"][39]).startswith(_src(a["cells"][39]))
    # セル 37: 消える行はランカーの 4 行だけ（dataset の 2 行と sha256 の 2 行）、足す行はその置き換え ＋ 末尾の塊
    d37 = [ln for ln in difflib.ndiff(_src(a["cells"][37]).splitlines(), _src(b["cells"][37]).splitlines())
           if ln[:1] in "+-"]
    minus = [ln[2:] for ln in d37 if ln.startswith("-")]
    v1 = "9327b58082a5a282834fd6190a51cea46dd37a566f4c154784b71c47f2383722"
    assert len(minus) == 4 and all(v1 in m or "casmi26-v1-ranker-local" in m for m in minus)
    plus = [ln[2:] for ln in d37 if ln.startswith("+")]
    repl = [m.replace(v1, "7" * 64).replace("casmi26-v1-ranker-local", "casmi26-v1ch2-ranker-local") for m in minus]
    assert plus[:4] == repl
    assert "\n".join(plus[4:]) == VG.inner_edits("taichiiiii/casmi26-v1ch2-ranker-local", "7" * 64,
                                                  *VG.ch2_blob())[3][2][len(VG.CELL37_ANCHOR):].rstrip("\n")
    assert _src(b["cells"][37]).count("OWN_CH2 ok") == 1
    for c in (37, 39):
        compile(_src(b["cells"][c]), f"<{c}>", "exec")


def test_variant_pending_and_bad_args(built):
    base_nb, base_meta = built[0], built[1]
    with pytest.raises(AssertionError):
        VG.build(base_nb, base_meta, "taichiiiii/casmi26-v1-ranker-local", "7" * 64)
    with pytest.raises(AssertionError):
        VG.build(base_nb, base_meta, "taichiiiii/x", "zz")


# ------------------------------------------------------------------------------------------------ セル 50 を偽の scope で exec
_V2_ERRORS = ["smiles rejected (elements ['Sn']): CCCC[Sn](CCCC)(CCCC)C1CC1"] * 3


def _meta50(**over):
    """版 2 の 400 分子の commit run の ICE・GL の meta の形（errors 3 件の Sn の却下。#317 7430849511）。"""
    m = {"status": "ok", "device": "cuda", "rdkit": "2025.03.6", "errors": list(_V2_ERRORS), "n_pred_fail": 0, "n_feat_fail": 0,
         "n_bad_smiles": 3, "n_mols": 4, "n_mols_covered": 4, "n_mols_scored": 4, "n_scored": 30}
    m.update(over)
    return m


def _run50(src, tmp_path, monkeypatch, is_rerun, meta):
    """セル 50 を偽の scope で exec し、(stdout の行, 実行した行の本文の list, 例外) を返す。"""
    import pandas as pd
    monkeypatch.chdir(tmp_path)
    ids = ["m0", "m1", "m2", "m3"]
    pd.DataFrame({"molecule_id": ids, "smiles": ["CCO;CCN"] * 4}).to_csv("submission.csv", index=False)
    for n in ("baseline_submission.csv", "submission_reference.csv"):
        Path(n).write_bytes(Path("submission.csv").read_bytes())
    for n in ("candidate_audit.json", "experiment_audit.json"):
        Path(n).write_text("{}")
    for stage in ("ice", "gl"):
        Path(f"{stage}_work").mkdir(exist_ok=True)
        Path(f"{stage}_work/{stage}_out.json.meta.json").write_text(json.dumps(meta))
    import time as _t
    sc = dict(__name__="__main__", E004_PREFLIGHT={"input_ids": ids}, te=pd.DataFrame({"molecule_id": ids}),
              IS_RERUN=is_rerun, SMOKE_N=400, BASE={m: (["CCO"], 0, 0.0) for m in ids},
              ENG={m: {"smiles": ["CCO"]} for m in ids}, PC={m: {"pc": ["CCO"]} for m in ids}, n_err=0,
              PREFUSION_LISTS={m: [] for m in ids}, BASE_TAIL_CANDIDATES={m: [] for m in ids}, FUSION_OVERFLOW={},
              T0=_t.time())
    lines = src.splitlines()
    executed = []

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != "<cell50>":
            return None
        if event == "line":
            executed.append(lines[frame.f_lineno - 1])
        return tracer

    out, exc = io.StringIO(), None
    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(src, "<cell50>", "exec"), sc)
    except AssertionError as e:
        exc = e
    finally:
        sys.settrace(old)
    return out.getvalue().splitlines(), executed, exc


def test_cell50_rerun_path_lines_unchanged(built, tmp_path, monkeypatch):
    """(a) IS_RERUN=True で動く行の本文の並びが直す前（版 1 visible400 のセル 50）と同じ。どちらも例外なし・記録の行なし。"""
    a = _src(G.frozen_inner(built[0])["cells"][50])
    b = _src(G.frozen_inner(built[2])["cells"][50])
    for meta in (_meta50(), _meta50(errors=[]), _meta50(status="failed", device="cpu", n_pred_fail=5)):
        oa, ea, xa = _run50(a, tmp_path, monkeypatch, True, meta)
        ob, eb, xb = _run50(b, tmp_path, monkeypatch, True, meta)
        assert xa is None and xb is None and ea == eb and len(ea) > 30
        assert not any("E004_SMOKE_CHECK" in ln for ln in ob)
        assert all(ln not in ea for ln in VG.CELL50_OLD.splitlines() + VG.CELL50_NEW.splitlines())
        assert "        if not full:" in ea


def test_cell50_commit_records_instead_of_assert(built, tmp_path, monkeypatch):
    """(c) commit run（IS_RERUN=False）: 直す前は版 2 と同じく errors で AssertionError、直した後は例外なしで
    E004_SMOKE_CHECK の行を ICE・GL の 2 本出す。39〜40 行目（覆ったのに点 0）は直した後も落ちる。"""
    a = _src(G.frozen_inner(built[0])["cells"][50])
    b = _src(G.frozen_inner(built[2])["cells"][50])
    _, _, xa = _run50(a, tmp_path, monkeypatch, False, _meta50())
    assert isinstance(xa, AssertionError)
    ob, eb, xb = _run50(b, tmp_path, monkeypatch, False, _meta50())
    assert xb is None
    rec = [ln for ln in ob if ln.startswith("E004_SMOKE_CHECK ")]
    assert [ln.split()[1] for ln in rec] == ["ice", "gl"]
    for ln in rec:
        d = json.loads(ln.split(" ", 2)[2])
        assert d == {k: _meta50()[k] for k in ("status", "device", "rdkit", "errors", "n_pred_fail", "n_feat_fail", "n_bad_smiles")}
    assert json.loads((tmp_path / "e004_verification.json").read_text())["is_full_run"] is False
    # 状態が悪くても記録して進む（緩める変更であることの確かめ）
    ob2, _, xb2 = _run50(b, tmp_path, monkeypatch, False, _meta50(status="failed", device="cpu", n_pred_fail=2))
    assert xb2 is None and sum(ln.startswith("E004_SMOKE_CHECK ") for ln in ob2) == 2
    # 39〜40 行目は残る
    _, _, xb3 = _run50(b, tmp_path, monkeypatch, False, _meta50(n_mols_scored=0))
    assert isinstance(xb3, AssertionError)


# ------------------------------------------------------------------------------------------------ 端から端まで（足した塊を exec）
def _blocks(nb):
    inner = G.frozen_inner(nb)
    s37, s39 = _src(inner["cells"][37]), _src(inner["cells"][39])
    return s37[s37.index(VG.CELL37_ANCHOR) + len(VG.CELL37_ANCHOR):], s39[s39.index(VG.CELL39_ANCHOR) + len(VG.CELL39_ANCHOR):]


def _scope(tmp_path, monkeypatch, argv0, is_rerun, refs, other_library=False):
    import ch2_edit  # noqa: F401  rdkit が読めること
    casmi = types.ModuleType("casmi"); casmi.frag = FakeFrag
    monkeypatch.setitem(sys.modules, "casmi", casmi)
    monkeypatch.setattr(sys, "argv", [argv0])
    monkeypatch.chdir(tmp_path)
    E = make_engine("T")
    V = FakeV1FE(E, device="cuda")

    class Bank(Obj):
        def __init__(self, paths, device):
            super().__init__(paths=paths, device=device)
            refs.append(weakref.ref(self))

    def ext_engine(state, library, pool, train_fp, bank):
        state["touched"] = True
        e = make_engine("C"); e.bank = bank
        refs.append(weakref.ref(e))
        return (SimpleNamespace() if other_library else library), e

    class V1(FakeV1FE):
        def __init__(self, E, fe, fam, device):
            super().__init__(E, fe, fam, device)
            refs.append(weakref.ref(self))

    import os
    state = {"path": "x"}
    return dict(__name__="__main__", os=os, IS_RERUN=is_rerun, E=E, V=V, chem=FakeChem, rank_score=rank_score_plain,
                FEATURES=FEATURES, fpnet=SimpleNamespace(ModelBank=Bank), _OWNFP="/k/fp.pt",
                _external_reference_engine=ext_engine, _EXTERNAL_REFERENCE_STATE=state, L=E.L, P=E.pool, tfp=E.train_fp,
                v1engine=SimpleNamespace(V1FE=V1), V4MOD="/k", MAN=dict(fe_models=[dict(file="a.pt")], families=["x"]),
                _CH2_MEMINFO=meminfo(tmp_path, 12))


@pytest.mark.parametrize("argv0,is_rerun,rec_on", [("/k/code/runner.py", False, True), ("/k/code/runner.py", True, False),
                                                   ("/k/p5tail_runner.py", False, False)])
def test_generated_blocks_end_to_end(built, tmp_path, monkeypatch, argv0, is_rerun, rec_on):
    b37, b39 = _blocks(built[2])
    refs = []
    sc = _scope(tmp_path, monkeypatch, argv0, is_rerun, refs)
    mols = make_mols([100.0, 100.0001, None, 100.0002])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(b37, "cell37_add", "exec"), sc)
        assert sc["E"].generate.__name__ == "generate_ch2"                    # (T) に CH2 のラッパー
        assert (sc["rank_score"] is not rank_score_plain) == rec_on and ("run" in sc["V"].__dict__) == rec_on
        run_t_loop(sc["V"], sc["rank_score"], mols)
        sc["mols"] = mols
        exec(compile(b39, "cell39_add", "exec"), sc)
    lines = out.getvalue().splitlines()
    own = [ln for ln in lines if ln.startswith("OWN_CH2")]
    assert own[0] == f"OWN_CH2 ok {VG.CH2_EDIT_SHA}" and own[1] == "OWN_CH2 queries_added 3"
    assert own[2].startswith("OWN_CH2 secs ") and len(own) == 3
    if rec_on:
        assert rec_lines(lines) == ["CH2_T4REC done 3 secs " + rec_lines(lines)[0].split()[-1]]
        rep = json.loads((tmp_path / "ch2_t4_record.json").read_text())
        assert rep["n_selected"] == 3 and rep["summary"]["n_ch2_keyset_differs"] == 0   # (C) の Engine にも CH2
        assert rep["summary"]["top1_same_all"] == [3, 3]
        assert sc["rank_score"] is rank_score_plain and "run" not in sc["V"].__dict__
        assert "_CH2_REC" not in sc and "_ch2_build_c" not in sc and sc["_EXTERNAL_REFERENCE_STATE"] == {"path": "x"}
        gc.collect()
        assert len(refs) == 3 and all(w() is None for w in refs)              # バンク・Engine・V1FE（CPU）が消える
    else:
        assert rec_lines(lines) == [] and refs == [] and not (tmp_path / "ch2_t4_record.json").exists()
        assert sc["rank_score"] is rank_score_plain


def test_generated_block_fails_when_c_library_differs(built, tmp_path, monkeypatch):
    """(C) の構築で外部の参照の拡張が落ちて Library が (T) と違うときは done にしない（failed の 1 行）。"""
    b37, b39 = _blocks(built[2])
    sc = _scope(tmp_path, monkeypatch, "/k/code/runner.py", False, [], other_library=True)
    mols = make_mols([100.0])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(b37, "cell37_add", "exec"), sc)
        run_t_loop(sc["V"], sc["rank_score"], mols)
        sc["mols"] = mols
        exec(compile(b39, "cell39_add", "exec"), sc)
    lines = rec_lines(out.getvalue().splitlines())
    assert len(lines) == 1 and lines[0].startswith("CH2_T4REC failed AssertionError secs ")
    assert sc["rank_score"] is rank_score_plain and "_CH2_REC" not in sc


# ------------------------------------------------------------------------------------------------ コミットしたノート（#387 (b) の本物の値）
V1CH2_RANKER_DS = "taichiiiii/casmi26-v1ch2-ranker-local"
V1CH2_RANKER_SHA = "61d5b8ff7939ab485afdd165aa494273f3e977a369a1abda41f1083ef73ee1c4"   # 12/05 昼の (b) の学び直し


def test_committed_ch2_kernel_matches_generator():
    """kernels/casmi26-ttp-ownfp-lgbm-ch2 は生成器の本物の値での出力とバイトで同じ。metadata は 16 件で新 id あり・旧 id なし。"""
    base_nb = json.loads((VG.BASE_DIR / "notebook.ipynb").read_text())
    base_meta = json.loads((VG.BASE_DIR / "kernel-metadata.json").read_text())
    nb, meta, info = VG.build(base_nb, base_meta, V1CH2_RANKER_DS, V1CH2_RANKER_SHA)
    assert (VG.KDIR / "notebook.ipynb").read_text() == json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    assert (VG.KDIR / "kernel-metadata.json").read_text() == json.dumps(meta, indent=2) + "\n"
    assert info["bytes"] < 1_000_000
    assert meta["id"] == VG.SLUG and meta["is_private"] is True
    ds = meta["dataset_sources"]
    assert len(ds) == 16 and V1CH2_RANKER_DS in ds and VG.V1_RANKER_DS not in ds
    c37 = _src(G.frozen_inner(nb)["cells"][37])
    assert c37.count(V1CH2_RANKER_SHA) == 2 and VG.V1_RANKER_SHA not in c37
