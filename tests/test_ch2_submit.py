"""#387 (c): CH2 の候補源の提出のラッパー（scripts/submit/ch2_submit.py）と ch2_edit.py の写しの点検。

(iii) ch2_edit.py の sha256 を固定（#369 3b の編集の一覧そのもの、バイトを変えない）
(ii)  包みの部分（CI で動く。偽の generate_rec・chem・fragmod・pool で）: 戻り値と E._last_gen が「既存 ＋ CH2」の同じ
      新しい list で、元の list が変わらない。exclude・上限・親の規則
(i)   CH2 の部分（手元だけ）: run2 の変種の ctx_s0_c000.pkl の 200 記録で、足す候補が rec の末尾の CH2 の候補と
      バイト一致（scripts/submit/ch2_ctx_check.py を subprocess で回す。ctx が無い CI では skip）
写しの元（workspace の stage3_ch2.py、sha256 5d801159…37bc）があれば、parents_of・exclude_parts が同じ文字列で、
gen_ch2 → gen_ch2_from の違いが決めた行だけであることも確かめる（無ければ skip）。
"""
import ast
import difflib
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "scripts" / "submit"
sys.path.insert(0, str(SUB))
import ch2_submit as W  # noqa: E402

CH2_EDIT_SHA = "d687d0678743afa110e2c0957e4e4fe8edf020cda22a54c6bdf0921c3aa376c5"
POLL = Path("/Users/taichi/.hermes/profiles/massspec/workspace/casmi_daily/pollers")
STAGE3 = POLL / "c3stage3" / "stage3_ch2.py"
RUN2 = POLL / "c3stage3" / "out" / "run2"
S1A = POLL / "s1local" / "a"
RDKIT = POLL / "s1local" / "rdkit202603"
CTX = RUN2 / "variant" / "ctx" / "ctx_s0_c000.pkl"


# ------------------------------------------------------------------------------------------------ (iii)
def test_ch2_edit_sha256_pinned():
    assert hashlib.sha256((SUB / "ch2_edit.py").read_bytes()).hexdigest() == CH2_EDIT_SHA
    assert W.CH2_EDIT_SHA256 == CH2_EDIT_SHA


def test_ch2_edit_runs_on_rdkit():
    import ch2_edit
    out = ch2_edit.ch2_edits("CCCCCO")
    kinds = [k for k, _ in out]
    assert kinds and set(kinds) <= {"ins", "del"} and kinds == sorted(kinds, key=lambda k: k != "ins")
    assert len({s for _, s in out}) == len(out)            # 生成物の重複は除かれている
    assert ch2_edit.ch2_edits("not a smiles") == []


# ------------------------------------------------------------------------------------------------ fakes for (ii)
NB = 8


class FakePool:
    nbits = NB
    bits = np.arange(NB)

    def __init__(self, keys_masses):
        self.key = [k for k, _ in keys_masses]
        self.mass = np.array([m for _, m in keys_masses])

    def window(self, target, ppm):
        return np.flatnonzero(np.abs(self.mass - target) <= target * ppm * 1e-6)


class FakeChem:
    """smiles = '<key>|<mass>'（key が 'X' で始まると標準化に失敗、'NOFP' だと指紋が無い）。"""

    @staticmethod
    def standardize_smiles(s):
        return None if s.startswith("X") else s

    @staticmethod
    def score_key(s):
        return s.split("|")[0]

    @staticmethod
    def mol_props(s):
        return ("C1", float(s.split("|")[1]), 3)

    @staticmethod
    def raw_fingerprint(s):
        if s.startswith("NOFP"):
            return None
        h = int(hashlib.sha256(s.encode()).hexdigest(), 16)
        return np.array([(h >> i) & 1 for i in range(NB)], np.uint8)


class FakeFrag:
    @staticmethod
    def fragments_for_smiles(s):
        return ("frags", s)


class FakeCh2:
    def __init__(self, table):
        self.table = table

    def ch2_edits(self, smiles):
        return list(self.table.get(smiles, []))


def make_engine(products, pool_keys=(), gen_min_sim=0.5, gen_n_analog=2, base=None):
    cfg = SimpleNamespace(gen_min_sim=gen_min_sim, gen_n_analog=gen_n_analog, gen_tol_da=0.01, ppm_win=10.0,
                          gen_max_per_parent=60, gen_max_total=150)
    L = SimpleNamespace(struct_smiles={sid: f"P{sid}" for sid in range(10)})
    train_fp = np.packbits(np.eye(10, NB, dtype=np.uint8), axis=1)
    E = SimpleNamespace(cfg=cfg, pool=FakePool(list(pool_keys)), L=L, train_fp=train_fp, _last_gen=None)
    base = list(base or [])
    holder = {}

    def generate_rec(analogs, target, exclude_keys):
        out = [dict(b) for b in base]
        holder["out"] = out; holder["ex"] = set(exclude_keys)
        E._last_gen = out
        return out
    E.generate = generate_rec
    return E, holder, FakeCh2({f"P{sid}": prods for sid, prods in products.items()})


def test_wrapper_appends_new_list_and_resets_last_gen():
    prods = {1: [("ins", "A|100.0"), ("del", "B|100.001")], 2: [("ins", "C|100.0")]}
    E, h, ch2 = make_engine(prods, base=[dict(key="G0", smiles="G0|100.0", parent=1)])
    stats = W.install_ch2(E, ch2, FakeChem, FakeFrag)
    an = [(1, 0.9, 0.0, False), (2, 0.8, 0.0, False)]
    ret = E.generate(an, 100.0, {"W0"})
    orig = h["out"]
    assert ret is E._last_gen and ret is not orig
    assert [g["key"] for g in orig] == ["G0"]                 # 元の list は変わらない
    assert [g["key"] for g in ret] == ["G0", "A", "B", "C"]
    assert ret[0] is orig[0]
    for g, (par, kind, sim) in zip(ret[1:], [(1, "ins", 0.9), (1, "del", 0.9), (2, "ins", 0.8)]):
        assert (g["parent"], g["kind"], g["sim"], g["steps"], g["combo"], g["raw"]) == (par, kind, sim, 1, None, None)
        assert g["frags"] == ("frags", g["smiles"]) and g["fp"].dtype == np.float32
    assert h["ex"] == {"W0"}                                  # 元の生成には同じ exclude_keys が渡る
    assert stats == dict(calls=1, queries_added=1, n_new=3, secs=stats["secs"])
    assert E._ch2_last_keys == ["A", "B", "C"]                # #387 (a): 記録の段が読む CH2 の key（その回の分だけ）
    ret2 = E.generate(an, 100.0, {"W0"})                      # 2 回目も二重に足さない
    assert [g["key"] for g in ret2] == ["G0", "A", "B", "C"] and E._last_gen is ret2
    assert stats["calls"] == 2 and stats["n_new"] == 6 and stats["queries_added"] == 2


def test_wrapper_exclude_mass_and_standardize_rules():
    prods = {1: [("ins", "W0|100.0"), ("ins", "G0|100.0"), ("ins", "X1|100.0"), ("ins", "FAR|101.0"),
                 ("ins", "NOFP|100.0"), ("ins", "OK|100.0"), ("del", "OK|100.0")]}
    E, h, ch2 = make_engine(prods, base=[dict(key="G0", smiles="G0|100.0", parent=1)])
    W.install_ch2(E, ch2, FakeChem, FakeFrag)
    ret = E.generate([(1, 0.9, 0.0, False)], 100.0, {"W0"})
    assert [g["key"] for g in ret] == ["G0", "OK"]           # 窓・既存の生成・標準化・質量・指紋・重複
    E2, _, ch2b = make_engine({1: [("ins", "A|100.0")]})
    W.install_ch2(E2, ch2b, FakeChem, FakeFrag)
    assert E2.generate([], 100.0, set()) == [] and E2._last_gen == []


def test_wrapper_parent_rule_and_caps():
    many = [("ins", f"K{i}|100.0") for i in range(70)]
    prods = {1: many, 2: [("ins", f"M{i}|100.0") for i in range(70)], 3: [("ins", f"N{i}|100.0") for i in range(70)],
             4: [("ins", "LOW|100.0")]}
    E, h, ch2 = make_engine(prods, gen_n_analog=3)
    W.install_ch2(E, ch2, FakeChem, FakeFrag)
    an = [(4, 0.4, 0, False), (1, 0.9, 0, False), (2, 0.8, 0, False), (3, 0.7, 0, False)]
    ret = E.generate(an, 100.0, set())
    keys = [g["key"] for g in ret]
    assert "LOW" not in keys                                  # an_sim < gen_min_sim は親にしない
    assert sum(k.startswith("K") for k in keys) == 60 and sum(k.startswith("M") for k in keys) == 60
    assert sum(k.startswith("N") for k in keys) == 30 and len(ret) == 150   # 照会あたり 150
    E3, _, ch2c = make_engine(prods, gen_n_analog=1)
    W.install_ch2(E3, ch2c, FakeChem, FakeFrag)
    assert {g["parent"] for g in E3.generate(an, 100.0, set())} == {1}   # 先頭 gen_n_analog だけ


def test_install_requires_generate_rec_and_caps():
    E, _, ch2 = make_engine({})
    W.install_ch2(E, ch2, FakeChem, FakeFrag)
    with pytest.raises(AssertionError):                       # 二重に包まない
        W.install_ch2(E, ch2, FakeChem, FakeFrag)
    E2, _, ch2 = make_engine({})
    E2.cfg.gen_max_total = 100
    with pytest.raises(AssertionError):
        W.install_ch2(E2, ch2, FakeChem, FakeFrag)


def test_gen_ch2_matches_wrapper_with_window_from_pool():
    """gen_ch2（CV の呼び方: 窓を exclude_parts で作る）とラッパー（engine が渡す窓の key）が同じ候補を出す。"""
    prods = {1: [("ins", "A|100.0"), ("ins", "PK|100.0"), ("del", "T|100.0")]}
    pool = [("PK", 100.0), ("T", 100.0005), ("FARP", 200.0)]
    E, h, ch2 = make_engine(prods, pool_keys=pool)
    rv = dict(an_sid=[1], an_sim=[0.9], key_gen=[])
    for drop, want in ((-1, ["A"]), (1, ["A", "T"])):         # c3 の模擬: drop した pid の key は生成してよい
        new, info = W.gen_ch2(rv, 100.0, drop, E.pool, E.cfg, ch2, E.L, E.train_fp, FakeChem, FakeFrag)
        assert [g["key"] for g in new] == want and info["win_empty_fallback"] is False
        wk, _, _ = W.exclude_parts(rv, 100.0, drop, E.pool, E.cfg)
        E2, _, ch2b = make_engine(prods, pool_keys=pool)
        W.install_ch2(E2, ch2b, FakeChem, FakeFrag)
        ret = E2.generate([(1, 0.9, 0, False)], 100.0, wk)
        assert [g["key"] for g in ret] == want
        assert all(np.array_equal(a["fp"], b["fp"]) and a["tan"] == b["tan"] for a, b in zip(ret, new))


# ------------------------------------------------------------------------------------------------ copy fidelity (local)
def _funcs(p):
    src = Path(p).read_text()
    t = ast.parse(src)
    return {n.name: ast.get_source_segment(src, n) for n in t.body if isinstance(n, ast.FunctionDef)}


@pytest.mark.skipif(not STAGE3.exists(), reason="workspace stage3_ch2.py not present (CI)")
def test_copied_functions_match_stage3():
    assert hashlib.sha256(STAGE3.read_bytes()).hexdigest() == W.STAGE3_CH2_SHA256
    a, b = _funcs(STAGE3), _funcs(SUB / "ch2_submit.py")
    assert a["parents_of"] == b["parents_of"] and a["exclude_parts"] == b["exclude_parts"]
    body = lambda s: [ln for ln in s.split('"""', 2)[2].splitlines()]   # docstring を除いた本体
    d = [ln for ln in difflib.ndiff(body(a["gen_ch2"]), body(b["gen_ch2_from"])) if ln[:1] in "+-"]
    assert d == [
        "-     np = sys.modules['numpy']",
        "+     seen = set(win_keys) | set(rv['key_gen'])",
        "-     wk, gk, fb = exclude_parts(rv, target, drop_pid, P, cfg)",
        "-     seen = wk | gk",
        "-     return out, dict(n_par=len(pars), n_prod=n_prod, n_new=len(out), win_empty_fallback=fb)",
        "+     return out, dict(n_par=len(pars), n_prod=n_prod, n_new=len(out))",
    ], d


# ------------------------------------------------------------------------------------------------ (i) local
@pytest.mark.skipif(not (CTX.exists() and S1A.exists() and RDKIT.exists()), reason="run2 ctx not present (CI)")
def test_ctx_c000_byte_match():
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(RDKIT))
    r = subprocess.run([sys.executable, str(SUB / "ch2_ctx_check.py"), "--s1a", str(S1A), "--run2", str(RUN2)],
                       env=env, capture_output=True, text=True, timeout=1800)
    last = [ln for ln in r.stdout.splitlines() if ln.startswith("CH2_CTX_CHECK")]
    assert r.returncode == 0 and last == ["CH2_CTX_CHECK PASS 200 200 200"], (r.returncode, last, r.stderr[-2000:])
