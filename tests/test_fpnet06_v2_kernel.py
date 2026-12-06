"""#315 FPNet 版 2 の学習カーネルの生成器（scripts/train/make_fpnet06_v2_kernel.py）のテスト。

事前登録 docs/research/fpnet-v2-prereg.md の手順 2（生成の時点の確かめ）と手順 3（CPU・合成データの単体テスト）。
"""
import difflib
import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import make_fpnet06_aprime_kernel as ap  # noqa: E402
import make_fpnet06_v2_kernel as v2  # noqa: E402


def _src():
    nb, _ = v2.build()
    return "".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")


def _funcs():
    ns = {}
    exec(v2.V2_FUNCS, ns)
    return ns


# ---- 手順 2: 生成の時点の確かめ -------------------------------------------------------------

def test_compiles_and_push_size():
    compile(_src(), "<v2>", "exec")
    compile(v2.WRAPPER, "fpnet06_v2.py", "exec")
    nb_b, _ = v2.render()
    assert v2.push_size(nb_b) < 1_000_000


def test_hparams_same_as_aprime():
    v2.check_hparams()
    a = dict(zip(ap.TRAIN_ARGS[0::2], ap.TRAIN_ARGS[1::2]))
    b = dict(zip(v2.TRAIN_ARGS[0::2], v2.TRAIN_ARGS[1::2]))
    assert b == dict(a, **{"--out": "/kaggle/working/out/fpnet_v2.pt"})
    assert b["--steps"] == "40000" and b["--holdout"] == "np,nplib,syn,plusk,twin"
    src = _src()
    assert "cmd = [sys.executable, 'scripts/' + WRAPPER_NAME] + TRAIN_ARGS" in src
    for hp in ("--bs", "--lr", "--d'", "--layers", "--heads", "--K", "--lam", "--mu", "--warm", "--seed",
               "--val_every", "--ema", "--merge_p", "--resume"):
        assert hp not in src, hp
    assert "rdkit==2026.03.3" in src


def test_metadata_same_as_aprime_except_slug():
    _, meta = v2.build()
    _, ameta = ap.build()
    assert {k: x for k, x in meta.items() if k not in ("id", "title")} == \
        {k: x for k, x in ameta.items() if k not in ("id", "title")}
    assert meta["id"] == "taichiiiii/casmi26-fpnet06-v2" and meta["is_private"] is True and meta["enable_gpu"] is True


def test_runner_differs_from_aprime_only_in_listed_lines():
    removed = [l[2:] for l in difflib.ndiff(ap.RUNNER.splitlines(), v2.RUNNER.splitlines()) if l.startswith("- ")]
    assert removed == [
        "REP = dict(issue=317, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started')",
        "    tmp = OUT / 'aprime_report.json.tmp'",
        "    tmp.write_text(json.dumps(REP, indent=1, default=str)); os.replace(tmp, OUT / 'aprime_report.json')",
        "    cmd = [sys.executable, 'scripts/06_train_fpnet.py'] + TRAIN_ARGS",
        "    REP.update(curve=[], val=[], other_lines=[])",
        "    with open(OUT / 'fpnet06_aprime.log', 'w') as lf:",
        "                print('APRIME_STEP', json.dumps(REP['curve'][-1]), flush=True)",
        "                print('APRIME_VAL', json.dumps(REP['val'][-1]), flush=True)",
        "    REP['status'] = 'ok' if rc == 0 and not killed.is_set() and REP['weights'].get(Path(OUT_PT).name) else 'error'",
        "    print('FPNET06_APRIME', json.dumps({k: REP.get(k) for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', 'weights')}), flush=True)",
    ]


def test_committed_kernel_matches_generator():
    nb_b, meta_b = v2.render()
    assert (v2.KDIR / "notebook.ipynb").read_bytes() == nb_b
    assert (v2.KDIR / "kernel-metadata.json").read_bytes() == meta_b
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train/make_fpnet06_v2_kernel.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


FAKE_06_HEAD = "import torch\r\nimport torch.nn.functional as F\r\ndef f(z, ypos):\r\n"


def test_focal_copy_changes_exactly_one_line_keeping_crlf():
    f = _funcs()
    text = FAKE_06_HEAD + "    " + f["OLD_LB"] + "\r\n    return lb\r\n"
    new, info = f["make_focal_copy"](text, 2)
    a, b = text.splitlines(keepends=True), new.splitlines(keepends=True)
    assert [i for i in range(len(a)) if a[i] != b[i]] == [3] and info["line_no"] == 4
    assert b[3].endswith("\r\n") and b[3].strip() == f["focal_line"](2)
    with pytest.raises(AssertionError):
        f["make_focal_copy"](FAKE_06_HEAD, 2)
    with pytest.raises(AssertionError):
        f["make_focal_copy"](text + "    " + f["OLD_LB"] + "\r\n", 2)


# ---- 手順 3: focal の単体テスト（CPU） ---------------------------------------------------------

def _lb(gamma, z, y):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    ns = dict(torch=torch, F=F, z=z, ypos=y)
    exec(_funcs()["focal_line"](gamma), ns)
    return ns["lb"]


def test_focal_gamma0_equals_bce():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(0)
    z = torch.randn(8, 1000, generator=g) * 3
    y = (torch.rand(8, 1000, generator=g) < 0.1).float()
    assert torch.allclose(_lb(0, z, y), F.binary_cross_entropy_with_logits(z, y), rtol=0, atol=1e-7)


@pytest.mark.parametrize("z,y,w", [
    (0.0, 1.0, 0.25),                                    # p_t = 0.5
    (2.0, 1.0, (1 - 1 / (1 + math.exp(-2))) ** 2),       # p_t = sigmoid(2) = 0.8808 → 0.014209
    (2.0, 0.0, (1 / (1 + math.exp(-2))) ** 2),           # p_t = 1 - sigmoid(2) = 0.1192 → 0.775803
    (-3.0, 0.0, (1 / (1 + math.exp(3))) ** 2),           # p_t = 1 - sigmoid(-3) = 0.9526 → 0.002249
])
def test_focal_weight_matches_hand_calculation(z, y, w):
    torch = pytest.importorskip("torch")
    zt, yt = torch.tensor([[z]], dtype=torch.float64), torch.tensor([[y]], dtype=torch.float64)
    bce = -(y * math.log(1 / (1 + math.exp(-z))) + (1 - y) * math.log(1 - 1 / (1 + math.exp(-z))))
    assert float(_lb(2, zt, yt)) == pytest.approx(w * bce, rel=1e-12)
    assert float(_lb(2, zt, yt)) / bce == pytest.approx(w, rel=1e-12)
    assert round(w, 6) in (0.25, 0.014209, 0.775803, 0.002249)


def test_focal_mean_over_batch_and_bits():
    torch = pytest.importorskip("torch")
    z = torch.tensor([[0.0, 2.0], [2.0, -3.0]], dtype=torch.float64)
    y = torch.tensor([[1.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    s = lambda t: 1 / (1 + math.exp(-t))
    hand = [(1 - s(0)) ** 2 * -math.log(s(0)), (1 - s(2)) ** 2 * -math.log(s(2)),
            s(2) ** 2 * -math.log(1 - s(2)), s(-3) ** 2 * -math.log(1 - s(-3))]
    assert float(_lb(2, z, y)) == pytest.approx(sum(hand) / 4, rel=1e-12)


# ---- 手順 3: NP の抽出の単体テスト（合成データ） ------------------------------------------------

FAKE_TRAINDATA = r'''
import numpy as np, pandas as pd
class Data:
    """TC traindata.Data の抽出に要る属性だけを同じ式で作る偽物（sample_ids は TC の本文と同じ）。"""
    def __init__(self, device='cpu', K=63, seed=0, holdout_folds=('np',)):
        self.rng = np.random.default_rng(seed)
        n_s = 300
        self.sid = np.repeat(np.arange(n_s), 6).astype(np.int64)
        self.mode = np.tile(np.array([1, 1, 1, -1, -1, -1]), n_s).astype(np.int64)
        st_pid = np.arange(n_s, dtype=np.int64); st_pid[::50] = -1              # pool に無い構造
        self.sid2pid = st_pid
        self.pmass = np.zeros(n_s)
        fold = np.array(['train'] * n_s, dtype=object); fold[1::40] = 'np'     # holdout の構造
        self.fold = fold
        is_hold = np.isin(fold, holdout_folds)
        ok = (~is_hold[self.sid]) & (self.sid2pid[self.sid] >= 0)
        self.tr = np.where(ok)[0]
        key = self.sid * 2 + (self.mode > 0)
        order = np.argsort(key, kind='mergesort'); ks = key[order]
        bounds = np.flatnonzero(np.diff(ks)) + 1
        starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [len(ks)]])
        self.grp_order = order; self.gk = ks[starts]; self.gs = starts; self.ge = ends
        self.key2g = dict(zip(self.gk.tolist(), range(len(self.gk))))
        self.tr_groups = np.array([self.key2g[k] for k in np.unique(key[self.tr])])
    def sample_ids(self, B):
        h = B // 2
        a = self.rng.choice(self.tr, size=h, replace=False)
        gs = self.rng.choice(self.tr_groups, size=B - h, replace=False)
        b = np.array([self.rng.choice(self.grp_order[self.gs[g]:self.ge[g]]) for g in gs])
        return np.concatenate([a, b])
'''


def _fake_tc(tmp_path):
    import pandas as pd
    (tmp_path / "src" / "casmi").mkdir(parents=True)
    (tmp_path / "src" / "casmi" / "__init__.py").write_text("")
    (tmp_path / "src" / "casmi" / "traindata.py").write_text(FAKE_TRAINDATA)
    (tmp_path / "scripts").mkdir(exist_ok=True)
    (tmp_path / "work").mkdir(exist_ok=True)
    src = np.where(np.arange(300) % 5 == 0, 2, np.where(np.arange(300) % 7 == 0, 3, 1))
    pd.DataFrame({"key": [f"K{i}" for i in range(300)], "src": src}).to_parquet(tmp_path / "work" / "pool_meta.parquet")
    # 期待の NP の組: pool にあり（i % 50 != 0）、holdout でなく（i % 40 != 1）、src ∈ {2,3} の構造 × 2 極性
    np_sids = [i for i in range(300) if i % 50 != 0 and i % 40 != 1 and src[i] in (2, 3)]
    return np_sids


DRIVER = r'''
import sys, json, importlib.util
import numpy as np
sys.path.insert(0, 'scripts')
spec = importlib.util.spec_from_file_location('w', 'scripts/fpnet06_v2.py'); w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
import casmi.traindata as td
w.NP_GROUPS_EXPECTED = NPEXP
D = w.DataNP('cpu', seed=7)
R = td.Data('cpu', seed=7)                                       # 同じ seed の元の Data（抽出の前半の照合用）
B = 32
first = D.sample_ids(B)
base_ref = td.Data.sample_ids(R, B - B // 2)
calls = [first] + [D.sample_ids(B) for _ in range(1999)]
np_set = set(int(g) for g in D.np_groups)
g_of = {}
for g in range(len(D.gk)):
    for i in D.grp_order[D.gs[g]:D.ge[g]]:
        g_of[int(i)] = g
tail_groups = [[g_of[int(i)] for i in c[B - B // 2:]] for c in calls]
cnt = np.zeros(len(D.gk), np.int64)
for tg in tail_groups:
    cnt[tg] += 1
print(json.dumps(dict(
    n_np_groups=len(np_set), np_sids=sorted(set(int(g) // 2 for g in D.gk[D.np_groups])),
    lens=sorted(set(len(c) for c in calls)),
    tail_all_np=all(g in np_set for tg in tail_groups for g in tg),
    tail_distinct=all(len(set(tg)) == len(tg) for tg in tail_groups),
    head_matches_tc=bool(np.array_equal(first[:B - B // 2], base_ref)),
    head_in_tr=all(np.isin(c[:B - B // 2], D.tr).all() for c in calls),
    n_frac=len(D.np_frac), frac0=D.np_frac[0],
    frac0_check=float(np.mean([D.sid_np[D.sid[i]] for i in first])),
    np_cnt_min=int(cnt[D.np_groups].min()), np_cnt_max=int(cnt[D.np_groups].max()),
    np_cnt_mean=float(cnt[D.np_groups].mean()), other_cnt=int(np.delete(cnt, D.np_groups).sum()))))
'''


def test_datanp_takes_half_batch_from_np_groups(tmp_path):
    np_sids = _fake_tc(tmp_path)
    (tmp_path / "scripts" / v2.WRAPPER_NAME).write_text(v2.WRAPPER)
    (tmp_path / "drv.py").write_text(DRIVER.replace("NPEXP", str(2 * len(np_sids))))
    p = subprocess.run([sys.executable, "drv.py"], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["n_np_groups"] == 2 * len(np_sids) and r["np_sids"] == np_sids
    assert r["lens"] == [32]
    assert r["tail_all_np"] and r["tail_distinct"]            # 後半の B//2 本はすべて NP の組から、組は重複なし
    assert r["head_matches_tc"] and r["head_in_tr"]           # 前半は元の sample_ids(B − B//2) そのもの
    assert r["n_frac"] == 10 and r["frac0"] == pytest.approx(r["frac0_check"]) and r["frac0"] >= 0.5
    # 一様: 2000 回 × 16 組 / NP の組の数 の回数のまわり（どの組も引かれ、偏りが小さい）
    exp = 2000 * 16 / r["n_np_groups"]
    assert r["np_cnt_mean"] == pytest.approx(exp) and r["np_cnt_min"] > 0.6 * exp and r["np_cnt_max"] < 1.4 * exp
    assert "NPV2_GROUPS" in p.stdout and p.stdout.count("NPV2_BATCH") == 10


def test_datanp_refuses_wrong_np_group_count(tmp_path):
    _fake_tc(tmp_path)
    (tmp_path / "scripts" / v2.WRAPPER_NAME).write_text(v2.WRAPPER)
    (tmp_path / "drv.py").write_text(DRIVER.replace("NPEXP", "35779"))
    p = subprocess.run([sys.executable, "drv.py"], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert p.returncode != 0 and "np groups" in p.stderr


FAKE_06 = textwrap.dedent(r'''
    """fake TC 06"""
    import os, sys, argparse
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    import numpy as np
    from casmi.traindata import Data
    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument('--steps', type=int); ap.add_argument('--out'); ap.add_argument('--holdout')
        a = ap.parse_args()
        D = Data('cpu', seed=7, holdout_folds=tuple(a.holdout.split(',')))
        print('DATA_CLASS', type(D).__name__, flush=True)
        for step in range(12):
            ids = D.sample_ids(32)
            if step % 4 == 0:
                print(f"step {step} bce 0.1000 ctr 1.0000 top1 0.500 el 0.100 lr 3.00e-04 {step * 10 + 5}s 99 spec/s", flush=True)
        import torch
        import torch.nn.functional as F
        z = torch.tensor([[0.0, 2.0], [2.0, -3.0]]).requires_grad_(True)
        ypos = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
        lb = F.binary_cross_entropy_with_logits(z, ypos)
        lb.backward()
        print('LB %.6f' % lb.item(), flush=True)
        print('  VAL step 2000: np 0.4000 np-merged 0.4100 nplib 0.5000 syn 0.6000 <- best', flush=True)
        open(a.out, 'wb').write(b'best'); open(a.out.replace('.pt', '_last.pt'), 'wb').write(b'last')
        print('ARGS', a.steps, a.holdout, flush=True)
    if __name__ == '__main__':
        main()
''').replace("\n", "\r\n")


def test_runner_end_to_end_with_fake_tc(tmp_path):
    inp = tmp_path / "input"; work = tmp_path / "working"; r = tmp_path / "R"
    tc = inp / "tc"
    np_sids = _fake_tc(tc)                                     # tc/src/casmi, tc/work/pool_meta.parquet
    import shutil
    shutil.move(str(tc / "src" / "casmi"), str(tc / "casmi")); shutil.rmtree(tc / "src")
    (tc / "scripts" / "06_train_fpnet.py").write_bytes(FAKE_06.encode())
    (inp / "spec").mkdir(); (inp / "pool").mkdir()
    for n in v2.SPEC_FILES:
        (inp / "spec" / n).write_bytes(b"")
    for n in v2.POOL_FILES:
        if n == "pool_meta.parquet":
            shutil.copy(tc / "work" / n, inp / "pool" / n)
        else:
            (inp / "pool" / n).write_bytes(b"")
    shutil.rmtree(tc / "work")
    src = _src()
    n_np = 2 * len(np_sids)
    assert src.count("NP_GROUPS_EXPECTED = 35779") == 2           # セルの定数とラッパーの中
    src = src.replace("NP_GROUPS_EXPECTED = 35779", f"NP_GROUPS_EXPECTED = {n_np}")
    src = src.replace("/kaggle/working", str(work)).replace("Path('/kaggle/input')", f"Path({str(inp)!r})")
    src = src.replace("Path('/tmp/R')", f"Path({str(r)!r})").replace("pip install -q rdkit==2026.03.3", "pip --version")
    cell = tmp_path / "cell.py"; cell.write_text(src)
    p = subprocess.run([sys.executable, str(cell)], capture_output=True, text=True, timeout=300)
    assert "FPNET06_V2" in p.stdout, p.stdout + p.stderr
    rep = json.loads((work / "out" / "v2_report.json").read_text())
    assert rep["status"] == "ok", rep
    assert rep["issue"] == 315 and rep["np_groups"]["n_np_groups"] == n_np
    assert len(rep["np_frac_first"]) == 10 and rep["np_frac_first_mean"] >= 0.5
    assert rep["patched"]["data"].endswith("DataNP")
    assert rep["copy_diff"]["line_no"] == FAKE_06.split("\r\n").index(
        "    lb = F.binary_cross_entropy_with_logits(z, ypos)") + 1
    assert rep["cmd"][1] == "scripts/fpnet06_v2.py"
    assert rep["cmd"][2:] == v2.TRAIN_ARGS[:3] + [str(work) + "/out/fpnet_v2.pt"] + v2.TRAIN_ARGS[4:]
    log = (work / "out" / "fpnet06_v2.log").read_text()
    assert "DATA_CLASS DataNP" in log and "ARGS 40000 np,nplib,syn,plusk,twin" in log
    s = lambda t: 1 / (1 + math.exp(-t))
    hand = ((1 - s(0)) ** 2 * -math.log(s(0)) + (1 - s(2)) ** 2 * -math.log(s(2))
            + s(2) ** 2 * -math.log(1 - s(2)) + s(-3) ** 2 * -math.log(1 - s(-3))) / 4
    assert f"LB {hand:.6f}" in log                               # 写しの中で focal の行が実際に走った（関数の中の walrus）
    copy = (r / "scripts" / v2.COPY_NAME).read_bytes()
    assert b"\r\n" in copy and v2.V2_FUNCS.split("'")[1].encode() not in copy
    assert (r / "scripts" / "06_train_fpnet.py").read_bytes() == FAKE_06.encode()   # TC のファイルは書き換えない
    assert [c["step"] for c in rep["curve"]] == [0, 4, 8] and rep["best_val"]["np"] == 0.4
    assert "V2_STEP" in p.stdout and "V2_VAL" in p.stdout and "NPV2_BATCH" in p.stdout
