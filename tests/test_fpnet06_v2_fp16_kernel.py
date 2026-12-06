"""#315 FPNet 版 2 の fp16 版の生成器（scripts/train/make_fpnet06_v2_fp16_kernel.py）のテスト。

版 1（A′-fp16、PR #343）との差が、事前登録の 2 点（NP の組の抽出・focal）と名前だけであること、
精度の編集が PR #343 と同じであること（共有のモジュールの sha256、RUNNER の編集と版 1 の RUNNER の sha256）を確かめる。
"""
import difflib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
sys.path.insert(0, str(ROOT / "tests"))
import fpnet06_fp16_edits as fe  # noqa: E402
import make_fpnet06_aprime_kernel as ap  # noqa: E402
import make_fpnet06_v2_kernel as v2  # noqa: E402
import make_fpnet06_v2_fp16_kernel as m  # noqa: E402

# PR #343（tests/test_fpnet06_fp16_kernel.py）と同じ固定の値。編集を変えるときは両方の PR で直してレビューを通す
FP16_EDITS_SHA256 = "32b9ff11f339f15d9a8cd73b584734b9ee69cb415c0989bfb7cbf265f746c2a5"
# PR #343 の head 94a8b16 で計算した値: repr(make_fpnet06_fp16_kernel.COMMON_EDITS) と RUNNERS['aprime'] の sha256
PR343_COMMON_EDITS_REPR_SHA256 = "f3bea1527cb28748e705af4a47903879a6e9b38a03a52a280f3fdafa88c150dd"
PR343_APRIME_FP16_RUNNER_SHA256 = "791f773b3debf2e28548b5c54e1fdc0dd3584635410e02414310bb67fd157bf8"
TC06_LOCAL = Path("/Users/taichi/.hermes/profiles/massspec/cache/scratch/tc/scripts/06_train_fpnet.py")


def _src(v):
    nb, _ = m.build(v)
    return "".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")


def _pm(a, b):
    d = list(difflib.ndiff(a.splitlines(), b.splitlines()))
    return [l[2:] for l in d if l.startswith("- ")], [l[2:] for l in d if l.startswith("+ ")]


# ---- 精度の編集が PR #343 と同じ ----------------------------------------------------------------------------

def test_edits_module_pinned_same_as_pr343():
    b = (ROOT / "scripts/train/fpnet06_fp16_edits.py").read_bytes()
    assert hashlib.sha256(b).hexdigest() == FP16_EDITS_SHA256
    assert m.FP16_EDITS_SRC.encode("utf-8") == b
    for v in m.VARIANTS:
        assert f"FP16_EDITS_SRC = {b.decode('utf-8')!r}" in _src(v)


def test_runner_fp16_edits_and_v1_runner_same_as_pr343():
    assert hashlib.sha256(repr(m.FP16_RUNNER_EDITS).encode()).hexdigest() == PR343_COMMON_EDITS_REPR_SHA256
    assert hashlib.sha256(m.V1_RUNNER.encode()).hexdigest() == PR343_APRIME_FP16_RUNNER_SHA256
    # 版 1 の 06 の写しの名前・TC 06 の sha256 も #343 と同じ
    assert m.FP16_COPY_NAME == "fpnet06_fp16.py" and m.TC06_SHA256.startswith("20ae6ca4")


# ---- 生成の時点の確かめ -------------------------------------------------------------------------------------

def test_compiles_and_push_size():
    compile(m.WRAPPER, m.WRAPPER_NAME, "exec")
    for v in m.VARIANTS:
        compile(_src(v), f"<{v}>", "exec")
        nb_b, _ = m.render(v)
        assert m.push_size(nb_b) < 1_000_000


def test_hparams_and_metadata():
    m.check_hparams()
    assert m.train_args("full") == v2.TRAIN_ARGS
    assert m.train_args("speed") == ["--steps", "500", "--out", "/kaggle/working/out/fpnet06_v2_fp16_speed.pt",
                                     "--holdout", "np,nplib,syn,plusk,twin"]
    _, ameta = ap.build()
    for v, slug in (("speed", "taichiiiii/casmi26-fpnet06-v2-fp16-speed"), ("full", "taichiiiii/casmi26-fpnet06-v2-fp16")):
        _, meta = m.build(v)
        assert meta["id"] == slug and meta["is_private"] is True and meta["enable_gpu"] is True
        assert {k: x for k, x in meta.items() if k not in ("id", "title")} == \
            {k: x for k, x in ameta.items() if k not in ("id", "title")}
        src = _src(v)
        assert "cmd = [sys.executable, 'scripts/' + WRAPPER_NAME] + TRAIN_ARGS" in src
        for hp in ("--bs", "--lr", "--d'", "--layers", "--heads", "--K", "--lam", "--mu", "--warm", "--seed",
                   "--val_every", "--ema", "--merge_p", "--resume"):
            assert hp not in src, hp
        assert "rdkit==2026.03.3" in src
    assert m.VARIANTS["speed"]["timeout_s"] == 7200 and m.VARIANTS["full"]["timeout_s"] == ap.TIMEOUT_S
    assert m.VARIANTS["full"]["out_pt"] == v2.OUT_PT == "/kaggle/working/out/fpnet_v2.pt"


# 版 1（A′-fp16）→ 版 2 fp16 で消える行。名前（issue・report・log・印）、起動するもの（06 の写し → ラッパー）、
# NP の記録の初期化、status の条件、最後の印の項目だけ
REMOVED_V1_TO_V2 = [
    "REP = dict(issue=317, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started', precision='fp16+GradScaler')",
    "    tmp = OUT / 'aprime_report.json.tmp'",
    "    tmp.write_text(json.dumps(REP, indent=1, default=str)); os.replace(tmp, OUT / 'aprime_report.json')",
    "    cmd = [sys.executable, 'scripts/' + COPY_NAME] + TRAIN_ARGS",
    "    REP.update(curve=[], val=[], other_lines=[], fp16=[], fp16_final=None, nonfinite_skips=0)",
    "    with open(OUT / 'fpnet06_aprime.log', 'w') as lf:",
    "                print('APRIME_STEP', json.dumps(REP['curve'][-1]), flush=True)",
    "                print('APRIME_VAL', json.dumps(REP['val'][-1]), flush=True)",
    "                             and REP['fp16_final'] is not None) else 'error'",
    "    print('FPNET06_APRIME', json.dumps({k: REP.get(k) for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', "
    "'weights', 'skipped_total', 'scale_min', 'scale_last', 'losses_finite')}), flush=True)",
]


def test_ndiff_v1_to_v2_is_only_the_two_prereg_points_and_names():
    removed, added = _pm(m.V1_RUNNER, m.RUNNERS["full"])
    assert removed == REMOVED_V1_TO_V2
    # 足した行は、bf16 の版 2 が A′ に足した行（名前の替え・NP の記録・focal の写し・ラッパー）と同じ中身だけ
    v2_added = set(_pm(ap.RUNNER, v2.RUNNER)[1])
    allowed = v2_added | {
        "REP = dict(issue=315, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started', precision='fp16+GradScaler')",
        "    new06f, REP['copy_diff'] = make_focal_copy((R / 'scripts' / COPY_NAME).read_bytes().decode('utf-8'), GAMMA)",
        "    (R / 'scripts' / FOCAL_NAME).write_bytes(new06f.encode('utf-8'))",
        "    REP['copy_sha256'] = sha256_file(R / 'scripts' / FOCAL_NAME)",
        "    REP.update(curve=[], val=[], other_lines=[], fp16=[], fp16_final=None, nonfinite_skips=0, np_groups=None, "
        "np_frac_first=[], patched=None)",
        "                             and REP['fp16_final'] is not None",
        "    print('FPNET06_V2', json.dumps({k: REP.get(k) for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', "
        "'weights', 'skipped_total', 'scale_min', 'scale_last', 'losses_finite', 'np_groups', 'np_frac_first_mean')}), "
        "flush=True)",
    }
    assert set(added) <= allowed, sorted(set(added) - allowed)
    # 精度の行（版 1 で足した fp16 の記録・GradScaler の要約）は 1 行も消えていない
    v2_lines = set(m.RUNNERS["full"].splitlines())
    for l in _pm(ap.RUNNER, m.V1_RUNNER)[1]:
        assert l in v2_lines or l in REMOVED_V1_TO_V2, l


# bf16 の版 2 → fp16 の版 2 で消える行（＝ A′ → A′-fp16 の精度の編集が当たる行と、focal の写しの元が fp16 の写しになる 2 行）
REMOVED_V2BF16_TO_V2FP16 = [
    "REP = dict(issue=315, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started')",
    "    new06, REP['copy_diff'] = make_focal_copy((R / 'scripts/06_train_fpnet.py').read_bytes().decode('utf-8'), GAMMA)",
    "    REP['copy_sha256'] = sha256_file(R / 'scripts' / COPY_NAME)",
    "    REP.update(curve=[], val=[], other_lines=[], np_groups=None, np_frac_first=[], patched=None)",
    "    print('FPNET06_V2', json.dumps({k: REP.get(k) for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', "
    "'weights', 'np_groups', 'np_frac_first_mean')}), flush=True)",
]


def test_ndiff_v2_bf16_to_v2_fp16_is_only_the_common_precision_edits():
    removed, added = _pm(v2.RUNNER, m.RUNNERS["full"])
    assert removed == REMOVED_V2BF16_TO_V2FP16
    fp16_added = set(_pm(ap.RUNNER, m.V1_RUNNER)[1])          # A′ → A′-fp16 で足した行
    rest = [l for l in added if l not in fp16_added]
    assert rest == [
        "REP = dict(issue=315, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started', precision='fp16+GradScaler')",
        "    new06f, REP['copy_diff'] = make_focal_copy((R / 'scripts' / COPY_NAME).read_bytes().decode('utf-8'), GAMMA)",
        "    (R / 'scripts' / FOCAL_NAME).write_bytes(new06f.encode('utf-8'))",
        "    REP['copy_sha256'] = sha256_file(R / 'scripts' / FOCAL_NAME)",
        "    REP.update(curve=[], val=[], other_lines=[], fp16=[], fp16_final=None, nonfinite_skips=0, np_groups=None, "
        "np_frac_first=[], patched=None)",
        "                             and REP['fp16_final'] is not None",     # #343 の status の条件（括弧の前で行を分けた形）
        "    print('FPNET06_V2', json.dumps({k: REP.get(k) for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', "
        "'weights', 'skipped_total', 'scale_min', 'scale_last', 'losses_finite', 'np_groups', 'np_frac_first_mean')}), "
        "flush=True)",
    ]


def test_speed_differs_from_full_only_in_names():
    removed, added = _pm(m.RUNNERS["full"], m.RUNNERS["speed"])
    assert len(removed) == len(added) == 6
    for a, b in zip(removed, added):
        assert any(x in a and y in b for x, y in (("v2_report", "v2_speed_report"), ("fpnet06_v2.log", "fpnet06_v2_fp16_speed.log"),
                                                  ("'V2_STEP'", "'V2SPEED_STEP'"), ("'V2_VAL'", "'V2SPEED_VAL'"),
                                                  ("'FPNET06_V2'", "'FPNET06_V2_FP16_SPEED'"))), (a, b)


def test_wrapper_differs_from_v2_only_in_copy_name():
    removed, added = _pm(v2.WRAPPER, m.WRAPPER)
    assert removed == ["COPY_NAME = 'fpnet06_focal.py'"] and added == ["COPY_NAME = 'fpnet06_fp16_focal.py'"]


def test_committed_kernels_match_generator():
    for v, c in m.VARIANTS.items():
        nb_b, meta_b = m.render(v)
        assert (c["kdir"] / "notebook.ipynb").read_bytes() == nb_b
        assert (c["kdir"] / "kernel-metadata.json").read_bytes() == meta_b
        r = subprocess.run(["git", "check-ignore", "-q", str(c["kdir"] / "notebook.ipynb")], cwd=ROOT)
        assert r.returncode == 1, "notebook が .gitignore で落ちる"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train/make_fpnet06_v2_fp16_kernel.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---- 06 の写し: 版 1 → 版 2 は focal の 1 行だけ --------------------------------------------------------------

# TC 06 の該当の行（fp16 の 7 か所と BCE の 1 行）を含む、CPU で動く小さな 06（CRLF）。FAKE_SCALER=1 のときは
# GradScaler を偽物に替え、3 回目と 7 回目の step を飛ばし（scale を半分に）、step 5 で「non-finite loss, skip」を出す
FAKE_06 = textwrap.dedent('''\
    """fake TC 06"""
    import argparse, os, sys, time, torch, torch.nn.functional as F
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    from casmi.traindata import Data


    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument('--steps', type=int); ap.add_argument('--out'); ap.add_argument('--holdout')
        a = ap.parse_args(); a.lr = 3e-4
        D = Data('cpu', seed=7, holdout_folds=tuple(a.holdout.split(',')))
        print('DATA_CLASS', type(D).__name__, flush=True)
        if os.environ.get('FAKE_SCALER'):
            class S:
                def __init__(self, dev):
                    self.s, self.n = 65536.0, 0
                def get_scale(self):
                    return self.s
                def scale(self, x):
                    return x * self.s
                def unscale_(self, o):
                    for g in o.param_groups:
                        for p in g['params']:
                            p.grad /= self.s
                def step(self, o):
                    self.n += 1
                    if self.n not in (3, 7):
                        o.step()
                def update(self):
                    if self.n in (3, 7):
                        self.s /= 2
            torch.amp.GradScaler = S
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 1)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.98))
        best = 0.405
        t0 = time.time(); acc = dict(bce=0.0, ctr=0.0, top1=0.0, el=0.0, n=0)
        for step in range(a.steps):
            ids = D.sample_ids(32)
            x = torch.randn(8, 4)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = model(x)
            loss = F.mse_loss(z.float(), torch.zeros(8, 1))
            if os.environ.get('FAKE_SCALER') and step == 5:
                print('non-finite loss, skip', flush=True); continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 200 == 0:
                print(f"step {step} bce 0.1000 ctr 1.0000 top1 0.500 el 0.100 lr 3.00e-04 {step // 2 + 5}s 99 spec/s", flush=True)
                acc = dict(bce=0.0, ctr=0.0, top1=0.0, el=0.0, n=0)
        z = torch.tensor([[0.0, 2.0], [2.0, -3.0]]).requires_grad_(True)
        ypos = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
        lb = F.binary_cross_entropy_with_logits(z, ypos)
        print('LB %.6f' % lb.item(), flush=True)
        print('  VAL step 500: np 0.4000 np-merged 0.4100 nplib 0.5000 syn 0.6000 <- best', flush=True)
        open(a.out, 'wb').write(b'best'); open(a.out.replace('.pt', '_last.pt'), 'wb').write(b'last')
        print('ARGS', a.steps, a.holdout, flush=True)
        print('done; best', best, flush=True)


    if __name__ == '__main__':
        main()
    ''').replace("\n", "\r\n")


def test_06_copies_v1_to_v2_is_one_focal_line_keeping_crlf():
    c1, c2, info = m.copies_of_06(FAKE_06)
    assert c1 == fe.make_fp16_copy(FAKE_06)[0]                  # 版 1 の写しは #343 と同じ関数の出力
    a, b = c1.splitlines(keepends=True), c2.splitlines(keepends=True)
    changed = [i for i in range(len(a)) if a[i] != b[i]]
    assert len(changed) == 1 and info["line_no"] == changed[0] + 1
    assert a[changed[0]].strip() == "lb = F.binary_cross_entropy_with_logits(z, ypos)" and b[changed[0]].endswith("\r\n")
    assert "dtype=torch.float16" in c2 and "bfloat16" not in c2 and "scaler.scale(loss).backward()" in c2
    compile(c2, m.FOCAL_NAME, "exec")


@pytest.mark.skipif(not TC06_LOCAL.exists(), reason="手元の TC 06 が無い（CI）")
def test_real_tc06_v1_to_v2_is_line_66_only():
    diff, info = m.tc06_diff(TC06_LOCAL)
    assert info["tc06_sha256"] == m.TC06_SHA256 and info["n_lines"] == 107 and info["line_no"] == 66
    body = [l for l in diff.splitlines() if not l.startswith(("---", "+++", "@@"))]
    assert len([l for l in body if l.startswith("-")]) == 1 and len([l for l in body if l.startswith("+")]) == 1
    text = TC06_LOCAL.read_bytes().decode("utf-8")
    c1, c2, _ = m.copies_of_06(text)
    assert [i + 1 for i, (x, y) in enumerate(zip(text.splitlines(), c1.splitlines())) if x != y] == [33, 62, 76, 77, 78, 89, 103]


# ---- 端から端まで（偽の TC、CPU） ------------------------------------------------------------------------------

def _run_cell(tmp_path, v, env_extra):
    pytest.importorskip("torch")
    from test_fpnet06_v2_kernel import _fake_tc
    inp = tmp_path / "input"; work = tmp_path / "working"; r = tmp_path / "R"
    tc = inp / "tc"
    np_sids = _fake_tc(tc)                                     # tc/src/casmi, tc/work/pool_meta.parquet
    shutil.move(str(tc / "src" / "casmi"), str(tc / "casmi")); shutil.rmtree(tc / "src")
    (tc / "scripts" / "06_train_fpnet.py").write_bytes(FAKE_06.encode())
    (inp / "spec").mkdir(); (inp / "pool").mkdir()
    for n in ap.SPEC_FILES:
        (inp / "spec" / n).write_bytes(b"")
    for n in ap.POOL_FILES:
        if n == "pool_meta.parquet":
            shutil.copy(tc / "work" / n, inp / "pool" / n)
        else:
            (inp / "pool" / n).write_bytes(b"")
    shutil.rmtree(tc / "work")
    src = _src(v)
    n_np = 2 * len(np_sids)
    assert src.count("NP_GROUPS_EXPECTED = 35779") == 2           # セルの定数とラッパーの中
    src = src.replace("NP_GROUPS_EXPECTED = 35779", f"NP_GROUPS_EXPECTED = {n_np}")
    src = src.replace("/kaggle/working", str(work)).replace("Path('/kaggle/input')", f"Path({str(inp)!r})")
    src = src.replace("Path('/tmp/R')", f"Path({str(r)!r})").replace("pip install -q rdkit==2026.03.3", "pip --version")
    cell = tmp_path / "cell.py"; cell.write_text(src)
    p = subprocess.run([sys.executable, str(cell)], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, **env_extra))
    rep = json.loads((work / "out" / m.VARIANTS[v]["report"]).read_text())
    assert (r / "scripts" / "06_train_fpnet.py").read_bytes() == FAKE_06.encode()   # TC のファイルは書き換えない
    return p, rep, work, r, n_np


def _hand_focal():
    s = lambda t: 1 / (1 + math.exp(-t))
    return ((1 - s(0)) ** 2 * -math.log(s(0)) + (1 - s(2)) ** 2 * -math.log(s(2))
            + s(2) ** 2 * -math.log(1 - s(2)) + s(-3) ** 2 * -math.log(1 - s(-3))) / 4


def test_speed_runner_end_to_end_fake_scaler(tmp_path):
    p, rep, work, r, n_np = _run_cell(tmp_path, "speed", {"FAKE_SCALER": "1"})
    assert rep["status"] == "ok", (rep.get("error"), rep.get("tail"), p.stderr[-2000:])
    assert rep["issue"] == 315 and rep["precision"] == "fp16+GradScaler"
    assert rep["cmd"][1] == "scripts/fpnet06_v2.py" and rep["cmd"][2:4] == ["--steps", "500"]
    # 精度の記録（#343 の速さの測定と同じ偽の scaler で同じ値）
    assert [c["step"] for c in rep["curve"]] == [0, 200, 400] and rep["it_per_s"] == 2.0
    assert [d["step"] for d in rep["fp16"]] == [0, 200, 400]
    assert rep["skipped_scaler"] == 2 and rep["nonfinite_skips"] == 1 and rep["skipped_total"] == 3
    assert rep["scale_min"] == 16384.0 and rep["losses_finite"] is True
    assert rep["fp16_edits_sha256"] == FP16_EDITS_SHA256 and len(rep["fp16_copy_diff"]["changed"]) == 7
    # 事前登録の 2 点
    assert rep["np_groups"]["n_np_groups"] == n_np and len(rep["np_frac_first"]) == 10 and rep["np_frac_first_mean"] >= 0.5
    assert rep["patched"]["data"].endswith("DataNP")
    assert rep["copy_diff"]["line_no"] == FAKE_06.split("\r\n").index("    lb = F.binary_cross_entropy_with_logits(z, ypos)") + 1
    log = (work / "out" / "fpnet06_v2_fp16_speed.log").read_text()
    assert "DATA_CLASS DataNP" in log and f"LB {_hand_focal():.6f}" in log and "ARGS 500 np,nplib,syn,plusk,twin" in log
    c1 = (r / "scripts" / m.FP16_COPY_NAME).read_bytes().decode()
    c2 = (r / "scripts" / m.FOCAL_NAME).read_bytes().decode()
    assert c1 == fe.make_fp16_copy(FAKE_06)[0] and "\r\n" in c2
    assert [i for i, (x, y) in enumerate(zip(c1.splitlines(), c2.splitlines())) if x != y] == [rep["copy_diff"]["line_no"] - 1]
    assert rep["weights"]["fpnet06_v2_fp16_speed.pt"]["sha256"] == hashlib.sha256(b"best").hexdigest()
    for tag in ("FPNET06_V2_FP16_SPEED", "V2SPEED_STEP", "V2SPEED_VAL", "FP16_LINE", "NPV2_BATCH"):
        assert tag in p.stdout, tag


def test_full_runner_end_to_end_real_scaler_on_cpu(tmp_path):
    # CUDA の無い環境では GradScaler('cuda') と autocast('cuda') は警告して無効になる（scale 1.0、飛ばす数 0）
    p, rep, work, r, n_np = _run_cell(tmp_path, "full", {"FAKE_SCALER": ""})
    assert rep["status"] == "ok", (rep.get("error"), rep.get("tail"), p.stderr[-2000:])
    assert rep["cmd"][2:] == m.train_args("full")[:3] + [str(work) + "/out/fpnet_v2.pt"] + m.train_args("full")[4:]
    assert len(rep["curve"]) == 200 and rep["skipped_total"] == 0 and rep["scale_last"] == 1.0
    assert rep["np_groups"]["n_np_groups"] == n_np and rep["patched"]["data"].endswith("DataNP")
    assert rep["weights"]["fpnet_v2.pt"]["sha256"] == hashlib.sha256(b"best").hexdigest()
    log = (work / "out" / "fpnet06_v2.log").read_text()
    assert "ARGS 40000 np,nplib,syn,plusk,twin" in log and f"LB {_hand_focal():.6f}" in log
    assert "FPNET06_V2" in p.stdout and "V2_STEP" in p.stdout
