"""#317 A′ の fp16 版の生成器（scripts/train/make_fpnet06_fp16_kernel.py）と編集（scripts/train/fpnet06_fp16_edits.py）のテスト。"""
import difflib
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import fpnet06_fp16_edits as fe  # noqa: E402
import make_fpnet06_aprime_kernel as ap  # noqa: E402
import make_fpnet06_fp16_kernel as m  # noqa: E402

# 編集の本文を固定する（FPNet 版 2 の fp16 版も同じファイルを使う。変えるときはここも直してレビューを通す）
FP16_EDITS_SHA256 = "32b9ff11f339f15d9a8cd73b584734b9ee69cb415c0989bfb7cbf265f746c2a5"
TC06_LOCAL = Path("/Users/taichi/.hermes/profiles/massspec/cache/scratch/tc/scripts/06_train_fpnet.py")


def _src(v):
    nb, _ = m.build(v)
    return "".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")


def test_edits_module_pinned():
    b = (ROOT / "scripts/train/fpnet06_fp16_edits.py").read_bytes()
    assert hashlib.sha256(b).hexdigest() == FP16_EDITS_SHA256
    assert m.FP16_EDITS_SRC.encode("utf-8") == b
    for v in m.VARIANTS:
        assert f"FP16_EDITS_SRC = {b.decode('utf-8')!r}" in _src(v)


def test_edits_list():
    olds = [o for o, _, _ in fe.FP16_EDITS]
    assert olds == ["with torch.autocast('cuda', dtype=torch.bfloat16):", fe.OLD_OPT, "loss.backward()", fe.OLD_CLIP,
                    "opt.step()", fe.OLD_ACC, fe.OLD_DONE]
    assert all(n == 1 for _, _, n in fe.FP16_EDITS)
    assert fe.FP16_EDITS[0][1] == "with torch.autocast('cuda', dtype=torch.float16):"
    # ハイパラの値を新しく書いていない（AdamW の行は元の文字列をそのまま頭に残す）
    assert fe.FP16_EDITS[1][1].startswith(fe.OLD_OPT + "; scaler = torch.amp.GradScaler('cuda');")
    assert fe.FP16_EDITS[3][1].endswith(fe.OLD_CLIP) and fe.FP16_EDITS[5][1].endswith(fe.OLD_ACC.lstrip())
    assert fe.FP16_EDITS[6][1].endswith(fe.OLD_DONE.lstrip())


def test_compiles_and_push_size():
    for v in m.VARIANTS:
        compile(_src(v), f"<{v}>", "exec")
        nb_b, _ = m.render(v)
        assert m.push_size(nb_b) < 1_000_000


def test_hparams_and_metadata():
    m.check_hparams()
    assert m.train_args("aprime") == ap.TRAIN_ARGS
    assert m.train_args("speed") == ["--steps", "500", "--out", "/kaggle/working/out/fpnet06_fp16_speed.pt",
                                     "--holdout", "np,nplib,syn,plusk,twin"]
    _, ameta = ap.build()
    for v, slug in (("speed", "taichiiiii/casmi26-fpnet06-fp16-speed"), ("aprime", "taichiiiii/casmi26-fpnet06-aprime-fp16")):
        _, meta = m.build(v)
        assert meta["id"] == slug and meta["is_private"] is True and meta["enable_gpu"] is True
        assert {k: x for k, x in meta.items() if k not in ("id", "title")} == \
            {k: x for k, x in ameta.items() if k not in ("id", "title")}
        src = _src(v)
        assert "cmd = [sys.executable, 'scripts/' + COPY_NAME] + TRAIN_ARGS" in src
        for hp in ("--bs", "--lr", "--d'", "--layers", "--heads", "--K", "--lam", "--mu", "--warm", "--seed",
                   "--val_every", "--ema", "--merge_p", "--resume"):
            assert hp not in src, hp
    # PR #339 の glob（ファイル名 fpnet_aprime.pt がちょうど 1 回）の前提を保つ
    assert m.VARIANTS["aprime"]["out_pt"] == "/kaggle/working/out/fpnet_aprime.pt"
    assert m.VARIANTS["speed"]["timeout_s"] == 7200 and m.VARIANTS["aprime"]["timeout_s"] == ap.TIMEOUT_S


REMOVED_COMMON = [
    "REP = dict(issue=317, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started')",
    "    cmd = [sys.executable, 'scripts/06_train_fpnet.py'] + TRAIN_ARGS",
    "    REP.update(curve=[], val=[], other_lines=[])",
    "    REP['status'] = 'ok' if rc == 0 and not killed.is_set() and REP['weights'].get(Path(OUT_PT).name) else 'error'",
    "    print('FPNET06_APRIME', json.dumps({k: REP.get(k) for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', 'weights')}), flush=True)",
]
REMOVED_SPEED = [
    "    tmp = OUT / 'aprime_report.json.tmp'",
    "    tmp.write_text(json.dumps(REP, indent=1, default=str)); os.replace(tmp, OUT / 'aprime_report.json')",
    "    with open(OUT / 'fpnet06_aprime.log', 'w') as lf:",
    "                print('APRIME_STEP', json.dumps(REP['curve'][-1]), flush=True)",
    "                print('APRIME_VAL', json.dumps(REP['val'][-1]), flush=True)",
]


def _removed(v):
    return [l[2:] for l in difflib.ndiff(ap.RUNNER.splitlines(), m.RUNNERS[v].splitlines()) if l.startswith("- ")]


def test_runner_differs_from_aprime_only_in_listed_lines():
    assert sorted(_removed("aprime")) == sorted(REMOVED_COMMON)
    assert sorted(_removed("speed")) == sorted(REMOVED_COMMON + REMOVED_SPEED)
    # 2 本の RUNNER の違いは速さの測定の名前の編集だけ
    d = [l for l in difflib.ndiff(m.RUNNERS["aprime"].splitlines(), m.RUNNERS["speed"].splitlines()) if l[:2] in ("- ", "+ ")]
    assert len([l for l in d if l.startswith("- ")]) == 6 and len([l for l in d if l.startswith("+ ")]) == 6


def test_committed_kernels_match_generator():
    for v, c in m.VARIANTS.items():
        nb_b, meta_b = m.render(v)
        assert (c["kdir"] / "notebook.ipynb").read_bytes() == nb_b
        assert (c["kdir"] / "kernel-metadata.json").read_bytes() == meta_b
        r = subprocess.run(["git", "check-ignore", "-q", str(c["kdir"] / "notebook.ipynb")], cwd=ROOT)
        assert r.returncode == 1, "notebook が .gitignore で落ちる"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train/make_fpnet06_fp16_kernel.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# TC 06 の該当の行をそのまま含む、CPU で動く小さな 06（CRLF）。FAKE_SCALER=1 のときは GradScaler を偽物に替え、
# 3 回目と 7 回目の step を飛ばし（scale を半分に）、step 5 で 06 と同じ「non-finite loss, skip」を出す
FAKE_06 = """import argparse, os, time, torch, torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int); ap.add_argument('--out'); ap.add_argument('--holdout')
    a = ap.parse_args(); a.lr = 3e-4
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
    print('  VAL step 500: np 0.4000 np-merged 0.4100 nplib 0.5000 syn 0.6000 <- best', flush=True)
    open(a.out, 'wb').write(b'best'); open(a.out.replace('.pt', '_last.pt'), 'wb').write(b'last')
    print('done; best', best, flush=True)


if __name__ == '__main__':
    main()
""".replace("\n", "\r\n")


def test_fp16_copy_changes_exactly_the_edit_lines_keeping_crlf():
    new, info = fe.make_fp16_copy(FAKE_06)
    a, b = FAKE_06.splitlines(keepends=True), new.splitlines(keepends=True)
    changed = [i for i in range(len(a)) if a[i] != b[i]]
    assert len(changed) == len(fe.FP16_EDITS) == 7 and [c["line_no"] for c in info["changed"]] == [i + 1 for i in changed]
    assert all(b[i].endswith("\r\n") for i in changed)
    assert "dtype=torch.float16" in new and "bfloat16" not in new
    compile(new, "fpnet06_fp16.py", "exec")
    with pytest.raises(AssertionError):
        fe.make_fp16_copy(FAKE_06.replace("loss.backward()", "loss.sum().backward()"))   # 当たらない
    with pytest.raises(AssertionError):
        fe.make_fp16_copy(FAKE_06 + "        opt.step()\r\n")                              # 2 回当たる


@pytest.mark.skipif(not TC06_LOCAL.exists(), reason="手元の TC 06 が無い（CI）")
def test_real_tc06_diff():
    diff, info = m.tc06_diff(TC06_LOCAL)
    assert info["tc06_sha256"] == m.TC06_SHA256 and info["n_lines"] == 107
    assert [c["line_no"] for c in info["changed"]] == [33, 62, 76, 77, 78, 89, 103]
    body = [l for l in diff.splitlines() if not l.startswith(("---", "+++", "@@"))]
    assert len([l for l in body if l.startswith("-")]) == 7 and len([l for l in body if l.startswith("+")]) == 7


def _run_cell(tmp_path, v, env_extra):
    torch = pytest.importorskip("torch")  # noqa: F841
    inp = tmp_path / "input"; work = tmp_path / "working"; r = tmp_path / "R"
    tc = inp / "tc"; (tc / "scripts").mkdir(parents=True); (tc / "casmi").mkdir()
    (tc / "scripts" / "06_train_fpnet.py").write_bytes(FAKE_06.encode())
    (inp / "spec").mkdir(); (inp / "pool").mkdir()
    for n in ap.SPEC_FILES:
        (inp / "spec" / n).write_bytes(b"")
    for n in ap.POOL_FILES:
        (inp / "pool" / n).write_bytes(b"")
    src = _src(v)
    src = src.replace("/kaggle/working", str(work)).replace("Path('/kaggle/input')", f"Path({str(inp)!r})")
    src = src.replace("Path('/tmp/R')", f"Path({str(r)!r})").replace("pip install -q rdkit==2026.03.3", "pip --version")
    cell = tmp_path / "cell.py"; cell.write_text(src)
    env = dict(os.environ, **env_extra)
    p = subprocess.run([sys.executable, str(cell)], capture_output=True, text=True, timeout=600, env=env)
    name = m.VARIANTS[v]["report"]
    rep = json.loads((work / "out" / name).read_text())
    assert (r / "scripts" / "06_train_fpnet.py").read_bytes() == FAKE_06.encode()   # TC のファイルは書き換えない
    return p, rep, work


def test_speed_runner_end_to_end_fake_scaler(tmp_path):
    p, rep, work = _run_cell(tmp_path, "speed", {"FAKE_SCALER": "1"})
    assert rep["status"] == "ok", (rep.get("error"), rep.get("tail"), p.stderr[-2000:])
    assert rep["precision"] == "fp16+GradScaler" and rep["cmd"][1] == "scripts/fpnet06_fp16.py"
    assert rep["cmd"][2:4] == ["--steps", "500"]
    assert [c["step"] for c in rep["curve"]] == [0, 200, 400] and rep["it_per_s"] == 2.0
    assert [d["step"] for d in rep["fp16"]] == [0, 200, 400]
    assert rep["fp16_final"]["skipped"] == 2 and rep["skipped_scaler"] == 2 and rep["nonfinite_skips"] == 1
    assert rep["skipped_total"] == 3 and rep["scale_min"] == 16384.0 and rep["scale_last"] == 16384.0
    assert rep["fp16"][0]["scale_min"] == 65536.0 and rep["losses_finite"] is True
    assert rep["fp16_edits_sha256"] == FP16_EDITS_SHA256 and rep["tc_06_matches_local"] is False
    assert len(rep["fp16_copy_diff"]["changed"]) == 7
    assert (work / "out" / "fpnet06_fp16_speed.log").exists() and "FPNET06_FP16_SPEED" in p.stdout
    assert "SPEED_STEP" in p.stdout and "FP16_LINE" in p.stdout


def test_aprime_runner_end_to_end_real_scaler_on_cpu(tmp_path):
    # CUDA の無い環境では GradScaler('cuda') と autocast('cuda') は警告して無効になる（scale 1.0、飛ばす数 0）。
    # 本物の GradScaler の API で写しの行が動くことと、40,000 step の引数の配線を見る
    p, rep, work = _run_cell(tmp_path, "aprime", {"FAKE_SCALER": ""})
    assert rep["status"] == "ok", (rep.get("error"), rep.get("tail"), p.stderr[-2000:])
    assert rep["cmd"][2:4] == ["--steps", "40000"] and len(rep["curve"]) == 200
    assert rep["skipped_total"] == 0 and rep["scale_last"] == 1.0 and rep["losses_finite"] is True
    assert rep["weights"]["fpnet_aprime.pt"]["sha256"] == hashlib.sha256(b"best").hexdigest()
    assert (work / "out" / "aprime_report.json").exists() and (work / "out" / "fpnet06_aprime.log").exists()
    assert "FPNET06_APRIME" in p.stdout and "APRIME_STEP" in p.stdout
