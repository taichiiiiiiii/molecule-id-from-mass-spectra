#!/usr/bin/env python3
"""A′ の fp16 版: TC 06 を fp16 autocast ＋ GradScaler で回すカーネル 2 本を作る（Issue #317 版 1a、11/29 14:5x の決定）。

    python scripts/train/make_fpnet06_fp16_kernel.py                      # 2 本の kernels/ を書く
    python scripts/train/make_fpnet06_fp16_kernel.py --check              # 書かずに、commit 済みの notebook と一致するか見る
    python scripts/train/make_fpnet06_fp16_kernel.py --check --tc-06 <TC の scripts/06_train_fpnet.py>
                                                                          # 06 の fp16 の写しと 06 の差分を出す

出力:
  - kernels/casmi26-fpnet06-fp16-speed/   速さの測定（slug taichiiiii/casmi26-fpnet06-fp16-speed、--steps 500、
                                          report out/speed_report.json、log out/fpnet06_fp16_speed.log）
  - kernels/casmi26-fpnet06-aprime-fp16/  A′-fp16（slug taichiiiii/casmi26-fpnet06-aprime-fp16、--steps 40000、
                                          最良の EMA を out/fpnet_aprime.pt。report・log の名前は A′ と同じ）

土台: A′ の生成器 `scripts/train/make_fpnet06_aprime_kernel.py`（PR #336 の commit 66595f0 から写したもの）を import して、
その RUNNER・引数・入力を使う（写さない）。A′ との違い:
  1. TC のファイルは書き換えない。RUNNER が実行時に TC 06 の写し `scripts/fpnet06_fp16.py` を作り（06 と同じ scripts/ に
     置くので 06 の `..`/src の sys.path がそのまま効く）、06 の代わりにそれを起動する。写しの編集は共有のモジュール
     `scripts/train/fpnet06_fp16_edits.py`（本文をそのまま notebook に埋め、カーネルで exec する。sha256 を report に書く）
  2. report に: fp16 の行（200 step ごとの scale・scale の最小・飛ばした数）、最後の scale と最小、GradScaler が飛ばした
     step の数、06 の「non-finite loss, skip」の数、その合計、各記録の行の loss が有限か、GPU の名前、写しの差分
  3. status=ok には `FP16 final` の行が出たことも要る
  4. 速さの測定だけ: --steps 500、--out out/fpnet06_fp16_speed.pt、report・log の名前、子プロセスの打ち切り 2 h
     （GPU の quota を守るため。bf16 で 500 step は 1,499 s だった）
ほかの学習の引数（bs・lr・d・layers・heads・K・warm・seed・val_every・EMA・wd・merge_p・holdout）は A′ と同じ（06 の既定）。
`casmi/traindata.py` の window_mrr（VAL）の bf16 autocast は変えない（計画どおり。VAL の時間は関門の v に入る）。
"""
import argparse
import difflib
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import make_fpnet06_aprime_kernel as ap  # noqa: E402

EDITS_PATH = ROOT / "scripts" / "train" / "fpnet06_fp16_edits.py"
FP16_EDITS_SRC = EDITS_PATH.read_bytes().decode("utf-8")
COPY_NAME = "fpnet06_fp16.py"
# 手元の TC 06（casmi26-training-code の scripts/06_train_fpnet.py）の sha256。カーネルは一致するかを report に書くだけ
# （止めるのは編集の当たる回数の assert）
TC06_SHA256 = "20ae6ca4f78d4a003a33258995b972c40eed5c7964a8c15186bea33229e73057"

VARIANTS = {
    "speed": dict(kdir=ROOT / "kernels" / "casmi26-fpnet06-fp16-speed", slug="taichiiiii/casmi26-fpnet06-fp16-speed",
                  title="casmi26 fpnet06 fp16 speed", steps=500, out_pt="/kaggle/working/out/fpnet06_fp16_speed.pt",
                  timeout_s=2 * 3600, report="speed_report.json", log="fpnet06_fp16_speed.log"),
    "aprime": dict(kdir=ROOT / "kernels" / "casmi26-fpnet06-aprime-fp16", slug="taichiiiii/casmi26-fpnet06-aprime-fp16",
                   title="casmi26 fpnet06 aprime fp16", steps=ap.STEPS, out_pt=ap.OUT_PT,
                   timeout_s=ap.TIMEOUT_S, report="aprime_report.json", log="fpnet06_aprime.log"),
}


def train_args(v):
    """A′ の TRAIN_ARGS の --steps と --out だけを置き換える（速さの測定）。A′-fp16 は A′ と同じ。"""
    c = VARIANTS[v]
    rep = {"--steps": str(c["steps"]), "--out": c["out_pt"]}
    out = list(ap.TRAIN_ARGS)
    for i in range(0, len(out), 2):
        out[i + 1] = rep.get(out[i], out[i + 1])
    return out


_FP16_RE = "FP16_RE = re.compile(r'^FP16 (?:step (\\d+)|final) scale (\\S+) scale_min (\\S+) skipped (\\d+)')\n"
_PREP = (
    "    shutil.copytree(TC / 'casmi', R / 'src/casmi'); shutil.copytree(TC / 'scripts', R / 'scripts')\n"
    "    _ns = {}; exec(FP16_EDITS_SRC, _ns)\n"
    "    REP['fp16_edits_sha256'] = hashlib.sha256(FP16_EDITS_SRC.encode('utf-8')).hexdigest()\n"
    "    REP['tc_06_matches_local'] = REP['tc_06_sha256'] == TC06_SHA256\n"
    "    new06, REP['fp16_copy_diff'] = _ns['make_fp16_copy']((R / 'scripts/06_train_fpnet.py').read_bytes().decode('utf-8'))\n"
    "    (R / 'scripts' / COPY_NAME).write_bytes(new06.encode('utf-8'))\n"
    "    REP['fp16_copy_sha256'] = sha256_file(R / 'scripts' / COPY_NAME)\n")
_FP16_BRANCH = (
    "            elif line.startswith('FP16 '):\n"
    "                f = FP16_RE.match(line)\n"
    "                d = dict(step=int(f.group(1)) if (f and f.group(1)) else None, scale=float(f.group(2)) if f else None,\n"
    "                         scale_min=float(f.group(3)) if f else None, skipped=int(f.group(4)) if f else None,\n"
    "                         t_wall=tw, raw=line.rstrip()[:300])\n"
    "                if line.startswith('FP16 final'):\n"
    "                    REP['fp16_final'] = d\n"
    "                else:\n"
    "                    REP['fp16'].append(d)\n"
    "                print('FP16_LINE', json.dumps(d), flush=True)\n"
    "            elif line.startswith('non-finite loss'):\n"
    "                REP['nonfinite_skips'] += 1\n"
    "                if len(REP['other_lines']) < 200:\n"
    "                    REP['other_lines'].append(dict(t_wall=tw, line=line.rstrip()[:500]))\n"
    "            elif len(REP['other_lines']) < 200:\n")
_SUMMARY = (
    "    fin = REP['fp16_final'] or {}\n"
    "    REP['scale_last'] = fin.get('scale'); REP['scale_min'] = fin.get('scale_min'); REP['skipped_scaler'] = fin.get('skipped')\n"
    "    REP['skipped_total'] = None if fin.get('skipped') is None else fin['skipped'] + REP['nonfinite_skips']\n"
    "    REP['losses_finite'] = bool(REP['curve']) and all(c[k] == c[k] and abs(c[k]) != float('inf')\n"
    "                                                      for c in REP['curve'] for k in ('bce', 'ctr', 'top1', 'el'))\n"
    "    best = [x for x in REP['val'] if x['best']]\n")

COMMON_EDITS = [
    ("REP = dict(issue=317, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started')",
     "REP = dict(issue=317, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started', precision='fp16+GradScaler')", 1),
    ("VAL_RE = re.compile(", _FP16_RE + "VAL_RE = re.compile(", 1),
    ("    inp = Path('/kaggle/input')\n",
     "    REP['device_name'] = sh(f'{shlex.quote(sys.executable)} -c \"import torch;print(torch.cuda.get_device_name(0))\"')\n"
     "    inp = Path('/kaggle/input')\n", 1),
    ("    shutil.copytree(TC / 'casmi', R / 'src/casmi'); shutil.copytree(TC / 'scripts', R / 'scripts')\n", _PREP, 1),
    ("cmd = [sys.executable, 'scripts/06_train_fpnet.py'] + TRAIN_ARGS",
     "cmd = [sys.executable, 'scripts/' + COPY_NAME] + TRAIN_ARGS", 1),
    ("REP.update(curve=[], val=[], other_lines=[])",
     "REP.update(curve=[], val=[], other_lines=[], fp16=[], fp16_final=None, nonfinite_skips=0)", 1),
    ("            elif len(REP['other_lines']) < 200:\n", _FP16_BRANCH, 1),
    ("    best = [x for x in REP['val'] if x['best']]\n", _SUMMARY, 1),
    ("REP['status'] = 'ok' if rc == 0 and not killed.is_set() and REP['weights'].get(Path(OUT_PT).name) else 'error'",
     "REP['status'] = 'ok' if (rc == 0 and not killed.is_set() and REP['weights'].get(Path(OUT_PT).name)\n"
     "                             and REP['fp16_final'] is not None) else 'error'", 1),
    ("for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', 'weights')",
     "for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', 'weights', 'skipped_total', 'scale_min', 'scale_last',"
     " 'losses_finite')", 1),
]
SPEED_EDITS = [
    ("'aprime_report.json", "'speed_report.json", 2),
    ("'fpnet06_aprime.log'", "'fpnet06_fp16_speed.log'", 1),
    ("'APRIME_STEP'", "'SPEED_STEP'", 1),
    ("'APRIME_VAL'", "'SPEED_VAL'", 1),
    ("'FPNET06_APRIME'", "'FPNET06_FP16_SPEED'", 1),
]


def derive_runner(base, v):
    out = base
    for old, new, n in COMMON_EDITS + (SPEED_EDITS if v == "speed" else []):
        c = out.count(old)
        assert c == n, (old, c, n)
        out = out.replace(old, new)
    return out


RUNNERS = {v: derive_runner(ap.RUNNER, v) for v in VARIANTS}


def build(v):
    c = VARIANTS[v]
    args = train_args(v)
    consts = "\n".join([f"SLUG = {c['slug']!r}", f"STEPS = {c['steps']!r}", f"OUT_PT = {c['out_pt']!r}",
                        f"TRAIN_ARGS = {args!r}", f"TIMEOUT_S = {c['timeout_s']!r}",
                        f"SPEC_FILES = {ap.SPEC_FILES!r}", f"POOL_FILES = {ap.POOL_FILES!r}",
                        f"COPY_NAME = {COPY_NAME!r}", f"TC06_SHA256 = {TC06_SHA256!r}",
                        f"FP16_EDITS_SRC = {FP16_EDITS_SRC!r}"])
    what = ("速さの測定（500 step）" if v == "speed" else
            f"A′-fp16（{c['steps']} step、np の検証で最良の EMA 重みを `{c['out_pt']}` に残す）")
    md = (f"# casmi26 FPNet 06 fp16 — {what}（Issue #317 版 1a）\n\nTC `scripts/06_train_fpnet.py` を作者の既定のまま、"
          "精度の型だけ bf16 autocast → **fp16 autocast ＋ GradScaler** に替えて学習する（T4 で回すための環境の変更、"
          "#317 11/29 14:5x の決定）。06 の写しは実行時に作る（`scripts/train/fpnet06_fp16_edits.py`）。"
          f"生成: `scripts/train/make_fpnet06_fp16_kernel.py`。結果は `/kaggle/working/out/{c['report']}`。")
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md},
                    code(consts + "\n" + RUNNERS[v].lstrip("\n"))],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    _, ameta = ap.build()
    meta = dict(ameta, id=c["slug"], title=c["title"])
    return nb, meta


def render(v):
    """書き出すバイト列（notebook, kernel-metadata）を返す。埋め込みのコードと編集のモジュールを compile() する。"""
    nb, meta = build(v)
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile(c["source"], "<cell>", "exec")
    compile(FP16_EDITS_SRC, "fpnet06_fp16_edits.py", "exec")
    return (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode(), (json.dumps(meta, indent=2) + "\n").encode()


push_size = ap.push_size


def check_hparams():
    """学習の引数が A′ と同じ（速さの測定は --steps と --out だけが違う）ことを assert する。"""
    a = dict(zip(ap.TRAIN_ARGS[0::2], ap.TRAIN_ARGS[1::2]))
    assert train_args("aprime") == ap.TRAIN_ARGS
    s = dict(zip(train_args("speed")[0::2], train_args("speed")[1::2]))
    assert set(s) == set(a) and {k for k in a if a[k] != s[k]} == {"--steps", "--out"}, (a, s)
    assert s["--steps"] == "500" and s["--out"] == VARIANTS["speed"]["out_pt"]
    assert VARIANTS["aprime"]["out_pt"] == ap.OUT_PT and VARIANTS["aprime"]["steps"] == ap.STEPS == 40000


def tc06_diff(tc06_path):
    """TC 06 の本文から fp16 の写しを作り、unified diff の文字列と差分の情報を返す。"""
    ns = {}
    exec(FP16_EDITS_SRC, ns)
    text = Path(tc06_path).read_bytes().decode("utf-8")
    new, info = ns["make_fp16_copy"](text)
    diff = "".join(difflib.unified_diff(text.splitlines(keepends=True), new.splitlines(keepends=True),
                                        "TC/scripts/06_train_fpnet.py", COPY_NAME, n=0))
    return diff.replace("\r", ""), dict(info, tc06_sha256=hashlib.sha256(text.encode()).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--tc-06", default=None, help="TC の scripts/06_train_fpnet.py（差分を出す）")
    a = p.parse_args()
    check_hparams()
    if a.tc_06:
        diff, info = tc06_diff(a.tc_06)
        print(diff, file=sys.stderr)
        print(json.dumps({k: info[k] for k in ("n_lines", "tc06_sha256")}, ensure_ascii=False), file=sys.stderr)
    ok = True
    for v, c in VARIANTS.items():
        nb_b, meta_b = render(v)
        assert push_size(nb_b) < 1_000_000, push_size(nb_b)
        if a.check:
            same = (c["kdir"] / "notebook.ipynb").read_bytes() == nb_b and \
                (c["kdir"] / "kernel-metadata.json").read_bytes() == meta_b
            print(v, "match" if same else "DIFFERS", "push_size", push_size(nb_b), file=sys.stderr)
            ok &= same
        else:
            c["kdir"].mkdir(parents=True, exist_ok=True)
            (c["kdir"] / "notebook.ipynb").write_bytes(nb_b)
            (c["kdir"] / "kernel-metadata.json").write_bytes(meta_b)
            print("wrote", c["kdir"], "push_size", push_size(nb_b), file=sys.stderr)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
