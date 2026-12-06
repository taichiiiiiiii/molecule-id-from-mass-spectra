#!/usr/bin/env python3
"""FPNet 版 2 の fp16 版: 版 1（A′-fp16）に、事前登録の 2 点（NP の組の抽出 ＋ focal γ=2）だけを足したカーネル 2 本を作る
（Issue #315。精度の型の変更は #317 11/29 14:5x の決定と同じ、T4 で回すための環境の変更）。

    python scripts/train/make_fpnet06_v2_fp16_kernel.py                  # 2 本の kernels/ を書く
    python scripts/train/make_fpnet06_v2_fp16_kernel.py --check          # 書かずに、commit 済みの notebook と一致するか見る
    python scripts/train/make_fpnet06_v2_fp16_kernel.py --check --tc-06 <TC の scripts/06_train_fpnet.py>
                                                                         # 版 1 の 06 の写しと版 2 の 06 の写しの差分を出す

出力:
  - kernels/casmi26-fpnet06-v2-fp16-speed/  速さの測定（slug taichiiiii/casmi26-fpnet06-v2-fp16-speed、--steps 500、
                                            report out/v2_speed_report.json、log out/fpnet06_v2_fp16_speed.log、打ち切り 2 h）
  - kernels/casmi26-fpnet06-v2-fp16/        版 2 の学習（slug taichiiiii/casmi26-fpnet06-v2-fp16、--steps 40000、
                                            最良の EMA を out/fpnet_v2.pt。report・log の名前は bf16 の版 2 と同じ）

作り方（3 段。各段の編集は (old, new, count) で、当たる回数を assert する）:
  1. 版 1 = A′ の RUNNER（`make_fpnet06_aprime_kernel`、#336 の 66595f0）に、A′-fp16（PR #343 の
     `make_fpnet06_fp16_kernel.COMMON_EDITS`）と同じ精度の編集 `FP16_RUNNER_EDITS` を当てたもの。06 の写しの編集は
     共有のモジュール `scripts/train/fpnet06_fp16_edits.py`（PR #343 と同じバイト列。テストで sha256 を同じ値に固定）。
     PR #343 の生成器はこのブランチに無い（PR を積み重ねない）ので、`FP16_RUNNER_EDITS` は #343 の `COMMON_EDITS` を
     そのまま写し、repr の sha256 と、出来た版 1 の RUNNER の sha256 を #343 で計算した値に固定する（テスト）。
     つまり版 1 の RUNNER は push 済みの A′-fp16（taichiiiii/casmi26-fpnet06-aprime-fp16 v1）の RUNNER とバイト一致。
  2. 版 2 = 版 1 の RUNNER に、bf16 の版 2（`make_fpnet06_v2_kernel.EDITS`）と同じ中身の編集 `V2_ON_FP16_EDITS` を当てる。
     違いは錨（anchor）だけ: 版 1 で既に書き換わった行（cmd・REP.update・status・最後の print・PREP）に当てるため。
     - 06 の写し: TC 06 → fp16 の写し `scripts/fpnet06_fp16.py`（版 1 と同じ）→ その BCE の 1 行を focal にした
       `scripts/fpnet06_fp16_focal.py`（`make_focal_copy` は bf16 の版 2 と同じ文字列）
     - ラッパー: bf16 の版 2 の WRAPPER の `COPY_NAME` の 1 行だけを `fpnet06_fp16_focal.py` に替えたもの
  3. 速さの測定だけ: --steps 500、--out、report・log・印の名前、子プロセスの打ち切り 2 h（#343 の速さの測定と同じ形）
ハイパラの引数（bs・lr・d・layers・heads・K・warm・seed・val_every・EMA・wd・merge_p・holdout）は A′ と同じ（06 の既定）。
版 2 の速さは版 2 の測定（このカーネル）でだけ見込む（版 1 の 1.504 it/s を当てない。NP の抽出は CPU の仕事が増える）。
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
import make_fpnet06_v2_kernel as v2  # noqa: E402

EDITS_PATH = ROOT / "scripts" / "train" / "fpnet06_fp16_edits.py"
FP16_EDITS_SRC = EDITS_PATH.read_bytes().decode("utf-8")
FP16_COPY_NAME = "fpnet06_fp16.py"           # 版 1 の 06 の写し（#343 の COPY_NAME と同じ）
FOCAL_NAME = "fpnet06_fp16_focal.py"         # 版 2 の 06 の写し（fp16 の写しの BCE の 1 行を focal に）
WRAPPER_NAME = v2.WRAPPER_NAME
TC06_SHA256 = "20ae6ca4f78d4a003a33258995b972c40eed5c7964a8c15186bea33229e73057"   # #343 と同じ

# ---- 段 1: 版 1 の RUNNER（PR #343 の make_fpnet06_fp16_kernel.COMMON_EDITS をそのまま写したもの） ----------------
_FP16_RE = "FP16_RE = re.compile(r'^FP16 (?:step (\\d+)|final) scale (\\S+) scale_min (\\S+) skipped (\\d+)')\n"
_FP16_PREP = (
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
_FP16_SUMMARY = (
    "    fin = REP['fp16_final'] or {}\n"
    "    REP['scale_last'] = fin.get('scale'); REP['scale_min'] = fin.get('scale_min'); REP['skipped_scaler'] = fin.get('skipped')\n"
    "    REP['skipped_total'] = None if fin.get('skipped') is None else fin['skipped'] + REP['nonfinite_skips']\n"
    "    REP['losses_finite'] = bool(REP['curve']) and all(c[k] == c[k] and abs(c[k]) != float('inf')\n"
    "                                                      for c in REP['curve'] for k in ('bce', 'ctr', 'top1', 'el'))\n"
    "    best = [x for x in REP['val'] if x['best']]\n")

FP16_RUNNER_EDITS = [
    ("REP = dict(issue=317, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started')",
     "REP = dict(issue=317, slug=SLUG, steps=STEPS, train_args=TRAIN_ARGS, status='started', precision='fp16+GradScaler')", 1),
    ("VAL_RE = re.compile(", _FP16_RE + "VAL_RE = re.compile(", 1),
    ("    inp = Path('/kaggle/input')\n",
     "    REP['device_name'] = sh(f'{shlex.quote(sys.executable)} -c \"import torch;print(torch.cuda.get_device_name(0))\"')\n"
     "    inp = Path('/kaggle/input')\n", 1),
    ("    shutil.copytree(TC / 'casmi', R / 'src/casmi'); shutil.copytree(TC / 'scripts', R / 'scripts')\n", _FP16_PREP, 1),
    ("cmd = [sys.executable, 'scripts/06_train_fpnet.py'] + TRAIN_ARGS",
     "cmd = [sys.executable, 'scripts/' + COPY_NAME] + TRAIN_ARGS", 1),
    ("REP.update(curve=[], val=[], other_lines=[])",
     "REP.update(curve=[], val=[], other_lines=[], fp16=[], fp16_final=None, nonfinite_skips=0)", 1),
    ("            elif len(REP['other_lines']) < 200:\n", _FP16_BRANCH, 1),
    ("    best = [x for x in REP['val'] if x['best']]\n", _FP16_SUMMARY, 1),
    ("REP['status'] = 'ok' if rc == 0 and not killed.is_set() and REP['weights'].get(Path(OUT_PT).name) else 'error'",
     "REP['status'] = 'ok' if (rc == 0 and not killed.is_set() and REP['weights'].get(Path(OUT_PT).name)\n"
     "                             and REP['fp16_final'] is not None) else 'error'", 1),
    ("for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', 'weights')",
     "for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', 'weights', 'skipped_total', 'scale_min', 'scale_last',"
     " 'losses_finite')", 1),
]

# ---- 段 2: 版 1 の RUNNER の上に、bf16 の版 2 と同じ中身の編集 -----------------------------------------------------
_V2_PREP = (
    "    REP['fp16_copy_sha256'] = sha256_file(R / 'scripts' / COPY_NAME)\n"
    "    new06f, REP['copy_diff'] = make_focal_copy((R / 'scripts' / COPY_NAME).read_bytes().decode('utf-8'), GAMMA)\n"
    "    (R / 'scripts' / FOCAL_NAME).write_bytes(new06f.encode('utf-8'))\n"
    "    (R / 'scripts' / WRAPPER_NAME).write_bytes(WRAPPER.encode('utf-8'))\n"
    "    REP['copy_sha256'] = sha256_file(R / 'scripts' / FOCAL_NAME)\n"
    "    REP['wrapper_sha256'] = sha256_file(R / 'scripts' / WRAPPER_NAME)\n"
    "    REP['tc_traindata_sha256'] = sha256_file(TC / 'casmi/traindata.py')\n")
_V2_STATUS_TAIL = ("                             and (REP['np_groups'] or {}).get('n_np_groups') == NP_GROUPS_EXPECTED\n"
                   "                             and len(REP['np_frac_first']) == N_FRAC_BATCHES and REP['patched']) else 'error'")
_v2e = {e[0]: e for e in v2.EDITS}
V2_ON_FP16_EDITS = [
    _v2e["REP = dict(issue=317, slug=SLUG,"],
    _v2e["'aprime_report.json"],
    _v2e["'fpnet06_aprime.log'"],
    _v2e["'APRIME_STEP'"],
    _v2e["'APRIME_VAL'"],
    _v2e["'FPNET06_APRIME'"],
    ("    REP['fp16_copy_sha256'] = sha256_file(R / 'scripts' / COPY_NAME)\n", _V2_PREP, 1),
    ("cmd = [sys.executable, 'scripts/' + COPY_NAME] + TRAIN_ARGS",
     "cmd = [sys.executable, 'scripts/' + WRAPPER_NAME] + TRAIN_ARGS", 1),
    ("REP.update(curve=[], val=[], other_lines=[], fp16=[], fp16_final=None, nonfinite_skips=0)",
     "REP.update(curve=[], val=[], other_lines=[], fp16=[], fp16_final=None, nonfinite_skips=0, np_groups=None, "
     "np_frac_first=[], patched=None)", 1),
    _v2e["            elif len(REP['other_lines']) < 200:\n"],
    _v2e["    best = [x for x in REP['val'] if x['best']]\n"],
    ("                             and REP['fp16_final'] is not None) else 'error'",
     "                             and REP['fp16_final'] is not None\n" + _V2_STATUS_TAIL, 1),
    (" 'losses_finite')", " 'losses_finite', 'np_groups', 'np_frac_first_mean')", 1),
]
# ---- 段 3: 速さの測定の名前 ---------------------------------------------------------------------------------------
SPEED_EDITS = [
    ("'v2_report.json", "'v2_speed_report.json", 2),
    ("'fpnet06_v2.log'", "'fpnet06_v2_fp16_speed.log'", 1),
    ("'V2_STEP'", "'V2SPEED_STEP'", 1),
    ("'V2_VAL'", "'V2SPEED_VAL'", 1),
    ("'FPNET06_V2'", "'FPNET06_V2_FP16_SPEED'", 1),
]

# ラッパー: bf16 の版 2 の WRAPPER の COPY_NAME の 1 行だけを替える
_W_OLD = f"COPY_NAME = {v2.COPY_NAME!r}\n"
_W_NEW = f"COPY_NAME = {FOCAL_NAME!r}\n"
assert v2.WRAPPER.count(_W_OLD) == 1, v2.WRAPPER.count(_W_OLD)
WRAPPER = v2.WRAPPER.replace(_W_OLD, _W_NEW)

VARIANTS = {
    "speed": dict(kdir=ROOT / "kernels" / "casmi26-fpnet06-v2-fp16-speed", slug="taichiiiii/casmi26-fpnet06-v2-fp16-speed",
                  title="casmi26 fpnet06 v2 fp16 speed", steps=500, out_pt="/kaggle/working/out/fpnet06_v2_fp16_speed.pt",
                  timeout_s=2 * 3600, report="v2_speed_report.json", log="fpnet06_v2_fp16_speed.log"),
    "full": dict(kdir=ROOT / "kernels" / "casmi26-fpnet06-v2-fp16", slug="taichiiiii/casmi26-fpnet06-v2-fp16",
                 title="casmi26 fpnet06 v2 fp16", steps=v2.STEPS, out_pt=v2.OUT_PT,
                 timeout_s=v2.TIMEOUT_S, report="v2_report.json", log="fpnet06_v2.log"),
}


def apply_edits(base, edits):
    out = base
    for old, new, n in edits:
        c = out.count(old)
        assert c == n, (old, c, n)
        out = out.replace(old, new)
    return out


V1_RUNNER = apply_edits(ap.RUNNER, FP16_RUNNER_EDITS)            # = PR #343 の RUNNERS['aprime']（テストで sha256 を固定）
V2_RUNNER = apply_edits(V1_RUNNER, V2_ON_FP16_EDITS)
RUNNERS = {"full": V2_RUNNER, "speed": apply_edits(V2_RUNNER, SPEED_EDITS)}


def train_args(v):
    """版 2 の TRAIN_ARGS（A′ と --out だけが違う）の --steps と --out を置き換える（速さの測定）。full は版 2 と同じ。"""
    c = VARIANTS[v]
    rep = {"--steps": str(c["steps"]), "--out": c["out_pt"]}
    out = list(v2.TRAIN_ARGS)
    for i in range(0, len(out), 2):
        out[i + 1] = rep.get(out[i], out[i + 1])
    return out


def build(v):
    c = VARIANTS[v]
    consts = "\n".join([f"SLUG = {c['slug']!r}", f"STEPS = {c['steps']!r}", f"OUT_PT = {c['out_pt']!r}",
                        f"TRAIN_ARGS = {train_args(v)!r}", f"TIMEOUT_S = {c['timeout_s']!r}",
                        f"SPEC_FILES = {ap.SPEC_FILES!r}", f"POOL_FILES = {ap.POOL_FILES!r}",
                        f"COPY_NAME = {FP16_COPY_NAME!r}", f"TC06_SHA256 = {TC06_SHA256!r}",
                        f"FP16_EDITS_SRC = {FP16_EDITS_SRC!r}",
                        f"GAMMA = {v2.GAMMA!r}", f"NP_GROUPS_EXPECTED = {v2.NP_GROUPS_EXPECTED!r}",
                        f"N_FRAC_BATCHES = {v2.N_FRAC_BATCHES!r}", f"FOCAL_NAME = {FOCAL_NAME!r}",
                        f"WRAPPER_NAME = {WRAPPER_NAME!r}", f"WRAPPER = {WRAPPER!r}"])
    what = ("速さの測定（500 step）" if v == "speed" else
            f"学習（{c['steps']} step、np の検証で最良の EMA 重みを `{c['out_pt']}` に残す）")
    md = (f"# casmi26 FPNet 06 版 2 fp16 — {what}（Issue #315）\n\n版 1（A′-fp16: TC `scripts/06_train_fpnet.py` の既定のまま、"
          "精度の型だけ fp16 autocast ＋ GradScaler。#317）に、事前登録の 2 点だけを足す: (1) バッチの B//2 本を NP の"
          "（構造, 極性）の組（pool_meta src ∈ {2,3}、35,779 組）から取る `DataNP.sample_ids` (2) fp16 の写しの BCE の 1 行を"
          f" focal（γ = {v2.GAMMA}、α なし）に替える。生成: `scripts/train/make_fpnet06_v2_fp16_kernel.py`。"
          f"結果は `/kaggle/working/out/{c['report']}`。")
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    src = consts + "\n" + v2.V2_FUNCS.lstrip("\n") + RUNNERS[v].lstrip("\n")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}, code(src)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    _, ameta = ap.build()
    meta = dict(ameta, id=c["slug"], title=c["title"])
    return nb, meta


def render(v):
    """書き出すバイト列（notebook, kernel-metadata）を返す。埋め込みのコード・編集のモジュール・ラッパーを compile() する。"""
    nb, meta = build(v)
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile(c["source"], "<cell>", "exec")
    compile(FP16_EDITS_SRC, "fpnet06_fp16_edits.py", "exec")
    compile(WRAPPER, WRAPPER_NAME, "exec")
    return (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode(), (json.dumps(meta, indent=2) + "\n").encode()


push_size = ap.push_size


def check_hparams():
    """学習の引数が A′ と同じ（full は --out だけ、速さの測定は --steps と --out だけが違う）ことを assert する。"""
    a = dict(zip(ap.TRAIN_ARGS[0::2], ap.TRAIN_ARGS[1::2]))
    assert train_args("full") == v2.TRAIN_ARGS
    for v, diff in (("full", {"--out"}), ("speed", {"--steps", "--out"})):
        t = train_args(v)
        s = dict(zip(t[0::2], t[1::2]))
        assert len(t) == len(ap.TRAIN_ARGS) and set(s) == set(a) and {k for k in a if a[k] != s[k]} == diff, (v, a, s)
        assert s["--out"] == VARIANTS[v]["out_pt"] and s["--steps"] == str(VARIANTS[v]["steps"])
    assert VARIANTS["full"]["steps"] == ap.STEPS == 40000 and VARIANTS["full"]["timeout_s"] == ap.TIMEOUT_S


def copies_of_06(text):
    """TC 06 の本文 → (版 1 の写し, 版 2 の写し, 版 1→版 2 の差分の情報)。#315 の 2 点のうち 06 に入るのは focal の 1 行だけ。"""
    ns = {}
    exec(FP16_EDITS_SRC, ns)
    exec(v2.V2_FUNCS, ns)
    c1, _ = ns["make_fp16_copy"](text)
    c2, info = ns["make_focal_copy"](c1, v2.GAMMA)
    return c1, c2, info


def tc06_diff(tc06_path):
    text = Path(tc06_path).read_bytes().decode("utf-8")
    c1, c2, info = copies_of_06(text)
    diff = "".join(difflib.unified_diff(c1.splitlines(keepends=True), c2.splitlines(keepends=True),
                                        FP16_COPY_NAME, FOCAL_NAME, n=1))
    return diff.replace("\r", ""), dict(info, tc06_sha256=hashlib.sha256(text.encode()).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--tc-06", default=None, help="TC の scripts/06_train_fpnet.py（版 1 と版 2 の 06 の写しの差分を出す）")
    a = p.parse_args()
    check_hparams()
    if a.tc_06:
        diff, info = tc06_diff(a.tc_06)
        print(diff, file=sys.stderr)
        print(json.dumps(info, ensure_ascii=False), file=sys.stderr)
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
