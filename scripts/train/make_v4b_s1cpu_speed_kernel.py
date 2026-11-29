#!/usr/bin/env python3
"""#317 段 1 を Kaggle CPU で回す実行時パッチの速さと一致の測定のカーネルを作る（2026-11-30 朝 項目 5、push しない）。

    python scripts/train/make_v4b_s1cpu_speed_kernel.py

出力: kernels/casmi26-v4b-s1cpu-speed/{notebook.ipynb, kernel-metadata.json}（CPU、enable_gpu false）

構造・引数は試走 1（`taichiiiii/casmi26-v4b-sim1-trial` v1、#88。TC 既定の引数 ＋ `--shard 0 --nshard 6 --max_structs 40`、
エンジンのバンク = 公開の FPNet A `work/fpnet_a.pt`）と同じ。#339 の版 1a 本番の生成器（make_v4b_stage1_full_kernel）は
`--max_structs` を外しバンクを A′ に替えるので、その RUNNER ではなく、#339 も土台にしている試走 1 の RUNNER
（make_sim1_trial_kernel.RUNNER）と、コミット済みの試走 1 のノート（kernels/casmi26-v4b-sim1-trial、入力の sha256 の記録
を含む）から作る。#339 の生成器からは metadata の作り方（_meta、CPU なら machine_shape を付けない）と push の大きさの測り方
（source_bytes）を import して使う。

試走 1 のノートとの差（すべて文字列置換で、当たる回数を assert する。RUNNER_EDITS）:
  - 見出しの行、BUDGET（25 分 → 5.5 h）、段 1 の timeout（cap 20 分 → BUDGET まで）、REPORT の issue・mode、最後の log の名前
  - 段 1 の前に CPU 版の写し simulate_v1ctx_cpu.py を作る（s1cpu_speed.patch_cpu。139・140・142 行だけ、上流は変えない）
  - 段 1 のコマンドを simulate_v1ctx.py → simulate_v1ctx_cpu.py
定数のセルは SLUG の 1 行だけ変える。段 2 は回さない（試走 1 も回していない）。
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import make_sim1_trial_kernel as base  # noqa: E402
import make_v4b_stage1_full_kernel as s1f  # noqa: E402  (#339 の生成器)

SLUG = "taichiiiii/casmi26-v4b-s1cpu-speed"
KDIR = ROOT / "kernels" / SLUG.split("/")[1]
TRIAL1_DIR = ROOT / "kernels" / "casmi26-v4b-sim1-trial"
# コミット済みの試走 1 の定数のセル（入力の sha256 の記録）。変わったら止める
TRIAL1_CONSTS_SHA256 = "c00fe5af6f2be1a938ec65202143650c53f5976640aa09cded3bd4600345ac51"

HEADER_OLD = "# ---- Issue #88: TC 段 1 (simulate_v1ctx.py) の T4 試走。ノート全体 25 分で打ち切り ----"
HEADER_NEW = "# ---- #317 段 1 を Kaggle CPU で（実行時パッチ、fp32）。試走 1 と同じ 40 構造で速さと一致を測る。ノート全体 5.5 h で打ち切り ----"
PATCH_BLOCK = r'''    # 4b. CPU 版の段 1 の写し（#317 事前登録。上流の simulate_v1ctx.py は変えず、139・140・142 行だけ置き換えた写しを作る）
    REPORT['cuda_available'] = sh(f'{PY} -c "import torch; print(torch.cuda.is_available())"', timeout=120)[-200:]
    _cpu_src, REPORT['cpu_patch'] = patch_cpu((R / 'work/analysis/fe_v4/simulate_v1ctx.py').read_bytes())
    (R / 'work/analysis/fe_v4/simulate_v1ctx_cpu.py').write_bytes(_cpu_src)
    step('cpu_patch', cuda_available=REPORT['cuda_available'], **REPORT['cpu_patch'])

'''
RUNNER_EDITS = (
    (HEADER_OLD, HEADER_NEW, 1),
    ("BUDGET = 25 * 60\n", "BUDGET = int(5.5 * 3600)\n", 1),
    ("REPORT = dict(issue=88, slug=SLUG,", "REPORT = dict(issue=317, mode='s1cpu_speed', slug=SLUG,", 1),
    ("    tmo = stage_timeout(time.time() - T0)\n", "    tmo = stage_timeout(time.time() - T0, budget=BUDGET, cap=BUDGET)\n", 1),
    ("    # 5. 段 1\n", PATCH_BLOCK + "    # 5. 段 1\n", 1),
    ("    cmd = [sys.executable, 'work/analysis/fe_v4/simulate_v1ctx.py'] + TC_ARGS + TRIAL_ARGS\n",
     "    cmd = [sys.executable, 'work/analysis/fe_v4/simulate_v1ctx_cpu.py'] + TC_ARGS + TRIAL_ARGS\n", 1),
    ("    log('SIM1_TRIAL', REPORT['status'], el(), 's')\n", "    log('S1CPU_SPEED', REPORT['status'], el(), 's')\n", 1),
)
CONSTS_EDITS = (("SLUG = 'taichiiiii/casmi26-v4b-sim1-trial'\n", f"SLUG = {SLUG!r}\n", 1),)

MD = ("# casmi26 v4b 段 1 を Kaggle CPU で（#317、速さと一致の測定）\n\n"
      "試走 1（`taichiiiii/casmi26-v4b-sim1-trial` v1）と同じ TC `fe_v4/simulate_v1ctx.py` の引数（TC 既定 ＋ "
      "`--shard 0 --nshard 6 --max_structs 40`、エンジンのバンク = 公開の FPNet A）を、CPU のセッションで回す。"
      "上流のファイルは変えず、139・140・142 行（`device='cuda'` 3 か所と fp16 の assert）だけを置き換えた写し "
      "`simulate_v1ctx_cpu.py` を作って回す（精度は fp32）。入力の照合は試走 1 と同じ（1 つでも違えば段 1 を回さない）。"
      "rows・meta と `trial_report.json` を `/kaggle/working/out/` に書く。段 2 は回さない。ノート全体 5.5 h で打ち切り。"
      "生成: `scripts/train/make_v4b_s1cpu_speed_kernel.py`。")


def _src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def apply_edits(text, edits):
    for old, new, n in edits:
        c = text.count(old)
        assert c == n, (old[:60], c, n)
        text = text.replace(old, new)
    return text


def trial1_cells():
    nb = json.loads((TRIAL1_DIR / "notebook.ipynb").read_text())
    cells = nb["cells"]
    assert [c["cell_type"] for c in cells] == ["markdown", "code", "code", "code"]
    md, mod, consts, runner = (_src(c) for c in cells)
    assert mod == base.module_source(), "試走 1 のノートの部品のセルが sim1_trial.py と違う"
    assert runner == base.RUNNER.lstrip("\n"), "試走 1 のノートの RUNNER が make_sim1_trial_kernel.RUNNER と違う"
    assert hashlib.sha256(consts.encode()).hexdigest() == TRIAL1_CONSTS_SHA256, "試走 1 の定数のセルが変わった"
    assert f"TRIAL_ARGS = {base.TRIAL_ARGS!r}\n" in consts and f"TC_ARGS = {base.TC_ARGS!r}\n" in consts
    return mod, consts, runner


def module_source():
    src = (ROOT / "scripts" / "train" / "s1cpu_speed.py").read_bytes().decode("utf-8")
    assert "from __future__" not in src
    return src


def build():
    mod, consts, runner = trial1_cells()
    consts2 = apply_edits(consts, CONSTS_EDITS)
    runner2 = apply_edits(runner, RUNNER_EDITS)
    nb = s1f._nb(MD, [mod, module_source(), consts2, runner2])
    meta = s1f._meta(SLUG, "casmi26 v4b s1cpu speed", False, [])
    return nb, meta


def main():
    nb, meta = build()
    n = base.check(nb)
    nbytes = s1f.source_bytes(nb)
    assert nbytes < 1_000_000, nbytes
    assert meta["enable_gpu"] is False and "machine_shape" not in meta
    KDIR.mkdir(parents=True, exist_ok=True)
    (KDIR / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", KDIR, "code cells", n, "source bytes", nbytes)


if __name__ == "__main__":
    main()
