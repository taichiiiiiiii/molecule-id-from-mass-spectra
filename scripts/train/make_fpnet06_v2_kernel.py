#!/usr/bin/env python3
"""FPNet 版 2: A′ の学習カーネルに、事前登録の 2 点（NP の組の抽出 ＋ focal γ=2）だけを足したカーネルを作る（Issue #315）。

    python scripts/train/make_fpnet06_v2_kernel.py                       # kernels/casmi26-fpnet06-v2/ を書く
    python scripts/train/make_fpnet06_v2_kernel.py --check               # 書かずに、commit 済みの notebook と一致するか見る
    python scripts/train/make_fpnet06_v2_kernel.py --check --tc-06 <TC の scripts/06_train_fpnet.py>
                                                                         # 06 の写しと TC 06 の差分（1 行だけ）を出す

出力: kernels/casmi26-fpnet06-v2/{notebook.ipynb, kernel-metadata.json}

事前登録: docs/research/fpnet-v2-prereg.md の (a) と (i) の 1〜3。食い違えば事前登録が正。
土台: A′ の生成器 `scripts/train/make_fpnet06_aprime_kernel.py`（PR #336）を import して、その RUNNER・引数・入力を
そのまま使う（写さない）。A′ との違いは次だけ:
  1. slug `taichiiiii/casmi26-fpnet06-v2`、出力 `/kaggle/working/out/fpnet_v2.pt`（TRAIN_ARGS の --out だけが違う）
  2. TC のファイルは書き換えない。RUNNER が実行時に
     - TC 06 の写し `scripts/fpnet06_focal.py` を作る: `lb = F.binary_cross_entropy_with_logits(z, ypos)` の 1 行だけを
       focal（γ = 2、α なし）に置き換える。ちょうど 1 か所に当たること、差分が 1 行だけであることを assert する
     - ラッパー `scripts/fpnet06_v2.py` を書き、06 の代わりにそれを起動する（引数は A′ と同じ TRAIN_ARGS）
  3. ラッパーは TC のルート（src）を sys.path の先頭に入れて `casmi.traindata` を import し、`Data` を継承して
     `sample_ids` だけを上書きした `DataNP` を作る。`casmi.traindata.Data = DataNP` と置き換えてから 06 の写しを
     import し、直後に `assert mod.Data is DataNP` を確かめて `main()` を呼ぶ
     `DataNP.sample_ids(B)` = 元の `sample_ids(B − B//2)` ＋ NP の組から一様に（重複なしで）B//2 組を選び、各組から 1 本
     NP の組 = 学習に残る（構造, 極性）の組（TC の tr_groups）のうち、構造の正準の鍵が v2-pool `pool_meta` の
     src ∈ {2,3} の組（35,779 個。違えば学習の前に止める）
  4. report（out/v2_report.json）に NP の組の数と、最初の 10 バッチの NP の割合（約 0.596 の見込み）、06 の写しの差分、
     ラッパーの sha256 を書く。report・log・stdout の印の名前を v2 に替える（APRIME_* → V2_*）
ほかの学習の引数（bs・lr・d・layers・heads・K・warm・seed・val_every・EMA・bf16・holdout・steps）は A′ と同じ。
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

KDIR = ROOT / "kernels" / "casmi26-fpnet06-v2"
SLUG = "taichiiiii/casmi26-fpnet06-v2"
TITLE = "casmi26 fpnet06 v2"
DATASETS = ap.DATASETS
STEPS = ap.STEPS
OUT_PT = "/kaggle/working/out/fpnet_v2.pt"
HOLDOUT = ap.HOLDOUT
TRAIN_ARGS = [OUT_PT if a == ap.OUT_PT else a for a in ap.TRAIN_ARGS]
TIMEOUT_S = ap.TIMEOUT_S
SPEC_FILES = ap.SPEC_FILES
POOL_FILES = ap.POOL_FILES
GAMMA = 2
NP_SRC = (2, 3)
NP_GROUPS_EXPECTED = 35779          # docs/research/fpnet-v2-counts.json の np_pool train∩COCONUT の groups
N_FRAC_BATCHES = 10
COPY_NAME = "fpnet06_focal.py"      # TC 06 の写し（R/scripts/ に置く。06 の `..`/src の sys.path がそのまま効く）
WRAPPER_NAME = "fpnet06_v2.py"

# 06 の写しを作る関数（カーネルの中と、このスクリプト・テストの両方で使う。同じ文字列を exec する）
V2_FUNCS = r'''
OLD_LB = 'lb = F.binary_cross_entropy_with_logits(z, ypos)'
def focal_line(gamma):
    """BCE の 1 行の置き換え: mean((1 - p_t)^gamma * BCE)、p_t = y*sigmoid(z) + (1-y)*(1-sigmoid(z))、alpha なし。"""
    return ('lb = ((1 - (ypos * (_p := torch.sigmoid(z)) + (1 - ypos) * (1 - _p))) ** %r'
            ' * F.binary_cross_entropy_with_logits(z, ypos, reduction=\'none\')).mean()' % (gamma,))
def make_focal_copy(text, gamma):
    """TC 06 の本文 → (写しの本文, 差分の情報)。OLD_LB がちょうど 1 か所、変わる行がちょうど 1 行であることを assert。"""
    n = text.count(OLD_LB)
    assert n == 1, ('OLD_LB count', n)
    new = text.replace(OLD_LB, focal_line(gamma))
    a, b = text.splitlines(keepends=True), new.splitlines(keepends=True)
    assert len(a) == len(b), (len(a), len(b))
    changed = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(changed) == 1, changed
    i = changed[0]
    return new, dict(line_no=i + 1, old=a[i].rstrip('\r\n'), new=b[i].rstrip('\r\n'), n_lines=len(a))
'''

WRAPPER = r'''"""FPNet 版 2（Issue #315）のラッパー: DataNP（NP の組を B//2 本足す抽出）を差し込んで、06 の写し（focal）を起動する。"""
import os, sys, json, importlib.util
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', 'src')))   # TC のルート（casmi/ のある階層）を先頭に
import casmi.traindata as td
COPY_NAME = %(copy_name)r
NP_SRC = %(np_src)r
NP_GROUPS_EXPECTED = %(np_expected)r
N_FRAC_BATCHES = %(n_frac)r


def np_groups_of(tr_groups, gk, sid2pid, pool_src):
    """NP の組: tr_groups のうち、構造（gk // 2）の pool の行の src が NP_SRC にある組。(組の配列, 構造ごとの NP の印)。"""
    pid_np = np.isin(np.asarray(pool_src), NP_SRC)
    sid2pid = np.asarray(sid2pid)
    sid_np = (sid2pid >= 0) & pid_np[np.maximum(sid2pid, 0)]
    tr_groups = np.asarray(tr_groups)
    return tr_groups[sid_np[np.asarray(gk)[tr_groups] // 2]], sid_np


class DataNP(td.Data):
    """TC の Data と同じ。sample_ids だけを上書きする。"""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        src = pd.read_parquet('work/pool_meta.parquet', columns=['src'])['src'].values
        assert len(src) == len(self.pmass), (len(src), len(self.pmass))
        self.np_groups, self.sid_np = np_groups_of(self.tr_groups, self.gk, self.sid2pid, src)
        self.np_frac = []
        print('NPV2_GROUPS ' + json.dumps(dict(n_np_groups=int(len(self.np_groups)),
                                               n_tr_groups=int(len(self.tr_groups)))), flush=True)
        if NP_GROUPS_EXPECTED is not None:
            assert len(self.np_groups) == NP_GROUPS_EXPECTED, ('np groups', len(self.np_groups), NP_GROUPS_EXPECTED)

    def sample_ids(self, B):
        h = B // 2
        base = super().sample_ids(B - h)
        gs = self.rng.choice(self.np_groups, size=h, replace=False)
        extra = np.array([self.rng.choice(self.grp_order[self.gs[g]:self.ge[g]]) for g in gs], dtype=np.int64)
        ids = np.concatenate([base, extra])
        if len(self.np_frac) < N_FRAC_BATCHES:
            f = float(self.sid_np[self.sid[ids]].mean())
            self.np_frac.append(f)
            print('NPV2_BATCH ' + json.dumps(dict(i=len(self.np_frac) - 1, B=int(len(ids)), np_frac=f)), flush=True)
        return ids


def main():
    td.Data = DataNP
    spec = importlib.util.spec_from_file_location('fpnet06_focal', os.path.join(HERE, COPY_NAME))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.Data is DataNP, mod.Data
    print('NPV2_PATCHED ' + json.dumps(dict(data=f'{mod.Data.__module__}.{mod.Data.__qualname__}')), flush=True)
    mod.main()


if __name__ == '__main__':
    main()
''' % dict(copy_name=COPY_NAME, np_src=NP_SRC, np_expected=NP_GROUPS_EXPECTED, n_frac=N_FRAC_BATCHES)

# A′ の RUNNER への置き換え（各々ちょうど n 回当たることを assert する）
_NPV2_BRANCH = (
    "            elif line.startswith('NPV2_'):\n"
    "                tag, _, js = line.rstrip().partition(' ')\n"
    "                try:\n"
    "                    d = json.loads(js)\n"
    "                except ValueError:\n"
    "                    d = dict(raw=line.rstrip()[:500])\n"
    "                if tag == 'NPV2_GROUPS':\n"
    "                    REP['np_groups'] = d\n"
    "                elif tag == 'NPV2_BATCH':\n"
    "                    REP['np_frac_first'].append(d['np_frac'])\n"
    "                else:\n"
    "                    REP['patched'] = d\n"
    "                print(line.rstrip(), flush=True)\n"
    "            elif len(REP['other_lines']) < 200:\n")
_PREP = (
    "    shutil.copytree(TC / 'casmi', R / 'src/casmi'); shutil.copytree(TC / 'scripts', R / 'scripts')\n"
    "    new06, REP['copy_diff'] = make_focal_copy((R / 'scripts/06_train_fpnet.py').read_bytes().decode('utf-8'), GAMMA)\n"
    "    (R / 'scripts' / COPY_NAME).write_bytes(new06.encode('utf-8'))\n"
    "    (R / 'scripts' / WRAPPER_NAME).write_bytes(WRAPPER.encode('utf-8'))\n"
    "    REP['copy_sha256'] = sha256_file(R / 'scripts' / COPY_NAME)\n"
    "    REP['wrapper_sha256'] = sha256_file(R / 'scripts' / WRAPPER_NAME)\n"
    "    REP['tc_traindata_sha256'] = sha256_file(TC / 'casmi/traindata.py')\n")
EDITS = [
    ("REP = dict(issue=317, slug=SLUG,", "REP = dict(issue=315, slug=SLUG,", 1),
    ("'aprime_report.json", "'v2_report.json", 2),
    ("'fpnet06_aprime.log'", "'fpnet06_v2.log'", 1),
    ("'APRIME_STEP'", "'V2_STEP'", 1),
    ("'APRIME_VAL'", "'V2_VAL'", 1),
    ("'FPNET06_APRIME'", "'FPNET06_V2'", 1),
    ("    shutil.copytree(TC / 'casmi', R / 'src/casmi'); shutil.copytree(TC / 'scripts', R / 'scripts')\n", _PREP, 1),
    ("cmd = [sys.executable, 'scripts/06_train_fpnet.py'] + TRAIN_ARGS",
     "cmd = [sys.executable, 'scripts/' + WRAPPER_NAME] + TRAIN_ARGS", 1),
    ("REP.update(curve=[], val=[], other_lines=[])",
     "REP.update(curve=[], val=[], other_lines=[], np_groups=None, np_frac_first=[], patched=None)", 1),
    ("            elif len(REP['other_lines']) < 200:\n", _NPV2_BRANCH, 1),
    ("    best = [x for x in REP['val'] if x['best']]\n",
     "    fr = REP['np_frac_first']\n"
     "    REP['np_frac_first_mean'] = sum(fr) / len(fr) if fr else None\n"
     "    best = [x for x in REP['val'] if x['best']]\n", 1),
    ("REP['status'] = 'ok' if rc == 0 and not killed.is_set() and REP['weights'].get(Path(OUT_PT).name) else 'error'",
     "REP['status'] = 'ok' if (rc == 0 and not killed.is_set() and REP['weights'].get(Path(OUT_PT).name)\n"
     "                             and (REP['np_groups'] or {}).get('n_np_groups') == NP_GROUPS_EXPECTED\n"
     "                             and len(REP['np_frac_first']) == N_FRAC_BATCHES and REP['patched']) else 'error'", 1),
    ("for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', 'weights')",
     "for k in ('status', 'rc', 'it_per_s', 'wall_s', 'best_val', 'weights', 'np_groups', 'np_frac_first_mean')", 1),
]


def derive_runner(base):
    out = base
    for old, new, n in EDITS:
        c = out.count(old)
        assert c == n, (old, c, n)
        out = out.replace(old, new)
    return out


RUNNER = derive_runner(ap.RUNNER)


def build():
    consts = "\n".join([f"SLUG = {SLUG!r}", f"STEPS = {STEPS!r}", f"OUT_PT = {OUT_PT!r}",
                        f"TRAIN_ARGS = {TRAIN_ARGS!r}", f"TIMEOUT_S = {TIMEOUT_S!r}",
                        f"SPEC_FILES = {SPEC_FILES!r}", f"POOL_FILES = {POOL_FILES!r}",
                        f"GAMMA = {GAMMA!r}", f"NP_GROUPS_EXPECTED = {NP_GROUPS_EXPECTED!r}",
                        f"N_FRAC_BATCHES = {N_FRAC_BATCHES!r}", f"COPY_NAME = {COPY_NAME!r}",
                        f"WRAPPER_NAME = {WRAPPER_NAME!r}", f"WRAPPER = {WRAPPER!r}"])
    md = ("# casmi26 FPNet 06 版 2（Issue #315）\n\nA′（`taichiiiii/casmi26-fpnet06-aprime`、TC `scripts/06_train_fpnet.py` の既定）"
          "に事前登録の 2 点だけを足す: (1) バッチの B//2 本を NP の（構造, 極性）の組（pool_meta src ∈ {2,3}、35,779 組）から"
          f"取る `DataNP.sample_ids` (2) BCE の 1 行を focal（γ = {GAMMA}、α なし）に替えた 06 の写し。"
          f"np の検証で最良の EMA 重みを `{OUT_PT}` に残す。生成: `scripts/train/make_fpnet06_v2_kernel.py`。"
          "結果は `/kaggle/working/out/v2_report.json`。")
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
    src = consts + "\n" + V2_FUNCS.lstrip("\n") + RUNNER.lstrip("\n")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}, code(src)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    _, ameta = ap.build()
    meta = dict(ameta, id=SLUG, title=TITLE)
    return nb, meta


def render():
    """書き出すバイト列（notebook, kernel-metadata）を返す。埋め込みのコードとラッパーを compile() する。"""
    nb, meta = build()
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile(c["source"], "<cell>", "exec")
    compile(WRAPPER, WRAPPER_NAME, "exec")
    return (json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode(), (json.dumps(meta, indent=2) + "\n").encode()


push_size = ap.push_size


def check_hparams():
    """ハイパラの引数が A′ と同じ（--out だけが違う）ことを assert する。"""
    a, v = dict(zip(ap.TRAIN_ARGS[0::2], ap.TRAIN_ARGS[1::2])), dict(zip(TRAIN_ARGS[0::2], TRAIN_ARGS[1::2]))
    assert len(TRAIN_ARGS) == len(ap.TRAIN_ARGS) and set(a) == set(v), (a, v)
    assert {k for k in a if a[k] != v[k]} == {"--out"} and v["--out"] == OUT_PT, (a, v)
    assert (STEPS, HOLDOUT, TIMEOUT_S, SPEC_FILES, POOL_FILES, DATASETS) == \
        (ap.STEPS, ap.HOLDOUT, ap.TIMEOUT_S, ap.SPEC_FILES, ap.POOL_FILES, ap.DATASETS)


def tc06_diff(tc06_path):
    """TC 06 の本文から写しを作り、unified diff の文字列と差分の情報を返す。"""
    ns = {}
    exec(V2_FUNCS, ns)
    text = Path(tc06_path).read_bytes().decode("utf-8")
    new, info = ns["make_focal_copy"](text, GAMMA)
    diff = "".join(difflib.unified_diff(text.splitlines(keepends=True), new.splitlines(keepends=True),
                                        "TC/scripts/06_train_fpnet.py", COPY_NAME, n=1))
    return diff.replace("\r", ""), dict(info, tc06_sha256=hashlib.sha256(text.encode()).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--tc-06", default=None, help="TC の scripts/06_train_fpnet.py（差分を出す）")
    a = p.parse_args()
    check_hparams()
    nb_b, meta_b = render()
    assert push_size(nb_b) < 1_000_000, push_size(nb_b)
    if a.tc_06:
        diff, info = tc06_diff(a.tc_06)
        print(diff, file=sys.stderr)
        print(json.dumps(info, ensure_ascii=False), file=sys.stderr)
    if a.check:
        same = (KDIR / "notebook.ipynb").read_bytes() == nb_b and (KDIR / "kernel-metadata.json").read_bytes() == meta_b
        print("match" if same else "DIFFERS", "push_size", push_size(nb_b), file=sys.stderr)
        sys.exit(0 if same else 1)
    KDIR.mkdir(parents=True, exist_ok=True)
    (KDIR / "notebook.ipynb").write_bytes(nb_b)
    (KDIR / "kernel-metadata.json").write_bytes(meta_b)
    print("wrote", KDIR, "push_size", push_size(nb_b), file=sys.stderr)


if __name__ == "__main__":
    main()
