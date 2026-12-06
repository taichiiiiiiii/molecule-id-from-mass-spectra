#!/usr/bin/env python3
"""#317 段 1（TC `fe_v4/simulate_v1ctx.py`）をローカル（Apple MPS）で回すための実行時パッチと、上流の `work/` の配置。

上流のファイル（TC の写し）は書き換えない。配置の中に、パッチを当てた写しを別名で置く:
  (a) MPS fp32: `work/analysis/fe_v4/simulate_v1ctx_local.py` だけ（3 行）
        139 行  エンジンのバンク（A′、fpnet6.ModelBank）の device='cuda' 2 か所 → BANK_DEVICE（'mps'）
        140 行  assert bank.dtype == torch.float16 → assert bank.dtype in (torch.float16, torch.float32)
        142 行  v1engine.V1FE（model views A・B・D）の device='cuda' → VIEW_DEVICE（'cpu'）
      views を CPU にする理由: view D（fe_D.pt = DreamsFP）の入力変換 `dreams_model.fp_to_dreams_spec`（l.457–461）が
      device 上で `.double()` を使い、MPS は float64 を持たないので落ちる（torch 2.15.0 で確かめた:
      "Cannot convert a MPS Tensor to float64 dtype"）。views は段 1 の 94 列（rows）に入らず、ctx の z_s/z_m（段 2 の
      model_views 族）にだけ入る。CPU の fp32 は #354（Kaggle CPU）と同じ精度。
  (b) MPS fp16: (a) に加えて
        simulate_v1ctx_local.py 31 行  autocast_dtype の包み: device が 'mps' なら float16（cuda・cpu は元のまま）
        work/analysis/v1fe/code/casmi/fpnet6.py 257 行  self.autocast = device == 'cuda' and … → device in ('cuda', 'mps') and …
        同 267 行  torch.autocast('cuda', dtype=self.dtype) → torch.autocast(self.device, dtype=self.dtype)
      fpnet.py 204 行は変えない: 段 1 は --engine_models が ['work/fpnet_a.pt'] でないとき fpnet6.ModelBank を使い（139 行）、
      V1FE の views も fpnet6.ModelBank なので、fpnet.ModelBank の autocast は通らない。
      (b) は「T4 に精度を寄せるための環境の変更」で、計算の中身を変えない最小のパッチより広い。

使い方:
  python scripts/train/s1local_patch.py layout --root <pollers>/s1local/a --variant a \
      --tc data/s1local/tc --spec data/casmi26-spec-cache/cache --split <split.parquet> \
      --pool <v2-pool の 4 本の dir> --pool-extra data/s1local/pool --v4b data/s1local/v4b \
      --aprime <fpnet_aprime.pt> [--check-manifests <pollers>/inputs_317k0]
  python scripts/train/s1local_patch.py cmd --root <...>/a --out-tag first40      # 起動の argv と env（json）
標準ライブラリだけで書く。
"""
import argparse
import difflib
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

# TC ahmedberatozer/casmi26-training-code（lastUpdated 2026-10-19）の写しの sha256（#354 の SIM_SHA256 と同じ）
SIM_SHA256 = "11948e1145d8691abf04a20c48ca87defe30a1678e9db8e02f8c16a297dfb030"
FPNET6_SHA256 = "32542bb0039b2d24d9911030559f13221e630cef7df0d10c7d65f54424da2633"   # TC v1fe_code_casmi/fpnet6.py
APRIME_SHA256 = "b078997018e573cc99dfc527432e656ce8d9d30f12dc4398e8248915bd9da0b8"
SPLIT_SHA256 = "d05a2f9f"    # 先頭だけ（data/ext/lineage_audit/split.parquet、L35 の記録）。全体は配置のときに記録する

BANK_DEVICE = "mps"
VIEW_DEVICE = "cpu"

SIM_EDITS_A = (
    (b"bank = (fpnet.ModelBank(em, device='cuda') if em == ['work/fpnet_a.pt'] else fpnet6.ModelBank(em, device='cuda'))",
     b"bank = (fpnet.ModelBank(em, device='" + BANK_DEVICE.encode() + b"') if em == ['work/fpnet_a.pt'] else "
     b"fpnet6.ModelBank(em, device='" + BANK_DEVICE.encode() + b"'))", 1),
    (b"assert bank.dtype == torch.float16, bank.dtype",
     b"assert bank.dtype in (torch.float16, torch.float32), bank.dtype", 1),
    (b"V = v1engine.V1FE(E1, [] if a.no_ctx else MODELS_FE, [], device='cuda')",
     b"V = v1engine.V1FE(E1, [] if a.no_ctx else MODELS_FE, [], device='" + VIEW_DEVICE.encode() + b"')", 1),
)
SIM_LINES_A = [139, 140, 142]
# (b) の 31 行: 元の包みは o(device) が fp32 なら fp32、それ以外は fp16。'mps' のときだけ fp16 を返すようにする
SIM_EDIT_B31 = (
    b"mod.autocast_dtype = (lambda o: (lambda device='cuda': (lambda d: d if d == torch.float32 else torch.float16)(o(device))))(_o)",
    b"mod.autocast_dtype = (lambda o: (lambda device='cuda': torch.float16 if device == 'mps' else "
    b"(lambda d: d if d == torch.float32 else torch.float16)(o(device))))(_o)", 1)
FPNET6_EDITS_B = (
    (b"self.autocast = device == 'cuda' and self.dtype != torch.float32",
     b"self.autocast = device in ('cuda', 'mps') and self.dtype != torch.float32", 1),
    (b"return torch.autocast('cuda', dtype=self.dtype) if self.autocast else contextlib.nullcontext()",
     b"return torch.autocast(self.device, dtype=self.dtype) if self.autocast else contextlib.nullcontext()", 1),
)
FPNET6_LINES_B = [257, 267]

# k0 と同じ段 1 の引数（make_sim1_trial_kernel.TC_ARGS のバンクを A′ にしたもの ＋ 試走の 3 つ）と env
TC_ARGS_1A = ["--out", "work/analysis/v1fe/sim1x/rows", "--ctx", "work/analysis/v1fe/sim1x/ctx",
              "--folds", "np,nplib,syn,plusk", "--regimes", "c1,c2,c3", "--seed", "21", "--part_every", "40",
              "--engine_models", "work/fpnet_aprime.pt"]
FIRST40_ARGS = ["--shard", "0", "--nshard", "6", "--max_structs", "40"]
TC_ENV = {"PYTHONIOENCODING": "utf-8", "NUMBA_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
          "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
STAGE1_HASHSEED = "0"
MPS_ENV = {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.6", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.5"}
RDKIT_VERSION = "2026.03.3"

# 上流の work/ の配置（make_sim1_trial_kernel の RUNNER の 3. と同じ）
CODE_DIRS = (("fe_v4", "work/analysis/fe_v4"), ("v1fe_code_casmi", "work/analysis/v1fe/code/casmi"),
             ("engine_v6_casmi", "work/analysis/engine_v6/code/casmi"), ("casmi", "src/casmi"))
SPEC_FILES = ("spec_off.npy", "spec_mz.npy", "spec_it.npy", "spec_meta.parquet")
POOL_FILES = ("train_structs.parquet", "pool_meta.parquet", "pool_fp.npy", "fp_bits.npy")
POOL_EXTRA = ("pool_frag_off.npy", "pool_frag_mass.npy", "train_fp_sel.npy")
MODEL_FILES = (("fpnet_a.pt", "fe_A.pt"), ("fpnet_b.pt", "fe_B.pt"),
               ("analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt", "fe_D.pt"))


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _apply(src, edits, want_lines, check_sha=None):
    """edits を順に当てる。各置き換えの当たりの回数・変わる行（1 始まり）・CRLF を assert する。"""
    if check_sha is not None:
        assert sha256_bytes(src) == check_sha, ("sha256", sha256_bytes(src))
    out = src
    hits = []
    for old, new, n in edits:
        c = out.count(old)
        assert c == n, (old[:60], c, n)
        out = out.replace(old, new)
        hits.append(c)
    a = src.decode("utf-8").splitlines(keepends=True)
    b = out.decode("utf-8").splitlines(keepends=True)
    assert len(a) == len(b), (len(a), len(b))
    changed = [i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert changed == sorted(want_lines), changed
    assert all(b[i - 1].endswith("\r\n") == a[i - 1].endswith("\r\n") for i in changed)
    diff = [ln for ln in difflib.ndiff(a, b) if ln[:2] in ("- ", "+ ")]
    assert len(diff) == 2 * len(want_lines), len(diff)
    return out, dict(hits=hits, changed_lines=changed, n_diff_lines=len(diff), out_sha256=sha256_bytes(out))


def patch_sim(src, variant="a", check_sha=SIM_SHA256):
    """simulate_v1ctx.py のバイト列 → (ローカル版のバイト列, 記録)。variant 'a' は 3 行、'b' は 31 行を足して 4 行。"""
    assert variant in ("a", "b"), variant
    if check_sha is not None:
        assert src.count(b"'cuda'") == 4, src.count(b"'cuda'")
    edits = SIM_EDITS_A + ((SIM_EDIT_B31,) if variant == "b" else ())
    lines = SIM_LINES_A + ([31] if variant == "b" else [])
    out, rec = _apply(src, edits, lines, check_sha)
    # 残る 'cuda' は 31 行の包みの既定値（device='cuda'）だけ
    assert out.count(b"'cuda'") == 1, out.count(b"'cuda'")
    rec.update(variant=variant, src_sha256=sha256_bytes(src), bank_device=BANK_DEVICE, view_device=VIEW_DEVICE)
    return out, rec


def patch_fpnet6(src, check_sha=FPNET6_SHA256):
    """(b) だけ: casmi/fpnet6.py の 257・267 行。"""
    out, rec = _apply(src, FPNET6_EDITS_B, FPNET6_LINES_B, check_sha)
    rec.update(src_sha256=sha256_bytes(src))
    return out, rec


def run_env(base_env, rdkit_dir):
    """段 1 の子プロセスの env: TC_ENV ＋ PYTHONHASHSEED=0 ＋ MPS の watermark ＋ rdkit を PYTHONPATH の先頭。"""
    env = dict(base_env)
    env.update(TC_ENV)
    env.update(MPS_ENV)
    env["PYTHONHASHSEED"] = STAGE1_HASHSEED
    pp = [str(rdkit_dir)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    return env


def stage1_argv(python, extra=FIRST40_ARGS):
    return [str(python), "work/analysis/fe_v4/simulate_v1ctx_local.py"] + TC_ARGS_1A + list(extra)


def build_layout(root, variant, tc, spec, split, pool, pool_extra, v4b, aprime):
    """root/ に上流の work/ の配置を作る（コードは写す、データは symlink）。パッチの写しを足す。記録を返す。"""
    root = Path(root)
    if root.exists():
        raise FileExistsError(root)
    tc, spec, pool, pool_extra, v4b = map(Path, (tc, spec, pool, pool_extra, v4b))
    for src, dst in CODE_DIRS:
        shutil.copytree(tc / src, root / dst)
    W = root / "work"
    srcs = {}
    for n in SPEC_FILES:
        srcs[n] = spec / n
    srcs["split.parquet"] = Path(split)
    for n in POOL_FILES:
        srcs[n] = pool / n
    for n in POOL_EXTRA:
        srcs[n] = pool_extra / n
    for w, name in MODEL_FILES:
        srcs[w] = v4b / name
    srcs["fpnet_aprime.pt"] = Path(aprime)
    rec = dict(variant=variant, root=str(root), inputs={})
    for w, p in srcs.items():
        p = p.resolve()
        assert p.is_file(), p
        (W / w).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(p, W / w)
        rec["inputs"][w] = dict(path=str(p), bytes=p.stat().st_size, sha256=sha256_file(p))
    assert rec["inputs"]["fpnet_aprime.pt"]["sha256"] == APRIME_SHA256
    assert rec["inputs"]["split.parquet"]["sha256"].startswith(SPLIT_SHA256)
    # 段 2 の資源（k0 と同じく v4b の code/fe_v4/res を symlink）
    os.symlink((v4b / "code" / "fe_v4" / "res").resolve(), W / "analysis" / "fe_v4" / "res")
    fe = W / "analysis" / "fe_v4"
    sim_src = (fe / "simulate_v1ctx.py").read_bytes()
    out, prec = patch_sim(sim_src, variant)
    (fe / "simulate_v1ctx_local.py").write_bytes(out)
    rec["patch_sim"] = prec
    if variant == "b":
        f6 = W / "analysis" / "v1fe" / "code" / "casmi" / "fpnet6.py"
        out6, r6 = patch_fpnet6(f6.read_bytes())
        f6.write_bytes(out6)
        rec["patch_fpnet6"] = r6
    rec["code_sha256"] = {str(f.relative_to(root)): sha256_file(f) for f in sorted(root.rglob("*.py"))}
    return rec


def check_manifests(rec, manifest_dir):
    """配布元の記録（spec の README、v4g・v4b の MANIFEST）と照らす。sim1_trial の表をそのまま使う。"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import sim1_trial as st
    md = Path(manifest_dir)
    exp = st.expected_inputs((md / "docs" / "README.md").read_text(), json.loads((md / "v4g" / "MANIFEST.json").read_text()),
                             json.loads((md / "v4b" / "MANIFEST.json").read_text()))
    act = {w: dict(sha256=v["sha256"], bytes=v["bytes"]) for w, v in rec["inputs"].items()}
    bad = st.compare(exp, act)
    code_exp = st.expected_code(json.loads((md / "v4b" / "MANIFEST.json").read_text()))
    code_act = {k: dict(sha256=v) for k, v in rec["code_sha256"].items()}
    bad += st.compare({k: dict(sha256=v) for k, v in code_exp.items()}, code_act)
    # split.parquet は spec README の記録と照らすが、lineage_audit の写しなので記録の sha256 と違えば別に書く
    return dict(n_data=len(exp), n_code=len(code_exp), mismatch=bad, ok=not bad)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lay = sub.add_parser("layout")
    for k in ("root", "tc", "spec", "split", "pool", "pool-extra", "v4b", "aprime"):
        lay.add_argument(f"--{k}", required=True)
    lay.add_argument("--variant", choices=("a", "b"), required=True)
    lay.add_argument("--check-manifests")
    c = sub.add_parser("cmd")
    c.add_argument("--python", default=sys.executable)
    c.add_argument("--rdkit", required=True)
    c.add_argument("--max-structs", type=int, default=40)
    a = ap.parse_args(argv)
    if a.cmd == "layout":
        rec = build_layout(a.root, a.variant, a.tc, a.spec, a.split, a.pool, a.pool_extra, a.v4b, a.aprime)
        if a.check_manifests:
            rec["manifests"] = check_manifests(rec, a.check_manifests)
        Path(a.root, "layout_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        print(json.dumps(dict(patch=rec["patch_sim"], manifests=rec.get("manifests")), ensure_ascii=False, indent=1))
        if a.check_manifests and not rec["manifests"]["ok"]:
            return 2
    else:
        extra = ["--shard", "0", "--nshard", "6", "--max_structs", str(a.max_structs)]
        print(json.dumps(dict(argv=stage1_argv(a.python, extra), env=run_env({}, a.rdkit)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
