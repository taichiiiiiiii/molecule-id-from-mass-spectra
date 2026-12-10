#!/usr/bin/env python3
"""baseline（taichiiiii/casmi26-ttp-baseline、#312）の Engine 1 を自前の組（FPNet + ランカー）に替えたノートを作る。

    python scripts/submit/make_ttp_ownfp_lgbm_kernel.py --base <pull した casmi26-ttp-baseline.ipynb> \
        --base-meta <その kernel-metadata.json> --ranker-sha256 <作り直した ranker_v4b.pkl の sha256>

出力: kernels/casmi26-ttp-ownfp-lgbm/{notebook.ipynb, kernel-metadata.json, diff.md}

変えるのは凍結パイプライン（セル 4 の FROZEN_B64 = 0.465 系の内側ノート、sha256 d1e757c2…）のセル 37 だけ:
  14–16 行  エンジンの FP バンク fpnet_full1.pt → 自前の FPNet（--variant で選ぶ。1a = A′ 既定、1b = full1′。どちらも
            TC 06_train_fpnet.py で学習、#82 の fpnet_final.pt ではない。明示のパス → 無ければ glob がちょうど 1 本、sha256 固定）
            1a は A′-fp16（taichiiiii/casmi26-fpnet06-aprime-fp16 の out/fpnet_aprime.pt、sha256 b0789970…、#317）
  23 行     ランカー v4b ranker_v4b.pkl → 自前で作り直した ranker_v4b.pkl（taichiiiii/casmi26-v4b-s3full の段 3 の出力、
            LightGBM 4 本・160 特徴。段 1 のバンク = 自前 A′、同上。sha256 は s3 が終わるまで PENDING）
差し替えるのはこのバンクとランカーの 2 つだけ。model views の fe_A / fe_B / fe_D（セル 37 18 行）は作者のまま。
P5 tail（外側セル 17）は同じ FROZEN の 2–38 を実行し直すので、同じ差し替えが自動で入る（FROZEN_SHA256 を共有）。
外側の変更: セル 4 の FROZEN_B64 と FROZEN_SHA256 の 2 か所だけ。metadata は id・title・kernel_sources の 3 か所。
ランカーの入力元は --ranker-source で選ぶ（#317 12/02 夕 項目 5。オーナー 12/01「学習はローカル、Kaggle は提出のみ」）:
  kaggle-s3（既定）  上の段 3 の CPU カーネルの出力（kernel_sources）。生成物は e313ae7 の版と byte 一致
  local-ds           ローカルで学習したランカーを小さな私的 dataset taichiiiii/casmi26-v1-ranker-local から読む
                     （中身: ranker_v4b.pkl〈scripts/train/v1_ranker_full.py の出力、LightGBM 4 本・160 特徴、TC RankerBag.save の形〉、
                     ranker_v4b.json〈同じ実行の sidecar〉、MANIFEST.json〈相対パス・大きさ・sha256・学習の commit〉）。dataset_sources に足し、
                     s3full の kernel_sources は足さない。明示のパス /kaggle/input/datasets/<owner>/<slug>/ranker_v4b.pkl →
                     無ければ slug 付きの glob がちょうど 1 本、sha256 照合（kaggle-s3 と同じ関数）
commit run の範囲は --commit-mode で選ぶ（#317 12/02 夜 項目 1）:
  fast（既定）  外側セル 0 を変えない（COMMIT_MODE = 'fast'。commit run は凍結パイプラインを動かさず placeholder を書く）。
                生成物はこの引数を足す前（b5a95e9）と byte 一致
  smoke         外側セル 0 の COMMIT_MODE を作者のもう 1 つの値 'smoke' にする（1 行だけ。commit run が見える test の先頭
                SMOKE_N = 12 分子で凍結パイプラインの全段を回し assert する）。採点の再実行は IS_RERUN で常に全段・全分子が動き、
                COMMIT_MODE は RUN_PIPELINE（外側セル 1）を通して commit run の範囲だけを変えるので、提出の中身は変わらない
  visible400    外側セル 0 は smoke と同じ。加えて凍結の内側の 3 行（セル 30 の SMOKE_N と ICE_BUDGET、セル 41 の N1_BUDGET の
                commit の値）を替え、commit run が見える test の全 400 分子で凍結パイプラインを回し、IS_RERUN で値が変わる予算を
                採点の再実行の値にそろえる（#317 12/03 朝 項目 1、B5 の 400 分子の実測。事前登録 issuecomment-7358013545）。
                採点の再実行で使われる値は 3 行とも変わらない（INNER_COMMIT_EDITS の注を参照）
local-ds のランカーは scripts/train/v1_ranker_full.py で学習する（照会 fold CV の対照〈ranker_query_fold_cv の load_rows・fit_bag、
v4b の 5 族・160 列・rounds 500・seeds 0〜3、num_threads 4〉と同じ道で、fold を分けず has_truth の群の全行。#317）。
sha256 が 'PENDING' で始まるとき（--ranker-sha256 を渡さない・1b の --fpnet-sha256 を渡さない）は、カーネルはファイルを読む前に
Engine 1 の初期化で例外を出す（push しないこと）。main() は --allow-pending を付けない限り PENDING の出力を作らない。
"""
import argparse
import base64
import difflib
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KDIR = ROOT / "kernels" / "casmi26-ttp-ownfp-lgbm"
SLUG = "taichiiiii/casmi26-ttp-ownfp-lgbm"
BASE_FROZEN_SHA = "d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88"
# 推論のバンクの選択（#317 の決定: 版 1a / 1b）。どちらも TC 06_train_fpnet.py で学習（まだ無い）
#   1a（既定）: 推論も A′（段 1 の学習データづくりと同じ自前 FPNet、既定 --holdout np,nplib,syn,plusk,twin --steps 40000）
#   1b: 推論は full1′（--holdout "" --val_every 40000 --steps 40000）
INFER_FPNET = {
    # A′-fp16（#343 の生成器、TC 06 を fp16 autocast + GradScaler で。--holdout np,nplib,syn,plusk,twin、40,000 step）。
    # 出力は /kaggle/working/out/fpnet_aprime.pt（kernels files は out/ を省いて見せる。#317 issuecomment-7261682561 の (b)）
    "1a": dict(kernel="taichiiiii/casmi26-fpnet06-aprime-fp16", subdir="out/", file="fpnet_aprime.pt",
               sha256="b078997018e573cc99dfc527432e656ce8d9d30f12dc4398e8248915bd9da0b8"),
    "1b": dict(kernel="taichiiiii/casmi26-fpnet06-full1prime", subdir="", file="fpnet_full1prime.pt",
               sha256="PENDING_full1prime"),
}
DEFAULT_VARIANT = "1a"
OWN_FPNET_SHA = INFER_FPNET[DEFAULT_VARIANT]["sha256"]
FP_KERNEL = INFER_FPNET[DEFAULT_VARIANT]["kernel"]
FP_FILE = INFER_FPNET[DEFAULT_VARIANT]["file"]
# 段 3 の CPU カーネル（#339 make_v4b_stage1_full_kernel.py の s3: /kaggle/working/ranker_v4b.pkl に写す）
RK_KERNEL = "taichiiiii/casmi26-v4b-s3full"
RK_SUBDIR = ""
RK_FILE = "ranker_v4b.pkl"
# ランカーの入力元（--ranker-source）。kind=kernel は /kaggle/input/notebooks/<ref>/、kind=dataset は /kaggle/input/datasets/<ref>/
RANKER_SOURCES = {
    "kaggle-s3": dict(kind="kernel", ref=RK_KERNEL, subdir=RK_SUBDIR, file=RK_FILE),
    "local-ds": dict(kind="dataset", ref="taichiiiii/casmi26-v1-ranker-local", subdir="", file=RK_FILE),
}
DEFAULT_RANKER_SOURCE = "kaggle-s3"
INPUT_ROOT = {"kernel": "/kaggle/input/notebooks", "dataset": "/kaggle/input/datasets"}
CELL = 37
# commit run の範囲（--commit-mode）。外側セル 0 のこの 1 行だけを替える（列の位置は保つ）
COMMIT_MODES = {"fast": "COMMIT_MODE = 'fast'         #", "smoke": "COMMIT_MODE = 'smoke'        #",
                "visible400": "COMMIT_MODE = 'smoke'        #"}
DEFAULT_COMMIT_MODE = "fast"
# visible400（#317 12/03 朝 項目 1、事前登録 issuecomment-7358013545）: 外側は smoke と同じで、凍結の内側の 3 行だけを替える。
# commit run が見える test の全 400 分子で凍結パイプラインを回し、IS_RERUN で値が変わる予算（ICE・N1）を採点の再実行の値に
# そろえる。各行は内側のそのセルの source のリストの 1 要素とちょうど 1 回一致すること（assert）。採点の再実行の値は変えない:
#   30:6   SMOKE_N: 再実行は 12 のまま（receipt の smoke_n も同じ）、commit だけ 400（= 見える test の全分子）
#   30:16  `if not IS_RERUN:` の中の ICE_BUDGET 300 → 5400（再実行は 26:13 の 5400 のまま、この行は通らない）
#   41:150 N1_BUDGET の commit の値 600 → 1200（再実行は 1200 のまま）
INNER_COMMIT_EDITS = {
    "visible400": [
        (30, "SMOKE_N = 12\n", "SMOKE_N = 12 if IS_RERUN else 400\n"),
        (30, "    ICE_BUDGET = 300\n", "    ICE_BUDGET = 5400\n"),
        (41, "N1_BUDGET = 1200.0 if IS_RERUN else 600.0\n", "N1_BUDGET = 1200.0 if IS_RERUN else 1200.0\n"),
    ],
}


def apply_inner_commit_edits(inner, commit_mode):
    """凍結の内側ノートに commit_mode の行の置き換えを当てる（fast・smoke は何もしない）。当たりの数を assert する。"""
    for cell, old, new in INNER_COMMIT_EDITS.get(commit_mode, []):
        src = inner["cells"][cell]["source"]
        assert isinstance(src, list), ("inner cell source must be a list of lines", cell)
        hits = [k for k, line in enumerate(src) if line == old]
        assert len(hits) == 1 and "".join(src).count(old) == 1, ("inner commit edit", commit_mode, cell, old, len(hits))
        src[hits[0]] = new
        compile("".join(src), f"<frozen cell {cell}>", "exec")
    return inner

OLD_BANK = """_FULL = glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt', recursive=True)   # v4m
bank = fpnet.ModelBank([_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)
print('engine FP bank:', _FULL[0] if _FULL else 'fpnet_0 (A) FALLBACK', flush=True)
"""
OLD_RK = "RK = pickle.load(open(os.path.join(V4MOD, MAN['ranker']['file']), 'rb'))\n"


SHA_RE = re.compile(r"(PENDING[A-Za-z0-9_]*|[0-9a-f]{64})")


def _own_file(var, kernel, name, sha, subdir="", root=INPUT_ROOT["kernel"]):
    assert SHA_RE.fullmatch(sha), ("sha256 must be 64 lowercase hex or PENDING*", var, sha)
    assert root in INPUT_ROOT.values(), root
    slug = kernel.split("/")[1]
    return (f"def _own_{var}():\n"
            f"    import hashlib as _h\n"
            f"    if '{sha}'.startswith('PENDING'):\n"
            f"        raise RuntimeError('OWN_{var.upper()} sha256 is PENDING: rebuild the notebook with the real sha256')\n"
            f"    p = '{root}/{kernel}/{subdir}{name}'\n"
            f"    route = 'explicit'\n"
            f"    if not os.path.exists(p):\n"
            f"        hits = glob.glob('/kaggle/input/**/{slug}/**/{name}', recursive=True)\n"
            f"        assert len(hits) == 1, ('OWN_{var.upper()} glob', hits)\n"
            f"        p, route = hits[0], 'glob'\n"
            f"    s = _h.sha256(open(p, 'rb').read()).hexdigest()\n"
            f"    assert s == '{sha}', ('OWN_{var.upper()} sha256 mismatch', p, s)\n"
            f"    print('OWN_{var.upper()} path', p, 'route=' + route, flush=True)\n"
            f"    print('OWN_{var.upper()} ok', s, flush=True)\n"
            f"    return p\n")


def new_bank(fpnet_sha=None, variant=DEFAULT_VARIANT):
    fp = INFER_FPNET[variant]
    return (_own_file("fpnet", fp["kernel"], fp["file"], fpnet_sha or fp["sha256"], fp["subdir"])
            + "_OWNFP = _own_fpnet()\n"
              "bank = fpnet.ModelBank([_OWNFP], device=dev)\n"
              "assert len(bank.models) == 1 and bank.nbits == 10226, (len(bank.models), bank.nbits)\n"
              "print('engine FP bank:', _OWNFP, flush=True)\n")


def new_rk(ranker_sha, source=DEFAULT_RANKER_SOURCE):
    rs = RANKER_SOURCES[source]
    return (_own_file("ranker", rs["ref"], rs["file"], ranker_sha, rs["subdir"], INPUT_ROOT[rs["kind"]])
            + "RK = pickle.load(open(_own_ranker(), 'rb'))\n"
              "assert len(RK['features']) == 160 and len(RK['boosters']) == 4, (len(RK['features']), len(RK['boosters']))\n")


def encode_inner(inner):
    return json.dumps(inner, ensure_ascii=True, separators=(",", ":")).encode()


def build(base_nb, base_meta, ranker_sha, fpnet_sha=None, variant=DEFAULT_VARIANT, ranker_source=DEFAULT_RANKER_SOURCE,
          commit_mode=DEFAULT_COMMIT_MODE):
    rs = RANKER_SOURCES[ranker_source]
    assert commit_mode in COMMIT_MODES, commit_mode
    cells = base_nb["cells"]
    c4 = "".join(cells[4]["source"])
    m = re.search(r"FROZEN_B64\s*=\s*(['\"])([A-Za-z0-9+/=]+)\1", c4)
    raw = base64.b64decode(m.group(2))
    assert hashlib.sha256(raw).hexdigest() == BASE_FROZEN_SHA
    inner = json.loads(raw)
    assert encode_inner(inner) == raw, "re-encoding the inner notebook is not byte-identical"
    src = "".join(inner["cells"][CELL]["source"])
    assert src.count(OLD_BANK) == 1 and src.count(OLD_RK) == 1
    new_src = src.replace(OLD_BANK, new_bank(fpnet_sha, variant)).replace(OLD_RK, new_rk(ranker_sha, ranker_source))
    compile(new_src, "<frozen cell 37>", "exec")
    inner["cells"][CELL]["source"] = new_src
    apply_inner_commit_edits(inner, commit_mode)
    new_raw = encode_inner(inner)
    new_sha = hashlib.sha256(new_raw).hexdigest()
    assert c4.count(BASE_FROZEN_SHA) == 1 and c4.count(m.group(2)) == 1
    c4n = c4.replace(m.group(2), base64.b64encode(new_raw).decode()).replace(BASE_FROZEN_SHA, new_sha)
    nb = json.loads(json.dumps(base_nb))
    nb["cells"][4]["source"] = c4n
    if commit_mode != DEFAULT_COMMIT_MODE:
        c0 = "".join(nb["cells"][0]["source"]) if isinstance(nb["cells"][0]["source"], list) else nb["cells"][0]["source"]
        old = COMMIT_MODES[DEFAULT_COMMIT_MODE]
        assert c0.count(old) == 1 and c0.count("COMMIT_MODE =") == 1, "outer cell 0 COMMIT_MODE line not found exactly once"
        nb["cells"][0]["source"] = c0.replace(old, COMMIT_MODES[commit_mode])
    meta = dict(base_meta)
    meta["id"] = SLUG
    meta["title"] = "casmi26 ttp ownfp lgbm"
    meta.pop("id_no", None)
    ks = list(meta.get("kernel_sources") or [])
    for k in (INFER_FPNET[variant]["kernel"],) + ((rs["ref"],) if rs["kind"] == "kernel" else ()):
        if k not in ks:
            ks.append(k)
    meta["kernel_sources"] = ks
    if rs["kind"] == "dataset":
        ds = list(meta.get("dataset_sources") or [])
        if rs["ref"] not in ds:
            ds.append(rs["ref"])
        meta["dataset_sources"] = ds
    meta["is_private"] = True
    diff = "".join(difflib.unified_diff(src.splitlines(True), new_src.splitlines(True),
                                        "frozen/cell37 (baseline)", "frozen/cell37 (ownfp-lgbm)"))
    return nb, meta, dict(new_frozen_sha256=new_sha, diff=diff)


def frozen_inner(nb):
    """外側セル 4 の FROZEN_B64 を復号した凍結の内側ノート（FROZEN_SHA256 と一致することを assert）。"""
    c4 = "".join(nb["cells"][4]["source"]) if isinstance(nb["cells"][4]["source"], list) else nb["cells"][4]["source"]
    m = re.search(r"FROZEN_B64\s*=\s*(['\"])([A-Za-z0-9+/=]+)\1", c4)
    raw = base64.b64decode(m.group(2))
    assert c4.count(hashlib.sha256(raw).hexdigest()) == 1, "FROZEN_SHA256 does not match FROZEN_B64"
    return json.loads(raw)


def source_bytes(nb):
    nb2 = json.loads(json.dumps(nb))
    for c in nb2["cells"]:
        c["outputs"] = [] if c["cell_type"] == "code" else c.get("outputs")
        if isinstance(c["source"], list):
            c["source"] = "".join(c["source"])
    return len(json.dumps(nb2).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--base-meta", type=Path, required=True)
    ap.add_argument("--ranker-sha256", default="PENDING")
    ap.add_argument("--variant", default=DEFAULT_VARIANT, choices=sorted(INFER_FPNET),
                    help="推論の FPNet: 1a = A′（既定）、1b = full1′")
    ap.add_argument("--fpnet-sha256", default=None, help="既定は選んだ版のプレースホルダ")
    ap.add_argument("--ranker-source", default=DEFAULT_RANKER_SOURCE, choices=sorted(RANKER_SOURCES),
                    help="ランカーの入力元: kaggle-s3 = 段 3 のカーネルの出力（既定）、local-ds = ローカルで学習した私的 dataset")
    ap.add_argument("--commit-mode", default=DEFAULT_COMMIT_MODE, choices=sorted(COMMIT_MODES),
                    help="commit run の範囲: fast = 外側セル 0 のまま（既定）、smoke = 見える test の先頭 12 分子で全段、"
                         "visible400 = 見える test の全 400 分子で全段（予算は採点の再実行の値）")
    ap.add_argument("--out", type=Path, default=KDIR)
    ap.add_argument("--allow-pending", action="store_true",
                    help="sha256 が PENDING のまま作る（launch-ready の下書き。そのノートは push しない）")
    a = ap.parse_args()
    fsha0 = a.fpnet_sha256 or INFER_FPNET[a.variant]["sha256"]
    if not a.allow_pending and (a.ranker_sha256.startswith("PENDING") or fsha0.startswith("PENDING")):
        ap.error("sha256 が PENDING（--allow-pending を付けない限り作らない）")
    base_nb = json.loads(a.base.read_text())
    nb, meta, info = build(base_nb, json.loads(a.base_meta.read_text()), a.ranker_sha256, a.fpnet_sha256, a.variant,
                           a.ranker_source, a.commit_mode)
    rs = RANKER_SOURCES[a.ranker_source]
    fp = INFER_FPNET[a.variant]
    fsha = a.fpnet_sha256 or fp["sha256"]
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            s = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            compile(s, f"<cell{i}>", "exec") if not s.lstrip().startswith(("!", "%")) else None
    for i, c in enumerate(frozen_inner(nb)["cells"]):
        if c["cell_type"] == "code":
            s = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            compile(s, f"<frozen cell {i}>", "exec") if not s.lstrip().startswith(("!", "%")) else None
    changed = [i for i, (x, y) in enumerate(zip(base_nb["cells"], nb["cells"]))
               if "".join(x["source"]) != ("".join(y["source"]) if isinstance(y["source"], list) else y["source"])]
    nbytes = source_bytes(nb)
    assert nbytes < 1_000_000, nbytes
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    meta["code_file"] = "notebook.ipynb"
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (a.out / "diff.md").write_text(
        f"# baseline → ownfp-lgbm の差分\n\n- 外側で変わったセル: {changed}（セル 4 の FROZEN_B64 と FROZEN_SHA256 だけ"
        + ("" if a.commit_mode == DEFAULT_COMMIT_MODE else
           f"。セル 0 は COMMIT_MODE の 1 行だけ: 'fast' → '{COMMIT_MODES[a.commit_mode].split(chr(39))[1]}'")
        + "）\n"
        + ("" if a.commit_mode not in INNER_COMMIT_EDITS else
           f"- commit run の範囲 {a.commit_mode}: 凍結の内側で変わる行（採点の再実行の値は同じ）:\n"
           + "".join(f"  - セル {c}: `{o.rstrip()}` → `{n.rstrip()}`\n" for c, o, n in INNER_COMMIT_EDITS[a.commit_mode]))
        + f"- FROZEN_SHA256: {BASE_FROZEN_SHA} → {info['new_frozen_sha256']}\n"
        f"- 版 {a.variant}: 差し替えるのはエンジンのバンク（自前 `{fp['kernel']}/{fp['subdir']}{fp['file']}`）と"
        f"ランカー（自前 `{rs['ref']}/{rs['subdir']}{rs['file']}`）だけ。model views fe_A/B/D は作者のまま\n"
        + (f"- ランカーの入力元: {a.ranker_source}（{rs['kind']} `{rs['ref']}`）\n" if a.ranker_source != DEFAULT_RANKER_SOURCE else "")
        + f"- fpnet sha256: {fsha}\n- ranker sha256: {a.ranker_sha256}\n- 凍結パイプラインのセル 37 の差分:\n\n```diff\n{info['diff']}```\n")
    print("wrote", a.out, "changed outer cells", changed, "frozen", info["new_frozen_sha256"], "bytes", nbytes)


if __name__ == "__main__":
    main()
