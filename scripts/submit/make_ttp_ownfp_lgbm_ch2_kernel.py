#!/usr/bin/env python3
"""#387 (c): 版 1（kernels/casmi26-ttp-ownfp-lgbm-v400、PR #318 の生成器の visible400・local-ds の出力）に CH2 の候補源と
(a) の T4 の経路の記録の段を足した変種のノートを作る。

    python scripts/submit/make_ttp_ownfp_lgbm_ch2_kernel.py --ranker-ds <owner/slug> --ranker-sha256 <sha256>

版 1 の生成器（make_ttp_ownfp_lgbm_kernel）を import し、版 1 のノートに (cell, old, new, 当たりの数) の編集の list を当てる
（スキルの variant kernel の規則。版 1 のノートは作り直さず、コミット済みの物を入力にする）。変わるのは:
  凍結の内側セル 37  ランカーの dataset の slug（2 か所）と sha256（2 か所）、末尾に CH2 のラッパーと記録の包み（CELL37_ADD）
  凍結の内側セル 39  末尾に OWN_CH2 の 2 行と記録の段（CELL39_ADD）。ループの本体は変えない
  凍結の内側セル 50  35〜38 行目（`if not full:` の中の smoke 用の assert）を E004_SMOKE_CHECK の記録の行に（#387 7435152438 (i)）
  外側セル 4         FROZEN_B64 と FROZEN_SHA256
  kernel-metadata    id・title・dataset_sources（版 1 のランカーの dataset → (b) の新しい dataset）
CH2 のコード（ch2_edit.py・ch2_submit.py・ch2_t4rec.py のバイト）は 1 つの base85(lzma(json)) の塊にしてセル 37 に埋め込み、
カーネルの中で sha256 を照合してから読む。送る大きさ（kernels push が送る形）< 1,000,000 B を assert する。
この回（12/05 朝）は dataset の名前とランカーの sha256 は仮の値（既定の PENDING のノートはカーネルの中でファイルを読む前に
例外を出す。--allow-pending が無ければ書かない）。
"""
import argparse
import base64
import hashlib
import json
import lzma
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "submit"))
import make_ttp_ownfp_lgbm_kernel as G  # noqa: E402  版 1 の生成器

BASE_DIR = ROOT / "kernels" / "casmi26-ttp-ownfp-lgbm-v400"
BASE_FROZEN_SHA = "ba1ce76d3237e9db8f93a295434222867277a61209f2b259e938466b951be7bd"   # 版 1 visible400（#317）
V1_RANKER_SHA = "9327b58082a5a282834fd6190a51cea46dd37a566f4c154784b71c47f2383722"
V1_RANKER_DS = "taichiiiii/casmi26-v1-ranker-local"
DEFAULT_RANKER_DS = "taichiiiii/casmi26-v1ch2-ranker-local"     # 仮の名前（事前登録 (b) の例）
SLUG = "taichiiiii/casmi26-ttp-ownfp-lgbm-ch2"
TITLE = "casmi26 ttp ownfp lgbm ch2"
KDIR = ROOT / "kernels" / "casmi26-ttp-ownfp-lgbm-ch2"
CH2_FILES = ("ch2_edit.py", "ch2_submit.py", "ch2_t4rec.py")
CH2_EDIT_SHA = "d687d0678743afa110e2c0957e4e4fe8edf020cda22a54c6bdf0921c3aa376c5"
SIZE_LIMIT = 1_000_000

CELL37_ANCHOR = ("print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), "
                 "f'{time.time()-T0:.0f}s')\n")
CELL37_ADD = """# ---- #387: CH2 の候補源（hooks_v1.install の後の E.generate を包む）と T4 の経路の記録の包み ----
import lzma as _ch2_lz, base64 as _ch2_b6, json as _ch2_js, types as _ch2_ty, hashlib as _ch2_hl, sys as _ch2_sys
from casmi import frag as _ch2_frag
_CH2_SHA = __CH2_SHA__
_CH2_SRC = _ch2_js.loads(_ch2_lz.decompress(_ch2_b6.b85decode('__CH2_BLOB__')).decode('utf-8'))
def _ch2_module(name):
    src = _CH2_SRC[name + '.py']
    assert _ch2_hl.sha256(src.encode('utf-8')).hexdigest() == _CH2_SHA[name], ('OWN_CH2 sha256 mismatch', name)
    m = _ch2_ty.ModuleType(name)
    exec(compile(src, name + '.py', 'exec'), m.__dict__)
    return m
_ch2_edit, _ch2_sub, _ch2_t4 = _ch2_module('ch2_edit'), _ch2_module('ch2_submit'), _ch2_module('ch2_t4rec')
assert _ch2_sub.CH2_EDIT_SHA256 == _CH2_SHA['ch2_edit']
print('OWN_CH2 ok', _CH2_SHA['ch2_edit'], flush=True)
_CH2_STATS = _ch2_sub.install_ch2(E, _ch2_edit, chem, _ch2_frag)
_CH2_REC_ON = (not IS_RERUN) and os.path.basename(_ch2_sys.argv[0]) == 'runner.py'   # commit run の本体の過程だけ
if _CH2_REC_ON:
    _CH2_REC = _ch2_t4.Recorder()
    _ch2_t4.wrap_run(V, E, _CH2_REC)
    rank_score = _ch2_t4.wrap_rank_score(rank_score, _CH2_REC)
"""
CELL39_ANCHOR = "BASE_TAIL_CANDIDATES = {str(k): list(v[0]) for k, v in BASE.items()}\n"
CELL39_ADD = """# ---- #387: OWN_CH2 の数と T4 の経路の記録の段（commit run の本体の過程だけ。提出のファイル・BASE には触らない）----
print('OWN_CH2 queries_added', _CH2_STATS['queries_added'], flush=True)
print('OWN_CH2 secs', f"{_CH2_STATS['secs']:.1f}", flush=True)
if _CH2_REC_ON:
    import gc as _ch2_gc
    def _ch2_build_c():
        _bank_c = fpnet.ModelBank([_OWNFP], device='cpu')
        _Lc, _Ec = _external_reference_engine(dict(_EXTERNAL_REFERENCE_STATE), L, P, tfp, _bank_c)
        assert _Lc is L, '(C) library differs from (T)'
        _Vc = v1engine.V1FE(_Ec, [os.path.join(V4MOD, m['file']) for m in MAN['fe_models']], MAN['families'], device='cpu')
        _ch2_sub.install_ch2(_Ec, _ch2_edit, chem, _ch2_frag)
        return dict(bank=_bank_c, L=_Lc, E=_Ec, V=_Vc)
    try:
        _ch2_t4.record_stage(_CH2_REC, mols, _ch2_build_c, rank_score.orig, FEATURES, 'ch2_t4_record.json',
                             meminfo=globals().get('_CH2_MEMINFO', '/proc/meminfo'))
    except Exception as _ch2_e:
        print('CH2_T4REC failed', type(_ch2_e).__name__, 'secs 0.0', flush=True)
    finally:
        rank_score = rank_score.orig
        V.__dict__.pop('run', None)
        del _CH2_REC, _ch2_build_c
        _ch2_gc.collect()
"""

# #387 issuecomment-7435152438 (i)（規則の変更、版 2 の ERROR の後）: 凍結のセル 50 の 35〜38 行目（`if not full:` の中、commit run
# だけで動く smoke 用の受け入れの assert）を E004_SMOKE_CHECK の記録の行に替える。34 行目の `if not full:` と 39〜40 行目は残す。
CELL50_OLD = """            assert meta['status'] == 'ok' and meta['device'].startswith('cuda'), (stage, meta)
            assert meta['rdkit'] == '2025.03.6'
            assert not meta.get('errors') and meta.get('n_pred_fail', 0) == 0
            assert meta.get('n_feat_fail', 0) == 0
"""
CELL50_NEW = """            print('E004_SMOKE_CHECK', stage, json.dumps({k: meta.get(k) for k in ('status', 'device', 'rdkit', 'errors', 'n_pred_fail', 'n_feat_fail', 'n_bad_smiles')}, default=str), flush=True)
"""


def ch2_blob(src_dir=ROOT / "scripts" / "submit"):
    """3 ファイルのバイト（utf-8 の文字列として）→ json → lzma → base85。戻り値 (blob, {name: sha256})。"""
    texts = {n: (src_dir / n).read_bytes().decode("utf-8") for n in CH2_FILES}
    shas = {n[:-3]: hashlib.sha256(t.encode("utf-8")).hexdigest() for n, t in texts.items()}
    assert shas["ch2_edit"] == CH2_EDIT_SHA, shas["ch2_edit"]
    raw = json.dumps(texts, ensure_ascii=True, sort_keys=True).encode()
    blob = base64.b85encode(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)).decode()
    assert "'" not in blob and "\\" not in blob
    return blob, shas


def inner_edits(ranker_ds, ranker_sha, blob, shas):
    """(cell, old, new, 当たりの数)。"""
    add37 = CELL37_ADD.replace("__CH2_SHA__", repr(dict(sorted(shas.items())))).replace("__CH2_BLOB__", blob)
    v1_slug, new_slug = V1_RANKER_DS.split("/")[1], ranker_ds.split("/")[1]
    return [
        (37, f"/{V1_RANKER_DS}/", f"/{ranker_ds}/", 1),
        (37, f"/{v1_slug}/**/", f"/{new_slug}/**/", 1),
        (37, V1_RANKER_SHA, ranker_sha, 2),
        (37, CELL37_ANCHOR, CELL37_ANCHOR + add37, 1),
        (39, CELL39_ANCHOR, CELL39_ANCHOR + CELL39_ADD, 1),
        (50, CELL50_OLD, CELL50_NEW, 1),
    ]


def meta_edits(ranker_ds):
    """(欄, old, new)。dataset_sources は list の要素の入れ替え（位置を保つ）。"""
    return [("id", G.SLUG, SLUG), ("title", "casmi26 ttp ownfp lgbm", TITLE), ("dataset_sources", V1_RANKER_DS, ranker_ds)]


def apply_inner(inner, edits):
    for cell, old, new, n in edits:
        src = inner["cells"][cell]["source"]
        is_list = isinstance(src, list)
        s = "".join(src) if is_list else src
        assert s.count(old) == n, ("inner edit hit count", cell, old[:60], s.count(old), n)
        s = s.replace(old, new)
        compile(s, f"<frozen cell {cell}>", "exec")
        inner["cells"][cell]["source"] = s.splitlines(True) if is_list else s
    return inner


def apply_meta(meta, edits):
    meta = json.loads(json.dumps(meta))
    for field, old, new in edits:
        if isinstance(meta[field], list):
            assert meta[field].count(old) == 1 and new not in meta[field], (field, old)
            meta[field][meta[field].index(old)] = new
        else:
            assert meta[field] == old, (field, meta[field], old)
            meta[field] = new
    return meta


def build(base_nb, base_meta, ranker_ds=DEFAULT_RANKER_DS, ranker_sha="PENDING_v1ch2"):
    assert G.SHA_RE.fullmatch(ranker_sha), ranker_sha
    assert ranker_ds.startswith("taichiiiii/") and ranker_ds != V1_RANKER_DS, ranker_ds
    nb = json.loads(json.dumps(base_nb))
    c4 = nb["cells"][4]["source"]
    assert isinstance(c4, str) and c4.count(BASE_FROZEN_SHA) == 1
    inner = G.frozen_inner(nb)
    raw = G.encode_inner(inner)
    assert hashlib.sha256(raw).hexdigest() == BASE_FROZEN_SHA
    old_b64 = base64.b64encode(raw).decode()
    assert c4.count(old_b64) == 1
    blob, shas = ch2_blob()
    apply_inner(inner, inner_edits(ranker_ds, ranker_sha, blob, shas))
    new_raw = G.encode_inner(inner)
    new_sha = hashlib.sha256(new_raw).hexdigest()
    nb["cells"][4]["source"] = c4.replace(old_b64, base64.b64encode(new_raw).decode()).replace(BASE_FROZEN_SHA, new_sha)
    assert G.frozen_inner(nb) == inner
    meta = apply_meta(base_meta, meta_edits(ranker_ds))
    nbytes = G.source_bytes(nb)
    assert nbytes < SIZE_LIMIT, ("kernel source too large", nbytes)
    return nb, meta, dict(new_frozen_sha256=new_sha, bytes=nbytes, ch2_sha256=shas, blob_chars=len(blob))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranker-ds", default=DEFAULT_RANKER_DS)
    ap.add_argument("--ranker-sha256", default="PENDING_v1ch2")
    ap.add_argument("--out", type=Path, default=KDIR)
    ap.add_argument("--allow-pending", action="store_true")
    a = ap.parse_args()
    if a.ranker_sha256.startswith("PENDING") and not a.allow_pending:
        ap.error("ranker sha256 が PENDING（--allow-pending を付けない限り作らない）")
    base_nb = json.loads((BASE_DIR / "notebook.ipynb").read_text())
    base_meta = json.loads((BASE_DIR / "kernel-metadata.json").read_text())
    nb, meta, info = build(base_nb, base_meta, a.ranker_ds, a.ranker_sha256)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", a.out, "frozen", info["new_frozen_sha256"], "bytes", info["bytes"], "ch2", info["ch2_sha256"])


if __name__ == "__main__":
    main()
