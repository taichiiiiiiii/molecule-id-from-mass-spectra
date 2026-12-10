"""#387 (c): 版 1 の提出ノートに CH2 の候補源（#369 で adopt）を差し込むラッパー。

事前登録 issuecomment-7415162791 (c) のとおり:
  - 凍結の内側セル 37 で `V = v1engine.V1FE(E, ...)` の後（= `hooks_v1.install(E)` が `E.generate` を記録つきの
    `generate_rec` に置き換えた後）に `install_ch2(E, ch2_edit, chem, fragmod)` を呼ぶ
  - 包んだ `E.generate` は、元の `generate_rec(analogs, target, exclude_keys)` の出力の list を書き換えず、
    新しい list（元の出力 ＋ CH2 の候補）を作って返し、`E._last_gen` にも同じ新しい list を入れ直す
    （V1FE.context が `_last_gen` から parent_gen・combo_gen・raw_gen・gen_order を作るため。二重に足さない）
  - 生成の規則は #369 3b のまま。本体は workspace の `pollers/c3stage3/stage3_ch2.py`
    （sha256 5d8011592aa6513859bd19d8a70b3c1b268698ed13958a8bcc81a76c651737bc）の
    `parents_of`・`exclude_parts`・`gen_ch2` を写した。変えたのは次の 2 点だけで、規則は同じ:
      (1) `gen_ch2` の本体を `gen_ch2_from(rv, target, win_keys, ...)` に分けた。窓の key（exclude_keys の窓の部分）を
          引数で受け取る。`gen_ch2` は `exclude_parts` で窓の key を作ってから `gen_ch2_from` を呼ぶ（CV と同じ呼び方）。
          ラッパーは engine.run が `generate` に渡した exclude_keys をそのまま窓の key に使う
          （CV では run_arm が「engine が渡した exclude_keys == exclude_parts の窓の部分」を全照会で assert した。3f (3)）
      (2) `numpy` を `sys.modules['numpy']` ではなく import で読む
  - 欄: pid −1（Engine.candidates が付ける）・chan 2（V1FE.context が付ける）・combo None・raw None・steps 1・
    sim = 親の an_sim・tan = 親との Tanimoto・frags = fragmod.fragments_for_smiles・parent = 親の sid。derlog に足さない
  - 上限: 親あたり 60・照会あたり 150（EngineCfg の gen_max_per_parent・gen_max_total と同じ値であることを assert）

開示（CV との違い、記録だけ）: CV（run2）は ctx に保存した an_sim（float32 に丸めた値）で親を選んだ。提出では
engine の analogs の値（丸める前）で選ぶ。gen_min_sim のちょうど境目の analog だけで違いうる（既存の生成
generate_rec も同じ値で親を選ぶので、提出の中では既存の生成と CH2 の親の規則はそろう）。

このモジュールは numpy 以外を import しない（chem・fragmod・ch2_edit は呼ぶ側が渡す）。凍結の内側に埋め込む形は
生成器（次の段）で決める。
"""
import time

import numpy as np

CH2_EDIT_SHA256 = "d687d0678743afa110e2c0957e4e4fe8edf020cda22a54c6bdf0921c3aa376c5"
STAGE3_CH2_SHA256 = "5d8011592aa6513859bd19d8a70b3c1b268698ed13958a8bcc81a76c651737bc"  # 写しの元（workspace）
REC_FIELDS = ("an_sid", "an_sim", "key_gen")                 # 3b: 生成関数が読む rec の欄はこの 3 つだけ
CAP_PARENT, CAP_TOTAL = 60, 150                              # == EngineCfg gen_max_per_parent / gen_max_total（assert）


# ----------------------------------------------------------------------------------- stage3_ch2.py からの写し
def parents_of(rv, cfg):
    out = []
    for s, v in zip(rv['an_sid'], rv['an_sim']):
        if v >= cfg.gen_min_sim:
            out.append(int(s))
            if len(out) == cfg.gen_n_analog:
                break
    return out


def exclude_parts(rv, target, drop_pid, P, cfg):
    """exclude_keys = 窓の key（engine.run 248〜251 行: ppm_win、fallback なし、drop_pid ≥ 0 ならその pid を外す）
    ＋ 既存の生成の key（rec['key_gen']）。戻り値 (窓の部分, 既存の生成の部分, ppm_win の窓が空か)。"""
    win0 = P.window(target, cfg.ppm_win)
    win = win0[win0 != drop_pid] if drop_pid >= 0 else win0
    return set(P.key[c] for c in win), set(rv['key_gen']), bool(len(win0) == 0)


def gen_ch2_from(rv, target, win_keys, P, cfg, ch2, L, train_fp, chem, fragmod):
    """stage3_ch2.gen_ch2 の本体（窓の key を引数で受け取る）。CH2 の編集（ch2.ch2_edits）で親
    （an_sim ≥ gen_min_sim の先頭 gen_n_analog）から作る新しい候補。受け入れの順は Engine.generate と同じ
    （標準化 → key が未見 → 質量の窓 → 指紋）、上限は親あたり 60・照会あたり 150。正解のラベルは引数に無い。
    戻り値 (new, info)。new の各要素は Engine.candidates が読む欄 + kind。"""
    assert set(rv) == set(REC_FIELDS), sorted(rv)            # 3f (5)
    tol = max(cfg.gen_tol_da, target * cfg.ppm_win * 1e-6)
    seen = set(win_keys) | set(rv['key_gen'])
    an_sid = [int(s) for s in rv['an_sid']]
    out = []; n_prod = 0
    pars = parents_of(rv, cfg)
    for psid in pars:
        pfp = np.unpackbits(train_fp[psid])[:P.nbits].astype(np.float32)
        psim = float(rv['an_sim'][an_sid.index(psid)])
        n_par = 0
        for kind, s in ch2.ch2_edits(L.struct_smiles[psid]):
            n_prod += 1
            std = chem.standardize_smiles(s)
            if std is None:
                continue
            k = chem.score_key(std)
            if k is None:
                continue
            p = chem.mol_props(std)
            if p is None or abs(p[1] - target) > tol:
                continue
            if k in seen or n_par >= CAP_PARENT or len(out) >= CAP_TOTAL:
                continue
            fp = chem.raw_fingerprint(std)
            if fp is None:
                continue
            fp = fp[P.bits].astype(np.float32)
            inter = float((fp * pfp).sum()); tan = inter / (fp.sum() + pfp.sum() - inter + 1e-9)
            seen.add(k); n_par += 1
            out.append(dict(smiles=std, key=k, formula=p[0], mass=p[1], n_heavy=p[2], fp=fp,
                            frags=fragmod.fragments_for_smiles(std), sim=psim, steps=1, tan=tan, parent=psid,
                            kind=kind, combo=None, raw=None))
    return out, dict(n_par=len(pars), n_prod=n_prod, n_new=len(out))


def gen_ch2(rv, target, drop_pid, P, cfg, ch2, L, train_fp, chem, fragmod):
    """stage3_ch2.gen_ch2 と同じ呼び方（CV の模擬: 窓は exclude_parts で作る）。戻り値 (new, info)。"""
    wk, _gk, fb = exclude_parts(rv, target, drop_pid, P, cfg)
    new, info = gen_ch2_from(rv, target, wk, P, cfg, ch2, L, train_fp, chem, fragmod)
    info['win_empty_fallback'] = fb
    return new, info


# ----------------------------------------------------------------------------------- 提出のラッパー
def install_ch2(E, ch2, chem, fragmod):
    """`hooks_v1.install(E)` の後に呼ぶ。`E.generate`（= generate_rec）を包み、CH2 の候補を後ろに足す。
    戻り値は集計の dict（calls・queries_added・n_new・secs。OWN_CH2 の行に使う）。"""
    cfg = E.cfg
    assert (cfg.gen_max_per_parent, cfg.gen_max_total) == (CAP_PARENT, CAP_TOTAL), \
        (cfg.gen_max_per_parent, cfg.gen_max_total)
    assert getattr(E.generate, '__name__', '') == 'generate_rec', \
        ('install_ch2 must wrap hooks_v1.generate_rec', getattr(E.generate, '__name__', None))
    orig = E.generate
    stats = dict(calls=0, queries_added=0, n_new=0, secs=0.0)

    def generate_ch2(analogs, target, exclude_keys):
        base = orig(analogs, target, exclude_keys)
        t0 = time.time()
        rv = dict(an_sid=[a[0] for a in analogs], an_sim=[a[1] for a in analogs], key_gen=[g['key'] for g in base])
        new, _info = gen_ch2_from(rv, float(target), set(exclude_keys), E.pool, cfg, ch2, E.L, E.train_fp,
                                  chem, fragmod)
        out = list(base) + new                               # 元の list は書き換えない
        E._last_gen = out
        E._ch2_last_keys = [g['key'] for g in new]           # #387 (a) の記録の段が CH2 の印に読む（戻り値は変えない）
        stats['calls'] += 1; stats['n_new'] += len(new); stats['queries_added'] += int(len(new) > 0)
        stats['secs'] += time.time() - t0
        return out

    generate_ch2.ch2_orig = orig
    E.generate = generate_ch2
    return stats
