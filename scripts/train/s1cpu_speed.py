"""#317 段 1 を Kaggle CPU で回す実行時パッチの速さと一致の測定（2026-11-30 朝 項目 5）の部品。

標準ライブラリだけで書く（numpy・pandas は関数の中で import）。`patch_cpu` はノートに 1 セルとして埋め込み、
カーネルの中で TC の `fe_v4/simulate_v1ctx.py` の写し（simulate_v1ctx_cpu.py）を作る。上流のファイルは変えない。
`speed_estimate` と `compare_cpu_t4` は結果を取ってからローカルで使う（式・関門は #317 の事前登録のとおり、結果の前に固定）。

置き換え（#317 issuecomment-7258486814 の 139・140・142 行。grep の結果、段 1 の import の中で他に要る行は無い）:
  139 行  fpnet.ModelBank / fpnet6.ModelBank の device='cuda' 2 か所 → 'cpu'
  140 行  assert bank.dtype == torch.float16 → torch.float32（CPU では autocast_dtype が float32 を返す。fp32 であることを assert で残す）
  142 行  v1engine.V1FE(..., device='cuda') → 'cpu'（model views A・B・D）
"""
import difflib
import hashlib
import math

# TC ahmedberatozer/casmi26-training-code（lastUpdated 2026-10-19）の fe_v4/simulate_v1ctx.py（#317 7258486814 と同じ）
SIM_SHA256 = "11948e1145d8691abf04a20c48ca87defe30a1678e9db8e02f8c16a297dfb030"
CPU_EDITS = (
    (b"bank = (fpnet.ModelBank(em, device='cuda') if em == ['work/fpnet_a.pt'] else fpnet6.ModelBank(em, device='cuda'))",
     b"bank = (fpnet.ModelBank(em, device='cpu') if em == ['work/fpnet_a.pt'] else fpnet6.ModelBank(em, device='cpu'))", 1),
    (b"assert bank.dtype == torch.float16, bank.dtype",
     b"assert bank.dtype == torch.float32, bank.dtype", 1),
    (b"V = v1engine.V1FE(E1, [] if a.no_ctx else MODELS_FE, [], device='cuda')",
     b"V = v1engine.V1FE(E1, [] if a.no_ctx else MODELS_FE, [], device='cpu')", 1),
)
# 置き換えの後に残る 'cuda' は 31 行の autocast_dtype の包み（lambda device='cuda'）の既定値だけ。CPU では
# 元の autocast_dtype が float32 を返し、包みは float32 をそのまま返す
CUDA_LEFT = 1
CUDA_BEFORE = 4


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def patch_cpu(src):
    """simulate_v1ctx.py のバイト列 → (CPU 版のバイト列, 記録)。各置き換えの当たる回数・変わる行の数を assert する。
    改行（CRLF）はそのまま残す。"""
    assert sha256_bytes(src) == SIM_SHA256, ("simulate_v1ctx.py sha256", sha256_bytes(src))
    assert src.count(b"'cuda'") == CUDA_BEFORE, src.count(b"'cuda'")
    out = src
    hits = []
    for old, new, n in CPU_EDITS:
        c = out.count(old)
        assert c == n, (old, c, n)
        out = out.replace(old, new)
        hits.append(c)
    assert out.count(b"'cuda'") == CUDA_LEFT, out.count(b"'cuda'")
    a = src.decode("utf-8").splitlines(keepends=True)
    b = out.decode("utf-8").splitlines(keepends=True)
    assert len(a) == len(b)
    changed = [i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert changed == [139, 140, 142], changed
    assert all(b[i - 1].endswith("\r\n") for i in changed)
    diff = [ln for ln in difflib.ndiff(a, b) if ln[:2] in ("- ", "+ ")]
    assert len(diff) == 6, len(diff)
    rec = dict(src_sha256=SIM_SHA256, out_sha256=sha256_bytes(out), hits=hits, changed_lines=changed,
               cuda_before=CUDA_BEFORE, cuda_left=CUDA_LEFT)
    return out, rec


# ---------------------------------------------------------------- 速さ（ローカルで、結果を取ってから）
KERNEL_STRUCTS = 1784                 # 版 2 の段 1 の 1 カーネル = シャード 2 本（892 + 892、#339 SHARD_PLAN の k0）
TOTAL_STRUCTS = 5350
TOTAL_QUERIES = 15701                 # 作者の記録（TC fe_v4/after_sim1x_d2.log）
SESSION_LIMIT_S = 12 * 3600           # Kaggle の 1 セッションの上限（12 h と置く）
LIMIT_FRAC = 0.8


def kernel_queries(n_structs=KERNEL_STRUCTS):
    return TOTAL_QUERIES * n_structs / TOTAL_STRUCTS


# 作者の記録（TC v1fe_sim1x/log_0.txt・after_sim1x_d2.log。sim1_trial.py の AUTHOR_* と同じ値）: シャード 0 の最初の
# 40 構造は 641 s、6 シャード合計は 36,099 シャード秒で 5,350 構造。最初の 40 構造は全体平均より重い（1 構造あたり
# 16.0 s 対 6.75 s、クエリ数も 5.0 対 2.93 / 構造）ので、1 構造あたりの外挿にはこの比を掛ける（結果の前に固定）
AUTHOR_FIRST40_S = 641.0
AUTHOR_FIRST40_STRUCTS = 40
AUTHOR_TOTAL_SHARD_S = 36099.0
KAPPA_STRUCT = (AUTHOR_TOTAL_SHARD_S / TOTAL_STRUCTS) / (AUTHOR_FIRST40_S / AUTHOR_FIRST40_STRUCTS)


def speed_estimate(report, meta):
    """事前登録の式。report = カーネルの trial_report.json、meta = rows_0_p000_meta.parquet（DataFrame）。

    s_struct = 段 1 の構造の処理の秒（done 行、打ち切りなら最後の進み具合の行）÷ 処理した構造数
    s_cand   = 同じ秒 ÷ 処理したクエリの n_cand の合計（meta が無ければ None）
    E1 = s_struct × KAPPA_STRUCT（0.421、作者の記録の最初の 40 構造の重さの補正）× 1,784
    E2 = s_cand × C（C = この測定のクエリあたりの n_cand の平均 × 15,701 × 1,784 / 5,350）
    固定 = 段 1 を起こすまでの秒（cpu_patch の step の時刻）＋（段 1 の wall − 構造の処理の秒）
    見込み = max(E1, E2) ＋ 固定 を 12 h × 0.8 と比べる。入らなければ、全 5,350 構造に要るカーネルの数も出す。
    記録だけ: 計画の式そのまま（補正なしの E1_raw = s_struct × 1,784）の見込みと判定（raw_*）。
    """
    S = report.get("summary") or {}
    sec = S.get("seconds")
    ns = S.get("structs") or 0
    out = dict(seconds=sec, structs=ns, source=S.get("source"), kappa_struct=KAPPA_STRUCT)
    if not sec or not ns:
        out.update(ok=False, reason="no_progress")
        return out
    s_struct = sec / ns
    n_cand_sum = int(meta["n_cand"].sum()) if meta is not None and len(meta) else None
    s_cand = sec / n_cand_sum if n_cand_sum else None
    mean_c = float(meta["n_cand"].mean()) if n_cand_sum else None
    c_kernel = mean_c * kernel_queries() if mean_c is not None else None
    e1 = s_struct * KAPPA_STRUCT * KERNEL_STRUCTS
    e1_raw = s_struct * KERNEL_STRUCTS
    e2 = s_cand * c_kernel if (s_cand and c_kernel) else None
    steps = {s["name"]: s["t"] for s in report.get("steps", [])}
    st1 = report.get("stage1") or {}
    fixed = float(steps.get("cpu_patch", 0.0)) + max(0.0, float(st1.get("wall_s") or 0.0) - sec)
    big = max(e1, e2) if e2 is not None else e1
    est = big + fixed
    limit = SESSION_LIMIT_S * LIMIT_FRAC
    raw = (max(e1_raw, e2) if e2 is not None else e1_raw) + fixed
    out.update(s_per_struct=s_struct, s_per_cand=s_cand, n_cand_sum=n_cand_sum, n_cand_mean=mean_c,
               c_kernel=c_kernel, e1_s=e1, e2_s=e2, fixed_s=fixed, est_s=est, est_h=est / 3600, limit_s=limit,
               ok=bool(est <= limit), raw_e1_s=e1_raw, raw_est_s=raw, raw_est_h=raw / 3600, raw_ok=bool(raw <= limit))
    if not out["ok"]:
        per = max(s_struct * KAPPA_STRUCT * TOTAL_STRUCTS, (s_cand * c_kernel * TOTAL_STRUCTS / KERNEL_STRUCTS) if e2 else 0.0)
        room = limit - fixed
        out["kernels_needed_all"] = int(math.ceil(per / room)) if room > 0 else None
    return out


# ---------------------------------------------------------------- 一致（ローカルで、試走 1 の T4 の rows と）
# 試走 1（taichiiiii/casmi26-v4b-sim1-trial v1）の rows の meta の sha256 と、その meta と spec_meta から数えた同点の群
# （配線 v2 のカーネルの中で数え直して一致: casmi_daily/pollers/out_317v2/res/out/trial_report.json の tie_list ok）
TRIAL1_META_SHA256 = "253c729adfcc27817a027398872dd59dd3cf183f65300ec181d2734b90bcb51c"
TRIAL1_NPZ_SHA256 = "f6dcfe1736ff51bb270e56f0fe154e17730498f51a3f60c26a78922c2b90c3fd"
TIED_GIDS = (11, 13, 21, 23, 25, 27, 29, 30, 32, 34, 36, 38, 81, 83, 101, 103, 115, 117, 119, 120, 122, 124,
             146, 148, 150, 152, 154)
# 候補の並びの照合に使う列（候補そのものの性質で、モデルに依存しない）。候補は質量の窓の pool ＋ 類縁からの生成
# （engine.py 210〜252 行）なので、これらがビット単位で同じなら、両方の行は同じ候補を同じ順に持つ
ID_COLS = ("mass_ppm", "n_heavy", "fp_bits", "target_mass", "is_gen", "n_cand", "n_query")
META_COLS = ("gid", "sid", "regime", "qlib", "n_query", "n_cand", "has_truth", "truth_gen", "n_gen")
RTOL = 1e-3
ATOL = 1e-3
MAX_FRAC = 0.01
TOP1_MIN = 0.95


def _diff_mask(a32, b32, rtol, atol):
    """許容の外のセル。片方だけが NaN・inf のセル、符号の違う inf も外れ。両方が同じ NaN・inf は外れにしない。"""
    import numpy as np
    a = a32.astype(np.float64)
    b = b32.astype(np.float64)
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
        bad = d > atol + rtol * np.abs(a)
    same_nf = (np.isnan(a) & np.isnan(b)) | (np.isinf(a) & (a == b))
    bad |= ~np.isfinite(d) & ~same_nf
    return bad


def align_check(ref, new):
    """同じ群・同じ候補・同じ順か。features・meta の列・qidx・y・g・形の完全一致と、ID_COLS のビット一致。"""
    import numpy as np
    r = dict(features_equal=list(map(str, ref["features"])) == list(map(str, new["features"])),
             shape=[list(ref["X"].shape), list(new["X"].shape)])
    mr, mn = ref["meta"], new["meta"]
    bad_cols = []
    if len(mr) != len(mn):
        bad_cols.append("len")
    else:
        for c in META_COLS:
            if c not in mr or c not in mn or not (mr[c].astype(str).values == mn[c].astype(str).values).all():
                bad_cols.append(c)
        if [list(map(int, q)) for q in mr["qidx"]] != [list(map(int, q)) for q in mn["qidx"]]:
            bad_cols.append("qidx")
    r["meta_diff_cols"] = bad_cols
    same_shape = ref["X"].shape == new["X"].shape
    r["y_equal"] = bool(same_shape and (ref["y"] == new["y"]).all())
    r["g_equal"] = bool(same_shape and (ref["g"] == new["g"]).all())
    id_bad = []
    if same_shape and r["features_equal"]:
        F = list(map(str, ref["features"]))
        for c in ID_COLS:
            j = F.index(c)
            if not np.array_equal(ref["X"][:, j], new["X"][:, j], equal_nan=True):
                id_bad.append(c)
    else:
        id_bad = list(ID_COLS)
    r["id_cols_not_identical"] = id_bad
    r["ok"] = bool(r["features_equal"] and same_shape and not bad_cols and r["y_equal"] and r["g_equal"] and not id_bad)
    return r


def _top1_agree(Xa, Xb, g, j):
    import numpy as np
    agree, n, near = 0, 0, 0
    for u in np.unique(g):
        m = np.flatnonzero(g == u)
        a, b = Xa[m, j], Xb[m, j]
        if not (np.isfinite(a).any() and np.isfinite(b).any()):
            continue
        ia, ib = int(np.nanargmax(a)), int(np.nanargmax(b))
        n += 1
        agree += int(ia == ib)
        s = np.sort(a[np.isfinite(a)])[::-1]
        near += int(len(s) > 1 and s[0] - s[1] <= ATOL + RTOL * abs(s[0]))
    return dict(n_groups=n, n_agree=agree, frac=(agree / n) if n else None, n_groups_top2_within_tol_ref=near)


def compare_cpu_t4(ref, new, tied_gids=TIED_GIDS, rtol=RTOL, atol=ATOL, max_frac=MAX_FRAC, top1_min=TOP1_MIN):
    """事前登録の一致の関門。ref = 試走 1（T4 fp16）、new = CPU fp32。dict(X, y, g, features, meta)。

    並び: align_check が通らなければ比べられない（判定は外れ）。同点の群（tied_gids）は分けて数え、判定に使わない。
    同点の無い群で (i) 94 列それぞれ、許容の外の値の割合 ≤ max_frac、(ii) 群の中の fz の 1 位の一致 ≥ top1_min。
    """
    import numpy as np
    out = dict(rtol=rtol, atol=atol, max_frac=max_frac, top1_min=top1_min, align=align_check(ref, new))
    if not out["align"]["ok"]:
        out.update(ok=False, reason="not_aligned")
        return out
    F = list(map(str, ref["features"]))
    g = np.asarray(ref["g"])
    tied = np.isin(g, np.array(sorted(tied_gids), dtype=g.dtype))
    bad = _diff_mask(ref["X"], new["X"], rtol, atol)
    out["X_nonfinite"] = dict(ref=int((~np.isfinite(ref["X"])).sum()), new=int((~np.isfinite(new["X"])).sum()))
    res = {}
    for name, rows in (("untied", ~tied), ("tied", tied)):
        b = bad[rows]
        frac = b.mean(0) if rows.any() else np.zeros(len(F))
        res[name] = dict(n_groups=int(len(np.unique(g[rows]))), n_rows=int(rows.sum()),
                         n_cells_out=int(b.sum()),
                         frac_by_col={F[j]: float(frac[j]) for j in range(len(F)) if frac[j] > 0},
                         max_frac=float(frac.max()) if len(F) else 0.0,
                         cols_over=[F[j] for j in range(len(F)) if frac[j] > max_frac],
                         top1_fz=_top1_agree(ref["X"][rows], new["X"][rows], g[rows], F.index("fz")),
                         bit_identical=bool((ref["X"][rows] == new["X"][rows]).all()))
    out.update(res)
    u = res["untied"]
    j1 = not u["cols_over"]
    j2 = u["top1_fz"]["frac"] is not None and u["top1_fz"]["frac"] >= top1_min
    out["judge"] = dict(i_cols_frac_le_max=bool(j1), ii_top1_fz_ge_min=bool(j2))
    out["ok"] = bool(j1 and j2)
    return out


def load_rows(npz_path, meta_path):
    import numpy as np
    import pandas as pd
    with np.load(npz_path, allow_pickle=True) as z:
        d = dict(X=z["X"], y=z["y"], g=z["g"], features=list(z["features"]))
    d["meta"] = pd.read_parquet(meta_path)
    return d


def decide(speed, agree):
    """判定: 両方が入れば版 2 の段 1 は CPU、片方でも外れれば GPU のまま。"""
    s_ok = bool(speed.get("ok"))
    a_ok = bool(agree.get("ok"))
    return dict(speed_ok=s_ok, agree_ok=a_ok,
                route="cpu" if (s_ok and a_ok) else "gpu",
                text=("版 2 の段 1 は CPU で回す（シャードの数は外挿から決める）" if (s_ok and a_ok)
                      else "GPU のまま（来週の優先順で入らなければ版 2 は未完）"))
