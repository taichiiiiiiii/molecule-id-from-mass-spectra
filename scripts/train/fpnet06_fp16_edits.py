"""TC scripts/06_train_fpnet.py を fp16 autocast ＋ GradScaler で回す写しを作る編集（Issue #317 版 1a、11/29 14:5x の決定）。

T4（sm_75）は bf16 のテンソルコアを持たず、06 の bf16 autocast（62 行）は 0.345 it/s だった（#317 7250001838）。
精度の型を変えるのは T4 で回すための環境の変更で、ほかのレシピの値（step・bs・lr・wd・EMA・merge_p・warm・seed）は
変えない。EMA・lr の scheduler の呼び方も変えない。

このファイルは標準ライブラリだけを使い、カーネルの中では本文の文字列を exec する（生成器が sha256 を report に書く）。
FPNet 版 2（#315）の fp16 版も同じファイルを使うので、編集を変えるときはテストの sha256 の固定も直す。

編集（old, new, count）: 各 old は 06 の本文にちょうど count 回当たること、各編集は 1 行の中で閉じ（改行を足さない、
CRLF はそのまま）、変わる行の数が編集の数と同じであることを assert する。
  1. bf16 autocast → fp16 autocast
  2. AdamW の行の後ろに GradScaler の生成と、記録用の変数（飛ばした step の数、scale の最小）
  3. loss.backward() → scaler.scale(loss).backward()
  4. clip の前に scaler.unscale_(opt)
  5. opt.step() → scaler.step(opt); scaler.update()。scale が下がった step を「飛ばされた step」と数える
     （GradScaler は inf/NaN の勾配のとき optimizer の step を飛ばし、scale を backoff 0.5 倍にする）
  6. 200 step ごとの記録の後に `FP16 step …` の行（scale、scale の最小、飛ばした数）
  7. 最後の `done; best` の前に `FP16 final …` の行
06 の「non-finite loss, skip」（loss が非有限のとき backward の前に continue）はそのまま残る。数は RUNNER が数える。
"""

OLD_AUTOCAST = "with torch.autocast('cuda', dtype=torch.bfloat16):"
OLD_OPT = "opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05, betas=(0.9, 0.98))"
OLD_CLIP = "torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)"
OLD_ACC = "            acc = dict(bce=0.0, ctr=0.0, top1=0.0, el=0.0, n=0)"
OLD_DONE = "    print('done; best', best, flush=True)"
FP16_LOG = "{scaler.get_scale()} scale_min {fp16_scale_min} skipped {fp16_skip}', flush=True)"

FP16_EDITS = [
    (OLD_AUTOCAST, "with torch.autocast('cuda', dtype=torch.float16):", 1),
    (OLD_OPT, OLD_OPT + "; scaler = torch.amp.GradScaler('cuda'); fp16_skip = 0; fp16_scale_min = float('inf')", 1),
    ("loss.backward()", "scaler.scale(loss).backward()", 1),
    (OLD_CLIP, "scaler.unscale_(opt); " + OLD_CLIP, 1),
    ("opt.step()", "_s0 = scaler.get_scale(); scaler.step(opt); scaler.update(); _s1 = scaler.get_scale(); "
                   "fp16_skip += int(_s1 < _s0); fp16_scale_min = min(fp16_scale_min, _s1)", 1),
    (OLD_ACC, "            print(f'FP16 step {step} scale " + FP16_LOG + "; " + OLD_ACC.lstrip(), 1),
    (OLD_DONE, "    print(f'FP16 final scale " + FP16_LOG + "; " + OLD_DONE.lstrip(), 1),
]


def make_fp16_copy(text):
    """06 の本文 → (写しの本文, 差分の情報)。各編集がちょうど count 回当たり、変わる行が編集の数と同じことを assert。"""
    new = text
    for old, rep, n in FP16_EDITS:
        assert "\n" not in old and "\n" not in rep, ("編集は 1 行の中で閉じる", old)
        c = new.count(old)
        assert c == n, ("fp16 edit count", old, c, n)
        new = new.replace(old, rep)
    a, b = text.splitlines(keepends=True), new.splitlines(keepends=True)
    assert len(a) == len(b), (len(a), len(b))
    changed = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(changed) == len(FP16_EDITS), changed
    for i in changed:
        assert a[i][len(a[i].rstrip("\r\n")):] == b[i][len(b[i].rstrip("\r\n")):], ("行末が変わった", i)
    return new, dict(n_lines=len(a), changed=[dict(line_no=i + 1, old=a[i].rstrip("\r\n"), new=b[i].rstrip("\r\n"))
                                              for i in changed])
