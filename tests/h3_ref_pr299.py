"""PR #299 の main（3f5a864）の aggregate_records・CountTable・SetCounts の写し（#296 の直しの旧 対 新の一致のテスト用）。
値の基準なので変えない。scripts/features/fragment_stats.py の 223〜357 行目をそのまま写した。"""
import numpy as np

FID_BITS = 40
ALPHA = 1e-4
BETA = 0.0025


def aggregate_records(struct, env, bins, hashes):
    """記録（1 行 = 1 ピーク）の同じ (構造, env, bin, hash) を数にまとめる。戻り値 (struct, env, bin, hash, 数)、
    (構造, env, bin, hash) の昇順。"""
    s = np.asarray(struct, np.int64)
    e = np.asarray(env, np.int64)
    b = np.asarray(bins, np.int64)
    h = np.asarray(hashes, np.int64)
    if len(s) == 0:
        z = np.zeros(0, np.int64)
        return z, z, z, z, z
    o = np.lexsort((h, b, e, s))
    s, e, b, h = s[o], e[o], b[o], h[o]
    first = np.ones(len(s), bool)
    first[1:] = (s[1:] != s[:-1]) | (e[1:] != e[:-1]) | (b[1:] != b[:-1]) | (h[1:] != h[:-1])
    idx = np.flatnonzero(first)
    cnt = np.diff(np.append(idx, len(s)))
    return s[idx], e[idx], b[idx], h[idx], cnt.astype(np.int64)


def vocab_ids(vocab: np.ndarray, hashes: np.ndarray) -> np.ndarray:
    """名前の hash → 番号（vocab = 昇順の hash の一覧）。一覧に無ければ −1。"""
    hashes = np.asarray(hashes, np.int64)
    if len(vocab) == 0:
        return np.full(len(hashes), -1, np.int64)
    i = np.clip(np.searchsorted(vocab, hashes), 0, len(vocab) - 1)
    return np.where(vocab[i] == hashes, i, -1).astype(np.int64)


class CountTable:
    """寄与の記録 (構造, enveda 系の行か, 鍵, 数)。for_set(keep) で使う寄与だけの表を作る。"""

    def __init__(self, struct: np.ndarray, env: np.ndarray, key: np.ndarray, cnt: np.ndarray):
        self.struct = np.asarray(struct, np.int64)
        self.env = np.asarray(env, bool)
        self.key = np.asarray(key, np.int64)
        self.cnt = np.asarray(cnt, np.int64)
        o = np.argsort(self.struct, kind="stable")
        self._by_struct_order = o
        self._s_sorted = self.struct[o]

    @staticmethod
    def from_rows(rows):
        """rows: (構造, env, 鍵) の並び（1 行 = 1 ピーク）。同じ (構造, env, 鍵) を数にまとめる。"""
        if not rows:
            z = np.zeros(0, np.int64)
            return CountTable(z, z.astype(bool), z, z)
        a = np.array(rows, dtype=np.int64)
        u, c = np.unique(a, axis=0, return_counts=True)
        return CountTable(u[:, 0], u[:, 1].astype(bool), u[:, 2], c)

    @staticmethod
    def from_hashed(struct, env, bins, hashes, cnt):
        """aggregate_records の結果（塊をつないだもの、同じ組は 1 行）から表を作る。戻り値 (CountTable, vocab)。
        vocab = 記録に出る名前の hash の昇順、鍵 = (bin << FID_BITS) | vocab の番号。"""
        hashes = np.asarray(hashes, np.int64)
        vocab = np.unique(hashes)
        if len(vocab) >= (1 << FID_BITS):
            raise ValueError("名前の数が FID_BITS を超える")
        bins = np.asarray(bins, np.int64)
        if len(bins) and (bins.min() < 0 or bins.max() >= (1 << (62 - FID_BITS))):
            raise ValueError("bin が鍵の範囲の外")
        fid = np.searchsorted(vocab, hashes).astype(np.int64)
        return CountTable(struct, np.asarray(env).astype(bool), (bins << FID_BITS) | fid, cnt), vocab

    def records_of(self, structs) -> np.ndarray:
        """構造の番号の集合の記録の位置。"""
        if len(structs) == 0:
            return np.zeros(0, np.int64)
        s = np.asarray(sorted(set(int(x) for x in structs)), np.int64)
        lo = np.searchsorted(self._s_sorted, s, "left")
        hi = np.searchsorted(self._s_sorted, s, "right")
        return np.concatenate([self._by_struct_order[a:b] for a, b in zip(lo, hi)]) if len(s) else np.zeros(0, np.int64)

    def for_set(self, keep: np.ndarray) -> "SetCounts":
        return SetCounts(self, np.asarray(keep, bool))


class SetCounts:
    """1 つの集合で使う数（除外の後）。own(構造) で候補自身の分を引いた値を引ける。"""

    def __init__(self, table: CountTable, keep: np.ndarray):
        self.t, self.keep = table, keep
        k, c = table.key[keep], table.cnt[keep]
        self.ukey, inv = np.unique(k, return_inverse=True)
        self.N = np.bincount(inv, weights=c, minlength=len(self.ukey)).astype(np.int64) if len(k) else np.zeros(0, np.int64)
        b = self.ukey >> FID_BITS
        self.ubin, binv = np.unique(b, return_inverse=True)
        self.S = np.bincount(binv, weights=self.N, minlength=len(self.ubin)).astype(np.int64) if len(b) else np.zeros(0, np.int64)
        self.nF = np.bincount(binv, minlength=len(self.ubin)).astype(np.int64) if len(b) else np.zeros(0, np.int64)

    @staticmethod
    def _look(keys_sorted, vals, q):
        if len(keys_sorted) == 0:
            return np.zeros(len(q), np.int64)
        i = np.clip(np.searchsorted(keys_sorted, q), 0, len(keys_sorted) - 1)
        return np.where(keys_sorted[i] == q, vals[i], 0)

    def own(self, structs):
        """候補自身の構造の、除外の後に残る寄与: (鍵の昇順, 数)。"""
        r = self.t.records_of(structs)
        r = r[self.keep[r]]
        if len(r) == 0:
            z = np.zeros(0, np.int64)
            return z, z
        u, inv = np.unique(self.t.key[r], return_inverse=True)
        return u, np.bincount(inv, weights=self.t.cnt[r]).astype(np.int64)

    def theta_peaks(self, bins: np.ndarray, peak: np.ndarray, keys: np.ndarray, own=None):
        """ピークごとの log θ と「見た」か。bins: (npk,) 問い合わせの bin、peak・keys: 合った (ピーク, 鍵) の組。"""
        npk = len(bins)
        S = self._look(self.ubin, self.S, bins)
        nF = self._look(self.ubin, self.nF, bins)
        Nm = self._look(self.ukey, self.N, keys)
        if own is not None and len(own[0]):
            ok_, oc = own
            on = self._look(ok_, oc, keys)
            Nm = Nm - on
            # bin ごとの自身の分: S から引き、0 になった断片の数を nF から引く
            ob = ok_ >> FID_BITS
            obu, oinv = np.unique(ob, return_inverse=True)
            s_own = np.bincount(oinv, weights=oc).astype(np.int64)
            full = self._look(self.ukey, self.N, ok_)
            z_own = np.bincount(oinv, weights=(full - oc == 0).astype(np.int64)).astype(np.int64)
            S = S - self._look(obu, s_own, bins)
            nF = nF - self._look(obu, z_own, bins)
        if np.any(Nm < 0) or np.any(S < 0) or np.any(nF < 0):
            raise AssertionError("own-out の後に負の数")
        best = np.full(npk, -1, np.int64)                 # −1 = 合う断片なし（⊥）
        if len(peak):
            np.maximum.at(best, peak, Nm)
        matched = best >= 0
        bN = np.maximum(best, 0)
        den = S + ALPHA * nF + BETA
        th = np.where(matched, (bN + ALPHA) / (den + ALPHA * (matched & (bN == 0))), BETA / den)
        return np.log(th), matched & (bN >= 1)
