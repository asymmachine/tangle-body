# -*- coding: utf-8 -*-
"""摸索：全部電機自己亂動，只記關節角度與電機收線長度，學出「收線長度 = f(關節角度)」，微分就是力臂。不用任何走線資訊。"""
import numpy as np
from tasks import mid, smooth
from control import Controller


KT, KD = 1.5, 30.


def keep_taut(P, want):
    """電機本地的拉力迴路：線一鬆就快收，不依賴走線。"""
    e = want - P.read_T(); return (want + KT * e + P.p["gear"] * P.F * np.tanh(e / (.04 * P.F)) - KD * P.mass * P.v) * ~P.dead


class LearnedMap:
    """每條線先挑出「從哪塊骨頭拉到哪塊骨頭」，再只用這幾個關節擬合三次多項式。沒動過的關節保持「不知道」（力臂 0）。"""
    bic, least = .08, .0003                                       # 挑線段時每多一個關節的門檻；貢獻小於 0.3 mm 力臂的關節拿掉
    PR = (1., .03, .01, .005, .005)                                  # 先驗：常數 1 m；力臂 0 ± 3 cm；每弧度變化約 1 cm

    def __init__(s, P, sig=1e-3, dsig=3e-4, gap=10):
        s.c, _ = mid(P); s.nj, s.nl, s.gap, s.sig, s.dsig = P.nj, P.nl, gap, sig, dsig; s.segs = s.segments(P.sk.names); s.data = []; s.idx = [np.zeros(0, int)] * P.nl; s.W = [None] * P.nl; s.cross = np.zeros((P.nl, P.nj))

    def add(s, Q, X, T): s.data.append((Q, X, T < .006))             # T：拉力佔最大力的比例。線鬆掉時收線長度不代表關節位置，丟掉

    @staticmethod
    def terms(n):
        i, j = np.where(np.triu(np.ones((n, n)))); a, b = np.where(~np.eye(n, dtype=bool)); return i, j, a, b

    def phi(s, z):
        i, j, a, b = s.terms(z.shape[1]); return np.concatenate([np.ones((len(z), 1)), z, z[:, i] * z[:, j], z ** 3, z[:, a] ** 2 * z[:, b]], 1)

    def segments(s, names):
        """骨架已知：一條線從這塊骨頭拉到那塊骨頭，必定經過中間所有關節。列出所有可能的「從哪到哪」。"""
        f = lambda *k: [i for i, n in enumerate(names) if n.startswith(k)]; trunk = [0, 1, 2]; out = []
        for side in (0, 1):
            on = lambda ix: [i for i in ix if names[i].endswith("_l") == bool(side)]
            leg = [trunk] + [on(f(k)) for k in ("hip", "knee", "ankle", "subtalar", "mtp")]; arm = [trunk] + [on(f(*k)) for k in (("elv_angle", "shoulder"), ("elbow",), ("pro_sup",), ("deviation", "flexion"))]
            digits = [[on(f("cmc")), on(f("mp_")), on(f("ip_"))]] + [[on(f(f"mcp{d}")), on(f(f"pm{d}")), on(f(f"md{d}"))] for d in "2345"]
            for c in [leg, arm] + [arm + d for d in digits]: out += [tuple(sorted(sum(c[a:b], []))) for a in range(len(c)) for b in range(a + 1, len(c) + 1)]
        return list(dict.fromkeys(out))

    def pick(s, DZ, DX):
        """在 0.1 秒內的變化量上，每條線挑最能解釋的一段（含每個關節的平方項）；多一個關節要多解釋約 8% 才划算。"""
        n = s.nj; G = DZ.T @ DZ; H = DZ.T @ DX; yy = (DX ** 2).sum(0); best = np.full(s.nl, np.inf); own = np.zeros(s.nl, int); floor = len(DZ) * (3e-5) ** 2; pen = np.r_[np.full(n, (3e-4 / .03) ** 2), np.full(n, (3e-4 / .01) ** 2)]
        for k, c in enumerate(s.segs): ix = np.r_[c, np.array(c) + n]; W = np.linalg.solve(G[np.ix_(ix, ix)] + np.diag(pen[ix]), H[ix]); v = np.log(yy - (W * H[ix]).sum(0) + floor) + s.bic * len(c); m = v < best; best[m] = v[m]; own[m] = k
        return [np.array(s.segs[k]) for k in own]

    def fit(s, new=6000):
        Q, X, bad = [np.concatenate(v) for v in zip(*s.data)]; g = s.gap
        if len(Q) > new: k = len(Q) // new + 1; Q, X, bad, g = Q[::k], X[::k], bad[::k], max(1, g // k)
        Z = Q - s.c; Y = X.copy(); ar = np.arange(len(X))
        for l in np.where(bad.any(0))[0]: Y[:, l] = np.interp(ar, ar[~bad[:, l]], X[~bad[:, l], l]) if (~bad[:, l]).any() else 0          # 只在挑關節時補上鬆線的空缺
        F2 = np.c_[Z, Z ** 2]; seg = s.pick(F2[g:] - F2[:-g], Y[g:] - Y[:-g]); s.err = np.zeros(s.nl)
        for l in range(s.nl):
            x = X[:, l]; ok = ~bad[:, l]; d = ok[g:] & ok[:-g]
            if d.sum() < 100: continue
            dx = x[g:] - x[:-g]; idx = seg[l]
            for it in range(5):
                if not len(idx): break
                n = len(idx); F = s.phi(Z[:, idx]); m = F.shape[1]; i, j, a, b = s.terms(n); pen = np.diag(1 / np.repeat(s.PR, (1, n, len(i), n, len(a))) ** 2); d = ok[g:] & ok[:-g]
                A = np.concatenate([F[ok] / s.sig, (F[g:] - F[:-g])[d] / s.dsig]); W = np.linalg.solve(A.T @ A + pen, A.T @ np.r_[x[ok] / s.sig, dx[d] / s.dsig]); r = np.abs(x - F @ W); ok = ~bad[:, l] & (r < np.clip(4 * np.median(r[ok]), 2e-4, .01)); s.err[l] = np.median(r[ok])
                if it in (1, 3):                                    # 貢獻太小的關節拿掉
                    use = np.array([np.sqrt(((s.dz(Z[::40, idx], k) @ W) ** 2).mean()) for k in range(n)]) > s.least
                    if not use.all(): idx = idx[use]
            s.idx[l] = idx; s.W[l] = W if len(idx) else None
        s.cross[:] = 0
        for l in range(s.nl): s.cross[l, s.idx[l]] = 1
        s._pack(); return s

    def dz(s, z, k):
        n = z.shape[1]; i, j, a, b = s.terms(n); o = np.zeros((len(z), 1 + n + len(i) + n + len(a))); o[:, 1 + k] = 1; p = 1 + n; o[:, p:p + len(i)] = (i == k) * z[:, j] + (j == k) * z[:, i]; p += len(i); o[:, p + k] = 3 * z[:, k] ** 2; p += n; o[:, p:] = (a == k) * 2 * z[:, a] * z[:, b] + (b == k) * z[:, a] ** 2; return o

    def _pack(s):
        """同樣關節數的線放在一起算，控制時才夠快。"""
        s.groups = []
        for n in sorted({len(i) for i in s.idx} - {0}): L = np.array([l for l in range(s.nl) if len(s.idx[l]) == n]); s.groups.append((n, L, np.array([s.idx[l] for l in L]), np.array([s.W[l] for l in L])))

    def __call__(s, q):
        z = q - s.c; x = np.zeros(s.nl); R = np.zeros((s.nj, s.nl))
        for n, L, I, W in s.groups:
            y = z[I]; x[L] = (s.phi(y) * W).sum(1)
            for k in range(n): R[I[:, k], L] = (s.dz(y, k) * W).sum(1)
        return x, R


def explore(P, L, seconds=60., seed=0, first=25., gains=None, amp=.5, refit=5., grow=1.3, dbg=None):
    """連續一段摸索，中途不重置。前 first 秒只是亂拉；之後用剛學到的走線去夠隨機目標，同時繼續疊加亂動（越來越小），每 refit 秒重學一次。"""
    g = np.random.default_rng([seed, 11]); c, a = mid(P); lo, hi = P.sk.range.T; a = np.where(P.sk.hand, .3 * (hi - lo), a) * grow; P.reset(P.q0); C = None; Q, X, S, E = [], [], [], []; t1 = 0.; goal = None; h = .004; n = round(h / P.dt)
    a1, a2 = 1 - np.exp(-2 * np.pi * np.array([5., .2]) * h); fast, slow = np.zeros((2, P.nl)); n1, n2 = np.sqrt(a1 / (2 - a1)), np.sqrt(a2 / (2 - a2)); r = None
    for i in range(round(seconds / P.dt)):
        t = i * P.dt; late = (t - first) / (seconds - first)
        if i % n == 0: fast += a1 * (g.standard_normal(P.nl) - fast); slow += a2 * (g.standard_normal(P.nl) - slow); u = np.maximum(0, fast / n1 + slow / n2 - 1)
        if late < 0:
            if i % 2 == 0: want = P.F * np.maximum(amp * u, .06); P.ucmd = keep_taut(P, want)      # 沒被點到的電機也保持輕輕拉緊
        else:
            if (i - round(first / P.dt)) % round(refit / P.dt) == 0:
                L.add(np.array(Q), np.array(X), np.array(S)); Q, X, S = [], [], []; L.fit(3000)
                if C is None: C = Controller(P, L, gains); C.i = 0; i0 = i
                if dbg: dbg(t, E)
            if t >= t1: q0 = P.read_q() if goal is None else goal; big = min(1., .3 + 1.4 * late); goal = np.clip(c + a * big * g.uniform(-1, 1, P.nj), lo, hi); t0, dur = t, g.uniform(.8, 2.); t1 = t + dur
            if (i - i0) % C.n == 0: v = (t - t0) / dur; r = (q0 + (goal - q0) * smooth(v), (goal - q0) * 30 * v * v * (1 - v) ** 2 / dur, (goal - q0) * (60 * v - 180 * v * v + 120 * v ** 3) / dur ** 2); C.dither = amp * max(.05, .5 * (1 - 1.5 * late)) * u * P.F
            C.step(r)
            if i % 200 == 0: E.append(np.sqrt(((P.q - r[0])[~P.sk.hand] ** 2).mean()))
        P.step()
        if not np.isfinite(P.d.qpos).all(): return None
        if i % 20 == 0 and t > .3: Q.append(P.read_q()); T = P.read_T(); X.append(P.x - T / P.k); S.append(T / P.F)
    L.add(np.array(Q), np.array(X), np.array(S)); L.fit(); return np.degrees(E)


def guided(P, L, seconds=40., seed=0, tension=.06, grow=1.3):
    """有人扶著四肢慢慢擺弄一遍（外力帶動關節走隨機姿勢），電機只負責保持輕輕拉緊並記錄收線長度。"""
    g = np.random.default_rng([seed, 12]); c, a = mid(P); lo, hi = P.sk.range.T; a = np.where(P.sk.hand, .3 * (hi - lo), a) * grow; C = Controller(P, L); Q, X, S = [], [], []; goal = c.copy(); t1 = 0.; P.reset(c); D = lambda q: P.sk.full(q)[1]
    for i in range(round(seconds / P.dt)):
        t = i * P.dt
        if t >= t1: q0 = goal; goal = np.clip(c + a * g.uniform(-1, 1, P.nj), lo, hi); t0, dur = t, g.uniform(.5, 1.); t1 = t + dur
        if i % 8 == 0: v = np.clip((t - t0) / dur, 0, 1); r = q0 + (goal - q0) * smooth(v); dr = (goal - q0) * 30 * v * v * (1 - v) ** 2 / dur; M, bias = C.dyn(P.q, dr); M += np.diag(np.where(P.sk.hand, 1e-3, .05)); P.ext = np.zeros(P.m.nv)
        if i % 8 == 0: hold = M, bias, r, dr
        M, bias, r, dr = hold; P.ext[P.sk.ind] = bias + (M + .3 * np.diag(np.diag(M))) @ (900 * (r - P.q) + 60 * (dr - P.d.qvel[P.sk.ind]))
        if i % 2 == 0: want = P.F * tension; P.ucmd = keep_taut(P, want)
        P.step()
        if not np.isfinite(P.d.qpos).all(): return None
        if i % 20 == 0 and t > .3: T = P.read_T(); Q.append(P.read_q()); X.append(P.x - T / P.k); S.append(T / P.F)
    P.ext = 0.; L.add(np.array(Q), np.array(X), np.array(S)); L.fit(); return np.zeros(1)
