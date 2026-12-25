# -*- coding: utf-8 -*-
"""
計畫外加做：亂長之後「試錯重長」。從全亂出發，不參考人體原來的走線；哪個關節拉不動，就從經過它、又派不上用場的線裡隨機挑幾條，附著點重抽一次；變好就留下，變差就退回。
只用隨機姿勢檢查力氣夠不夠（不用測試動作）。回傳每條線重抽了幾次。
"""
import numpy as np
from body import *
from control import Controller, TrueMap
from tasks import mid
from theory import short


def regrow(seed, tries=900, margin=1.3, top=.8, poses=20, verbose=False):
    h, act, F, paths = human(); P = Plant("full", seed); tm = TrueMap(P); m = tm.m; g = np.random.default_rng([seed, 77]); used = np.unique(h.wrap_objid[h.wrap_type == mujoco.mjtWrap.mjWRAP_SITE]); pool = {b: h.site_pos[used[h.site_bodyid[used] == b]] for b in np.unique(h.site_bodyid[used])}; b_ = ~P.sk.hand; gen = np.zeros(P.nl, int)
    sites = [[(m.site(f"p{n}_{b}").id, b) for b in dict.fromkeys(int(h.site_bodyid[o]) for o in _runs(paths[n], h))] for n in range(P.nl)]
    c, a = mid(P); lo, hi = P.sk.range.T; C = Controller(P, tm); Q, T = [], []
    for _ in range(poses):                                          # 比測試範圍大六成的隨機姿勢；越偏離中間，越要有把關節拉回來的力
        q = np.clip(c + 1.6 * a * g.uniform(-1, 1, P.nj), lo, hi); M, B = C.dyn(q, 0 * q); R = tm(q)[1]; t = (B + (M + (R * P.mass) @ R.T) @ (a * 12 * g.standard_normal(P.nj)))[b_]; Q.append(q); T.append(t)
    T = np.array(T) * margin; rm = np.sqrt((T ** 2).mean(0)); away = ((np.array(Q) - c) / np.maximum(a, 1e-3))[:, b_]; T += (.5 * rm + 1.5) * (.7 * g.standard_normal(T.shape) - np.clip(away, -1, 1) * (np.abs(away) > .7))

    def cost():
        S, U = zip(*[short(t, tm(q)[1][b_] * P.F, top=top) for q, t in zip(Q, T)]); return np.array(S), np.max(U, 0)

    def place(n):
        gl = np.random.default_rng([seed, n, int(gen[n])])
        for i, b in sites[n]: lo, hi, e = box(pool, b); m.site_pos[i] = gl.uniform(lo - e, hi + e)
    w = 1 / (np.sqrt((T ** 2).mean(0)) + .1); S, U = cost(); best = (S * w).sum(); hist = [best]
    for k in range(tries):
        if best < 1e-6: break
        d = (S * w).sum(0); j = g.choice(len(d), p=d / d.sum()); q = Q[g.integers(len(Q))]; R = tm(q)[1][b_][j]; c = np.where((np.abs(R) > 1e-3) & (U < .05))[0]
        if not len(c): c = np.where(np.abs(R) > 1e-3)[0]
        pick = g.choice(c, min(len(c), g.integers(1, 5)), replace=False); old = gen[pick].copy(); gen[pick] = gen.max() + 1
        for n in pick: place(n)
        S2, U2 = cost(); v = (S2 * w).sum()
        if v < best * (1 - 1e-6): S, U, best = S2, U2, v
        else:
            gen[pick] = old
            for n in pick: place(n)
        hist.append(best)
        if verbose and k % 25 == 0: print(k, round(best, 3), (gen > 0).sum(), flush=True)
    return gen, hist


def _runs(path, h):
    out, last = [], -1
    for o in path:
        b = int(h.site_bodyid[o])
        if b != last: out.append(o); last = b
    return out


if __name__ == "__main__":
    import sys, time
    t = time.time(); gen, hist = regrow(int(sys.argv[1]), verbose=True); print("重長的線", (gen > 0).sum(), "試了", len(hist) - 1, "剩餘缺口", round(hist[-1], 4), round(time.time() - t), "s")
