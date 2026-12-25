# -*- coding: utf-8 -*-
"""動作、評分、亂動摸索（見 PLAN.md）。"""
import numpy as np
import mujoco


def smooth(t):
    t = np.clip(t, 0, 1); return t ** 3 * (10 - 15 * t + 6 * t * t)


def mid(P):
    """中心取活動範圍的四成，幅度最多 20 度；軀幹取直立 ±10 度（再大，人體原樣自己也撐不住上半身）。"""
    lo, hi = P.sk.range.T; c = lo + .4 * (hi - lo); a = np.minimum(.2 * (hi - lo), .35); c = np.where([n.startswith("shoulder_elv") for n in P.sk.names], .9, c); tr = np.arange(P.nj) < 3; c = np.where(tr, 0., c); a = np.where(tr, .17, a); c = np.where(P.sk.hand, np.clip(lo + .3 * (hi - lo), lo, hi), c); return c, np.where(P.sk.hand, 0, a)


def ref_all(P, seed, h=1e-3):
    """31 個身體關節各自兩個頻率疊加，手指保持不動。"""
    c, a = mid(P); g = np.random.default_rng([seed, 7]); f = g.uniform(.2, .8, (2, P.nj)); ph = g.uniform(0, 2 * np.pi, (2, P.nj)); w = g.uniform(.3, .7, P.nj); w = np.stack([w, 1 - w]); fn = lambda t: c + a * smooth(t) * (w * np.sin(2 * np.pi * f * t + ph)).sum(0)
    def ref(t):
        x, y, z = fn(t - h), fn(t), fn(t + h); return y, (z - x) / (2 * h), (x - 2 * y + z) / h / h
    return ref


def run(P, C, ref, T, log=20, start=None):
    P.reset(ref(0.)[0] if start is None else start); Q, W, Ts = [], [], []; r = ref(0.)
    for i in range(round(T / P.dt)):
        t = i * P.dt
        if i % C.n == 0: r = ref(t)
        C.step(r); P.step()
        if i % log == 0: Q.append(P.q.copy()); W.append(r[0]); Ts.append(P.Tin.copy())
        if not np.isfinite(P.d.qpos).all() or P.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number: return None
    return np.arange(len(Q)) * log * P.dt, np.array(Q), np.array(W), np.array(Ts)


def rms(e): return np.sqrt((e ** 2).mean(0))


def score(P, C, seed, keep=False):
    o = run(P, C, ref_all(P, seed), 6.); b = ~P.sk.hand
    if o is None: return dict(rms=99., worst=99., hand=99., joint=[99.] * P.nj)
    t, q, w, T = o; e = rms(np.degrees(q - w)[t >= 1]); r = dict(rms=float(rms(e[b])), worst=float(e[b].max()), hand=float(rms(e[~b])), joint=e.round(2).tolist(), load=float((T / P.F).mean()), sat=float((T > .95 * P.F).mean()))
    if keep: r["log"] = o
    return r


def passed(r): return r["rms"] <= 3 and r["worst"] <= 9
