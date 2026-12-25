# -*- coding: utf-8 -*-
"""分層控制：中央每秒 250 次、有延遲，算力矩並分配到全部電機；電機本地每秒 1000 次修正線長。走線模型可換成「知道／摸索／認錯」。"""
import numpy as np
import mujoco
from body import Skeleton, lines, layout


class TrueMap:
    """拿得到走線幾何。wrong=True 時用人體原樣的走線（認錯）。"""
    def __init__(s, P, wrong=False):
        if wrong: s.m, s.ids, _, _ = layout("human"); assert len(s.ids) == P.nl
        else: s.m, s.ids = P.m, P.ids
        s.d = mujoco.MjData(s.m); s.sk = Skeleton(s.m); s.L0, J = s._raw(P.q0); s.cross = (np.abs(J) > 1e-6).astype(float)

    def _raw(s, q):
        s.d.qpos[:], G = s.sk.full(q); mujoco.mj_kinematics(s.m, s.d); mujoco.mj_comPos(s.m, s.d); mujoco.mj_tendon(s.m, s.d); L, J = lines(s.m, s.d, s.ids); return L, J @ G

    def __call__(s, q):
        """回傳各線在關節側應有的收線量 xj（相對起始姿勢）與力臂矩陣 R（關節 × 線）。"""
        L, J = s._raw(q); return s.L0 - L, -J.T


def allocate(R, tau, w, Tmin, Tmax, F, lam, eps=1e-5, it=15):
    """min ½Σ((T-Tmin)/F)² + |w(RT-τ)|²/2ε，Tmin<=T<=Tmax。對偶牛頓法，未知數只有關節數那麼多。"""
    A = R * F * w[:, None]; b = w * (tau - R @ Tmin); top = (Tmax - Tmin) / F; I = np.diag(eps * np.ones(len(b))); y = np.clip(lam @ A, 0, top); r = A @ y + eps * lam - b; nr = r @ r
    for _ in range(it):
        z = lam @ A; f = (z > 0) & (z < top); d = np.linalg.solve(A[:, f] @ A[:, f].T + I, -r); a = 1.
        while True:
            l2 = lam + a * d; y2 = np.clip(l2 @ A, 0, top); r2 = A @ y2 + eps * l2 - b; n2 = r2 @ r2
            if n2 < nr * (1 - 1e-4 * a) or a < 1e-3: break
            a *= .5
        lam, y, r, nr = l2, y2, r2, n2
        if nr < 1e-12: break
    return Tmin + F * y, lam


#            關節頻寬 阻尼比 速度濾波 積分 拉力迴路 線阻尼(1/s) 線剛度(佔線本身剛度) 摩擦補償
DEFAULT = dict(wp=20., z=1.2, fc=18., ki=1., kt=1.4, kv=130., kl=.25, mu=.1, pri=.3)


class Controller:
    dither = 0.                                                     # 摸索時疊在拉力上的亂動

    def __init__(s, P, lmap, gains=None, rate=250):
        s.P, s.map, s.g = P, lmap, {**DEFAULT, **(gains or {})}; s.n = round(1 / rate / P.dt); s.nloc = round(1e-3 / P.dt); s.lag = round(P.p["delay"] / P.dt); s.md = mujoco.MjData(P.m); s.i = 0; s.queue = []; s.qf = None; s.corr = np.zeros(P.nj); s.lam = np.zeros(P.nj); s.cmd = None
        s.Tlow = np.where(P.dead, 0, P.p["amin"] * P.F); s.Tcap = np.where(P.dead, 1e-9, P.F); s.pri = np.where(P.sk.hand, s.g["pri"], 1.); s.eps = np.where(P.sk.hand, 1e-2, 1e-5); s.M = np.zeros((P.m.nv, P.m.nv)); s.resid = None

    def dyn(s, q, dq):
        """骨架的慣量與重力（骨頭重量假設已知；腱的走線不用）。"""
        P, d = s.P, s.md; d.qpos[:], G = P.sk.full(q); d.qvel[:] = 0; mujoco.mj_kinematics(P.m, d); mujoco.mj_comPos(P.m, d); mujoco.mj_crb(P.m, d); mujoco.mj_fullM(P.m, d, s.M); mujoco.mj_rne(P.m, d, 0, d.qfrc_bias); return G.T @ s.M @ G, G.T @ (d.qfrc_bias + P.m.dof_damping * (G @ dq))

    def central(s, ref):
        P, g = s.P, s.g; q = P.read_q(); r, dr, ddr = ref; h = s.n * P.dt; a = 1 - np.exp(-2 * np.pi * g["fc"] * h)
        if s.qf is None: s.qf = q.copy(); s.dq = np.zeros_like(q)
        old = s.qf; s.qf = old + a * (q - old); s.dq = (s.qf - old) / h; e = r - q; s.corr = np.clip(s.corr + g["ki"] * e * h, -.35, .35); M, bias = s.dyn(q, dr); _, R = s.map(q); live = ~P.dead
        xr, Rr = s.map(r + s.corr); M += (R * (P.mass * live)) @ R.T; tau = bias + M @ (ddr + g["wp"] ** 2 * (e + s.corr) + 2 * g["z"] * g["wp"] * (dr - s.dq))
        w = s.pri / np.sqrt((R * P.F) ** 2 @ live + 1e-12); T, s.lam = allocate(R, tau, w, s.Tlow, s.Tcap, P.F, s.lam, s.eps); s.resid = R @ T - tau; T = np.minimum(T + s.dither, s.Tcap); vl = dr @ Rr
        T = np.minimum(T * np.exp(g["mu"] * (P.p["wrap0"] + np.abs(q - P.q0) @ s.map.cross.T) * np.tanh(vl / .004)), s.Tcap); return T, xr + T / P.k, vl

    def step(s, ref):
        P, g = s.P, s.g
        if s.i % s.n == 0: s.queue.append((s.i + s.lag, s.i, s.central(ref)))
        while s.queue and s.queue[0][0] <= s.i: _, s.t0, s.cmd = s.queue.pop(0)
        if s.cmd is not None and s.i % s.nloc == 0:
            T, x, vl = s.cmd; Tm = P.read_T(); age = min((s.i - s.t0) * P.dt, .05); want = np.clip(T + g["kl"] * P.k * (x + vl * age - P.x), np.minimum(.2, s.Tlow), s.Tcap * 1.0)
            P.ucmd = (want + g["kt"] * (want - Tm) - g["kv"] * P.mass * (P.v - vl) + P.p["gear"] * P.F * np.tanh(vl / .004)) * ~P.dead
        s.i += 1
