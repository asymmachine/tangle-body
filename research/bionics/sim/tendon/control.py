# -*- coding: utf-8 -*-
"""三種控制器（見 PLAN.md）。中央每秒 250 次、有延遲；電機本地每秒 1000 次、沒有延遲。"""
import numpy as np
import mujoco


def allocate(R, tau, w, Tmin, Tmax, act=None, eps=2e-3, it=25):
    """最小拉力分配：min |w(R T - tau)|^2 + eps |T - Tmin|^2，Tmin<=T<=Tmax。主動集法，回傳 T 與主動集（下次熱啟動）。"""
    A = R * w[:, None]; b = tau * w; n = R.shape[1]; H = A.T @ A; H[np.diag_indices(n)] += eps; g = A.T @ b + eps * Tmin
    act = np.zeros(n, int) if act is None else act; T = None
    for _ in range(it):
        fr = act == 0; T = np.where(act < 0, Tmin, Tmax).astype(float)
        if fr.any(): T[fr] = np.linalg.solve(H[np.ix_(fr, fr)], g[fr] - H[np.ix_(fr, ~fr)] @ T[~fr])
        lam = g - H @ T                                             # 往上推的力；下界需 <=0，上界需 >=0
        new = np.where(fr, np.where(T < Tmin - 1e-9, -1, np.where(T > Tmax + 1e-9, 1, 0)), np.where((act < 0) & (lam > 1e-9), 0, np.where((act > 0) & (lam < -1e-9), 0, act)))
        if (new == act).all(): break
        act = new
    return np.clip(T, Tmin, Tmax), act


#            關節頻寬 阻尼比 速度濾波 積分 拉力迴路 線阻尼 線剛度(N/m) 摩擦補償
DEFAULT = dict(wp=25., z=.8, fc=20., ki=0., kt=1., kv=60., kl=0., mu=0.)


class Controller:
    def __init__(s, plant, mode, gains=None, rate=250):
        s.P = plant; s.mode = mode; s.g = {**DEFAULT, **(gains or {})}; s.n = round(1 / rate / plant.dt); s.nloc = round(1e-3 / plant.dt); s.lag = round(plant.p["delay"] / plant.dt)
        s.md = mujoco.MjData(plant.m); R = s.R = plant.R0; s.i = 0; s.queue = []; s.qf = None; s.corr = np.zeros(s.P.nj); s.act = None
        M = np.zeros((plant.m.nv, plant.m.nv)); mujoco.mj_fullM(plant.m, plant.d, M); s.I = np.diag(M)[plant.va] + .3 * plant.p["m"] * (np.abs(R).max(1) ** 2) * 2
        s.w = 1 / np.abs(R).max(1); s.Tcap = np.full(s.P.nl, plant.p["Tmax"]); s.Tlow = np.full(s.P.nl, plant.p["Tmin"]); s.cmd = None; s.lost = np.zeros(s.P.nl, int); s.found = np.zeros(s.P.nl, bool); s.watch = False
        if mode == "own":
            s.pair = [[int(np.argmax(np.where([o == j for o in plant.owner], sg * R[k], -1))) for sg in (1, -1)] for k, j in enumerate(plant.joints)]

    def central(s, ref):
        """ref = (q, dq, ddq)；只用延遲前讀到的感測值。"""
        P, g = s.P, s.g; q = P.read_q(); r, dr, ddr = ref
        a = 1 - np.exp(-2 * np.pi * g["fc"] * s.n * P.dt)
        if s.qf is None: s.qf = q.copy(); s.dq = np.zeros_like(q)
        old = s.qf; s.qf = old + a * (q - old); s.dq = (s.qf - old) / (s.n * P.dt)
        e = r - q; s.corr = np.clip(s.corr + g["ki"] * e * s.n * P.dt, -.35, .35)
        s.md.qpos[:] = P.d.qpos; s.md.qpos[P.qa] = q; s.md.qvel[:] = 0; mujoco.mj_kinematics(P.m, s.md); mujoco.mj_comPos(P.m, s.md); mujoco.mj_rne(P.m, s.md, 0, s.md.qfrc_bias)   # 重力補償
        tau = s.md.qfrc_bias[P.va] + s.I * (ddr + g["wp"] ** 2 * (e + s.corr) + 2 * g["z"] * g["wp"] * (dr - s.dq)) + s.extra
        if s.mode == "own":
            T = s.Tlow.copy()
            for k, (a_, b_) in enumerate(s.pair):
                i, j = (a_, b_) if tau[k] > 0 else (b_, a_); f = abs(tau[k]) / abs(s.R[k, i]); T[i] = min(T[i] + f, P.p["Tmax"])
        else:
            T, s.act = allocate(s.R, tau, s.w, s.Tlow, s.Tcap, s.act)
        vl = dr @ s.R
        if g["mu"]: T = np.minimum(T * np.exp(g["mu"] * (P.p["wrap0"] + np.abs(q) @ P.cross) * np.tanh(vl / .004)), P.p["Tmax"])
        return T, (r + s.corr) @ s.R + T / 20e3, vl                 # 拉力、線長目標（含線的伸長，用標稱剛度）、線速

    extra = 0.

    def step(s, ref):
        P, g = s.P, s.g
        if s.i % s.n == 0: s.queue.append((s.i + s.lag, s.i, s.central(ref)))
        while s.queue and s.queue[0][0] <= s.i: _, s.t0, s.cmd = s.queue.pop(0)
        if s.cmd is not None and s.i % s.nloc == 0:
            T, x, vl = s.cmd; Tm = P.read_T(); age = min((s.i - s.t0) * P.dt, .05) if g["kl"] else 0
            want = np.clip(T + g["kl"] * (x + vl * age - P.x), np.minimum(1., s.Tlow), P.p["Tmax"])
            if s.watch:                                             # 斷線偵測：中央要求有拉力，讀數卻連續 60 ms 接近零
                s.lost = np.where((T > 2.5) & (Tm < .8), s.lost + 1, 0); new = (s.lost > 60) & ~s.found
                if new.any():
                    s.found |= new; s.Tcap[new] = 1e-6; s.act = None
                    s.Tlow[[P.owner[i] in {P.owner[k] for k in np.where(s.found)[0]} for i in range(P.nl)]] = 0     # 對側的線不再預緊，免得把關節拉到底
            u = want + g["kt"] * (want - Tm) - g["kv"] * (P.v - vl)
            u += P.p["gear"] * np.tanh(vl / .004); u[s.found] = 0
            P.ucmd = u
        s.i += 1
