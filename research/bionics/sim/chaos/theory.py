# -*- coding: utf-8 -*-
"""不跑動作，只看幾何與力氣：這種排布理論上拉不拉得動。"""
import numpy as np
from scipy.optimize import linprog
from tasks import mid, ref_all
from control import Controller


def lost(P, tm):
    """中間姿勢下，有幾個關節失去一個方向的力（不看力氣大小）。回傳 (身體, 手指)。"""
    R = tm(mid(P)[0])[1] * P.F * ~P.dead; s = np.abs(R).max(1); dead = s < 1e-2; Rs = R / np.maximum(s, 1e-9)[:, None]; out = dead.copy(); live = np.where(~dead)[0]
    for k in live:
        for sg in (1, -1):
            b = np.zeros(P.nj); b[k] = sg
            if linprog(np.ones(P.nl), A_eq=Rs[live], b_eq=b[live], bounds=(0, None)).status: out[k] = True; break
    return int(out[~P.sk.hand].sum()), int(out[P.sk.hand].sum())


def demand(P, tm, seed, every=.5):
    """測試動作中每 0.5 秒：需要的關節力矩（只看身體關節）與力臂 × 最大力。"""
    C = Controller(P, tm); ref = ref_all(P, seed); b = ~P.sk.hand; out = []
    for t in np.arange(.25, 6, every): q, dq, dd = ref(t); M, B = C.dyn(q, dq); R = tm(q)[1]; out.append((q, (B + (M + (R * P.mass) @ R.T) @ dd)[b], R[b] * P.F * ~P.dead))
    return out


def short(tau, RF, margin=1., top=1., low=.01):
    """缺多少力矩：在 low..top 倍最大力內，與需要的力矩差多少（每關節）。"""
    n, L = RF.shape; s = np.maximum(np.abs(RF).max(1), 1e-3); r = linprog(np.r_[np.full(L, 1e-6), np.ones(2 * n)], A_eq=np.c_[RF / s[:, None], np.eye(n), -np.eye(n)], b_eq=margin * tau / s, bounds=[(low, top)] * L + [(0, None)] * (2 * n)); return (r.x[L:L + n] + r.x[L + n:]) * s, r.x[:L]


def weak(P, tm, seed):
    """動作中至少有一刻力氣不夠的身體關節（差 0.05 N·m 以上）。"""
    return np.array(P.sk.names)[~P.sk.hand][np.max([short(t, R)[0] for _, t, R in demand(P, tm, seed)], 0) > .05].tolist()
