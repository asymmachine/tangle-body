# -*- coding: utf-8 -*-
"""三項任務與評分（見 PLAN.md）。"""
import numpy as np
import mujoco
from plant import hand, trunk, FINGERS, CHAIN
from control import Controller

ALL = FINGERS + ("wr",)
MID = dict(FFJ4=(-.12, .05), LFJ4=(-.12, .05), J4=(0, .05), J3=(.5, .4), J2=(.6, .4), J1=(.5, .3), LFJ5=(.12, .1), THJ5=(.2, .3), THJ4=(.6, .3), THJ3=(0, .12), THJ2=(.1, .3), THJ1=(.4, .4), WRJ2=(-.17, .2), WRJ1=(-.1, .3), T=(0, .25))


def mid(joints):
    v = np.array([MID.get(j) or (MID["T"] if j[0] == "T" and j[1:].isdigit() else MID[j[2:]]) for j in joints]); return v[:, 0], v[:, 1]


def smooth(t):
    t = np.clip(t, 0, 1); return t ** 3 * (10 - 15 * t + 6 * t * t)


def with_rates(f, h=1e-3):
    def ref(t):
        a, b, c = f(t - h), f(t), f(t + h); return b, (c - a) / (2 * h), (a - 2 * b + c) / h / h
    return ref


def ref_all(P, seed):
    """A 全動：每個關節兩個頻率疊加；目標姿勢本身不能互相碰撞，否則重抽。"""
    c, a = mid(P.joints); d = mujoco.MjData(P.m)
    for k in range(200):
        g = np.random.default_rng([seed, k]); f = g.uniform(.2, .8, (2, P.nj)); ph = g.uniform(0, 2 * np.pi, (2, P.nj)); w = g.uniform(.3, .7, P.nj); w = np.stack([w, 1 - w])
        fn = lambda t: c + a * smooth(t) * (w * np.sin(2 * np.pi * f * t + ph)).sum(0)
        ok = True
        for t in np.arange(0, 6, .04):
            d.qpos[P.qa] = fn(t); mujoco.mj_kinematics(P.m, d); mujoco.mj_comPos(P.m, d); mujoco.mj_collision(P.m, d)
            if d.ncon: ok = False; break
        if ok: return with_rates(fn), 6., k
    raise RuntimeError("找不到不碰撞的動作")


def ref_single(P, seed):
    """B 單指：每 1.2 秒一根手指彎曲再伸直。"""
    c, _ = mid(P.joints); g = np.random.default_rng(seed); order = g.permutation(FINGERS); seg = 1.2; amp = {}
    for i, f in enumerate(order): amp[i] = np.array([(.7 if j[2:] in ("J3", "J2") and f != "th" else .35 if j in ("THJ1", "THJ2") else 0.) if j in CHAIN[f] else 0. for j in P.joints])
    def fn(t):
        q = c.copy()
        for i in amp: s = np.clip((t - .8 - i * seg) / 1.0, 0, 1); q += amp[i] * .5 * (1 - np.cos(2 * np.pi * smooth(s)))
        return q
    return with_rates(fn), .8 + 5 * seg, order


def run(P, C, ref, T, on_step=None, log=20):
    P.reset(ref(0.)[0]); N = round(T / P.dt); Q, W, Ts = [], [], []; r = ref(0.)
    for i in range(N):
        t = i * P.dt
        if i % C.n == 0: r = ref(t)
        if on_step: on_step(t)
        C.step(r); P.step()
        if i % log == 0: Q.append(P.q.copy()); W.append(ref(t)[0]); Ts.append(P.Tin.copy())
        if not np.isfinite(P.d.qpos).all() or P.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number: return None
    return np.arange(len(Q)) * log * P.dt, np.array(Q), np.array(W), np.array(Ts)


def rms(e): return np.sqrt((e ** 2).mean(0))


def score_all(P, C, seed):
    ref, T, _ = ref_all(P, seed); o = run(P, C, ref, T)
    if o is None: return dict(rms=99., worst=99.)
    t, q, w, ten = o; e = np.degrees(q - w)[t >= 1]; return dict(rms=float(rms(e.ravel())), worst=float(rms(e).max()), joint=rms(e).round(3).tolist(), slack=float((ten < .5).mean()), tmax=float(ten.max()))


def score_single(P, C, seed):
    ref, T, order = ref_single(P, seed); o = run(P, C, ref, T)
    if o is None: return dict(rms=99., worst=99.)
    t, q, w, ten = o; E = []
    for i, f in enumerate(order):
        a = .8 + i * 1.2; m = (t >= a) & (t < a + 1.2); still = [k for k, j in enumerate(P.joints) if j not in CHAIN[f]]; q0 = q[(t >= a - .1) & (t < a)].mean(0)
        e = np.full((m.sum(), P.nj), np.nan); e[:, still] = np.degrees(q[m] - q0)[:, still]; E.append(e)
    E = np.concatenate(E); return dict(rms=float(np.sqrt(np.nanmean(E ** 2))), worst=float(np.sqrt(np.nanmean(E ** 2, 0)).max()))


OPEN = dict(FFJ4=-.05, LFJ4=-.05, J3=.1, J2=.1, J1=.1, THJ5=-.5, THJ4=.1)
GRIP = dict(FFJ4=-.05, LFJ4=-.05, LFJ5=.1, J3=1.05, J2=1.25, J1=.9, THJ5=.9, THJ4=.9, THJ2=.3, THJ1=.6)


def score_grasp(P, C, seed, video=None):
    """C 抓握：掌心朝上握住 200 g 圓柱，再翻成掌心朝下，手腕搖 3 秒。翻掌用轉動重力方向代替轉動前臂。"""
    g = np.random.default_rng(seed); look = lambda tab: np.array([tab.get(j, tab.get(j[2:], 0.)) for j in P.joints]); a, b = look(OPEN), look(GRIP); f = g.uniform(.7, 1.2, 2); late = np.array([.3 * (j[:2] == 'TH') for j in P.joints]); wr = [P.joints.index("WRJ2"), P.joints.index("WRJ1")]
    def fn(t):
        q = a + (b - a) * smooth((t - .2 - late) / 1.); env = smooth((t - 3.3) / .5) * (1 - smooth((t - 6.3) / .3)); q[wr[0]] = -.1 + .12 * env * np.sin(2 * np.pi * f[0] * (t - 3.3)); q[wr[1]] = -.05 + .2 * env * np.sin(2 * np.pi * f[1] * (t - 3.3)); return q
    d, m = P.d, P.m; oa = m.joint("obj").qposadr[0]; P.reset(fn(0)); d.qpos[oa:oa + 7] = [.35 + g.uniform(-.003, .003), g.uniform(-.008, .008), .046, np.sqrt(.5), np.sqrt(.5), 0, 0]; m.opt.gravity[:] = [0, 0, -9.81]
    pal, ob = d.body("rh_palm"), d.body("obj"); rel = []; P.reset(fn(0)); ov = m.joint("obj").dofadr[0]; x0 = d.qpos[oa:oa + 3].copy(); P.ext[:] = 0; q0 = d.qpos[oa + 3:oa + 7].copy(); dq = np.zeros(3)
    def on(t):
        th = np.pi * smooth((t - 2.) / 1.); m.opt.gravity[:] = [0, 9.81 * np.sin(th), -9.81 * np.cos(th)]
        hold = 1 - smooth((t - 1.4) / .2); P.ext[ov:ov + 3] = hold * (-150 * (d.qpos[oa:oa + 3] - x0) - 6 * d.qvel[ov:ov + 3] + [0, 0, 1.96]); mujoco.mju_subQuat(dq, d.qpos[oa + 3:oa + 7], q0); P.ext[ov + 3:ov + 6] = hold * (-1. * dq - .01 * d.qvel[ov + 3:ov + 6])   # 合攏前有人輕輕扶著
        if video: video(t)
        rel.append(pal.xmat.reshape(3, 3).T @ (ob.xpos - pal.xpos))
    o = run(P, C, with_rates(fn), 6.6, on)
    if o is None: return dict(slip=999.)
    r = np.array(rel); t = np.arange(len(r)) * P.dt; r0 = r[(t > 1.8) & (t < 2.)].mean(0); s = np.linalg.norm(r - r0, axis=1)[t > 2] * 1e3
    return dict(slip=float(s.max()), tmax=float(o[3].max()), drop=bool(s.max() > 60), z0=r0.round(3).tolist())
