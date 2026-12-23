# -*- coding: utf-8 -*-
"""
技術路線比較：同一套脊髓層、同樣的考題，只換致動器。
  python compare.py push|energy|delay|delay_ablation|map|injury|adapt|endure|drop|strain   → results/<名稱>.json
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from model import MOTOR, JNT, MUSCLES
from spinal import Robot, load_gains

HERE = os.path.dirname(os.path.abspath(__file__)); KINDS = ["muscle", "hybrid", "motor"]


def walk(a):
    """走一段，回傳是否站住與能量帳。a: kind, vx, T, 以及 opts。"""
    kind, vx, T, o = a
    r = Robot(kind, seed=o.get("seed", 0), tech=o.get("tech"), gains=load_gains(o["gains"]) if "gains" in o else None, **{k: o[k] for k in ("d_eff", "d_aff", "motor_delay", "motor_pred") if k in o})
    if o.get("no_pred"):                                                  # 關掉肌肉側的前向預測
        r.tl = 0.0
    if "torque_loss" in o:                                                 # 電機版對照：同一關節只剩部分力矩上限
        l, j, q = o["torque_loss"]; r.tlim[l, r.b.mot.index(j)] *= 1 - q
    if "push" in o:
        r.push = (2.2 + o.get("phase", 0) * .1, 0, o["push"], .15)
    if "weak" in o and r.nm:                                               # 右前腿某塊肌肉失去一部分運動單位
        nm, loss = o["weak"]; m = r.b.names.index(nm); order = np.random.default_rng(5).permutation(120); r.mu.alive[m, order[np.cumsum(r.mu.P[order]) <= loss]] = 0
    e0 = None; hold = 0.0; pk = 0.0; vh = []
    while r.d.time < T and r.fell is None:
        if r.k == 1000 and vx is not None:
            r.set_cmd(dict(gait="trot", vx=vx, step_height=.055))
        r.step()
        if e0 is None and r.d.time >= 1.5:
            e0 = (r.energy(), r.mu.work if r.nm else 0.0, r.w_mot, r.d.qpos[0], r.d.time)
        if e0 and r.nm:
            hold += r.dt * float((r.mu.Fm * r.b.lopt).sum())
    out = dict(kind=kind, opts={k: v for k, v in o.items() if k != "tech"}, tech=o.get("tech"), vx=vx, fell=r.fell, mass=round(r.b.mass, 2))
    if e0 and r.fell is None:
        dt = r.d.time - e0[4]; en = r.energy()
        out |= dict(speed=(r.d.qpos[0] - e0[3]) / dt, P_metabolic=(en["muscle"] - e0[0]["muscle"]) / dt, P_motor=(en["motor"] - e0[0]["motor"]) / dt,
                    P_mech_muscle=((r.mu.work if r.nm else 0) - e0[1]) / dt, P_mech_motor=(r.w_mot - e0[2]) / dt, hold_Nm=hold / dt)
    return out


def adapt(a):
    """走之字路 14 秒：4 秒時某塊肌肉失去一部分運動單位，6 秒時側推 20 N。on：脊髓層是否從張力回饋學會哪塊肌肉壞了。"""
    kind, leg, mus, loss, seed, on = a; r = Robot(kind, seed=seed, adapt={} if on else None); m = r.b.names.index(f"{leg}.{mus}"); order = np.random.default_rng(5).permutation(120); pk = p0 = 0.0
    while r.d.time < 14 and r.fell is None:
        if r.k % 500 == 0 and r.d.time > .5:
            r.set_cmd(dict(gait="trot", vx=.35, yaw_rate=.6 * (-1) ** int(r.d.time / 2.5 + seed), step_height=.05))
        if r.k == 8000:
            r.mu.alive[m, order[np.cumsum(r.mu.P[order]) <= loss]] = 0
        if r.k == 12000:
            r.push = (r.d.time, 0, 20. * (-1) ** seed, .15)
        r.step()
        if r.k % 100 == 0 and r.k > 8000:
            _, _, _, ro, pi = r.base(); pk = max(pk, abs(ro), abs(pi)); p0 += .05 * float(np.hypot(*r.d.qvel[:2]))
    return dict(kind=kind, muscle=f"{leg}.{mus}", loss=loss, seed=seed, adapt=on, fell=r.fell, tilt_peak=round(float(np.degrees(pk)), 1), path=round(p0, 2), learned={r.b.names[i]: round(float(r.weak[i]), 2) for i in np.argsort(r.weak)[:4] if r.weak[i] < .9})


def endure(a):
    """沒有障礙、沒有受傷，一直走到倒下或 180 秒。每 5 秒記一次速度和各肌肉還剩多少可用力。"""
    kind, fat = a; r = Robot(kind); L = []; x0 = r.d.qpos[:2].copy(); s = 0.0
    if r.nm and not fat:
        r.mu.fat[:] = 0
    while r.d.time < 180 and r.fell is None:
        if r.k == 1000:
            r.set_cmd(dict(gait="trot", vx=.35, yaw_rate=.15, step_height=.05))
        r.step()
        if r.k % 100 == 0:
            s += float(np.hypot(*(r.d.qpos[:2] - x0))); x0 = r.d.qpos[:2].copy()
        if r.k % 10000 == 0:
            c = (r.mu.cap @ r.mu.P).reshape(4, -1).mean(0).round(3).tolist() if r.nm else []
            L.append([round(r.d.time, 1), round(s / 5, 3), round(float(r.d.qpos[2]), 3), c]); s = 0.0
    return dict(kind=kind, fatigue=fat, fell=r.fell, muscles=r.b.mus, log=L)


def drop(a):
    """從高處掉下：關節被動吃進多大的力矩、軀幹加速度多大。"""
    kind, h = a; r = Robot(kind); r.d.qpos[2] += h; pk = np.zeros(4); acc = 0.0; rt = 0.0; vz = r.d.qvel[2]
    while r.d.time < 1.6 and r.fell is None:
        r.step(); d = r.d
        acc = max(acc, abs(d.qvel[2] - vz) / r.dt) if d.time > .02 else 0.0; vz = d.qvel[2]
        if r.nmot:                                                       # 減速器吃的力矩 = 電機力矩 + 折算轉子慣量 × 角加速度
            q = d.qacc[r.b.vadr[:, [JNT.index(j) for j in r.b.mot]]]; rt = max(rt, float(np.abs(r.tm_out - MOTOR["armature"] * q).max()))
    return dict(kind=kind, h=h, fell=r.fell, z_end=round(float(r.d.qpos[2]), 3), peak_acc_g=round(acc / 9.81, 1), peak_gear_torque=round(rt, 1))


def strain(kind):
    """走路時每種肌肉的肌束應變幅度與尖峰力（四條腿取最大）：人工肌肉至少要做到的行程。"""
    r = Robot(kind); A = []; P = []
    while r.d.time < 5:
        if r.k == 1000:
            r.set_cmd(dict(gait="trot", vx=.35, step_height=.05))
        r.step()
        if r.d.time > 2.5:
            A.append(r.mu.lmm.copy()); P.append(r.mu.Fm.copy())
    s = np.ptp(np.array(A), 0).reshape(4, -1).max(0); f = (np.array(P).max(0) / r.b.Fmax).reshape(4, -1).max(0)
    return dict(kind=kind, fell=r.fell, muscles={m: [round(float(a), 3), round(float(b), 2)] for m, a, b in zip(r.b.mus, s, f)})


def jobs(name):
    if name == "strain":
        return strain, ["muscle", "hybrid"]
    if name == "push":
        return walk, [(k, .3, 4.6, dict(push=s * F, phase=p, seed=p)) for k in KINDS for F in (10, 20, 30, 40, 50) for s, p in ((1, 0), (-1, 1), (1, 2), (-1, 3))]
    if name == "energy":
        return walk, [(k, v, 5.5, dict(seed=s)) for k in KINDS for v in (None, .2, .4, .6) for s in (0, 1)]
    if name == "delay":
        return walk, [(k, .3, 4.6, dict(seed=s, push=12 * (1 - 2 * s), **(dict(motor_delay=t / 1e3) if k == "motor" else dict(d_eff=t / 1e3, d_aff=t / 1e3)))) for k in ("muscle", "motor") for t in (1, 4, 8, 12, 16, 24, 32) for s in (0, 1)]
    if name == "delay_ablation":                                           # 耐延遲靠的是預測，還是肌肉本身的黏彈性？
        return walk, [("motor", .3, 4.6, dict(seed=s, push=12 * (1 - 2 * s), motor_delay=t / 1e3, motor_pred=t / 1e3, **g)) for g in ({}, dict(gains="muscle")) for t in (8, 12, 16, 24) for s in (0, 1)] + \
            [("muscle", .3, 4.6, dict(seed=s, push=12 * (1 - 2 * s), d_eff=t / 1e3, d_aff=t / 1e3, no_pred=1)) for t in (1, 4, 8, 16) for s in (0, 1)]
    if name == "map":
        return walk, [("muscle", .3, 4.0, dict(seed=s, tech=dict(sigma=a, T=b))) for a in (.25, .35, .5, .75, 1., 1.5) for b in (.25, .5, 1., 1.5, 2., 3., 5., 8.) for s in (0, 1)]
    if name == "injury":
        return walk, [(k, .3, 5.0, dict(seed=s, weak=(f"{L}.{m}", q))) for k in ("muscle", "hybrid") for L in ("FL", "RR") for m in ("VAS", "SOL", "GAS") for q in (.5, .8, 1.) for s in (0,)] + \
            [("motor", .3, 5.0, dict(seed=0, torque_loss=(l, j, q))) for l in (0, 3) for j in ("knee", "ankle") for q in (.5, .8, 1.)]
    if name == "endure":
        return endure, [("hybrid", True), ("muscle", True), ("hybrid", False), ("muscle", False), ("motor", True)]
    if name == "adapt":
        return adapt, [(k, L, m, q, s, on) for k in ("muscle", "hybrid") for m, q in (("VAS", .75), ("VAS", .9), ("SOL", .9)) for L, s in (("FL", 0), ("RL", 1)) for on in (False, True)]
    if name == "drop":
        return drop, [(k, h) for k in KINDS for h in (.05, .1, .2, .3)]


if __name__ == "__main__":
    os.makedirs(f"{HERE}/results", exist_ok=True)
    with Pool(4) as p:
        for name in sys.argv[1:]:
            t = time.time(); f, J = jobs(name); R = p.map(f, J, chunksize=1)
            json.dump(R, open(f"{HERE}/results/{name}.json", "w"), indent=0, default=float); print(name, len(J), "runs", round(time.time() - t), "s", flush=True)
