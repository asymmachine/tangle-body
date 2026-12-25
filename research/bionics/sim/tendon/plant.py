# -*- coding: utf-8 -*-
"""
拉線手的被控對象：骨架取自 MuJoCo Menagerie 的 Shadow Hand，致動器換成「電機 + 線」。
方法與標準見 PLAN.md。所有電機、線、摩擦參數都是假設值，沒有實測。

線的正方向：電機收線 xm 變大；關節往線拉的方向轉，線的可用長度 xj 變大，線就變鬆。
"""
import os, re
import numpy as np
import mujoco

MENAGERIE = os.environ.get("SHADOW_HAND_DIR", os.path.expanduser("~/ext/mujoco_menagerie/shadow_hand"))  # 版本 0b8773a
FINGERS = ("ff", "mf", "rf", "lf", "th")
CHAIN = dict(ff=("FFJ4", "FFJ3", "FFJ2", "FFJ1"), mf=("MFJ4", "MFJ3", "MFJ2", "MFJ1"), rf=("RFJ4", "RFJ3", "RFJ2", "RFJ1"),
             lf=("LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1"), th=("THJ5", "THJ4", "THJ3", "THJ2", "THJ1"), wr=("WRJ2", "WRJ1"))
# 力臂（mm）：自己的線、遠端線穿過時
OWN = dict(J4=7, J3=9, J2=7, J1=5, LFJ5=10, THJ5=10, THJ4=10, THJ3=7, THJ2=8, THJ1=6, WRJ2=18, WRJ1=18)
PASS = dict(J4=1.5, J3=7, J2=5, LFJ5=4, THJ5=3, THJ4=5, THJ3=2, THJ2=5)
WRIST_SIDE = dict(ff=6, mf=2, rf=-2, lf=-6, th=9)   # 各手指的線在手腕側偏軸上的力臂
OFF_AXIS = ("J4", "LFJ5", "THJ5", "THJ3")           # 與彎曲方向不同的軸：穿過時左右交錯

P = dict(k=20e3, Tmax=80.0, Tmin=3.0, m=1.5, gear=3.0, vmax=.25, tau_i=1e-3, mu=.10, wrap0=1.0,   # 線剛度 N/m、拉力 N、轉子等效質量 kg、齒輪摩擦 N、最大線速 m/s
         arm_err=.05, arm_var=.10, enc_noise=.1, enc_bias=.3, ten_noise=.2, ten_gain=.03, delay=.005)
IDEAL = dict(gear=0., mu=0., arm_err=0., arm_var=0., enc_noise=0., enc_bias=0., ten_noise=0., ten_gain=0., delay=0.)


def _r(tab, j):
    return tab.get(j, tab.get(j[2:]))


def routing(chains, scheme="2n"):
    """回傳關節名單與力臂矩陣 R（關節 x 線，公尺），扭矩 = R @ 拉力。"""
    joints = [j for c in chains for j in CHAIN[c]]; ix = {j: i for i, j in enumerate(joints)}; cols, owner = [], []
    has_wrist = "wr" in chains
    for c in chains:
        ch = CHAIN[c]; n = len(ch)
        if c == "wr" and scheme == "n1":
            for a in (90, 210, 330):
                v = np.zeros(len(joints)); v[ix["WRJ2"]] = 18 * np.cos(np.radians(a)); v[ix["WRJ1"]] = 18 * np.sin(np.radians(a)); cols.append(v); owner.append("WRJ1")
            continue
        lines = [(k, s) for k in range(n) for s in (1, -1)] if scheme == "2n" else [(k, -1) for k in range(n - 1)] + [(n - 1, 1), (n - 1, -1)]
        for m, (k, s) in enumerate(lines):
            v = np.zeros(len(joints)); v[ix[ch[k]]] = s * _r(OWN, ch[k])
            for a in range(k):
                j = ch[a]; off = j in OFF_AXIS or j[2:] in OFF_AXIS
                if scheme == "2n":
                    if c == "wr": continue                                   # 手腕兩軸相交，各自的線互不影響
                    v[ix[j]] = _r(PASS, j) * ((1 if (k + (s > 0)) % 2 else -1) if off else s)
                else:
                    v[ix[j]] = _r(PASS, j) + (1.5 if off else 0)             # n+1 走線：穿過的線全在另一側，才能只用一條線反向拉
            if has_wrist and c != "wr":
                v[ix["WRJ1"]] = 4 * (s if scheme == "2n" else (-1) ** m); v[ix["WRJ2"]] = WRIST_SIDE[c]
            cols.append(v); owner.append(ch[k])
    return joints, np.array(cols).T * 1e-3, owner


def hand_model(chains=FINGERS + ("wr",), obj=False, dt=5e-4, visual=False):
    x = open(f"{MENAGERIE}/right_hand.xml").read()
    x = re.sub(r"<tendon>.*?</tendon>", "", x, flags=re.S); x = re.sub(r"<actuator>.*?</actuator>", "", x, flags=re.S)
    x = x.replace('meshdir="assets"', f'meshdir="{MENAGERIE}/assets"').replace("<option ", f'<option timestep="{dt}" integrator="implicitfast" ')
    # Menagerie 的阻尼與轉子慣量是為位置伺服調的；這裡電機另外算，關節只留軸承
    x = x.replace('damping="0.05" armature="0.0002" frictionloss="0.01"', 'damping="0.002" armature="0.000005" frictionloss="0.003"').replace('<joint damping="0.5"/>', '<joint damping="0.03" armature="0.0001" frictionloss="0.02"/>')
    keep = {j for c in chains for j in CHAIN[c]}
    for c in CHAIN.values():
        for j in c:
            if j not in keep: x = re.sub(rf'<joint name="rh_{j}"[^>]*/>|<joint class="[^"]*" name="rh_{j}"[^>]*/>', "", x)
    if obj:
        x = x.replace("</worldbody>", '''<body name="obj" pos="0 0 0"><freejoint name="obj"/><geom name="obj" type="cylinder" size="0.026 0.06" mass="0.2" friction="0.8 0.01 0.001" condim="4" rgba=".9 .5 .2 1" solref="0.005 1"/></body></worldbody>''')
    return mujoco.MjModel.from_xml_string(x)


def trunk_model(n, dt=5e-4, L=.4, mass=.15):
    """假想長鏈：n 個關節串在一起，總長與總重固定，線全部穿過近端關節。"""
    l = L / n; x = ""
    for i in range(n):
        ax = "0 1 0" if i % 2 == 0 else "0 0 1"
        x += f'<body pos="{l if i else 0} 0 0"><joint name="T{i}" type="hinge" axis="{ax}" range="-1 1" damping="0.002" armature="0.00001" frictionloss="0.003"/><geom type="capsule" fromto="0 0 0 {l} 0 0" size="0.012" mass="{mass / n}" contype="0" conaffinity="0"/>'
    m = mujoco.MjModel.from_xml_string(f'<mujoco><compiler angle="radian" autolimits="true"/><option timestep="{dt}" integrator="implicitfast"/><worldbody>{x}{"</body>" * n}</worldbody></mujoco>')
    R = np.zeros((n, 2 * n))
    for k in range(n):
        jit = np.radians(20) * (2 * ((k * .618) % 1) - 1)
        for s in (0, 1):
            a = k % 2 * np.pi / 2 + jit + s * np.pi
            for j in range(k + 1): R[j, 2 * k + s] = .012 * (np.cos(a) if j % 2 == 0 else np.sin(a))
    return m, [f"T{i}" for i in range(n)], R, [f"T{k // 2}" for k in range(2 * n)]


class Plant:
    """MuJoCo 骨架 + 每條線：電機 — 彈簧 — 摩擦點（capstan）— 彈簧 — 關節。"""
    def __init__(s, model, joints, R0, seed=0, prefix="rh_", **over):
        s.p = {**P, **over}; p = s.p; s.m = model; s.d = mujoco.MjData(model); s.joints = joints; s.R0 = R0; s.nj, s.nl = R0.shape
        jid = [model.joint(prefix + j).id for j in joints]; s.qa = model.jnt_qposadr[jid]; s.va = model.jnt_dofadr[jid]; s.range = model.jnt_range[jid]
        s.rng = np.random.default_rng(seed); g = np.random.default_rng(seed + 10000)
        s.Rt = R0 * (1 + p["arm_err"] * g.standard_normal(s.nl)); s.ph = g.uniform(0, 2 * np.pi, R0.shape); s.cosph = np.cos(s.ph); s.a = p["arm_var"]
        s.cross = (np.abs(R0) > 0).astype(float); s.bias = np.radians(p["enc_bias"]) * g.standard_normal(s.nj); s.tg = 1 + p["ten_gain"] * g.standard_normal(s.nl)
        s.cut = np.zeros(s.nl, bool); s.dt = model.opt.timestep; s.v = np.zeros(s.nl); s.u = np.zeros(s.nl); s.ucmd = np.zeros(s.nl); s.ext = np.zeros(model.nv); s.work = 0.

    def geom(s, q):
        ang = q[:, None] + s.ph
        return s.Rt * (1 + s.a * np.sin(ang)), (s.Rt * (q[:, None] - s.a * (np.cos(ang) - s.cosph))).sum(0)

    def reset(s, q, T0=6.):
        s.d.qpos[s.qa] = q; mujoco.mj_forward(s.m, s.d); _, xj = s.geom(q); k = 2 * s.p["k"]; s.s = xj + T0 / k; s.x = s.s + T0 / k; s.Tin = np.full(s.nl, T0); s.Tout = s.Tin.copy()

    @property
    def q(s): return s.d.qpos[s.qa]

    def step(s):
        p = s.p; dt = s.dt; k = 2 * p["k"]; q = s.d.qpos[s.qa]; R, xj = s.geom(q); c = np.exp(p["mu"] * (p["wrap0"] + np.abs(q) @ s.cross))
        Ti = np.maximum(k * (s.x - s.s), 0); To = np.maximum(k * (s.s - xj), 0)
        up = Ti > c * To; dn = Ti * c < To                                                 # 拉力差超過 capstan 錐，線在導管裡滑動
        s.s = np.where(up, (s.x + c * xj) / (1 + c), np.where(dn, (c * s.x + xj) / (1 + c), s.s))
        slack = s.x <= xj; s.s = np.where(slack, xj, s.s)
        s.Tin = np.maximum(k * (s.x - s.s), 0); s.Tout = np.maximum(k * (s.s - xj), 0); s.Tin[s.cut] = 0; s.Tout[s.cut] = 0
        s.u += (s.ucmd - s.u) * min(1, dt / p["tau_i"]); lim = p["Tmax"] * 1.25
        f = np.clip(s.u, -lim * np.clip(1 + s.v / p["vmax"], 0, 1), lim * np.clip(1 - s.v / p["vmax"], 0, 1))
        vf = s.v + dt / p["m"] * (f - s.Tin); s.v = np.sign(vf) * np.maximum(np.abs(vf) - p["gear"] * dt / p["m"], 0); s.x = s.x + dt * s.v
        s.d.qfrc_applied[:] = s.ext; s.d.qfrc_applied[s.va] += R @ s.Tout
        mujoco.mj_step(s.m, s.d)

    # 感測器
    def read_q(s): return s.d.qpos[s.qa] + s.bias + np.radians(s.p["enc_noise"]) * s.rng.standard_normal(s.nj)
    def read_T(s): return s.Tin * s.tg + s.p["ten_noise"] * s.rng.standard_normal(s.nl)


def hand(chains=FINGERS + ("wr",), scheme="2n", seed=0, obj=False, **over):
    j, R, owner = routing(chains, scheme); P_ = Plant(hand_model(chains, obj), j, R, seed, **over); P_.owner = owner; return P_


def trunk(n, seed=0, **over):
    m, j, R, owner = trunk_model(n); P_ = Plant(m, j, R, seed, prefix="", **over); P_.owner = owner; return P_
