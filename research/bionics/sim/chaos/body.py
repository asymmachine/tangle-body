# -*- coding: utf-8 -*-
"""
全身 416 塊肌肉換成 416 個電機。骨架與肌肉走線來自 MyoSim（Apache 2.0，版本 47a8413，pip install -e 該倉庫）。
方法與標準見 PLAN.md。電機、線、摩擦參數都是假設值，按每塊肌肉的最大力同比放大。
"""
import os, warnings
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import mujoco
import scipy.sparse as sp

# 每 1 N 出力對應的：線剛度 N/m、轉子等效質量 kg、齒輪摩擦 N（與 ../tendon/plant.py 同比例：80 N 對 20 N/mm、1.5 kg、3 N）
P = dict(k=250., m=1.5 / 80, gear=3 / 80, vmax=.4, tau_i=1e-3, mu=.10, wrap0=.5, enc_noise=.1, enc_bias=.3, ten_noise=.2 / 80, ten_gain=.03, delay=.005, amin=.01)
HAND = ("cmc", "mp_flex", "ip_flex", "mcp", "pm2", "pm3", "pm4", "pm5", "md2", "md3", "md4", "md5")
_cache = {}


def is_hand(n): return n.startswith(HAND) and not n.startswith("hip")


def base_spec():
    from myo_sim.build.compose import build_spec
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); s = build_spec("myofullbody")
    s.delete(s.joint("root")); return s                         # 骨盆固定在空中


def human():
    if "h" not in _cache:
        m = base_spec().compile(); act = m.actuator_trnid[:, 0].copy(); paths = []
        for t in act:
            a, n = m.tendon_adr[t], m.tendon_num[t]; paths.append([int(o) for o, k in zip(m.wrap_objid[a:a + n], m.wrap_type[a:a + n]) if k == mujoco.mjtWrap.mjWRAP_SITE])
        _cache["h"] = m, act, np.maximum(m.actuator_gainprm[:, 2], 20.), paths
    return _cache["h"]


def box(pool, b): lo, hi = pool[b].min(0), pool[b].max(0); return lo, hi, np.maximum(.004, .1 * (hi - lo))


def layout(kind="human", seed=0, copies=1, gen=None):
    """回傳 (模型, 每條線的 tendon 編號, 每條線的最大力, 來自哪塊肌肉)。gen：全亂時每條線重抽過幾次（見 regrow.py）。"""
    h, act, F, paths = human(); g = np.random.default_rng(seed + 5000); used = np.unique(h.wrap_objid[h.wrap_type == mujoco.mjtWrap.mjWRAP_SITE]); body = h.site_bodyid; pool = {b: h.site_pos[used[body[used] == b]] for b in np.unique(body[used])}
    if kind == "full":
        s = base_spec()
        for a in list(s.actuators): s.delete(a)
        for i in act: s.delete(s.tendon(h.tendon(i).name))
        src = np.repeat(np.arange(len(act)), copies)
        for n, i in enumerate(src):
            t = s.add_tendon(name=f"line{n}"); last = -1; gl = np.random.default_rng([seed, n, 0 if gen is None else int(gen[n])])
            for o in paths[i]:
                b = int(body[o])
                if b == last: continue                                # 連續在同一塊骨頭上只留一點
                last = b; lo, hi, e = box(pool, b); s.body(h.body(b).name).add_site(name=f"p{n}_{b}", pos=gl.uniform(lo - e, hi + e)); t.wrap_site(f"p{n}_{b}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); m = s.compile()
        ids = np.array([m.tendon(f"line{n}").id for n in range(len(src))]); f = np.maximum(F[src] / copies, 20.)
    else:
        m = base_spec().compile(); ids, f, src = act, F, np.arange(len(act))
        if kind == "half":
            spread = np.array([max(pool[body[i]].std(0).mean(), .003) for i in used]); m.site_pos[used] += .5 * spread[:, None] * g.standard_normal((len(used), 3))
        else: assert kind == "human"
    m.opt.timestep = 5e-4; m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST; m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_ACTUATION); return m, ids, f, src


class Skeleton:
    """聯動關節：71 個獨立關節決定全部關節角。"""
    def __init__(s, m):
        s.m = m; on = m.eq_active0.astype(bool); s.dep = m.eq_obj1id[on]; s.drv = m.eq_obj2id[on]; s.c = m.eq_data[on, :5]; s.ind = np.array([j for j in range(m.njnt) if j not in set(s.dep)]); s.n = len(s.ind); pos = {j: k for k, j in enumerate(s.ind)}
        s.names = [m.joint(j).name for j in s.ind]; s.hand = np.array([is_hand(n) for n in s.names]); s.range = m.jnt_range[s.ind]; s.free = s.drv >= 0; s.src = np.array([pos.get(j, 0) for j in s.drv]); assert all(j in pos for j in s.drv[s.free]) and (m.jnt_qposadr == np.arange(m.njnt)).all()
        s.G0 = np.zeros((m.nv, s.n)); s.G0[s.ind, np.arange(s.n)] = 1; s.qi0 = m.qpos0[s.ind]

    def full(s, q):
        x = np.where(s.free, q[s.src] - s.qi0[s.src], 0.); c = s.c; o = np.empty(s.m.nq); o[s.ind] = q; o[s.dep] = s.m.qpos0[s.dep] + c[:, 0] + x * (c[:, 1] + x * (c[:, 2] + x * (c[:, 3] + x * c[:, 4])))
        G = s.G0.copy(); G[s.dep, s.src] += np.where(s.free, c[:, 1] + x * (2 * c[:, 2] + x * (3 * c[:, 3] + x * 4 * c[:, 4])), 0.); return o, G


def lines(m, d, ids):
    """目前姿勢下的線長 L 與 dL/dq（稀疏）。"""
    J = sp.csr_matrix((d.ten_J, m.ten_J_colind, np.r_[m.ten_J_rowadr, m.nJten]), shape=(m.ntendon, m.nv)); return d.ten_length[ids].copy(), J[ids]


class Plant:
    def __init__(s, kind="human", seed=0, copies=1, dead=0., gen=None, **over):
        s.p = p = {**P, **over}; s.m, s.ids, s.F, s.src = layout(kind, seed, copies, gen); m = s.m; s.d = mujoco.MjData(m); s.sk = Skeleton(m); s.nj = s.sk.n; s.nl = len(s.ids); s.dt = m.opt.timestep; s.kind = kind
        s.rng = np.random.default_rng(seed); g = np.random.default_rng(seed + 10000); s.bias = np.radians(p["enc_bias"]) * g.standard_normal(s.nj); s.tg = 1 + p["ten_gain"] * g.standard_normal(s.nl)
        s.dead = np.zeros(s.nl, bool); s.dead[g.permutation(s.nl)[:round(dead * s.nl)]] = True; s.k = p["k"] * s.F; s.mass = p["m"] * s.F; s.v = np.zeros(s.nl); s.u = np.zeros(s.nl); s.ucmd = np.zeros(s.nl)
        s.ext = 0.; s.q0 = np.clip(s.sk.qi0, s.sk.range[:, 0], s.sk.range[:, 1]); s.d.qpos[:], _ = s.sk.full(s.q0); mujoco.mj_forward(m, s.d); s.L0, J = lines(m, s.d, s.ids); s.J0 = J
        s.cross = (abs(J @ s.sk.G0) > 1e-6).astype(float)
        if sp.issparse(s.cross): s.cross = s.cross.toarray()

    def reset(s, q):
        s.d.qpos[:], _ = s.sk.full(q); s.d.qvel[:] = 0; mujoco.mj_forward(s.m, s.d); L, _ = lines(s.m, s.d, s.ids); xj = s.L0 - L; T = np.where(s.dead, 0, s.p["amin"] * s.F); s.s = xj + T / (2 * s.k); s.x = s.s + T / (2 * s.k); s.Tin = T.copy(); s.Tout = T.copy(); s.v[:] = 0; s.u[:] = T; s.ucmd[:] = T

    @property
    def q(s): return s.d.qpos[s.sk.ind]

    def step(s):
        p, m, d, dt = s.p, s.m, s.d, s.dt; mujoco.mj_step1(m, d); L, J = lines(m, d, s.ids); xj = s.L0 - L; k = 2 * s.k; c = np.exp(p["mu"] * (p["wrap0"] + s.cross @ np.abs(s.q - s.q0)))
        Ti = np.maximum(k * (s.x - s.s), 0); To = np.maximum(k * (s.s - xj), 0); up = Ti > c * To; dn = Ti * c < To
        s.s = np.where(up, (s.x + c * xj) / (1 + c), np.where(dn, (c * s.x + xj) / (1 + c), s.s)); s.s = np.where(s.x <= xj, xj, s.s); live = ~s.dead
        s.Tin = np.maximum(k * (s.x - s.s), 0) * live; s.Tout = np.maximum(k * (s.s - xj), 0) * live
        s.u += (s.ucmd - s.u) * min(1, dt / p["tau_i"]); lim = 1.25 * s.F; f = np.clip(s.u, -lim * np.clip(1 + s.v / p["vmax"], 0, 1), lim * np.clip(1 - s.v / p["vmax"], 0, 1)); f = f * live
        vf = s.v + dt / s.mass * (f - s.Tin); s.v = np.sign(vf) * np.maximum(np.abs(vf) - p["gear"] / p["m"] * dt, 0); s.x = s.x + dt * s.v
        d.qfrc_applied[:] = s.ext - (J.T @ s.Tout); mujoco.mj_step2(m, d)

    def read_q(s): return s.q + s.bias + np.radians(s.p["enc_noise"]) * s.rng.standard_normal(s.nj)
    def read_T(s): return s.Tin * s.tg + s.p["ten_noise"] * s.F * s.rng.standard_normal(s.nl)
