# -*- coding: utf-8 -*-
"""
脊髓 / 小腦層：把大模型的低頻下行信號變成 500 Hz 的肌肉驅動與電機力矩
====================================================================
這一層是人工設計的（不是學出來的，也不是大模型寫的）。三種身體用同一套，唯一差別是力矩由誰出：
  1. 節律：對角步態相位振盪器，步頻由下行信號給。
  2. 姿態：把「想要的軀幹運動」換成支撐腳的地面反力（摩擦錐內的最小二乘），再換成關節力矩。
  3. 擺動腿：腳的落點 = 髖下方 + 速度修正；足端軌跡 PD。
  4. 肌肉協同：每條腿解「力矩 = 力臂 × 肌力、肌力 ≥ 0、Σ(力/最大力)² 最小」，加共收縮底張力，再反查成神經驅動 E。
  5. 反射：Ia 牽張（被動拉長就加驅動）、Ib 力回饋（實際張力不足就補），都吃傳入延遲。
  6. 大模型可以直接對任一塊肌肉追加驅動（descending bias），也能調共收縮、反射增益、重心偏移。
"""
from __future__ import annotations
import json, math, os
import numpy as np
import mujoco
from numba import njit
from model import Body, LEGS, SIGN, JNT, HIP_X, HIP_Y, MOTOR, Q0, L1, L2, L3, R_FOOT
from neuromuscular import Muscles, _fl

G = 9.81
CMD0 = dict(vx=0.0, vy=0.0, yaw_rate=0.0, height=0.325, pitch=0.0, step_height=0.05, cadence=2.4, gait="stand",
            tone=0.03, reflex=1.0, lean_x=0.0, lean_y=0.0, drive={})
LIM = dict(vx=(-0.4, 0.8), vy=(-0.3, 0.3), yaw_rate=(-0.8, 0.8), height=(0.24, 0.35), pitch=(-0.25, 0.25), step_height=(0.02, 0.10),
           cadence=(1.5, 3.5), tone=(0.0, 0.25), reflex=(0.0, 2.0), lean_x=(-0.05, 0.05), lean_y=(-0.04, 0.04))


# 脊髓層增益（tune.py 對每種身體各自搜尋，寫在 gains.json）
GAIN0 = dict(tl=1.0, lead=0.35, ia=0.35, ib=0.25, fvc=1.0, lam=4000.0, kp=330.0, kd=11.0, ma=0.16, hz=110.0, hd=14.0, rp=260.0, rd=26.0, kv=7.0, raib=0.10, jd=0.03, capf=0.5, tone=0.03, land=1.0, ramp=0.025, hipd=0.0)


# 損傷適應：張力長期達不到預期的肌肉，把它的可用力調低，讓分擔層改找別的肌肉（adapt=None 時關閉）
ADAPT0 = dict(tau=0.5, fmin=0.08, thr=0.75)
SLEW = dict(vx=1.0, vy=0.8, yaw_rate=3.0, height=0.15, pitch=0.6, lean_x=0.15, lean_y=0.15)


@njit(cache=True, fastmath=True)
def grf(A, w, Wd, con, fzmax, mu, f, it=120):
    """min |Wd(A f − w)|² + ε|f|²，f 在各腳摩擦錐（四稜錐）內。投影梯度，暖啟動。"""
    n = 12
    AW = np.zeros((6, n))
    for i in range(6):
        for j in range(n):
            AW[i, j] = A[i, j] * Wd[i]
    H = AW.T @ AW
    for i in range(n):
        H[i, i] += 1e-3
    b = AW.T @ (w * Wd)
    L = 0.0
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += abs(H[i, j])
        L = max(L, s)
    y = f.copy(); fo = f.copy(); t = 1.0
    for _ in range(it):
        fn = y - (H @ y - b) / L
        for l in range(4):
            if con[l] <= 0:
                fn[3 * l] = fn[3 * l + 1] = fn[3 * l + 2] = 0.0; continue
            z = min(max(fn[3 * l + 2], 0.0), fzmax * con[l]); fn[3 * l + 2] = z
            for q in (0, 1):
                fn[3 * l + q] = min(max(fn[3 * l + q], -mu * z), mu * z)
        tn = 0.5 * (1 + math.sqrt(1 + 4 * t * t)); y = fn + (t - 1) / tn * (fn - fo); fo = fn; t = tn
    return fo


@njit(cache=True)
def share(R, tau, cap, amin, x, lam, it=60):
    """肌肉分擔：min Σx² + λ|Rᵀ(cap·x) − τ|²，amin ≤ x ≤ 1（x = 相對可用力的激活）。原始有效集法，x 為暖啟動。"""
    nm = R.shape[0]; nt = R.shape[1]; Q = np.zeros((nm, nt)); H = np.zeros((nm, nm)); b = np.zeros(nm)
    for i in range(nm):
        x[i] = min(max(x[i], amin[i]), 1.0)
        for t in range(nt):
            Q[i, t] = R[i, t] * cap[i]; b[i] += lam * Q[i, t] * tau[t]
    for i in range(nm):
        for k in range(nm):
            H[i, k] = 1.0 if i == k else 0.0
            for t in range(nt):
                H[i, k] += lam * Q[i, t] * Q[k, t]
    fixed = np.zeros(nm, np.int64)
    for i in range(nm):
        fixed[i] = -1 if x[i] <= amin[i] else (1 if x[i] >= 1.0 else 0)
    for _ in range(it):
        g = H @ x - b; A = H.copy(); r = g.copy()
        for i in range(nm):
            if fixed[i] != 0:
                A[i, :] = 0.0; A[:, i] = 0.0; A[i, i] = 1.0; r[i] = 0.0
        d = -np.linalg.solve(A, r); a = 1.0; hit = -1
        for i in range(nm):                                         # 走到第一個碰到的邊界
            if fixed[i] == 0 and d[i] != 0.0:
                q = ((1.0 if d[i] > 0 else amin[i]) - x[i]) / d[i]
                if q < a:
                    a = max(q, 0.0); hit = i
        x += a * d
        if hit >= 0:
            fixed[hit] = 1 if d[hit] > 0 else -1; x[hit] = 1.0 if d[hit] > 0 else amin[hit]
            continue
        g = H @ x - b; worst = 1e-6; w = -1                         # 子空間最優：放開乘子符號最不對的那塊
        for i in range(nm):
            v = -g[i] if fixed[i] == -1 else (g[i] if fixed[i] == 1 else 0.0)
            if v > worst:
                worst = v; w = i
        if w < 0:
            break
        fixed[w] = 0
    return x


def load_gains(kind):
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gains.json")
    return json.load(open(p)).get(kind, {}) if os.path.exists(p) else {}


class Robot:
    def __init__(self, kind="hybrid", seed=0, world="", tech=None, d_eff=0.008, d_aff=0.008, ctrl_every=4, pose=(0, 0, 0), payload=0.0, nf=None, motor_delay=0.001, motor_pred=0.0, gains=None, adapt=None):
        kw = {} if nf is None else dict(nf=nf)
        self.g = {**GAIN0, **(load_gains(kind) if gains is None else gains)}
        self.b = Body(kind, world=world, payload=payload, **kw)
        self.b.reset(*pose)
        self.m, self.d = self.b.m, self.b.d
        self.mu = Muscles(self.b, seed, d_eff, d_aff, tech) if self.b.nmus else None
        self.cmd = {**CMD0, "tone": self.g["tone"]}; self.cs = dict(self.cmd); self.dt = self.m.opt.timestep; self.every = ctrl_every; self.k = 0
        self.phase = 0.0; self.off = np.array([0, .5, .5, 0]); self.duty = 0.60
        self.sw0 = np.zeros((2, 4, 3)); self.was = np.ones((2, 4), bool); self.f = np.zeros((2, 12))
        self.motor_pred = motor_pred                                  # 電機側的前向預測（預設 0：真實關節環只有約 1 ms）
        self.nmot = len(self.b.mot); self.tm = np.zeros((4, self.nmot)); self.tm_cmd = np.zeros((4, self.nmot)); self.tlim = np.full((4, self.nmot), MOTOR["tau_max"])   # 每個電機的力矩上限（損傷實驗會調低）
        self.mbuf = np.zeros((max(1, round(motor_delay / self.dt)), 4, self.nmot))
        self.nm = len(self.b.mus)
        if self.nm:
            self.x = np.zeros((4, self.nm)); self.E = np.zeros(self.b.nmus); self.a_prev = np.zeros((4, self.nm)); self.Fdes = np.zeros(self.b.nmus)
            self.tau_lead = 0.5 * float(np.mean(self.mu.T)); self.tl = d_eff + min(0.4 * float(np.mean(self.mu.T)), 0.06); self.tl *= self.g["tl"]; self.capf = None
        self.e_mot = 0.0; self.w_mot = 0.0; self.ps = self.d.qpos[0:2].copy(); self.yaw_d = pose[2]; self.weak = np.ones(self.b.nmus)   # 學到的每塊肌肉剩餘能力（1 = 正常）
        self.adapt = {**ADAPT0, **adapt} if adapt is not None else None; self.fr = np.ones(self.b.nmus); self.tl_sens = d_eff + d_aff + 0.02; self.Fd_buf = []
        self.pd = np.array(self.d.qpos[:2]); self.ramp = np.zeros((2, 4)); self.tau_des = np.zeros((4, 4)); self.tau_act = np.zeros((4, 4)); self.push = None
        self.v_f = np.zeros(3); self.fell = None; self.torque_err = [0.0, 0.0]

    # ---- 外部介面 ----
    def set_cmd(self, c):
        for k, v in c.items():
            if k in LIM:
                self.cmd[k] = float(np.clip(v, *LIM[k]))
            elif k == "gait" and v in ("stand", "trot"):
                if v == "trot" and self.cmd["gait"] == "stand":
                    self.phase = 0.0
                if v == "stand" and self.cmd["gait"] == "trot":
                    self.pd = self.d.qpos[:2].copy()
                self.cmd["gait"] = v
            elif k == "drive":
                self.cmd["drive"] = {n: float(np.clip(x, -0.3, 0.5)) for n, x in v.items() if n in self.b.names}

    def base(self):
        d = self.d; R = d.xmat[self.b.torso].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0]); c, s = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        up = Rz.T @ R[:, 2]
        roll = -up[1]; pitch = up[0]                               # 小角近似：roll>0 右側低；pitch>0 頭低
        return R, Rz, yaw, roll, pitch

    # ---- 500 Hz 脊髓 ----
    def control(self):
        """肌肉有傳導 + 激活延遲（約 16 ms），所以肌肉用「預測 tl 之後」的力矩，電機用當下的力矩。"""
        b = self.b; dtc = self.dt * self.every
        for k, rate in SLEW.items():                                # 下行信號是階梯，脊髓先把它抹成斜坡
            self.cs[k] += float(np.clip(self.cmd[k] - self.cs[k], -rate * dtc, rate * dtc))
        for k in ("step_height", "cadence", "gait", "tone", "reflex", "drive"):
            self.cs[k] = self.cmd[k]
        c = self.cs
        if c["gait"] == "trot":
            self.phase = (self.phase + c["cadence"] * dtc) % 1.0
        self.yaw_d += c["yaw_rate"] * dtc
        self.v_f += (self.d.qvel[:3] - self.v_f) * min(1, dtc / 0.03)
        self.contact = self._contacts()
        idx = [JNT.index(j) for j in b.mot]
        if self.nm:
            tau_mu = self.wanted(self.tl, 0, dtc)
            self.muscle_drive(tau_mu, dtc); self.tau_des = tau_mu
        if self.nmot:
            t = self.wanted(self.motor_pred, 1, dtc)
            if not self.nm:
                self.tau_des = t
            t = t[:, idx].copy()
            if self.nm:                                             # 混合身體：雙關節肌在髖上的力矩由髖電機抵掉（張力感測走電線，不經神經延遲）
                t -= np.einsum("lm,lmj->lj", self.mu.Fm.reshape(4, -1), self.Rm)[:, idx]
            self.tm_cmd = np.clip(t, -self.tlim, self.tlim)

    def _contacts(self):
        d = self.d; g = d.contact.geom[: d.ncon]; ok = d.contact.dist[: d.ncon] < 1e-3
        return np.array([bool((ok & ((g == f).any(1))).any()) for f in self.b.foot])

    def wanted(self, tl, ch, dtc):
        """此刻 + tl 秒時想要的 16 個關節力矩（前向模型 = 用目前速度外推）。ch：兩個時間通道各自的擺動起點與加載狀態。"""
        b, m, d, c = self.b, self.m, self.d, self.cs
        R, Rz, yaw, roll, pitch = self.base()
        v = d.qvel[:3]; w = R @ d.qvel[3:6]; wl = Rz.T @ w
        vl = Rz.T @ v; vfl = Rz.T @ self.v_f
        com = d.subtree_com[b.torso].copy()
        feet = d.site_xpos[b.sole].copy()
        yaw += tl * wl[2]; roll += tl * wl[0]; pitch += tl * wl[1]
        self.yaw_d = yaw + np.clip((self.yaw_d - yaw + math.pi) % (2 * math.pi) - math.pi, -.35, .35)
        vd = np.array([c["vx"], c["vy"], 0.0])
        trot = c["gait"] == "trot"
        ph = (self.phase + tl * c["cadence"] * trot + self.off) % 1.0
        stance = (ph < self.duty) if trot else np.ones(4, bool)
        # 支撐腳加載係數：觸地後 20 ms 線性加上
        ramp = self.ramp[ch] = np.where(stance, np.minimum(self.ramp[ch] + dtc / self.g["ramp"], 1.0), 0.0)
        late = trot & (ph > self.duty - 0.06) & stance
        con = np.where(late, np.minimum(ramp, (self.duty - ph) / 0.06), ramp)
        con = np.maximum(con, 0.05) * stance
        # 期望的軀幹力/力矩（航向座標系）
        M = b.mass
        gz = np.mean(feet[stance, 2]) - R_FOOT if stance.any() else 0.0
        h = d.qpos[2] + tl * vl[2] - gz
        Fw = np.zeros(6)
        if trot:
            Fw[0] = self.g["kv"] * M * (vd[0] - vfl[0]); Fw[1] = self.g["kv"] * M * (vd[1] - vfl[1])
        else:
            tgt = np.mean(feet, 0)[:2] + (Rz @ np.array([c["lean_x"], c["lean_y"], 0]))[:2]
            e = Rz.T @ np.r_[tgt - com[:2], 0] - tl * vl
            Fw[0] = M * (40 * e[0] - 9 * vl[0]); Fw[1] = M * (40 * e[1] - 9 * vl[1])
        Fw[2] = M * (G + self.g["hz"] * (c["height"] - h) - self.g["hd"] * vl[2])
        I = np.array([.05, .16, .18]) * M / 8
        Fw[3] = I[0] * (self.g["rp"] * (0 - roll) - self.g["rd"] * wl[0]); Fw[4] = I[1] * (self.g["rp"] * (c["pitch"] - pitch) - self.g["rd"] * wl[1])
        Fw[5] = I[2] * (120 * (self.yaw_d - yaw) + 18 * (c["yaw_rate"] - wl[2]))
        A = np.zeros((6, 12)); off = Rz @ np.array([c["lean_x"], c["lean_y"], 0]) * (1 if trot else 0)
        for l in range(4):
            r = Rz.T @ (feet[l] - com - off)
            A[:3, 3 * l:3 * l + 3] = np.eye(3)
            A[3:, 3 * l:3 * l + 3] = [[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]]
        f = grf(A, Fw, np.array([1., 1., 1.5, 14., 10., 6.]), con.astype(float), 2.2 * M * G, 0.6, self.f[ch])
        self.f[ch] = f
        tau = np.zeros((4, 4)); Jp = np.zeros((3, m.nv)); hipw = d.xpos[b.torso]
        Tst = self.duty / c["cadence"]
        for l in range(4):
            fx, sy = SIGN[LEGS[l]]
            va = b.vadr[l]; qd = d.qvel[va]; q = d.qpos[b.qadr[l]] + tl * qd
            mujoco.mj_jacSite(m, d, Jp, None, b.sole[l]); J = Jp[:, va]
            if stance[l]:
                tau[l] = -J.T @ (Rz @ f[3 * l:3 * l + 3])
                tau[l] += np.array([0, 0, 0, 1.2 * (-0.6 * q[2] - q[3]) - 0.02 * qd[3]]) - self.g["jd"] * qd - self.g["hipd"] * np.array([1, 1, 0, 0]) * (qd - np.array([0, (vfl[0]) / 0.33, 0, 0]))   # 髖的虛擬阻尼（扣掉走路本身的擺速）
                self.was[ch][l] = True
            else:
                if self.was[ch][l]:
                    self.sw0[ch][l] = feet[l]; self.was[ch][l] = False
                Tsw = self.g["land"] * (1 - self.duty) / c["cadence"]; s = min(1.0, (ph[l] - self.duty) / (1 - self.duty) / self.g["land"])   # 提早落腳，留時間給肌肉預激活
                rem = (1 - s) * Tsw
                hip = np.array([fx * HIP_X, sy * (HIP_Y + 0.012), 0])
                va_l = vfl + np.array([-c["yaw_rate"] * hip[1], c["yaw_rate"] * hip[0], 0])
                vdl = vd + np.array([-c["yaw_rate"] * hip[1], c["yaw_rate"] * hip[0], 0])
                tg = hip + np.array([c["lean_x"] * -1, c["lean_y"] * -1, 0]) + va_l * (Tst / 2 + rem) + self.g["raib"] * (va_l - vdl) * np.array([1, 1.3, 0])
                tg = d.qpos[:3] + Rz @ tg; tg[2] = R_FOOT + gz - 0.004
                u = s * s * s * (10 - 15 * s + 6 * s * s); du = 30 * s * s * (1 - s) ** 2 / Tsw; ddu = 60 * s * (1 - s) * (1 - 2 * s) / Tsw ** 2
                p0 = self.sw0[ch][l]; pd = p0 + (tg - p0) * u; vdft = (tg - p0) * du; ad = (tg - p0) * ddu
                hh = c["step_height"]
                pd[2] += hh * 16 * s * s * (1 - s) ** 2; vdft[2] += hh * 32 * s * (1 - s) * (1 - 2 * s) / Tsw; ad[2] += hh * 32 * (1 - 6 * s + 6 * s * s) / Tsw ** 2
                vf = Jp @ d.qvel
                F = self.g["kp"] * (pd - feet[l] - tl * vf) + self.g["kd"] * (vdft - vf) + self.g["ma"] * ad
                tau[l] = J.T @ F + d.qfrc_bias[va]
                tau[l] += np.array([0, 0, 0, 1.0 * (-0.6 * q[2] - q[3]) - 0.015 * qd[3]])
        tau = np.clip(tau, -11, 11)
        if ch == 0 or not self.nm:
            self.stance = stance
        return tau

    def muscle_drive(self, tau, dtc):
        b, mu, c = self.b, self.mu, self.cs
        J = b.tendon_jac().reshape(4, self.nm, b.nf, -1).mean(2)   # 整塊肌肉的平均力臂
        self.Rm = -np.stack([J[l][:, b.vadr[l]] for l in range(4)])
        cover = [i for i, j in enumerate(JNT) if j not in b.mot]
        sl, sv, sF = mu.sens
        fl = np.exp(-((mu.lmm - 1) / mu.tech["w"]) ** 2); vv = np.clip(mu.vm, -.6, 1)
        fv = 1 + self.g["fvc"] * (np.where(vv <= 0, (1 + vv) / (1 - vv / .25), 1 + .45 * vv / (np.abs(vv) + .06)) - 1)
        cap = (b.Fmax * mu.tech["sigma"] * np.maximum(fl * np.minimum(fv, 1.2), 0.12)).reshape(4, self.nm)
        if self.adapt:
            self.learn_damage(sF, dtc); cap = cap * self.weak.reshape(4, self.nm)
        self.capf = cap if self.capf is None else self.capf + self.g["capf"] * (cap - self.capf); cap = self.capf
        l1 = mu.lmm - 1                                             # 被拉長的肌肉有被動張力，先從力矩需求裡扣掉
        Fp = (b.Fmax * mu.tech["sigma"] * np.where(l1 > 0, np.expm1(4 * l1 / .6) / math.expm1(4), 0)).reshape(4, self.nm)
        a = np.zeros((4, self.nm))
        amin = np.full(self.nm, c["tone"])
        for l in range(4):
            a[l] = share(self.Rm[l][:, cover], tau[l, cover] - Fp[l] @ self.Rm[l][:, cover], cap[l], amin, self.x[l].copy(), self.g["lam"])
        self.x = a
        # 前饋超前：抵消一部分抽動時間常數
        lead = np.clip(a + self.tau_lead * (a - self.a_prev) / dtc * self.g["lead"], 0, 1)
        self.a_prev += (a - self.a_prev) * 0.35
        self.Fdes = (a * cap + Fp).ravel()
        E = mu.drive_for(lead.ravel())
        g = c["reflex"]
        E = E + g * (self.g["ia"] * np.maximum(sv, 0) * (E > 0.02) + self.g["ib"] * np.clip((self.Fdes - sF) / (b.Fmax * mu.tech["sigma"]), -.4, .4))
        for n, x in c["drive"].items():
            E[b.names.index(n)] += x
        self.E = np.clip(E, 0, 1)

    def learn_damage(self, sF, dtc):
        """只用機上訊號：延遲後的腱器官張力 ÷ 同一時刻想要的張力，再和另外三條腿的同名肌肉比（扣掉共同的追蹤誤差）。"""
        A = self.adapt; F0 = self.b.Fmax * self.mu.tech["sigma"]
        self.Fd_buf.append(self.Fdes / self.weak)       # 除回去：和「沒受傷時該有的張力」比，估計才不會自我抵消
        n = max(1, round(self.tl_sens / dtc))
        Fd = self.Fd_buf.pop(0) if len(self.Fd_buf) > n else self.Fd_buf[0]
        on = Fd > A["fmin"] * F0
        self.fr += np.where(on, dtc / A["tau"] * (np.clip(sF / np.maximum(Fd, 1e-6), 0, 1.5) - self.fr), 0)
        q = self.fr.reshape(4, self.nm); w = np.clip(q / np.maximum(np.median(q, 0), .2), .08, 1)
        self.weak += np.minimum(dtc / .2, 1) * (np.where(w < A["thr"], w, 1.0).ravel() - self.weak)

    # ---- 0.5 ms 物理 ----
    def step(self):
        m, d, b = self.m, self.d, self.b
        mujoco.mj_step1(m, d)
        if self.nm:
            if self.k == 0:
                self.mu.step(np.zeros(b.nmus), d.ten_length[b.ten_f])
            else:
                self.mu.step(self.E, d.ten_length[b.ten_f])
        if self.k % self.every == 0:
            self.control()
        if self.nm:
            d.ctrl[b.act_f] = -self.mu.F
        if self.nmot:
            i = self.k % len(self.mbuf); t = self.mbuf[i].copy(); self.mbuf[i] = self.tm_cmd
            self.tm += (t - self.tm) * self.dt / MOTOR["tau_c"]
            idx = [JNT.index(j) for j in b.mot]; w = d.qvel[b.vadr[:, idx]]
            lim = MOTOR["tau_max"] * np.clip(1.6 * (1 - np.abs(w) / MOTOR["w_max"]), 0, 1)
            tm = np.where(self.tm * w > 0, np.clip(self.tm, -lim, lim), self.tm); self.tm_out = tm
            d.ctrl[b.act_m] = tm.ravel()
            p = tm * w
            self.e_mot += self.dt * float(((tm / MOTOR["Km"]) ** 2 + np.where(p > 0, p, 0.5 * p)).sum())   # 銅損 + 機械功（制動回收一半）
            self.w_mot += self.dt * float(np.maximum(p, 0).sum())
        d.xfrc_applied[b.torso] = 0
        if self.push and self.push[0] <= d.time < self.push[0] + self.push[3]:
            d.xfrc_applied[b.torso, 0:2] = self.push[1:3]
        mujoco.mj_step2(m, d)
        self.k += 1
        if self.fell is None:
            up = d.xmat[b.torso][8]
            if up < 0.55 or d.qpos[2] < 0.15:
                self.fell = d.time
        return self.fell

    def energy(self):
        return dict(muscle=self.mu.energy if self.nm else 0.0, motor=self.e_mot)


if __name__ == "__main__":
    import sys, time
    for kind in sys.argv[1:] or ["motor", "hybrid", "muscle"]:
        for vx in (0.0, 0.35):
            r = Robot(kind); t = time.time(); r.set_cmd(dict(height=.325)); T = 4.0; log = []
            while r.d.time < T:
                if r.k == 2000:
                    r.set_cmd(dict(gait="trot", vx=vx))
                r.step()
                if r.k % 200 == 0:
                    _, _, yaw, ro, pi = r.base(); log.append((r.d.qpos[2], ro, pi, yaw))
                if r.fell: break
            lg = np.array(log)
            print(f"{kind:7s} vx {vx}: fell {r.fell} x {r.d.qpos[0]:+.2f} y {r.d.qpos[1]:+.2f} z {lg[-10:,0].mean():.3f} roll/pitch rms {np.sqrt((lg[10:,1:3]**2).mean(0)).round(3)} yaw {lg[-1,3]:+.2f} E {r.energy()} spk {r.mu.nspk if r.mu else 0} wall {time.time()-t:.1f}s")
