# -*- coding: utf-8 -*-
"""
生理激發鏈（每 0.5 ms 一步，numba）
================================
  肌肉驅動 E（脊髓輸出，0–1）
   → 傳出神經延遲
   → 運動神經元池：每塊肌肉 NMU 個運動單位，募集閾值按指數分佈（大小原則：小而慢的先、大而快的後），
     超過閾值後放電率隨 E 線性上升，逐個產生帶抖動的動作電位
   → 每個動作電位觸發一次抽動：臨界阻尼二階系統（鈣濃度），再經 S 形鈣–力關係（低頻不完全強直、高頻融合）
   → 運動單位的領地散佈在多條肌束上：肌束激活 = Σ 領地權重 × 單位激活 × 疲勞後剩餘能力
   → 肌束：Hill 型（主動力–長、力–速、被動彈性、纖維阻尼），與自己的肌腱串聯；纖維長度是狀態，隱式求解
   → 肌腱力作用到骨頭（MuJoCo 的 3D 走線）
  感覺回傳：Ia（纖維長度變化率）、Ib（肌腱力），各有傳入延遲，供脊髓反射使用。

參數出處：募集與放電率結構 Fuglevand, Winter & Patla 1993；肌腱/纖維曲線 Millard et al. 2013 的簡化形式。
收縮時間取小型四足動物量級（18–45 ms），不是人手的 30–90 ms。
"""
from __future__ import annotations
import math
import numpy as np
from numba import njit

NMU = 120
RR = 30.0            # 募集閾值範圍（最大/最小）
RP = 40.0            # 運動單位力量範圍
E_REC = 0.70         # 最後一個單位在 E = 0.7 時加入
X50, NX = 0.60, 3.0  # 鈣–力關係


def ca_force(x):
    return x ** NX / (x ** NX + X50 ** NX)


@njit(cache=True, fastmath=True)
def _fl(l, w):
    return math.exp(-((l - 1.0) / w) ** 2)


@njit(cache=True, fastmath=True)
def _fp(l):
    if l <= 1.0:
        return 0.0
    return (math.exp(4.0 * (l - 1.0) / 0.6) - 1.0) / (math.exp(4.0) - 1.0)


@njit(cache=True, fastmath=True)
def _ft(e):
    """肌腱：應變 e → 正規化力；3.3% 應變時為 1，前段為趾區。"""
    if e <= 0:
        return 0.0
    e0 = 0.033
    if e < 0.4 * e0:
        return 0.2 * (e / (0.4 * e0)) ** 2
    return 0.2 + (e - 0.4 * e0) * (0.8 / (0.6 * e0))


@njit(cache=True, fastmath=True)
def _fv(v):
    """v：以 vmax 正規化，縮短為負。"""
    if v <= 0:
        if v < -1:
            return 0.0
        return (1 + v) / (1 - v / 0.25)
    return 1.0 + 0.45 * v / (v + 0.06)


@njit(cache=True, fastmath=True)
def step_units(Ed, dt, n_mu, rte, mfr, pfr, gain, T, xpk, fat, rec, alive,
               ph, isi, x1, x2, cap, act, spikes, rng):
    """運動神經元池 + 抽動。Ed[m]：延遲後的驅動。輸出 act[m,u]、spikes[m,u]。"""
    M = Ed.shape[0]
    for m in range(M):
        e = Ed[m]
        for u in range(n_mu):
            r = 0.0
            if e >= rte[u] and alive[m, u] > 0:
                r = min(mfr[u] + gain[u] * (e - rte[u]), pfr[u])
            sp = 0
            if r > 0:
                ph[m, u] += r * dt
                if ph[m, u] >= isi[m, u]:
                    ph[m, u] -= isi[m, u]; sp = 1
                    rng[0] = (rng[0] * 1103515245 + 12345) & 0x7FFFFFFF
                    isi[m, u] = 1.0 + 0.15 * 1.732 * (2.0 * rng[0] / 2147483647.0 - 1.0)
            spikes[m, u] = sp
            w = 1.0 / (0.5 * T[u])                              # 二階臨界阻尼，總時間常數 T
            x1[m, u] += dt * w * (-x1[m, u]) + sp * w * T[u]
            x2[m, u] += dt * w * (x1[m, u] - x2[m, u])
            x = x2[m, u]; y = x * x * x
            a = y / (y + X50 ** 3) / xpk[u]
            if a > 1:
                a = 1.0
            cap[m, u] += dt * (-fat[u] * a * cap[m, u] + rec * (1 - cap[m, u]))
            act[m, u] = a * cap[m, u] * alive[m, u]


@njit(cache=True, fastmath=True)
def step_fascicles(Lmt, act, W, dt, nf, F0, lopt, Lts, wfl, vmax, beta, lm, F, vout, a_f):
    """每條肌束的纖維–肌腱平衡，後向歐拉 + 牛頓法求纖維速度。"""
    N = Lmt.shape[0]
    for i in range(N):
        m = i // nf; k = i % nf
        a = 0.0
        for u in range(act.shape[1]):
            a += W[m, k, u] * act[m, u]
        a_f[i] = a
        A = a * _fl(lm[i], wfl) ; P = _fp(lm[i])
        lo = -1.5; hi = 1.5; v = vout[i]
        c = lopt[i] * vmax * dt
        for _ in range(25):
            e = (Lmt[i] - lm[i] * lopt[i] - c * v) / Lts[i] - 1.0
            g = _ft(e) - (A * _fv(v) + P + beta * v)
            if abs(g) < 1e-6:
                break
            if g > 0:
                lo = v
            else:
                hi = v
            h = 1e-5
            e2 = (Lmt[i] - lm[i] * lopt[i] - c * (v + h)) / Lts[i] - 1.0
            dg = (_ft(e2) - (A * _fv(v + h) + P + beta * (v + h)) - g) / h
            vn = v - g / dg
            v = vn if lo < vn < hi else 0.5 * (lo + hi)
        lm[i] += v * vmax * dt
        vout[i] = v
        F[i] = F0[i] * _ft((Lmt[i] - lm[i] * lopt[i]) / Lts[i] - 1.0)


# 人工肌肉材料：與哺乳類肌肉同體積替換。σ 等長應力(相對骨骼肌 0.3 MPa)、T 激活時間倍率、w 力–長寬度、vmax、
# eta 縮短做功效率、hold 等長維持功率（W 每 N·m 的 Fmax·lopt，乘激活）
BIO = dict(sigma=1.0, T=1.0, w=0.45, vmax=10.0)


class Muscles:
    """一副身體上全部肌肉的狀態。"""

    def __init__(self, body, seed=0, d_eff=0.008, d_aff=0.008, tech=None):
        self.b = body; self.dt = body.m.opt.timestep
        t = dict(BIO); t.update(tech or {}); self.tech = t
        M, nf = body.nmus, body.nf; self.M, self.nf = M, nf
        i = np.arange(NMU) / (NMU - 1)
        self.rte = np.exp(np.log(RR) * i) / RR * E_REC
        self.P = np.exp(np.log(RP) * i); self.P /= self.P.sum()
        self.T = (0.045 * (0.018 / 0.045) ** i) * t["T"]
        self.mfr = (8 + 7 * i) / t["T"]; self.pfr = (35 + 55 * i) / t["T"]
        self.gain = (self.pfr - self.mfr) / (1.0 - self.rte)       # E = 1 時全部到峰值放電率
        self.xpk = ca_force(self.pfr * self.T)
        self.fat = 0.004 + 0.056 * i ** 2; self.rec = 0.01        # 快單位約 17 s 掉一半，慢單位幾乎不疲勞
        g = np.random.default_rng(seed)
        ang = np.arange(nf) * 2.399963; rad = np.sqrt((np.arange(nf) + .5) / nf)
        xy = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
        W = np.zeros((M, nf, NMU))
        for m in range(M):                                         # 每個單位的領地：高斯斑塊，大單位領地更大
            r = np.sqrt(g.random(NMU)) * .9; a = g.random(NMU) * 2 * np.pi
            c = np.c_[r * np.cos(a), r * np.sin(a)]
            s = 0.25 + 0.35 * i
            w = np.exp(-((xy[:, None] - c[None]) ** 2).sum(-1) / (2 * s ** 2))
            W[m] = w / w.sum(0) * self.P * nf                      # 每單位總貢獻 = P
        self.F0f = np.repeat(body.Fmax * t["sigma"], nf) / nf * W.sum(2).ravel()
        self.W = W / W.sum(2, keepdims=True)
        L = body.d.ten_length[body.ten_f].copy()                    # 目前必須是站姿
        self.lopt = np.minimum(np.repeat(body.lopt, nf), 0.8 * L)
        self.Lts = L - self.lopt * 1.0
        self.lm = np.ones(M * nf); self.v = np.zeros(M * nf); self.F = np.zeros(M * nf); self.af = np.zeros(M * nf)
        z = lambda: np.zeros((M, NMU))
        self.ph = g.random((M, NMU)); self.isi = np.ones((M, NMU)); self.x1, self.x2, self.act, self.spk = z(), z(), z(), z()
        self.cap = np.ones((M, NMU)); self.alive = np.ones((M, NMU)); self.rng = np.array([seed * 7919 + 17], np.int64)
        self.ne, self.na = max(1, round(d_eff / self.dt)), max(1, round(d_aff / self.dt))
        self.Eb = np.zeros((self.ne, M)); self.Ab = np.zeros((self.na, 3, M)); self.Ab[:, 0] = 1; self.k = 0
        # 驅動 ↔ 穩態激活（脊髓前饋的反函數）
        self.Eg = np.linspace(0, 1, 201)
        r = np.where(self.Eg[:, None] >= self.rte, np.minimum(self.mfr + self.gain * (self.Eg[:, None] - self.rte), self.pfr), 0)
        self.ag = np.maximum.accumulate((np.minimum(ca_force(r * self.T) / self.xpk, 1) * self.P).sum(1)) + 1e-9 * np.arange(201)
        self.energy = 0.0; self.work = 0.0; self.nspk = 0
        self.mass_m = body.Fmax / 0.3e6 * body.lopt * 1060.0

    def drive_for(self, a):
        return np.interp(a, self.ag, self.Eg)

    def step(self, E, Lmt):
        """推進一步；回傳每條肌束的張力 N（≥0）。"""
        k = self.k
        Ed = self.Eb[k % self.ne].copy(); self.Eb[k % self.ne] = np.clip(E, 0, 1)
        step_units(Ed, self.dt, NMU, self.rte, self.mfr, self.pfr, self.gain, self.T, self.xpk, self.fat, self.rec, self.alive,
                   self.ph, self.isi, self.x1, self.x2, self.cap, self.act, self.spk, self.rng)
        step_fascicles(Lmt, self.act, self.W, self.dt, self.nf, self.F0f, self.lopt, self.Lts, self.tech["w"], self.tech["vmax"], 0.1,
                       self.lm, self.F, self.v, self.af)
        self.nspk += int(self.spk.sum())
        M, nf = self.M, self.nf
        Fm = self.F.reshape(M, nf).sum(1); vm = self.v.reshape(M, nf).mean(1); lm = self.lm.reshape(M, nf).mean(1)
        self.Fm, self.vm, self.lmm, self.am = Fm, vm, lm, self.af.reshape(M, nf).mean(1)
        self.sens = self.Ab[k % self.na].copy()                      # 延遲後的 (長度, 速度, 力)
        self.Ab[k % self.na] = np.stack([lm, vm, Fm])
        # 代謝功率：激活/維持熱 + 縮短熱 + 正功（量級同 Umberger 2003 的簡化；W/kg 肌肉）
        p = -(self.F * self.v * self.tech["vmax"] * self.lopt).reshape(M, nf).sum(1)
        self.pmech = p
        self.energy += self.dt * float((self.mass_m * 60.0 * self.am).sum() + np.maximum(p, 0).sum() * 1.25 + np.maximum(-p, 0).sum() * 0.0)
        self.work += self.dt * float(np.maximum(p, 0).sum())
        self.k += 1
        return self.F
