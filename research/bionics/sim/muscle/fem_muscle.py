# -*- coding: utf-8 -*-
"""
往下放大一個尺度：一塊肌肉的體積有限元（六面體，近不可壓 + 沿纖維主動應力）
=========================================================================
全身模擬把肌肉當成 NF 條互不相干的線。真的肌肉是一塊會鼓起來、纖維之間互相拉扯的軟組織。
這裡用同樣的幾何參數（等長力、肌束長、肌腱）做一塊三維肌肉，餵同樣的「逐肌束激活」和「肌腱總長」，
比較肌腱力，量出線段假設的誤差。

材料：應變能 μ/2(Ī₁−3) + K/2(J−1)²（體積項用單元平均 J，避免鎖死）+ 沿纖維的主動應力與被動應力
      （力–長、力–速曲線與 neuromuscular.py 相同）。K/μ = 150，是數值上的近不可壓（真實肌肉約 10⁵）。
積分：後向歐拉 + 修正牛頓法，左端固定；右端是剛性腱膜，接一條與線段模型相同的非線性肌腱。
"""
from __future__ import annotations
import argparse, json, math, time
import numpy as np
from numba import njit, prange
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from neuromuscular import _fl, _fp, _ft, _fv, step_fascicles

GP = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) / math.sqrt(3)
CN = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)


def mesh(F0=400.0, L0=0.045, sigma=0.3e6, taper=0.72, nc=10, nz=24):
    """梭形肌腹：截面圓形，中段面積 = F0/σ。回傳節點、單元、纖維方向、纖維密度修正、每單元截面座標。"""
    R = math.sqrt(F0 / sigma / math.pi); g = np.linspace(-1, 1, nc + 1); z = np.linspace(0, 1, nz + 1)
    prof = lambda s: R * (taper + (1 - taper) * np.sin(np.pi * s))
    X = []; UV = []
    for s in z:
        for a in g:
            for b in g:                                                   # 方形 → 圓盤
                u = a * math.sqrt(1 - b * b / 2); v = b * math.sqrt(1 - a * a / 2)
                X.append([u * prof(s), v * prof(s), s * L0]); UV.append([u, v])
    X = np.array(X); UV = np.array(UV); n = nc + 1; id = lambda k, i, j: k * n * n + i * n + j
    E = np.array([[id(k, i, j), id(k, i + 1, j), id(k, i + 1, j + 1), id(k, i, j + 1), id(k + 1, i, j), id(k + 1, i + 1, j), id(k + 1, i + 1, j + 1), id(k + 1, i, j + 1)]
                  for k in range(nz) for i in range(nc) for j in range(nc)])
    c = UV[E].mean(1); s = X[E][:, :, 2].mean(1) / L0; r = prof(s); dr = R * (1 - taper) * np.pi * np.cos(np.pi * s) / L0
    f = np.c_[c * dr[:, None], np.ones(len(E))]; f /= np.linalg.norm(f, axis=1)[:, None]
    return X, E, f, (R / r) ** 2, c, R


def precompute(X, E):
    dN = np.array([[[CN[a, i] / 8 * np.prod([1 + CN[a, j] * g[j] for j in range(3) if j != i]) for i in range(3)] for a in range(8)] for g in GP])
    J = np.einsum("gai,eaj->egij", dN, X[E]); det = np.linalg.det(J); assert det.min() > 0
    return np.einsum("gai,egji->egaj", dN, np.linalg.inv(J)), det


@njit(cache=True, fastmath=True)
def elem(xe, xo, idt, Bg, wg, f0, dens, a, sig, mu, K, wfl, vmax, fe):
    """單元節點力。xe 現在位置、xo 上一步位置（速度 = 差分，後向歐拉）。回傳平均纖維伸長比。"""
    Js = np.zeros(8); Ve = 0.0; Vc = 0.0; Fg = np.zeros((8, 3, 3)); lam = 0.0
    for g in range(8):
        F = Fg[g]
        for n in range(8):
            for i in range(3):
                for j in range(3):
                    F[i, j] += xe[n, i] * Bg[g, n, j]
        J = F[0, 0] * (F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1]) - F[0, 1] * (F[1, 0] * F[2, 2] - F[1, 2] * F[2, 0]) + F[0, 2] * (F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0])
        Js[g] = J; Ve += wg[g]; Vc += J * wg[g]
    p = K * (Vc / Ve - 1.0)
    fe[:] = 0.0
    C = np.zeros((3, 3)); t = np.zeros(3); to = np.zeros(3)
    for g in range(8):
        F = Fg[g]; J = Js[g]
        C[0, 0] = F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1]; C[0, 1] = F[1, 2] * F[2, 0] - F[1, 0] * F[2, 2]; C[0, 2] = F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0]
        C[1, 0] = F[0, 2] * F[2, 1] - F[0, 1] * F[2, 2]; C[1, 1] = F[0, 0] * F[2, 2] - F[0, 2] * F[2, 0]; C[1, 2] = F[0, 1] * F[2, 0] - F[0, 0] * F[2, 1]
        C[2, 0] = F[0, 1] * F[1, 2] - F[0, 2] * F[1, 1]; C[2, 1] = F[0, 2] * F[1, 0] - F[0, 0] * F[1, 2]; C[2, 2] = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
        I1 = 0.0
        for i in range(3):
            t[i] = 0.0; to[i] = 0.0
            for j in range(3):
                I1 += F[i, j] ** 2; t[i] += F[i, j] * f0[j]
            for n in range(8):
                q = Bg[g, n, 0] * f0[0] + Bg[g, n, 1] * f0[1] + Bg[g, n, 2] * f0[2]
                to[i] += xo[n, i] * q
        jm = max(J, 0.05) ** (-2.0 / 3.0)
        la = math.sqrt(t[0] ** 2 + t[1] ** 2 + t[2] ** 2); lo = math.sqrt(to[0] ** 2 + to[1] ** 2 + to[2] ** 2)
        ld = (la - lo) * idt / vmax
        T = sig * dens * (a * _fl(la, wfl) * _fv(ld) + _fp(la) + 0.1 * ld) / la
        lam += la / 8
        for n in range(8):
            for i in range(3):
                s = 0.0
                for j in range(3):
                    s += (mu * jm * (F[i, j] - I1 / 3.0 / J * C[i, j]) + p * C[i, j] + T * t[i] * f0[j]) * Bg[g, n, j]
                fe[n, i] += s * wg[g]
    return lam


@njit(cache=True, fastmath=True, parallel=True)
def assemble(x, xo, idt, E, B, w, f0, dens, a, sig, mu, K, wfl, vmax, fe, Ke, lam, tangent):
    """逐單元算內力；tangent 時以有限差分求 24×24 切線剛度。"""
    for e in prange(E.shape[0]):
        xe = np.zeros((8, 3)); xp = np.zeros((8, 3)); f1 = np.zeros((8, 3)); f2 = np.zeros((8, 3))
        for n in range(8):
            for i in range(3):
                xe[n, i] = x[E[e, n], i]; xp[n, i] = xo[E[e, n], i]
        lam[e] = elem(xe, xp, idt, B[e], w[e], f0[e], dens[e], a[e], sig, mu, K, wfl, vmax, f1)
        fe[e] = f1
        if tangent:
            h = 1e-9
            for n in range(8):
                for i in range(3):
                    xe[n, i] += h; elem(xe, xp, idt, B[e], w[e], f0[e], dens[e], a[e], sig, mu, K, wfl, vmax, f2); xe[n, i] -= h
                    for k in range(8):
                        for j in range(3):
                            Ke[e, 3 * k + j, 3 * n + i] = (f2[k, j] - f1[k, j]) / h


class Fem:
    def __init__(self, F0=400.0, L0=0.045, Lts=0.10, nc=10, nz=24, mu=15e3, Kr=150.0, wfl=0.45, vmax=10.0):
        self.X, self.E, self.f0, self.dens, self.uv, self.R = mesh(F0, L0, nc=nc, nz=nz)
        self.B, self.w = precompute(self.X, self.E)
        self.mu, self.K = mu, mu * Kr; self.F0, self.L0, self.Lts, self.wfl, self.vmax = F0, L0, Lts, wfl, vmax
        A = self.w.reshape(nz, -1).sum(1) / (L0 / nz); self.sig = F0 / A[nz // 2]     # 以離散截面積校正，使中段全激活 = F0
        self.dens = np.repeat(A[nz // 2] / A, nc * nc)                                  # 纖維數沿長度守恆
        N = len(self.X); m = np.zeros(N); np.add.at(m, self.E, np.repeat(self.w.sum(1)[:, None] / 8, 8, 1)); m *= 1060.0
        n2 = (nc + 1) ** 2; self.right = np.arange(N - n2, N)
        # 自由度：內部節點 xyz；左端固定；右端是剛性腱膜，只剩一個軸向自由度
        dof = -np.ones((N, 3), int); inner = np.arange(n2, N - n2); dof[inner] = np.arange(3 * len(inner)).reshape(-1, 3); self.nd = 3 * len(inner) + 1; dof[self.right, 2] = self.nd - 1
        self.dof = dof; ed = dof[self.E].reshape(len(self.E), 24); self.ed = ed
        I = np.repeat(ed[:, :, None], 24, 2).ravel(); J = np.repeat(ed[:, None, :], 24, 1).ravel(); self.ok = (I >= 0) & (J >= 0); self.I, self.J = I[self.ok], J[self.ok]
        self.M = np.zeros(self.nd); np.add.at(self.M, dof[dof >= 0], np.repeat(m[:, None], 3, 1)[dof >= 0])
        self.x = self.X.copy(); self.v = np.zeros_like(self.x); self.t = 0.0; self.Ft = 0.0
        self.fe = np.zeros((len(self.E), 8, 3)); self.Ke = np.zeros((len(self.E), 24, 24)); self.lam = np.ones(len(self.E)); self.lu = None

    def step(self, a, Lmt, dt, tol=0.05, itmax=12):
        """後向歐拉一步；修正牛頓法（不收斂才重算切線）。殘差容許 tol 牛頓。"""
        xo = self.x.copy(); vo = self.v.copy(); x = xo.copy(); d = self.dof; ok = d >= 0; free = d[ok]
        for it in range(itmax):
            tang = self.lu is None or it in (3, 6, 9)
            assemble(x, xo, 1 / dt, self.E, self.B, self.w, self.f0, self.dens, a, self.sig, self.mu, self.K, self.wfl, self.vmax, self.fe, self.Ke, self.lam, tang)
            r = np.zeros(self.nd); e = self.ed.ravel(); k = e >= 0; np.add.at(r, e[k], self.fe.reshape(-1)[k])
            Lm = x[self.right[0], 2]; g = lambda L: self.F0 * _ft((Lmt - L) / self.Lts - 1.0); self.Ft = g(Lm); r[-1] -= self.Ft
            u = np.zeros(self.nd); u[free] = (x - xo - dt * vo)[ok]; r += self.M * u / dt ** 2
            if tang:
                S = sp.csc_matrix((self.Ke.ravel()[self.ok], (self.I, self.J)), shape=(self.nd,) * 2) + sp.diags(self.M / dt ** 2)
                S = S + sp.csc_matrix(([(-g(Lm + 1e-7) + self.Ft) / 1e-7], ([self.nd - 1], [self.nd - 1])), shape=(self.nd,) * 2)
                self.lu = spl.splu(S.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.01)
            n = np.linalg.norm(r)
            if n < tol and it > 0:
                break
            du = self.lu.solve(-r); s = min(1.0, 1.5e-3 / max(np.abs(du).max(), 1e-12)); y = x[ok]; y += s * du[free]; x[ok] = y
        self.res = n; self.v = (x - xo) / dt; self.x = x; self.t += dt
        return self.Ft


def line_model(Lmt, af, dt, F0, L0, Lts, nf, sub=1):
    """同樣輸入的線段肌束模型（neuromuscular.step_fascicles）。af[t, nf]"""
    lm = np.ones(nf); v = np.zeros(nf); F = np.zeros(nf); o = np.zeros(nf); out = []
    W = np.eye(nf)[None]
    for t in range(len(Lmt)):
        for _ in range(sub):
            step_fascicles(np.full(nf, Lmt[t]), af[t][None], W, dt / sub, nf, np.full(nf, F0 / nf), np.full(nf, L0), np.full(nf, Lts), .45, 10.0, .1, lm, F, v, o)
        out.append(F.sum())
    return np.array(out)


def fascicle_map(uv, nf):
    r = np.sqrt((np.arange(nf) + .5) / nf); a = np.arange(nf) * 2.399963
    c = np.c_[r * np.cos(a), r * np.sin(a)]
    return ((uv[:, None] - c[None]) ** 2).sum(-1).argmin(1)


def run(Lmt, af, dt, F0, L0, Lts, frames=60, **kw):
    """Lmt[t]、af[t, nf]，步長 dt。回傳力、快照。"""
    M = Fem(F0, L0, Lts, **kw); mp = fascicle_map(M.uv, af.shape[1])
    F = []; snap = []; ev = max(1, len(Lmt) // frames); M.maxres = 0.0
    for t in range(len(Lmt)):
        F.append(M.step(af[t][mp], Lmt[t], dt)); M.maxres = max(M.maxres, M.res)
        if t % ev == 0:
            snap.append((t * dt, M.x.astype(np.float32), M.lam.astype(np.float32), af[t][mp].astype(np.float32)))
    return np.array(F), snap, M


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--T", type=float, default=0.08); ap.add_argument("--nz", type=int, default=24); ap.add_argument("--nc", type=int, default=10); a = ap.parse_args()
    dt = 1e-3; n = int(a.T / dt); L0, Lts = .045, .10; ramp = np.clip(np.arange(n) * dt / .02, 0, 1); res = {}
    cen = np.sqrt((np.arange(32) + .5) / 32)
    for name, act in (("all fascicles 100%", np.ones(32)), ("uniform 50%", np.full(32, .5)), ("inner half only", (cen < .7) * 1.0), ("one side only", (np.cos(np.arange(32) * 2.399963) > 0) * 1.0)):
        af = ramp[:, None] * act; Lmt = np.full(n, L0 + Lts); t0 = time.time()
        F, s, M = run(Lmt, af, dt, 400., L0, Lts, nz=a.nz, nc=a.nc); G = line_model(Lmt, af, dt, 400., L0, Lts, 32)
        vol = np.linalg.det(np.einsum("enc,egnj->egcj", M.x[M.E], M.B)); r = np.linalg.norm(M.x[:, :2], axis=1).max()
        res[name] = dict(fem_N=round(float(F[-1]), 1), line_N=round(float(G[-1]), 1), belly_mm=[round(M.R * 1e3, 1), round(float(r) * 1e3, 1)], J=round(float((vol * M.w).sum() / M.w.sum()), 4))
        print(f"{name:20s} FEM {F[-1]:6.1f} N  line {G[-1]:6.1f} N  diff {100*(F[-1]/G[-1]-1):+5.1f}%  belly radius {M.R*1e3:.1f}->{r*1e3:.1f} mm  J {res[name]['J']}  max residual {M.maxres:.3f} N wall {time.time()-t0:.0f}s", flush=True)
    print(json.dumps(res))
