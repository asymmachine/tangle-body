# -*- coding: utf-8 -*-
"""
學出來的中間層（方法與標準見 MIDDLE_PLAN.md）
  python middle.py train [輪數]    # 示範 → 接手 → 再學，寫 results/middle.npz
  python middle.py gains          # 在種子 100–105 上選本地反射增益，寫 results/middle_gains.json
  python middle.py eval           # 20 個場地，寫 results/middle.json
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from mission import Mission
from depot import Navigator
from scales import course

HERE = os.path.dirname(os.path.abspath(__file__)); NET = f"{HERE}/results/middle.npz"
H, NS, K = .4, 40, 12                                                     # 一段 0.4 秒，100 Hz 取樣，每通道 12 個係數
C = np.cos(np.pi * (np.arange(NS) + .5)[:, None] * np.arange(K) / NS) * np.where(np.arange(K), np.sqrt(2 / NS), np.sqrt(1 / NS))   # 正交 DCT-II
CH = 28 + 28 + 8 + 8
G0 = dict(l=1., v=.5, kp=20., kd=.5)


def observe(r):
    d, b, mu = r.d, r.b, r.mu; R, Rz, _, roll, pitch = r.base(); p = 2 * np.pi * r.phase; c = r.cs
    return np.r_[Rz.T @ d.qvel[:3], d.qvel[3:6] / 3, roll * 5, pitch * 5, (d.qpos[2] - .32) * 20, d.qpos[b.qadr].ravel(), d.qvel[b.vadr].ravel() / 8, mu.Fm / b.Fmax * 3, (mu.lmm - 1) * 4, mu.vm * 3,
                 r.contact * 1., np.sin(p), np.cos(p), np.sin(2 * p), np.cos(2 * p), c["vx"] * 3, c["vy"] * 5, c["yaw_rate"] * 2]


def signals(r):
    """這一刻的 72 個通道，除以各自的大小。"""
    return np.r_[r.E, (r.mu.lmm - 1) * 4, r.tm_cmd.ravel() / 5, r.d.qpos[r.b.qadr[:, :2]].ravel() * 2]


class Net:
    def __init__(self, f=NET):
        z = np.load(f); self.p = [z[k] for k in ("W0", "b0", "W1", "b1", "W2", "b2")]; self.mx, self.sx, self.my, self.sy = (z[k] for k in ("mx", "sx", "my", "sy"))

    def __call__(self, o):
        W0, b0, W1, b1, W2, b2 = self.p; x = np.clip((o - self.mx) / self.sx, -5, 5); x = np.maximum(x @ W0 + b0, 0); x = np.maximum(x @ W1 + b1, 0)
        return ((x @ W2 + b2) * self.sy + self.my).reshape(K, CH)


class Module:
    """掛在 Robot 上：手寫層照算（示範用），on 時改由係數 + 本地反射輸出。"""

    def __init__(self, r, net, hz=25, k=K, g=None, reflex=True, hold=False):
        self.r, self.net, self.n, self.k, self.g, self.rx, self.hold = r, net, round(500 / hz), k, {**G0, **(g or {})}, reflex, hold
        self.on = False; self.i = 0; self.log = None; self.base = r.control; r.control = self.control

    def basis(self, t):
        w = np.pi * np.arange(self.k) / H; s = np.where(np.arange(self.k), np.sqrt(2 / NS), np.sqrt(1 / NS)); return np.cos(w * t) * s, -w * np.sin(w * t) * s

    def control(self):
        r = self.r; self.base(); r_E = r.E
        if self.log is not None and r.k % 20 == 0:                        # 100 Hz
            self.log.append((observe(r), signals(r), self.on))
        if not self.on:
            return
        mu, d, b = r.mu, r.d, r.b; q, w = d.qpos[b.qadr[:, :2]], d.qvel[b.vadr[:, :2]]
        if self.i % self.n == 0:
            if self.hold:
                self.h = (r_E.copy(), mu.lmm.copy(), mu.vm.copy(), r.tm_cmd.copy(), q.copy(), w.copy())
            else:
                self.c = self.net(observe(r))[:self.k]
        if self.hold:
            E, l, v, tm, q0, w0 = self.h
        else:
            B, dB = self.basis((self.i % self.n) * .002); y = B @ self.c; dy = dB @ self.c
            E, l, tm, q0 = y[:28], 1 + y[28:56] / 4, y[56:64].reshape(4, 2) * 5, y[64:].reshape(4, 2) / 2; w0 = dy[64:].reshape(4, 2) / 2; v = dy[28:56] / 4 / mu.tech["vmax"]
        self.i += 1; g = self.g
        if self.rx:
            E = E + g["l"] * (mu.lmm - l) + g["v"] * (mu.vm - v)
            tm = tm + g["kp"] * (q0 - q) + g["kd"] * (w0 - w)
        r.E = np.clip(E, 0, 1); r.tm_cmd = np.clip(tm, -r.tlim, r.tlim)


def drive(M, mod, nav, plan=None):
    """走到結束。plan(t) 決定此刻誰控制；None＝1 秒後一直由 mod 控制。"""
    r = M.r; tilt = 0.
    while M.done is None:
        t = r.d.time; on = t > 1. if plan is None else plan(t)
        if on and not mod.on:
            mod.i = 0
        mod.on = on; r.set_cmd(nav.act(M, M.w["beacons"][min(M.ib, 2)], .35)); M.run(.1); tilt = max(tilt, M.acc["wmax"])
    return float(np.degrees(tilt))


def mission(seed, T=26.):
    return Mission(seed, "hybrid", record=False, T=T, injure=False, world=course(seed))


def collect(a):
    """第 0 輪：手寫層走，隨機側推。之後：小網路控制 0.2–1 秒，手寫層接手 0.7 秒。回傳 (觀測, 係數)。"""
    seed, rnd, hz = a; g = np.random.default_rng(seed * 10 + rnd); M = mission(seed, 14.); r = M.r; mod = Module(r, Net() if rnd else None, hz); mod.log = []; sw = []; t = .8
    while t < 15:
        u = g.choice([.2, .4, .6, 1.]) if rnd else 0; sw.append((t, t + u)); t += u + .7
    if not rnd:
        r.push = (g.uniform(2, 9), *g.uniform(-25, 25, 2), .15)
    drive(M, mod, Navigator(seed), lambda t: any(a <= t + 1e-6 < b - 1e-6 for a, b in sw)); X, Y = [], []; L = mod.log
    if not L:
        return np.zeros((0, 1)), np.zeros((0, 1)), M.done
    O = np.array([x[0] for x in L]); S = np.array([x[1] for x in L]); on = np.array([x[2] for x in L]); bad = r.fell is not None; end = len(L) - (30 if bad else 0)
    for i in range(80, end - NS, 1 if rnd else 2):
        if not on[i:i + NS].any():
            X.append(O[i]); Y.append((C.T @ S[i:i + NS]).ravel())
    return np.array(X, np.float32).reshape(len(X), -1), np.array(Y, np.float32).reshape(len(Y), -1), M.done


def fit(X, Y, ep, seed=0, h=512, bs=256, lr=1e-3, init=None):
    """兩層 512 的網路，Adam，餘弦降學習率。每個係數按自己的大小正規化，但低頻權重較大（除以同一通道的總幅度）。"""
    g = np.random.default_rng(seed); mx, sx = X.mean(0), X.std(0) + 1e-3; my = Y.mean(0); sd = Y.std(0).reshape(K, CH); sy = np.broadcast_to(np.sqrt((sd ** 2).sum(0) / 3) + 1e-3, (K, CH)).ravel().astype(np.float32)
    A = np.clip((X - mx) / sx, -5, 5).astype(np.float32); B = ((Y - my) / sy).astype(np.float32); p = init or []; n = [A.shape[1], h, h, B.shape[1]]
    if not p:
        for i in range(3):
            p += [(g.normal(size=(n[i], n[i + 1])) * np.sqrt(2 / n[i]) * (.1 if i == 2 else 1)).astype(np.float32), np.zeros(n[i + 1], np.float32)]
    m = [np.zeros_like(x) for x in p]; v = [np.zeros_like(x) for x in p]; val = g.random(len(A)) < .05; I = np.flatnonzero(~val); T = ep * (len(I) // bs); t = 0
    for _ in range(ep):
        for j in np.array_split(g.permutation(I), len(I) // bs)[: len(I) // bs]:
            x0 = A[j] + (g.normal(size=(len(j), n[0])) * .03).astype(np.float32); a1 = x0 @ p[0] + p[1]; x1 = np.maximum(a1, 0); a2 = x1 @ p[2] + p[3]; x2 = np.maximum(a2, 0); e = (x2 @ p[4] + p[5] - B[j]) / len(j)
            d2 = (e @ p[4].T) * (a2 > 0); d1 = (d2 @ p[2].T) * (a1 > 0); G = [x0.T @ d1, d1.sum(0), x1.T @ d2, d2.sum(0), x2.T @ e, e.sum(0)]; t += 1; eta = lr * .5 * (1 + np.cos(np.pi * min(t / max(T, 1), 1)))
            for k in range(6):
                m[k] += .1 * (G[k] - m[k]); v[k] += .001 * (G[k] ** 2 - v[k]); p[k] -= (eta * m[k] / (1 - .9 ** t) / (np.sqrt(v[k] / (1 - .999 ** t)) + 1e-8)).astype(np.float32)
    f = lambda x: np.maximum(np.maximum(x @ p[0] + p[1], 0) @ p[2] + p[3], 0) @ p[4] + p[5]
    np.savez_compressed(NET, W0=p[0], b0=p[1], W1=p[2], b1=p[3], W2=p[4], b2=p[5], mx=mx, sx=sx, my=my, sy=sy); return float(((f(A[val]) - B[val]) ** 2).mean() / (B[val] ** 2).mean())


def run(a):
    name, hz, seed, kw = a; M = mission(seed); mod = Module(M.r, None if kw.get("hold") else Net(), hz, **kw) if hz else None; nav = Navigator(seed)
    tilt = drive(M, mod or type("N", (), dict(on=False, i=0))(), nav)
    return dict(name=name, hz=hz, seed=seed, done=M.done, t=round(M.r.d.time, 1), reached=M.ib, tilt=round(tilt, 1))


def table(R):
    D = {}
    for x in R:
        D.setdefault((x["name"], x["hz"]), []).append(x)
    for k, v in D.items():
        ok = [x for x in v if x["done"] == "success"]; print(f"{k[0]:22s} {k[1]:5} Hz  走完 {len(ok)}/{len(v)}  平均時間 {np.mean([x['t'] for x in ok] or [0]):.1f}  最大傾斜中位 {np.median([x['tilt'] for x in v]):.0f}  場地 {[x['seed'] for x in ok]}", flush=True)


def main(mode, *arg):
    if mode == "train":
        X, Y = [], []; R = int(arg[0]) if arg else 5; t0 = time.time()
        for rnd in range(R):
            with Pool(4) as p:
                J = [(1000 + 100 * rnd + i, rnd, [25, 10, 5][i % 3]) for i in range(32)]; out = p.map(collect, J, chunksize=1)
            for x, y, _ in out:
                if len(x):
                    X.append(x); Y.append(y)
            A, B = np.concatenate(X), np.concatenate(Y); os.environ["OPENBLAS_NUM_THREADS"] = "4"
            np.savez("/tmp/middle_data.npz", A=A, B=B); print(f"第 {rnd} 輪 {len(A)} 筆，跌倒 {sum(o[2] == 'fell' for o in out)}/32，{time.time() - t0:.0f} 秒", flush=True)
            e = fit(A, B, max(6, min(40, 900000 // len(A)))); print(f"   驗證誤差（佔變異）{e:.3f}，{time.time() - t0:.0f} 秒", flush=True)
            with Pool(4) as p:
                table(p.map(run, [("學出來的", h, s, {}) for h in (25, 10) for s in (100, 101, 102, 103)], chunksize=1))
    if mode == "gains":
        G = [dict(l=l, v=v, kp=kp, kd=kd) for l, v in ((.5, .25), (1, .5), (2, .5), (2, 1)) for kp, kd in ((10, .3), (20, .5), (40, .8))]
        with Pool(4) as p:
            T = p.map(run, [(str(i), 10, s, dict(g=g)) for i, g in enumerate(G) for s in range(100, 106)], chunksize=1)
        table(T); sc = [sum(x["done"] == "success" for x in T[6 * i:6 * i + 6]) * 100 - np.mean([x["tilt"] for x in T[6 * i:6 * i + 6]]) for i in range(len(G))]; g = G[int(np.argmax(sc))]; print("選", g); json.dump(g, open(f"{HERE}/results/middle_gains.json", "w"))
    if mode == "eval":
        g = json.load(open(f"{HERE}/results/middle_gains.json")); S = [*range(6), *range(200, 214)]
        A = [("手寫", 0, {})] + [("手寫，保持+反射", h, dict(hold=True)) for h in (25, 10, 5)] + [("學出來的+反射", h, dict(g=g)) for h in (25, 10, 5, 2.5)] + [("學出來的，無反射", 10, dict(reflex=False))] + [(f"學出來的，{k} 個係數", 10, dict(g=g, k=k)) for k in (1, 2, 4, 8)]
        with Pool(4) as p:
            T = p.map(run, [(n, h, s, kw) for n, h, kw in A for s in S], chunksize=1)
        json.dump(T, open(f"{HERE}/results/middle.json", "w"), indent=0, ensure_ascii=False); table(T)


if __name__ == "__main__":
    main(*sys.argv[1:])
