# -*- coding: utf-8 -*-
"""
學出來的中間層加難度：雜訊、延遲、側推、受傷（方法與標準見 HARDEN_PLAN.md）
  python harden.py train [輪數]   # 帶雜訊、延遲、隨機側推的接手示範，寫 results/harden.npz
  python harden.py eval           # 15 種條件 × 4 種中間層 × 12 個場地，寫 results/harden.json
"""
import json, os, sys, time
from multiprocessing import Pool
import mujoco
import numpy as np
import middle as md
from depot import Navigator
from mission import Mission, LEGS
from scales import course

HERE = os.path.dirname(os.path.abspath(__file__)); NEW = f"{HERE}/results/harden.npz"; HZ = 10
SD = dict(q=.01, w=.3, tilt=.01, gyro=.05, v=.03, h=.005, F=.03, l=.01, vm=.03)
COND = {"正常": {}, **{f"雜訊 {x} 倍": dict(noise=x) for x in (1, 2, 4)}, **{f"延遲 {x} ms": dict(delay=x) for x in (20, 50, 100)}, **{f"受傷 {x}%": dict(loss=x / 100) for x in (50, 75, 100)}, **{f"側推 {x} 倍": dict(push=x) for x in (1.5, 2, 3)},
        "合併一級": dict(noise=1, delay=20, loss=.5, push=1.5), "合併二級": dict(noise=2, delay=50, loss=.75, push=2)}


class Sense:
    """感測誤差：每次讀數的白雜訊 + 每趟固定的偏差，標準差相同。"""

    def __init__(self, r, level, seed):
        self.r, self.a, self.g = r, level, np.random.default_rng(seed + 90000); m = r.b.nmus
        self.n = dict(q=16, w=16, tilt=2, gyro=3, v=3, h=1, F=m, l=m, vm=m); self.bias = {k: self.g.normal(size=n) for k, n in self.n.items()}

    def __call__(self):
        """讀一次：回傳 (qpos, qvel, 張力, 長度, 速度, 延遲感測, 觸地)。"""
        r, d, b, mu = self.r, self.r.d, self.r.b, self.r.mu; q, w = d.qpos.copy(), d.qvel.copy(); F, l, vm, s = mu.Fm.copy(), mu.lmm.copy(), mu.vm.copy(), mu.sens.copy()
        if self.a:
            e = {k: self.a * SD[k] * (self.g.normal(size=n) + self.bias[k]) for k, n in self.n.items()}
            q[b.qadr.ravel()] += e["q"]; w[b.vadr.ravel()] += e["w"]; w[:3] += e["v"]; w[3:6] += e["gyro"]; q[2] += e["h"][0]
            x, o = np.r_[1, e["tilt"] / 2, 0], np.zeros(4); mujoco.mju_mulQuat(o, q[3:7].copy(), x / np.linalg.norm(x)); q[3:7] = o
            F = np.maximum(F + e["F"] * b.Fmax, 0); l += e["l"]; vm += e["vm"]; s = s + np.stack([e["l"], e["vm"], e["F"] * b.Fmax])
        return q, w, F, l, vm, s, r._contacts()


class View:
    """讓 r 暫時看到另一份身體狀態（軀幹姿態、力臂等都由那份狀態重新算出）。"""

    def __init__(self, r):
        self.r = r; self.d = mujoco.MjData(r.m)

    def __call__(self, s, f):
        r, b, mu, d0, v = self.r, self.r.b, self.r.mu, self.r.d, self.d; keep = (mu.Fm, mu.lmm, mu.vm, mu.sens, r._contacts)
        v.qpos[:], v.qvel[:], v.time = s[0], s[1], d0.time; mujoco.mj_step1(r.m, v); r.d = b.d = v; mu.Fm, mu.lmm, mu.vm, mu.sens = s[2:6]; r._contacts = lambda: s[6]
        try:
            return f()
        finally:
            r.d = b.d = d0; mu.Fm, mu.lmm, mu.vm, mu.sens = keep[:4]; r._contacts = keep[4]


class Central(md.Module):
    """中間層 = hand（手寫）、hand+（手寫 + 本地反射）或 net（學出來的）。只有 net 不在控制時，手寫層看乾淨狀態（示範用）。"""

    def __init__(self, r, kind, net=None, noise=0, delay=0, g=None, seed=0):
        super().__init__(r, net, HZ, g=g); self.kind, self.D = kind, delay / 1000; self.nd = round(delay / 2); self.sense = Sense(r, noise, seed); self.view = View(r); self.buf = []; self.bad = noise > 0 or delay > 0
        if kind != "net":
            r.tl += self.D; r.motor_pred += self.D

    def control(self):
        r, b, mu, g = self.r, self.r.b, self.r.mu, self.g; now = self.sense(); self.buf.append((now, r.phase, dict(r.cs))); old = self.buf.pop(0) if len(self.buf) > self.nd else self.buf[0]
        if self.kind != "net":
            if not self.on or not self.bad:
                self.base()
            else:
                self.view(old[0], self.base)
            if self.on and self.kind == "hand+":                          # 參考長度與角度按已知延遲外推
                s = old[0]; self.reflex(now, r.E, s[3] + s[4] * mu.tech["vmax"] * self.D, s[4], r.tm_cmd, s[0][b.qadr[:, :2]] + s[1][b.vadr[:, :2]] * self.D, s[1][b.vadr[:, :2]])
            return
        self.base()
        if self.log is not None and r.k % 20 == 0:
            self.log.append((self.obs(old), md.signals(r), self.on))
        if not self.on:
            return
        if self.i % self.n == 0:
            self.c = self.net(self.obs(old))
        B, dB = self.basis((self.i % self.n) * .002 + self.D); y = B @ self.c; dy = dB @ self.c; self.i += 1
        self.reflex(now, y[:28], 1 + y[28:56] / 4, dy[28:56] / 4 / mu.tech["vmax"], y[56:64].reshape(4, 2) * 5, y[64:].reshape(4, 2) / 2, dy[64:].reshape(4, 2) / 2)

    def obs(self, old):
        r = self.r; s, ph, cs = old; p0, c0, k0 = r.phase, r.cs, r.contact; r.phase, r.cs, r.contact = ph, cs, s[6]
        try:
            return self.view(s, lambda: md.observe(r))
        finally:
            r.phase, r.cs, r.contact = p0, c0, k0

    def reflex(self, now, E, l, v, tm, q0, w0):
        r, b, g = self.r, self.r.b, self.g; q, w = now[0][b.qadr[:, :2]], now[1][b.vadr[:, :2]]
        r.E = np.clip(E + g["l"] * (now[3] - l) + g["v"] * (now[4] - v), 0, 1); r.tm_cmd = np.clip(tm + g["kp"] * (q0 - q) + g["kd"] * (w0 - w), -r.tlim, r.tlim)


def mission(seed, T=26., loss=0, push=1):
    w = course(seed); w["push"]["fy"] *= push; g = np.random.default_rng(seed + 70000)
    w["inj"] = dict(t=4., leg=LEGS[int(g.integers(4))], mus=str(g.choice(["VAS", "SOL", "GAS"])), loss=loss + 1e-9)
    return Mission(seed, "hybrid", record=False, T=T, injure=loss > 0, world=w)


def collect(a):
    """小網路在壞感測下控制 0.2–1 秒，手寫層用乾淨狀態接手 0.7 秒；輸入帶雜訊與延遲，答案是接手後真正的動作。"""
    seed, f = a; g = np.random.default_rng(seed); M = mission(seed, 14.); r = M.r; noise, delay = g.uniform(0, 3), int(g.integers(0, 51)) * 2; mod = Central(r, "net", md.Net(f), noise, delay, GAIN, seed); mod.log = []; sw = []; t = .8
    while t < 15:
        u = g.choice([.2, .4, .6, 1.]); sw.append((t, t + u)); t += u + .7
    r.push = (g.uniform(2, 9), *g.uniform(-35, 35, 2), .15); md.drive(M, mod, Navigator(seed), lambda t: any(p <= t + 1e-6 < q - 1e-6 for p, q in sw))
    O = np.array([x[0] for x in mod.log]); S = np.array([x[1] for x in mod.log]); on = np.array([x[2] for x in mod.log]); X, Y = [], []; lag = round(delay / 10); end = len(O) - (30 if r.fell is not None else 0)
    for i in range(80 + lag, end - md.NS):                                # O[i] 看到的是 i − lag 的身體，答案也從那一刻算起
        if not on[i - lag:i - lag + md.NS].any():
            X.append(O[i]); Y.append((md.C.T @ S[i - lag:i - lag + md.NS]).ravel())
    return np.array(X, np.float32).reshape(-1, 136), np.array(Y, np.float32).reshape(-1, md.K * md.CH), M.done


GAIN = json.load(open(f"{HERE}/results/middle_gains.json"))


def run(a):
    cond, name, seed = a; c = COND[cond] if isinstance(cond, str) else cond; M = mission(seed, loss=c.get("loss", 0), push=c.get("push", 1)); kind = {"手寫": "hand", "手寫+反射": "hand+"}.get(name, "net")
    mod = Central(M.r, kind, md.Net(md.NET if name == "上一輪網路" else NEW) if kind == "net" else None, c.get("noise", 0), c.get("delay", 0), GAIN, seed); tilt = md.drive(M, mod, Navigator(seed))
    return dict(cond=str(cond), name=name, seed=seed, done=M.done, t=round(M.r.d.time, 1), reached=M.ib, tilt=round(tilt, 1), hurt=f"{M.w['inj']['leg']}.{M.w['inj']['mus']}")


def main(mode, *arg):
    if mode == "train":
        z = np.load("/tmp/middle_data.npz"); X, Y = [z["A"]], [z["B"]]; t0 = time.time(); f = md.NET; md.NET, first = NEW, md.NET   # 上一輪的示範也留用
        for rnd in range(int(arg[0]) if arg else 5):
            with Pool(4) as p:
                out = p.map(collect, [(5000 + 100 * rnd + i, first if rnd == 0 else NEW) for i in range(32)], chunksize=1)
            X += [o[0] for o in out]; Y += [o[1] for o in out]; A, B = np.concatenate(X), np.concatenate(Y); print(f"第 {rnd} 輪 {len(A)} 筆，跌倒 {sum(o[2] == 'fell' for o in out)}/32，{time.time() - t0:.0f} 秒", flush=True)
            e = md.fit(A, B, max(6, min(40, 900000 // len(A)))); print(f"   驗證誤差（佔變異）{e:.3f}，{time.time() - t0:.0f} 秒", flush=True)
    if mode == "eval":
        names = ["手寫", "手寫+反射", "上一輪網路", "重訓網路"]; S = range(300, 312)
        with Pool(4) as p:
            T = p.map(run, [(c, n, s) for c in COND for n in names for s in S], chunksize=1)
        json.dump(T, open(f"{HERE}/results/harden.json", "w"), indent=0, ensure_ascii=False); print("條件", *names, sep="\t")
        for c in COND:
            print(c, *[f"{sum(x['done'] == 'success' for x in T if x['cond'] == c and x['name'] == n)}/12" for n in names], sep="\t")


if __name__ == "__main__":
    main(*sys.argv[1:])
