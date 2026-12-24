# -*- coding: utf-8 -*-
"""
換身體：上層只發關節角度與力矩曲線，肌肉或電機模組自己翻譯（方法與標準見 SWAP_PLAN.md）
  python swap.py train hybrid|motor|both [輪數]   # 寫 results/swap_*.npz
  python swap.py gains [hybrid|motor]              # 每種身體用自己的網路選模組增益，寫 results/swap_gains.json
  python swap.py eval                             # 寫 results/swap.json
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
import middle as md
from depot import Navigator
from mission import Mission
from scales import course
from spinal import load_gains

HERE = os.path.dirname(os.path.abspath(__file__)); NP = int(os.environ.get("NP", 4)); NAME = {"hybrid": "混合", "motor": "全電機", "muscle": "全肌肉"}
md.CH = 32; HZ = 10; NOBS = 68                                            # 16 個關節 × (力矩, 角度)
GF = f"{HERE}/results/swap_gains.json"
GAIN = dict(hybrid=dict(kp=20., kd=.5, l=2., v=.5), motor=dict(kp=20., kd=.5, l=0., v=0.))


def net_file(k):
    return f"{HERE}/results/swap_{k}.npz"


def gains(body):
    return {**GAIN, **(json.load(open(GF)) if os.path.exists(GF) else {})}["motor" if body == "motor" else "hybrid"]


def observe(r):
    """任何身體都有的量；關節力矩 = 致動器實際作用在關節上的力矩，不分來源。"""
    d, b = r.d, r.b; R, Rz, _, roll, pitch = r.base(); p = 2 * np.pi * r.phase; c = r.cs
    return np.r_[Rz.T @ d.qvel[:3], d.qvel[3:6] / 3, roll * 5, pitch * 5, (d.qpos[2] - .32) * 20, d.qpos[b.qadr].ravel(), d.qvel[b.vadr].ravel() / 8, d.qfrc_actuator[b.vadr].ravel() / 5,
                 r.contact * 1., np.sin(p), np.cos(p), np.sin(2 * p), np.cos(2 * p), c["vx"] * 3, c["vy"] * 5, c["yaw_rate"] * 2]


class Joint(md.Module):
    """接在「想要的關節力矩」與「模組」之間：上層只替換 wanted()，其後的肌肉分配與電機輸出都是模組自己的事。"""

    def __init__(self, r, net, delay=0, g=None, look=True):
        super().__init__(r, net, HZ, g=g); self.look = look; self.D = delay / 1000; self.nd = round(delay / 2); self.buf = []; self.want = r.wanted; self.mdrive = r.muscle_drive; self.teach = None
        r.wanted = self.wanted; r.muscle_drive = self.muscle_drive

    def control(self):
        r = self.r; self.fresh = True; self.base()
        if self.on:
            self.i += 1
        if self.log is not None and r.k % 20 == 0:
            self.log.append((self.old, np.r_[self.teach.ravel() / 5, r.d.qpos[r.b.qadr].ravel() * 2], self.on))

    def plan(self, tl):
        B, dB = self.basis((self.i % self.n) * .002 + self.D + tl); y = B @ self.c
        return y[:16].reshape(4, 4) * 5, y[16:].reshape(4, 4) / 2, (dB @ self.c)[16:].reshape(4, 4) / 2

    def wanted(self, tl, ch, dtc):
        r, b, g = self.r, self.r.b, self.g; t = self.want(tl, ch, dtc)      # 手寫層照算：它的步態狀態要能隨時接手
        if self.fresh:                                                     # 這一拍第一次呼叫：相位、觸地都已更新
            self.fresh = False; self.buf.append(observe(r)); self.old = self.buf.pop(0) if len(self.buf) > self.nd else self.buf[0]
            if self.on and self.i % self.n == 0:
                self.c = self.net(self.old)
        motor = ch == 1 or not r.nm
        if motor or not r.nmot:                                            # 示範 = 當下的力矩；沒有電機的身體只有提前量那一份
            self.teach = t
        if not self.on:
            return t
        tau, q0, w0 = self.plan(tl if motor or self.look else 0)
        if motor:
            tau = tau + g["kp"] * (q0 - r.d.qpos[b.qadr]) + g["kd"] * (w0 - r.d.qvel[b.vadr])
        return np.clip(tau, -11, 11) if not motor else tau

    def muscle_drive(self, tau, dtc):
        r, b, g = self.r, self.r.b, self.g; self.mdrive(tau, dtc)
        if self.on:                                                        # 長度誤差 = −力臂 × 角度誤差（牽張反射，由模組自己換算）
            _, q0, w0 = self.plan(0); l0 = b.lopt.reshape(4, r.nm); dl = -np.einsum("lmj,lj->lm", self.r.Rm, r.d.qpos[b.qadr] - q0) / l0; dv = -np.einsum("lmj,lj->lm", r.Rm, r.d.qvel[b.vadr] - w0) / l0 / r.mu.tech["vmax"]
            r.E = np.clip(r.E + g["l"] * dl.ravel() + g["v"] * dv.ravel(), 0, 1)


def mission(seed, body, T=26., push=1, gain=None):
    w = course(seed); w["push"]["fy"] *= push
    return Mission(seed, body, record=False, T=T, injure=False, world=w, **({} if gain is None else dict(gains=load_gains(gain))))


def collect(a):
    seed, body, f = a; g = np.random.default_rng(seed); M = mission(seed, body, 14.); r = M.r; delay = int(g.integers(0, 51)) * 2; mod = Joint(r, md.Net(f) if f else None, delay, GAIN[body]); mod.log = []; sw = []; t = .8
    while t < 15 and f:
        u = g.choice([.2, .4, .6, 1.]); sw.append((t, t + u)); t += u + .7
    r.push = (g.uniform(2, 9), *g.uniform(-30, 30, 2), .15); md.drive(M, mod, Navigator(seed), lambda t: any(p <= t + 1e-6 < q - 1e-6 for p, q in sw))
    O = np.array([x[0] for x in mod.log]); S = np.array([x[1] for x in mod.log]); on = np.array([x[2] for x in mod.log]); X, Y = [], []; lag = round(delay / 10); end = len(O) - (30 if r.fell is not None else 0)
    for i in range(80 + lag, end - md.NS, 1 if f else 2):                  # 曲線從看到身體的那一刻（i − lag）算起
        if not on[i - lag:i - lag + md.NS].any():
            X.append(O[i]); Y.append((md.C.T @ S[i - lag:i - lag + md.NS]).ravel())
    return np.array(X, np.float32).reshape(-1, NOBS), np.array(Y, np.float32).reshape(-1, md.K * md.CH), M.done


def run(a):
    """who：hand:<用誰的增益> 或 net:<哪個網路>[:nolook]"""
    who, body, cond, seed, *g = a; hard = cond == "較難"; k, src, *opt = who.split(":"); delay = 50 if hard else 0
    M = mission(seed, body, push=2 if hard else 1, gain=src if k == "hand" else None)
    if k == "hand":
        mod = type("N", (), dict(on=False, i=0))()
        if hard:
            mod = HandDelay(M.r, delay)
    else:
        mod = Joint(M.r, md.Net(net_file(src)), delay, g[0] if g else gains(body), look="nolook" not in opt)
    tilt = md.drive(M, mod, Navigator(seed))
    return dict(who=who, body=body, cond=cond, seed=seed, done=M.done, t=round(M.r.d.time, 1), reached=M.ib, tilt=round(tilt, 1))


class HandDelay:
    """手寫層看 D 毫秒前的身體，並用自己的前向預測補償（與 harden.py 相同的做法，不帶雜訊）。"""

    def __init__(self, r, delay):
        import mujoco
        self.r, self.nd, self.on, self.i, self.buf, self.base, self.v = r, round(delay / 2), False, 0, [], r.control, mujoco.MjData(r.m); r.control = self.control; r.motor_pred += delay / 1000; self.step1 = mujoco.mj_step1
        if r.nm:
            r.tl += delay / 1000

    def control(self):
        r, d0, v, mu = self.r, self.r.d, self.v, self.r.mu; now = [d0.qpos.copy(), d0.qvel.copy(), r._contacts()] + ([mu.Fm, mu.lmm, mu.vm, mu.sens] if r.nm else [])
        self.buf.append(now); s = self.buf.pop(0) if len(self.buf) > self.nd else self.buf[0]
        if not self.on:
            return self.base()
        v.qpos[:], v.qvel[:], v.time = s[0], s[1], d0.time; self.step1(r.m, v); r.d = r.b.d = v; f = r._contacts; r._contacts = lambda: s[2]
        if r.nm:
            mu.Fm, mu.lmm, mu.vm, mu.sens = s[3:]
        try:
            self.base()
        finally:
            r.d = r.b.d = d0; r._contacts = f
            if r.nm:
                mu.Fm, mu.lmm, mu.vm, mu.sens = now[3:]


def table(T):
    D = {}
    for x in T:
        D.setdefault((x["body"], x["cond"], x["who"]), []).append(x)
    for k, v in D.items():
        print(f"{NAME[k[0]]}\t{k[1]}\t{k[2]:18s}\t{sum(x['done'] == 'success' for x in v)}/{len(v)}\t時間 {np.mean([x['t'] for x in v if x['done'] == 'success'] or [0]):.1f}\t傾斜 {np.median([x['tilt'] for x in v]):.0f}", flush=True)


def main(mode, *arg):
    if mode == "train":
        k = arg[0]; R = int(arg[1]) if len(arg) > 1 else 6; X, Y = [], []; t0 = time.time(); md.NET = net_file(k); B = dict(both=["hybrid", "motor"]).get(k, [k])
        r0 = int(arg[2]) if len(arg) > 2 else 0                              # 中斷後從第 r0 輪續練
        if r0:
            z = np.load(f"/tmp/swap_data_{k}.npz"); X, Y = [z["P"]], [z["Q"]]
        for rnd in range(r0, R):
            with Pool(NP) as p:
                out = p.map(collect, [(8000 + 100 * rnd + i, B[i % len(B)], md.NET if rnd else None) for i in range(32)], chunksize=1)
            X += [o[0] for o in out]; Y += [o[1] for o in out]; P, Q = np.concatenate(X), np.concatenate(Y); np.savez(f"/tmp/swap_data_{k}.npz", P=P, Q=Q); e = md.fit(P, Q, max(6, min(40, 900000 // len(P))))
            print(f"{k} 第 {rnd} 輪 {len(P)} 筆，跌倒 {sum(o[2] == 'fell' for o in out)}/32，驗證誤差 {e:.3f}，{time.time() - t0:.0f} 秒", flush=True)
            with Pool(NP) as p:
                table(p.map(run, [(f"net:{k}", b, "正常", s) for b in B for s in range(100, 104)], chunksize=1))
    if mode == "gains":
        out = json.load(open(GF)) if os.path.exists(GF) else {}
        for b in arg or ("hybrid", "motor"):
            G = [dict(kp=kp, kd=kd, l=l, v=v) for kp, kd in ((10., .3), (20., .5), (40., .8)) for l, v in (((1., .5), (2., .5), (4., 1.)) if b == "hybrid" else ((0., 0.),))]
            with Pool(NP) as p:
                T = p.map(run, [(f"net:{b}", b, c, s, g) for g in G for c in ("正常", "較難") for s in range(100, 106)], chunksize=1)
            sc = []
            for i, g in enumerate(G):
                x = T[12 * i:12 * i + 12]; sc.append(sum(y["done"] == "success" for y in x) * 100 - np.mean([y["tilt"] for y in x])); print(b, g, round(sc[-1]), flush=True)
            out[b] = G[int(np.argmax(sc))]
        json.dump(out, open(GF, "w")); print("選", out)
    if mode == "eval":
        S = range(400, 412); J = []
        for c in ("正常", "較難"):
            for b, o in (("hybrid", "motor"), ("motor", "hybrid")):
                J += [(w, b, c, s) for w in (f"hand:{b}", f"hand:{o}", f"net:{b}", f"net:{o}", "net:both") for s in S]
        J += [(w, "hybrid", "正常", s) for w in ("net:hybrid:nolook", "net:motor:nolook") for s in S] + [(w, "muscle", "正常", s) for w in ("hand:muscle", "net:hybrid", "net:motor", "net:both") for s in S]
        with Pool(NP) as p:
            T = p.map(run, J, chunksize=1)
        json.dump(T, open(f"{HERE}/results/swap.json", "w"), indent=0, ensure_ascii=False); table(T)


if __name__ == "__main__":
    main(*sys.argv[1:])
