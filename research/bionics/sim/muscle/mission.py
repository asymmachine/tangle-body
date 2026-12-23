# -*- coding: utf-8 -*-
"""
大模型在環的任務：隱藏場地 + 隱藏損傷，逐個決策週期推進
======================================================
場地由種子生成：3 個依序的信標、立柱、一道橫在路上的矮坎、一塊看不見的濕滑地、一次側推、
以及某個時刻某條腿某塊肌肉突然失去大部分運動單位。大模型只看得到 observe() 給的文字，
看不到種子、滑區位置、側推時刻和損傷內容。

  python mission.py serve --out RUN --seed-file SECRET   # 常駐，模擬在兩次指令之間暫停
  python mission.py send --out RUN '{"gait":"trot","vx":0.4}'   # 送一組下行信號，模擬前進一個週期，印出新觀測
"""
from __future__ import annotations
import argparse, json, math, os, socket, sys, time
import numpy as np
import mujoco
from model import LEGS, JNT, BODIES
from spinal import Robot, CMD0

RAYS = np.deg2rad([-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90])
REACH = 0.30


def make_world(seed):
    g = np.random.default_rng(seed)
    b = []; p = np.zeros(2); hd = 0.0
    for i in range(3):
        hd += g.uniform(-0.75, 0.75); r = g.uniform(1.7, 2.3)
        p = p + r * np.array([math.cos(hd), math.sin(hd)]); b.append(p.copy())
    pts = [np.zeros(2)] + b; obs = []
    for i in range(3):                                                    # 每段路線附近放立柱，至少一根擋在直線上
        a, c = pts[i], pts[i + 1]; u = (c - a) / np.linalg.norm(c - a); n = np.array([-u[1], u[0]])
        for j in range(3):
            s = g.uniform(.45, .65) if j == 0 else g.uniform(.2, .9)
            off = g.uniform(-.08, .08) if j == 0 else g.choice([-1, 1]) * g.uniform(.6, .95)
            q = a + (c - a) * s + n * off
            if min(np.linalg.norm(q - z) for z in pts) > .55 and all(np.linalg.norm(q - o[:2]) > .85 for o in obs):
                obs.append(np.r_[q, g.uniform(.05, .09), g.uniform(.25, .5)])
    k = int(g.integers(1, 3)); a, c = pts[k], pts[k + 1]; u = (c - a) / np.linalg.norm(c - a)
    ridge = np.r_[a + (c - a) * .82, math.atan2(u[1], u[0]), g.uniform(.016, .026)]
    k2 = int(g.integers(0, 3)); q = pts[k2] + (pts[k2 + 1] - pts[k2]) * g.uniform(.3, .8)
    slip = np.r_[q, .35, g.uniform(.18, .30)]
    inj = dict(t=float(g.uniform(5, 9)), leg=LEGS[int(g.integers(4))], mus=str(g.choice(["VAS", "SOL", "GAS"])), loss=float(g.uniform(.65, .85)))
    push = dict(t=float(g.uniform(9.5, 13)), fy=float(g.choice([-1, 1]) * g.uniform(18, 28)), dur=.15)
    return dict(beacons=np.array(b), obs=obs, ridge=ridge, slip=slip, inj=inj, push=push)


def world_xml(w):
    x = "".join(f'<geom name="ob{i}" type="cylinder" pos="{o[0]:.4f} {o[1]:.4f} {o[3]/2:.4f}" size="{o[2]:.4f} {o[3]/2:.4f}" group="3"/>' for i, o in enumerate(w["obs"]))
    r = w["ridge"]
    x += f'<geom name="ridge" type="box" pos="{r[0]:.4f} {r[1]:.4f} {r[3]/2 - .01:.4f}" euler="0 0 {r[2]:.4f}" size=".03 .45 {r[3]/2 + .01:.4f}" group="4"/>'
    s = w["slip"]                                                         # 濕滑地：0.4 mm 厚的低摩擦薄片，優先決定摩擦
    x += f'<geom name="slip" type="cylinder" pos="{s[0]:.4f} {s[1]:.4f} -.0096" size="{s[2]} .01" friction="{s[3]:.3f} .01 .001" priority="1" group="5"/>'
    return x


class Mission:
    def __init__(self, seed, kind="hybrid", period=0.5, tech=None, record=True, events=True, T=45.0, injure=True, world=None, **kw):
        self.w = world or make_world(seed); self.period = period; self.T = T
        self.r = Robot(kind, seed=1, world=world_xml(self.w), tech=tech, **kw)
        self.ib = 0; self.done = None; self.ev = events; self.hurt = injure; self.injured = False; self.record = record
        self.rec = dict(t=[], xpos=[], xquat=[], af=[], F=[], E=[], am=[], tm=[], con=[]); self.spk = []; self.tr = []
        self.log = []; self.w_fell = None; self.last_reach = None
        if self.ev:
            p = self.w["push"]; self.r.push = (p["t"], 0, p["fy"], p["dur"])
        self.run(0.6)                                                     # 先站穩

    def run(self, T):
        r = self.r; n = round(T / r.dt); d = r.d; sp = None
        self.acc = dict(n=0, Fd=0, F=0, E=0, a=0, slip=np.zeros(4), st=np.zeros(4), tq=0, tp=0, e0=r.energy(), x0=d.qpos[:2].copy(), t0=d.time, ro=0, pi=0, wmax=0.0, bump=set())
        A = self.acc
        for _ in range(n):
            if self.ev and self.hurt and not self.injured and d.time >= self.w["inj"]["t"]:
                i = self.w["inj"]; self.injured = True; nm = f"{i['leg']}.{i['mus']}"
                if r.nm and nm in r.b.names:                              # 失去最大的那批運動單位（按力量佔比）
                    m = r.b.names.index(nm); order = np.random.default_rng(5).permutation(120); c = np.cumsum(r.mu.P[order])
                    r.mu.alive[m, order[c <= i["loss"]]] = 0
            r.step()
            if r.nm:
                sp = r.mu.spk.astype(bool) if sp is None else sp | r.mu.spk.astype(bool)
            if r.k % 4 == 0:
                A["n"] += 1; _, _, _, ro, pi = r.base(); A["ro"] += abs(ro); A["pi"] += abs(pi); A["wmax"] = max(A["wmax"], abs(ro), abs(pi))
                if r.nm:
                    A["Fd"] += r.Fdes; A["F"] += r.mu.Fm; A["E"] += r.E; A["a"] += r.mu.am
                if r.nmot:
                    A["tq"] += np.abs(r.tm_out)
                for l in range(4):
                    if r.contact[l] and r.stance[l]:
                        v = np.zeros(6); mujoco.mj_objectVelocity(r.m, d, mujoco.mjtObj.mjOBJ_SITE, r.b.sole[l], v, 0)
                        A["slip"][l] += np.hypot(v[3], v[4]); A["st"][l] += 1
                for i in range(d.ncon):
                    for g in (d.contact[i].geom1, d.contact[i].geom2):
                        nme = r.m.geom(g).name
                        if nme.startswith("ob"):
                            A["bump"].add("obstacle")
            if self.record and r.k % 40 == 0:                             # 50 fps
                R = self.rec; R["t"].append(d.time); R["xpos"].append(d.xpos[1:].copy()); R["xquat"].append(d.xquat[1:].copy())
                if r.nm:
                    R["af"].append((np.clip(r.mu.af, 0, 1) * 255).astype(np.uint8)); R["F"].append(r.mu.Fm.copy()); R["E"].append(r.E.copy()); R["am"].append(r.mu.am.copy())
                    self.spk.append(np.packbits(sp)); sp = None
                R["tm"].append(r.tm_out.copy() if r.nmot else np.zeros((4, 0))); R["con"].append(r.contact.copy())
            if self.done is None and self.ib < 3 and np.hypot(*(self.w["beacons"][self.ib] - d.qpos[:2])) < REACH:
                self.ib += 1; self.last_reach = d.time; self.tr.append((d.time, f"beacon {self.ib}"))
                if self.ib == 3:
                    self.done = "success"
            if r.fell is not None and self.done is None:
                self.done = "fell"
            if self.done:
                break
        if self.done is None and d.time > self.T:
            self.done = "timeout"

    def observe(self):
        """大模型看到的全部內容。"""
        r, d, A = self.r, self.r.d, self.acc; n = max(A["n"], 1)
        _, Rz, yaw, ro, pi = r.base(); dt = max(d.time - A["t0"], 1e-6)
        v = (Rz.T @ np.r_[d.qpos[:2] - A["x0"], 0]) / dt
        o = [f"t={d.time:.2f}s  status={self.done or 'running'}  beacons reached {self.ib}/3"]
        if self.ib < 3:
            e = Rz.T @ np.r_[self.w["beacons"][self.ib] - d.qpos[:2], 0]
            o.append(f"next beacon: distance {np.hypot(e[0], e[1]):.2f} m, bearing {math.degrees(math.atan2(e[1], e[0])):+.0f} deg (left +)")
        rg = []
        for a in RAYS:
            u = Rz @ np.array([math.cos(a), math.sin(a), 0]); gid = np.array([-1], np.int32)
            x = mujoco.mj_ray(r.m, d, d.qpos[:3] * [1, 1, 0] + [0, 0, .12], u, np.array([0, 0, 0, 1, 0, 0], np.uint8), 1, -1, gid)
            rg.append(f"{math.degrees(a):+.0f}:{'--' if x < 0 or x > 2.5 else f'{x:.2f}'}")
        o.append("range from body centre (deg:m) " + " ".join(rg))
        rr = self.w["ridge"]; e = Rz.T @ np.r_[rr[:2] - d.qpos[:2], 0]    # 前視：只在 0.9 m 內看得到坎
        if 0 < e[0] < .9 and abs(e[1]) < .6:
            o.append(f"ground ahead: raised bar at {e[0]:.2f} m, height about {round(rr[3]*200)/2:.1f} cm")
        o.append(f"mean velocity last period: forward {v[0]:+.2f} lateral {v[1]:+.2f} m/s; yaw rate now {d.qvel[5]:+.2f} rad/s; body height {d.qpos[2]:.3f} m")
        o.append(f"tilt: roll {math.degrees(ro):+.1f} (right-down +), pitch {math.degrees(pi):+.1f} (nose-down +) deg; mean |roll| {math.degrees(A['ro']/n):.1f} |pitch| {math.degrees(A['pi']/n):.1f}, peak {math.degrees(A['wmax']):.1f}")
        o.append("foot slip in stance m/s: " + " ".join(f"{L} {A['slip'][l]/max(A['st'][l],1):.2f}" for l, L in enumerate(LEGS)) + ("  | body/leg touched an obstacle" if A["bump"] else ""))
        if r.nm:
            Fd = (A["Fd"] / n).reshape(4, -1); F = (A["F"] / n).reshape(4, -1); E = (A["E"] / n).reshape(4, -1); a = (A["a"] / n).reshape(4, -1)
            o.append("muscle   " + "".join(f"{x:>17s}" for x in r.b.mus) + "   (drive% / tension N / wanted N)")
            for l, L in enumerate(LEGS):
                o.append(f"  {L}     " + "".join(f"{E[l,i]*100:6.0f}/{F[l,i]:4.0f}/{Fd[l,i]:4.0f} " for i in range(r.nm)))
        if r.nmot:
            tq = A["tq"] / n
            o.append("motor mean |torque| Nm: " + "  ".join(f"{L} " + "/".join(f"{x:.1f}" for x in tq[l]) for l, L in enumerate(LEGS)) + f"  ({'/'.join(r.b.mot)})")
        e = r.energy(); o.append(f"power last period: muscle {(e['muscle']-A['e0']['muscle'])/dt:.0f} W, motor {(e['motor']-A['e0']['motor'])/dt:.0f} W")
        return "\n".join(o)

    def decide(self, cmd, meta=None):
        ob = self.observe(); t = self.r.d.time
        self.r.set_cmd(cmd); self.run(self.period)
        self.log.append(dict(t=round(t, 3), obs=ob, cmd=cmd, **(meta or {})))

    def save(self, out):
        r = self.r; os.makedirs(out, exist_ok=True)
        R = {k: np.array(v) for k, v in self.rec.items()}
        np.savez_compressed(f"{out}/rec.npz", spk=np.array(self.spk), **R)
        w = {k: (v.tolist() if isinstance(v, np.ndarray) else [list(map(float, x)) for x in v] if isinstance(v, list) and len(v) and isinstance(v[0], np.ndarray) else v) for k, v in self.w.items()}
        json.dump(dict(kind=r.b.kind, period=self.period, done=self.done, t_end=r.d.time, beacons=self.ib, trace=self.tr, energy=r.energy(), mass=r.b.mass, world=w, decisions=self.log),
                  open(f"{out}/run.json", "w"), ensure_ascii=False, indent=1)


def send(out, cmd):
    s = socket.socket(socket.AF_UNIX); s.connect(f"{out}/sock"); s.sendall(cmd.encode()); s.shutdown(socket.SHUT_WR); b = b""
    while (x := s.recv(65536)):
        b += x
    print(b.decode())


def serve(M, out):
    os.makedirs(out, exist_ok=True); sk = f"{out}/sock"
    if os.path.exists(sk):
        os.remove(sk)
    s = socket.socket(socket.AF_UNIX); s.bind(sk); s.listen(1); t_out = time.time(); print("ready", flush=True)
    while True:
        c, _ = s.accept(); q = b""
        while (x := c.recv(65536)):
            q += x
        t_in = time.time()
        try:
            cmd = json.loads(q or b"{}"); note = cmd.pop("note", "")
            if cmd and M.done is None:                                    # 空指令 = 只看不動
                M.decide(cmd, dict(note=note, latency_s=round(t_in - t_out, 2)))
            c.sendall(M.observe().encode())
        except Exception as e:
            c.sendall(f"bad command, simulation did not advance: {e!r}".encode())
        c.close(); t_out = time.time()
        if M.done:
            M.save(out)


def main():
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["serve", "send"]); p.add_argument("cmd", nargs="?", default="{}")
    p.add_argument("--out", required=True); p.add_argument("--seed-file"); p.add_argument("--kind", default="hybrid"); p.add_argument("--period", type=float, default=0.5)
    a = p.parse_args()
    if a.mode == "send":
        return send(a.out, a.cmd)
    serve(Mission(int(open(a.seed_file).read()), a.kind, a.period), a.out)


if __name__ == "__main__":
    main()
