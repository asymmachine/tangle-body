# -*- coding: utf-8 -*-
"""
第二輪任務：世界不等大模型
==========================
六個站，只有一個是真正的充電站，只准對接一次。每站的牌子要走到 0.8 m 內才讀得到，寫著一句線索；
其中一塊牌子說謊，說謊的是哪一塊由規則決定，途中無線電會更正這條規則。場地、線索、損傷、側推都由種子生成。

三層控制，各跑各的頻率：
  大模型   想完才說話（幾秒到幾十秒一次）：去哪站、排隊去哪幾站、對接哪站。它想多久，機器人就按舊目標繼續走多久。
  本地導航 10 Hz：只用帶噪聲的測距與會漂移的里程計，繞柱走到目標。手寫，不是學出來的。
  脊髓層   500 Hz：spinal.py。

  python depot.py serve --out RUN --seed-file SECRET [--kind hybrid]
  python depot.py send --out RUN '{"queue":["C","A"]}'      # 回傳新觀測；兩次 send 之間的真實秒數會原樣算進模擬
  python depot.py again                                      # 按原時刻重放三次實跑，並重放「會學損傷」的版本
  python depot.py why                                        # 全肌肉身體長任務為何倒下：拿掉損傷／拿掉疲勞
  python depot.py base [KIND..]                              # 對照：規則解題器（知道題型）× 決策延遲
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import numpy as np
import mujoco
from model import LEGS
from mission import Mission, world_xml, serve, send
from replay import summary

COL = ["red", "blue", "green", "yellow", "white", "black"]; ST = "ABCDEF"; READ = 0.8; NEAR = 0.45
RULE0 = "Exactly one sign lies: the one on the station with the MOST lamps. All other signs are true."
RULE1 = "Correction from the depot: the lying sign is the one on the station with the FEWEST lamps. All others, including the one with the most lamps, are true."


def clue(g, p, col, lamps):
    """一句線索與它對每個候選站的真假。"""
    k = int(g.integers(7)); x = int(g.integers(6)); X = f"station {ST[x]}"
    if k == 0:
        return f"The dock is not the {COL[col[x]]} station.", [col[s] != col[x] for s in range(6)]
    if k == 1:
        y = int((x + g.integers(1, 6)) % 6); return f"The dock is painted either {COL[col[x]]} or {COL[col[y]]}.", [s in (x, y) for s in range(6)]
    if k == 2:
        return f"The dock lies further north than {X}.", [p[s, 1] > p[x, 1] for s in range(6)]
    if k == 3:
        return f"You will find the dock to the west of {X}.", [p[s, 0] < p[x, 0] for s in range(6)]
    if k == 4:
        return f"{X[0].upper() + X[1:]} has fewer lamps than the dock.", [lamps[s] > lamps[x] for s in range(6)]
    if k == 5:
        o = int(g.integers(2)); return f"The dock has an {'odd' if o else 'even'} number of lamps.", [lamps[s] % 2 == o for s in range(6)]
    r = np.hypot(*p.T); return f"Measured from where you started, the dock is nearer than {X}.", [r[s] < r[x] for s in range(6)]


def solve(T, lamps, rule):
    """T[i][s]：第 i 塊牌子在「充電站 = s」時是否為真。回傳所有自洽的候選。"""
    liar = int(np.argmax(lamps) if rule == 0 else np.argmin(lamps))
    return [s for s in range(6) if all(bool(T[i][s]) != (i == liar) for i in range(6))]


def make_depot(seed):
    g = np.random.default_rng(seed); P = []
    while len(P) < 6:
        q = np.array([g.uniform(-.6, 4.6), g.uniform(-2.5, 2.5)])
        if np.hypot(*q) > 1.3 and all(np.linalg.norm(q - z) > 1.4 for z in P):
            P.append(q)
    P = np.array(P); obs = []
    for _ in range(400):
        q = np.array([g.uniform(-.8, 4.8), g.uniform(-2.7, 2.7)])
        if len(obs) < 9 and np.hypot(*q) > .9 and all(np.linalg.norm(q - z) > .75 for z in P) and all(np.linalg.norm(q - o[:2]) > 1.0 for o in obs):
            obs.append(np.r_[q, g.uniform(.05, .09), g.uniform(.25, .5)])
    while True:                                                           # 兩條規則各有唯一解、答案不同，且每塊真話牌子都有用（少了它就不唯一）
        col = g.permutation(6); lamps = g.choice(np.arange(1, 10), 6, replace=False); C = [clue(g, P, col, lamps) for _ in range(6)]; T = [c[1] for c in C]
        a, b = solve(T, lamps, 0), solve(T, lamps, 1)
        if len(a) == len(b) == 1 and a != b and len({c[0] for c in C}) == 6:
            break
    i, j = g.permutation(6)[:2]; u = P[j] - P[i]
    ridge = np.r_[P[i] + .5 * u, math.atan2(u[1], u[0]), g.uniform(.016, .026)]
    k = g.permutation(6)[:2]; slip = np.r_[P[k].mean(0), .35, g.uniform(.18, .30)]
    inj = dict(t=float(g.uniform(8, 25)), leg=LEGS[int(g.integers(4))], mus=str(g.choice(["VAS", "SOL", "GAS"])), loss=float(g.uniform(.65, .85)))
    push = dict(t=float(g.uniform(12, 35)), fy=float(g.choice([-1, 1]) * g.uniform(18, 28)), dur=.15)
    return dict(beacons=P, obs=obs, ridge=ridge, slip=slip, inj=inj, push=push, color=[COL[c] for c in col], lamps=[int(x) for x in lamps], signs=[c[0] for c in C],
                truth=[[bool(x) for x in t] for t in T], dock_old=a[0], dock=b[0], radio_t=float(g.uniform(20, 32)))


class Navigator:
    """10 Hz 本地導航。輸入只有測距、里程計、目標；輸出 vx、vy、yaw_rate。"""
    R = np.deg2rad(np.arange(-120, 121, 10)); H = np.deg2rad(np.arange(-100, 101, 10))

    def __init__(self, seed):
        self.g = np.random.default_rng(seed); self.err = np.zeros(3); self.last = None; self.mem = np.zeros((0, 3)); self.h = 0.0; self.stuck = 0.0

    def odometry(self, M):
        d = M.r.d; yaw = M.r.base()[2]; p = np.r_[d.qpos[:2], yaw]
        if self.last is not None:                                         # 漂移：每走 1 m 約 2 cm 位置、0.6° 航向
            s = math.sqrt(np.hypot(*(p[:2] - self.last[:2])) + 1e-9); self.err += self.g.normal(size=3) * [.02 * s, .02 * s, .01 * s]
        self.last = p; return p + self.err

    def scan(self, M):
        d = M.r.d; Rz = M.r.base()[1]; out = []; gid = np.array([-1], np.int32)
        for a in self.R:
            x = mujoco.mj_ray(M.r.m, d, d.qpos[:3] * [1, 1, 0] + [0, 0, .12], Rz @ np.array([math.cos(a), math.sin(a), 0]), np.array([0, 0, 0, 1, 0, 0], np.uint8), 1, -1, gid)
            out.append(np.inf if x < 0 or x > 2 else x + self.g.normal() * .01)
        return np.array(out)

    def act(self, M, goal, v):
        """goal：目標在里程計座標的位置，或 None（原地站）。"""
        o = self.odometry(M); r = self.scan(M); t = M.r.d.time; ok = np.isfinite(r)
        self.pose = o
        q = np.c_[o[0] + r[ok] * np.cos(o[2] + self.R[ok]), o[1] + r[ok] * np.sin(o[2] + self.R[ok]), np.full(ok.sum(), t)]
        self.mem = np.vstack([self.mem[t - self.mem[:, 2] < 4], q])
        if goal is None:
            return dict(gait="stand", vx=0, vy=0, yaw_rate=0)
        c, s = math.cos(o[2]), math.sin(o[2]); B = np.array([[c, s], [-s, c]]); e = B @ (goal - o[:2]); L = np.hypot(*e); b = math.atan2(e[1], e[0])
        m = (self.mem[:, :2] - o[:2]) @ B.T; m = m[np.hypot(*(self.mem[:, :2] - goal).T) > .2] if len(m) else m
        best = (1e9, 0.0, 9.0)
        for h in np.r_[self.H, np.clip(b, -1.75, 1.75)]:
            u = np.array([math.cos(h), math.sin(h)]); al = m @ u; la = np.abs(m @ np.array([-u[1], u[0]])); on = (al > .0) & (al < min(L, 1.2)) & (la < .42)
            pen = float(np.max((.42 - la[on]) / .42 * (1.5 - al[on]), initial=0)) if on.any() else 0.0
            J = abs((h - b + math.pi) % (2 * math.pi) - math.pi) + 5 * pen + .25 * abs(h - self.h)
            if J < best[0]:
                best = (J, h, float(al[on].min()) if on.any() else 9.0)
        self.h += .5 * (best[1] - self.h); h = self.h
        near = m[(np.abs(m[:, 0]) < .35) & (np.abs(m[:, 1]) < .30)] if len(m) else m
        vy = float(np.clip(-.12 * np.sign(near[:, 1].mean()), -.12, .12)) if len(near) else 0.0
        return dict(gait="trot", vx=v * max(.08, math.cos(min(1.3 * abs(h), 1.5))) * min(1, .4 + best[2]), vy=vy, yaw_rate=float(np.clip(1.4 * h, -.7, .7)))


class Depot(Mission):
    def __init__(self, seed, kind="hybrid", record=True, T=150.0, **kw):
        w = make_depot(seed); self.know = {}; self.q = []; self.dock = None; self.v = .35; self.nav = Navigator(seed + 1); self.arrive = []; self.told = False; self.t_nav = 0.0; self.look = None
        super().__init__(seed, kind, record=record, T=T, world=w, **kw)
        self.ib = 3; self.period = 0.0

    def goal(self):
        """目標站：2.5 m 內看得到站上的信標，用相對位置；更遠只能靠地圖 + 里程計。"""
        x = self.dock if not self.q else self.q[0]
        if x is None:
            return None
        if not isinstance(x, str):
            return np.array(x, float)
        P = self.w["beacons"][ST.index(x)]; d = self.r.d; rel = P - d.qpos[:2]
        if np.hypot(*rel) < 2.5 and hasattr(self.nav, "pose"):
            a = self.nav.pose[2] - self.r.base()[2]; c, s = math.cos(a), math.sin(a)
            return self.nav.pose[:2] + np.array([[c, -s], [s, c]]) @ rel
        return P.copy()

    def advance(self, T):
        """世界往前走 T 秒；大模型不說話時，本地導航照舊目標做事。"""
        t1 = self.r.d.time + T; pk = 0.0
        while self.done is None and self.r.d.time < t1 - 1e-6:
            d = self.r.d; g = self.goal(); c = self.nav.act(self, g, self.v)
            if g is not None and np.hypot(*(g - self.nav.pose[:2])) < NEAR:
                x = self.q.pop(0) if self.q else self.dock
                self.arrive.append((round(d.time, 1), x))
                self.tr.append((d.time, f"at {x}"))
                if not self.q and self.dock == x:
                    self.done = "success" if ST.index(x) == self.w["dock"] else "wrong dock"; break
                c = dict(gait="trot", vx=0.0, vy=0.0, yaw_rate=0.0)
            for i, z in enumerate(self.w["beacons"]):
                if ST[i] not in self.know and np.hypot(*(z - d.qpos[:2])) < READ:
                    self.know[ST[i]] = dict(t=round(d.time, 1), color=self.w["color"][i], lamps=self.w["lamps"][i], sign=self.w["signs"][i])
            if not self.told and d.time > self.w["radio_t"]:
                self.told = True; self.tr.append((d.time, "radio"))
            self.r.set_cmd(c); self.run(.1); pk = max(pk, self.acc["wmax"])
        self.pk = max(getattr(self, "pk", 0), pk); self.tilt = pk

    def command(self, c):
        for x in list(c.get("queue", [])) + [c.get("dock")] * ("dock" in c):
            if isinstance(x, str) and x not in ST:
                raise ValueError(x)
        if "queue" in c:
            self.q = list(c["queue"]); self.dock = None
        if "dock" in c:
            self.dock = c["dock"]
        if "speed" in c:
            self.v = float(np.clip(c["speed"], .1, .5))
        self.r.set_cmd({k: v for k, v in c.items() if k in ("height", "step_height", "tone", "reflex", "drive", "cadence")})

    def observe(self):
        r, d = self.r, self.r.d; o = self.nav.pose if hasattr(self.nav, "pose") else np.zeros(3)
        s = [f"t={d.time:.1f}s status={self.done or 'running'} | you (dead reckoning) x={o[0]:+.2f} y={o[1]:+.2f} heading {math.degrees(o[2]):+.0f} deg | queue {self.q} dock {self.dock} | peak tilt since last look {math.degrees(getattr(self, 'tilt', 0)):.1f} deg"]
        s.append("map (x east, y north, m): " + "  ".join(f"{ST[i]}({z[0]:.1f},{z[1]:.1f})" for i, z in enumerate(self.w["beacons"])))
        s.append("rule: " + RULE0 + (f"\nRADIO (t={self.w['radio_t']:.1f}s): {RULE1}" if self.told else ""))
        s += [f"  {k}: {v['color']}, {v['lamps']} lamps, sign: \"{v['sign']}\"" for k, v in sorted(self.know.items())]
        s.append(f"arrivals {self.arrive}; unread {[x for x in ST if x not in self.know]}")
        if r.nm:                                                          # 體感：哪塊肌肉張力長期跟不上
            A = self.acc; f = (np.asarray(A["F"]) / np.maximum(A["Fd"], 1e-6)) if A["n"] else np.ones(r.b.nmus); k = np.argsort(f)[:3]
            s.append("weakest muscles now (tension/wanted): " + "  ".join(f"{r.b.names[i]} {f[i]:.2f}" for i in k))
        return "\n".join(s)

    def decide(self, cmd, meta=None):
        """先讓世界走掉大模型思考的真實秒數，新指令才生效。"""
        lag = (meta or {}).get("latency_s", 0.0); ob = self.look or self.observe(); t0 = self.r.d.time
        self.advance(lag); t = self.r.d.time; w = float(cmd.pop("wait", 0))
        if self.done is None and cmd:
            self.command(cmd)
        self.log.append(dict(t=round(t, 3), t_seen=round(t0, 3), obs=ob, cmd=dict(cmd, **({"wait": w} if w else {})), **(meta or {})))
        self.advance(max(w, .1)); self.look = self.observe()


def oracle_script(a):
    """對照：知道題型的規則解題器。看完六塊牌子就算答案；每次決策晚 lag 秒才生效。radio=False：沒有人替它寫「規則會改」。"""
    seed, kind, lag, radio, on = a[:5]; M = Depot(seed, kind, record=len(a) > 5, adapt={} if on else None); P = M.w["beacons"]; p = np.zeros(2); left = list(range(6)); q = []
    while left:
        i = min(left, key=lambda j: np.hypot(*(P[j] - p))); left.remove(i); q.append(ST[i]); p = P[i]
    M.advance(lag); M.command(dict(queue=q)); sent = None
    while M.done is None:
        M.advance(.5)
        if len(M.know) == 6 and (M.told or not radio):
            x = ST[solve(M.w["truth"], M.w["lamps"], int(radio))[0]]
            if x != sent:
                M.advance(lag); M.command(dict(queue=[], dock=x)); sent = x
        elif not M.q and len(M.know) < 6:                                 # 有站沒讀到就補去
            M.command(dict(queue=[x for x in ST if x not in M.know]))
    if len(a) > 5:
        M.save(a[5])
    return summary(M, seed=seed, kind=kind, lag=lag, radio=radio, adapt=on, inj=M.w["inj"] if M.injured else None)


def why(a):
    """全肌肉身體為什麼在長任務裡倒下：分別拿掉損傷、拿掉肌肉疲勞。"""
    seed, kind, inj, fat = a; M = Depot(seed, kind, record=False, injure=inj)
    if not fat:
        M.r.mu.fat[:] = 0
    P = M.w["beacons"]; p = np.zeros(2); left = list(range(6)); q = []
    while left:
        i = min(left, key=lambda j: np.hypot(*(P[j] - p))); left.remove(i); q.append(ST[i]); p = P[i]
    M.advance(4.); M.command(dict(queue=q + [ST[M.w["dock"]]], dock=ST[M.w["dock"]])); M.advance(200)   # 只測走路：答案直接給它
    return summary(M, seed=seed, kind=kind, injury=inj, fatigue=fat, cap=round(float((M.r.mu.cap * M.r.mu.P).sum(1).mean() / M.r.mu.P.sum()), 3))


def again(a):
    """把 runs/<name> 的指令按原時刻重放。on：同一串指令，但脊髓層會學會哪塊肌肉壞了。seed 揭盲後寫在 runs/<name>/seed。"""
    name, on = a; h = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(f"{h}/runs/{name}/run.json")); M = Depot(int(open(f"{h}/runs/{name}/seed").read()), R["kind"], record=False, adapt={} if on else None)
    for x in R["decisions"]:
        c = dict(x["cmd"]); w = c.pop("wait", 0); M.advance(x["latency_s"])
        if M.done is None and c:
            M.command(c)
        M.advance(max(w, .1))
    if on and M.done is None:                                             # 原本那次已經跌倒，指令用完了：把排隊的站走完為止
        M.advance(25)
    return summary(M, name=name, adapt=on, read=sorted(M.know), learned={M.r.b.names[i]: round(float(M.r.weak[i]), 2) for i in range(M.r.b.nmus) if M.r.weak[i] < .9} if on else None, original=[R["done"], round(R["t_end"], 2)])


SEEDS = list(range(201, 209))


def main():
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["serve", "send", "base", "again", "why"]); p.add_argument("cmd", nargs="*", default=[])
    p.add_argument("--out"); p.add_argument("--seed-file"); p.add_argument("--kind", default="hybrid"); a = p.parse_args()
    if a.mode == "send":
        return send(a.out, (a.cmd or ["{}"])[0])
    if a.mode == "serve":
        return serve(Depot(int(open(a.seed_file).read()), a.kind), a.out)
    from multiprocessing import Pool
    kinds = a.cmd or ["motor"]
    if a.mode == "again":
        with Pool(4) as pool:
            out = pool.map(again, [("live_hybrid", False), ("live_motor", False), ("live_muscle", False), ("live_muscle", True), ("live_hybrid", True)], chunksize=1)
        print(*out, sep="\n"); return json.dump(out, open(f"{os.path.dirname(os.path.abspath(__file__))}/results/depot_again.json", "w"), indent=1)
    if a.mode == "why":
        out = []
        with Pool(4) as pool:
            for x in pool.imap_unordered(why, [(s, "muscle", i, f) for i, f in ((False, True), (True, False), (False, False)) for s in SEEDS]):
                out.append(x); print(x, flush=True)
        return json.dump(out, open(f"{os.path.dirname(os.path.abspath(__file__))}/results/depot_why.json", "w"), indent=1)
    J = [(s, k, lag, True, False) for k in kinds if k == "motor" for lag in (0., 4., 15., 40.) for s in SEEDS] + [(s, k, 0., False, False) for k in kinds if k == "motor" for s in SEEDS] + \
        [(s, k, 4., True, on) for k in kinds if k != "motor" for on in (False, True) for s in SEEDS]
    out = []
    with Pool(4) as pool:
        for x in pool.imap_unordered(oracle_script, J):
            out.append(x); print(x, flush=True)
    json.dump(out, open(f"{os.path.dirname(os.path.abspath(__file__))}/results/depot_{'_'.join(kinds)}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
