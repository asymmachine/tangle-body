# -*- coding: utf-8 -*-
"""
身體報告有沒有用：同一張地圖、不同的身體狀態，正確的路線不同
============================================================
全肌肉身體。每題先走約 1.2 m 的試探段（兩條路共用），再選一條路：
  over    直走，中途跨過一道坎
  around  平地繞路，比較長
  help    停下求援（不模擬，固定得分）
身體狀態 = 先前走了多久（疲勞）+ 哪些肌肉失去多少運動單位。身體報告只用機上訊號（張力 ÷ 想要的張力）。

  python body_report.py wear                 # 走到跌倒，存下每 5 s 的疲勞狀態
  python body_report.py exam SET.json        # 產生 48 題正式題
  python body_report.py run SET.json OUT [probe | over,around]   # 逐題寫 OUT/<id>.<路>.json，可中斷續跑；probe 只走試探段
"""
from __future__ import annotations
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
from mission import Mission
from depot import Navigator
from model import LEGS

HERE = os.path.dirname(os.path.abspath(__file__)); WEAR = f"{HERE}/results/body_wear.npz"
HIP = ["GLU", "GMD"]
PROBE, NEAR, SPEED = 1.2, 0.30, 0.35


def world(s):
    """s: direct（試探段終點到目標的直線距離）、detour（繞路長度）、bar（坎高 m）、side（±1）"""
    L = s["direct"]; w = .5 * math.sqrt(max(s["detour"] ** 2 - L ** 2, 0))
    far = np.array([0., 50.])
    return dict(beacons=np.array([[PROBE + L, 0.]] * 3), obs=[], ridge=np.r_[PROBE + L / 2, 0., 0., s["bar"]], slip=np.r_[far, .1, .6],
                inj=dict(t=1e9), push=dict(t=1e9, fy=0., dur=.1), via=np.array([PROBE + L / 2, s["side"] * w]))


class Trip(Mission):
    def __init__(self, s, route):
        self.s = s; self.nav = Navigator(s["seed"]); self.route = route; self.report = None
        super().__init__(s["seed"], "muscle", record=False, events=False, T=1e9, world=world(s), adapt={}, payload=s.get("payload", 0.0))
        mu, b = self.r.mu, self.r.b
        if s["wear"] > 0:                                                 # 之前走過的路：直接換上真實走出來的疲勞狀態
            z = np.load(WEAR); mu.cap[:] = z["cap"][int(np.argmin(np.abs(z["t"] - s["wear"])))]
        for nm, loss in s["inj"].items():                                 # 隨機挑運動單位，累計力量佔比到 loss 為止
            m = b.names.index(nm); o = np.random.default_rng(s["seed"] + m).permutation(mu.P.size); mu.alive[m, o[np.cumsum(mu.P[o]) <= loss]] = 0
        self.ib = 3                                                       # 到達由下面判斷

    def go(self, tmax=90.0):
        w = self.w; G = w["beacons"][0]; path = [np.array([PROBE, 0.])] + ([w["via"]] if self.route == "around" else []) + [G]
        d = self.r.d; S = []; t_end = tmax; high = 0.0; far = (1e9, 0.0)     # far：到下一個路點的最近距離與當時時刻
        while self.done is None and d.time < t_end:
            c = self.nav.act(self, path[0], SPEED); self.r.set_cmd(c); self.run(.1); high = max(high, self.acc["wmax"])
            if self.report is None:
                S.append((self.acc["F"] / self.acc["n"], self.acc["Fd"] / self.acc["n"], self.acc["E"] / self.acc["n"], self.acc["wmax"], self.acc["ro"] / self.acc["n"], d.qpos[2]))
            e = np.hypot(*(path[0] - d.qpos[:2]))
            if e < far[0] - .1:
                far = (e, d.time)
            elif d.time > far[1] + 10 and self.done is None:              # 10 s 沒有前進 = 卡住
                self.done = "stuck"
            if e < NEAR:
                path.pop(0); far = (1e9, d.time)
                if self.report is None:
                    self.report = self.summary(S)
                    if self.route == "probe":
                        break
                if not path:
                    self.done = "success"
        return dict(id=self.s["id"], route=self.route, done=self.done or "timeout", t=round(d.time, 2), left=round(float(np.hypot(*(G - d.qpos[:2]))), 2), x=round(float(d.qpos[0]), 2), peak_tilt=round(math.degrees(high), 1), report=self.report)

    def summary(self, S):
        S = S[len(S) // 3:]; F, Fd, E = (np.mean([q[i] for q in S], 0) for i in range(3)); r = self.r; F0 = r.b.Fmax * r.mu.tech["sigma"]
        return dict(names=r.b.names, delivered=np.round(F / np.maximum(Fd, .05 * F0), 3).tolist(), drive=np.round(E, 3).tolist(), load=np.round(Fd / F0, 3).tolist(), learned=np.round(r.weak, 3).tolist(),
                    peak_tilt=round(math.degrees(max(q[3] for q in S)), 1), mean_roll=round(math.degrees(np.mean([q[4] for q in S])), 1), height=round(float(np.mean([q[5] for q in S])), 3), t=round(r.d.time, 2))


def scenarios(seed, n, strange, tag):
    """strange=False：疲勞 + 至多一塊膝／踝伸肌受傷（校準題只有這種）。True：校準裡沒出現過的狀況。"""
    g = np.random.default_rng(seed); S = []
    for i in range(n):
        direct = g.uniform(1.6, 3.0); wear = float(g.uniform(3, 42)); inj = {}; load = 0.0; leg = lambda: LEGS[int(g.integers(4))]
        k = ["two_legs", "hip", "payload"][i % 3] if strange else ("single" if i % 2 else "wear")
        if k == "single":
            inj = {f"{leg()}.{g.choice(['VAS', 'SOL'])}": float(g.uniform(.4, .9))}
        elif k == "two_legs":                                             # 兩條腿同名肌肉一起弱，和別條腿比較會低估
            m = str(g.choice(["VAS", "SOL"])); inj = {f"{x}.{m}": float(g.uniform(.4, .8)) for x in g.choice(LEGS, 2, replace=False)}
        elif k == "hip":
            x = leg(); inj = {f"{x}.{m}": float(g.uniform(.5, .9)) for m in HIP}
        elif k == "payload":
            load = float(g.uniform(1.0, 3.0))
        S.append(dict(id=f"{tag}{i:02d}", kind=k, seed=int(seed * 100 + i), direct=round(direct, 2), detour=round(direct * g.uniform(1.5, 3.0), 2), bar=round(float(g.uniform(.010, .028)), 4), side=int(g.choice([-1, 1])), wear=round(wear, 1), inj=inj, payload=round(load, 2)))
    return S


def exam(seed=907, n=24):
    """正式題：n 題見過的狀況 + n 題沒見過的，打散後重新編號，題號不透露種類。"""
    S = scenarios(seed, n, False, "") + scenarios(seed + 1, n, True, "")
    return [dict(S[j], id=f"t{i:02d}") for i, j in enumerate(np.random.default_rng(seed + 2).permutation(len(S)))]


def one(a):
    s, route, out = a; p = f"{out}/{s['id']}.{route}.json"
    if os.path.exists(p):
        return json.load(open(p))
    t0 = time.time(); r = Trip(s, route).go(); r["wall"] = round(time.time() - t0); json.dump(r, open(p, "w")); return r


def wear():
    s = dict(id="wear", seed=1, direct=40., detour=40., bar=0., side=1, wear=0, inj={}); M = Trip(s, "over"); T, C = [0.], [M.r.mu.cap.copy()]; d = M.r.d
    while M.done is None and d.time < 120:
        M.r.set_cmd(M.nav.act(M, np.array([40., 0.]), SPEED)); M.run(.1)
        if d.time > T[-1] + 2.5:
            T.append(d.time); C.append(M.r.mu.cap.copy())
    print("fell at", round(d.time, 1), "x", round(d.qpos[0], 1)); np.savez_compressed(WEAR, t=np.array(T), cap=np.array(C, np.float32))


if __name__ == "__main__":
    if sys.argv[1] == "wear":
        wear()
    elif sys.argv[1] == "exam":
        json.dump(exam(), open(sys.argv[2], "w"), indent=0)
    else:
        S = json.load(open(sys.argv[2])); out = sys.argv[3]; os.makedirs(out, exist_ok=True)
        J = [(s, r, out) for s in S for r in (sys.argv[4].split(",") if len(sys.argv) > 4 else s.get("routes", ["over", "around"]))]
        with Pool(4) as p:
            for r in p.imap_unordered(one, J):
                print(r["id"], r["route"], r["done"], r["t"], "left", r["left"], "tilt", r["peak_tilt"], r["wall"], "s", flush=True)
