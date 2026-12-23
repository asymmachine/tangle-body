# -*- coding: utf-8 -*-
"""
調脊髓層增益：三種身體用同一份預算、同一組考題，避免「只幫其中一種調參」。
考題（每題 4.6 s）：直走、邊走邊轉、側移、直走 + 側推。得分 = 站住時間 − 姿態晃動 − 速度誤差。
  python tune.py KIND [輪數] [每輪候選]
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
from spinal import Robot, GAIN0

KEYS = ["tl", "lead", "ia", "ib", "fvc", "lam", "kp", "kd", "ma", "hz", "hd", "rp", "rd", "kv", "raib", "jd", "capf", "tone", "land", "ramp", "hipd"]
TESTS = [((.45, 0, 0), 0), ((.4, 0, .9), 0), ((.1, .2, 0), 0), ((.4, 0, 0), 14), ((.3, 0, -.9), -14)]


def score(a, T=4.6):
    kind, g, i = a[:3]; (vx, vy, wz), fy = TESTS[i]
    r = Robot(kind, seed=i, gains=g, tech=a[3] if len(a) > 3 else None)
    if fy:
        r.push = (2.6, 0, fy, .15)
    n = 0; rp = 0.0; ve = 0.0
    while r.d.time < T and r.fell is None:
        if r.k == 1000:
            r.set_cmd(dict(gait="trot", vx=vx, vy=vy, yaw_rate=wz, step_height=.055))
        r.step()
        if r.d.time > 1.5 and r.k % 20 == 0:
            _, Rz, _, ro, pi = r.base(); v = Rz.T @ r.v_f
            n += 1; rp += ro * ro + pi * pi; ve += (v[0] - vx) ** 2 + (v[1] - vy) ** 2 + .1 * (r.d.qvel[5] - wz) ** 2
    if n == 0:
        return -3.0
    return min(r.d.time, T) / T * 2 - 2 - 6 * np.sqrt(rp / n) - 1.0 * np.sqrt(ve / n)


def main():
    kind = sys.argv[1]; gens = int(sys.argv[2]) if len(sys.argv) > 2 else 6; pop = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    g = np.random.default_rng(0); path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gains.json")
    allg = json.load(open(path)) if os.path.exists(path) else {}
    base = np.log([max({**GAIN0, **allg.get(kind, {})}[k], 0.01) for k in KEYS]); sig = 0.12; nt = len(TESTS)
    with Pool(int(os.environ.get("WORKERS", 4))) as p:
        def ev(X):
            s = p.map(score, [(kind, dict(zip(KEYS, np.exp(x))), i) for x in X for i in range(nt)], chunksize=1)
            S = np.array(s).reshape(len(X), nt); return S.mean(1) + .5 * S.min(1)
        mu = base.copy(); best = (ev([mu])[0], mu.copy()); print(kind, "start", round(best[0], 3), flush=True)
        for t in range(gens):
            X = [mu + sig * g.normal(size=len(mu)) for _ in range(pop)]; f = ev(X); o = np.argsort(-f)[: max(3, pop // 4)]
            if f[o[0]] > best[0]:
                best = (f[o[0]], X[o[0]].copy())
            mu = .5 * best[1] + .5 * np.mean([X[i] for i in o], 0); sig *= .82
            print(kind, t, "best", round(best[0], 3), "gen mean", round(f.mean(), 3), flush=True)
            allg = json.load(open(path)) if os.path.exists(path) else {}
            allg[kind] = {k: float(f"{v:.4g}") for k, v in zip(KEYS, np.exp(best[1]))}; json.dump(allg, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
