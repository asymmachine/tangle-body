# -*- coding: utf-8 -*-
"""每種控制器同樣的調參預算：60 組隨機增益，種子 100–103，任務 A + B。結果寫到 gains.json。"""
import json, os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from tasks import *

SPACE = dict(wp=(15, 150), z=(.5, 1.5), fc=(8, 60), kt=(.5, 15), kv=(10, 400))
EXTRA = dict(own={}, qp={}, qp_plus=dict(ki=(.5, 8)), local=dict(kl=(2e3, 2e4), ki=(.5, 8)))


def cost(a):
    mode, g, seeds = a; c = []
    for s in seeds:
        for f, l1, l2 in ((score_all, 3, 6), (score_single, 1.5, 3)):
            P = hand(seed=s); r = f(P, Controller(P, mode, g), s); c.append(r["rms"] / l1 + r["worst"] / l2)
    return float(np.mean(c))


if __name__ == "__main__":
    out = json.load(open("gains.json")) if os.path.exists("gains.json") else {}
    with Pool(4) as p:
        for mode in sys.argv[1:] or EXTRA:
            g = np.random.default_rng(1); sp = {**SPACE, **EXTRA[mode]}
            cand = [{k: float(np.exp(g.uniform(np.log(a), np.log(b)))) for k, (a, b) in sp.items()} for _ in range(60)]
            if mode in ("local", "qp_plus"):
                for c in cand: c["mu"] = .1
            c1 = np.array(p.map(cost, [(mode, c, (100,)) for c in cand], chunksize=1)); top = np.argsort(c1)[:8]
            c2 = np.array(p.map(cost, [(mode, cand[i], (100, 101, 102, 103)) for i in top], chunksize=1)); b = int(top[c2.argmin()])
            out[mode] = dict(gains={k: float(f"{v:.4g}") for k, v in cand[b].items()}, cost=float(c2.min())); print(mode, out[mode], np.sort(c2)[:4].round(2), np.sort(c1)[[0, 10, 30]].round(2), flush=True)
    json.dump(out, open("gains.json", "w"), indent=1)
