# -*- coding: utf-8 -*-
"""調增益：36 組隨機增益，只用種子 100–103。挑選時同時看：知道走線（人體、半亂、重長）、延遲 20 ms、學來的走線。寫到 gains.json。"""
import json, os, sys
from body import *
from control import *
from tasks import *
from learn import *
from regrow import regrow
from multiprocessing import Pool

SPACE = dict(wp=(12, 45), z=(.7, 1.8), fc=(10, 40), ki=(.4, 4), kt=(.5, 3), kv=(50, 250), kl=(.05, .6), pri=(.03, 1.))
CASES = (("human", 101, "true", {}), ("half", 102, "true", {}), ("half", 102, "true", dict(delay=.02)), ("half", 102, "learn", {}), ("human", 103, "learn", {}), ("regrow", 100, "true", {}))
maps, gens = {}, {}


def learned(kind, seed):
    P = Plant(kind, seed); L = LearnedMap(P); guided(P, L, 40., seed); return L


def one(a):
    g, (kind, seed, how, over) = a; P = Plant("full", seed, gen=gens[seed], **over) if kind == "regrow" else Plant(kind, seed, **over); C = Controller(P, maps[kind, seed] if how == "learn" else TrueMap(P), g); r = score(P, C, seed); return min(r["rms"], 30) / 3 + min(r["worst"], 90) / 9


if __name__ == "__main__":
    ks = [c[:2] for c in CASES if c[2] == "learn"]
    gens[100] = regrow(100)[0]
    with Pool(4) as p: maps.update(zip(ks, p.starmap(learned, ks)))
    g = np.random.default_rng(1); cand = [dict(DEFAULT)] + [{**DEFAULT, **{k: float(np.exp(g.uniform(*np.log(v)))) for k, v in SPACE.items()}} for _ in range(35)]
    with Pool(4) as p:
        first = np.array(p.map(one, [(c, k) for c in cand for k in CASES[2:4]], chunksize=1)).reshape(-1, 2).mean(1); top = np.argsort(first)[:7]; print(first.round(2), flush=True)
        c = np.array(p.map(one, [(cand[i], k) for i in top for k in CASES], chunksize=1)).reshape(-1, len(CASES))
    b = top[c.mean(1).argmin()]; print(c.round(2)); out = {k: float(f"{v:.4g}") for k, v in cand[b].items()}; json.dump(out, open("gains.json", "w"), indent=1); print(b, out)
