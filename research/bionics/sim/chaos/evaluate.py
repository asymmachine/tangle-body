# -*- coding: utf-8 -*-
"""
正式測試（標準見 PLAN.md）。python3 evaluate.py theory|main|babble|copies|dead|guided|regrow [起 迄]，每個種子的結果寫到 results/。
guided（有人扶著擺弄）與 regrow（試錯重長）是計畫外加做，不改變判定。
"""
import json, os, sys, time
from body import *
from control import *
from tasks import *
from learn import *
from regrow import regrow
from theory import lost, weak
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); G = json.load(open(f"{HERE}/gains.json")) if os.path.exists(f"{HERE}/gains.json") else {}; SEEDS = range(700, 712); EXPLORE = 100.


def grown(seed):
    """重長的結果存檔，同一種亂法只算一次。"""
    f = f"{HERE}/results/grown_{seed}.json"
    if not os.path.exists(f): gen, h = regrow(seed); json.dump(dict(gen=gen.tolist(), hist=[round(float(x), 4) for x in h]), open(f, "w"))
    r = json.load(open(f)); return np.array(r["gen"]), r["hist"]


def one(a):
    """a = dict(kind, seed, know, copies, dead, regrow)。"""
    t = time.time(); a = {**dict(copies=1, dead=0., regrow=False), **a}; kind, seed, know = a["kind"], a["seed"], a["know"]; gen, h = grown(seed) if a["regrow"] else (None, []); P = Plant(kind, seed, a["copies"], a["dead"], gen); out = dict(a, lines=P.nl)
    if a["regrow"]: out.update(changed=int((gen > 0).sum()), tries=len(h) - 1)
    if know == "true": m = TrueMap(P); out.update(lost=lost(P, m), weak=weak(P, m, seed))
    elif know == "wrong": m = TrueMap(P, wrong=True)
    else:
        m = LearnedMap(P); e = explore(P, m, EXPLORE, seed, gains=G) if know == "babble" else guided(P, m, 40., seed)
        if e is None: return dict(out, rms=99., worst=99., hand=99.)
        tm = TrueMap(P); b = ~P.sk.hand; Z = [ref_all(P, seed)(x)[0] for x in np.arange(1, 6, .5)]; A = np.array([tm(z)[1][b] for z in Z]); B = np.array([m(z)[1][b] for z in Z]); out.update(arm_err=float(np.sqrt(((A - B) ** 2).mean() / (A ** 2).mean())), track=[float(np.mean(x)) for x in np.array_split(e, 8)])
    r = score(P, Controller(P, m, G), seed); return dict(out, **r, ok=bool(passed(r)), sec=round(time.time() - t))


JOBS = dict(
    main=[dict(kind=k, know=w, seed=s) for s in SEEDS for k in ("human", "half", "full") for w in ("true", "wrong") if (k, w) != ("human", "wrong")],
    babble=[dict(kind=k, know="babble", seed=s) for k in ("full", "half", "human") for s in SEEDS],
    copies=[dict(kind="full", know="true", copies=c, seed=s) for c in (2, 3) for s in SEEDS],
    dead=[dict(kind=k, know="true", dead=d, seed=s) for d in (.05, .1, .2, .3) for k in ("human", "full") for s in SEEDS],
    guided=[dict(kind=k, know="guided", seed=s) for k in ("half", "human", "full") for s in SEEDS],
    regrow=[dict(kind="full", know=w, regrow=True, seed=s) for w in ("true", "guided", "babble") for s in SEEDS] + [dict(kind="full", know="true", regrow=True, dead=d, seed=s) for d in (.05, .1, .2, .3) for s in SEEDS])

if __name__ == "__main__":
    os.makedirs(f"{HERE}/results", exist_ok=True); w = sys.argv[1]; todo = JOBS[w][slice(*map(int, sys.argv[2:4]))] if len(sys.argv) > 3 else JOBS[w]; f = f"{HERE}/results/{w}.json"; R = json.load(open(f)) if os.path.exists(f) else []; key = lambda r: tuple(r.get(k, d) for k, d in (("kind", 0), ("know", 0), ("copies", 1), ("dead", 0.), ("regrow", False), ("seed", 0))); have = {key(r) for r in R}
    with Pool(4) as p:
        if w == "regrow": p.map(grown, SEEDS, chunksize=1)
        for r in p.imap_unordered(one, [j for j in todo if key(j) not in have], chunksize=1): R.append(r); json.dump(R, open(f, "w"), ensure_ascii=False); print(key(r), round(r["rms"], 2), round(r["worst"], 1), r.get("ok"), flush=True)
    for k in sorted({key(r)[:-1] for r in R}, key=str): v = [r for r in R if key(r)[:-1] == k]; print(k, f"{sum(r.get('ok', False) for r in v)}/{len(v)}", "rms", round(float(np.median([r["rms"] for r in v])), 2), "worst", round(float(np.median([r["worst"] for r in v])), 1))
