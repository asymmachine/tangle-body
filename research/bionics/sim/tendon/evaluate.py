# -*- coding: utf-8 -*-
"""
正式測試（標準見 PLAN.md）。python3 evaluate.py main|hard|cut|scale|time|robust（robust 是正式測試後加做，用新種子 600–611），結果寫到 results/。
"""
import json, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
from tasks import *
from plant import IDEAL, routing
from control import allocate

SEEDS = range(500, 512); HERE = os.path.dirname(os.path.abspath(__file__)); G = {k: v["gains"] for k, v in json.load(open(f"{HERE}/gains.json")).items()}
HARD = dict(ideal=IDEAL, mu2=dict(mu=.2), delay10=dict(delay=.01), delay20=dict(delay=.02), delay50=dict(delay=.05), arm2=dict(arm_err=.10, arm_var=.20), arm3=dict(arm_err=.15, arm_var=.30),
            soft=dict(k=5e3), noise3=dict(enc_noise=.3, enc_bias=.9, ten_noise=.6, ten_gain=.09))
F = dict(A=score_all, B=score_single, C=score_grasp)
OK = dict(A=lambda r: r["rms"] <= 3 and r["worst"] <= 6, B=lambda r: r["rms"] <= 1.5 and r["worst"] <= 3, C=lambda r: r["slip"] <= 20)


if os.path.exists(f"{HERE}/gains_robust.json"): G_ROBUST = {k + "_robust": v["gains"] for k, v in json.load(open(f"{HERE}/gains_robust.json")).items()}
else: G_ROBUST = {}


def ctl(P, mode): return Controller(P, "local" if mode.startswith("local") else mode.split("_")[0], {**G, **G_ROBUST}[mode])


def one(a):
    task, mode, scheme, cond, seed = a; P = hand(scheme=scheme, seed=seed, obj=task == "C", **HARD.get(cond, {})); return dict(task=task, mode=mode, scheme=scheme, cond=cond, seed=seed, **F[task](P, ctl(P, mode), seed))


def cut(a):
    """t=1.5 秒斷一條線；看 2.5 秒之後。"""
    scheme, line, watch, seed = a; P = hand(scheme=scheme, seed=seed); C = ctl(P, "local"); C.watch = watch; ref, T, _ = ref_all(P, seed); found = []
    def on(t):
        if t >= 1.5: P.cut[line] = line >= 0
        if watch and C.found.any() and not found: found.append(t - 1.5)
    if line < 0: P.cut[:] = False
    def on0(t): pass
    o = run(P, C, ref, T, on if line >= 0 else on0)
    if o is None: return dict(scheme=scheme, line=line, watch=watch, seed=seed, own=99., other=99., bad=99)
    t, q, w, _ = o; e = rms(np.degrees(q - w)[t >= 2.5]); j = P.joints.index(P.owner[line]); finger = [P.joints[j] in c for c in CHAIN.values()].index(True); same = [k for k, x in enumerate(P.joints) if x in list(CHAIN.values())[finger] and k != j]; far = [k for k in range(P.nj) if k != j and k not in same]
    return dict(scheme=scheme, line=line, watch=watch, seed=seed, joint=P.owner[line], own=float(e[j]), same=float(rms(e[same])), far=float(rms(e[far])), bad=int((e > 6).sum()), found=found[0] if found else None, false=int(C.found.sum() - C.found[line]))


def closure(scheme):
    """斷第 i 條線後，還能單獨雙向出 0.05 N·m（手腕 0.3）的關節有幾個。"""
    j, R, owner = routing(ALL, scheme); out = []
    for i in range(R.shape[1]):
        ub = [(0, 80)] * R.shape[1]; ub[i] = (0, 0); lost = []
        for k, n in enumerate(j):
            for s in (1, -1):
                b = np.zeros(len(j)); b[k] = s * (.3 if n[:2] == "WR" else .05)
                if linprog(np.zeros(R.shape[1]), A_eq=R, b_eq=b, bounds=ub).status: lost.append(n); break
        out.append(dict(line=i, owner=owner[i], lost=lost))
    return out


def scale(a):
    # 只啟用部分手指時，鎖住的手指會擋路，所以規模測試一律關掉碰撞
    kind, n, mode, seed = a; P = hand(ALL[:n] if n < 6 else ALL, seed=seed) if kind == "hand" else trunk(n, seed); P.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT); r = score_all(P, ctl(P, mode), seed); return dict(kind=kind, n=n, joints=P.nj, lines=P.nl, mode=mode, seed=seed, **r)


def timing():
    """中央一次拉力分配的時間：把 n 隻手併成一個大問題（最笨的算法），和每隻手分開算。"""
    j, R, _ = routing(ALL); out = []; g = np.random.default_rng(0)
    for n in (1, 2, 4, 8, 16, 21):
        nj, nl = R.shape; B = np.zeros((nj * n, nl * n))
        for i in range(n): B[i * nj:(i + 1) * nj, i * nl:(i + 1) * nl] = R
        def bench(M, w):
            act = None; ts = []; tau = np.zeros(M.shape[0])
            for _ in range(60):
                tau = .95 * tau + .05 * g.normal(0, .15, len(tau)); t = time.perf_counter(); _, act = allocate(M, tau, w, 3., 80., act); ts.append(time.perf_counter() - t)
            return float(np.median(ts[10:]) * 1e3), float(np.percentile(ts[10:], 95) * 1e3)
        w = 1 / np.abs(R).max(1); a = bench(B, np.tile(w, n)); b = bench(R, w); out.append(dict(lines=nl * n, whole_ms=a[0], whole_p95=a[1], split_ms=b[0] * n, split_p95=b[1] * n)); print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    os.makedirs(f"{HERE}/results", exist_ok=True); w = sys.argv[1]
    save = lambda r: json.dump(r, open(f"{HERE}/results/{w}.json", "w"), ensure_ascii=False, indent=0)
    if w == "time": save(timing()); sys.exit()
    with Pool(4) as p:
        if w == "main": R_ = p.map(one, [(t, m, "2n", "std", s) for m in G for t in "ABC" for s in SEEDS] + [(t, "local", "n1", "std", s) for t in "ABC" for s in SEEDS], chunksize=1)
        if w == "hard": R_ = p.map(one, [(t, m, "2n", c, s) for c in HARD for m, ts in (("local", "ABC"), ("qp", "AB"), ("qp_plus", "AB"), ("own", "AB")) for t in ts for s in SEEDS], chunksize=1)
        if w == "robust": R_ = p.map(one, [(t, m, "2n", c, s) for c in ("std", *HARD) if c != "arm2" for m in G_ROBUST for t in ("ABC" if m[0] == "l" else "AB") for s in range(600, 612)], chunksize=1)
        if w == "robust_scale": R_ = p.map(scale, [(k, n, "local_robust", s) for k, ns in (("hand", (1, 6)), ("trunk", (4, 8, 16, 24))) for n in ns for s in range(600, 612)], chunksize=1)
        if w == "cut": R_ = dict(runs=p.map(cut, [(sc, i, wt, s) for sc, n in (("2n", 48), ("n1", 30)) for wt in (False, True) for s in (502, 503) for i in range(n)], chunksize=1), closure={sc: closure(sc) for sc in ("2n", "n1")})
        if w == "scale": R_ = p.map(scale, [(k, n, m, s) for k, ns in (("hand", (1, 2, 3, 5, 6)), ("trunk", (4, 8, 16, 24))) for n in ns for m in ("local", "qp") for s in SEEDS], chunksize=1)
    save(R_)
    if w in ("main", "hard", "robust"):
        for k in sorted({(r["cond"], r["scheme"], r["mode"], r["task"]) for r in R_}):
            v = [r for r in R_ if (r["cond"], r["scheme"], r["mode"], r["task"]) == k]; f = "slip" if k[3] == "C" else "rms"; print(*k, f"{sum(OK[k[3]](r) for r in v)}/{len(v)}", f"{f} {np.median([r[f] for r in v]):.2f}", "" if k[3] == "C" else f"worst {np.median([r['worst'] for r in v]):.2f}")
