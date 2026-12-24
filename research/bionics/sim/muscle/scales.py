# -*- coding: utf-8 -*-
"""
離散信號要多快才控制得住：同一段彎路 + 一次側推，把某一層的輸出改成「每 1/f 秒才更新一次，中間保持不變」
  speed   本地導航給脊髓的速度與轉向（原本 10 Hz）
  torque  脊髓算出的關節力矩（原本 500 Hz；肌肉和電機都吃這個）
  drive   脊髓給每塊肌肉的驅動（原本 500 Hz；電機照常）
  table   肌肉驅動改放「上幾步的平均波形」：波形連續、按步態相位播放，但不看當下的身體（開環動作塊）
  reflex  跟 drive 一樣慢，但保持的是「驅動 + 目標長度」：中間由本地牽張反射按肌肉長度與速度自己補（λ-hold 的做法）
  python scales.py            # 全部跑完，寫 results/scales.json
  python scales.py reflex     # 只跑 reflex：種子 100、101 選增益，再在種子 0–5 上確認
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from mission import Mission
from depot import Navigator

HERE = os.path.dirname(os.path.abspath(__file__))
COND = [("none", 0)] + [("speed", f) for f in (5, 2, 1, .5, .25)] + [("torque", f) for f in (100, 50, 25, 12.5)] + [("drive", f) for f in (100, 50, 25, 12.5)] + [("table", 0)]


def course(seed):
    g = np.random.default_rng(1000 + seed); s = g.choice([-1, 1]); far = np.array([0., 50.])
    P = np.array([[1.4, 0], [2.4, s * g.uniform(.7, 1.0)], [3.6, s * g.uniform(-.3, .1)]])
    return dict(beacons=P, obs=[], ridge=np.r_[far, 0, .01], slip=np.r_[far, .1, .6], inj=dict(t=1e9), push=dict(t=float(g.uniform(6, 9)), fy=float(g.choice([-1, 1]) * g.uniform(12, 18)), dur=.15))


def hold(fn, every, pick=lambda o: o):
    st = dict(k=0, v=None)
    def f(*a):
        o = fn(*a)
        if st["k"] % every == 0:
            st["v"] = o.copy()
        st["k"] += 1; return st["v"].copy()
    return f


def run(a):
    layer, f, seed, G = (*a, None)[:4]; M = Mission(seed, "hybrid", record=False, T=26., injure=False, world=course(seed)); r = M.r; nav = Navigator(seed); d = r.d; n = max(1, round(500 / f)) if f else 1
    if layer == "torque":                                                 # 兩個通道（肌肉預測、電機當下）各自保持
        w = r.wanted; H = [hold(w, n), hold(w, n)]; r.wanted = lambda tl, ch, dtc: H[ch](tl, ch, dtc)
    elif layer in ("drive", "table", "reflex"):
        md = r.muscle_drive; S = np.zeros((64, r.b.nmus)); N = np.zeros(64); st = dict(k=0, E=None)
        def drive(tau, dtc):
            md(tau, dtc); b = int(r.phase * 64) % 64
            if layer == "reflex":                                         # 每 1/f 秒更新一次 (驅動, 長度, 速度)，中間 E = E0 + 伸長偏差 + 速度偏差
                if st["k"] % n == 0:
                    st["E"] = (r.E.copy(), r.mu.lmm.copy(), r.mu.vm.copy())
                e, l0, v0 = st["E"]; r.E = np.clip(e + G[0] * (r.mu.lmm - l0) + G[1] * (r.mu.vm - v0), 0, 1); st["k"] += 1
            elif layer == "drive":
                if st["k"] % n == 0:
                    st["E"] = r.E.copy()
                r.E = st["E"].copy(); st["k"] += 1
            elif d.time < 4:
                if d.time > 1.5:
                    S[b] += r.E; N[b] += 1
            else:
                r.E = S[b] / max(N[b], 1)
        r.muscle_drive = drive
    k = 0; every = round(10 / f) if layer == "speed" else 1; tilt = 0.
    while M.done is None:
        c = nav.act(M, M.w["beacons"][min(M.ib, 2)], .35)
        if k % every == 0:
            r.set_cmd(c)
        M.run(.1); k += 1; tilt = max(tilt, M.acc["wmax"])
    return dict(layer=layer, f=f, seed=seed, done=M.done, t=round(d.time, 1), reached=M.ib, tilt=round(float(np.degrees(tilt)), 1))


if __name__ == "__main__":
    if sys.argv[1:] == ["reflex"]:
        with Pool(4) as p:
            G = [(a, b) for a in (0, 1, 3) for b in (0, .5, 1.5)]; T = p.map(run, [("reflex", 25, s, g) for g in G for s in (100, 101)], chunksize=1)
            sc = [sum(x["t"] if x["done"] == "fell" else 30 for x in T[2 * i:2 * i + 2]) for i in range(len(G))]; g = G[int(np.argmax(sc))]; print(dict(zip(G, sc)), "選", g, flush=True)
            out = p.map(run, [("reflex", f, s, g) for f in (50, 25, 12.5) for s in range(6)], chunksize=1)
        print(*out, sep="\n"); json.dump(dict(gain=g, tried={str(a): b for a, b in zip(G, sc)}, runs=out), open(f"{HERE}/results/scales_reflex.json", "w"), indent=0); sys.exit()
    out = []; S = range(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
    with Pool(4) as p:
        for x in p.imap_unordered(run, [(l, f, s) for s in S for l, f in COND]):
            out.append(x); print(x, flush=True)
    json.dump(sorted(out, key=lambda x: (x["layer"], -x["f"], x["seed"])), open(f"{HERE}/results/scales.json", "w"), indent=0)
