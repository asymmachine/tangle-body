# -*- coding: utf-8 -*-
"""
任務的對照組
============
  python replay.py log RUN_DIR SEED    # 同一個場地重放大模型的指令：原樣、只留第一條、去掉肌肉追加驅動、整串平移（平移不是延遲測試：指令彼此的間隔沒變）
  python replay.py script [KIND..]  # 手寫導航（直接讀場地真值），不同種子；電機身體另掃決策延遲（它不會因為步態先倒，才量得到延遲）
手寫導航知道所有立柱的準確位置，大模型只有 11 條測距線，所以它不是公平的對手，只是難度標尺。
"""
import json, math, os, sys
import numpy as np
from multiprocessing import Pool
from mission import Mission

HERE = os.path.dirname(os.path.abspath(__file__)); SEEDS = [101, 102, 103, 104, 105, 106, 2376230914]                 # 最後一個就是大模型那次的場地


def summary(M, **k):
    d = M.r.d
    return dict(**k, done=M.done, beacons=M.ib, t=round(float(d.time), 2), roll_pitch_max=round(math.degrees(M.pk), 1), energy={a: round(float(b), 1) for a, b in M.r.energy().items()})


def replay(a):
    """逐週期重放。delay：第 i 條指令晚 delay 秒才送到（之前維持上一條，最初是站立）。"""
    seed, dec, tag, delay, kind = a
    M = Mission(seed, kind, record=False); M.pk = 0.0; q = [(x["t"] + delay, x["cmd"]) for x in dec]; h = 0.1 if delay % .5 else 0.5
    while M.done is None:
        while q and q[0][0] <= M.r.d.time + 1e-3:
            M.r.set_cmd(q.pop(0)[1])
        M.run(h); M.pk = max(M.pk, M.acc["wmax"])
        if not q and M.r.d.time > dec[-1]["t"] + delay + 6 and tag != "first command only":
            M.done = "missed"                                             # 指令放完 6 秒還沒到：走偏了
    return summary(M, tag=tag, delay=delay, kind=kind)


def steer(M):
    """直線走向信標；最近一根擋路的立柱（表面離直線不到 0.38 m）改成瞄準它表面旁 0.45 m 的點。"""
    d = M.r.d; _, Rz, *_ = M.r.base(); p = d.qpos[:2]; g = M.w["beacons"][M.ib] - p; L = np.hypot(*g); u = g / L; n = np.array([-u[1], u[0]]); best = 9.0
    for o in M.w["obs"]:
        v = o[:2] - p; s, c = v @ u, v @ n
        if -.1 < s < min(L, best) and abs(c) - o[2] < .38:
            best = s; g = v - n * (np.sign(c) or 1) * (o[2] + .45)
    e = Rz.T @ np.r_[g, 0]; b = math.atan2(e[1], e[0])
    return dict(gait="trot", vx=.35 * max(.1, math.cos(1.3 * b)), yaw_rate=float(np.clip(1.2 * b, -.6, .6)), step_height=.05)


def script(a):
    """每 0.5 秒看一次、決定一次；決定在 delay 秒後才生效（世界不暫停）。"""
    seed, kind, delay = a[:3]; M = Mission(seed, kind, record=len(a) > 3); M.pk = 0.0; q = []; nx = M.r.d.time
    while M.done is None:
        t = M.r.d.time
        if t >= nx - 1e-6:
            q.append((t + delay, steer(M))); nx += .5
        while q and q[0][0] <= t + 1e-6:
            M.r.set_cmd(q.pop(0)[1])
        M.run(.25); M.pk = max(M.pk, M.acc["wmax"])
    if len(a) > 3:
        M.save(a[3])
    return summary(M, seed=seed, kind=kind, delay=delay, inj=M.w["inj"] if M.injured else None)


if __name__ == "__main__":
    os.makedirs(f"{HERE}/results", exist_ok=True); mode = sys.argv[1]
    if mode == "record":                                                  # python replay.py record KIND SEED OUT：存成可回放的場景
        print(script((int(sys.argv[3]), sys.argv[2], 0., sys.argv[4]))); sys.exit()
    if mode == "log":
        run = sys.argv[2]; R = json.load(open(f"{run}/run.json")); D = R["decisions"]; seed = int(sys.argv[3]); k = R["kind"]
        nod = [dict(x, cmd={a: b for a, b in x["cmd"].items() if a != "drive"} | {"drive": {}}) for x in D]
        J = [(seed, D, "as recorded", 0.0, k), (seed, D[:1], "first command only", 0.0, k), (seed, nod, "no per-muscle drive", 0.0, k)] + [(seed, D, "shifted", x, k) for x in (.5, 1., 2., 4.)]
        fn, name = replay, "replay"
    else:
        kinds = sys.argv[2:] or ["hybrid"]; J = [(s, k, x) for k in kinds for x in ((0., 1., 2., 4.) if k == "motor" else (0.,)) for s in SEEDS]; fn, name = script, "script_" + "_".join(kinds)
    out = []
    with Pool(4) as p:
        for x in p.imap_unordered(fn, J):
            out.append(x); print(x, flush=True)
    json.dump(out, open(f"{HERE}/results/{name}.json", "w"), ensure_ascii=False, indent=1)
