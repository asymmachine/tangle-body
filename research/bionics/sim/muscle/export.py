# -*- coding: utf-8 -*-
"""把 Mission 的記錄轉成網站回放（<name>.json + <name>.bin）。
  python export.py RUN_DIR SITE_DATA_DIR NAME"""
import json, os, sys
import numpy as np
from model import Body, LEGS, ROUTE, MUSCLES, SIGN, HIP_X, HIP_Y, HIP_Z, MOTOR, R_KNEE, _spread
from neuromuscular import NMU

EN = {"髖屈": "hip flexion", "髖伸": "hip extension", "髖外展": "hip abduction", "髖內收": "hip adduction", "髖屈+膝伸": "hip flexion + knee extension", "髖伸+膝屈": "hip extension + knee flexion",
      "膝伸": "knee extension", "膝屈": "knee flexion", "膝屈+踝伸": "knee flexion + ankle extension", "踝伸": "ankle extension", "踝屈": "ankle flexion"}
FWD = dict(ILP=.010, GLU=-.012, GMD=0, ADD=0, RF=.016, VAS=.010, BF=-.014, BFS=-.010, GAS=-.012, SOL=-.007, TA=.009)
START = dict(ILP=.5, GLU=.4, GMD=.5, ADD=.5, RF=.35, VAS=.12, BF=.4, BFS=.5, GAS=.1, SOL=.05, TA=.1)
SIDE = dict(GMD=1, ADD=-1)


def pack(parts):
    """parts: {name: array[frame, ...]} → (bytes, {name: [起點, 每幀位元組]})"""
    b = b""; off = {}
    for n, a in parts.items():
        a = np.ascontiguousarray(a); off[n] = [len(b), a[0].nbytes]; b += a.tobytes(); b += b"\0" * (-len(b) % 8)
    return b, off


def body_meta(kind):
    B = Body(kind); m = B.m; bid = {m.body(i).name: i - 1 for i in range(1, m.nbody)}; part = lambda L, p: 0 if p == "torso" else bid[f"{L}_{p}"]
    mus = []; fas = []; Lm = B.d.ten_length[B.ten_f].reshape(-1, B.nf).mean(1) if B.nfas else []
    for l, L in enumerate(LEGS):
        for x in B.mus:
            F, lo, act = MUSCLES[x]; i = len(mus)
            mus.append(dict(name=f"{L}.{x}", act=act, act_en=EN[act], r0=round(float(np.sqrt(F / 3e5 / np.pi)) * .62, 5), L0=round(float(Lm[i]), 4), belly=round(min(.95, 1.25 * lo / float(Lm[i])), 3), start=START[x], fwd=FWD[x], out=SIDE.get(x, 0) * 1.0, Fmax=F))
            for k in range(B.nf):
                u, v = _spread(k, B.nf); p = []
                for j, r in enumerate(ROUTE[x]):
                    p.append(0 if r == "wrap" else [part(L, r[0])] + [round(float(c), 5) for c in m.site(f"{L}_{x}_{k}_{j}").pos])
                fas.append(dict(m=i, leg=l, pb=part(L, ROUTE[x][0][0]), u=round(u, 3), v=round(v, 3), side=SIGN[L][1], p=p))
    return dict(kind=kind, bodies=[m.body(i).name for i in range(1, m.nbody)], r_knee=R_KNEE, motors=B.mot, nmu=NMU, mus=mus, fas=fas,
                geom_leg=[[SIGN[L][0] * HIP_X, SIGN[L][1] * HIP_Y, HIP_Z] for L in LEGS], mass=round(B.mass, 2))


def export(rec, meta, out, name, events=True, decisions=(), world=None, trace=(), done=None):
    M = body_meta(meta); n = len(rec["t"]); sc = 0.0005; nm = len(M["mus"])
    pose = np.concatenate([np.round(rec["xpos"] / sc), np.round(rec["xquat"] * 32767)], 2).astype(np.int16)
    pose = np.ascontiguousarray(pose)
    # 位置與四元數共用 int16；viewer 以 pscale 還原位置，四元數正規化即可
    parts = dict(pose=pose.reshape(n, -1), tm=np.round(np.clip(rec["tm"] / MOTOR["tau_max"], -1, 1) * 127).astype(np.int8).reshape(n, -1) if len(M["motors"]) else np.zeros((n, 1), np.int8))
    if nm:
        F = np.array([m["Fmax"] for m in M["mus"]])
        parts |= dict(af=rec["af"], F=np.clip(rec["F"] / F * 255, 0, 255).astype(np.uint8), E=np.clip(rec["E"] * 255, 0, 255).astype(np.uint8), am=np.clip(rec["am"] * 255, 0, 255).astype(np.uint8), spk=rec["spk"])
    b, off = pack(parts); w = world or {}
    M |= dict(n=n, dt=round(float(np.mean(np.diff(rec["t"]))), 4), t=[round(float(x), 3) for x in rec["t"]], pscale=sc, off=off, decisions=list(decisions),
              sel0=[m["name"] for m in M["mus"]].index(f"{w['inj']['leg']}.{w['inj']['mus']}") if w and nm else 0, beacons=w.get("beacons", []), obs=w.get("obs", []), ridge=w.get("ridge"), slip=w.get("slip"), reach=[t for t, a in trace if a.startswith("beacon")],
              inj=dict(name=f"{w['inj']['leg']}.{w['inj']['mus']}", **w["inj"]) if w and events and nm else None, push=w.get("push") if events else None)
    if "signs" in w:                                                      # 第二輪：六個站
        M["depot"] = dict(color=w["color"], lamps=w["lamps"], signs=w["signs"], dock=w["dock"], radio_t=w["radio_t"], at=[[round(t, 2), a[3:]] for t, a in trace if a.startswith("at ")], end=done)
    os.makedirs(out, exist_ok=True)
    open(f"{out}/{name}.bin", "wb").write(b); json.dump(M, open(f"{out}/{name}.json", "w"), ensure_ascii=False, separators=(",", ":"))
    print(name, n, "frames", len(b) // 1024, "KB")


if __name__ == "__main__":
    run, out, name = sys.argv[1:4]; R = json.load(open(f"{run}/run.json"))
    for x in R["decisions"]:
        x["blind"] = "t_seen" not in x and x.get("latency_s", 9) < 1.0                           # 不到 1 秒 = 和上一條在同一輪裡一起發出，沒看過這次觀測
    export(dict(np.load(f"{run}/rec.npz")), R["kind"], out, name, decisions=R["decisions"], world=R["world"], trace=R["trace"], done=R["done"])
