# -*- coding: utf-8 -*-
"""
輸出 3D 回放資料：python3 export.py <輸出資料夾>
回放裡的「分層」一律用 gains_robust.json（調參時含 20 ms 延遲）。
geo.json：減面後的骨架外形與 48 條線的走線點；<場景>.json：每秒 50 格的骨架位姿、目標位姿、拉力。
"""
import base64, json, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import mujoco
import fast_simplification
from tasks import *
from evaluate import ctl, HARD
from plant import _r

b64 = lambda a, t: base64.b64encode(np.asarray(a).astype(t).tobytes()).decode()


def geometry(P):
    m = P.m; bodies = [b for b in range(m.nbody) if m.body(b).name.startswith("rh_")]; out = []
    for b in bodies:
        for g in np.where((m.geom_bodyid == b) & (m.geom_group == 2) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH))[0]:
            k = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]].astype(np.float32); f = m.mesh_face[m.mesh_faceadr[k]:][:m.mesh_facenum[k]].astype(np.int32)
            n = 2500 if m.mesh(k).name.startswith(("forearm", "palm")) else 900
            if len(f) > n: v, f = fast_simplification.simplify(v, f, target_count=n)
            R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); v = v @ R.reshape(3, 3).T + m.geom_pos[g]
            out.append(dict(body=bodies.index(b), name=m.mesh(k).name, v=b64(np.round(v * 1e5), "<i2"), f=b64(f, "<u2")))
    return bodies, out


def lines(P, bodies):
    """示意走線：每個關節處離軸的方向與距離等於模型裡的力臂；前臂裡的電機位置只為看得清楚。"""
    m = P.m; res = []; z = np.array([0, 0, 1.]); z = z
    for i in range(P.nl):
        own = P.owner[i]; ch = next(c for c in CHAIN.values() if own in c); pts = []; a = 2 * np.pi * (i % 12) / 12
        pts.append([bodies.index(m.body("rh_forearm").id), .044 * np.cos(a), .044 * np.sin(a), .03 + .035 * (i // 12)]); pts.append([bodies.index(m.body("rh_forearm").id), .01 + .022 * np.cos(a), .022 * np.sin(a), .185])
        full = ("WRJ1",) + ch[:ch.index(own) + 1] if own[:2] != "WR" else (own,)
        for j in full:
            jt = m.joint("rh_" + j); b = int(jt.bodyid[0]); ax = jt.axis; off = P.R0[P.joints.index(j), i] * np.cross(ax, z)
            if j == "WRJ1" and own[:2] != "WR": off = off + P.R0[P.joints.index("WRJ2"), i] * np.array([-1., 0, 0])
            if j in ("FFJ4", "MFJ4", "RFJ4", "LFJ4") and own != j: off = off + np.array([0, -.006 * np.sign(P.R0[P.joints.index(own), i]), 0])
            pts.append([bodies.index(b), *off]);
        pts.append([pts[-1][0], pts[-1][1], pts[-1][2], .012]); res.append(dict(own=own, side=int(np.sign(P.R0[P.joints.index(own), i])), pts=[[p[0]] + [round(float(x), 4) for x in p[1:]] for p in pts]))
    return res


def record(P, C, ref, T, on=None, note=None):
    m = P.m; bodies = [b for b in range(m.nbody) if m.body(b).name.startswith("rh_")]; ob = m.body("obj").id if m.nbody > len(bodies) + 1 else None; gh = mujoco.MjData(m); F, H, O, Q, E = [], [], [], [], []; every = round(.02 / P.dt); n = [0]
    def hook(t):
        if on: on(t)
        if n[0] % every == 0:
            r = ref(t)[0]; gh.qpos[P.qa] = r; mujoco.mj_kinematics(m, gh)
            F.append(np.c_[P.d.xpos[bodies] * 4, P.d.xquat[bodies]]); H.append(np.c_[gh.xpos[bodies] * 4, gh.xquat[bodies]]); Q.append(P.Tin.copy()); E.append(np.degrees(P.q - r))
            if ob: O.append(np.r_[P.d.xpos[ob] * 4, P.d.xquat[ob]])
        n[0] += 1
    run(P, C, ref, T, hook); c = lambda a: b64(np.round(np.clip(np.array(a), -1.9, 1.9) * 17000), "<i2")
    return dict(n=len(F), dt=.02, bodies=len(bodies), pose=c(F), ghost=c(H), obj=c(O) if O else None, ten=b64(np.clip(np.array(Q) * 2.5, 0, 255), "u1"), err=b64(np.clip(np.abs(E) * 10, 0, 255), "u1"))


def main(out):
    os.makedirs(out, exist_ok=True); s = 502; P = hand(seed=s); bodies, geo = geometry(P)
    json.dump(dict(mesh=geo, lines=lines(P, bodies), joints=P.joints, owner=P.owner), open(f"{out}/geo.json", "w"), separators=(",", ":"))
    def save(name, r): json.dump(r, open(f"{out}/{name}.json", "w"), separators=(",", ":")); print(name, os.path.getsize(f"{out}/{name}.json") // 1024, "KB", "平均誤差", np.frombuffer(base64.b64decode(r["err"]), "u1").mean() / 10)
    for cond, tag in (("std", ""), ("delay20", "-d20")):
        for mode in ("local_robust", "own", "qp_plus"):
            P = hand(seed=s, **HARD.get(cond, {})); ref, T, _ = ref_all(P, s); save(f"all-{mode.split("_robust")[0]}{tag}", record(P, ctl(P, mode), ref, T))
    P = hand(seed=s); ref, T, _ = ref_single(P, s); save("single-local", record(P, ctl(P, "local_robust"), ref, T))
    P = hand(seed=s, obj=True); hold = {}
    import tasks
    old = tasks.run
    def fake(P_, C_, ref_, T_, on_): hold["r"] = record(P_, C_, ref_, T_, on_); return None
    tasks.run = fake; score_grasp(P, ctl(P, "local_robust"), s); tasks.run = old; save("grasp-local", hold["r"])
    line = 2                                                                    # 食指 J3 的彎曲線
    for w in (False, True):
        P = hand(seed=s); C = ctl(P, "local_robust"); C.watch = w; ref, T, _ = ref_all(P, s)
        def on(t): P.cut[line] = t >= 1.5
        r = record(P, C, ref, T, on); r["cut"] = dict(line=line, t=1.5); save("cut-" + ("watch" if w else "blind"), r)


if __name__ == "__main__":
    main(sys.argv[1])
