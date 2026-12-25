# -*- coding: utf-8 -*-
"""輸出 3D 回放資料：python3 export.py <輸出資料夾> [場景…]。種子固定 700（正式測試的第一種亂法），不挑好看的。"""
import base64, json, os, sys
from body import *
from control import *
from tasks import *
from learn import *
from evaluate import G, EXPLORE
from evaluate import grown
from regrow import _runs
import control
import fast_simplification

b64 = lambda a, t: base64.b64encode(np.asarray(a).astype(t).tobytes()).decode(); SEED = 700


def geometry():
    m = human()[0]; out = []
    for g in np.where(m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)[0]:
        k = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]].astype(np.float32); f = m.mesh_face[m.mesh_faceadr[k]:][:m.mesh_facenum[k]].astype(np.int32); n = int(np.clip(len(f) * .14, 120, 1500))
        if len(f) > n: v, f = fast_simplification.simplify(v, f, target_count=n)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); v = v @ R.reshape(3, 3).T + m.geom_pos[g]; s = 32000 / np.abs(v).max(); out.append(dict(body=int(m.geom_bodyid[g]), s=float(1 / s), v=b64(np.round(v * s), "<i2"), f=b64(f, "<u2")))
    return out


def routes(P):
    m = P.m; h, _, _, paths = human(); out = []
    for n in range(P.nl):
        if P.kind == "full": pts = [m.site(f"p{n}_{int(h.site_bodyid[o])}").id for o in _runs(paths[n], h)]
        else: pts = paths[n]
        out.append([[int(m.site_bodyid[i]), *[round(float(x), 4) for x in m.site_pos[i]]] for i in pts])
    return out


def limbs(P):
    """每條線主要管哪一肢：給下方的柱狀圖分組。"""
    J = np.abs(P.J0 @ P.sk.G0); J = np.asarray(J.todense() if hasattr(J, "todense") else J); n = P.sk.names; leg = np.array([x.startswith(("hip", "knee", "ankle", "subtalar", "mtp")) for x in n]); left = np.array([x.endswith("_l") for x in n]); tr = np.arange(len(n)) < 3; k = np.where(tr, 0, np.where(leg, 3, 1) + left); return [int(np.argmax([J[i, k == g].max() * (.3 if g == 0 else 1) for g in range(5)])) for i in range(P.nl)]


class Tape:
    def __init__(s, P, dt):
        s.P, s.dt, s.n, s.i = P, dt, round(dt / P.dt), 0; s.gh = mujoco.MjData(P.m); s.F, s.H, s.T, s.E = [], [], [], []; s.goal = None; step = P.step; cs = control.Controller.step

        def cstep(c, ref): s.goal = ref[0]; cs(c, ref)

        def pstep():
            if s.i % s.n == 0: s.snap()
            s.i += 1; step()
        P.step = pstep; control.Controller.step = cstep; s.undo = lambda: setattr(control.Controller, "step", cs)

    def snap(s):
        d = s.P.d; pose = lambda x: np.c_[x.xpos * 4, x.xquat]; s.F.append(pose(d)); s.T.append(s.P.Tin / s.P.F); q = s.P.q if s.goal is None else s.goal; s.gh.qpos[:] = s.P.sk.full(q)[0]; mujoco.mj_kinematics(s.P.m, s.gh); s.H.append(pose(s.gh)); s.E.append(np.degrees(np.abs(s.P.q - q))[~s.P.sk.hand] if s.goal is not None else np.full((~s.P.sk.hand).sum(), 25.5))

    def data(s, **kw):
        s.undo(); c = lambda a: b64(np.round(np.clip(np.array(a), -1.9, 1.9) * 17000), "<i2"); return dict(n=len(s.F), dt=s.dt, bodies=s.P.m.nbody, pose=c(s.F), ghost=c(s.H), ten=b64(np.clip(np.array(s.T) * 255, 0, 255), "u1"), err=b64(np.clip(np.array(s.E) * 10, 0, 255), "u1"), lines=routes(s.P), F=s.P.F.round().astype(int).tolist(), limb=limbs(s.P), **kw)


def scene(name, out):
    kind = dict(human="human", half="half", full="full", regrow="full", learn="half", relearn="full")[name]; gen = grown(SEED)[0] if name in ("regrow", "relearn") else None; P = Plant(kind, SEED, gen=gen); kw = dict(moved=np.where(gen > 0)[0].tolist()) if gen is not None else {}
    if name in ("learn", "relearn"):
        tape = Tape(P, .1); L = LearnedMap(P); explore(P, L, EXPLORE, SEED, gains=G); json.dump(tape.data(**kw), open(f"{out}/{name}.json", "w"), separators=(",", ":")); P = Plant(kind, SEED, gen=gen); m, name = L, name + "ed"
    else: m = TrueMap(P)
    tape = Tape(P, 1 / 30); r = score(P, Controller(P, m, G), SEED); json.dump(tape.data(**kw), open(f"{out}/{name}.json", "w"), separators=(",", ":")); print(name, round(r["rms"], 2), round(r["worst"], 1), os.path.getsize(f"{out}/{name}.json") // 1024, "KB", flush=True)


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); json.dump(dict(mesh=geometry()), open(f"{out}/geo.json", "w"), separators=(",", ":")); print("geo", os.path.getsize(f"{out}/geo.json") // 1024, "KB")
    for n in sys.argv[2:] or ["human", "half", "full", "regrow", "learn"]: scene(n, out)
