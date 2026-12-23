# -*- coding: utf-8 -*-
"""把走路時一塊真正在工作的肌肉（預設 RR.GAS，一個步態週期）逐肌束激活與總長餵給體積有限元，和線段模型比對，並輸出網站場景。
  python fem_walk.py SITE_DATA_DIR [--mus RR.GAS] [--nc 10] [--nz 24]"""
import argparse, json, os, time
import numpy as np
from spinal import Robot
from fem_muscle import run, line_model
from export import pack

HERE = os.path.dirname(os.path.abspath(__file__))


def record(mus, T0=2.4, T=1 / 2.4, every=2):
    """混合身體 0.35 m/s 走路，取穩定後一個週期。"""
    r = Robot("hybrid"); i = r.b.names.index(mus); nf = r.b.nf; L = []; A = []
    while r.d.time < T0 + T:
        if r.k == 1000:
            r.set_cmd(dict(gait="trot", vx=.35, step_height=.05))
        r.step()
        if r.d.time >= T0 and r.k % every == 0:
            L.append(r.d.ten_length[r.b.ten_f][i * nf:(i + 1) * nf].mean()); A.append(np.clip(r.mu.af.reshape(-1, nf)[i], 0, 1))
    assert r.fell is None
    return np.array(L), np.array(A), r.dt * every, float(r.b.Fmax[i]), float(r.mu.lopt.reshape(-1, nf)[i].mean()), float(np.reshape(r.mu.Lts, (-1, nf))[i].mean())


def surface(nz, nc):
    """外表面四邊形（三角化）與網格線。"""
    n = nc + 1; id = lambda k, i, j: k * n * n + i * n + j; q = []
    for k in range(nz):
        for a in range(nc):
            q += [(id(k, 0, a), id(k + 1, 0, a), id(k + 1, 0, a + 1), id(k, 0, a + 1)), (id(k, nc, a), id(k, nc, a + 1), id(k + 1, nc, a + 1), id(k + 1, nc, a)),
                  (id(k, a, 0), id(k, a + 1, 0), id(k + 1, a + 1, 0), id(k + 1, a, 0)), (id(k, a, nc), id(k + 1, a, nc), id(k + 1, a + 1, nc), id(k, a + 1, nc))]
    for k in (0, nz):
        for a in range(nc):
            for b in range(nc):
                w = (id(k, a, b), id(k, a, b + 1), id(k, a + 1, b + 1), id(k, a + 1, b)); q.append(w if k == 0 else w[::-1])
    q = np.array(q); return np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]], np.unique(np.sort(np.r_[q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]], 1), axis=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--mus", default="RR.GAS"); ap.add_argument("--nc", type=int, default=10); ap.add_argument("--nz", type=int, default=24); a = ap.parse_args()
    L, A, dt, F0, L0, Lts = record(a.mus); pre = 60                         # 先用 60 步把初始狀態平滑帶到週期起點
    s = np.linspace(0, 1, pre)[:, None]; L2 = np.r_[L0 + Lts + (L[0] - L0 - Lts) * s[:, 0], L]; A2 = np.r_[A[0] * s, A]
    t0 = time.time(); F, snap, M = run(L2, A2, dt, F0, L0, Lts, frames=len(L2) // 4, nc=a.nc, nz=a.nz); G = line_model(L2, A2, dt, F0, L0, Lts, A.shape[1], sub=2)
    f, g = F[pre:], G[pre:]
    res = dict(mus=a.mus, F0=F0, L0_mm=L0 * 1e3, Lts_mm=Lts * 1e3, elements=len(M.E), dof=int(M.nd), steps=len(F), dt_ms=dt * 1e3, peak_fem=float(f.max()), peak_line=float(g.max()), mean_fem=float(f.mean()), mean_line=float(g.mean()),
               rms_diff=float(np.sqrt(np.mean((f - g) ** 2))), corr=float(np.corrcoef(f, g)[0, 1]), max_residual_N=float(M.maxres), wall_s=round(time.time() - t0))
    print(json.dumps(res, indent=1)); json.dump(dict(res, t=[round(i * dt, 4) for i in range(len(f))], F_fem=np.round(f, 2).tolist(), F_line=np.round(g, 2).tolist()), open(f"{HERE}/results/fem_walk.json", "w"))
    snap = [x for x in snap if x[0] >= pre * dt - 1e-9]; tri, edges = surface(a.nz, a.nc); use = np.unique(tri); mp = -np.ones(len(M.X), int); mp[use] = np.arange(len(use)); sc = 5e-6
    na = []                                                                 # 節點激活 = 相鄰單元平均
    cnt = np.zeros(len(M.X)); np.add.at(cnt, M.E, 1.0)
    for x in snap:
        v = np.zeros(len(M.X)); np.add.at(v, M.E, np.repeat(x[3][:, None], 8, 1)); na.append((np.clip(v / cnt, 0, 1) * 255)[use])
    b, off = pack(dict(x=np.round(np.array([x[1][use] for x in snap]) / sc).astype(np.int16).reshape(len(snap), -1), a=np.array(na).astype(np.uint8)))
    i = [round(x[0] / dt) for x in snap]
    J = dict(kind="fem", n=len(snap), dt=round(4 * dt, 5), speed=.1, t=[round(x[0] - pre * dt, 4) for x in snap], off=off, nv=len(use), xscale=sc, tri=mp[tri].ravel().tolist(), edges=mp[edges].ravel().tolist(), F_fem=[round(float(F[k]), 2) for k in i], F_line=[round(float(G[k]), 2) for k in i])
    os.makedirs(a.out, exist_ok=True); open(f"{a.out}/fem_muscle.bin", "wb").write(b); json.dump(J, open(f"{a.out}/fem_muscle.json", "w"), separators=(",", ":")); print(len(b) // 1024, "KB")
