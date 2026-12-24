# -*- coding: utf-8 -*-
"""
把一次實跑重放一遍，這回把每一層的信號都錄下來（重放是確定的，結局和原本相同）
  python layers.py [live_hybrid] [輸出資料夾]     # 預設寫到 site/signals/data（不進 git），那個資料夾就是檢視器；同時印出每層的速率與頻寬
時間軸一致：200 Hz 錄波形，50 Hz 錄每條肌束與走線。
"""
import json, os, sys
import numpy as np
from depot import Depot
from model import LEGS, JNT

HERE = os.path.dirname(os.path.abspath(__file__)); KP = 7; USHOW = np.arange(2, 120, 4)      # 每塊肌肉畫 30 個運動單位


def path_points(b, d, i):
    """第 i 條肌腱走線的點，補成 KP 個。"""
    a, n = d.ten_wrapadr[i], d.ten_wrapnum[i]; p = d.wrap_xpos.reshape(-1, 3)[a:a + n]
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]]
    return p[np.minimum(np.arange(KP), len(p) - 1)], len(p)


def replay(name):
    h = f"{HERE}/runs/{name}"; R = json.load(open(f"{h}/run.json")); M = Depot(int(open(f"{h}/seed").read()), R["kind"], record=False)
    r = M.r; b = r.b; d = r.d; A = {k: [] for k in "t E am F lm ts R tau_m tm q qd td cs ph con v".split()}; B = {k: [] for k in ("t", "Ff", "path", "bone")}; S = []; nav = []; acc = np.zeros((b.nmus, 120), bool); nk = 0; mid = b.ten_f.reshape(-1, b.nf)[:, 0]; K = 0
    st, sc = r.step, r.set_cmd

    def step(*a, **k):
        nonlocal acc, nk, K
        o = st(*a, **k); mu = r.mu; acc |= mu.spk > 0; nk += int(mu.spk.sum())
        if r.k % 10 == 0:                                                 # 200 Hz
            lf = (mu.lm * mu.lopt); ts = d.ten_length[b.ten_f] - lf - mu.Lts; m = lambda x: x.reshape(-1, b.nf).mean(1)
            A["t"].append(d.time); A["E"].append(r.E.copy()); A["am"].append(mu.am.copy()); A["F"].append(mu.Fm.copy()); A["lm"].append(m(lf - mu.lopt) * 1e3); A["ts"].append(m(ts) * 1e3)
            Rm = r.Rm.reshape(-1, 4); A["R"].append(Rm * 1e3); A["tau_m"].append(mu.Fm[:, None] * Rm); A["tm"].append(r.tm_out.ravel().copy())
            A["q"].append(d.qpos[b.qadr].ravel().copy()); A["qd"].append(d.qvel[b.vadr].ravel().copy()); A["td"].append(r.tau_des.ravel().copy())
            A["cs"].append([r.cs["vx"], r.cs["vy"], r.cs["yaw_rate"]]); A["ph"].append(r.phase); A["con"].append(r.contact.copy()); A["v"].append(np.hypot(*d.qvel[:2]))
            S.append(np.packbits(acc[:, USHOW], axis=1)); acc[:] = False
        if r.k % 40 == 0:                                                 # 50 Hz：軀幹座標系的側視圖（x 向前，z 向上），髖為原點
            T = d.xmat[b.torso].reshape(3, 3); B["t"].append(d.time); B["Ff"].append(mu.F.copy()); P = []; bones = []
            for l, L in enumerate(LEGS):
                o0 = d.xanchor[b.m.joint(f"{L}_hip").id]
                for i in range(l * r.nm, (l + 1) * r.nm):
                    p, n = path_points(b, d, mid[i]); K = max(K, n); P.append(((p - o0) @ T)[:, [0, 2]])
                bones.append((np.array([d.xanchor[b.m.joint(f"{L}_{j}").id] for j in ("hip", "knee", "ankle")] + [d.site_xpos[b.sole[l]]]) - o0) @ T[:, [0, 2]])
            B["path"].append(P); B["bone"].append(bones)
        return o

    def set_cmd(c):
        if "vx" in c:
            nav.append([round(d.time, 3), *(round(float(c[k]), 4) for k in ("vx", "vy", "yaw_rate"))])
        sc(c)
    r.step, r.set_cmd = step, set_cmd
    for x in R["decisions"]:
        c = dict(x["cmd"]); w = c.pop("wait", 0); M.advance(x["latency_s"])
        if M.done is None and c:
            M.command(c)
        M.advance(max(w, .1))
    assert K <= KP, K
    print("重放", M.done, round(d.time, 2), "原本", R["done"], round(R["t_end"], 2))
    return M, R, {k: np.array(v, float) for k, v in A.items()}, {k: np.array(v, float) for k, v in B.items()}, np.array(S), nav, nk


def f95(x, fs):
    """95% 的變動能量落在幾 Hz 以下（逐通道，取中位數）。"""
    x = x - x.mean(0); p = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2)[1:]; f = np.fft.rfftfreq(len(x), 1 / fs)[1:]; ok = p.sum(0) > 1e-12
    return float(np.median(f[np.argmax(np.cumsum(p[:, ok], 0) >= .95 * p[:, ok].sum(0), axis=0)]))


def main(name="live_hybrid", out=None):
    out = out or os.path.normpath(f"{HERE}/../../site/signals/data"); os.makedirs(out, exist_ok=True)
    M, R, A, B, S, nav, nk = replay(name); b = M.r.b; T = A["t"][-1] - A["t"][0]; walk = A["t"] > 4
    n = np.array(nav); nz = lambda x: x[:, np.abs(x).max(0) > 1e-6]
    layers = dict(seconds=round(T, 1), llm=dict(n=len(R["decisions"]), chars=sum(len(json.dumps({k: v for k, v in x["cmd"].items() if k != "wait"})) for x in R["decisions"])), nav=dict(n=len(nav), f95=f95(n[40:, 1:], 10)),
                  spinal=dict(hz=500, ch=b.nmus + 8, f95=f95(A["E"][walk], 200)), spikes=dict(per_s=round(nk / T), units=b.nmus * 120), force=dict(f95=f95(A["F"][walk], 200), fascicles=b.nmus * b.nf), motor=dict(f95=f95(A["tm"][walk], 200)), joint=dict(f95=f95(A["q"][walk], 200)), body=dict(f95=f95(A["v"][walk][:, None], 200)))
    print(json.dumps(layers, ensure_ascii=False))
    parts = []; meta = {}; pos = 0

    def put(k, x, hz, unit):
        nonlocal pos
        x = x.reshape(len(x), -1); s = max(np.abs(x).max() / 32000, 1e-9); y = np.round(x / s).astype("<i2"); parts.append(y.tobytes()); meta[k] = dict(off=pos, n=len(y), ch=y.shape[1], s=float(s), hz=hz, unit=unit); pos += y.nbytes
    keep = [i * 4 + j for i in range(b.nmus) for j in (1, 2, 3)]             # 肌肉只跨髖、膝、踝
    put("E", A["E"], 200, "1"); put("F", A["F"], 200, "N"); put("lm", A["lm"], 200, "mm"); put("ts", A["ts"], 200, "mm")
    put("R", A["R"].reshape(len(walk), -1)[::4, keep], 50, "mm"); put("tm", A["tm"], 200, "N·m"); put("q", np.degrees(A["q"]), 200, "deg"); put("v", A["v"], 200, "m/s"); put("con", A["con"], 200, "")
    put("cs", A["cs"], 200, ""); put("path", B["path"] * 1e3, 50, "mm"); put("bone", B["bone"] * 1e3, 50, "mm")
    s = B["Ff"].max() / 65000 * 256; y = np.clip(np.round(B["Ff"] / s), 0, 255).astype(np.uint8); parts.append(y.tobytes()); meta["Ff"] = dict(off=pos, n=len(y), ch=y.shape[1], s=float(s), hz=50, unit="N", u8=1); pos += y.nbytes
    open(f"{out}/signals.bin", "wb").write(b"".join(parts)); open(f"{out}/spikes.bin", "wb").write(S.tobytes())
    J = dict(t0=float(A["t"][0]), t1=float(A["t"][-1]), t0b=float(B["t"][0]), arrays=meta, spikes=dict(n=len(S), units=len(USHOW), bytes=S.shape[2], hz=200), names=b.names, mus=b.mus, mot=b.mot, legs=LEGS, jnt=JNT, nf=b.nf, Fmax=[round(float(x), 1) for x in b.Fmax], tmax=float(M.r.tlim.max()), kp=KP, nav=nav,
             decisions=[dict(t=x["t"], seen=x["t_seen"], think=x["latency_s"], cmd=x["cmd"], note=x["note"], obs=x["obs"]) for x in R["decisions"]], trace=[[round(t, 1), s] for t, s in M.tr], layers=layers)
    json.dump(J, open(f"{out}/signals.json", "w"), ensure_ascii=False)
    print({f: os.path.getsize(f"{out}/{f}") for f in os.listdir(out)})


if __name__ == "__main__":
    main(*sys.argv[1:])
