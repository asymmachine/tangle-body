# -*- coding: utf-8 -*-
"""
第 14.6 節：把纏繞體的「肌肉線條」換成有物理結構的纖維
=====================================================
舊模型（tangle_sim2）：一條肌肉 = 兩個節點之間一根無質量、無粗細的直線彈簧，線條彼此穿透。
新模型：一條肌肉 = K 節串成的珠鏈纖維。
  質量      每條纖維自己的質量（預設 0.5 g），平均分給 K−1 顆內部珠子 → 會受重力下垂
  軸向      每節一根彈簧（剛度 K·k_m，串聯後與舊模型同剛度），主動收縮時每節都受同樣張力 F·a
  彎曲      相鄰兩節之間的彎曲剛度（離散拉普拉斯），纖維像有粗細的繩，不是理想折線
  粗細      每顆珠子半徑 r（預設 1.2 mm）；
  碰撞      不同纖維的珠子之間、珠子與骨架節點之間有軟接觸排斥 → 纖維會互相擠壓、繞過、卡住
           （同一纖維上相鄰 2 節以內不算碰撞）。每 1 ms 用暴力 top-k 建一次鄰近表。
  初始形狀  內部珠子沿直線分布再加隨機側向偏移（≤ 15% 長度），模擬「纏繞」而非拉直的線。
介面與 tangle_sim2 相容：body["mi"]/["mj"] 仍是每條肌肉的兩端節點；tangle_loop 用
muscle_len() 取路徑長度。節點陣列 = 原骨架節點 + 所有內部珠子。
"""
from __future__ import annotations
import numpy as np
import jax, jax.numpy as jnp
from tangle_sim2 import build_body, MASS, K_PASSIVE, K_MUSCLE, F_MAX, DAMP, G

FIBER_MASS = 5e-4      # kg / 條纖維
R_BEAD = 1.2e-3        # m
K_BEND = 0.02          # N/m（拉普拉斯形式的彎曲剛度）
K_CONTACT = 300.0      # N/m
N_NBR = 12             # 每顆珠子的鄰近表容量


def build_fiber_body(n_muscles, K=6, seed=0, wiggle=0.15):
    b = build_body(n_muscles, seed)
    rng = np.random.default_rng(seed + 101)
    pos = np.asarray(b["pos0"]); mi = np.asarray(b["mi"]); mj = np.asarray(b["mj"]); m = len(mi)
    n0 = len(pos)
    beads, seg_i, seg_j, seg_m, fib_nodes = [], [], [], [], []
    nxt = n0
    for k in range(m):
        a, c = pos[mi[k]], pos[mj[k]]
        L = np.linalg.norm(c - a) + 1e-9
        u = (c - a) / L
        perp = rng.normal(size=3); perp -= perp.dot(u) * u; perp /= np.linalg.norm(perp) + 1e-9
        perp2 = np.cross(u, perp)
        amp = wiggle * L * rng.uniform(0.3, 1.0)
        ph = rng.uniform(0, 2 * np.pi)
        chain = [int(mi[k])]
        for s in range(1, K):
            t = s / K
            off = amp * np.sin(np.pi * t) * (np.cos(ph) * perp + np.sin(ph) * perp2 * np.sin(2 * np.pi * t))
            beads.append(a + t * (c - a) + off); chain.append(nxt); nxt += 1
        chain.append(int(mj[k]))
        fib_nodes.append(chain)
        for s in range(K):
            seg_i.append(chain[s]); seg_j.append(chain[s + 1]); seg_m.append(k)
    allpos = np.concatenate([pos, np.asarray(beads, np.float32)]) if beads else pos
    N = len(allpos)
    seg_i = np.asarray(seg_i); seg_j = np.asarray(seg_j); seg_m = np.asarray(seg_m)
    sl0 = np.linalg.norm(allpos[seg_j] - allpos[seg_i], axis=1).astype(np.float32)
    mass = np.full(N, MASS, np.float32); mass[n0:] = FIBER_MASS / max(1, K - 1)
    fiber_id = -np.ones(N, np.int32); pos_in = np.zeros(N, np.int32)
    for k, ch in enumerate(fib_nodes):
        for s, nd in enumerate(ch[1:-1], 1):
            fiber_id[nd] = k; pos_in[nd] = s
    # 彎曲三元組（每條纖維的內部點：前、中、後）
    tri = np.asarray([(ch[s - 1], ch[s], ch[s + 1]) for ch in fib_nodes for s in range(1, K)], np.int32).reshape(-1, 3)
    anchored = np.concatenate([np.asarray(b["anchored"]), np.zeros(N - n0, bool)])
    end = np.concatenate([np.asarray(b["end"]), np.zeros(N - n0, bool)])
    body = dict(b)
    body.update(pos0=jnp.asarray(allpos), anchored=jnp.asarray(anchored), end=jnp.asarray(end),
                seg_i=jnp.asarray(seg_i), seg_j=jnp.asarray(seg_j), seg_m=jnp.asarray(seg_m), sl0=jnp.asarray(sl0),
                ml0=jnp.asarray(jax.ops.segment_sum(jnp.asarray(sl0), jnp.asarray(seg_m), m)),
                mass=jnp.asarray(mass), fiber_id=jnp.asarray(fiber_id), pos_in=jnp.asarray(pos_in),
                tri=jnp.asarray(tri), n_skel=n0, K=K, fiber=True)
    return body


def muscle_len(x, body):
    """每條肌肉的長度：纖維路徑長（舊模型：兩端直線距離）。"""
    if body.get("fiber"):
        l = jnp.linalg.norm(x[body["seg_j"]] - x[body["seg_i"]], axis=-1)
        return jax.ops.segment_sum(l, body["seg_m"], body["mi"].shape[0])
    return jnp.linalg.norm(x[body["mj"]] - x[body["mi"]], axis=-1)


def neighbors(x, body):
    """每顆珠子（含骨架節點）最近的 N_NBR 個「可碰撞」對象。排除自己與同纖維相距 ≤ 2 節。"""
    N = x.shape[0]
    d2 = jnp.sum((x[:, None, :] - x[None, :, :]) ** 2, -1)
    f = body["fiber_id"]; p = body["pos_in"]
    same = (f[:, None] == f[None, :]) & (f[:, None] >= 0) & (jnp.abs(p[:, None] - p[None, :]) <= 2)
    d2 = jnp.where(same | jnp.eye(N, dtype=bool), jnp.inf, d2)
    # 骨架節點之間由被動彈簧網管，不再做接觸
    skel = jnp.arange(N) < body["n_skel"]
    d2 = jnp.where(skel[:, None] & skel[None, :], jnp.inf, d2)
    _, idx = jax.lax.top_k(-d2, N_NBR)
    return idx


def phys_step_fiber(state, act, alive, body, dt, nbr):
    x, v = state
    N = x.shape[0]
    mass = body["mass"]
    # 骨架被動網
    d = x[body["pj"]] - x[body["pi"]]; l = jnp.linalg.norm(d, axis=-1) + 1e-9; u = d / l[:, None]
    fp = (K_PASSIVE * (l - body["pl0"]))[:, None] * u
    # 纖維各節：被動軸向 + 主動張力（同一纖維每節張力相同）
    K = body["K"]
    si, sj, sm = body["seg_i"], body["seg_j"], body["seg_m"]
    d = x[sj] - x[si]; l = jnp.linalg.norm(d, axis=-1) + 1e-9; u = d / l[:, None]
    a = (act * alive)[sm]; al = alive[sm]
    fs = ((K * K_MUSCLE * (l - body["sl0"])) + F_MAX * a)[:, None] * u * al[:, None]
    f = (jax.ops.segment_sum(fp, body["pi"], N) - jax.ops.segment_sum(fp, body["pj"], N)
         + jax.ops.segment_sum(fs, si, N) - jax.ops.segment_sum(fs, sj, N))
    # 彎曲：拉普拉斯平滑力（剪斷的纖維仍保有彎曲剛度，只是不再傳張力）
    t0, t1, t2 = body["tri"][:, 0], body["tri"][:, 1], body["tri"][:, 2]
    lap = x[t0] + x[t2] - 2 * x[t1]
    fb = K_BEND * K * lap
    f = f + jax.ops.segment_sum(fb, t1, N) - 0.5 * jax.ops.segment_sum(fb, t0, N) - 0.5 * jax.ops.segment_sum(fb, t2, N)
    # 接觸：軟球排斥
    dx = x[:, None, :] - x[nbr]                      # (N, k, 3)
    dist = jnp.linalg.norm(dx, axis=-1) + 1e-9
    pen = jnp.maximum(0.0, 2 * R_BEAD - dist)
    fc = (K_CONTACT * pen / dist)[..., None] * dx
    f = f + fc.sum(1)                                 # 對稱的另一半由對方的鄰近表給（近似）
    f = f + mass[:, None] * G - DAMP * (mass / MASS)[:, None] * v
    v = v + dt * f / mass[:, None]
    v = jnp.where(body["anchored"][:, None], 0.0, v)
    x = x + dt * v
    return (x, v)
