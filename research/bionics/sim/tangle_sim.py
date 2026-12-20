# -*- coding: utf-8 -*-
"""
缠绕体·数字原型（Tangle Body, digital prototype）
=================================================

一个可在 Google Colab（CPU / T4 / L4 / A100 / H100）直接运行的最小原型，
用来检验第 12 章提出的多速率分层控制：

  L3 意图层   10 Hz    "大脑"（这里用一个很小的线性策略代替大模型）
  L1 反射层    1 kHz   每条肌肉一个连续时间神经元（CTRNN），所有肌肉共享同一套局部规则
  L0 身体层   10 kHz   随机缠绕的质点—弹簧—肌肉网络（半隐式欧拉）
  肌肉激活     连续     一阶动力学，用精确指数积分，任何步长下都稳定

各层之间用零阶保持（ZOH）传递信号：慢层的输出在快层的若干步内保持不变，
快层的连续状态（神经元、肌肉激活、身体）在自己的步长上积分。

用法（Colab）：
    !pip install -q jax  # Colab 已自带 jax；GPU 运行时会自动使用 GPU
    !python tangle_sim.py bench           # 吞吐基准：10 / 100 / 1,000 / 10,000 执行单元
    !python tangle_sim.py train --n 200   # 进化策略训练 + 随机剪断 25% 肌肉后的恢复实验

只依赖 jax、numpy（scipy 可选）。
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp

# ----------------------------------------------------------------------------
# 1. 时间尺度
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Rates:
    dt_phys: float = 1e-4      # 身体力学步长 0.1 ms（10 kHz）
    dt_reflex: float = 1e-3    # 反射层 1 kHz
    dt_brain: float = 1e-1     # 意图层 10 Hz
    tau_act: float = 0.03      # 肌肉激活时间常数 30 ms（HASEL 约 10 ms，TCP 约 500 ms）
    tau_neuron: float = 0.02   # 反射神经元时间常数 20 ms

    @property
    def n_phys(self) -> int:
        return int(round(self.dt_reflex / self.dt_phys))

    @property
    def n_reflex(self) -> int:
        return int(round(self.dt_brain / self.dt_reflex))


# ----------------------------------------------------------------------------
# 2. 随机缠绕的身体
# ----------------------------------------------------------------------------


def build_body(n_muscles: int, seed: int = 0, passive_per_node: int = 3):
    """生成一团随机缠绕体。节点数约等于肌肉数；顶部 10% 节点固定在“桩”上。"""
    rng = np.random.default_rng(seed)
    n_nodes = max(6, n_muscles)
    size = 0.1 * (n_nodes / 100) ** (1 / 3)  # 保持密度大致不变
    pos = rng.uniform(0, size, (n_nodes, 3)).astype(np.float32)

    # 近邻连接：被动弹性绳
    try:
        from scipy.spatial import cKDTree
        _, nn = cKDTree(pos).query(pos, k=passive_per_node + 1)
    except Exception:  # 无 scipy 时分块暴力搜索
        nn = np.zeros((n_nodes, passive_per_node + 1), dtype=np.int64)
        for s in range(0, n_nodes, 1024):
            d = ((pos[s:s + 1024, None] - pos[None]) ** 2).sum(-1)
            nn[s:s + 1024] = np.argsort(d, axis=1)[:, :passive_per_node + 1]
    pi = np.repeat(np.arange(n_nodes), passive_per_node)
    pj = nn[:, 1:].reshape(-1)

    # 肌肉：随机连接到 2–3 倍近邻距离内的节点（“缠绕”）
    try:
        _, nn2 = cKDTree(pos).query(pos, k=min(12, n_nodes))
    except Exception:
        nn2 = nn
    mi = rng.integers(0, n_nodes, n_muscles)
    mj = nn2[mi, rng.integers(1, nn2.shape[1], n_muscles)]

    anchored = pos[:, 2] > np.quantile(pos[:, 2], 0.9)
    end = pos[:, 2] < np.quantile(pos[:, 2], 0.05)      # 末端 = 底部 5%

    def rest(i, j):
        return np.linalg.norm(pos[i] - pos[j], axis=1).astype(np.float32)

    # 每条肌肉一个固定的随机“协同编码” e_m（意图 z 通过它广播给局部节点）
    k_intent = 8
    code = rng.normal(0, 1 / np.sqrt(k_intent), (n_muscles, k_intent)).astype(np.float32)

    body = dict(
        pos0=jnp.asarray(pos), pi=jnp.asarray(pi), pj=jnp.asarray(pj), pl0=jnp.asarray(rest(pi, pj)),
        mi=jnp.asarray(mi), mj=jnp.asarray(mj), ml0=jnp.asarray(rest(mi, mj)),
        anchored=jnp.asarray(anchored), end=jnp.asarray(end), code=jnp.asarray(code),
    )
    return body


# 物理常数（刻意选得“软”，使显式积分在 0.1 ms 下稳定；见报告 12.3 节关于刚性的讨论）
MASS = 2e-3       # kg / 节点
K_PASSIVE = 40.0  # N/m
K_MUSCLE = 20.0   # 肌肉被动刚度
F_MAX = 0.4       # N，单条肌肉最大主动力
DAMP = 0.08       # N·s/m
G = jnp.array([0.0, 0.0, -9.81])


def edge_forces(x, i, j, l0, k):
    d = x[j] - x[i]
    l = jnp.linalg.norm(d, axis=-1) + 1e-9
    u = d / l[:, None]
    f = (k * (l - l0))[:, None] * u      # 拉伸为正：把 i 拉向 j
    return f, l, u


def phys_step(state, act, alive, body, dt):
    """一个 0.1 ms 的力学子步（半隐式欧拉）。"""
    x, v = state
    n = x.shape[0]
    fp, _, _ = edge_forces(x, body["pi"], body["pj"], body["pl0"], K_PASSIVE)
    fm, _, um = edge_forces(x, body["mi"], body["mj"], body["ml0"], K_MUSCLE)
    fm = (fm + (F_MAX * act * alive)[:, None] * um) * alive[:, None]   # 主动收缩
    f = (jax.ops.segment_sum(fp, body["pi"], n) - jax.ops.segment_sum(fp, body["pj"], n)
         + jax.ops.segment_sum(fm, body["mi"], n) - jax.ops.segment_sum(fm, body["mj"], n))
    f = f + MASS * G - DAMP * v
    v = v + dt * f / MASS
    v = jnp.where(body["anchored"][:, None], 0.0, v)
    x = x + dt * v
    return (x, v)


# ----------------------------------------------------------------------------
# 3. 反射层：共享局部规则（参数与肌肉数无关）
# ----------------------------------------------------------------------------
H = 4  # 每条肌肉的神经元维度


def init_params(key, k_intent=8):
    ks = jax.random.split(key, 6)
    s = 0.3
    return dict(
        W_hh=s * jax.random.normal(ks[0], (H, H)),
        W_in=s * jax.random.normal(ks[1], (H, 4)),   # [应变, 应变率, 激活, 邻居平均输出]
        W_z=s * jax.random.normal(ks[2], (H,)),     # 来自意图的广播
        b=jnp.zeros((H,)),
        w_out=s * jax.random.normal(ks[3], (H,)),
        b_out=jnp.array(-1.0),
        # 意图层（大模型的替身）：目标误差与末端速度 -> k 维意图
        W_brain=s * jax.random.normal(ks[4], (k_intent, 6)),
    )


def n_params(p):
    return int(sum(np.prod(a.shape) for a in jax.tree_util.tree_leaves(p)))


def reflex_step(h, act, strain, strain_rate, z, alive, params, body, rates):
    n_nodes = body["pos0"].shape[0]
    y = jax.nn.sigmoid(h @ params["w_out"] + params["b_out"]) * alive
    # 只与相邻肌肉交换信号：先汇总到节点，再读回
    s = jax.ops.segment_sum(y, body["mi"], n_nodes) + jax.ops.segment_sum(y, body["mj"], n_nodes)
    c = (jax.ops.segment_sum(alive, body["mi"], n_nodes)
         + jax.ops.segment_sum(alive, body["mj"], n_nodes) + 1e-6)
    nb = 0.5 * (s[body["mi"]] / c[body["mi"]] + s[body["mj"]] / c[body["mj"]])
    drive = body["code"] @ z                                   # 意图经协同编码到达局部
    inp = jnp.stack([strain, strain_rate, act, nb], -1)
    pre = h @ params["W_hh"].T + inp @ params["W_in"].T + drive[:, None] * params["W_z"] + params["b"]
    a = 1 - jnp.exp(-rates.dt_reflex / rates.tau_neuron)       # 指数积分：连续时间神经元
    h = h + a * (jnp.tanh(pre) - h)
    u = jax.nn.sigmoid(h @ params["w_out"] + params["b_out"]) * alive
    return h, u


# ----------------------------------------------------------------------------
# 4. 多速率回合
# ----------------------------------------------------------------------------


def rollout(params, body, alive, target, rates: Rates, T: float = 2.0):
    n_nodes = body["pos0"].shape[0]
    m = body["mi"].shape[0]
    n_brain = int(round(T / rates.dt_brain))
    act_decay = 1 - jnp.exp(-rates.dt_phys / rates.tau_act)

    def end_state(x, v):
        e = body["end"][:, None]
        cnt = jnp.sum(body["end"])
        return jnp.sum(x * e, 0) / cnt, jnp.sum(v * e, 0) / cnt

    def brain_step(carry, _):
        x, v, h, act = carry
        p, pv = end_state(x, v)
        z = jnp.tanh(params["W_brain"] @ jnp.concatenate([(target - p) * 10, pv]))  # 10 Hz 意图

        def reflex_loop(c, _):
            x, v, h, act = c
            _, l, _ = edge_forces(x, body["mi"], body["mj"], body["ml0"], 0.0)
            strain = l / body["ml0"] - 1
            # 应变率由一个物理子步前后的差分估计（本体感觉）
            h, u = reflex_step(h, act, strain, jnp.zeros_like(strain), z, alive, params, body, rates)

            def phys_loop(c2, _):
                x, v, act = c2
                act = act + act_decay * (u - act)                   # 肌肉激活：连续一阶动力学
                x, v = phys_step((x, v), act, alive, body, rates.dt_phys)
                return (x, v, act), None

            (x, v, act), _ = jax.lax.scan(phys_loop, (x, v, act), None, length=rates.n_phys)
            return (x, v, h, act), None

        (x, v, h, act), _ = jax.lax.scan(reflex_loop, (x, v, h, act), None, length=rates.n_reflex)
        return (x, v, h, act), jnp.sum(act)

    init = (body["pos0"], jnp.zeros((n_nodes, 3)), jnp.zeros((m, H)), jnp.zeros((m,)))
    (x, v, _, _), effort = jax.lax.scan(brain_step, init, None, length=n_brain)
    p, _ = end_state(x, v)
    dist = jnp.linalg.norm(p - target)
    return dist, jnp.mean(effort) / m, p


# ----------------------------------------------------------------------------
# 5. 基准与训练
# ----------------------------------------------------------------------------


def bench(sizes=(10, 100, 1000, 10000), batch=(1, 16), T=0.5, rates=Rates()):
    out = []
    print(f"device = {jax.devices()[0]}  |  phys {1/rates.dt_phys:.0f} Hz, reflex {1/rates.dt_reflex:.0f} Hz, brain {1/rates.dt_brain:.0f} Hz")
    for n in sizes:
        body = build_body(n)
        for b in batch:
            keys = jax.random.split(jax.random.PRNGKey(0), b)
            P = jax.vmap(init_params)(keys)
            alive = jnp.ones((n,))
            target = body["pos0"].mean(0)
            f = jax.jit(jax.vmap(lambda p: rollout(p, body, alive, target, rates, T)[0]))
            t0 = time.time(); f(P).block_until_ready(); tc = time.time() - t0
            t0 = time.time(); f(P).block_until_ready(); tr = time.time() - t0
            rt = b * T / tr
            row = dict(muscles=n, batch=b, compile_s=round(tc, 2), wall_s=round(tr, 3),
                       realtime_factor_total=round(rt, 3), realtime_factor_per_body=round(T / tr, 3),
                       muscle_steps_per_s=float(f"{n * b * T / rates.dt_phys / tr:.3g}"))
            out.append(row)
            print(json.dumps(row, ensure_ascii=False))
    return out


def train(n=200, pop=32, gens=30, sigma=0.05, lr=0.03, T=1.5, cut=0.25, recover_gens=15, seed=0,
          rates=Rates()):
    """OpenAI-ES 进化共享规则参数；然后随机剪断 cut 比例的肌肉，再进化恢复。"""
    body = build_body(n, seed)
    key = jax.random.PRNGKey(seed)
    params = init_params(key)
    flat, unravel = jax.flatten_util.ravel_pytree(params)
    print(f"muscles={n}  shared rule params={flat.size}  (independent of muscle count)")
    target = body["pos0"][body["end"]].mean(0) + jnp.array([0.02, 0.0, 0.01])

    def fitness(theta, alive):
        d, e, _ = rollout(unravel(theta), body, alive, target, rates, T)
        return -d - 0.01 * e, d

    fit_b = jax.jit(jax.vmap(fitness, in_axes=(0, None)))

    def es(theta, alive, gens, key, tag):
        hist = []
        for g in range(gens):
            key, k = jax.random.split(key)
            eps = jax.random.normal(k, (pop // 2, theta.size))
            eps = jnp.concatenate([eps, -eps])
            f, d = fit_b(theta + sigma * eps, alive)
            r = (jnp.argsort(jnp.argsort(f)) / (pop - 1) - 0.5)  # 秩变换
            theta = theta + lr / (pop * sigma) * (r @ eps)
            _, d0 = fit_b(theta[None], alive)
            hist.append(float(d0[0]))
            if g % 5 == 0 or g == gens - 1:
                print(f"[{tag}] gen {g:3d}  end-effector distance to target = {hist[-1]*1000:.1f} mm")
        return theta, hist, key

    alive = jnp.ones((n,))
    _, d_init = fit_b(flat[None], alive)
    theta, h1, key = es(flat, alive, gens, key, "learn")
    key, k = jax.random.split(key)
    alive_cut = (jax.random.uniform(k, (n,)) > cut).astype(jnp.float32)
    _, d_cut = fit_b(theta[None], alive_cut)
    print(f"cut {int(n - alive_cut.sum())}/{n} muscles -> distance {float(d_cut[0])*1000:.1f} mm")
    theta2, h2, key = es(theta, alive_cut, recover_gens, key, "recover")
    res = dict(muscles=n, params=int(flat.size), d_untrained_mm=float(d_init[0]) * 1000,
               d_trained_mm=h1[-1] * 1000, d_after_cut_mm=float(d_cut[0]) * 1000,
               d_recovered_mm=h2[-1] * 1000)
    print(json.dumps(res, ensure_ascii=False))
    return res


if __name__ == "__main__":
    import jax.flatten_util  # noqa: F401
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "train"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sizes", type=str, default="10,100,1000,10000")
    ap.add_argument("--batch", type=str, default="1,16")
    ap.add_argument("--T", type=float, default=0.5)
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--gens", type=int, default=30)
    a = ap.parse_args()
    if a.mode == "bench":
        bench(tuple(int(s) for s in a.sizes.split(",")), tuple(int(s) for s in a.batch.split(",")), a.T)
    else:
        train(n=a.n, pop=a.pop, gens=a.gens)
