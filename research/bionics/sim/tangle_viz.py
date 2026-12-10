# -*- coding: utf-8 -*-
"""
缠绕体 3D 可视化：录制轨迹 -> 自包含 HTML 查看器
=================================================
录制四个场景（同一具 100 肌肉身体）以及一个零样本迁移到 1,000 肌肉新身体的场景，
每 10 ms 保存一次全部节点位置和每条肌肉的激活，写进 viewer 模板生成单文件 HTML。

    python tangle_viz.py --out tangle_3d.html
"""
from __future__ import annotations
import argparse, base64, json, time
import numpy as np
import jax, jax.numpy as jnp
import jax.flatten_util
from tangle_sim2 import (Rates, build_body, init_params, rollout, reflex_step, phys_step,
                         edge_forces, H)

FRAME_EVERY = 10  # 反射步（1 ms）× 10 = 每 10 ms 一帧


def rollout_record(params, body, alive, target, rates: Rates, T: float):
    n_nodes = body["pos0"].shape[0]; m = body["mi"].shape[0]
    n_brain = int(round(T / rates.dt_brain))
    act_decay = 1 - jnp.exp(-rates.dt_phys / rates.tau_act)

    def end_state(x, v):
        e = body["end"][:, None]; cnt = jnp.sum(body["end"])
        return jnp.sum(x * e, 0) / cnt, jnp.sum(v * e, 0) / cnt

    def brain_step(carry, _):
        x, v, h, act = carry
        p, pv = end_state(x, v)
        z = jnp.tanh(params["W_brain"] @ jnp.concatenate([(target - p) * 10, pv]))

        def reflex_loop(c, _):
            x, v, h, act = c
            _, l, _ = edge_forces(x, body["mi"], body["mj"], body["ml0"], 0.0)
            strain = l / body["ml0"] - 1
            h, u = reflex_step(h, act, strain, jnp.zeros_like(strain), z, alive, params, body, rates)

            def phys_loop(c2, _):
                x, v, act = c2
                act = act + act_decay * (u - act)
                x, v = phys_step((x, v), act, alive, body, rates.dt_phys)
                return (x, v, act), None
            (x, v, act), _ = jax.lax.scan(phys_loop, (x, v, act), None, length=rates.n_phys)
            return (x, v, h, act), (x, act)

        (x, v, h, act), (xs, acts) = jax.lax.scan(reflex_loop, (x, v, h, act), None, length=rates.n_reflex)
        return (x, v, h, act), (xs[FRAME_EVERY - 1::FRAME_EVERY], acts[FRAME_EVERY - 1::FRAME_EVERY], z)

    init = (body["pos0"], jnp.zeros((n_nodes, 3)), jnp.zeros((m, H)), jnp.zeros((m,)))
    _, (xs, acts, zs) = jax.lax.scan(brain_step, init, None, length=n_brain)
    return xs.reshape(-1, n_nodes, 3), acts.reshape(-1, m), zs


def es(fit_b, theta, alive, gens, key, pop=32, sig=0.05, lr=0.05):
    best_f = float(fit_b(theta[None], alive)[0]); best = theta
    for _ in range(gens):
        key, k = jax.random.split(key)
        eps = jax.random.normal(k, (pop // 2, theta.size)); eps = jnp.concatenate([eps, -eps])
        cand = theta + sig * eps
        f = fit_b(cand, alive)
        i = int(jnp.argmax(f))
        if float(f[i]) > best_f:
            best_f, best = float(f[i]), cand[i]
        r = jnp.argsort(jnp.argsort(f)) / (pop - 1) - 0.5
        theta = theta + lr / (pop * sig) * (r @ eps)
    return best


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def pack(name, desc, body, alive, target, xs, acts, rates):
    xs = np.asarray(xs); acts = np.asarray(acts); alive = np.asarray(alive)
    pos0 = np.asarray(body["pos0"])
    end = np.asarray(body["end"])
    ends = xs[:, end].mean(1)
    dist = np.linalg.norm(ends - np.asarray(target)[None], axis=1) * 1000
    # 量化：坐标以毫米为单位 int16（范围 ±32 m 足够），激活 uint8
    q = np.round(xs * 1000 * 10).astype(np.int16)  # 0.1 mm 分辨率
    return dict(
        name=name, desc=desc, n_nodes=int(pos0.shape[0]), n_muscles=int(alive.shape[0]),
        frames=int(xs.shape[0]), dt_ms=rates.dt_reflex * FRAME_EVERY * 1000,
        pi=np.asarray(body["pi"]).tolist(), pj=np.asarray(body["pj"]).tolist(),
        mi=np.asarray(body["mi"]).tolist(), mj=np.asarray(body["mj"]).tolist(),
        alive=alive.astype(int).tolist(), anchored=np.asarray(body["anchored"]).astype(int).tolist(),
        end=end.astype(int).tolist(), target=(np.asarray(target) * 1000).round(2).tolist(),
        x=b64(q, "<i2"), act=b64(np.round(acts * 255).clip(0, 255), "u1"),
        dist_mm=dist.round(2).tolist(),
    )


def main(out, T=1.5, gens=40, n=100, n_big=1000, cut=0.3, rec_gens=40):
    rates = Rates()
    body = build_body(n, 0)
    target = body["pos0"][body["end"]].mean(0) + jnp.array([0.02, 0.0, 0.01])
    flat, unravel = jax.flatten_util.ravel_pytree(init_params(jax.random.PRNGKey(0)))
    fit_b = jax.jit(jax.vmap(lambda th, a: (lambda d, e, _: -d - 0.01 * e)(*rollout(unravel(th), body, a, target, rates, T)),
                             in_axes=(0, None)))
    full = jnp.ones((n,))
    t0 = time.time()
    theta = es(fit_b, flat, full, gens, jax.random.PRNGKey(1))
    print(f"trained intact in {time.time()-t0:.0f}s", flush=True)
    alive_cut = (jax.random.uniform(jax.random.PRNGKey(7), (n,)) > cut).astype(jnp.float32)
    t0 = time.time()
    theta_rec = es(fit_b, theta, alive_cut, rec_gens, jax.random.PRNGKey(200))
    print(f"recovered in {time.time()-t0:.0f}s", flush=True)

    rec = jax.jit(lambda P, a: rollout_record(P, body, a, target, rates, T))
    scenes = []
    for name, desc, th, a in [
        ("未训练", "随机共享规则，完好身体：肌肉乱抽，末端不靠近目标", flat, full),
        ("进化后", f"ES 进化 {gens} 代后的共享规则（93 个参数），完好身体", theta, full),
        ("剪断 30%", "同一规则，随机剪断 30% 肌肉（红色虚线），不再学习", theta, alive_cut),
        ("恢复后", f"在受损身体上把共享规则再进化 {rec_gens} 代（{rec_gens*32} 次试验）", theta_rec, alive_cut),
    ]:
        xs, acts, _ = rec(unravel(th), a)
        s = pack(name, desc, body, a, target, xs, acts, rates); scenes.append(s)
        print(name, f"final {s['dist_mm'][-1]:.1f} mm, mean last third {np.mean(s['dist_mm'][-len(s['dist_mm'])//3:]):.1f} mm", flush=True)

    big = build_body(n_big, 1)
    tb = big["pos0"][big["end"]].mean(0) + jnp.array([0.02, 0.0, 0.01])
    xs, acts, _ = jax.jit(lambda P: rollout_record(P, big, jnp.ones((n_big,)), tb, rates, T))(unravel(theta))
    s = pack("迁移到 1,000", "同一套 93 个参数，零样本装进一具从未见过的 1,000 肌肉新身体", big, jnp.ones((n_big,)), tb, xs, acts, rates)
    scenes.append(s)
    print("big", f"final {s['dist_mm'][-1]:.1f} mm", flush=True)

    tpl = open(__file__.replace("tangle_viz.py", "viewer_template.html"), encoding="utf-8").read()
    html = tpl.replace("/*__DATA__*/null", json.dumps(dict(scenes=scenes), ensure_ascii=False, separators=(",", ":")))
    open(out, "w", encoding="utf-8").write(html)
    print("wrote", out, len(html) // 1024, "KB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="tangle_3d.html")
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--rec-gens", type=int, default=40)
    a = ap.parse_args(); main(a.out, gens=a.gens, rec_gens=a.rec_gens)
