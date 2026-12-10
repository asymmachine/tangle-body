# -*- coding: utf-8 -*-
"""
预训练大模型 + 指令头 -> 小脑 -> 缠绕体肌肉群：最小原型
=========================================================
问题：一个已经预训练好的语言模型（冻结，不微调），能否通过一个很小的“指令头”，
去指挥一个已经会自己维持姿态、会自己够目标的“小脑 + 肌肉群”，让它按自然语言做多步动作？

三层：
  L3 冻结的 LLM（Qwen2.5-Instruct），每条指令调用一次（< 1 Hz）
  指令头   读取 LLM 的隐藏状态 -> 3 个航点（每个是末端相对静止位置的 3D 偏移，单位 mm），共 9 个数
  L2 小脑  10 Hz：读取“当前航点 - 末端位置”和末端速度 -> 8 维协同意图 z（MLP，ES 进化）
  L1 反射 1 kHz + L0 身体 10 kHz：沿用 tangle_sim2.py 的共享局部规则和质点—弹簧—肌肉身体
接口带宽：LLM -> 小脑每条指令 9 个浮点数；小脑 -> 肌肉群 10 Hz × 8 维。

模式：
  cereb   进化一个“以目标为条件”的小脑（共享反射规则 + 小脑 MLP 一起进化）
  llm     冻结 LLM 提取特征，训练指令头；另测零样本：直接让 LLM 生成 JSON 航点
  eval    闭环执行：真值航点 / 指令头 / 零样本 / 不给指令，在完好与剪断 30% 的身体上比较
  all     依次运行以上三步
本地无 LLM 时可加 --fake-llm（字符 n-gram 哈希特征）调试流程。
第二、三轮实验（多模型线性探针、few-shot 生成、自我改写增强）见 llm_cerebellum_exp.py。
2026-12-10 在 Colab T4 上的结果见 results/llm_cerebellum_t4_2026-12-10.md。
"""
from __future__ import annotations
import argparse, json, os, random, re, time
import numpy as np
import jax, jax.numpy as jnp
import jax.flatten_util
from tangle_sim2 import Rates, build_body, init_params, reflex_step, phys_step, edge_forces, H

RATES = Rates()
SEG = 1.0            # 每个航点 1 s
NWP = 3              # 每条指令最多 3 个航点
T_EP = SEG * NWP
BOX = np.array([20.0, 20.0, 15.0])   # 工作空间（mm），z 向上

# ----------------------------------------------------------------------------
# 1. 语言：指令 -> 航点（真值）
# ----------------------------------------------------------------------------
DIRS = {  # 方向向量（x 右，y 前，z 上）
    "right": (1, 0, 0), "left": (-1, 0, 0), "forward": (0, 1, 0), "back": (0, -1, 0),
    "up": (0, 0, 1), "down": (0, 0, -1),
}
ZH_A = {"right": ["向右", "往右"], "left": ["向左", "往左"], "forward": ["向前", "往前"],
        "back": ["向后", "往后"], "up": ["向上", "往上"], "down": ["向下", "往下"]}
ZH_B = {"right": ["朝右边", "右移"], "left": ["朝左边", "左移"], "forward": ["朝前方", "前伸"],
        "back": ["朝后方", "后撤"], "up": ["抬高", "升起"], "down": ["放低", "下沉"]}
EN_A = {"right": ["right"], "left": ["left"], "forward": ["forward"], "back": ["back"], "up": ["up"], "down": ["down"]}
EN_B = {"right": ["to the right"], "left": ["to the left"], "forward": ["ahead"], "back": ["backward"],
        "up": ["upward"], "down": ["downward"]}
MAG = {5: (["一点点", "稍微"], ["slightly", "a tiny bit"]), 10: (["一些", "适度地"], ["a bit", "moderately"]),
       15: (["很多", "大幅"], ["a lot", "far"])}
MAG_B = {5: (["轻轻地", "微微"], ["just a little", "barely"]), 10: (["中等幅度", "正常幅度"], ["a medium amount", "somewhat"]),
         15: (["尽量远", "用力"], ["as far as possible", "strongly"])}
CONN_A = (["，然后", "，再", "，接着"], [", then", ", and then"])
CONN_B = (["；之后", "，随后"], ["; after that", ", next"])
HOME_A = (["回到原位", "回到中间"], ["go back to rest", "return home"])
HOME_B = (["复位", "回到起点"], ["reset", "back to the start"])


def make_instr(rng, split):
    """split='train' 用 A 组措辞，'test' 用没见过的 B 组措辞。"""
    zh = rng.random() < 0.6
    A = split == "train"
    D = (ZH_A if A else ZH_B) if zh else (EN_A if A else EN_B)
    M = MAG if A else MAG_B
    C = CONN_A if A else CONN_B
    HM = HOME_A if A else HOME_B
    k = rng.integers(1, NWP + 1)
    pos = np.zeros(3); wps, parts = [], []
    for s in range(k):
        if s > 0 and rng.random() < 0.15:
            pos = np.zeros(3); parts.append(rng.choice(HM[0 if zh else 1])); wps.append(pos.copy()); continue
        d = rng.choice(list(DIRS)); m = int(rng.choice([5, 10, 15]))
        w = rng.choice(D[d]); mw = rng.choice(M[m][0 if zh else 1])
        if zh:
            parts.append(f"{w}{mw}" if A else f"{mw}{w}")
        else:
            parts.append(f"move {mw} {w}" if A else f"go {w} {mw}")
        pos = np.clip(pos + m * np.array(DIRS[d]), -BOX, BOX); wps.append(pos.copy())
    while len(wps) < NWP:
        wps.append(wps[-1].copy())
    text = parts[0]
    for p in parts[1:]:
        text += rng.choice(C[0 if zh else 1]) + ("" if zh else " ") + p
    return text, np.array(wps, np.float32)


def dataset(n, split, seed):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for _ in range(n):
        t, w = make_instr(rng, split); X.append(t); Y.append(w)
    return X, np.stack(Y)

# ----------------------------------------------------------------------------
# 2. 小脑：目标条件化的意图层（MLP）+ 共享反射规则
# ----------------------------------------------------------------------------
HID = 24


def init_cereb(key):
    p = init_params(key)
    del p["W_brain"]
    k1, k2 = jax.random.split(jax.random.PRNGKey(123))
    p["C1"] = 0.3 * jax.random.normal(k1, (HID, 7)); p["c1"] = jnp.zeros((HID,))
    p["C2"] = 0.3 * jax.random.normal(k2, (8, HID)); p["c2"] = jnp.zeros((8,))
    return p


def rollout_cmd(params, body, alive, home, wps_mm, record=False):
    """wps_mm: (NWP,3) 航点（相对静止末端位置的 mm 偏移）。返回每个 10 Hz 时刻的末端位置。"""
    rates = RATES
    n_nodes = body["pos0"].shape[0]; m = body["mi"].shape[0]
    n_brain = int(round(T_EP / rates.dt_brain)); per = int(round(SEG / rates.dt_brain))
    targets = home[None] + jnp.repeat(wps_mm / 1000.0, per, axis=0)            # (n_brain,3)
    phase = jnp.tile(jnp.arange(per) / per, NWP)
    act_decay = 1 - jnp.exp(-rates.dt_phys / rates.tau_act)
    e = body["end"][:, None]; cnt = jnp.sum(body["end"])

    def brain_step(carry, inp):
        x, v, h, act = carry
        target, ph = inp
        p = jnp.sum(x * e, 0) / cnt; pv = jnp.sum(v * e, 0) / cnt
        o = jnp.concatenate([(target - p) * 50, pv * 5, ph[None]])
        z = jnp.tanh(params["C2"] @ jnp.tanh(params["C1"] @ o + params["c1"]) + params["c2"])

        def reflex_loop(c, _):
            x, v, h, act = c
            _, l, _ = edge_forces(x, body["mi"], body["mj"], body["ml0"], 0.0)
            h, u = reflex_step(h, act, l / body["ml0"] - 1, jnp.zeros_like(l), z, alive, params, body, rates)

            def phys_loop(c2, _):
                x, v, act = c2
                act = act + act_decay * (u - act)
                x, v = phys_step((x, v), act, alive, body, rates.dt_phys)
                return (x, v, act), None
            (x, v, act), _ = jax.lax.scan(phys_loop, (x, v, act), None, length=rates.n_phys)
            return (x, v, h, act), None
        (x, v, h, act), _ = jax.lax.scan(reflex_loop, (x, v, h, act), None, length=rates.n_reflex)
        p2 = jnp.sum(x * e, 0) / cnt
        return (x, v, h, act), (p2, x if record else jnp.zeros(()), act if record else jnp.zeros(()))

    init = (body["pos0"], jnp.zeros((n_nodes, 3)), jnp.zeros((m, H)), jnp.zeros((m,)))
    _, (ps, xs, acts) = jax.lax.scan(brain_step, init, (targets, phase))
    return ps, targets, xs, acts


def track_err(ps, targets):
    """每个航点段的后一半时间里，末端到当前航点的平均距离（mm）。"""
    per = int(round(SEG / RATES.dt_brain))
    d = jnp.linalg.norm(ps - targets, axis=-1).reshape(NWP, per)
    return jnp.mean(d[:, per // 2:]) * 1000


def settle(body, T=1.5):
    """静息姿态：所有肌肉放松（激活 0），身体在重力下下垂并静止。航点都相对这个姿态的末端位置。
    返回 (静息节点位置, 静息末端位置)。每个回合都从静息姿态开始。"""
    n = body["pos0"].shape[0]; m = body["mi"].shape[0]
    alive = jnp.ones((m,)); act = jnp.zeros((m,))
    def step(c, _):
        return phys_step(c, act, alive, body, RATES.dt_phys), None
    (x, v), _ = jax.lax.scan(step, (body["pos0"], jnp.zeros((n, 3))), None, length=int(T / RATES.dt_phys))
    return x, x[body["end"]].mean(0)


def with_rest(body):
    x, home = settle(body)
    b = dict(body); b["pos0"] = x
    return b, home


def train_cereb(n=100, gens=60, pop=48, batch=12, sigma=0.04, lr=0.04, seed=0, out="cereb.npz"):
    body, home = with_rest(build_body(n, 0))
    flat, unravel = jax.flatten_util.ravel_pytree(init_cereb(jax.random.PRNGKey(seed)))
    alive = jnp.ones((n,))

    def loss(th, W):
        ps, tg, _, _ = rollout_cmd(unravel(th), body, alive, home, W)
        return track_err(ps, tg)
    L = jax.jit(jax.vmap(jax.vmap(loss, in_axes=(None, 0)), in_axes=(0, None)))   # (pop, batch)
    _, Wv = dataset(64, "train", 999)
    Wv = jnp.asarray(Wv)
    Lv = jax.jit(jax.vmap(loss, in_axes=(None, 0)))
    rng = np.random.default_rng(seed); key = jax.random.PRNGKey(seed + 1)
    theta = flat; best = (float(jnp.mean(Lv(theta, Wv))), theta)
    zero = jnp.zeros((1, NWP, 3))
    print(f"params={flat.size}  val tracking error at init = {best[0]:.2f} mm "
          f"(if the tip stayed at rest: {float(jnp.mean(jnp.linalg.norm(Wv, axis=-1))):.2f} mm)", flush=True)
    t0 = time.time()
    for g in range(gens):
        _, W = dataset(batch, "train", int(rng.integers(1 << 30)))
        key, k = jax.random.split(key)
        eps = jax.random.normal(k, (pop // 2, theta.size)); eps = jnp.concatenate([eps, -eps])
        f = -jnp.mean(L(theta + sigma * eps, jnp.asarray(W)), axis=1)
        r = jnp.argsort(jnp.argsort(f)) / (pop - 1) - 0.5
        theta = theta + lr / (pop * sigma) * (r @ eps)
        if g % 5 == 4 or g == gens - 1:
            v = float(jnp.mean(Lv(theta, Wv)))
            if v < best[0]:
                best = (v, theta)
            print(f"[cereb] gen {g+1:3d}  val tracking error {v:.2f} mm  (best {best[0]:.2f})  {time.time()-t0:.0f}s", flush=True)
    np.savez(out, theta=np.asarray(best[1]))
    return best

# ----------------------------------------------------------------------------
# 3. 冻结 LLM -> 指令头
# ----------------------------------------------------------------------------


def fake_features(texts, dim=512):
    import zlib
    F = np.zeros((len(texts), dim), np.float32)
    for i, t in enumerate(texts):
        for n in (1, 2, 3):
            for j in range(len(t) - n + 1):
                F[i, zlib.crc32(t[j:j + n].encode()) % dim] += 1
        F[i] /= np.linalg.norm(F[i]) + 1e-6
    return F


def llm_features(texts, model_name, layers=(-1, -8), bs=32):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_name); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).cuda().eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            msgs = [tok.apply_chat_template([{"role": "user", "content": "Move the arm tip: " + t}], tokenize=False,
                                            add_generation_prompt=True) for t in texts[i:i + bs]]
            enc = tok(msgs, return_tensors="pt", padding=True).to("cuda")
            out = model(**enc, output_hidden_states=True)
            m = enc["attention_mask"].unsqueeze(-1).half()
            fs = []
            for L in layers:
                hs = out.hidden_states[L]
                fs += [hs[:, -1], (hs * m).sum(1) / m.sum(1)]
            feats.append(torch.cat(fs, -1).float().cpu().numpy())
    return np.concatenate(feats), model, tok


def train_head(Ftr, Ytr, Fte, steps=3000, hid=256, lr=1e-3, wd=1e-4, seed=0):
    """指令头：LayerNorm -> MLP -> 9 个数。只训练这一小块，LLM 完全冻结。用 JAX + Adam。"""
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-5
    Xtr = jnp.asarray((Ftr - mu) / sd); Xte = jnp.asarray((Fte - mu) / sd)
    Y = jnp.asarray(Ytr.reshape(len(Ytr), -1) / 10.0)
    k = jax.random.split(jax.random.PRNGKey(seed), 3); d = Xtr.shape[1]
    P = dict(W1=jax.random.normal(k[0], (d, hid)) / np.sqrt(d), b1=jnp.zeros(hid),
             W2=jax.random.normal(k[1], (hid, hid)) / np.sqrt(hid), b2=jnp.zeros(hid),
             W3=jax.random.normal(k[2], (hid, Y.shape[1])) * 0.01, b3=jnp.zeros(Y.shape[1]))
    f = lambda P, X: jax.nn.gelu(jax.nn.gelu(X @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"]) @ P["W3"] + P["b3"]
    def loss(P, X, Y):
        return jnp.mean((f(P, X) - Y) ** 2) + wd * sum(jnp.sum(v ** 2) for kk, v in P.items() if kk[0] == "W")
    m = jax.tree_util.tree_map(jnp.zeros_like, P); v = jax.tree_util.tree_map(jnp.zeros_like, P)
    @jax.jit
    def step(P, m, v, t, X, Y):
        g = jax.grad(loss)(P, X, Y)
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        P = jax.tree_util.tree_map(lambda p, a, b: p - lr * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8), P, m, v)
        return P, m, v
    rng = np.random.default_rng(seed)
    for t in range(1, steps + 1):
        idx = rng.integers(0, len(Ytr), 128)
        P, m, v = step(P, m, v, t, Xtr[idx], Y[idx])
    n_par = int(sum(np.prod(a.shape) for a in P.values()))
    return np.asarray(f(P, Xte)).reshape(-1, NWP, 3) * 10.0, n_par


ZS_PROMPT = ("You control the tip of a soft robot arm. Coordinates in millimetres relative to its rest position: "
             "x = right(+)/left(-), y = forward(+)/back(-), z = up(+)/down(-). 'slightly' ~5 mm, 'a bit' ~10 mm, 'a lot' ~15 mm. "
             "Movements accumulate; 'return/reset' means back to 0,0,0. Output exactly 3 waypoints as JSON "
             "[[x,y,z],[x,y,z],[x,y,z]]; if fewer steps are given, repeat the last waypoint. Output only JSON.\nInstruction: ")


def zero_shot(texts, model, tok, bs=16, max_new=60):
    import torch
    tok.padding_side = "left"; out = []; t0 = time.time()
    for i in range(0, len(texts), bs):
        msgs = [tok.apply_chat_template([{"role": "user", "content": ZS_PROMPT + t}], tokenize=False,
                                        add_generation_prompt=True) for t in texts[i:i + bs]]
        enc = tok(msgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        for s in tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)][:9]
            ok = len(nums) == 9
            nums = (nums + [0.0] * 9)[:9]
            out.append((np.clip(np.array(nums, np.float32).reshape(NWP, 3), -BOX, BOX), ok, s.strip()[:120]))
    return out, (time.time() - t0) / len(texts)

# ----------------------------------------------------------------------------
# 4. 闭环评估
# ----------------------------------------------------------------------------


def evaluate(theta_path, cmds: dict, Wtrue, n=100, cut=0.3):
    body, home = with_rest(build_body(n, 0))
    flat, unravel = jax.flatten_util.ravel_pytree(init_cereb(jax.random.PRNGKey(0)))
    P = unravel(jnp.asarray(np.load(theta_path)["theta"]))
    masks = {"intact": jnp.ones((n,)), "cut30": (jax.random.uniform(jax.random.PRNGKey(7), (n,)) > cut).astype(jnp.float32)}
    per = int(round(SEG / RATES.dt_brain))
    run = jax.jit(jax.vmap(lambda W, a: rollout_cmd(P, body, a, home, W)[0], in_axes=(0, None)))
    Wt = jnp.asarray(Wtrue); tgt = home[None, None] + jnp.repeat(Wt / 1000.0, per, axis=1)
    res = {}
    for bname, a in masks.items():
        for cname, W in cmds.items():
            ps = run(jnp.asarray(W, jnp.float32), a)
            d = jnp.linalg.norm(ps - tgt, axis=-1).reshape(len(Wt), NWP, per)[:, :, per // 2:]
            # 方向一致性：每段末端位移方向 vs 真值航点位移方向
            seg_end = ps.reshape(len(Wt), NWP, per, 3)[:, :, -1] - home
            dirc = []
            prev_t = jnp.zeros((len(Wt), 3)); prev_p = jnp.zeros((len(Wt), 3))
            for s in range(NWP):
                dt_ = Wt[:, s] / 1000 - prev_t; dp = seg_end[:, s] - prev_p
                ok = jnp.linalg.norm(dt_, axis=-1) > 1e-4
                cos = jnp.sum(dt_ * dp, -1) / (jnp.linalg.norm(dt_, axis=-1) * jnp.linalg.norm(dp, axis=-1) + 1e-9)
                dirc.append(jnp.where(ok, cos, jnp.nan)); prev_t = Wt[:, s] / 1000; prev_p = seg_end[:, s]
            res[f"{bname}/{cname}"] = dict(track_err_mm=round(float(jnp.mean(d)) * 1000, 2),
                                          dir_cos=round(float(jnp.nanmean(jnp.stack(dirc))), 3))
            print(bname, cname, res[f"{bname}/{cname}"], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cereb", "llm", "eval", "all"])
    ap.add_argument("--gens", type=int, default=60); ap.add_argument("--pop", type=int, default=48)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--fake-llm", action="store_true")
    ap.add_argument("--ntrain", type=int, default=3000); ap.add_argument("--ntest", type=int, default=200)
    ap.add_argument("--neval", type=int, default=64)
    ap.add_argument("--zs", type=int, default=64, help="零样本生成测多少条")
    a = ap.parse_args()
    if a.mode in ("cereb", "all"):
        train_cereb(gens=a.gens, pop=a.pop, batch=a.batch)
    if a.mode in ("llm", "all", "eval"):
        Xtr, Ytr = dataset(a.ntrain, "train", 1); Xte, Yte = dataset(a.ntest, "test", 2)
        # 去掉与训练集完全相同的测试句（B 组措辞本来就不同，这里再保险一次）
        seen = set(Xtr); keep = [i for i, t in enumerate(Xte) if t not in seen]; Xte, Yte = [Xte[i] for i in keep], Yte[keep]
        t0 = time.time()
        if a.fake_llm:
            F = fake_features(Xtr + Xte); model = tok = None; feat_ms = 0
        else:
            F, model, tok = llm_features(Xtr + Xte, a.model)
            feat_ms = (time.time() - t0) / len(F) * 1000
        pred, n_head = train_head(F[:len(Xtr)], Ytr, F[len(Xtr):])
        Fg = fake_features(Xtr + Xte); pg, _ = train_head(Fg[:len(Xtr)], Ytr, Fg[len(Xtr):])   # 对照：不用 LLM，只用字符 n-gram
        print(f"[ngram baseline head] test waypoint error {np.linalg.norm(pg - Yte, axis=-1).mean():.2f} mm", flush=True)
        err = np.linalg.norm(pred - Yte, axis=-1).mean()
        print(f"[head] feature dim {F.shape[1]}, head params {n_head}, test (unseen phrasing) waypoint error {err:.2f} mm, "
              f"feature extraction {feat_ms:.1f} ms/instr", flush=True)
        _, Ytr_in = dataset(a.ntest, "train", 3)
        cmds = {"oracle": Yte[:a.neval], "head": pred[:a.neval], "ngram": pg[:a.neval], "none": np.zeros_like(Yte[:a.neval])}
        info = dict(model=a.model if not a.fake_llm else "fake-ngram", feat_dim=int(F.shape[1]), head_params=n_head,
                    head_waypoint_err_mm=round(float(err), 2), feat_ms_per_instr=round(feat_ms, 1),
                    n_train=len(Xtr), n_test=len(Xte),
                    examples=[dict(text=Xte[i], true=Yte[i].round(1).tolist(), head=pred[i].round(1).tolist()) for i in range(6)])
        if model is not None and a.zs > 0:
            zs, zs_s = zero_shot(Xte[:a.zs], model, tok)
            Z = np.stack([z[0] for z in zs]); zerr = np.linalg.norm(Z - Yte[:a.zs], axis=-1).mean()
            info.update(zero_shot_waypoint_err_mm=round(float(zerr), 2), zero_shot_parse_ok=float(np.mean([z[1] for z in zs])),
                        zero_shot_s_per_instr=round(zs_s, 3), zero_shot_examples=[dict(text=Xte[i], out=zs[i][2]) for i in range(4)])
            print(f"[zero-shot] waypoint error {zerr:.2f} mm, parse ok {info['zero_shot_parse_ok']:.2f}, {zs_s:.2f} s/instr", flush=True)
            if a.zs >= a.neval:
                cmds["zero_shot"] = Z[:a.neval]
        print(json.dumps(info, ensure_ascii=False, indent=1), flush=True)
        if a.mode in ("eval", "all") and os.path.exists("cereb.npz"):
            info["closed_loop"] = evaluate("cereb.npz", cmds, Yte[:a.neval])
        json.dump(info, open("llm_cerebellum_result.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
