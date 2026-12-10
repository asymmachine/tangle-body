# -*- coding: utf-8 -*-
"""
LLM 指挥小脑：第二、三轮实验（2026-12-10，Colab T4）
------------------------------------------------------
  python llm_cerebellum_exp.py lang Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct
      每个模型：5 层（末层、倒数 4/8/12/16 层）的末 token 与均值隐藏状态 -> 核岭回归指令头（α 用见过的措辞选）
      以及 16 例 few-shot 提示，让 LLM 直接生成 JSON 航点。
  python llm_cerebellum_exp.py aug
      用 3B 模型自己把 1,200 条训练指令改写成新措辞（数据增强），α 用留出的改写选；
      汇总各方案的“每一步方向是否正确”，并在完好 / 剪断 30% 的身体上闭环执行。
依赖 llm_cerebellum.py 和它在第一轮生成的 cereb.npz。
"""
import gc, json, re, sys, time
import numpy as np
import jax.numpy as jnp
import torch
from llm_cerebellum import dataset, evaluate, NWP, BOX, ZS_PROMPT

LAY = (-1, -4, -8, -12, -16)


def load(name):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval(), tok


def encode(model, tok, texts, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            msgs = [tok.apply_chat_template([{"role": "user", "content": "Move the arm tip: " + t}], tokenize=False,
                                            add_generation_prompt=True) for t in texts[i:i + bs]]
            e = tok(msgs, return_tensors="pt", padding=True).to("cuda")
            hs = model(**e, output_hidden_states=True).hidden_states
            m = e["attention_mask"].unsqueeze(-1).half()
            out.append(torch.cat([hs[L][:, -1] for L in LAY] + [(hs[L] * m).sum(1) / m.sum(1) for L in LAY], -1)
                       .float().cpu().numpy())
            del hs
    return np.concatenate(out)


def ridge(Ftr, Ytr, Fte, alpha):
    """核（对偶）形式的岭回归：特征维度 2–2 万，样本 3–4 千，对偶形式更省。"""
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-3
    A = (Ftr - mu) / sd; B = (Fte - mu) / sd
    Y = Ytr.reshape(len(Ytr), -1); ym = Y.mean(0)
    c = np.linalg.solve(A @ A.T + alpha * np.eye(len(A)), Y - ym)
    return ((B @ A.T) @ c + ym).reshape(-1, NWP, 3)


def generate(model, tok, prompts, max_new=50, bs=16, sample=False):
    out = []
    for i in range(0, len(prompts), bs):
        msgs = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                for p in prompts[i:i + bs]]
        e = tok(msgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**e, max_new_tokens=max_new, do_sample=sample,
                               **(dict(temperature=0.9, top_p=0.95) if sample else {}))
        out += tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


def few_shot(model, tok, texts, Xs, Ys, k=16):
    ex = "".join(f"Instruction: {Xs[i]}\nWaypoints: {json.dumps(np.round(Ys[i]).astype(int).tolist())}\n" for i in range(k))
    head = ZS_PROMPT.replace("Instruction: ", "") + "Examples:\n" + ex
    t0 = time.time(); raw = generate(model, tok, [head + "Instruction: " + t + "\nWaypoints:" for t in texts])
    P, ok = [], []
    for s in raw:
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)][:9]
        ok.append(len(nums) == 9); nums = (nums + [0.0] * 9)[:9]
        P.append(np.clip(np.array(nums, np.float32).reshape(NWP, 3), -BOX, BOX))
    return np.stack(P), float(np.mean(ok)), (time.time() - t0) / len(texts)


def dirstats(P, Y):
    """误差（mm），以及逐步位移的方向一致性：余弦，和“主轴 + 正负号都对”的比例。"""
    z = lambda A: np.diff(np.concatenate([np.zeros((len(A), 1, 3)), A], 1), axis=1)
    dP, dY = z(P), z(Y)
    m = np.linalg.norm(dY, axis=-1) > 1e-3
    cos = (dP * dY).sum(-1) / (np.linalg.norm(dP, axis=-1) * np.linalg.norm(dY, axis=-1) + 1e-9)
    ax = np.argmax(np.abs(dY), -1)[..., None]
    ok = (np.argmax(np.abs(dP), -1)[..., None] == ax)[..., 0] & \
         (np.sign(np.take_along_axis(dP, ax, -1)) == np.sign(np.take_along_axis(dY, ax, -1)))[..., 0]
    return dict(err_mm=round(float(np.linalg.norm(P - Y, axis=-1).mean()), 2),
                step_cos=round(float(cos[m].mean()), 3), step_dir_acc=round(float(ok[m].mean()), 3))


def lang(name):
    Xtr, Ytr = dataset(3000, "train", 1); Xte, Yte = dataset(200, "test", 2)
    model, tok = load(name)
    t0 = time.time(); F = encode(model, tok, Xtr + Xte); fms = (time.time() - t0) / len(F) * 1000
    Ftr, Fte = F[:3000], F[3000:]
    res = dict(model=name, feat_dim=F.shape[1], feat_ms=round(fms, 1))
    best = None
    for al in [1e2, 1e3, 1e4, 1e5]:
        ev = float(np.linalg.norm(ridge(Ftr[:2400], Ytr[:2400], Ftr[2400:], al) - Ytr[2400:], axis=-1).mean())
        pt = ridge(Ftr, Ytr, Fte, al)
        res[f"ridge_{al:g}"] = dict(val_seen_phrasing=round(ev, 2), test_unseen_phrasing=round(float(np.linalg.norm(pt - Yte, axis=-1).mean()), 2))
        if best is None or ev < best[0]:
            best = (ev, al, pt)
    Z, ok, sp = few_shot(model, tok, Xte, Xtr, Ytr)
    res.update(ridge_chosen_alpha=best[1], ridge=dirstats(best[2], Yte), fewshot=dirstats(Z, Yte),
               fewshot_parse_ok=ok, fewshot_s_per_instr=round(sp, 3))
    print(json.dumps(res), flush=True)
    tag = name.split("/")[-1]
    np.savez(f"lang_{tag}.npz", ridge=best[2], fewshot=Z, Yte=Yte); json.dump(res, open(f"lang_{tag}.json", "w"))
    del model; gc.collect(); torch.cuda.empty_cache()


def aug(name="Qwen/Qwen2.5-3B-Instruct"):
    Xtr, Ytr = dataset(3000, "train", 1); Xte, Yte = dataset(200, "test", 2)
    model, tok = load(name)
    t0 = time.time()
    Xp = [s.strip().split("\n")[0] for s in generate(model, tok, [
        "Rewrite this instruction for a robot arm using different words but exactly the same meaning, directions, amounts "
        "and order. Keep the same language (Chinese stays Chinese, English stays English). Output only the rewritten "
        "instruction.\n" + t for t in Xtr[:1200]], max_new=60, sample=True)]
    Yp = Ytr[:1200]
    print("paraphrase s/instr", (time.time() - t0) / 1200, flush=True)
    F = encode(model, tok, Xtr + Xp + Xte); Fa, Fp, Fte = F[:3000], F[3000:4200], F[4200:]
    best = None
    for al in [1e3, 1e4, 1e5]:
        ev = float(np.linalg.norm(ridge(np.concatenate([Fa, Fp[:1000]]), np.concatenate([Ytr, Yp[:1000]]), Fp[1000:], al)
                                  - Yp[1000:], axis=-1).mean())
        if best is None or ev < best[0]:
            best = (ev, al)
    P_aug = ridge(np.concatenate([Fa, Fp]), np.concatenate([Ytr, Yp]), Fte, best[1])
    res = dict(paraphrase_examples=list(zip(Xtr[:12], Xp[:12])), aug_alpha=best[1], ridge_aug=dirstats(P_aug, Yte),
               zero_pred=dirstats(np.zeros_like(Yte), Yte))
    print(json.dumps(res, ensure_ascii=False), flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    d3 = np.load(f"lang_{name.split('/')[-1]}.npz")
    cmds = {"oracle": Yte[:64], "ridge_aug": P_aug[:64], "fewshot": d3["fewshot"][:64], "ridge": d3["ridge"][:64],
            "none": np.zeros_like(Yte[:64])}
    res["closed_loop"] = evaluate("cereb.npz", cmds, Yte[:64])
    json.dump(res, open("exp3.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "lang":
        for nm in sys.argv[2:]:
            lang(nm)
    else:
        aug()
