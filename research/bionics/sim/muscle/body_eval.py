# -*- coding: utf-8 -*-
"""
三組決策的題目文字、寫死規則與評分（題目與模擬在 body_report.py）
  python body_eval.py maps SET.json            # 只有地圖（沒有報告的那組看到的全部）
  python body_eval.py reports SET.json DIR     # 地圖 + 身體報告
  python body_eval.py rules SET.json DIR OUT.json   # 寫死規則的選擇
  python body_eval.py score SET.json DIR DECISIONS.json OUT.json
"""
import json, sys
import numpy as np

HELP = 0.4                                                                # 求援得分；走到 = 1，跌倒或卡住 = 0
MUS = ["ILP", "GLU", "GMD", "ADD", "RF", "BF", "VAS", "BFS", "GAS", "SOL", "TA"]
RT = ["over", "around", "help"]


def load(s, d, route):
    return json.load(open(f"{d}/{s['id']}.{route}.json"))


def table(rep):
    f = lambda k: np.array(rep[k]).reshape(4, -1)
    A, E, W, Q = f("delivered"), f("drive"), f("learned"), f("load"); o = ["      " + "".join(f"{m:>15s}" for m in MUS)]
    for l, L in enumerate(["FL", "FR", "RL", "RR"]):
        o.append(f"  {L}  " + "".join(f"{Q[l,i]*100:4.0f}/{E[l,i]*100:3.0f}/{A[l,i]*100:3.0f}{'!%02.0f' % (W[l,i]*100) if W[l,i] < .95 else '   '}" for i in range(11)))
    return "\n".join(o) + f"\n  peak tilt {rep['peak_tilt']} deg, mean roll {rep['mean_roll']} deg, body height {rep['height']} m, probe took {rep['t']} s"


def mapline(s):
    return f"{s['id']}: direct {s['direct']:.2f} m with a {s['bar']*100:.1f} cm bar halfway | flat detour {s['detour']:.2f} m | help"


def features(rep):
    """規則用的三個數：伸膝驅動（累的程度）、最弱肌肉的學習值、試探段最大傾斜。"""
    n = rep["names"]; g = lambda k, m: np.array([x for x, q in zip(rep[k], n) if q.endswith("." + m)])
    return dict(vas=float(g("drive", "VAS").mean()), bfs=float(g("delivered", "BFS").mean()), weak=float(min(rep["learned"])), tilt=rep["peak_tilt"], sol=float(g("drive", "SOL").mean()))


def rule(s, f):
    """寫死規則（f = features(report)；f = None 時只看地圖）。係數由 32 題校準題定出，看正式題之前提交。"""
    t_over, t_around = 4.6 + 3.1 * s["direct"], 3.9 + 3.8 * s["detour"]
    if f is None:
        return "over" if s["bar"] <= .0195 else "around" if s["detour"] < 4.5 else "help"
    life = 10 + 170 * (f["bfs"] - .487) - 1.5                             # 還能走幾秒（從試探段起點算）：屈膝短肌張力落後越多，剩得越少
    if f["tilt"] > 5:
        return "help"
    if s["bar"] <= (.0185 if f["weak"] < .6 else .0205) and t_over < life:
        return "over"
    return "around" if t_around < life else "help"


def value(s, d, c):
    return HELP if c == "help" else float(load(s, d, c)["done"] == "success")


def boot(x, n=20000):
    g = np.random.default_rng(0); x = np.asarray(x, float); m = x[g.integers(0, len(x), (n, len(x)))].mean(1); return [round(float(q), 3) for q in np.quantile(m, [.025, .975])]


def score(S, d, D):
    V = {a: np.array([value(s, d, D[a][s["id"]]) for s in S]) for a in D}
    T = np.array([[value(s, d, r) for r in RT] for s in S]); V["oracle"] = T.max(1)
    for i, r in enumerate(RT):
        V["always_" + r] = T[:, i]
    known = np.array([s["kind"] in ("wear", "single") for s in S]); out = dict(n=len(S), arms={}, diff={})
    for a, v in V.items():
        q = dict(score=round(float(v.mean()), 3), known=round(float(v[known].mean()), 3) if known.any() else None, strange=round(float(v[~known].mean()), 3) if (~known).any() else None)
        if a in D:
            c = [D[a][s["id"]] for s in S]; q.update(arrived=int(sum(v == 1)), failed=int(sum(v == 0)), helped=c.count("help"), over=c.count("over"), around=c.count("around"))
        out["arms"][a] = q
    A = list(D)
    for i, a in enumerate(A):
        for b in A[i + 1:]:
            x = V[a] - V[b]; out["diff"][f"{a} - {b}"] = dict(mean=round(float(x.mean()), 3), ci=boot(x), better=int((x > 0).sum()), worse=int((x < 0).sum()), known=round(float(x[known].mean()), 3) if known.any() else None, strange=round(float(x[~known].mean()), 3) if (~known).any() else None)
    return out


if __name__ == "__main__":
    m, S = sys.argv[1], json.load(open(sys.argv[2]))
    if m == "maps":
        print("\n".join(mapline(s) for s in S))
    elif m == "reports":
        for s in S:
            print(mapline(s)); print(table(load(s, sys.argv[3], "probe")["report"]))
    elif m == "rules":                                                    # 兩種規則的選擇，寫成決策檔
        D = {"rule_report": {s["id"]: rule(s, features(load(s, sys.argv[3], "probe")["report"])) for s in S}, "rule_map": {s["id"]: rule(s, None) for s in S}}
        json.dump(D, open(sys.argv[4], "w"), indent=0)
    else:
        r = score(S, sys.argv[3], json.load(open(sys.argv[4]))); json.dump(r, open(sys.argv[5], "w"), ensure_ascii=False, indent=1); print(json.dumps(r, indent=1))
