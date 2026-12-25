# -*- coding: utf-8 -*-
"""把 results/ 的數字填進頁面：python3 build_chaos.py <輸出資料夾>（資料夾裡要先有 export.py 產生的 data/）。"""
import json, os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RES = f"{HERE}/../sim/chaos/results"; R = [r for f in ("main", "copies", "dead", "guided", "regrow", "babble") if os.path.exists(f"{RES}/{f}.json") for r in json.load(open(f"{RES}/{f}.json"))]


def n(kind, know, copies=1, dead=0., regrow=False):
    v = [r for r in R if (r["kind"], r["know"], r["copies"], r["dead"], r["regrow"]) == (kind, know, copies, dead, regrow)]; return sum(bool(r.get("ok")) for r in v), len(v), float(np.median([r["rms"] for r in v])) if v else 0.


def cell(*a, **k): x, t, m = n(*a, **k); return f"<td{'' if x >= 10 else ' class=no'}>{x}/{t}，{m:.1f}°</td>"


moved = int(np.median([(np.array(json.load(open(f"{RES}/grown_{s}.json"))["gen"]) > 0).sum() for s in range(700, 712)])); f = n("full", "true"); rg = n("full", "true", regrow=True); c3 = n("full", "true", 3); c2 = n("full", "true", 2)
rows = [("人体原样", ("human",), {}), ("半乱：附着点随机挪动", ("half",), {}), ("全乱：骨头上随便挂", ("full",), {}), ("全乱，再试错重长", ("full",), dict(regrow=True))]
SCENES = dict(human=["人体原样", "416 块肌肉换成 416 个电机，走线和真人一样。肩、肘、腕、躯干、髋、膝、踝同时各动各的，跟得上目标虚影。"],
    full=["全乱", "每根线仍连着原来那几块骨头，但挂在骨头的哪个位置完全随机。有些关节没有线能把它拉回来，再好的控制也救不了。"],
    regrow=["全乱，再试错重长", f"绿色的电机是换过位置的。从同一个全乱的身体出发，哪里拉不动，就让帮不上忙的线随机换个位置，变好就留下。没有参考人体的走线。"],
    learn=["看它自己学", "半乱的身体，不知道哪根线管哪个关节。前 25 秒只是乱拉，之后边够目标边修正。画面加速 6 倍。"], learned=["学完之后", "同一个半乱的身体，用自己摸索出来的走线去控制。大致跟得上，但误差约 5°，没有达标。"])
BODY = f'''<section><h2>可以乱，但不能完全听天由命</h2><div class="s"><div><b>{f[0]} / {f[1]}</b><p>完全随机地挂 416 根线，{f[1]} 种乱法没有一种达标。主要卡在力学：有些关节根本没有足够的力。</p></div><div><b>{rg[0]} / {rg[1]}</b><p>乱挂之后试错重长，中位数换掉 {moved} 根线，多数身体达标，样子仍然是乱的。事先定的门槛是 10 种，所以还差一种。</p></div><div><b>{c3[0]} / {c3[1]}</b><p>不挑不换，只把电机加到 3 倍、总出力不变。加到 2 倍是 {c2[0]} / {c2[1]}。</p></div></div></section>
<section><h2>各种排布的达标次数和误差</h2><div class="scroll"><table><thead><tr><th>排布</th><th>知道走线</th><th>有人扶着学 40 秒</th><th>自己乱动学 100 秒</th></tr></thead><tbody>{"".join(f"<tr><td>{t}</td>{cell(*k, 'true', **kw)}{cell(*k, 'guided', **kw)}{cell(*k, 'babble', **kw)}</tr>" for t, k, kw in rows)}</tbody></table></div><p>每格是 12 种乱法里达标的次数，和误差中位数。达标指 31 个身体关节的误差均方根不超过 3°，最差的关节不超过 9°。标准在正式测试前写定；“有人扶着学”和“试错重长”是后来加做的。</p></section>
<section><h2>随机坏掉一批电机</h2><div class="scroll"><table><thead><tr><th>坏掉</th><th>人体原样</th><th>全乱，再试错重长</th></tr></thead><tbody>{"".join(f"<tr><td>{int(d * 100)}%</td>{cell('human', 'true', dead=d)}{cell('full', 'true', dead=d, regrow=True)}</tr>" for d in (0., .05, .1, .2, .3))}</tbody></table></div><p>控制器知道坏的是哪些。</p><p>手指不算在标准里：人体手指本来就没有足够的肌肉让每个关节独立双向出力。骨盆固定在空中，不包含站立、碰撞和电机发热。全部是仿真，电机、线和摩擦的参数都是假设值。骨架与肌肉走线来自 MyoSim（Apache 2.0）。</p></section>'''
if __name__ == "__main__":
    out = sys.argv[1]; have = {k: v for k, v in SCENES.items() if os.path.exists(f"{out}/data/{k}.json")}; s = open(f"{HERE}/chaos/index.html").read().replace("__H1__", "416 个电机乱排成一个人，要试错重长才动得了").replace("__BODY__", BODY).replace("__SCENES__", json.dumps(have, ensure_ascii=False)); open(f"{out}/index.html", "w").write(s); shutil.copy(f"{HERE}/chaos/body.js", out); os.makedirs(f"{out}/vendor", exist_ok=True)
    for f_ in os.listdir(f"{HERE}/vendor"): shutil.copy(f"{HERE}/vendor/{f_}", f"{out}/vendor/")
    print(rg, f, c2, c3, moved)
