# -*- coding: utf-8 -*-
"""第 16 章「肌骨四足 × 大模型在環」頁面：python build_muscle.py <site_dir>
讀 sim/muscle/results/*.json 與 sim/muscle/runs/live_*/run.json 算出表和圖，套進 muscle_text.{zh,en}.html。
回放資料由 sim/muscle/export.py、fem_walk.py 寫到 <site_dir>/data/muscle/。"""
import collections, html, json, os, re, shutil, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); SITE = sys.argv[1]; SIM = os.path.join(HERE, "../sim/muscle")
URL = "https://asymmachine.github.io/tangle-body/"; DATE = "2026-12-23"
J = lambda n: json.load(open(os.path.join(SIM, "results", n + ".json")))
PUSH, ENERGY, DELAY, ABL, INJ, DROP, MAP, FEM, SCRIPT, STRAIN, ADAPT = (J(n) for n in ("push", "energy", "delay", "delay_ablation", "injury", "drop", "map", "fem_walk", "script_muscle_hybrid_motor", "strain", "adapt"))
DEPOT = J("depot_motor") + J("depot_hybrid") + J("depot_muscle")
AGAIN = {(x["name"], x["adapt"]): x for x in J("depot_again")}
WHY = J("depot_why"); ENDURE = J("endure")
LIVE = {k: json.load(open(os.path.join(SIM, f"runs/live_{k}/run.json"))) for k in ("hybrid", "muscle", "motor")}
KIND = dict(muscle=("全肌肉", "all muscle"), hybrid=("混合", "hybrid"), motor=("全電機", "all motor"))
COL = dict(muscle="#ff7a59", hybrid="#ffd166", motor="#38d6e8"); up = lambda x: x["fell"] is None and (x.get("vx") is None or x["speed"] >= .7 * x["vx"])   # 沒倒，而且有指令速度的七成（趴著不動不算）


def table(head, rows, cap=""):
    return ('<div class="tw"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
            + "</tbody></table></div>" + (f'<p class="meta">{cap}</p>' if cap else ""))


def frac(v):
    c = "good" if all(v) else "bad" if sum(v) * 2 <= len(v) else ""
    return f'<span class="{c}">{sum(v)}/{len(v)}</span>'


def group(rows, key):
    g = collections.defaultdict(list)
    for x in rows:
        g[key(x)].append(up(x) if "fell" in x else x["done"] == "success")
    return g


def svg(body, w, h, label):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}">{body}</svg>'


def fig(s, cap, legend=()):
    return f'<figure class="chart">{s}' + ('<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{n}</span>' for n, c in legend) + "</div>" if legend else "") + f"<figcaption>{cap}</figcaption></figure>"


def parts(z):
    """z：0 中文、1 英文。回傳所有佔位符。"""
    T = lambda a, b: (a, b)[z]; N = lambda k: KIND[k][z]; P = {}
    g = group(PUSH, lambda x: (x["kind"], abs(x["opts"]["push"]))); Fs = sorted({k[1] for k in g})
    P["push"] = table([T("身體", "body")] + [f"{f} N" for f in Fs], [[N(k)] + [frac(g[k, f]) for f in Fs] for k in KIND], T("以 0.3 m/s 走路時側推 0.15 秒，之後還在走的次數（左右各兩個時刻）。「還在走」指沒倒，而且平均速度有指令的七成；以下各表相同。", "Runs still walking after a 0.15 s side push at 0.3 m/s (two timings, both sides). “Still walking” means upright and averaging at least 70% of the commanded speed, here and in the tables below."))
    rows = []
    for k in KIND:
        for v in (None, .2, .4, .6):
            x = [e for e in ENERGY if e["kind"] == k and e["vx"] == v]; ok = [e for e in x if e["fell"] is None]
            if not ok:
                rows.append([N(k), f"{v}", f'<span class="bad">{T("跌倒", "fell")}</span>'] + ["–"] * 4); continue
            m = lambda n: st.mean(e[n] for e in ok); sp = m("speed"); tot = m("P_metabolic") + m("P_motor")
            rows.append([N(k), T("站立", "stand") if v is None else f"{v}", f"{abs(sp):.2f}", f"{m('P_metabolic'):.1f}", f"{m('P_motor'):.1f}", f"{m('P_mech_muscle') + m('P_mech_motor'):.1f}", "–" if v is None else f"{tot / (ok[0]['mass'] * 9.81 * sp):.2f}"])
    P["energy"] = table(T(["身體", "指令 m/s", "實際 m/s", "肌肉代謝 W", "電機輸入 W", "正機械功 W", "運輸成本"], ["body", "command m/s", "actual m/s", "muscle metabolic W", "motor electrical W", "positive mech. W", "cost of transport"]), rows)
    em = [e for e in ENERGY if e["kind"] == "muscle" and e["vx"] == .4]; eo = [e for e in ENERGY if e["kind"] == "motor" and e["vx"] == .4]; mech = st.mean(e["P_mech_muscle"] for e in em); elec = st.mean(e["P_motor"] for e in eo)
    P["mech"] = f"{mech:.0f}"; P["elec"] = f"{elec:.0f}"; P["breakeven"] = f"{100 * mech / elec:.0f}"; P["eta_sim"] = f"{100 * mech / st.mean(e['P_metabolic'] for e in em):.0f}"
    P["tcp_w"] = f"{mech / .02:,.0f}"; P["sma_w"] = f"{mech / .10:,.0f}"
    g = group(DELAY, lambda x: (x["kind"], x["opts"].get("motor_delay", x["opts"].get("d_eff")))); a = group(ABL, lambda x: (x["kind"], x["opts"].get("gains", ""), x["opts"].get("motor_delay", x["opts"].get("d_eff")))); ts = (.001, .004, .008, .012, .016, .024, .032); f = lambda d, *k: frac(d[k]) if k in d else "–"
    P["delay"] = table([T("單程延遲", "one-way delay")] + [f"{t * 1e3:.0f} ms" for t in ts],
                       [[T("全肌肉", "all muscle")] + [f(g, "muscle", t) for t in ts], [T("全肌肉，關掉前向預測", "all muscle, prediction off")] + [f(a, "muscle", "", t) for t in ts], [T("全電機", "all motor")] + [f(g, "motor", t) for t in ts],
                        [T("全電機，加同樣的前向預測", "all motor, same prediction added")] + [f(a, "motor", "", t) for t in ts], [T("全電機，加預測、改用肌肉版增益", "all motor, prediction and the muscle body's gains")] + [f(a, "motor", "muscle", t) for t in ts]],
                       T("走路時再加 12 N 側推，之後還在走的次數。– 是沒跑。", "Runs still walking after an added 12 N side push. – means not run."))
    rows = []
    for q in (.5, .8, 1.):
        r = [f"{q:.0%}"]
        for k in ("muscle", "hybrid"):
            for m in ("VAS", "SOL", "GAS"):
                r.append(frac([up(x) for x in INJ if x["kind"] == k and x["opts"]["weak"][1] == q and x["opts"]["weak"][0].endswith(m)]))
        for j in ("knee", "ankle"):
            r.append(frac([up(x) for x in INJ if x["kind"] == "motor" and x["opts"]["torque_loss"][1:] == [j, q]]))
        rows.append(r)
    P["injury"] = table([T("失去", "lost")] + [f"{N(k)} {m}" for k in ("muscle", "hybrid") for m in ("VAS", "SOL", "GAS")] + T(["電機 膝", "電機 踝"], ["motor knee", "motor ankle"]), rows, T("左前與右後腿各一次。VAS 是膝伸肌，SOL 和 GAS 是踝伸肌。電機版是同一關節少掉同樣比例的力矩上限。", "One run each on the left-front and right-rear leg. VAS extends the knee; SOL and GAS extend the ankle. For the motor body the same share of that joint's torque limit is removed."))
    b = ""; H = 210; mx = 40; w = 34
    for i in range(5):
        y = 20 + H * i / 4; b += f'<line x1="44" x2="630" y1="{y}" y2="{y}" stroke="#252d38"/><text x="38" y="{y + 4}" text-anchor="end">{mx * (4 - i) // 4}</text>'
    for i, h in enumerate((.05, .1, .2, .3)):
        for j, k in enumerate(KIND):
            v = [x for x in DROP if x["kind"] == k and x["h"] == h][0]["peak_acc_g"]; x0 = 66 + i * 146 + j * (w + 5); b += f'<rect x="{x0}" y="{20 + H * (1 - v / mx):.1f}" width="{w}" height="{H * v / mx:.1f}" rx="2" fill="{COL[k]}"/><text x="{x0 + w / 2}" y="{16 + H * (1 - v / mx):.1f}" text-anchor="middle" style="fill:#e9edf2">{v:.0f}</text>'
        b += f'<text x="{66 + i * 146 + 56}" y="{H + 42}" text-anchor="middle">{h * 100:.0f} cm</text>'
    P["drop"] = fig(svg(b, 640, 262, T("落地衝擊", "landing shock")), T("從不同高度掉下時軀幹的瞬時加速度尖峰（g，模擬步長 0.5 ms）。越低越好。", "Peak instantaneous trunk acceleration when dropped (g, 0.5 ms steps). Lower is better."), [(N(k), COL[k]) for k in KIND])
    m = collections.Counter()
    for x in MAP:
        m[x["tech"]["sigma"], x["tech"]["T"]] += up(x)
    S = sorted({k[0] for k in m}, reverse=True); Tt = sorted({k[1] for k in m}); C = ("#5a2430", "#8a6a2a", "#1f7a55"); b = ""
    for i, s in enumerate(S):
        b += f'<text x="92" y="{42 + i * 36}" text-anchor="end">×{s:g}</text>'
        for j, t in enumerate(Tt):
            b += f'<rect x="{102 + j * 66}" y="{20 + i * 36}" width="62" height="32" rx="3" fill="{C[m[s, t]]}"/><text x="{133 + j * 66}" y="{41 + i * 36}" text-anchor="middle" style="fill:#e9edf2">{m[s, t]}/2</text>'
    b += "".join(f'<text x="{133 + j * 66}" y="{36 * len(S) + 38}" text-anchor="middle">×{t:g}</text>' for j, t in enumerate(Tt)) + f'<text x="{102 + 33 * len(Tt)}" y="{36 * len(S) + 58}" text-anchor="middle">{T("收縮時間（相對生物肌肉，×1 = 18–45 ms）", "contraction time relative to muscle (×1 = 18–45 ms)")}</text><text x="4" y="12">{T("單位面積力（×1 = 0.3 MPa）", "force per area (×1 = 0.3 MPa)")}</text>'
    P["map"] = fig(svg(b, 640, 36 * len(S) + 66, T("材料可行區", "feasible materials")), T("把肌肉換成更弱或更慢的材料，指令 0.3 m/s、4 秒後還在走的次數。控制器知道材料的速度，但沒有為每種材料重新調參。", "Swapping in weaker or slower material: runs still walking after 4 s at a 0.3 m/s command. The controller knows the material's speed but was not re-tuned for each one."))
    n = len(FEM["t"]); mx = 500; X = lambda i: 44 + 586 * i / (n - 1); Y = lambda v: 230 - 210 * v / mx
    b = "".join(f'<line x1="44" x2="630" y1="{Y(v)}" y2="{Y(v)}" stroke="#252d38"/><text x="38" y="{Y(v) + 4}" text-anchor="end">{v}</text>' for v in (0, 125, 250, 375, 500)) + "".join(f'<text x="{X(i)}" y="250" text-anchor="middle">{i} ms</text>' for i in range(0, n, 100))
    for s, c in (("F_line", "#9aa6b4"), ("F_fem", "#ff7a59")):
        b += f'<polyline fill="none" stroke="{c}" stroke-width="2" points="' + " ".join(f"{X(i):.1f},{Y(FEM[s][i]):.1f}" for i in range(0, n, 2)) + '"/>'
    P["fem"] = fig(svg(b, 640, 258, T("肌腱力", "tendon force")), T("右後腿膝伸肌在一個步態週期裡的肌腱力（N）。", "Tendon force of the right-rear knee extensor over one stride (N)."), [(T("體積有限元", "volumetric finite elements"), "#ff7a59"), (T("全身模擬用的線段肌束", "line fascicles used in the full body"), "#9aa6b4")])
    P["fem_diff"] = f"{100 * (1 - FEM['peak_fem'] / FEM['peak_line']):.0f}"; P["fem_mean"] = f"{100 * (1 - FEM['mean_fem'] / FEM['mean_line']):.0f}"; P["fem_corr"] = f"{FEM['corr']:.3f}"; P["fem_el"] = f"{FEM['elements']:,}"; P["fem_dof"] = f"{FEM['dof']:,}"; P["fem_wall"] = f"{FEM['wall_s'] / 60:.0f}"
    ok = lambda k: [x["done"] == "success" for x in SCRIPT if x["kind"] == k and x["delay"] == 0]; P["fix_h"] = str(sum(ok("hybrid"))); P["fix_m"] = str(sum(ok("muscle")))
    hy = [e for e in ENERGY if e["kind"] == "hybrid" and e["vx"] == .4]; P["hyb_mot"] = f"{st.mean(e['P_motor'] for e in hy):.0f}"
    pu = lambda k: frac([up(x) for x in PUSH if x["kind"] == k and abs(x["opts"]["push"]) == 50]); v6 = lambda k: f"{st.mean(e['speed'] for e in ENERGY if e['kind'] == k and e['vx'] == .6):.2f}"; dr = lambda k: f"{[x for x in DROP if x['kind'] == k and x['h'] == .1][0]['peak_acc_g']:.0f} g"
    dp = lambda k, **q: [x["done"] == "success" for x in DEPOT if x["kind"] == k and all(x[a] == b for a, b in q.items())]
    P["route"] = table(T(["比什麼", "全電機", "混合", "全肌肉"], ["Question", "all motor", "hybrid", "all muscle"]), [
        [T("三個信標的場地，途中一塊肌肉受傷", "three-beacon course, one muscle injured on the way")] + [frac(ok(k)) for k in ("motor", "hybrid", "muscle")],
        [T("六個站的場地，同樣有受傷和側推", "six-station world, same injury and side push")] + [frac(dp("motor", lag=4., radio=True))] + [frac(dp(k, adapt=False)) for k in ("hybrid", "muscle")],
        [T("同上，脊髓會學哪塊肌肉壞了", "same, spinal cord learns which muscle is damaged"), "–"] + [frac(dp(k, adapt=True)) for k in ("hybrid", "muscle")],
        [T("50 N 側推", "50 N side push")] + [pu(k) for k in ("motor", "hybrid", "muscle")],
        [T("指令 0.6 m/s 時的實際速度", "actual speed at a 0.6 m/s command")] + [f"{v6(k)} m/s" for k in ("motor", "hybrid", "muscle")],
        [T("10 cm 落地衝擊", "shock from a 10 cm drop")] + [dr(k) for k in ("motor", "hybrid", "muscle")],
        [T("扛得住的單程延遲", "one-way delay tolerated"), T("4 ms", "4 ms"), T("沒有測", "not tested"), "24 ms"]],
        T(f"電機身體沒有肌肉可以受傷，所以前兩列它少一道難題。人工肌肉的總效率要到 {P['breakeven']}% 左右，全肌肉身體的能耗才和全電機打平。", f"The motor body has no muscle to injure, so it faces one hazard fewer in the first two rows. The all-muscle body breaks even with the all-motor one on energy at about {P['breakeven']}% total muscle efficiency."))
    lat = [d["latency_s"] for r in LIVE.values() for d in r["decisions"]]; P["live_med"] = f"{st.median(lat):.1f}"
    res = lambda r: f'<span class="good">{T("對接成功", "docked")}</span>' if r["done"] == "success" else f'<span class="bad">{T("跌倒", "fell")}</span>'
    P["live"] = table(T(["身體", "結果", "模擬時間", "決策次數", "每次思考（秒）", "讀了幾塊牌子", "受傷的肌肉"], ["body", "result", "simulated time", "decisions", "thinking per decision (s)", "signs read", "injured muscle"]),
                      [[N(k), res(r), f"{r['t_end']:.1f} s", len(r["decisions"]), " · ".join(f"{d['latency_s']:.1f}" for d in r["decisions"]), f"{len(AGAIN[f'live_{k}', False]['read'])}/6", "–" if k == "motor" else f"{r['world']['inj']['leg']}.{r['world']['inj']['mus']} −{r['world']['inj']['loss']:.0%}"] for k, r in LIVE.items()], T("三趟的場地各不相同。", "The three worlds are different."))
    en = json.load(open(os.path.join(HERE, "muscle_notes_en.json"))); D = LIVE["hybrid"]["decisions"]
    P["livelog"] = "".join(f'<div class="card"><p class="meta">t = {d["t"]:.1f} s · {T("想了", "thought for")} {d["latency_s"]:.1f} {T("秒", "s")}</p><p>{html.escape(en[i] if z else d["note"])}</p><pre>{html.escape(json.dumps(d["cmd"], ensure_ascii=False))}</pre></div>' for i, d in enumerate(D))
    P["lag15"] = "/".join(map(str, (sum(dp("motor", lag=15., radio=True)), len(dp("motor", lag=15., radio=True))))).replace("/", " / "); md = lambda l: st.median(x["t"] for x in DEPOT if x["kind"] == "motor" and x["lag"] == l and x["radio"] and x["done"] == "success")
    P["lag"] = table([T("每次決策晚", "each decision late by")] + [f"{l:g} s" for l in (0., 4., 15., 40.)], [[T("走完的場地", "worlds finished")] + [frac(dp("motor", lag=l, radio=True)) for l in (0., 4., 15., 40.)], [T("成功時的用時中位數", "median time when successful")] + [f"{md(l):.0f} s" for l in (0., 4., 15., 40.)]],
                     T("全電機身體，由規則解題器下目標，8 個場地。40 秒那三次失敗，都是機器人原地站著等第一條指令時被側推，推完約 1 秒倒地：站著不動時它不會跨步。", "All-motor body, goals from the rule solver, 8 worlds. The three failures at 40 s all happened while the robot stood still waiting for its first instruction: it was pushed sideways and fell about 1 s later, because it does not step when standing."))
    nr = dp("motor", radio=False); P["noradio"] = f"{sum(nr)}/{len(nr)}"
    rows = []
    for k in ("muscle", "hybrid"):
        for m, q in (("VAS", .75), ("VAS", .9), ("SOL", .9)):
            r = [f"{N(k)} {m} −{q:.0%}"]
            for on in (False, True):
                x = [e for e in ADAPT if e["kind"] == k and e["loss"] == q and e["muscle"].endswith(m) and e["adapt"] == on]; r += [f"{sum(e['fell'] is None for e in x)}/{len(x)}", " · ".join(f"{e['tilt_peak']:.1f}°" for e in x)]
            r.append(" · ".join(f"{e['learned'].get(e['muscle'], 1):.0%}" for e in x) + T(f"（真值 {1 - q:.0%}）", f" (true {1 - q:.0%})")); rows.append(r)
    P["adapt"] = table(T(["受傷的肌肉", "不學：站住", "最大傾斜", "會學：站住", "最大傾斜", "學到的剩餘力量"], ["injured muscle", "no learning: upright", "peak tilt", "learning: upright", "peak tilt", "learned remaining force"]), rows, T("0.35 m/s 走之字路 14 秒，4 秒時受傷，6 秒時側推 20 N。左前腿和左後腿各一次。", "Zigzag at 0.35 m/s for 14 s, injury at 4 s, 20 N side push at 6 s. One run on the left-front leg and one on the left-hind leg."))
    sr = [v[0] for x in STRAIN if x["kind"] == "muscle" for v in x["muscles"].values()]; P["strain_rng"] = f"{100 * min(sr):.0f}–{100 * max(sr):.0f}%"
    P["hy_ad"] = frac(dp("hybrid", adapt=True)); P["mu_ad"] = frac(dp("muscle", adapt=True))
    wy = lambda i, f: [x["done"] == "success" for x in WHY if x["injury"] == i and x["fatigue"] == f]
    P["why"] = table(["", T("會疲勞", "with fatigue"), T("不會疲勞", "no fatigue")], [[T("中途受傷", "injured on the way"), frac(wy(True, True) or dp("muscle", adapt=False)), frac(wy(True, False))], [T("沒有受傷", "not injured"), frac(wy(False, True)), frac(wy(False, False))]],
                     T("全肌肉身體走完六個站再對接的次數。左上格取自前面的測試，由規則解題器帶路；另外三格直接給答案。", "All-muscle runs that visited six stations and docked. The top-left cell comes from the earlier test, guided by the rule solver; the other three were given the answer."))
    rows = []
    for e in ENDURE:
        L = e["log"]; q = L[-1][3]; w = min(range(len(q)), key=q.__getitem__) if q else None; sp = lambda t: next((f"{x[1]:.2f}" for x in L if abs(x[0] - t) < .3), "–")
        rows.append([N(e["kind"]) + ("" if e["fatigue"] else T("，不會疲勞", ", no fatigue")), f'<span class="good">{T("走滿 180 秒", "full 180 s")}</span>' if e["fell"] is None else f'<span class="bad">{e["fell"]:.0f} s</span>', sp(20.), sp(60.), sp(180.), f"{e['muscles'][w]} {q[w]:.0%}" if q and e["fatigue"] else "–"])
    P["endure"] = table(T(["身體", "撐了多久", "20 秒時速度", "60 秒時速度", "180 秒時速度", "最累的肌肉還剩"], ["body", "lasted", "speed at 20 s", "speed at 60 s", "speed at 180 s", "most tired muscle, force left"]), rows, T("指令 0.35 m/s 加緩慢轉彎，每種一次。速度單位 m/s。", "0.35 m/s command with a slow turn, one run each. Speeds in m/s."))
    P["adapt_text"] = re.sub(r"\{\{(\w+)\}\}", lambda m: P[m.group(1)], open(os.path.join(HERE, f"muscle_adapt.{T('zh', 'en')}.html")).read())
    P["strain"] = table([T("肌肉", "muscle")] + list(STRAIN[0]["muscles"]), [[T("肌束應變幅度", "fascicle strain range")] + [f"{100 * v[0]:.0f}%" for v in STRAIN[0]["muscles"].values()], [T("尖峰力 / 最大等長力", "peak force / max isometric")] + [f"{100 * v[1]:.0f}%" for v in STRAIN[0]["muscles"].values()]], T("全肌肉身體以 0.35 m/s 小跑，四條腿取最大。", "All-muscle body trotting at 0.35 m/s, largest of the four legs."))
    return P


def page(z):
    zh = z == 0; pre = "../" if zh else "../../"; src = open(os.path.join(HERE, f"muscle_text.{'zh' if zh else 'en'}.html")).read(); meta, body = src.split("\n---\n", 1); M = dict(l.split(": ", 1) for l in meta.strip().splitlines()); P = parts(z); P["pre"] = pre
    body = re.sub(r"\{\{(\w+)\}\}", lambda m: P[m.group(1)], body); e = html.escape; canon = URL + ("muscle/" if zh else "en/muscle/"); og = URL + "media/muscle-og.jpg"
    ld = json.dumps({"@context": "https://schema.org", "@graph": [{"@type": "ScholarlyArticle", "headline": M["title"], "inLanguage": "zh-Hant" if zh else "en", "datePublished": DATE, "dateModified": DATE, "description": M["desc"], "url": canon, "image": og, "author": {"@type": "Organization", "name": "expCEO", "url": "https://github.com/expceo"},
                     "isPartOf": {"@type": "CreativeWorkSeries", "name": "新時代仿生學 / New-era Bionics"}, "keywords": "musculoskeletal simulation, artificial muscle, motor unit recruitment, LLM in the loop, quadruped, MuJoCo, finite element muscle", "license": "https://creativecommons.org/licenses/by/4.0/"}]}, ensure_ascii=False)
    nav = (f'<nav><a href="#route">路線判斷</a><a href="#llm">大模型在環</a><a href="#fatigue">疲勞</a><a href="#compare">對比</a><a href="#limits">限制</a><a href="{pre}">第 14 章</a><a href="{pre}dog/">第 15 章</a><a href="{pre}en/muscle/">English</a></nav>' if zh else
           f'<nav><a href="#route">Verdict</a><a href="#llm">LLM in the loop</a><a href="#fatigue">Fatigue</a><a href="#compare">Comparison</a><a href="#limits">Limits</a><a href="{pre}en/">Ch. 14</a><a href="{pre}en/dog/">Ch. 15</a><a href="{pre}muscle/">繁體中文</a></nav>')
    return f"""<!DOCTYPE html>
<html lang="{'zh-Hant' if zh else 'en'}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(M['title'])} · Tangle Body</title>
<meta name="description" content="{e(M['desc'])}">
<link rel="canonical" href="{canon}">
<link rel="alternate" hreflang="zh-Hant" href="{URL}muscle/">
<link rel="alternate" hreflang="en" href="{URL}en/muscle/">
<link rel="alternate" hreflang="x-default" href="{URL}en/muscle/">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Tangle Body · expCEO">
<meta property="og:title" content="{e(M['title'])}">
<meta property="og:description" content="{e(M['desc'])}">
<meta property="og:url" content="{canon}">
<meta property="og:image" content="{og}">
<meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">
<meta property="article:published_time" content="{DATE}">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="{pre}favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="{pre}assets/site.css">
<link rel="stylesheet" href="{pre}assets/muscle.css">
<script type="importmap">{{"imports":{{"three":"{pre}vendor/three.module.min.js","three/addons/":"{pre}vendor/"}}}}</script>
<script type="application/ld+json">{ld}</script>
</head>
<body>
<header class="site"><a class="brand" href="{pre if zh else pre + 'en/'}">纏繞體 Tangle Body</a>
{nav}</header>
<main>
<article>
{body}
</article>
</main>
<footer>
<p>纏繞體 Tangle Body · {'新時代仿生學開放研究筆記' if zh else 'New-era Bionics open research notes'} · <a href="https://github.com/asymmachine/tangle-body">GitHub</a></p>
<p>{'模擬、數據與文字以 CC BY 4.0 釋出，程式碼以 MIT 釋出。物理引擎：MuJoCo（Apache 2.0）。three.js 以 MIT 授權隨附。' if zh else 'Simulation, data and text under CC BY 4.0; code under MIT. Physics: MuJoCo (Apache 2.0). three.js ships under its MIT licence.'}</p>
</footer>
<script type="module">
import {{ mountMuscle }} from '{pre}assets/muscle_viewer.js';
window.api = await mountMuscle(document.getElementById('viewer'), {{ base: '{pre}data/muscle/', capture: new URLSearchParams(location.search).has('capture') }});
window.ready = 1;
</script>
</body>
</html>
"""


SC = [("live_hybrid", "Claude × 混合", "Claude × hybrid", "髖用電機，膝踝用肌肉。Claude 想多久，機器人就照舊目標走多久。", "Motors at the hips, muscles at knee and ankle. The robot keeps walking while Claude thinks."),
      ("live_muscle", "Claude × 全肌肉", "Claude × all muscle", "44 塊肌肉、1,408 條肌束。左後膝伸肌在 8.7 秒受傷，39.8 秒跌倒。", "44 muscles and 1,408 fascicles. The left-hind knee extensor is injured at 8.7 s; the robot falls at 39.8 s."),
      ("live_motor", "Claude × 全電機", "Claude × all motor", "16 個電機，沒有肌肉。", "16 motors and no muscle."),
      ("fem_muscle", "一塊肌肉的體積模型", "One muscle, volumetric", "右後腿膝伸肌的一個步態週期，0.1 倍速。", "The right-rear knee extensor over one stride, 0.1× speed.")]
json.dump(dict(scenes=[dict(file=a, label=b, label_en=c, sub=d, sub_en=f) for a, b, c, d, f in SC]), open(os.path.join(SITE, "data/muscle/index.json"), "w"), ensure_ascii=False)
for z, p in ((0, "muscle/index.html"), (1, "en/muscle/index.html")):
    os.makedirs(os.path.dirname(os.path.join(SITE, p)), exist_ok=True); open(os.path.join(SITE, p), "w").write(page(z))
for a in ("muscle_viewer.js", "muscle.css"):
    shutil.copy(os.path.join(HERE, "assets", a), os.path.join(SITE, "assets", a))
print("built muscle pages")
