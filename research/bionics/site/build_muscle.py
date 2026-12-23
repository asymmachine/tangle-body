# -*- coding: utf-8 -*-
"""第 16 章「肌骨四足 × 大模型在環」頁面：python build_muscle.py <site_dir>
讀 sim/muscle/results/*.json 與 sim/muscle/runs/llm/run.json 算出表和圖，套進 muscle_text.{zh,en}.html。
回放資料由 sim/muscle/export.py、fem_walk.py 寫到 <site_dir>/data/muscle/。"""
import collections, html, json, os, re, shutil, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); SITE = sys.argv[1]; SIM = os.path.join(HERE, "../sim/muscle")
URL = "https://asymmachine.github.io/tangle-body/"; DATE = "2026-12-23"
J = lambda n: json.load(open(os.path.join(SIM, "results", n + ".json")))
PUSH, ENERGY, DELAY, ABL, INJ, DROP, MAP, FEM, REPLAY, SCRIPT, STRAIN = (J(n) for n in ("push", "energy", "delay", "delay_ablation", "injury", "drop", "map", "fem_walk", "replay", "script_muscle_hybrid_motor", "strain"))
RUN = json.load(open(os.path.join(SIM, "runs/llm/run.json"))); D = RUN["decisions"]; LLM_SEED = 2376230914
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
    g = collections.defaultdict(list)
    for x in SCRIPT:
        g[x["kind"], x["delay"], x["seed"] == LLM_SEED].append(x["done"] == "success")
    P["script"] = table(T(["身體", "決策晚到", "另外 6 個場地", "大模型走的那個場地"], ["body", "decision late by", "six other worlds", "the world the LLM walked"]), [[N(k), f"{d:g} s", frac(g[k, d, False]), frac(g[k, d, True])] for k, d in (("muscle", 0.), ("hybrid", 0.), ("motor", 0.), ("motor", 1.), ("motor", 2.), ("motor", 4.))],
                        T("手寫導航程式的成功次數。它直接讀所有立柱的位置，每 0.5 秒決定一次。電機身體沒有肌肉可以受傷，所以它的 0 秒那一列少了一道難題。", "Successes of a hand-written navigator that reads every pillar position directly and decides every 0.5 s. The motor body has no muscle to injure, so it faces one hazard fewer."))
    R = {x["tag"] if x["tag"] != "shifted" else x["delay"]: x for x in REPLAY}; o = R["as recorded"]; q = R["no per-muscle drive"]; P["drive_roll"] = f"{o['roll_pitch_max']}"; P["nodrive_roll"] = f"{q['roll_pitch_max']}"; P["nodrive_t"] = f"{q['t']:.1f}"
    P["strain"] = table([T("肌肉", "muscle")] + list(STRAIN[0]["muscles"]), [[T("肌束應變幅度", "fascicle strain range")] + [f"{100 * v[0]:.0f}%" for v in STRAIN[0]["muscles"].values()], [T("尖峰力 / 最大等長力", "peak force / max isometric")] + [f"{100 * v[1]:.0f}%" for v in STRAIN[0]["muscles"].values()]], T("全肌肉身體以 0.35 m/s 小跑，四條腿取最大。", "All-muscle body trotting at 0.35 m/s, largest of the four legs."))
    see = [x["latency_s"] for x in D if x["latency_s"] >= 1]; P["n_dec"] = str(len(D)); P["n_see"] = str(len(see)); P["n_blind"] = str(len(D) - len(see)); P["lat_med"] = f"{st.median(see):.1f}"; P["lat_max"] = f"{max(see):.0f}"; P["t_end"] = f"{RUN['t_end']:.1f}"
    w = RUN["world"]; P["inj_loss"] = f"{w['inj']['loss']:.0%}"; P["inj_t"] = f"{w['inj']['t']:.1f}"; P["push_f"] = f"{abs(w['push']['fy']):.0f}"; P["push_t"] = f"{w['push']['t']:.1f}"
    pick = [i for i, x in enumerate(D) if round(x["t"], 1) in (9.1, 11.1, 12.1, 18.6)]
    en = json.load(open(os.path.join(HERE, "muscle_notes_en.json")))
    P["log"] = "".join(f'<div class="card"><p class="meta">t = {D[i]["t"]:.1f} s</p><p>{html.escape(en[str(round(D[i]["t"], 1))] if z else D[i]["note"])}</p><pre>{html.escape(json.dumps(D[i]["cmd"]))}</pre></div>' for i in pick)
    return P


def page(z):
    zh = z == 0; pre = "../" if zh else "../../"; src = open(os.path.join(HERE, f"muscle_text.{'zh' if zh else 'en'}.html")).read(); meta, body = src.split("\n---\n", 1); M = dict(l.split(": ", 1) for l in meta.strip().splitlines()); P = parts(z); P["pre"] = pre
    body = re.sub(r"\{\{(\w+)\}\}", lambda m: P[m.group(1)], body); e = html.escape; canon = URL + ("muscle/" if zh else "en/muscle/"); og = URL + "media/muscle-og.jpg"
    ld = json.dumps({"@context": "https://schema.org", "@graph": [{"@type": "ScholarlyArticle", "headline": M["title"], "inLanguage": "zh-Hant" if zh else "en", "datePublished": DATE, "dateModified": DATE, "description": M["desc"], "url": canon, "image": og, "author": {"@type": "Organization", "name": "expCEO", "url": "https://github.com/expceo"},
                     "isPartOf": {"@type": "CreativeWorkSeries", "name": "新時代仿生學 / New-era Bionics"}, "keywords": "musculoskeletal simulation, artificial muscle, motor unit recruitment, LLM in the loop, quadruped, MuJoCo, finite element muscle", "license": "https://creativecommons.org/licenses/by/4.0/"}]}, ensure_ascii=False)
    nav = (f'<nav><a href="#route">路線判斷</a><a href="#llm">大模型在環</a><a href="#compare">對比</a><a href="#limits">限制</a><a href="{pre}">第 14 章</a><a href="{pre}dog/">第 15 章</a><a href="{pre}en/muscle/">English</a></nav>' if zh else
           f'<nav><a href="#route">Verdict</a><a href="#llm">LLM in the loop</a><a href="#compare">Comparison</a><a href="#limits">Limits</a><a href="{pre}en/">Ch. 14</a><a href="{pre}en/dog/">Ch. 15</a><a href="{pre}muscle/">繁體中文</a></nav>')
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


SC = [("llm_hybrid", "大模型在環", "LLM in the loop", "混合身體：髖用電機，膝踝用肌肉。Claude 每 0.5 秒模擬時間發一次指令。", "Hybrid body: motors at the hips, muscles at knee and ankle. Claude issues a command every 0.5 s of simulated time."),
      ("script_muscle", "全肌肉", "All muscle", "同一個場地，44 塊肌肉、1,408 條肌束，由手寫導航程式帶路。", "Same world with 44 muscles and 1,408 fascicles, steered by the hand-written navigator."),
      ("script_motor", "全電機", "All motor", "同一個場地，16 個電機，由手寫導航程式帶路。", "Same world with 16 motors, steered by the hand-written navigator."),
      ("fem_muscle", "一塊肌肉的體積模型", "One muscle, volumetric", "右後腿膝伸肌的一個步態週期，0.1 倍速。", "The right-rear knee extensor over one stride, 0.1× speed.")]
json.dump(dict(scenes=[dict(file=a, label=b, label_en=c, sub=d, sub_en=f) for a, b, c, d, f in SC]), open(os.path.join(SITE, "data/muscle/index.json"), "w"), ensure_ascii=False)
for z, p in ((0, "muscle/index.html"), (1, "en/muscle/index.html")):
    os.makedirs(os.path.dirname(os.path.join(SITE, p)), exist_ok=True); open(os.path.join(SITE, p), "w").write(page(z))
for a in ("muscle_viewer.js", "muscle.css"):
    shutil.copy(os.path.join(HERE, "assets", a), os.path.join(SITE, "assets", a))
print("built muscle pages")
