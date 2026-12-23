# -*- coding: utf-8 -*-
"""把第 14 章的 summary.json 填進網頁模板：python build_site.py <site_dir>
讀 <site_dir>/data/summary.json，寫 <site_dir>/index.html、en/index.html、sitemap.xml、robots.txt、favicon.svg。"""
import json, os, sys, html, datetime

SITE = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(SITE, "data/summary.json")))
M = S["main_3b"]; M15 = S.get("main_1.5b")
DATE = "2026-12-10"
URL = "https://asymmachine.github.io/tangle-body/"
COL = dict(oracle="#c9d1db", closed="#ffd166", open="#38d6e8", none="#5b6675")


def row(n, mode, dmg, src=M):
    return next(r for r in src["table"] if r["n"] == n and r["mode"] == mode and r["damaged"] == dmg)


def body(n):
    return next(b for b in M["bodies"] if b["n"] == n)


def abl(R, dmg):
    return next(a for a in S["regions_ablation"] if a["n"] == 1000 and a["regions"] == R and a["damaged"] == dmg)


def f(x, d=2):
    return f"{x:.{d}f}"

# ---------------------------------------------------------------- 圖（內嵌 SVG）


def bar_chart(groups, series, labels, ymax, title, ylab):
    """groups: x 軸組名；series: [(名稱, 顏色, [值...])]"""
    W, H, L, B, T = 640, 300, 52, 40, 24
    gw = (W - L - 10) / len(groups); bw = gw * 0.8 / len(series)
    y = lambda v: T + (H - T - B) * (1 - min(v, ymax) / ymax)
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']
    for k in range(5):
        v = ymax * k / 4
        g.append(f'<line x1="{L}" x2="{W-10}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#252d38"/><text x="{L-6}" y="{y(v)+4:.1f}" text-anchor="end">{v:.2g}</text>')
    g.append(f'<text x="{L}" y="14">{html.escape(ylab)}</text>')
    for i, gr in enumerate(groups):
        x0 = L + gw * i + gw * 0.1
        for j, (nm, c, vals) in enumerate(series):
            v = vals[i]
            g.append(f'<rect x="{x0 + j*bw:.1f}" y="{y(v):.1f}" width="{bw-2:.1f}" height="{y(0)-y(v):.1f}" fill="{c}" rx="2"><title>{html.escape(nm)} {gr}: {v}</title></rect>')
            g.append(f'<text x="{x0 + j*bw + bw/2 - 1:.1f}" y="{y(v)-4:.1f}" text-anchor="middle" style="fill:#e9edf2;font-size:11px">{v:.2f}</text>')
        g.append(f'<text x="{L + gw*i + gw/2:.1f}" y="{H-14}" text-anchor="middle">{html.escape(gr)}</text>')
    g.append("</svg>")
    leg = "".join(f'<span><i style="background:{c}"></i>{html.escape(nm)}</span>' for nm, c, _ in series)
    return f'<figure class="chart">{"".join(g)}<div class="legend">{leg}</div><figcaption>{labels}</figcaption></figure>'


def line_chart(series, cut_at, title, ylab, xlab, ymax=None):
    W, H, L, B, T = 640, 300, 52, 36, 24
    n = len(series[0][2]); ymax = ymax or max(max(s[2]) for s in series) * 1.08
    x = lambda i: L + (W - L - 10) * i / (n - 1)
    y = lambda v: T + (H - T - B) * (1 - min(v, ymax) / ymax)
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']
    for k in range(5):
        v = ymax * k / 4
        g.append(f'<line x1="{L}" x2="{W-10}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#252d38"/><text x="{L-6}" y="{y(v)+4:.1f}" text-anchor="end">{v:.0f}</text>')
    for s in range(0, n // 10 + 1, 3):
        g.append(f'<text x="{x(min(n-1, s*10)):.1f}" y="{H-14}" text-anchor="middle">{s} s</text>')
    g.append(f'<line x1="{x(cut_at*10):.1f}" x2="{x(cut_at*10):.1f}" y1="{T}" y2="{H-B}" stroke="#e0435a" stroke-dasharray="4 4"/>'
             f'<text x="{x(cut_at*10)+4:.1f}" y="{T+12}" style="fill:#e0435a">✂ 30%</text>')
    g.append(f'<text x="{L}" y="14">{html.escape(ylab)}</text>')
    for nm, c, v, dash in series:
        pts = " ".join(f"{x(i):.1f},{y(val):.1f}" for i, val in enumerate(v))
        g.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" {"stroke-dasharray=\"5 4\"" if dash else ""} points="{pts}"><title>{html.escape(nm)}</title></polyline>')
    g.append("</svg>")
    leg = "".join(f'<span><i style="background:{c};{"opacity:.6" if d else ""}"></i>{html.escape(nm)}</span>' for nm, c, _, d in series)
    return f'<figure class="chart">{"".join(g)}<div class="legend">{leg}</div><figcaption>{xlab}</figcaption></figure>'


def table(head, rows):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'

# ---------------------------------------------------------------- 內容


def content(lang):
    zh = lang == "zh"
    t = lambda a, b: a if zh else b
    o1, c1, op1, n1 = row(1000, "oracle", False), row(1000, "closed", False), row(1000, "open", False), row(1000, "none", False)
    o1c, c1c = row(1000, "oracle", True), row(1000, "closed", True)
    kp = [(f"{body(10000)['n']:,}", t("條肌肉同時模擬，LLM 在迴路中", "muscles simulated with the LLM in the loop")),
          (f(o1['shape_rel']), t("1,000 條、24 區、理想指令的形狀誤差（相對；0 = 完美）", "shape error, 1,000 muscles, 24 regions, oracle commands (0 = perfect)")),
          (f(c1['shape_rel']), t("同上但由 Qwen 3B 每秒閉環給目標", "same, with Qwen 3B choosing a target every second")),
          (f(o1c['shape_rel']), t("剪斷 30% 肌肉後（理想指令）", "after cutting 30% of muscles (oracle)")),
          (f"{S['bench'][2]['realtime_x']:.0f}×", t("1,000 條 × 32 具身體在一張免費 T4 上的合計即時倍率", "aggregate real-time factor, 32 bodies × 1,000 muscles on one free T4"))]
    kpis = '<div class="kpis">' + "".join(f'<div class="kpi"><b>{a}</b><span>{b}</span></div>' for a, b in kp) + "</div>"

    R = [1, 4, 24, 96]
    ch_reg = bar_chart([f"R = {r}" for r in R],
                       [(t("完好", "intact"), "#ff7a59", [abl(r, False)["shape_rel"] for r in R]),
                        (t("第 7 s 剪斷 30%", "30% cut at 7 s"), "#e0435a", [abl(r, True)["shape_rel"] for r in R])],
                       t("圖 1　分區數 R 對形狀誤差的影響（1,000 條肌肉，理想指令，5 個任務平均）。越低越好。",
                         "Fig. 1 — Shape error vs number of control regions R (1,000 muscles, oracle commands, mean of 5 tasks). Lower is better."),
                       0.45, "regions", t("形狀相對誤差", "relative shape error"))
    tbl_reg = table([t("區數 R", "Regions R"), t("可達範圍 z (mm)", "reach z (mm)") if False else t("前向模型誤差 / 位移幅度 (mm)", "forward-model error / displacement (mm)"),
                     t("完好：形狀誤差", "intact: shape"), t("剪斷：形狀誤差", "cut: shape"), t("完好：最後 3 s 跟隨 (mm)", "intact: last-3 s tracking (mm)"), t("剪斷：最後 3 s 跟隨 (mm)", "cut: last-3 s tracking (mm)")],
                    [[r, f"{abl(r, False)['forward_err_mm']} / {abl(r, False)['forward_spread_mm']}", abl(r, False)["shape_rel"], abl(r, True)["shape_rel"],
                      abl(r, False)["track_last_3s_mm"], abl(r, True)["track_last_3s_mm"]] for r in R])

    modes = ["oracle", "closed", "open", "none"]
    mname = dict(oracle=t("理想指令 oracle", "oracle"), closed=t("LLM 閉環 closed", "LLM closed loop"), open=t("LLM 開環 open", "LLM open loop"), none=t("不控制 none", "none"))
    ser = []
    for md in modes:
        ser.append((mname[md] + t("（完好）", " (intact)"), COL[md], row(1000, md, False)["track_series_mm"], False))
    for md in ("oracle", "closed"):
        ser.append((mname[md] + t("（剪斷）", " (cut)"), COL[md], row(1000, md, True)["track_series_mm"], True))
    ch_time = line_chart(ser, M["cut_at"], "tracking", t("末端到當下指令目標的距離 (mm)", "tip-to-current-target distance (mm)"),
                         t("圖 2　1,000 條肌肉，5 個任務平均。虛線為剪斷 30% 的身體。剪斷後誤差跳到 8–9 mm，之後 8 秒幾乎沒有回落：線上 RLS 修正了內部模型，但沒有把身體拉回來。",
                           "Fig. 2 — 1,000 muscles, mean of 5 tasks. Dashed = 30% cut body. After the cut the error jumps to 8–9 mm and barely recovers over the next 8 s: online RLS updates the internal model but does not bring the body back."), ymax=16)
    sizes = [1000, 4000, 10000]
    ch_scale = bar_chart([f"{n:,}" for n in sizes],
                         [(mname[md], COL[md], [row(n, md, False)["shape_rel"] for n in sizes]) for md in modes],
                         t("圖 3　規模：形狀誤差隨肌肉數（完好身體，24 區）。10,000 條時連理想指令都接近「不控制」：問題出在身體本身沒有靜下來（見限制）。",
                           "Fig. 3 — Scale: shape error vs muscle count (intact, 24 regions). At 10,000 even oracle commands approach 'no control': the body itself never settled (see limits)."),
                         2.0, "scale", t("形狀相對誤差", "relative shape error"))
    tbl_main = table([t("肌肉", "Muscles"), t("指令來源", "Commands"), t("完好：形狀", "intact: shape"), t("剪斷：形狀", "cut: shape"),
                      t("完好：路點", "intact: waypoint"), t("剪斷：路點", "cut: waypoint"), t("剪斷後 1 s 跟隨 (mm)", "tracking 1 s after cut (mm)")],
                     [[f"{n:,}", mname[md], row(n, md, False)["shape_rel"], row(n, md, True)["shape_rel"], row(n, md, False)["rel"], row(n, md, True)["rel"],
                       row(n, md, True)["track_after_cut_1s_mm"]] for n in sizes for md in modes])
    tbl_body = table([t("肌肉", "Muscles"), t("前向模型誤差 / 位移幅度 (mm)", "forward error / displacement (mm)"), t("可達範圍 x · y · z (mm)", "reach x · y · z (mm)"),
                      t("並行身體", "bodies"), t("模擬牆鐘 (s)", "sim wall (s)"), t("LLM 牆鐘 (s)", "LLM wall (s)"), t("迴路即時倍率", "loop real-time ×"), t("JSON 解析成功", "JSON parse ok")],
                     [[f"{b['n']:,}", f"{b['forward_err_mm']} / {b['forward_spread_mm']}", " · ".join(f"{lo}…{hi}" for lo, hi in b["workspace_mm"]),
                       b["batch"], b["sim_s"], b["llm_s"], f"{b['loop_realtime_x']}×", b["parse_ok"]] for b in M["bodies"]])
    tbl_bench = table([t("肌肉", "Muscles"), t("並行身體", "Bodies"), t("牆鐘 / 100 ms", "wall / 100 ms"), t("合計即時倍率", "aggregate real-time ×"), t("肌肉·子步/秒", "muscle-substeps/s")],
                      [[f"{x['n']:,}", x["batch"], f"{x['wall_per_100ms']} s", f"{x['realtime_x']}×", f"{x['muscle_steps_per_s']:.2g}"] for x in S["bench"]])
    llm1 = c1["llm"]
    if zh:
        res = f"""
<h3>1. 分散式控制：分區越細越準，但剪斷之後大家一樣糟</h3>
<p>同一具 1,000 條肌肉的身體，只改小腦把肌肉分成幾區（每區一個驅動通道），指令一律用理想航點，排除語言模型的影響。</p>
{ch_reg}
{tbl_reg}
<ul>
<li><b>完好時，細分區明顯更準</b>：形狀誤差從 1 區（集中式單通道）的 {abl(1,False)['shape_rel']} 降到 96 區的 {abl(96,False)['shape_rel']}；「保持」時最後 3 秒的跟隨誤差從 {abl(1,False)['track_last_3s_mm']} mm 降到 {abl(96,False)['track_last_3s_mm']} mm，差了二十多倍。分區給了小腦更多獨立的「旋鈕」。</li>
<li><b>代價是可達範圍</b>：1 區時所有肌肉一起收縮，末端上下能走 {abl(1,False)['forward_spread_mm']} mm 的平均位移幅度；96 區時只有 {abl(96,False)['forward_spread_mm']} mm（逆解會傾向用少數區、少用力）。</li>
<li><b>剪斷 30% 之後，分區數幾乎不重要</b>：四種 R 的形狀誤差都落在 {min(abl(r,True)['shape_rel'] for r in R)}–{max(abl(r,True)['shape_rel'] for r in R)}。細分區的跟隨誤差稍好（{abl(96,True)['track_last_3s_mm']} mm vs 1 區 {abl(1,True)['track_last_3s_mm']} mm），但沒有任何一種配置「扛得住」損傷。</li>
</ul>
<p class="card">更正：實驗途中我根據寬鬆的「路點分數」說過「剪斷後 4 區最穩」。換成更嚴格的形狀誤差（多走、亂走、漏走都罰）後，這個差異不成立，以上表為準。兩種指標都列在原始數據裡。</p>

<h3>2. 語言模型在迴路裡：會用回饋，但主要是當「排程器」</h3>
{ch_time}
<ul>
<li>1,000 條肌肉、完好身體：理想指令形狀誤差 {o1['shape_rel']}，<b>Qwen 3B 閉環 {c1['shape_rel']}</b>，開環 {op1['shape_rel']}，不控制 {n1['shape_rel']}。語言模型把控制品質帶到理想指令的 {o1['shape_rel']/c1['shape_rel']*100:.0f}% 左右，閉環比開環好。</li>
<li>它給的目標平均只偏離任務航點 {llm1['mean_dev_from_waypoints_mm']} mm：大部分時候它在「按順序念航點」，真正根據觀測去補償的只有 hold 任務（目標 2.3 → 2.4 → 2.6 → 2.4 mm 微調）。</li>
<li>小模型的壞習慣很明顯：{llm1['template_parroting']*100:.0f}% 的回合把系統提示裡的「&lt;=12 words」原樣抄進備註；長方形任務把四個角的順序走成 Z 字並重複四遍、從不宣告完成；三角形任務自己編出不在任務裡的角點。</li>
<li>剪斷之後最有意思：系統告訴它「只剩 70% 肌肉」，它在 hold 任務開始左右來回翻轉目標（x = +2.4 ↔ −2.4），備註寫「muscles deteriorating… nearly unusable」。它察覺到了損傷，但策略是錯的，反而把誤差從理想指令的 {row(1000,'oracle',True)['per_task']['hold']} 放大到 {row(1000,'closed',True)['per_task']['hold']}（hold 的路點分數）。</li>
<li>1.5B 對照（同一具 1,000 條身體）：閉環形狀誤差 {M15 and row(1000,'closed',False,M15)['shape_rel']}，開環 {M15 and row(1000,'open',False,M15)['shape_rel']}——更小的模型反而是開環比較好，閉環的回饋對它是噪音。</li>
</ul>

<h3>3. 規模：1,000 → 4,000 還行，10,000 是身體先出問題</h3>
{ch_scale}
{tbl_main}
<p>同一套分散式控制（24 區、零參數反射、牙牙學語小腦）從 1,000 條放到 4,000 條，理想指令的形狀誤差從 {row(1000,'oracle',False)['shape_rel']} 變成 {row(4000,'oracle',False)['shape_rel']}，仍然遠好於不控制（{row(4000,'none',False)['shape_rel']}）。到 10,000 條，連理想指令都只有 {row(10000,'oracle',False)['shape_rel']}，剪斷後身體整個塌下去（跟隨誤差 84 mm）。原因不在控制：這個尺寸的身體在 1.5 s 的「靜置」後仍在晃（末端殘餘速度約 69 mm/s，1,000 條時 12 mm/s），牙牙學語量到的「可達範圍」其實是身體還在下垂的軌跡，z 方向變成 −34…2.5 mm。下一輪要先讓大身體真正靜下來，再談控制。</p>

<h3>4. 算力與即時性</h3>
{tbl_bench}
{tbl_body}
<p>身體 + 反射 + 小腦本身在 T4 上很快：1,000 條肌肉 32 具身體並行是 {S['bench'][2]['realtime_x']}× 即時，10,000 條單具 {S['bench'][6]['realtime_x']}×。真正拖慢迴路的是語言模型：40 段對話每「秒」要 4–5 s 生成，整個迴路只有 0.03–0.16× 即時。要做到真正即時，語言模型的決策頻率要降到 0.1–0.2 Hz，或換成更小、專門微調過的模型。</p>
"""
        trans = f"""
<div class="card chat">
<div class="u">TASK: Go to (2.3, 0.4, 27.4) and hold that position… · {t('身體：1,000 條肌肉，第 7 s 剪斷 30%','')}</div>
""" + "".join(f'<div class="a">t={x["t"]:>2}s → {x["target"]}  “{html.escape(x.get("note",""))}”</div>' for x in [e for e in json.load(open(os.path.join(SITE, "data/raw/main_3b/loop_result.json")))["episodes"] if e["n"] == 1000 and e["mode"] == "closed" and e["damaged"] and e["task"] == "hold"][0]["llm"]) + """
</div>
<p class="meta">每一行是語言模型某一秒的輸出（目標點 mm + 自己寫的備註）。第 7 秒起它收到「只剩 70% 肌肉」的警告，開始在左右兩側來回翻轉目標。</p>"""
        limits = f"""<ul>
<li><b>這是模擬，不是實物。</b>質點–彈簧–肌肉模型刻意做得很軟以便顯式積分穩定；真實 TCP / SMA / HASEL 肌肉的遲滯、疲勞、發熱都沒有建模。</li>
<li><b>工作空間很小。</b>纏繞體掛著，上下能動 20–30 mm，左右前後只有幾 mm；任務都按這個範圍縮放。這是隨機纏繞的真實代價，不是參數沒調好。</li>
<li><b>10,000 條的結果不能拿來評價控制。</b>大身體沒有靜置到穩態（見上），應視為一個失敗的實驗設定，而不是控制方法的上限。</li>
<li><b>自我修復沒有成功。</b>RLS 線上更新讓內部模型跟上了損傷，但 8 秒內末端誤差沒有回落；需要更長時間、或讓小腦重新分區（把死掉的區併進鄰區）。</li>
<li><b>語言模型很小、沒有微調。</b>3B 模型 13% 的輸出 JSON 解析失敗、會照抄模板、會編造座標。結論是「凍結的小模型可以當排程器」，不是「LLM 會做運動控制」。</li>
<li><b>指標有兩種。</b>路點分數（依序經過每個航點時的最近距離）很寬鬆，重複繞圈會被獎勵；形狀誤差（軌跡與理想折線的雙向平均距離）更嚴格。正文以形狀誤差為準，原始數據兩者都有。</li>
<li><b>每個條件只有一具身體、一個隨機種子、5 個任務。</b>GPU 上 segment_sum 的加法順序不固定，同一設定重跑會有約 0.1–0.2 mm 的差異。差異小於 0.05 的相對誤差不應解讀。</li>
</ul>"""
        nxt = "<p>下一步（第 15 章）：讓 4,000–10,000 條的身體先充分靜置並自動調剛度；小腦在損傷後重新分區；語言模型改成 0.2 Hz、加入「讀自己的 3D 狀態圖」；同一套數據拿去做可微分模擬，把小腦從反解換成學出來的策略。</p>"
        videos = """<figure><video controls preload="metadata" playsinline poster="media/poster.jpg" src="media/tangle-body.mp4"></video>
<figcaption>影片（約 56 秒，模擬時間 1×）：1,000 條肌肉畫長方形 → 1,000 條信標任務、第 7 秒剪斷 30% → 10,000 條信標任務。右上角是末端在正視圖裡的軌跡，金環是語言模型當下的目標。</figcaption></figure>"""
        desc = f"開放研究筆記：凍結的 Qwen2.5-3B 每秒看一次身體狀態、給出目標，經由分區小腦即時指揮 1,000–10,000 條模擬人工肌肉；含分散式控制消融、30% 肌肉剪斷實驗、影片與可互動 3D 回放。"
    else:
        res = f"""
<h3>1. Distributed control: finer regions are more precise — until the body is cut</h3>
<p>Same 1,000-muscle body; only the number of control regions R changes (one drive channel per region). Commands are oracle waypoints, so the language model is out of the picture.</p>
{ch_reg}
{tbl_reg}
<ul>
<li><b>Intact, more regions = more precise.</b> Shape error falls from {abl(1,False)['shape_rel']} (R = 1, a single central channel) to {abl(96,False)['shape_rel']} (R = 96); last-3 s tracking error falls from {abl(1,False)['track_last_3s_mm']} mm to {abl(96,False)['track_last_3s_mm']} mm.</li>
<li><b>The price is reach.</b> Mean displacement during babbling is {abl(1,False)['forward_spread_mm']} mm with R = 1 vs {abl(96,False)['forward_spread_mm']} mm with R = 96.</li>
<li><b>After a 30% cut, R barely matters.</b> All four settle at {min(abl(r,True)['shape_rel'] for r in R)}–{max(abl(r,True)['shape_rel'] for r in R)}. No configuration is robust to the damage.</li>
</ul>

<h3>2. The language model in the loop: it uses feedback, but mostly acts as a scheduler</h3>
{ch_time}
<ul>
<li>1,000 muscles, intact: oracle {o1['shape_rel']}, <b>Qwen 3B closed loop {c1['shape_rel']}</b>, open loop {op1['shape_rel']}, no control {n1['shape_rel']}.</li>
<li>Its targets deviate from the task waypoints by only {llm1['mean_dev_from_waypoints_mm']} mm on average: most of the time it reads the waypoints out in order. Genuine compensation shows up only in the hold task.</li>
<li>Small-model habits: {llm1['template_parroting']*100:.0f}% of turns copy the literal “&lt;=12 words” from the prompt into the note; the rectangle is traced as a Z four times without ever declaring done; the triangle gets invented corners.</li>
<li>After the cut, when told “only 70% of muscles still work”, it starts flipping the hold target left and right (x = +2.4 ↔ −2.4), writing “muscles deteriorating… nearly unusable”. It notices the damage, but its strategy makes things worse.</li>
<li>1.5B control: closed {M15 and row(1000,'closed',False,M15)['shape_rel']} vs open {M15 and row(1000,'open',False,M15)['shape_rel']} — for the smaller model, feedback is noise.</li>
</ul>

<h3>3. Scale: 1,000 → 4,000 holds; at 10,000 the body fails first</h3>
{ch_scale}
{tbl_main}
<p>The same distributed controller goes from {row(1000,'oracle',False)['shape_rel']} to {row(4000,'oracle',False)['shape_rel']} (oracle) when the body grows 4×, still far from no control ({row(4000,'none',False)['shape_rel']}). At 10,000 even oracle commands give {row(10000,'oracle',False)['shape_rel']}, and the cut body collapses. The cause is the body, not control: after a 1.5 s settle it is still swinging (residual tip speed ≈ 69 mm/s vs 12 mm/s at 1,000), so babbling measured a sagging body and the “reach” in z came out as −34…2.5 mm.</p>

<h3>4. Compute and real time</h3>
{tbl_bench}
{tbl_body}
<p>Body + reflex + cerebellum are fast on a T4 ({S['bench'][2]['realtime_x']}× real time for 32 bodies × 1,000 muscles). The language model is the bottleneck: the full loop runs at 0.03–0.16× real time.</p>
"""
        trans = """<div class="card chat">""" + "".join(f'<div class="a">t={x["t"]:>2}s → {x["target"]}  “{html.escape(x.get("note",""))}”</div>' for x in [e for e in json.load(open(os.path.join(SITE, "data/raw/main_3b/loop_result.json")))["episodes"] if e["n"] == 1000 and e["mode"] == "closed" and e["damaged"] and e["task"] == "hold"][0]["llm"]) + """</div>
<p class="meta">Each line is one second of the model's output (target in mm + its own note), hold task, 1,000 muscles, 30% cut at 7 s.</p>"""
        limits = """<ul>
<li><b>Simulation, not hardware.</b> The mass-spring-muscle model is deliberately soft; hysteresis, fatigue and heating of real TCP / SMA / HASEL muscles are not modelled.</li>
<li><b>Tiny workspace.</b> A hanging tangle moves 20–30 mm vertically and a few mm sideways; tasks are scaled to it.</li>
<li><b>The 10,000-muscle result does not measure control.</b> The body never reached rest; treat it as a failed setup.</li>
<li><b>Self-repair did not work.</b> Online RLS tracks the damaged body's model, but tip error does not come down within 8 s.</li>
<li><b>Small frozen LLM.</b> 13% JSON failures at 3B, template parroting, invented coordinates. The claim is “a frozen small model can schedule”, not “LLMs do motor control”.</li>
<li><b>Two metrics.</b> The waypoint score is lenient (rewards looping); the shape error is strict. The text uses shape error; both are in the raw data.</li>
<li><b>One body, one seed, five tasks per condition.</b> Differences below ~0.05 should not be read.</li>
</ul>"""
        nxt = "<p>Next: let large bodies settle and auto-tune stiffness; re-partition regions after damage; run the LLM at 0.2 Hz with a rendered view of its own body; replace the inverse-model cerebellum with a learned policy via differentiable simulation.</p>"
        videos = """<figure><video controls preload="metadata" playsinline poster="../media/poster.jpg" src="../media/tangle-body.mp4"></video>
<figcaption>Video (~56 s, simulation time 1×): 1,000 muscles tracing a rectangle → beacons with 30% of muscles cut at 7 s → 10,000 muscles. Inset: tip path in front view; gold ring: the model's current target.</figcaption></figure>"""
        desc = "Open research notebook: a frozen Qwen2.5-3B reads its body's state once a second and drives 1,000–10,000 simulated artificial muscles through a region-based cerebellum. Distributed-control ablations, 30% muscle-cut experiments, video and interactive 3D replay."
    return dict(KPIS=kpis, RESULTS=res, TRANSCRIPT=trans, LIMITS=limits, NEXT=nxt, VIDEOS=videos, DESC=desc)


def jsonld(desc, lang):
    return json.dumps({
        "@context": "https://schema.org", "@graph": [
            {"@type": "ScholarlyArticle", "headline": "纏繞體：讓語言模型即時指揮上萬條人工肌肉" if lang == "zh" else "Tangle Body: a language model driving thousands of simulated muscles in real time",
             "inLanguage": "zh-Hant" if lang == "zh" else "en", "datePublished": DATE, "dateModified": DATE, "description": desc,
             "url": URL if lang == "zh" else URL + "en/", "image": URL + "og.png", "author": {"@type": "Organization", "name": "expCEO", "url": "https://github.com/expceo"},
             "isPartOf": {"@type": "CreativeWorkSeries", "name": "新時代仿生學 / New-era Bionics"},
             "keywords": "tangle body, artificial muscles, soft robotics, LLM, cerebellum, motor babbling, distributed control",
             "license": "https://creativecommons.org/licenses/by/4.0/"},
            {"@type": "VideoObject", "name": "Tangle Body — LLM-in-the-loop control of 1,000–10,000 simulated muscles", "description": desc,
             "thumbnailUrl": URL + "media/poster.jpg", "uploadDate": DATE, "contentUrl": URL + "media/tangle-body.mp4", "duration": "PT56S"},
            {"@type": "Dataset", "name": "Tangle Body §14 simulation results", "description": "Per-episode tip trajectories, LLM outputs and metrics.",
             "url": URL + "data/summary.json", "license": "https://creativecommons.org/licenses/by/4.0/",
             "distribution": [{"@type": "DataDownload", "encodingFormat": "application/json", "contentUrl": URL + "data/summary.json"}]}]}, ensure_ascii=False)


def fill(tpl, C, lang):
    d = C["DESC"]
    rep = {"{{DESC_ZH}}": html.escape(d), "{{DESC_EN}}": html.escape(d), "{{DATE}}": DATE, "{{DATE_ZH}}": "2026 年 12 月 10 日",
           "{{JSONLD}}": jsonld(d, lang), "{{KPIS}}": C["KPIS"], "{{RESULTS}}": C["RESULTS"], "{{VIDEOS}}": C["VIDEOS"],
           "{{TRANSCRIPT}}": C["TRANSCRIPT"], "{{LIMITS}}": C["LIMITS"], "{{NEXT}}": C["NEXT"], "{{START_SCENE}}": "0",
           "{{CUT_AT}}": str(M["cut_at"]), "{{CUT_PCT}}": str(int(M["cut"] * 100))}
    for k, v in rep.items():
        tpl = tpl.replace(k, v)
    assert "{{" not in tpl, [l for l in tpl.splitlines() if "{{" in l][:3]
    return tpl


zh = content("zh"); en = content("en")
open(os.path.join(SITE, "index.html"), "w").write(fill(open(os.path.join(HERE, "index.template.html")).read(), zh, "zh"))
os.makedirs(os.path.join(SITE, "en"), exist_ok=True)
open(os.path.join(SITE, "en/index.html"), "w").write(fill(open(os.path.join(HERE, "index.en.template.html")).read(), en, "en"))
open(os.path.join(SITE, "robots.txt"), "w").write(f"User-agent: *\nAllow: /\nSitemap: {URL}sitemap.xml\n")
open(os.path.join(SITE, "sitemap.xml"), "w").write(
    '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">\n'
    + "".join(f'<url><loc>{URL}{p}</loc><lastmod>{DATE}</lastmod>'
              f'<xhtml:link rel="alternate" hreflang="zh-Hant" href="{URL}"/><xhtml:link rel="alternate" hreflang="en" href="{URL}en/"/></url>\n' for p in ("", "en/"))
    + f'<url><loc>{URL}viewer.html</loc><lastmod>{DATE}</lastmod></url>\n'
    + "".join(f'<url><loc>{URL}{p}</loc><lastmod>{DATE}</lastmod>'
              f'<xhtml:link rel="alternate" hreflang="zh-Hant" href="{URL}dog/"/><xhtml:link rel="alternate" hreflang="en" href="{URL}en/dog/"/></url>\n' for p in ("dog/", "en/dog/"))
    + "".join(f'<url><loc>{URL}{p}</loc><lastmod>2026-12-23</lastmod>'
              f'<xhtml:link rel="alternate" hreflang="zh-Hant" href="{URL}muscle/"/><xhtml:link rel="alternate" hreflang="en" href="{URL}en/muscle/"/></url>\n' for p in ("muscle/", "en/muscle/"))
    + '</urlset>\n')
open(os.path.join(SITE, "favicon.svg"), "w").write(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="#0b0e13"/>'
    '<path d="M14 12 L30 34 L22 50 M50 12 L34 30 L44 50 M14 12 L50 12 M30 34 L34 30 M22 50 L44 50" stroke="#ff7a59" stroke-width="4" fill="none" stroke-linecap="round"/>'
    '<circle cx="33" cy="52" r="5" fill="#38d6e8"/></svg>')
open(os.path.join(SITE, ".nojekyll"), "w").write("")
print("built", SITE)
