# -*- coding: utf-8 -*-
"""第 15 章「人造狗」頁面：python build_dog.py <site_dir> <dog_out_dir>
讀 dog_out/dog_result.json 與 scene_*.json，複製選定回放到 <site_dir>/data/dog/，寫 dog/index.html 與 en/dog/index.html。"""
import html, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SITE, OUT = sys.argv[1], sys.argv[2]
LVL = sys.argv[3] if len(sys.argv) > 3 else None     # 重整化結果目錄（renorm.json + 壓縮後的 scene_L*.json）
URL = "https://asymmachine.github.io/tangle-body/"
DATE = "2026-12-10"
R = json.load(open(os.path.join(OUT, "dog_result.json")))
TXT = json.load(open(os.path.join(HERE, "dog_text.json")))     # 依結果寫的段落（中/英），與數字分開
LINES = {"soft": ("軟線", "soft line"), "nylon": ("尼龍釣魚線", "nylon fishing line"), "dyneema": ("大力馬線", "Dyneema braid")}
SCEN = {"intact": ("完好", "intact"), "cut_FL_hip_ext": ("2 s 剪斷左前髖伸線", "left-front hip extensor cut at 2 s"),
        "cut_RR_knee": ("2 s 剪斷右後膝兩條線", "both right-rear knee lines cut at 2 s"),
        "push_20N": ("2 s 側推 20 N × 0.15 s", "20 N side push for 0.15 s at 2 s"),
        "push_40N": ("2 s 側推 40 N × 0.15 s", "40 N side push for 0.15 s at 2 s"), "rough": ("崎嶇地面", "rough ground")}
PICK = [("nylon", "intact"), ("nylon", "cut_FL_hip_ext"), ("nylon", "cut_RR_knee"), ("nylon", "push_20N"), ("nylon", "rough"),
        ("dyneema", "intact"), ("dyneema", "cut_RR_knee"), ("soft", "intact")]


def ev(line, sc):
    for e in R["eval"]:
        if e["line"] == line and e["scenario"] == sc:
            return e


# ---- 回放資料
dd = os.path.join(SITE, "data/dog"); os.makedirs(dd, exist_ok=True)
scenes = []
for line, sc in PICK:
    fn = f"scene_{line}_{sc}.json"
    S = json.load(open(os.path.join(OUT, fn)))
    S["f_max"] = 40
    json.dump(S, open(os.path.join(dd, fn), "w"), separators=(",", ":"))
    e = ev(line, sc)
    lz, le = LINES[line]; sz, se = SCEN[sc]
    res_z = f"{e['dist_m'] * 100:.0f} cm / 8 s" + ("，跌倒" if e["fell"] else "")
    res_e = f"{e['dist_m'] * 100:.0f} cm in 8 s" + (", fell" if e["fell"] else "")
    scenes.append(dict(file=fn, label=f"{lz} · {sz}", label_en=f"{le} · {se}", line_zh=lz, line_en=le,
                       sub=f"{lz}（k = {e['line_k']:.0f} N/m），{sz}。結果：{res_z}。", sub_en=f"{le} (k = {e['line_k']:.0f} N/m), {se}. Result: {res_e}."))
RN = None
if LVL:
    RN = json.load(open(os.path.join(LVL, "renorm.json")))
    for fn, lz, le, sz, se in [
        ("scene_L1_x10_intact.json", "第 1 層 ×10 · 完好", "level 1 ×10 · intact", "81 個小骨、160 根纖維，重新演化的步態。", "81 small bones, 160 fibres, gait re-evolved at this level."),
        ("scene_L1_x10_cut_30pct.json", "第 1 層 ×10 · 剪 30% 纖維", "level 1 ×10 · 30% fibres cut", "第 2 秒隨機剪斷 30% 纖維（紅色）。", "30% of fibres cut at random at 2 s (red)."),
        ("scene_L2_x100_het0_intact.json", "第 2 層 ×100 · 無離散", "level 2 ×100 · uniform", "801 個小骨、1,600 根纖維（畫出 1/10），每個小部件參數相同，沿用第 1 層參數。", "801 small bones, 1,600 fibres (1 in 10 drawn), identical sub-parts, level-1 parameters reused."),
        ("scene_L2_x100_intact.json", "第 2 層 ×100 · ±15% 離散", "level 2 ×100 · ±15% spread", "同上，但每個小部件的質量、剛度、拉力各自隨機 ±15%。", "Same, but each sub-part has its own mass, stiffness and pull, randomly ±15%."),
        ("scene_L2_x100_cut_30pct.json", "第 2 層 ×100 · 剪 30% 纖維", "level 2 ×100 · 30% fibres cut", "±15% 離散，第 2 秒隨機剪斷 30% 纖維。", "±15% spread, 30% of fibres cut at random at 2 s.")]:
        shutil.copy(os.path.join(LVL, fn), os.path.join(dd, fn))
        scenes.append(dict(file=fn, label=lz, label_en=le, line_zh="尼龍纖維束", line_en="nylon fibre bundle", sub=sz, sub_en=se))
    shutil.copy(os.path.join(LVL, "renorm.json"), os.path.join(dd, "renorm.json"))
    shutil.copy(os.path.join(HERE, "../sim/dog_fine.py"), os.path.join(SITE, "code/dog_fine.py"))
json.dump(dict(scenes=scenes), open(os.path.join(dd, "index.json"), "w"), ensure_ascii=False, indent=1)


def renorm_table(lang):
    zh = lang == "zh"
    cols = ["intact", "cut_FL_hip_ext", "cut_RR_knee", "cut_30pct", "push_20N", "rough"]
    head = (["尺度", "剛體 / 纖維", "完好", "剪 1 根線", "剪 2 根線", "剪 30% 纖維", "側推 20 N", "崎嶇地面"] if zh else
            ["Scale", "bodies / fibres", "intact", "1 line cut", "2 lines cut", "30% fibres cut", "push 20 N", "rough ground"])
    rows = []
    for row in RN["rows"]:
        cells = [row["label_zh" if zh else "label_en"], row["size"]]
        for c in cols:
            e = row["runs"].get(c)
            if e is None:
                cells.append("–"); continue
            v = f"{e['speed_m_s'] * 100:.1f}"
            cells.append(f'<span class="bad">{v} ✕{e["t_fall_s"]:.1f}s</span>' if e["fell"] else v)
        rows.append(cells)
    th = "".join(f"<th>{h}</th>" for h in head)
    tb = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>'

shutil.copy(os.path.join(OUT, "dog_result.json"), os.path.join(dd, "dog_result.json"))
os.makedirs(os.path.join(SITE, "code"), exist_ok=True)
shutil.copy(os.path.join(HERE, "../sim/dog.py"), os.path.join(SITE, "code/dog.py"))


# ---- 結果表
def table(lang):
    zh = lang == "zh"
    head = ["線材", "剛度 k", "完好", "剪 1 根髖線", "剪 2 根膝線", "側推 20 N", "側推 40 N", "崎嶇地面"] if zh else ["Line", "stiffness k", "intact", "1 hip line cut", "2 knee lines cut", "push 20 N", "push 40 N", "rough ground"]
    rows = []
    for line in ("soft", "nylon", "dyneema"):
        if line not in R["params"]:
            continue
        cells = [LINES[line][0 if zh else 1], f"{ev(line, 'intact')['line_k']:,.0f} N/m"]
        for sc in ("intact", "cut_FL_hip_ext", "cut_RR_knee", "push_20N", "push_40N", "rough"):
            e = ev(line, sc)
            v = f"{e['speed_m_s'] * 100:.1f}"
            cells.append(f'<span class="bad">{v} ✕{e["t_fall_s"]:.1f}s</span>' if e["fell"] else v)
        rows.append(cells)
    th = "".join(f"<th>{h}</th>" for h in head)
    tb = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cap = ("單位：cm/s（8 秒平均前進速度）。✕ = 跌倒及跌倒時刻（軀幹傾斜超過 60° 或軀幹/頭碰地）。每種線用自己演化出來的步態；剪線和側推都在第 2 秒。"
           if zh else "Units: cm/s (mean forward speed over 8 s). ✕ = fell, with time of fall (torso tilted past 60° or torso/head touched the ground). Each line uses the gait evolved for it; cuts and pushes happen at 2 s.")
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div><p class="meta">{cap}</p>'


def page(lang):
    zh = lang == "zh"
    pre = "../" if zh else "../../"
    T = TXT[lang]
    title = T["title"]
    desc = T["desc"]
    canon = URL + ("dog/" if zh else "en/dog/")
    ld = json.dumps({"@context": "https://schema.org", "@graph": [
        {"@type": "ScholarlyArticle", "headline": title, "inLanguage": "zh-Hant" if zh else "en", "datePublished": DATE, "dateModified": DATE,
         "description": desc, "url": canon, "image": URL + "media/dog-og.png", "author": {"@type": "Organization", "name": "expCEO", "url": "https://github.com/expceo"},
         "isPartOf": {"@type": "CreativeWorkSeries", "name": "新時代仿生學 / New-era Bionics"},
         "keywords": "tendon-driven quadruped, robot dog, fishing line tendons, spool motor, MuJoCo, CPG, evolution strategies, bionics",
         "license": "https://creativecommons.org/licenses/by/4.0/"},
        {"@type": "VideoObject", "name": title, "description": desc, "thumbnailUrl": URL + "media/dog-poster.jpg", "uploadDate": DATE,
         "contentUrl": URL + "media/dog.mp4", "duration": T["video_iso"]},
        {"@type": "Dataset", "name": "Tendon-driven robot dog simulation results", "url": URL + "data/dog/dog_result.json",
         "license": "https://creativecommons.org/licenses/by/4.0/"}]}, ensure_ascii=False)
    nav = (f'<nav><a href="#results">結果</a><a href="#renorm">重整化</a><a href="#design">設計</a><a href="#limits">限制</a><a href="{pre}">纏繞體（第 14 章）</a><a href="{pre}en/dog/">English</a></nav>' if zh else
           f'<nav><a href="#results">Results</a><a href="#renorm">Renormalisation</a><a href="#design">Design</a><a href="#limits">Limits</a><a href="{pre}en/">Tangle body (ch. 14)</a><a href="{pre}dog/">繁體中文</a></nav>')
    return f"""<!DOCTYPE html>
<html lang="{'zh-Hant' if zh else 'en'}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} · Tangle Body</title>
<meta name="description" content="{html.escape(desc)}">
<link rel="canonical" href="{canon}">
<link rel="alternate" hreflang="zh-Hant" href="{URL}dog/">
<link rel="alternate" hreflang="en" href="{URL}en/dog/">
<link rel="alternate" hreflang="x-default" href="{URL}en/dog/">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Tangle Body · expCEO">
<meta property="og:title" content="{html.escape(title)}">
<meta property="og:description" content="{html.escape(desc)}">
<meta property="og:url" content="{canon}">
<meta property="og:image" content="{URL}media/dog-og.png">
<meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">
<meta property="og:video" content="{URL}media/dog.mp4">
<meta property="article:published_time" content="{DATE}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{html.escape(title)}">
<meta name="twitter:description" content="{html.escape(desc)}">
<meta name="twitter:image" content="{URL}media/dog-og.png">
<link rel="icon" href="{pre}favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="{pre}assets/site.css">
<script type="importmap">{{"imports":{{"three":"{pre}vendor/three.module.min.js","three/addons/":"{pre}vendor/"}}}}</script>
<script type="application/ld+json">{ld}</script>
</head>
<body>
<header class="site"><a class="brand" href="{pre if zh else pre + 'en/'}">纏繞體 Tangle Body</a>
{nav}</header>
<main>
<article>
<p class="meta">{T['kicker']}</p>
<h1>{T['h1']}</h1>
<p class="lede">{T['lede']}</p>
<div id="viewer"></div>
<p class="meta">{T['viewer_note']}</p>
{T['kpis']}
{T['body_design']}
<h2 id="results">{'結果' if zh else 'Results'}</h2>
{table(lang)}
{T['body_results']}
{('<h2 id="renorm">' + ('重整化：每個部件換成 10 個更小的部件，再換一次' if zh else 'Renormalisation: replace every part with ten smaller parts, twice') + '</h2>' + T['renorm_intro'] + renorm_table(lang) + '<p class="meta">' + T['renorm_caption'] + '</p>' + T['renorm_findings']) if RN else ''}
<h2 id="video">{'影片' if zh else 'Video'}</h2>
<figure><video controls preload="metadata" playsinline poster="{pre}media/dog-poster.jpg" src="{pre}media/dog.mp4"></video>
<figcaption>{T['video_caption']}</figcaption></figure>
<h2 id="limits">{'誠實的限制' if zh else 'Honest limits'}</h2>
{T['body_limits']}
<h2 id="reproduce">{'復現' if zh else 'Reproduce'}</h2>
<p>{T['repro']}</p>
<pre>pip install mujoco numpy
python code/dog.py check          # {'建模自檢：站立、每根線拉動方向' if zh else 'model self-check: standing, pull direction of each line'}
python code/dog.py all --gens 80 --pop 32 --workers 4 --T 8 --out dog_out</pre>
</article>
</main>
<footer>
<p>纏繞體 Tangle Body · {'新時代仿生學開放研究筆記' if zh else 'New-era Bionics open research notes'} · <a href="https://github.com/asymmachine/tangle-body">GitHub</a></p>
<p>{'模擬、數據與文字以 CC BY 4.0 釋出，程式碼以 MIT 釋出。物理引擎：MuJoCo（Apache 2.0）。three.js 以 MIT 授權隨附。' if zh else 'Simulation, data and text under CC BY 4.0; code under MIT. Physics: MuJoCo (Apache 2.0). three.js bundled under MIT.'}</p>
</footer>
<script type="module">
import {{ mountDog }} from '{pre}assets/dog_viewer.js';
window.api = await mountDog(document.getElementById('viewer'), {{ base: '{pre}data/dog/', capture: new URLSearchParams(location.search).has('capture') }});
</script>
</body>
</html>"""


for lang, path in (("zh", "dog/index.html"), ("en", "en/dog/index.html")):
    os.makedirs(os.path.dirname(os.path.join(SITE, path)), exist_ok=True)
    open(os.path.join(SITE, path), "w").write(page(lang))
shutil.copy(os.path.join(HERE, "assets/dog_viewer.js"), os.path.join(SITE, "assets/dog_viewer.js"))
print("built dog pages")
