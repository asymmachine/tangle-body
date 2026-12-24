# -*- coding: utf-8 -*-
"""
組出信號檢視器的完整資料夾（可直接用靜態伺服器打開）：
  python build_signals.py <muscle 資料夾> <輸出資料夾>
<muscle 資料夾> 是 sim/muscle/export.py 的輸出（live_hybrid.json / .bin）；信號資料先由 sim/muscle/layers.py 寫到 signals/data。
3D 回放只需要骨頭位姿、電機力矩和肌束激活，其餘逐幀陣列裁掉。
"""
import json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); KEEP = ("pose", "tm", "af"); NAME = "live_hybrid"


def main(src, out):
    for d in ("assets", "vendor", "data/body"):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    for f in ("index.html", "signals.js", "body3d.js"):
        shutil.copy(f"{HERE}/signals/{f}", out)
    if os.path.isdir(f"{HERE}/signals/data"):
        shutil.copytree(f"{HERE}/signals/data", f"{out}/data", dirs_exist_ok=True)
    shutil.copy(f"{HERE}/assets/muscle_viewer.js", f"{out}/assets"); shutil.copytree(f"{HERE}/vendor", f"{out}/vendor", dirs_exist_ok=True)
    m = json.load(open(f"{src}/{NAME}.json")); raw = open(f"{src}/{NAME}.bin", "rb").read(); parts = []; off = {}; pos = 0
    for k in KEEP:
        a, w = m["off"][k]; b = raw[a:a + w * m["n"]]; off[k] = [pos, w]; parts.append(b); pos += len(b)
    m.update(off=off, decisions=[]); json.dump(m, open(f"{out}/data/body/{NAME}.json", "w"), ensure_ascii=False, separators=(",", ":")); open(f"{out}/data/body/{NAME}.bin", "wb").write(b"".join(parts))
    s = [x for x in json.load(open(f"{src}/index.json"))["scenes"] if x["file"] == NAME]; json.dump(dict(scenes=s), open(f"{out}/data/body/index.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
