# -*- coding: utf-8 -*-
"""
Colab CLI 冒煙測試：最小的「纏繞體」模擬，用來確認遠端 GPU 流程打通。

做三件事，全部寫進 smoke_result.json：
  1. 環境：JAX 版本、裝置（T4 / CPU）、Python 版本
  2. 吞吐：tangle_sim2.bench 的小規模版本（預設 10 / 100 / 1,000 條肌肉）
  3. 學習：tangle_sim2.train 的極短版本（ES 進化共享反射規則 → 剪斷 25% 肌肉 → 再進化恢復）

本機（CPU）：   python research/bionics/colab/smoke.py --sizes 10,100 --gens 2
Colab（T4）：   research/bionics/colab/colab_sim.sh smoke
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

# tangle_sim2.py 在 ../sim；在 Colab 上 colab_sim.sh 會設定 PYTHONPATH，本機則從這裡找
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "sim"))

import jax  # noqa: E402
import jax.flatten_util  # noqa: E402,F401
import tangle_sim2 as ts  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="10,100,1000")
    ap.add_argument("--batch", default="1,16")
    ap.add_argument("--T", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=100, help="學習測試的肌肉數")
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--out", default="smoke_result.json")
    a = ap.parse_args()

    t0 = time.time()
    dev = jax.devices()[0]
    env = dict(python=platform.python_version(), jax=jax.__version__,
               backend=jax.default_backend(), device=str(dev),
               device_kind=getattr(dev, "device_kind", "?"), host=platform.node())
    print("[env]", json.dumps(env, ensure_ascii=False), flush=True)

    print("[bench]", flush=True)
    bench = ts.bench(tuple(int(s) for s in a.sizes.split(",")),
                     tuple(int(s) for s in a.batch.split(",")), a.T)

    print("[train]", flush=True)
    learn = ts.train(n=a.n, pop=a.pop, gens=a.gens, recover_gens=max(1, a.gens // 2))

    ok = learn["d_trained_mm"] <= learn["d_untrained_mm"] + 1e-6
    res = dict(env=env, bench=bench, learn=learn, learn_improved=bool(ok),
               wall_s=round(time.time() - t0, 1))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[done] {a.out}  wall={res['wall_s']}s  learn_improved={ok}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
