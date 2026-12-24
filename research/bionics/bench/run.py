"""虛擬台架的延遲測試，方法與標準見 PLAN.md。約 1 分鐘。"""
import json, multiprocessing as mp, os
import numpy as np
from bench import FAULTS, HERE, VirtualLink, make_load, trial

CELLS = {'曲線 0 ms': (0, True, (20, .5)), '曲線 20 ms': (20, True, (20, .5)), '曲線 50 ms': (50, True, (20, .5)), '曲線 100 ms': (100, True, (20, .5)),
         '曲線 150 ms': (150, True, (20, .5)), '固定值 0 ms': (0, False, (20, .5)), '固定值 100 ms': (100, False, (20, .5)), '無本地反射 0 ms': (0, True, (0, 0))}

def world(seed):
    r = np.random.default_rng(1000 + seed); u = r.uniform; N = VirtualLink.NOMINAL
    return dict(J=N['J'] * u(.8, 1.4), mgl=N['mgl'] * u(.85, 1.15), visc=u(.02, .1), coul=u(.05, .3), lag=u(.001, .004), gain=u(.85, 1.1), can_delay=u(100, 400), drop=.002)

def one(job):
    name, seed = job; d, curve, g = CELLS[name]
    return trial(VirtualLink(seed, **world(seed)), make_load(np.random.default_rng(seed)), d / 1000, curve, gains=g)

if __name__ == '__main__':
    VirtualLink.build(); jobs = [(c, s) for c in CELLS for s in range(12)]
    with mp.Pool(4) as p: R = p.map(one, jobs, chunksize=1)
    res = {c: [r for (n, _), r in zip(jobs, R) if n == c] for c in CELLS}; base = np.array([r['rms'] for r in res['曲線 0 ms']]); out = {}
    for c, rs in res.items():
        rms = np.array([r['rms'] if r['rms'] is not None else np.nan for r in rs]); ok = [r['done'] and not r['fault'] for r in rs]
        out[c] = dict(median_rms=float(np.median(rms)), median_ratio=float(np.median(rms / base)), max_ratio=float((rms / base).max()), completed=int(sum(ok)), faults=[FAULTS[r['fault']] for r in rs if r['fault']], vbus_max=max(r['vbus_max'] for r in rs), trials=rs)
        print(f"{c}\t誤差 {np.degrees(np.median(rms)):.2f}°\t倍數 {out[c]['median_ratio']:.2f}（最大 {out[c]['max_ratio']:.2f}）\t完成 {sum(ok)}/12\t{set(out[c]['faults']) or ''}")
    x = out['曲線 100 ms']; out['verdict'] = '通過' if x['median_ratio'] <= 1.5 and x['completed'] == 12 else '停止' if x['median_ratio'] > 2 else '中間'
    print(out['verdict']); json.dump(out, open(f'{HERE}/results/virtual.json', 'w'), ensure_ascii=False, indent=1)
