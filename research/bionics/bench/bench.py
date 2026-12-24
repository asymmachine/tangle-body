"""電腦端：封包、連線（真機或虛擬台架）、每秒 10 次的上層、一次測試的流程。

虛擬台架：python3 bench.py --delay 100
真機：    python3 bench.py --port /dev/ttyACM0 --delay 100     （先做完 README 的上電步驟）
"""
import argparse, ctypes, json, os, struct, subprocess, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
K, NS, H = 12, 40, .4
CURVE, LOAD, MODE, GAINS, TELE = 1, 2, 3, 4, 10
TELE_FMT, TELE_KEYS = '<I8fi2I2B', 't q w tau cmd load_cmd load_tau vbus temp force seq max_gap state fault'.split()
STATES = ['IDLE', 'RUN', 'COAST', 'FAULT']
FAULTS = ['無', '急停', '電機失聯', '上層失聯', '超角度', '超速', '過熱', '電壓異常', '電機自報故障', '迴圈太慢']

# ---------- 封包 ----------
def crc16(b, c=0xFFFF):
    for x in b:
        c ^= x << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021 if c & 0x8000 else c << 1) & 0xFFFF
    return c

def pack(kind, body):
    b = bytes([kind, len(body)]) + body
    return b'\xA5\x5A' + b + struct.pack('<H', crc16(b))

def curve_packet(seq, t0, cq, ct): return pack(CURVE, struct.pack('<2I24f', seq, t0 & 0xFFFFFFFF, *cq, *ct))
def load_packet(l): return pack(LOAD, struct.pack('<4f', l['bias'], l['amp'], l['freq'], l['phase']) + b''.join(struct.pack('<2If', *p) for p in l['pulses']))

class TeleParser:
    def __init__(self): self.b = bytearray()
    def feed(self, data):
        self.b += data; out = []; n = struct.calcsize(TELE_FMT)
        while True:
            i = self.b.find(b'\xA5\x5A')
            if i < 0: del self.b[:max(0, len(self.b) - 1)]; return out
            del self.b[:i]
            if len(self.b) < 4 or len(self.b) < self.b[3] + 6: return out
            m = self.b[3]; f = bytes(self.b[2:4 + m]); ok = crc16(f) == struct.unpack_from('<H', self.b, 4 + m)[0]
            if ok and f[0] == TELE and m == n: out.append(dict(zip(TELE_KEYS, struct.unpack(TELE_FMT, f[2:]))))
            del self.b[:m + 6 if ok else 2]

# ---------- 連線 ----------
class VirtualLink:
    lib = None
    PARAMS = 'J mgl visc coul lag gain loss can_delay w_noise q_noise q0 drop t0'.split()
    NOMINAL = dict(J=.035, mgl=1., visc=.05, coul=.15, lag=.002, gain=1., loss=.6, can_delay=250., w_noise=.03, q_noise=.0005, q0=0., drop=0., t0=1000.)
    @classmethod
    def build(cls):
        if cls.lib: return
        src, so = f'{HERE}/virtual/sim.cpp', f'/tmp/bench_sim_{os.getpid()}.so'
        subprocess.run(['g++', '-O2', '-Wall', '-shared', '-fPIC', f'-I{HERE}/core', f'-I{HERE}/virtual/stub', '-o', so, src], check=True)
        cls.lib = ctypes.CDLL(so); os.unlink(so); cls.lib.bench_run.argtypes = [ctypes.c_double]; cls.lib.bench_freeze.argtypes = cls.lib.bench_kick.argtypes = [ctypes.c_double]
    def __init__(self, seed=0, **kw):
        self.build(); self.p = self.NOMINAL | kw; self.f = [0, 0, 0, 0, 0, 28.]
        self.lib.bench_reset((ctypes.c_double * 13)(*[self.p[k] for k in self.PARAMS]), seed)
    def fault(self, **kw):
        names = 'estop joint_dead load_dead joint_hot motor_fault vsupply'.split()
        for k, v in kw.items(): self.f[names.index(k)] = v
        class F(ctypes.Structure): _fields_ = [(n, ctypes.c_int) for n in names[:5]] + [('v', ctypes.c_double)]
        self.lib.bench_faults(ctypes.byref(F(*[int(x) for x in self.f[:5]], self.f[5])))
    def write(self, b): self.lib.bench_send(b, len(b))
    def read(self):
        buf = ctypes.create_string_buffer(65536); n = self.lib.bench_recv(buf, 65536); return buf.raw[:n]
    def wait(self, s): self.lib.bench_run(s * 1e6)
    def freeze(self, s): self.lib.bench_freeze(s * 1e6)
    def kick(self, dw): self.lib.bench_kick(dw)
    def truth(self):
        o = (ctypes.c_double * 10)(); self.lib.bench_state(o)
        return dict(zip('t q w tau load_tau vbus max_vbus joint_on load_on rejected'.split(), o))

class SerialLink:
    def __init__(self, port):
        import serial                                   # pip install pyserial
        self.s = serial.Serial(port, 2000000, timeout=0)
    def write(self, b): self.s.write(b)
    def read(self): return self.s.read(65536)
    def wait(self, s): time.sleep(s)

# ---------- 上層 ----------
def basis(t):
    w = np.pi * np.arange(K) / H; s = np.where(np.arange(K), np.sqrt(2 / NS), np.sqrt(1 / NS))
    return np.cos(np.outer(t, w)) * s
TS = (np.arange(NS) + .5) * H / NS
FIT = np.linalg.pinv(basis(TS))

def reference(t):
    """要跟的關節角度：兩個頻率相加，像走路時的膝。回傳角度、角速度、角加速度。"""
    q = w = a = 0
    for A, f, p in ((.35, .9, 0.), (.12, 1.8, .7)):
        z = 2 * np.pi * f; q = q + A * np.sin(z * t + p); w = w + A * z * np.cos(z * t + p); a = a - A * z * z * np.sin(z * t + p)
    q0 = .12 * np.sin(.7); return q - q0, w, a

class Upper:
    """知道擺臂的名義參數，不知道負載，也不知道摩擦。只用回傳狀態估計負載。"""
    J, MGL = .035, 1.
    def __init__(self, curve=True): self.curve = curve
    def plan(self, tele, t):
        """tele：最近 40 ms 的回傳；t：在參考軌跡上的時間。回傳兩組係數。"""
        s = tele[-1]; r, rw, ra = reference(t + TS)
        r0, rw0, _ = reference(t); e, ew = s['q'] - r0, s['w'] - rw0
        ts = np.array([x['t'] for x in tele], float); ts = (ts - ts[0]) * 1e-6
        acc = np.polyfit(ts, [x['w'] for x in tele], 1)[0] if len(tele) > 5 else 0.
        ext = np.clip(self.J * acc + self.MGL * np.mean([np.sin(x['q']) for x in tele]) - np.mean([x['tau'] for x in tele]), -4, 4)
        b = 20.; d = np.exp(-b * TS); c = ew + b * e                    # 誤差以臨界阻尼方式收回
        q = r + (e + c * TS) * d; qdd = ra + d * (b * b * (e + c * TS) - 2 * b * c)
        tau = np.clip(self.J * qdd + self.MGL * np.sin(q) - ext * np.exp(-TS / .15), -5, 5)
        if not self.curve: q, tau = np.full(NS, q[0]), np.full(NS, tau[0])
        return FIT @ q, FIT @ tau

def make_load(rng):
    pulses = [(int(1500 + 2300 * i + rng.integers(0, 1500)), int(rng.integers(100, 300)), float(rng.choice([-1, 1]) * rng.uniform(1.5, 2.5))) for i in range(8)]
    return dict(bias=.3, amp=float(rng.uniform(.6, 1.)), freq=.9, phase=float(rng.uniform(0, 6.28)), pulses=pulses)

# ---------- 一次測試 ----------
def trial(link, load, delay=0., curve=True, seconds=20., gains=(20., .5), log=False):
    """delay（秒）是額外加上去的：上層照常讀狀態、算曲線，但晚這麼久才送出。"""
    up, tp, tele, queue, seq = Upper(curve), TeleParser(), [], [], 0
    def pump(s):
        link.wait(s); tele.extend(tp.feed(link.read()))
    link.write(pack(MODE, b'\x00')); link.write(pack(MODE, b'\x02')); link.write(pack(GAINS, struct.pack('<2f', *gains))); link.write(load_packet(load))
    for _ in range(300):
        pump(.01)
        if tele and tele[-1]['vbus'] > 24.5 and tele[-1]['t'] - tele[0]['t'] > 1.5e6: break
    if not tele: raise SystemExit('控制板沒有回傳')
    base = tele[-1]['t']; ref0 = None; next_plan = 0.; armed = False; start = len(tele)
    clock = lambda: ((tele[-1]['t'] - base) & 0xFFFFFFFF) * 1e-6
    while clock() < seconds + 1.5:
        now = clock()
        if now >= next_plan:
            next_plan += .1; s = tele[-1]
            if ref0 is None: ref0 = now
            # 啟動前只送停在原地的曲線，啟動後才開始動
            moving = armed and s['state'] in (1, 2)
            if moving: cq, ct = up.plan(tele[-20:], now - ref0)
            else: cq, ct = FIT @ np.full(NS, s['q']), FIT @ np.full(NS, up.MGL * np.sin(s['q'])); ref0 = now
            seq += 1; queue.append((now + delay, curve_packet(seq, s['t'], cq, ct)))
        while queue and queue[0][0] <= now: link.write(queue.pop(0)[1])
        if not armed and now > .5: link.write(pack(MODE, b'\x01')); armed = True; ref0 = now
        pump(.002 if isinstance(link, VirtualLink) else .001)
        if tele[-1]['state'] == 3 or (armed and now > 1. and tele[-1]['state'] == 0): break
    link.write(pack(MODE, b'\x00')); pump(.02)
    x = tele[start:]; t = np.array([((r['t'] - base) & 0xFFFFFFFF) * 1e-6 for r in x]) - ref0
    q = np.array([r['q'] for r in x]); run = np.array([r['state'] in (1, 2) for r in x]); m = run & (t > 1)
    err = q - reference(t)[0]; done = bool(m.any() and t[m][-1] > seconds - 1)
    out = dict(rms=float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else None, peak=float(np.abs(err[m]).max()) if m.any() else None,
               done=done, fault=max(r['fault'] for r in x), coast=float(np.mean([r['state'] == 2 for r in x])), max_gap_us=x[-1]['max_gap'],
               tau_peak=float(max(abs(r['cmd']) for r in x)), vbus_max=float(max(r['vbus'] for r in x)))
    return (out, dict(t=t, q=q, ref=reference(t)[0], rows=x)) if log else out

# ---------- 上電檢查與力矩校正 ----------
def check(link, seconds=10.):
    """不啟動電機。用手慢慢轉擺臂，比較回報的角速度和角度的變化率；比例應該接近 1。"""
    tp, x, t = TeleParser(), [], 0.
    while t < seconds: link.wait(.05); t += .05; x += tp.feed(link.read())
    if not x: raise SystemExit('控制板沒有回傳')
    q, w = np.array([r['q'] for r in x]), np.array([r['w'] for r in x]); tt = np.unwrap(np.array([r['t'] for r in x], float), period=2 ** 32) * 1e-6
    g = np.gradient(q, tt); moved = np.ptp(q) > .3
    return dict(rate_hz=float((len(x) - 1) / (tt[-1] - tt[0])), vbus=x[-1]['vbus'], q=x[-1]['q'], temp=x[-1]['temp'],
                speed_scale=float(np.dot(w, g) / np.dot(g, g)) if moved else None, fault=FAULTS[x[-1]['fault']])

def push(link, steps=(0, 1, 2, 3, 4, 5)):
    """擺臂頂住拉力感測器，逐級加力矩，記下感測器讀數。用來核對電機說的力矩是不是真的。"""
    tp, seq, last, out = TeleParser(), 0, None, []
    link.write(pack(MODE, b'\x00')); link.write(pack(MODE, b'\x02')); link.write(pack(GAINS, struct.pack('<2f', 0, .5)))
    link.write(load_packet(dict(bias=0, amp=0, freq=1, phase=0, pulses=[(0, 0, 0.)] * 8)))
    for i in range(35): link.wait(.05); last = (tp.feed(link.read()) or [last])[-1]
    if last is None: raise SystemExit('控制板沒有回傳')
    for n, tau in enumerate(steps):
        got = []
        for i in range(30):
            seq += 1; link.write(curve_packet(seq, last['t'], FIT @ np.full(NS, last['q']), FIT @ np.full(NS, float(tau))))
            if n == 0 and i == 1: link.write(pack(MODE, b'\x01'))
            link.wait(.05); x = tp.feed(link.read()); last = (x or [last])[-1]
            if i >= 15: got += x
        if last['state'] != 1: break
        out.append(dict(cmd=tau, reported=float(np.mean([r['tau'] for r in got])), raw=float(np.mean([r['force'] for r in got]))))
    link.write(pack(MODE, b'\x00')); return dict(steps=out, fault=FAULTS[last['fault']])

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--port'); a.add_argument('--delay', type=float, default=0, help='ms')
    a.add_argument('--seed', type=int, default=0); a.add_argument('--seconds', type=float, default=20); a.add_argument('--no-load', action='store_true'); a.add_argument('--out')
    a.add_argument('--check', action='store_true', help='只讀不動'); a.add_argument('--push', action='store_true', help='力矩校正')
    a = a.parse_args(); link = SerialLink(a.port) if a.port else VirtualLink(a.seed, **(dict(mgl=400., q0=0.) if a.push else {}))
    if a.check or a.push: print(json.dumps((check if a.check else push)(link), ensure_ascii=False)); raise SystemExit
    load = make_load(np.random.default_rng(a.seed))
    if a.no_load: load = dict(bias=0, amp=0, freq=1, phase=0, pulses=[(0, 0, 0.)] * 8)
    r, log = trial(link, load, a.delay / 1000, seconds=a.seconds, log=True)
    print(json.dumps(r | dict(fault=FAULTS[r['fault']]), ensure_ascii=False))
    if a.out: json.dump(dict(result=r, rows=log['rows']), open(a.out, 'w'))
