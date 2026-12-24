"""保護與協議測試。python3 -m pytest -q test_bench.py，或直接 python3 test_bench.py"""
import struct
import numpy as np
import bench as b

def running(**kw):
    """啟動並用曲線把關節停在原地。"""
    l = b.VirtualLink(1, **kw); tp = b.TeleParser(); st = dict(seq=0, last=None)
    def step(s=.1, send=True, q=None, cq=None, t0=None, seq=None):
        end = 0.
        while end < s - 1e-9:
            if send and st['last']:
                st['seq'] += 1; x = st['last']; qq = x['q'] * 0 + (q if q is not None else 0.)
                l.write(b.curve_packet(st['seq'] if seq is None else seq, x['t'] if t0 is None else t0, b.FIT @ np.full(b.NS, qq) if cq is None else cq, np.zeros(b.K)))
            l.wait(.05); end += .05
            for x in tp.feed(l.read()): st['last'] = x
        return st['last']
    step(1.7, send=False); step(.1); l.write(b.pack(b.MODE, b'\x01')); x = step(.2)
    return l, step, x

def off(l): t = l.truth(); return not t['joint_on'] and not t['load_on']

def test_arms_and_protocol():
    l, step, x = running(); t = l.truth()
    assert x['state'] == 1 and x['fault'] == 0 and t['joint_on'] and t['load_on'] and t['rejected'] == 0
    x = step(1., q=.3); t = l.truth()                       # 走到 0.3 rad；兩份獨立的解碼要一致
    assert abs(x['q'] - t['q']) < .01 and abs(t['q'] - .3) < .06 and abs(x['tau'] - t['tau']) < .1 and abs(x['vbus'] - t['vbus']) < .3

def expect(name, l, step, ms, **kw):
    x = step(ms / 1000, **kw); assert b.FAULTS[x['fault']] == name and x['state'] == 3, (b.FAULTS[x['fault']], x['state'])
    assert off(l), '電機還開著'
    l.write(b.pack(b.MODE, b'\x01')); assert step(.1)['state'] == 3           # 沒清除故障就不能再啟動

def test_estop(): l, s, _ = running(); l.fault(estop=1); expect('急停', l, s, 50)
def test_joint_lost(): l, s, _ = running(); l.fault(joint_dead=1); expect('電機失聯', l, s, 50)
def test_load_lost(): l, s, _ = running(); l.fault(load_dead=1); expect('電機失聯', l, s, 50)
def test_hot(): l, s, _ = running(); l.fault(joint_hot=1); expect('過熱', l, s, 50)
def test_motor_fault(): l, s, _ = running(); l.fault(motor_fault=1); expect('電機自報故障', l, s, 50)
def test_over_voltage(): l, s, _ = running(); l.fault(vsupply=36.); expect('電壓異常', l, s, 100)
def test_overspeed(): l, s, _ = running(); l.kick(16.); expect('超速', l, s, 50)

def test_overangle():
    l, s, _ = running(); s(.5, q=.8); s(.5, q=1.1); expect('超角度', l, s, 800, q=1.6)

def test_host_lost():
    l, s, _ = running(); s(.3, q=.3); x = s(.7, send=False); assert x['state'] == 2 and abs(x['cmd']) < 1     # 先滑行
    expect('上層失聯', l, s, 1000, send=False)

def test_host_brief_loss_recovers():
    l, s, _ = running(); assert s(.6, send=False)['state'] == 2; assert s(.1)['state'] == 1

def test_bad_packets():
    l, s, x = running(); n = l.truth()['rejected']; good = b.curve_packet(10 ** 6, x['t'], np.full(b.K, 9.), np.zeros(b.K))
    l.write(good[:20] + bytes([good[20] ^ 1]) + good[21:]); s(.05)                                             # CRC 錯
    s(.05, cq=np.full(b.K, np.nan), seq=10 ** 6); s(.05, t0=(x['t'] - 500000) & 0xFFFFFFFF, seq=10 ** 6)          # NaN、過期
    s(.05, t0=x['t'] + 5 * 10 ** 6, seq=10 ** 6); s(.05, seq=1)                                                   # 來自未來、舊序號
    y = s(.1); assert l.truth()['rejected'] == n + 5 and y['state'] == 1 and abs(l.truth()['q']) < .05

def test_torque_clamped():
    l, s, _ = running(); s(.05, cq=np.eye(b.K)[0] * 6.3 * 1.); x = s(.05, cq=np.eye(b.K)[0] * 60); assert abs(x['cmd']) <= 6.0001

def test_refuses_to_arm():
    l = b.VirtualLink(1); l.wait(1.7); l.write(b.pack(b.MODE, b'\x01')); l.wait(.05); assert off(l)                 # 沒有曲線
    l, s, _ = running(q0=1.0, mgl=0., coul=1.); assert off(l)                                                                      # 曲線離目前角度太遠
    l = b.VirtualLink(1); l.fault(vsupply=20.); l.wait(1.7); l.write(b.pack(b.MODE, b'\x01')); l.wait(.05); assert off(l)

def test_restart_after_estop():
    l, s, _ = running(); l.fault(estop=1); s(2.); l.fault(estop=0); assert off(l)                                  # 放開急停不會自己動
    s(.5); assert off(l); s(2.); l.write(b.pack(b.MODE, b'\x02')); s(.2); l.write(b.pack(b.MODE, b'\x01')); assert s(.2)['state'] == 1

def test_board_dies():
    l, s, _ = running(); assert not off(l); t = l.truth()['t']; l.freeze(.05); assert off(l) and l.truth()['t'] > t    # 控制板當掉，電機靠自己的逾時停下

def test_clock_wrap():
    l, s, _ = running(t0=2 ** 32 - 3e6); x = s(3., q=.2); assert x['state'] == 1 and x['t'] < 2 ** 31 and abs(x['q'] - .2) < .06

def test_one_motor_reads_but_wont_arm():
    l = b.VirtualLink(1, q0=.4); l.fault(load_dead=1); tp = b.TeleParser(); l.wait(2.5); x = tp.feed(l.read())[-1]
    assert abs(x['q'] - l.truth()['q']) < .01
    l.write(b.curve_packet(1, x['t'], b.FIT @ np.full(b.NS, x['q']), np.zeros(b.K))); l.write(b.pack(b.MODE, b'\x01')); l.wait(.05); assert off(l)

FAST = dict(mgl=400., heat_speed=20.)                   # 熱加速 20 倍，控制照原速

def test_heat_trips_at_70():
    l = b.VirtualLink(1, **FAST); r = b.heat(l, 6., cool=5, speed=20.); on = [x for x in r['rows'] if x['on']]; t = l.truth()
    assert r['end'] == '過熱', r['end']
    peak = max(x['temp'] for x in r['rows']); assert 69 < peak < 71, peak
    assert off(l) and t['coil'] < 55 and r['rows'][-1]['temp'] < 55                                     # 停下、降溫、沒有自己重啟
    l.write(b.pack(b.MODE, b'\x01')); l.wait(.1); assert off(l)
    assert .9 < r['force_left_end'] < 1 and abs(on[-1]['load_temp'] - 25) < 1                           # 兩個電機的溫度沒有混在一起

def test_heat_settles():
    l = b.VirtualLink(1, **FAST); r = b.heat(l, 3., cool=1, speed=20.); assert r['end'] == '溫度已穩定', r['end']
    # 「2 分鐘內變化不到 0.5°C」比真正的終點早停，會低估約 2°C，低估不能更多
    a = r['at_end']; assert 0 < 25 + .6 * 9 * 2.5 - a['temp'] < 2.5 and 0 < 25 + .6 * 9 * 1.5 - a['shell'] < 2.5 and abs(a['ambient'] - 25) < .5

def test_shell_and_load_heat_trip():
    l, s, _ = running(ambient=66.); assert off(l)
    l, s, _ = running(); l.fault(load_hot=1); expect('過熱', l, s, 50)

def test_heat_refuses_and_slips():
    l = b.VirtualLink(1, **FAST); l.fault(shell_open=1); l.wait(.1); assert '熱敏電阻' in b.heat(l, 3.)['end'] and off(l)
    l = b.VirtualLink(1, mgl=0.); r = b.heat(l, 3., cool=.02); assert r['end'] in ('擺臂滑脫', '超速', '超角度') and off(l), r['end']

if __name__ == '__main__':
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            try: f(); print('通過', k)
            except AssertionError as e: bad += 1; print('失敗', k, e)
    raise SystemExit(bad)
