{
// 信號檢視器：signals.json 描述 signals.bin / spikes.bin 裡每個陣列的位置、取樣率和比例
const $ = i => document.getElementById(i), esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const MOVE = { RF: ['屈髖、伸膝', '股直肌'], BF: ['伸髖、屈膝', '股二頭肌長頭'], VAS: ['伸膝', '股四頭肌'], BFS: ['屈膝', '股二頭肌短頭'], GAS: ['屈膝、蹬踝', '腓腸肌'], SOL: ['蹬踝', '比目魚肌'], TA: ['勾踝', '脛骨前肌'], abd: ['外展、內收', '側擺電機'], hip: ['前後擺腿', '髖電機'] };
const LEG = { FL: '左前腿', FR: '右前腿', RL: '左後腿', RR: '右後腿' }, JN = ['側擺', '髖', '膝', '踝'];
const SEE = ['六個站的位置，和一條規則：燈最多那站的牌子說謊。牌子都還沒讀。', '讀到 F（1 盞燈，雙數線索）和 C（4 盞燈，在 E 的北邊）。', '無線電更正規則：說謊的是燈最少的那塊，不是最多的。', '讀到 B：3 盞燈，在 E 的西邊。', '讀到 D：2 盞燈，不是藍色站。'];
const WIN = [[60, '全程'], [10, '10 秒'], [2, '2 秒'], [.3, '0.3 秒']];
// 每一格：更新頻率、六個場地裡走完幾個（results/scales.json、scales_reflex.json）
const HOLD = [['身體速度與轉向', [['每秒 5 次', 6], ['2 次', 6], ['1 次', 6], ['0.5 次', 6], ['0.25 次', 0]]], ['肌肉驅動', [['每秒 100 次', 6], ['50 次', 6], ['25 次', 2], ['12.5 次', 0]]], ['肌肉驅動，中間靠反射', [['每秒 50 次', 6], ['25 次', 6], ['12.5 次', 0]]], ['關節力矩', [['每秒 100 次', 5], ['50 次', 0], ['25 次', 0]]], ['只播固定波形', [['不看身體', 0]]]];
const REFS = [
  ['FAST', 'https://arxiv.org/abs/2501.09747', '把 1 秒動作做餘弦變換，先發低頻係數，再發高頻係數。雙臂 50 Hz 的動作從 700 個符號壓到 53 個', '用符號指定尺度，不是逐點描波形'],
  ['π0', 'https://arxiv.org/abs/2410.24164', '大模型接一個連續動作頭，一次生成 50 步動作，最高 50 Hz', '離散推理與連續輸出分成兩個頭'],
  ['GR00T N1', 'https://arxiv.org/abs/2503.14734', '慢系統 10 Hz 看圖和語言，快系統 120 Hz 出動作', '上層傳中間特徵，不只傳文字'],
  ['Helix 02', 'https://figure.ai/news/helix-02', '三層：慢速推理目標，200 Hz 出全身關節目標，1 kHz 做平衡與執行', '骨架和我們一樣，但底層是在模擬裡學出來的'],
  ['即時動作接力', 'https://arxiv.org/abs/2506.07339', '一邊執行舊動作，一邊生成新動作並接上，延遲超過 300 毫秒仍穩', '大模型思考時身體不停，接縫不跳'],
  ['ODE Policy', 'https://arxiv.org/abs/2611.01729', '不輸出動作，輸出動作的變化率再積分。20 Hz 訓練的模型改以 80 Hz 執行，成功率只從 94.0% 變成 93.3%', '連續性由結構保證，頻率可以自由換'],
  ['λ-hold', 'https://arxiv.org/abs/2608.17030', '90 塊肌肉，離散地發「開始用力的長度」，最多保持 0.15 秒，中間由牽張反射連續出力', '最貼近我們：上面的反射實驗就是照這個思路做的'],
  ['Clone Robotics 與清華', 'https://arxiv.org/abs/2611.33460', '模擬人體約 700 塊肌肉，每秒 50 次肌肉命令即可追蹤全身動作', '和我們測到的 50 次一致，但也只是模擬'],
  ['離散動作能否做好連續控制', 'https://arxiv.org/abs/2610.20429', '最簡單的分格離散動作，成功率可以追平甚至超過連續輸出', '離散本身不是瓶頸，各維度之間要協調才是']];
let J, A = {}, SP, t = 21.2, win = 2, playing = false, sel = 2, leg = 0, last = 0, col, dirty = true;
const css = () => { const g = n => { const e = document.createElement('i'); e.style.color = `var(--${n})`; document.body.append(e); const c = getComputedStyle(e).color; e.remove(); return c; }; col = Object.fromEntries(['bg', 'ink', 'dim', 'line', 'soft', 'dis', 'con', 'mot', 'sel'].map(n => [n, g(n)])); dirty = true; };
const at = (k, c, x) => { const a = A[k], f = Math.max(0, Math.min(a.n - 1.001, (x - (a.hz == 50 ? J.t0b : J.t0)) * a.hz)), i = f | 0, u = f - i; return (a.d[i * a.ch + c] * (1 - u) + a.d[(i + 1) * a.ch + c] * u) * a.s; };
const ctx = c => { const w = c.clientWidth, h = c.clientHeight, r = Math.min(2, devicePixelRatio || 1); if (c.width != Math.round(w * r) || c.height != Math.round(h * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); } const g = c.getContext('2d'); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h); g.font = '13px "Noto Sans TC","PingFang TC",sans-serif'; g.textBaseline = 'middle'; g.lineJoin = 'round'; return [g, w, h]; };
const span = () => { if (win > 50) return [J.t0, J.t1]; const a = Math.max(J.t0, Math.min(J.t1 - win, t - win * .7)); return [a, a + win]; };
// 連續曲線：每個像素取這段時間裡的最大與最小，縮小時不會漏掉尖峰
function curve(g, k, c, a, b, x0, w, Y, color, lw = 2) {
  const m = A[k], n = Math.max(2, Math.round(w)), T0 = m.hz == 50 ? J.t0b : J.t0; g.beginPath();
  if ((b - a) * m.hz > n * 1.5) { for (let p = 0; p < n; p++) { let i = Math.max(0, Math.floor((a + (b - a) * p / n - T0) * m.hz)), e = Math.min(m.n, Math.ceil((a + (b - a) * (p + 1) / n - T0) * m.hz)), lo = 1e9, hi = -1e9; for (; i < e; i++) { const v = m.d[i * m.ch + c]; if (v < lo) lo = v; if (v > hi) hi = v; } if (hi < lo) continue; g.lineTo(x0 + p, Y(lo * m.s)); g.lineTo(x0 + p, Y(hi * m.s)); } lw = 1; }
  else for (let p = 0; p <= n; p += 2) g.lineTo(x0 + p, Y(at(k, c, a + (b - a) * p / n)));
  g.strokeStyle = color; g.lineWidth = lw; g.stroke();
}
const maxOf = (k, cs) => { const m = A[k]; let v = 1e-9; for (const c of cs) for (let i = c; i < m.d.length; i += m.ch) v = Math.max(v, Math.abs(m.d[i])); return v * m.s; };
const memo = {}, mx = (k, cs) => memo[k + cs] ??= maxOf(k, cs);
const cursor = (g, x, y0, y1) => { g.strokeStyle = col.ink; g.lineWidth = 1; g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y1); g.stroke(); };
const axis = (g, a, b, x0, w, y) => { const st = [.05, .1, .5, 1, 2, 5, 10, 20].find(s => (b - a) / s <= Math.max(3, w / 90)); g.fillStyle = col.dim; g.textAlign = 'center'; for (let q = Math.ceil(a / st) * st; q <= b; q += st) { const x = x0 + (q - a) / (b - a) * w; if (x > x0 + 14 && x < x0 + w - 14) g.fillText(q.toFixed(st < 1 ? (st < .1 ? 2 : 1) : 0) + ' 秒', x, y); } g.textAlign = 'left'; };
const cur = () => { let i = -1; J.decisions.forEach((d, k) => { if (t >= d.t) i = k; }); return i; };
const cmdText = d => Object.entries(d.cmd).filter(([k]) => k != 'wait').map(([k, v]) => k == 'queue' ? (v.length ? '依序走 ' + v.join('→') : '清空路線') : k == 'dock' ? (v ? '對接 ' + v : '先不對接') : k + ' ' + v).join('，');

function overview() {
  const [g, w, h] = ctx($('over')), X = q => 2 + (q - J.t0) / (J.t1 - J.t0) * (w - 4), [a, b] = span();
  g.fillStyle = col.soft; g.fillRect(0, 12, w, 20); if (win < 50) { g.fillStyle = col.line; g.fillRect(X(a), 12, X(b) - X(a), 20); }
  J.decisions.forEach((d, i) => { g.globalAlpha = .35; g.fillStyle = col.dis; g.fillRect(X(d.seen), 17, X(d.t) - X(d.seen), 10); g.globalAlpha = 1; g.fillRect(X(d.t) - 1.5, 10, 3, 24); });
  g.fillStyle = col.dim; g.fillText('淺橙＝思考，橙線＝命令生效', 2, 44); cursor(g, X(t), 4, 34); g.fillStyle = col.ink; g.beginPath(); g.arc(X(t), 6, 5, 0, 7); g.fill();
}
function ladder() {
  const [g, W, H] = ctx($('ladder')), nar = W < 620, x0 = nar ? 0 : 236, w = W - x0 - 2, [a, b] = span(), X = q => x0 + (q - a) / (b - a) * w, m = sel < 28 ? sel : leg * 7 + 2, L = m / 7 | 0, mu = J.mus[m % 7], jt = { RF: 2, BF: 2, VAS: 2, BFS: 2, GAS: 3, SOL: 3, TA: 3 }[mu], ex = J.layers;
  const rows = [['大模型的命令', `全程 ${ex.llm.n} 次`, 1], ['本地導航：轉向速度', '每秒 10 次', 1], ['脊髓抹平後的轉向速度', '每秒 500 次', 0], [`${LEG[J.legs[L]]} ${mu}：神經驅動`, '每秒 500 次', 0], ['運動單位放電', '一點一個脈衝，120 個裡畫 30 個', 1], ['肌肉張力', '脈衝被抽動濾平', 0], [JN[jt] + '關節角度', '張力推著骨頭轉', 0]], rh = (H - 22) / rows.length;
  g.save(); rows.forEach(([n, s, dis], r) => {
    const y = r * rh, top = y + (nar ? 24 : 8), bot = y + rh - 8, hh = bot - top; g.strokeStyle = col.line; g.lineWidth = 1; g.beginPath(); g.moveTo(0, y + .5); g.lineTo(W, y + .5); g.stroke();
    g.fillStyle = dis ? col.dis : col.con; g.fillRect(0, y + (nar ? 8 : 14), 5, nar ? 12 : 36); g.fillStyle = col.ink; g.font = '500 15px "Noto Sans TC","PingFang TC",sans-serif'; g.fillText(n, 12, y + (nar ? 14 : 22)); const nw = g.measureText(n).width; g.font = '13px "Noto Sans TC","PingFang TC",sans-serif'; g.fillStyle = col.dim; g.fillText(s, nar ? 22 + nw : 12, y + (nar ? 14 : 42));
    g.save(); g.beginPath(); g.rect(x0, y, w, rh); g.clip();
    if (r == 0) { J.decisions.forEach((d, i) => { const e = i + 1 < J.decisions.length ? J.decisions[i + 1].t : J.t1, p = X(d.t), q = X(e); if (q < x0 || p > x0 + w) return; g.fillStyle = col.dis; g.fillRect(p, top + 4, 3, hh - 8); g.globalAlpha = .16; g.fillRect(p, top + 4, q - p - 2, hh - 8); g.globalAlpha = 1; g.fillStyle = col.ink; const tx = Math.max(p, x0) + 10; g.save(); g.beginPath(); g.rect(p, y, q - p - 6, rh); g.clip(); g.fillText(cmdText(d), tx, (top + bot) / 2); g.restore(); }); }
    if (r == 1) { const Y = v => (top + bot) / 2 - v / .75 * hh / 2; g.strokeStyle = col.dis; g.lineWidth = 2; g.beginPath(); const N = J.nav; let i = N.findIndex(z => z[0] > a); i = Math.max(0, (i < 0 ? N.length : i) - 1); let v = N[i][3]; g.moveTo(x0, Y(v)); for (; i < N.length && N[i][0] <= b; i++) { g.lineTo(X(N[i][0]), Y(v)); v = N[i][3]; g.lineTo(X(N[i][0]), Y(v)); } g.lineTo(x0 + w, Y(v)); g.stroke(); }
    if (r == 2) curve(g, 'cs', 2, a, b, x0, w, v => (top + bot) / 2 - v / .75 * hh / 2, col.con);
    if (r == 3) curve(g, 'E', m, a, b, x0, w, v => bot - v / mx('E', [m]) * hh, col.con);
    if (r == 4) if (SP) { const s = J.spikes, i0 = Math.max(0, Math.floor((a - J.t0) * s.hz)), i1 = Math.min(s.n, Math.ceil((b - J.t0) * s.hz)), dn = i1 - i0, px = w / dn, dense = px < .6; g.fillStyle = col.dis; for (let i = i0; i < i1; i += dense ? Math.ceil(.6 / px) : 1) for (let u = 0; u < s.units; u++) if (SP[(i * J.names.length + m) * s.bytes + (u >> 3)] >> (7 - (u & 7)) & 1) g.fillRect(x0 + (i - i0) * px, bot - (u + 1) * hh / s.units, Math.max(1, Math.min(2.5, px)), Math.max(1.4, hh / s.units - .6)); } else { g.fillStyle = col.dim; g.fillText('脈衝讀取中', x0 + 10, (top + bot) / 2); }
    if (r == 5) curve(g, 'F', m, a, b, x0, w, v => bot - v / mx('F', [m]) * hh, col.con);
    if (r == 6) { const c = L * 4 + jt, [lo, hi] = rng('q', c); curve(g, 'q', c, a, b, x0, w, v => bot - (v - lo) / (hi - lo) * hh, col.con); }
    g.restore();
    const v = r == 1 ? null : r == 2 ? at('cs', 2, t).toFixed(2) + ' rad/s' : r == 3 ? Math.round(at('E', m, t) * 100) + '%' : r == 5 ? at('F', m, t).toFixed(0) + ' N' : r == 6 ? at('q', L * 4 + jt, t).toFixed(1) + '°' : null; if (v) { g.fillStyle = col.ink; g.font = '500 15px "Noto Sans TC",sans-serif'; if (nar) { g.textAlign = 'right'; g.fillText(v, W, y + 14); g.textAlign = 'left'; } else g.fillText(v, 12, y + 62); g.font = '13px "Noto Sans TC","PingFang TC",sans-serif'; }
  }); g.restore(); cursor(g, X(t), 0, H - 22); axis(g, a, b, x0, w, H - 9);
}
const rng = (k, c) => memo['r' + k + c] ??= (() => { const m = A[k]; let lo = 1e9, hi = -1e9; for (let i = c; i < m.d.length; i += m.ch) { lo = Math.min(lo, m.d[i]); hi = Math.max(hi, m.d[i]); } return [lo * m.s, hi * m.s]; })();
let cells = [];
function grid() {
  const [g, W, H] = ctx($('grid')), nar = W < 640, legs = nar ? [leg] : [0, 1, 2, 3], lab = nar ? 118 : 128, top = 24, rows = [...J.mus, ...J.mot], rh = (H - top - 20) / 9, cw = (W - lab) / legs.length, [a, b] = span(); cells = [];
  legs.forEach((L, c) => { const x0 = lab + c * cw; g.fillStyle = col.ink; g.font = '500 14px "Noto Sans TC","PingFang TC",sans-serif'; g.fillText(LEG[J.legs[L]], x0, 10); g.font = '13px "Noto Sans TC","PingFang TC",sans-serif'; });
  rows.forEach((n, r) => { const y = top + r * rh, mo = r > 6; g.strokeStyle = col.line; g.lineWidth = 1; g.beginPath(); g.moveTo(0, y + .5); g.lineTo(W, y + .5); g.stroke(); g.fillStyle = mo ? col.mot : col.con; g.fillRect(0, y + 10, 4, rh - 20); g.fillStyle = col.ink; g.font = '500 14px "Noto Sans TC",sans-serif'; g.fillText(MOVE[n][0], 10, y + rh / 2 - 9); g.font = '13px "Noto Sans TC","PingFang TC",sans-serif'; g.fillStyle = col.dim; g.fillText(mo ? MOVE[n][1] : n + ' ' + MOVE[n][1].slice(0, 6), 10, y + rh / 2 + 10);
    const k = mo ? 'tm' : 'F', ch = L => mo ? L * 2 + r - 7 : L * 7 + r, M = mx(k, [0, 1, 2, 3].map(ch));
    legs.forEach((L, c) => { const x0 = lab + c * cw, w = cw - 12, id = mo ? 28 + ch(L) : ch(L); if (id == sel) { g.fillStyle = col.soft; g.fillRect(x0 - 4, y + 2, w + 8, rh - 3); g.strokeStyle = col.ink; g.strokeRect(x0 - 3.5, y + 2.5, w + 7, rh - 4); }
      const Y = mo ? v => y + rh / 2 - v / M * (rh / 2 - 6) : v => y + rh - 5 - v / M * (rh - 12); if (mo) { g.strokeStyle = col.line; g.beginPath(); g.moveTo(x0, y + rh / 2); g.lineTo(x0 + w, y + rh / 2); g.stroke(); }
      curve(g, k, ch(L), a, b, x0, w, Y, mo ? col.mot : col.con, 1.8); const xt = x0 + (t - a) / (b - a) * w; g.fillStyle = col.ink; g.beginPath(); g.arc(xt, Y(at(k, ch(L), t)), 3, 0, 7); g.fill(); cells.push([x0 - 4, y, w + 8, rh, id, L]); }); });
  legs.forEach((L, c) => axis(g, a, b, lab + c * cw, cw - 12, H - 8));
}
const info = () => sel < 28 ? { mo: 0, L: sel / 7 | 0, n: J.mus[sel % 7] } : { mo: 1, L: (sel - 28) >> 1, n: J.mot[sel & 1] };
function joint() {
  const { mo, L, n } = info(), j = mo ? (sel & 1) : -1; $('jh').textContent = `${LEG[J.legs[L]]}：${mo ? '' : n + ' '}${MOVE[n][1]}怎樣作用在關節上`; $('bw').hidden = !!mo;
  const dq = c => (at('q', c, t + .01) - at('q', c, t - .01)) / .02;
  let s; if (mo) { const T = at('tm', sel - 28, t), w = dq(L * 4 + j), p = T * w * Math.PI / 180; s = `現在輸出 ${T.toFixed(1)} N·m，關節以 ${Math.abs(w).toFixed(0)}°/秒轉動，${Math.abs(T) < .3 ? '幾乎沒出力' : Math.abs(w) < 15 ? '撐住不動' : p > 0 ? '順著轉動方向推' : '逆著轉動方向剎車'}。`; }
  else { const F = at('F', sel, t), M = J.Fmax[sel], v = (at('lm', sel, t + .01) - at('lm', sel, t - .01)) / .02, tq = [1, 2, 3].map(k => [k, F * at('R', sel * 3 + k - 1, t) / 1e3]).filter(z => Math.abs(at('R', sel * 3 + z[0] - 1, t)) > .5); s = `現在張力 ${F.toFixed(0)} N（最大 ${M.toFixed(0)} N），${F < .03 * M ? '放鬆' : v < -8 ? '縮短出力' : v > 8 ? '被拉長，在剎車' : '長度不變，撐住'}；` + tq.map(([k, T]) => `對${JN[k]}關節 ${T >= 0 ? '+' : '−'}${Math.abs(T).toFixed(1)} N·m，關節 ${at('q', L * 4 + k, t).toFixed(0)}°、${dq(L * 4 + k) >= 0 ? '+' : '−'}${Math.abs(dq(L * 4 + k)).toFixed(0)}°/秒`).join('；') + '。'; }
  $('now').textContent = s; legView(L, mo, j); if (!mo) bundles(); traces(mo, L, n, j);
}
function legView(L, mo, j) {
  const [g, W, H] = ctx($('leg')), sc = Math.min(W / 300, H / 400), X = x => W * .42 + x * sc, Y = z => 50 * sc - z * sc, P = (k, c) => [X(at(k, c, t)), Y(at(k, c + 1, t))], B = [0, 1, 2, 3].map(i => P('bone', (L * 4 + i) * 2));
  g.lineCap = 'round'; g.strokeStyle = col.line; g.lineWidth = 16 * sc; g.beginPath(); B.forEach(p => g.lineTo(...p)); g.stroke(); g.fillStyle = col.soft; g.strokeStyle = col.line; g.lineWidth = 2; g.beginPath(); g.ellipse(X(-20), Y(12), 125 * sc, 34 * sc, 0, 0, 7); g.fill(); g.stroke();
  for (let i = 0; i < 7; i++) { const m = L * 7 + i, F = at('F', m, t) / J.Fmax[m], on = m == sel; g.beginPath(); for (let k = 0; k < J.kp; k++) g.lineTo(...P('path', (m * J.kp + k) * 2)); g.strokeStyle = on ? col.ink : col.con; g.globalAlpha = on ? 1 : .35 + .5 * Math.min(1, F * 2); g.lineWidth = (1.5 + 14 * F) * sc; g.stroke(); g.globalAlpha = 1; }
  B.slice(0, 3).forEach((p, i) => { const c = L * 4 + i + 1, q = at('q', c, t); g.fillStyle = col.bg; g.strokeStyle = col.ink; g.lineWidth = 2; g.beginPath(); g.arc(...p, 7 * sc, 0, 7); g.fill(); g.stroke(); g.fillStyle = col.ink; g.font = '500 15px "Noto Sans TC",sans-serif'; const r = i == 1; g.textAlign = r ? 'left' : 'right'; g.fillText(`${JN[i + 1]} ${q.toFixed(0)}°`, p[0] + (r ? 24 : -24) * sc, p[1] + (i ? 0 : 6)); g.textAlign = 'left'; });
  if (mo) { const T = at('tm', sel - 28, t), p = B[0], r = 30 * sc, e = Math.min(2.6, Math.abs(T) / 8 * 2.6); if (e > .05) { g.strokeStyle = col.mot; g.lineWidth = 5; g.beginPath(); g.arc(...p, r, Math.PI / 2, Math.PI / 2 + (T > 0 ? e : -e), T < 0); g.stroke(); } }
  const con = A.con.d[Math.max(0, Math.min(A.con.n - 1, Math.round((t - J.t0) * 200))) * 4 + L] > 0; g.strokeStyle = con ? col.ink : col.line; g.lineWidth = 3; g.beginPath(); g.moveTo(B[3][0] - 60 * sc, B[3][1] + (con ? 12 : 30) * sc); g.lineTo(B[3][0] + 60 * sc, B[3][1] + (con ? 12 : 30) * sc); g.stroke(); g.fillStyle = col.dim; g.font = '14px "Noto Sans TC",sans-serif'; g.fillText(con ? '踩地' : '離地', B[3][0] + 66 * sc, B[3][1] + (con ? 12 : 30) * sc); g.fillText('前 →', W - 44, H - 12);
}
function bundles() {
  const [g, W, H] = ctx($('bund')), M = mx('Ff', Array.from({ length: 32 }, (_, i) => sel * 32 + i)), bw = W / 32; let s = 0, lo = 1e9, hi = 0; for (let i = 0; i < 32; i++) { const v = at('Ff', sel * 32 + i, t); s += v; lo = Math.min(lo, v); hi = Math.max(hi, v); const h = v / M * (H - 24); g.fillStyle = col.con; g.beginPath(); g.roundRect(i * bw + 1, H - 2 - h, bw - 2, h, [Math.min(4, h), Math.min(4, h), 0, 0]); g.fill(); } g.strokeStyle = col.line; g.beginPath(); g.moveTo(0, H - 1); g.lineTo(W, H - 1); g.stroke(); $('bh').textContent = `32 條肌束各自的張力：現在 ${lo.toFixed(1)} 到 ${hi.toFixed(1)} N`;
}
function traces(mo, L, n, j) {
  const [g, W, H] = ctx($('jt')), [a, b] = span(), rows = [];
  if (mo) rows.push(['輸出力矩 N·m', 'tm', sel - 28, col.mot, 1], [`${JN[j]}關節角度 °`, 'q', L * 4 + j, col.con]);
  else { const k = { RF: [1, 2], BF: [1, 2], VAS: [2], BFS: [2], GAS: [2, 3], SOL: [3], TA: [3] }[n]; rows.push(['張力 N', 'F', sel, col.con], ['纖維長度變化 mm（往下＝縮短）', 'lm', sel, col.con], ['肌腱（魚線）被拉長 mm', 'ts', sel, col.con], ...k.map(q => [`${JN[q]}關節角度 °`, 'q', L * 4 + q, col.con])); }
  const rh = (H - 20) / rows.length; rows.forEach(([lab, k, c, color, z], r) => { const y = r * rh, top = y + 26, bot = y + rh - 6, [lo, hi] = rng(k, c), Y = v => bot - (v - lo) / (hi - lo || 1) * (bot - top); g.strokeStyle = col.line; g.lineWidth = 1; g.beginPath(); g.moveTo(0, y + .5); g.lineTo(W, y + .5); if (lo < 0 && hi > 0) { g.moveTo(0, Y(0)); g.lineTo(W, Y(0)); } g.stroke(); g.fillStyle = col.dim; g.font = '14px "Noto Sans TC","PingFang TC",sans-serif'; g.fillText(lab, 0, y + 14); g.fillStyle = col.ink; g.textAlign = 'right'; g.font = '500 15px "Noto Sans TC",sans-serif'; g.fillText(at(k, c, t).toFixed(1), W, y + 14); g.textAlign = 'left'; curve(g, k, c, a, b, 0, W, Y, color); });
  cursor(g, (t - a) / (b - a) * W, 0, H - 20); g.font = '13px "Noto Sans TC",sans-serif'; axis(g, a, b, 0, W, H - 8);
}
let shown = -2;
function llm() {
  const i = Math.max(0, cur()); if (i == shown) return; shown = i; const d = J.decisions[i]; $('see').textContent = SEE[i] || ''; $('why').textContent = d.note; $('cmd').textContent = JSON.stringify(Object.fromEntries(Object.entries(d.cmd).filter(([k]) => k != 'wait'))); $('lat').textContent = `第 ${d.seen} 秒看到，想了 ${d.think} 秒，第 ${d.t} 秒生效。想的時候身體照舊命令繼續走。`; $('obs').textContent = d.obs; document.querySelectorAll('#steps button').forEach((b, k) => b.setAttribute('aria-pressed', k == i));
}
function draw() { $('clock').textContent = t.toFixed(2) + ' 秒'; $('over').setAttribute('aria-valuenow', t.toFixed(1)); overview(); llm(); ladder(); grid(); joint(); window.sync3d?.(t, sel, sel < 28 ? sel / 7 | 0 : (sel - 28) >> 1); }
function loop(now) { const dt = Math.min(.1, (now - last) / 1e3); last = now; if (playing) { t += dt * +$('rate').value; if (t > J.t1) { t = J.t0; } dirty = true; } if (dirty) { dirty = false; draw(); } requestAnimationFrame(loop); }
const go = x => { t = Math.max(J.t0, Math.min(J.t1, x)); dirty = true; }, toggle = v => { playing = v; $('play').textContent = v ? '暫停' : '播放'; };
async function get(u, show) { const r = await fetch(u); if (!r.ok) throw Error(u); const rd = r.body.getReader(), P = []; let n = 0; for (;;) { const { done, value } = await rd.read(); if (done) break; P.push(value); n += value.length; if (show) $('clock').textContent = `讀取 ${(n / 1e6).toFixed(1)} MB`; } const o = new Uint8Array(n); let k = 0; P.forEach(p => { o.set(p, k); k += p.length; }); return o; }
async function start() {
  $('hold').innerHTML = HOLD.map(([n, r]) => `<div>${n}</div><div class="r">${r.map(([f, k]) => `<span class="${k == 6 ? 'ok' : k ? '' : 'no'}">${f}：${k}/6</span>`).join('')}</div>`).join('');
  $('refs').innerHTML = REFS.map(([n, u, a, b]) => `<tr><td data-l="做法"><a href="${u}">${n}</a></td><td data-l="連接方式">${a}</td><td data-l="借什麼">${b}</td></tr>`).join('');
  css(); new MutationObserver(css).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] }); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', css); J = await (await fetch('data/signals.json')).json(); const b = (await get('data/signals.bin', true)).buffer;
  for (const [k, m] of Object.entries(J.arrays)) A[k] = { ...m, d: m.u8 ? new Uint8Array(b, m.off, m.n * m.ch) : new Int16Array(b, m.off, m.n * m.ch) };
  $('steps').innerHTML = J.decisions.map((d, i) => `<button data-i="${i}">第 ${i + 1} 次　${d.t} 秒</button>`).join(''); $('steps').onclick = e => { const x = e.target.closest('button'); if (x) go(J.decisions[+x.dataset.i].t + .01); };
  $('zoom').innerHTML = WIN.map(([v, n]) => `<button data-v="${v}" aria-pressed="${v == win}">${n}</button>`).join(''); $('zoom').onclick = e => { const x = e.target.closest('button'); if (!x) return; win = +x.dataset.v; [...$('zoom').children].forEach(y => y.setAttribute('aria-pressed', y == x)); dirty = true; };
  $('legs').innerHTML = J.legs.map((l, i) => `<button data-i="${i}" aria-pressed="${!i}">${LEG[l]}</button>`).join(''); const legBtn = () => [...$('legs').children].forEach((y, k) => y.setAttribute('aria-pressed', k == leg)); $('legs').onclick = e => { const x = e.target.closest('button'); if (!x) return; leg = +x.dataset.i; sel = sel < 28 ? leg * 7 + sel % 7 : 28 + leg * 2 + (sel & 1); legBtn(); dirty = true; };
  $('play').onclick = () => toggle(!playing); const o = $('over'), mv = e => { const r = o.getBoundingClientRect(); go(J.t0 + (e.clientX - r.left) / r.width * (J.t1 - J.t0)); }; o.style.touchAction = 'none'; o.onpointerdown = e => { o.setPointerCapture(e.pointerId); toggle(false); mv(e); }; o.onpointermove = e => { if (e.buttons) mv(e); }; o.onkeydown = e => { const s = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (s) { e.preventDefault(); go(t + s * Math.min(1, win / 20)); } };
  $('grid').onclick = e => { const r = $('grid').getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, c = cells.find(c => x >= c[0] && x < c[0] + c[2] && y >= c[1] && y < c[1] + c[3]); if (c) { sel = c[4]; leg = c[5]; legBtn(); dirty = true; } };
  const ro = new ResizeObserver(() => { dirty = true; }); document.querySelectorAll('canvas').forEach(c => ro.observe(c)); document.fonts?.ready.then(() => { dirty = true; });
  window.viewer = { go, toggle, redraw: () => { dirty = true; }, zoom: v => { win = v; dirty = true; }, pick: s => { sel = s; dirty = true; } };
  requestAnimationFrame(loop); SP = await get('data/spikes.bin'); dirty = true;
}
start().catch(e => { $('clock').textContent = '讀取失敗，請重新整理'; console.error(e); });
}
