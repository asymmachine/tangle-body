// 拉線手 3D 回放：資料由 sim/tendon/export.py 產生
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
const $ = i => document.getElementById(i), raw = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const i16 = s => new Int16Array(raw(s).buffer), u16 = s => new Uint16Array(raw(s).buffer), get = f => fetch(`./data/${f}.json`).then(r => { if (!r.ok) throw Error(f); return r.json(); });
const SCENES = {
  all: ['24 个关节一起动', '每个关节各按自己的节奏动，浅色虚影是目标位置。换成 20 毫秒延迟，看不同控制方式怎么反应。', [['控制', [['local', '分层'], ['own', '各管各的'], ['qp_plus', '集中控制（加强）']]], ['延迟', [['', '5 毫秒'], ['-d20', '20 毫秒']]]]],
  single: ['只动一根手指', '一根手指弯曲时，其他手指应该不动。它们的线都穿过手腕，所以手腕的电机也要跟着用力。', [['', [['local', '分层']]]]],
  grasp: ['握住再翻掌', '握住 200 克的圆柱，翻成掌心朝下，再摇手腕 3 秒。翻掌是用转动重力方向来模拟的，所以画面里手没有翻过来。', [['', [['local', '分层']]]]],
  cut: ['断一条线', '第 1.5 秒，拉食指根部弯曲的线断掉。', [['', [['blind', '不检测断线'], ['watch', '检测后重新分配']]]]] };
const NAMES = { ff: '食指', mf: '中指', rf: '无名指', lf: '小指', th: '拇指', wr: '手腕' };
let sc = 'all', pick = { all: ['local', ''], single: ['local'], grasp: ['local'], cut: ['watch'] }, D = null, G, t = 0, on = !matchMedia('(prefers-reduced-motion: reduce)').matches, rate = 1, cache = {}, bones = true;
const stage = $('stage'), R = new THREE.WebGLRenderer({ antialias: true, alpha: true }); R.setPixelRatio(Math.min(devicePixelRatio, 2)); stage.prepend(R.domElement);
const S = new THREE.Scene(), cam = new THREE.PerspectiveCamera(32, 1, .01, 10); cam.up.set(0, 0, 1); cam.position.set(.56, -.5, .5);
S.add(new THREE.HemisphereLight(0xffffff, 0x6b8aa5, 2.2)); const sun = new THREE.DirectionalLight(0xffffff, 2.4); sun.position.set(.5, -.6, 1.5); S.add(sun);
const O = new OrbitControls(cam, R.domElement); O.target.set(.235, -.01, .0); O.enableZoom = false; O.enablePan = false; O.update();
const skin = new THREE.MeshStandardMaterial({ color: 0xf4f7fa, roughness: .5, metalness: .1, transparent: true, opacity: .5, depthWrite: false }), solid = new THREE.MeshStandardMaterial({ color: 0xe9eef3, roughness: .55, metalness: .1 }), ghost = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: .16, depthWrite: false });
const can = new THREE.Mesh(new THREE.CylinderGeometry(.026, .026, .12, 40).rotateX(Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0xffd9b8, roughness: .7, transparent: true, opacity: .85 })); S.add(can);
let bodies = [], ghosts = [], tubes, bars = []; const cold = new THREE.Color(0x0c3a63), hot = new THREE.Color(0xff5a00), tmp = new THREE.Color(), v = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), q0 = new THREE.Quaternion(), q1 = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), M = new THREE.Matrix4(), one = new THREE.Vector3();
function build() {
  const nb = 1 + Math.max(...G.mesh.map(m => m.body), ...G.lines.flatMap(l => l.pts.map(p => p[0])));
  for (let i = 0; i < nb; i++) { bodies.push(new THREE.Group()); ghosts.push(new THREE.Group()); S.add(bodies[i], ghosts[i]); }
  for (const m of G.mesh) {
    if (m.name === 'forearm_1') continue;                        // 前臂外殼會擋住電機
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(i16(m.v), x => x * 1e-5), 3)); g.setIndex(new THREE.BufferAttribute(u16(m.f), 1)); const flat = g.toNonIndexed(); flat.computeVertexNormals();
    bodies[m.body].add(new THREE.Mesh(flat, m.name === 'wrist' ? solid : skin)); if (m.body) ghosts[m.body].add(new THREE.Mesh(g, ghost));
  }
  const seg = G.lines.reduce((s, l) => s + l.pts.length - 1, 0); tubes = new THREE.InstancedMesh(new THREE.CylinderGeometry(.00065, .00065, 1, 6), new THREE.MeshBasicMaterial(), seg); tubes.frustumCulled = false; S.add(tubes);
  const mg = new THREE.InstancedMesh(new THREE.CylinderGeometry(.006, .006, .024, 20).rotateX(Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0x10223a, roughness: .4, metalness: .3 }), G.lines.length); G.lines.forEach((l, i) => mg.setMatrixAt(i, new THREE.Matrix4().makeTranslation(l.pts[0][1], l.pts[0][2], l.pts[0][3] - .012))); bodies[0].add(mg);
  const fs = ['wr', 'th', 'ff', 'mf', 'rf', 'lf'];
  for (const f of fs) { const g = document.createElement('div'); g.className = 'g'; const d = document.createElement('div'), s = document.createElement('span'); G.owner.forEach((o, i) => { if (o.slice(0, 2).toLowerCase() === f) { bars[i] = document.createElement('i'); bars[i].title = `${NAMES[f]} ${o.slice(2)}`; d.append(bars[i]); } }); s.textContent = NAMES[f]; g.append(d, s); $('bars').append(g); }
}
const place = (o, A, k) => { const s = 1 / 68000; o.position.set(A[k] * s, A[k + 1] * s, A[k + 2] * s); o.quaternion.set(A[k + 4], A[k + 5], A[k + 6], A[k + 3]).normalize(); };
function draw() {
  if (!D || !tubes) return; const x = Math.min(t / D.dt, D.n - 1), f = Math.floor(x), nb = D.bodies;
  for (let i = 0; i < nb; i++) { place(bodies[i], D.P, (f * nb + i) * 7); place(ghosts[i], D.H, (f * nb + i) * 7); ghosts[i].visible = sc !== 'grasp' && bones; bodies[i].visible = true; bodies[i].updateMatrixWorld(); }
  can.visible = !!D.B; if (D.B) place(can, D.B, f * 7);
  const nl = G.lines.length, broken = D.cut && t >= D.cut.t ? D.cut.line : -1; let n = 0;
  G.lines.forEach((l, i) => {
    const T = D.T[f * nl + i] / 2.5; tmp.copy(cold).lerp(hot, Math.min(T / 40, 1)); const r = i === broken ? 0 : .7 + Math.min(T / 40, 1) * 1.6;
    for (let k = 0; k + 1 < l.pts.length; k++) { const p = l.pts[k], q = l.pts[k + 1]; a.set(p[1], p[2], p[3]).applyMatrix4(bodies[p[0]].matrixWorld); b.set(q[1], q[2], q[3]).applyMatrix4(bodies[q[0]].matrixWorld); v.subVectors(b, a); const len = v.length() || 1e-6; q1.setFromUnitVectors(up, v.divideScalar(len)); M.compose(a.add(b).multiplyScalar(.5), q1, one.set(r, len, r)); tubes.setMatrixAt(n, M); tubes.setColorAt(n++, tmp); }
    bars[i].style.height = Math.min(T / 80, 1) * 100 + '%'; bars[i].style.background = `color-mix(in oklab,var(--hot) ${Math.min(T / 40, 1) * 100}%,var(--sky))`; bars[i].className = i === broken ? 'c' : '';
  }); tubes.instanceMatrix.needsUpdate = true; tubes.instanceColor.needsUpdate = true;
  let e = 0, w = 0; const nj = G.joints.length; for (let j = 0; j < nj; j++) { const y = D.E[f * nj + j] / 10; e += y; w = Math.max(w, y); }
  $('err').textContent = sc === 'grasp' ? '' : (e / nj).toFixed(1) + '°'; $('errl').textContent = sc === 'grasp' ? '' : `平均关节误差，最差 ${w >= 25 ? '超过 25' : w.toFixed(1)}°`; $('t').value = f; $('time').textContent = t.toFixed(1) + ' 秒'; R.render(S, cam);
}
async function load(keep) {
  const k = sc + '-' + pick[sc].join(''); if (!cache[k]) cache[k] = get(k).then(d => Object.assign(d, { P: i16(d.pose), H: i16(d.ghost), B: d.obj && i16(d.obj), T: raw(d.ten), E: raw(d.err) }));
  const d = await cache[k]; if (k !== sc + '-' + pick[sc].join('')) return; D = d; $('t').max = D.n - 1; if (!keep) t = 0; draw();
}
function ui() {
  $('desc').textContent = SCENES[sc][1]; const mk = (label, press, fn) => { const x = document.createElement('button'); x.type = 'button'; x.textContent = label; x.setAttribute('aria-pressed', press); x.onclick = fn; return x; };
  $('scene').replaceChildren($('scene').firstElementChild, ...Object.keys(SCENES).map(k => mk(SCENES[k][0], k === sc, () => { sc = k; ui(); load(); })));
  $('opt').replaceChildren(...SCENES[sc][2].filter(o => o[1].length > 1).flatMap((o) => { const i = SCENES[sc][2].indexOf(o), s = document.createElement('span'); s.textContent = o[0] || '断线后'; return [s, ...o[1].map(([k, n]) => mk(n, pick[sc][i] === k, () => { pick[sc][i] = k; ui(); load(true); }))]; }));
}
const size = () => { const w = stage.clientWidth, h = stage.clientHeight; R.setSize(w, h, false); cam.aspect = w / h; cam.fov = w < 600 ? 46 : 27; cam.updateProjectionMatrix(); draw(); }; new ResizeObserver(size).observe(stage);
O.addEventListener('change', () => { if (!on) draw(); });
$('play').onclick = () => { on = !on; $('play').textContent = on ? '暂停' : '播放'; }; $('slow').onclick = e => { rate = rate === 1 ? .25 : 1; e.target.setAttribute('aria-pressed', rate !== 1); }; $('skin').onclick = e => { bones = !bones; skin.visible = solid.visible = bones; e.target.setAttribute('aria-pressed', !bones); draw(); };
$('t').oninput = e => { t = e.target.value * D.dt; draw(); }; $('play').textContent = on ? '暂停' : '播放';
let last = 0; const tick = n => { const d = Math.min((n - last) / 1000, .1); last = n; if (on && D && !document.hidden) { t = (t + d * rate) % (D.n * D.dt); draw(); } requestAnimationFrame(tick); };
ui(); try { G = await get('geo'); build(); await load(); $('load').remove(); size(); if (!window.HOLD) requestAnimationFrame(tick); window.hand = { go: (s, p, x) => { sc = s; if (p) pick[s] = p; ui(); return load().then(() => { t = x; draw(); }); } }; } catch (e) { console.error(e); $('load').textContent = '这个浏览器打不开 3D 画面'; }
