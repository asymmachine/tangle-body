// 全身 416 個電機的 3D 回放：資料由 sim/chaos/export.py 產生
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
const $ = i => document.getElementById(i), raw = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)), i16 = s => new Int16Array(raw(s).buffer), u16 = s => new Uint16Array(raw(s).buffer), get = f => fetch(`./data/${f}.json`).then(r => { if (!r.ok) throw Error(f); return r.json(); });
const SCENES = window.SCENES, LIMBS = ['躯干', '右臂', '左臂', '右腿', '左腿'], CROWD = 24;
let sc = 'full', D, G, t = 0, on = !matchMedia('(prefers-reduced-motion: reduce)').matches, slow = false, bones = true, cache = {}, group, tubes, motors, bars = [], bodies = [], ghosts = [];
const stage = $('stage'), R = new THREE.WebGLRenderer({ antialias: true, alpha: true }); R.setPixelRatio(Math.min(devicePixelRatio, 2)); stage.prepend(R.domElement);
const S = new THREE.Scene(), cam = new THREE.PerspectiveCamera(30, 1, .05, 20); cam.up.set(0, 0, 1);
S.add(new THREE.HemisphereLight(0xffffff, 0x6b8aa5, 2.1)); const sun = new THREE.DirectionalLight(0xffffff, 2.3); sun.position.set(1.5, -2, 3); S.add(sun);
const O = new OrbitControls(cam, R.domElement); O.enableZoom = false; O.enablePan = false;
const bone = new THREE.MeshStandardMaterial({ color: 0xf1f5f8, roughness: .6, metalness: .05, transparent: true, opacity: .62 }), ghost = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: .13, depthWrite: false });
const cold = new THREE.Color(0x0c3a63), hot = new THREE.Color(0xff5a00), tmp = new THREE.Color(), v = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), M = new THREE.Matrix4(), sz = new THREE.Vector3();
function build() {
  const nb = 1 + Math.max(...G.mesh.map(m => m.body)); for (let i = 0; i < Math.max(nb, 140); i++) { bodies.push(new THREE.Group()); ghosts.push(new THREE.Group()); S.add(bodies[i], ghosts[i]); }
  for (const m of G.mesh) { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(i16(m.v), x => x * m.s), 3)); g.setIndex(new THREE.BufferAttribute(u16(m.f), 1)); g.computeVertexNormals(); bodies[m.body].add(new THREE.Mesh(g, bone)); ghosts[m.body].add(new THREE.Mesh(g, ghost)); }
}
function wires() {                                              // 換場景時重建線、電機與柱狀圖
  for (const o of [tubes, motors]) if (o) { S.remove(o); o.dispose(); }
  tubes = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 6), new THREE.MeshBasicMaterial(), D.lines.reduce((s, l) => s + l.length - 1, 0)); motors = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 14), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: .45, metalness: .25 }), D.lines.length); for (const o of [tubes, motors]) { o.frustumCulled = false; S.add(o); }
  $('bars').replaceChildren(...LIMBS.map((n, g) => { const w = document.createElement('div'), d = document.createElement('div'), s = document.createElement('span'), ids = D.limb.map((x, i) => x === g ? i : -1).filter(i => i >= 0); w.className = 'g'; d.style.setProperty('--n', ids.length); ids.forEach(i => { bars[i] = document.createElement('i'); d.append(bars[i]); }); s.textContent = `${n} ${ids.length} 个`; w.append(d, s); return w; }));
}
const place = (o, A, k) => { const s = 1 / 68000; o.position.set(A[k] * s, A[k + 1] * s, A[k + 2] * s).multiplyScalar(1); o.quaternion.set(A[k + 4], A[k + 5], A[k + 6], A[k + 3]).normalize(); };
function draw() {
  if (!D) return; const f = Math.min(Math.floor(t / D.dt), D.n - 1), nb = D.bodies, nl = D.lines.length; let n = 0;
  for (let i = 0; i < nb; i++) { place(bodies[i], D.P, (f * nb + i) * 7); place(ghosts[i], D.H, (f * nb + i) * 7); bodies[i].updateMatrixWorld(); ghosts[i].visible = bones && !(D.learn && t < 25); }
  const moved = D.moved && new Set(D.moved);
  D.lines.forEach((l, i) => {
    const T = D.T[f * nl + i] / 255, h = Math.min(T / .6, 1); tmp.copy(cold).lerp(hot, h); const r = .0009 + .0022 * h, big = Math.cbrt(D.F[i] / 1000);
    for (let k = 0; k + 1 < l.length; k++) {
      const p = l[k], e = l[k + 1]; a.set(p[1], p[2], p[3]).applyMatrix4(bodies[p[0]].matrixWorld); b.set(e[1], e[2], e[3]).applyMatrix4(bodies[e[0]].matrixWorld); v.subVectors(b, a); const len = v.length() || 1e-6; q.setFromUnitVectors(up, v.divideScalar(len));
      if (!k) { const L = Math.min(.034 * big, len * .8); M.compose(sz.copy(a).addScaledVector(v, L / 2), q, new THREE.Vector3(.0085 * big, L, .0085 * big)); motors.setMatrixAt(i, M); motors.setColorAt(i, moved?.has(i) ? cold.clone().set(0x18a37a) : tmp.clone().lerp(cold, .45)); tmp.copy(cold).lerp(hot, h); }
      M.compose(a.add(b).multiplyScalar(.5), q, sz.set(r, len, r)); tubes.setMatrixAt(n, M); tubes.setColorAt(n++, tmp);
    }
    bars[i].style.height = T * 100 + '%'; bars[i].style.background = `color-mix(in oklab,var(--hot) ${h * 100}%,var(--sky))`;
  });
  for (const o of [tubes, motors]) { o.instanceMatrix.needsUpdate = true; o.instanceColor.needsUpdate = true; }
  const nj = D.E.length / D.n; let e = 0; for (let j = 0; j < nj; j++) e += D.E[f * nj + j] / 10; const blind = D.learn && t < 25;
  $('err').textContent = blind ? '乱动中' : (e / nj).toFixed(1) + '°'; $('errl').textContent = blind ? '还没有目标，只是乱拉、记录' : '31 个身体关节的平均误差'; $('t').value = f; $('time').textContent = t.toFixed(1) + ' 秒'; R.render(S, cam);
}
async function load() {
  const k = sc; $('load').hidden = !!cache[k]; if (!cache[k]) cache[k] = get(k).then(d => Object.assign(d, { P: i16(d.pose), H: i16(d.ghost), T: raw(d.ten), E: raw(d.err), learn: d.n * d.dt > 20 }));
  const d = await cache[k]; if (k !== sc) return; $('load').hidden = true; D = d; $('t').max = D.n - 1; t = 0; bars = []; wires(); draw();
}
function ui() {
  $('desc').textContent = SCENES[sc][1]; $('scene').replaceChildren(...Object.keys(SCENES).map(k => { const x = document.createElement('button'); x.type = 'button'; x.textContent = SCENES[k][0]; x.setAttribute('aria-pressed', k === sc); x.onclick = () => { sc = k; ui(); load(); }; return x; }));
}
const size = () => { const w = stage.clientWidth, h = stage.clientHeight; R.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); draw(); };
window.view = (x, y, z) => { cam.position.set(x, y, z); O.update(); draw(); };
O.addEventListener('change', () => { if (!on) draw(); }); const label = () => $('play').textContent = on ? '暂停' : '播放';
$('play').onclick = () => { on = !on; label(); }; $('slow').onclick = e => { slow = !slow; e.target.setAttribute('aria-pressed', slow); }; $('skin').onclick = e => { bones = !bones; bone.visible = bones; e.target.setAttribute('aria-pressed', !bones); draw(); }; $('t').oninput = e => { t = e.target.value * D.dt; draw(); }; label();
window.seek = x => { on = false; label(); t = x; draw(); };
let last = 0; const tick = n => { const d = Math.min((n - last) / 1000, .1); last = n; if (on && D && !document.hidden) { t = (t + d * (D.learn ? 6 : 1) * (slow ? .25 : 1)) % (D.n * D.dt); draw(); } requestAnimationFrame(tick); };
ui(); G = await get('geo'); build(); O.target.set(...window.AIM); cam.position.set(...window.EYE); O.update(); new ResizeObserver(size).observe(stage); await load(); size(); requestAnimationFrame(tick); document.body.dataset.ready = 1;
