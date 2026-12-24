// 第 16 章 3D 回放（three.js）。資料由 sim/muscle/export.py 產生：<name>.json（骨架、走線、決策記錄）+ <name>.bin（逐幀）。
// 肌束走線由骨頭位姿即時重算（含繞股骨髁的切線包繞），所以畫出來的每一條都是模擬裡真的那一條；
// 肌腹的「鼓起」是依等體積畫的外觀，力學用的是線段肌束（體積有限元見 fem 場景）。
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
const EN = document.documentElement.lang.startsWith('en');
const T = (z, e) => (EN ? e : z);
const SEG = 9, SIDE = 5;                       // 每條肌束沿長度的截面數、截面邊數
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

function heat(a, out) {                         // 激活：暗褐紅 → 橙 → 亮黃
  a = Math.min(1, Math.max(0, a));
  if (a < .5) { const t = a * 2; out[0] = .30 + .66 * t; out[1] = .07 + .27 * t; out[2] = .08 + .06 * t; }
  else { const t = a * 2 - 1; out[0] = .96 + .04 * t; out[1] = .34 + .52 * t; out[2] = .14 + .28 * t; }
}

function heatBlue(a, out) {                     // 嵌入信號檢視器時用：連續信號一律藍色，越亮越用力
  a = Math.min(1, Math.max(0, a)); const t = Math.sqrt(a); out[0] = .10 + .22 * t; out[1] = .15 + .55 * t; out[2] = .24 + .76 * t;
}

// opts.embed：由外部時間軸驅動（setFrame 可帶小數），不自己播放，鏡頭跟著身體轉向
export async function mountMuscle(root, opts = {}) {
  const base = opts.base || 'data/muscle/';
  const idx = await (await fetch(base + 'index.json')).json();
  root.classList.add('tv', 'mv');
  root.innerHTML = `
  <div class="tv-stage"><canvas class="tv-cv" aria-label="${T('肌骨四足機器人 3D 回放', '3D replay of the musculoskeletal quadruped')}"></canvas>
    <div class="tv-hud"><span class="tv-scene"></span><b class="tv-err"></b><span class="tv-errlab"></span></div>
    <canvas class="mv-raster" width="560" height="300" aria-label="${T('運動單位放電圖', 'motor unit raster')}"></canvas>
    <div class="tv-load">${T('載入中…', 'Loading…')}</div></div>
  <div class="tv-ctl"><button type="button" class="tv-play">${T('暫停', 'Pause')}</button>
    <input type="range" class="tv-scrub" min="0" max="1" value="0" step="1" aria-label="${T('時間', 'time')}"><span class="tv-time"></span>
    <button type="button" class="tv-speed">1×</button><button type="button" class="tv-follow" aria-pressed="true">${T('鏡頭跟隨', 'Follow')}</button>
    <button type="button" class="mv-skin" aria-pressed="false">${T('只看骨架', 'Bones only')}</button>
    <label class="mv-sel">${T('放電圖', 'Raster')} <select class="mv-mus"></select></label></div>
  <div class="tv-pick" role="group" aria-label="${T('場景', 'Scenes')}"></div>
  <div class="mv-mind"></div>`;
  const $ = s => root.querySelector(s), stage = $('.tv-stage');
  const renderer = new THREE.WebGLRenderer({ canvas: $('.tv-cv'), antialias: true, preserveDrawingBuffer: !!opts.capture });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1)); renderer.shadowMap.enabled = true;
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x1a222d); scene.fog = new THREE.Fog(0x1a222d, 3.5, 10);
  const cam = new THREE.PerspectiveCamera(34, 1, .01, 50), ctl = new OrbitControls(cam, $('.tv-cv')); ctl.enableDamping = true; ctl.maxPolarAngle = Math.PI * .495;
  scene.add(new THREE.HemisphereLight(0xeaf2ff, 0x6a5a4c, 2.4));
  const sun = new THREE.DirectionalLight(0xffffff, 3.2); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -.0004;
  Object.assign(sun.shadow.camera, { left: -.8, right: .8, top: .8, bottom: -.8, near: .1, far: 6 }); scene.add(sun, sun.target);
  const rim = new THREE.DirectionalLight(0x9fe0ff, 1.4); scene.add(rim, rim.target);
  const world = new THREE.Group(); world.rotation.x = -Math.PI / 2; scene.add(world);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.MeshStandardMaterial({ color: 0x2a3440, roughness: 1 })); ground.receiveShadow = true; world.add(ground);
  const grid = new THREE.GridHelper(30, 120, 0x5a6b7e, 0x3a4756); grid.rotation.x = Math.PI / 2; grid.position.z = .0006; world.add(grid);
  let S = null, B = null, dyn = null, frame = 0, camYaw = null, aim = [0, .2], playing = !opts.capture && !opts.embed && !matchMedia('(prefers-reduced-motion: reduce)').matches, speed = 1, follow = true, skin = true, sel = 0;
  const bone = new THREE.MeshStandardMaterial({ color: 0xe9dfc8, roughness: .55 }), cart = new THREE.MeshStandardMaterial({ color: 0xbfd4dc, roughness: .35 });

  function limb(L, r, headR) {                  // 有骨骺的長骨，沿 −z
    const p = []; const n = 22;
    for (let i = 0; i <= n; i++) { const s = i / n, e = Math.exp(-(((s - .03) / .09) ** 2)) + .9 * Math.exp(-(((s - .97) / .09) ** 2)); p.push(new THREE.Vector2(Math.max(.0004, (r + (headR - r) * e) * Math.min(1, Math.sqrt(Math.max(0, Math.min(s, 1 - s)) * 14 + .01))), -s * L)); }
    const g = new THREE.LatheGeometry(p, 18); g.rotateX(Math.PI / 2); return g;   // y → z
  }
  const mesh = (g, m, x = 0, y = 0, z = 0) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); o.castShadow = o.receiveShadow = true; return o; };

  function skeleton() {
    S.G = S.bodies.map(() => { const g = new THREE.Group(); dyn.add(g); return g; });
    const t = S.G[0];
    const sp = new THREE.CatmullRomCurve3([[-.25, 0, .035], [-.17, 0, .052], [0, 0, .062], [.15, 0, .052], [.24, 0, .075], [.29, 0, .10]].map(a => new THREE.Vector3(...a)));
    for (let i = 0; i <= 26; i++) { const p = sp.getPoint(i / 26), v = mesh(new THREE.SphereGeometry(.0105, 10, 8), bone, p.x, p.y, p.z); v.scale.set(.75, 1.2, 1); t.add(v); const q = mesh(new THREE.ConeGeometry(.0035, .02, 6), bone, p.x, 0, p.z + .014); q.rotation.x = Math.PI / 2; t.add(q); }
    for (let i = 0; i < 9; i++) { const x = .155 - i * .026, w = .046 + .008 * Math.sin(i / 8 * Math.PI), h = .046 + .012 * Math.sin((i + 1) / 9 * Math.PI);
      const c = new THREE.CatmullRomCurve3([0, .5, 1, 1.5, 2, 2.5, 3].map(k => { const a = k / 3 * Math.PI; return new THREE.Vector3(x - .012 * Math.sin(a), 0, .054 - h * (1 - Math.cos(a))); }).map((p, k) => { p.y = w * Math.sin(k / 6 * Math.PI); return p; }));
      for (const s of [1, -1]) { const m = mesh(new THREE.TubeGeometry(c, 18, .0032, 6), bone); m.scale.y = s; t.add(m); } }
    const pel = mesh(new THREE.TorusGeometry(.044, .009, 8, 24), bone, -.19, 0, .008); pel.rotation.y = Math.PI / 2 - .35; pel.scale.set(.8, 1.15, 1); t.add(pel);
    for (const s of [1, -1]) { const sc = mesh(new THREE.SphereGeometry(.032, 16, 10), bone, .185, s * .052, .012); sc.scale.set(.8, .16, 1.25); t.add(sc); }
    const sk = mesh(new THREE.SphereGeometry(.036, 20, 14), bone, .315, 0, .108); sk.scale.set(1.15, .85, .85); t.add(sk);
    const sn = mesh(new THREE.CapsuleGeometry(.015, .045, 6, 12), bone, .365, 0, .092); sn.rotation.z = Math.PI / 2; t.add(sn);
    S.chip = mesh(new THREE.BoxGeometry(.05, .034, .014), new THREE.MeshStandardMaterial({ color: 0x14202a, emissive: 0xffd166, emissiveIntensity: .3, roughness: .3 }), .02, 0, .012); t.add(S.chip);
    S.rotors = [];
    S.bodies.forEach((n, i) => {
      const g = S.G[i], L = n.slice(0, 2);
      if (n.endsWith('thigh')) {
        g.add(mesh(limb(.15, .0068, .0125), bone)); g.add(mesh(new THREE.SphereGeometry(.0135, 16, 12), cart));
        const c = mesh(new THREE.CylinderGeometry(S.r_knee, S.r_knee, .036, 22), cart, 0, 0, -.15); g.add(c);
        const sy = L[1] === 'L' ? 1 : -1, li = ['FL', 'FR', 'RL', 'RR'].indexOf(L);
        S.motors.forEach((j, k) => {
          const mat = new THREE.MeshStandardMaterial({ color: 0x3a4654, metalness: .55, roughness: .4, emissive: 0x1b8fa3, emissiveIntensity: 0 });
          const p = S.geom_leg[li], big = new THREE.CylinderGeometry(.027, .027, .018, 28), m = mesh(big, mat);
          if (j === 'abd') { m.rotation.z = Math.PI / 2; m.position.set(p[0] - Math.sign(p[0]) * .045, p[1] - sy * .012, p[2]); t.add(m); }
          else if (j === 'hip') { m.position.set(0, -sy * .026, 0); g.add(m); }
          else if (j === 'knee') { m.position.set(0, sy * .024, 0); g.add(m); }
          else { m.position.set(0, sy * .02, -.045); m.scale.setScalar(.75); g.add(m); }
          const mk = mesh(new THREE.BoxGeometry(.006, .0195, .04), new THREE.MeshStandardMaterial({ color: 0xc9d6e2, metalness: .6, roughness: .3 })); m.add(mk);
          S.rotors.push({ m, mat, li, k });
        });
      } else if (n.endsWith('shank')) { g.add(mesh(limb(.15, .0058, .0115), bone)); const f = mesh(limb(.13, .0024, .004), bone, -.007, .006, -.012); g.add(f); }
      else if (n.endsWith('meta')) { g.add(mesh(limb(.086, .005, .008), bone)); const h = mesh(new THREE.CapsuleGeometry(.0052, .02, 6, 10), bone, -.013, 0, .004); h.rotation.z = Math.PI / 2; g.add(h);
        const f = mesh(new THREE.SphereGeometry(.016, 18, 12), new THREE.MeshStandardMaterial({ color: 0x2c343d, roughness: .9 }), 0, 0, -.09); g.add(f); }
    });
  }

  function muscles() {
    const N = S.fas.length, V = N * SEG * SIDE; const g = new THREE.BufferGeometry();
    S.pos = new Float32Array(V * 3); S.nor = new Float32Array(V * 3); S.col = new Float32Array(V * 3); const id = new Uint32Array(N * (SEG - 1) * SIDE * 6); let o = 0;
    for (let i = 0; i < N; i++) for (let s = 0; s < SEG - 1; s++) for (let k = 0; k < SIDE; k++) { const a = i * SEG * SIDE + s * SIDE + k, b = i * SEG * SIDE + s * SIDE + (k + 1) % SIDE; id.set([a, b, a + SIDE, b, b + SIDE, a + SIDE], o); o += 6; }
    g.setIndex(new THREE.BufferAttribute(id, 1)); for (const [n, a] of [['position', S.pos], ['normal', S.nor], ['color', S.col]]) g.setAttribute(n, new THREE.BufferAttribute(a, 3).setUsage(THREE.DynamicDrawUsage));
    S.mm = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .42, side: THREE.DoubleSide })); S.mm.frustumCulled = false; S.mm.castShadow = S.mm.receiveShadow = true; dyn.add(S.mm);
  }

  const q = new THREE.Quaternion(), v = new THREE.Vector3(), c3 = [0, 0, 0];
  function rot(b, p, out) { v.set(p[0], p[1], p[2]).applyQuaternion(S.G[b].quaternion).add(S.G[b].position); out.push([v.x, v.y, v.z]); }
  function wrap(A, C, li) {                     // 膝：圓柱包繞。在大腿座標系的 xz 平面求兩條前側切線
    const g = S.G[S.thigh[li]], qi = q.copy(g.quaternion).invert(), r = S.r_knee, loc = P => { v.set(...P).sub(g.position).applyQuaternion(qi); return [v.x, v.y, v.z + .15]; };
    const a = loc(A), c = loc(C), qf = g.quaternion;
    const da = Math.hypot(a[0], a[2]), dc = Math.hypot(c[0], c[2]); if (da < r || dc < r) return [];
    const dx = c[0] - a[0], dz = c[2] - a[2], t = Math.max(0, Math.min(1, -(a[0] * dx + a[2] * dz) / (dx * dx + dz * dz))), px = a[0] + t * dx, pz = a[2] + t * dz;
    if (Math.hypot(px, pz) >= r && px > 0) return [];
    const ta = Math.atan2(a[2], a[0]) - Math.acos(r / da); let tc = Math.atan2(c[2], c[0]) + Math.acos(r / dc); if (tc > ta) { if (tc - ta > Math.PI) tc -= 2 * Math.PI; else return []; }
    const out = [], n = 4;
    for (let i = 0; i <= n; i++) { const th = ta + (tc - ta) * i / n, f = (i + 1) / (n + 2); v.set(r * Math.cos(th), a[1] + (c[1] - a[1]) * f, r * Math.sin(th) - .15).applyQuaternion(qf).add(g.position); out.push([v.x, v.y, v.z]); }
    return out;
  }
  function path(f) { const P = []; for (let i = 0; i < f.p.length; i++) { const e = f.p[i]; if (e === 0) { const A = P[P.length - 1], nx = []; rot(f.p[i + 1][0], f.p[i + 1].slice(1), nx); P.push(...wrap(A, nx[0], f.leg)); } else rot(e[0], e.slice(1), P); } return P; }

  function drawMuscles(k) {
    const af = B.af(k), am = S.alive, pos = S.pos, nor = S.nor, col = S.col; let o = 0;
    for (let i = 0; i < S.fas.length; i++) {
      const f = S.fas[i], M = S.mus[f.m], P = path(f); let L = 0; const cum = [0];
      for (let j = 1; j < P.length; j++) { L += Math.hypot(P[j][0] - P[j - 1][0], P[j][1] - P[j - 1][1], P[j][2] - P[j - 1][2]); cum.push(L); }
      const A = P[0], Z = P[P.length - 1], a = af[i] / 255; (opts.embed ? heatBlue : heat)(a, c3); if (f.m === S.hi) { c3[0] = .75 + .25 * a; c3[1] = .5 + .35 * a; c3[2] = .12 + .2 * a; }
      const bl = Math.min(M.belly, .92) * L, b0 = M.start * (L - bl);      // 肌腹在走線上的位置
      const R = M.r0 * Math.sqrt(M.L0 / L) * (1 + .12 * a);                // 整塊肌腹半徑：縮短就變粗（等體積）
      let j = 1; const g = S.G[f.pb], ux = v.set(1, 0, 0).applyQuaternion(g.quaternion).toArray(), uy = v.set(0, 1, 0).applyQuaternion(g.quaternion).toArray();
      let pt = [], bulk = [];
      for (let s = 0; s < SEG; s++) {
        const d = L * s / (SEG - 1); while (j < P.length - 1 && cum[j] < d) j++;
        const w = (d - cum[j - 1]) / Math.max(1e-9, cum[j] - cum[j - 1]), x = [0, 1, 2].map(n => P[j - 1][n] + (P[j][n] - P[j - 1][n]) * w);
        const e = (d - b0) / bl, u = e > 0 && e < 1 ? Math.sin(Math.PI * e) : 0; bulk.push(u);
        const off = R * u; for (let n = 0; n < 3; n++) x[n] += off * (f.u * ux[n] * .8 + (f.v + M.out * f.side * .5) * uy[n] + M.fwd * ux[n]);
        pt.push(x);
      }
      for (let s = 0; s < SEG; s++) {
        const a0 = pt[Math.max(0, s - 1)], a1 = pt[Math.min(SEG - 1, s + 1)]; let tx = a1[0] - a0[0], ty = a1[1] - a0[1], tz = a1[2] - a0[2]; const tl = Math.hypot(tx, ty, tz) || 1; tx /= tl; ty /= tl; tz /= tl;
        let nx = uy[1] * tz - uy[2] * ty, ny = uy[2] * tx - uy[0] * tz, nz = uy[0] * ty - uy[1] * tx; const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
        const bx = ty * nz - tz * ny, by = tz * nx - tx * nz, bz = tx * ny - ty * nx, rr = .0008 + R * .19 * Math.pow(bulk[s], .7), mix = Math.min(1, bulk[s] * 2.2);
        for (let k2 = 0; k2 < SIDE; k2++) {
          const th = k2 / SIDE * 2 * Math.PI, c = Math.cos(th), si = Math.sin(th), X = c * nx + si * bx, Y = c * ny + si * by, Zz = c * nz + si * bz;
          pos[o] = pt[s][0] + rr * X; pos[o + 1] = pt[s][1] + rr * Y; pos[o + 2] = pt[s][2] + rr * Zz; nor[o] = X; nor[o + 1] = Y; nor[o + 2] = Zz;
          col[o] = .86 + (c3[0] - .86) * mix; col[o + 1] = .83 + (c3[1] - .83) * mix; col[o + 2] = .74 + (c3[2] - .74) * mix; o += 3;
        }
      }
    }
    for (const n of ['position', 'normal', 'color']) S.mm.geometry.attributes[n].needsUpdate = true;
  }

  function raster(k) {
    const cv = $('.mv-raster'), x = cv.getContext('2d'), W = cv.width, H = cv.height; if (!S.mus.length) { cv.style.display = 'none'; return; } cv.style.display = '';
    x.clearRect(0, 0, W, H); x.fillStyle = 'rgba(11,14,19,.78)'; x.fillRect(0, 0, W, H);
    const n = 50, x0 = 12, w = (W - 24) / n, top = 38, h = H - top - 84, U = S.nmu; x.font = '20px ui-monospace,monospace'; x.fillStyle = '#e9edf2'; x.fillText(`${S.mus[sel].name} · ${T(S.mus[sel].act, S.mus[sel].act_en)}`, x0, 25);
    for (let i = 0; i < n; i++) {
      const f = k - n + 1 + i; if (f < 0) continue; const sp = B.spk(f), o = sel * U;
      for (let u = 0; u < U; u++) if (sp[(o + u) >> 3] >> (7 - ((o + u) & 7)) & 1) { const t = u / U; x.fillStyle = `rgb(${120 + 135 * t | 0},${200 - 90 * t | 0},${232 - 180 * t | 0})`; x.fillRect(x0 + i * w, top + h - (u + 1) / U * h, w * .8, Math.max(1.6, h / U)); }
      const F = B.u8('F', f)[sel] / 255, E = B.u8('E', f)[sel] / 255; x.fillStyle = '#ffd166'; x.fillRect(x0 + i * w, H - 14 - E * 40, w * .8, 2.5); x.fillStyle = '#ff7a59'; x.fillRect(x0 + i * w, H - 14 - F * 40, w * .8, 2.5);
    }
    x.font = '17px system-ui'; x.fillStyle = '#9aa6b4'; x.fillText(T('上大而快、下小而慢，最近 1 秒', 'large fast units on top, last 1 s'), x0, H - 58 + 2 - 0);
    x.fillStyle = '#ffd166'; x.fillText(T('驅動', 'drive'), W - 104, H - 56); x.fillStyle = '#ff7a59'; x.fillText(T('張力', 'force'), W - 54, H - 56);
  }

  const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
  function mind(t) {
    const D = S.decisions || []; let i = -1; while (i + 1 < D.length && D[i + 1].t <= t + 1e-6) i++;
    if (i === S.di) return; S.di = i; const el = $('.mv-mind'); if (!D.length) { el.innerHTML = `<p class="tv-desc">${T(S.sub, S.sub_en)}</p>`; return; }
    if (i < 0) { el.innerHTML = `<p class="tv-desc">${T(S.sub, S.sub_en)}</p>`; return; }
    const d = D[i]; el.innerHTML = `<div class="mv-h"><b>${T('大模型第', 'LLM decision ')}${i + 1}${T(' 次決策', '')}</b> <span>t = ${d.t.toFixed(2)} s · ${d.t_seen !== undefined ? T(`想了 ${d.latency_s.toFixed(1)} 秒，世界沒有等它`, `thought for ${d.latency_s.toFixed(1)} s while the world kept moving`) : d.blind ? T('與上一次同一輪發出，沒看新觀測', 'sent in the same turn as the previous one, without seeing the new observation') : T('看過新觀測，模擬暫停', 'saw the new observation, simulation paused') + ' ' + (d.latency_s?.toFixed(0) ?? '–') + ' s'}</span></div>
      <div class="mv-g"><pre>${esc(d.obs)}</pre><div><p class="mv-note">${esc(d.note || '')}</p><pre class="mv-cmd">${esc(JSON.stringify(d.cmd))}</pre></div></div>`;
    S.pulse = 1;
  }

  function setFrame(k) {
    if (!S) return; frame = Math.max(0, Math.min(S.n - 1, k)); const i = frame | 0, t = S.t[i];
    if (S.kind === 'fem') return femFrame(i);
    const X = B.pose(i), X2 = B.pose(Math.min(S.n - 1, i + 1)), w = frame - i, sc = S.pscale;
    S.G.forEach((g, b) => { const o = 7 * b, P = k => (X[o + k] + (X2[o + k] - X[o + k]) * w) * sc; g.position.set(P(0), P(1), P(2)); g.quaternion.set(X[o + 4], X[o + 5], X[o + 6], X[o + 3]).normalize(); if (w) g.quaternion.slerp(q.set(X2[o + 4], X2[o + 5], X2[o + 6], X2[o + 3]).normalize(), w); });
    if (S.mus.length) { S.mm.visible = skin; if (skin) drawMuscles(i); }
    const tm = B.i8('tm', i); S.rotors.forEach((r, k2) => { const a = Math.abs(tm[k2]) / 127; r.mat.emissiveIntensity = a * 1.2; });
    mind(t); S.pulse *= .93; S.chip.material.emissiveIntensity = .25 + 2.2 * S.pulse;
    const p = S.G[0].position, nb = S.reach.filter(r => r <= t).length; S.bmesh.forEach((m, j) => { m.material.opacity = j < nb ? .12 : j === nb ? .75 : .3; });
    if (S.slipm) S.slipm.visible = true;
    if (S.depot) { const D = S.depot, at = D.at.filter(a => a[0] <= t); S.bmesh.forEach((m, j) => { m.material.opacity = at.some(a => a[1] === 'ABCDEF'[j]) ? .85 : .4; }); }
    const ev = []; if (S.depot && t >= S.depot.radio_t && t < S.depot.radio_t + 4) ev.push(T('無線電：說謊的牌子換了', 'radio: a different sign lies now'));
    if (S.inj && t >= S.inj.t && !(opts.embed && t > S.inj.t + 6)) ev.push(T(opts.embed ? `${({ FL: '左前腿', FR: '右前腿', RL: '左後腿', RR: '右後腿' })[S.inj.name.slice(0, 2)]} ${S.inj.name.slice(3)} 肌受傷，失去 ${(S.inj.loss * 100).toFixed(0)}% 運動單位` : `${S.inj.name} 失去 ${(S.inj.loss * 100).toFixed(0)}% 運動單位`, `${S.inj.name} lost ${(S.inj.loss * 100).toFixed(0)}% of its motor units`));
    S.arrow.visible = !!(S.push && t >= S.push.t && t < S.push.t + .4); if (S.arrow.visible) { const s = Math.sign(S.push.fy); S.arrow.setDirection(v.set(0, s, 0)); S.arrow.position.set(p.x, p.y - s * .36, p.z); ev.push(T(`側推 ${Math.abs(S.push.fy).toFixed(0)} N`, `side push ${Math.abs(S.push.fy).toFixed(0)} N`)); }
    $('.tv-err').textContent = S.beacons.length ? `${nb} / ${S.beacons.length}` : `${(p.x).toFixed(2)} m`; $('.tv-errlab').textContent = (S.beacons.length ? T('到達信標', 'beacons reached') : T('前進距離', 'distance')) + (ev.length ? ' · ' + ev.join(' · ') : '');
    if (S.depot) { const D = S.depot, n = new Set(D.at.filter(a => a[0] <= t).map(a => a[1])).size, end = i >= S.n - 3; $('.tv-err').textContent = end ? T({ success: '對接成功', fell: '跌倒' }[D.end] || D.end, { success: 'docked', fell: 'fell' }[D.end] || D.end) : `${n} / 6`; $('.tv-errlab').textContent = T('去過的站', 'stations visited') + (ev.length ? ' · ' + ev.join(' · ') : ''); }
    if (!opts.embed) raster(i); $('.tv-time').textContent = `${t.toFixed(2)} s`; $('.tv-scrub').value = i;
    if (follow) { const c = camYaw ?? 0, g = new THREE.Vector3(p.x + aim[0] * Math.cos(c), aim[1], -p.y - aim[0] * Math.sin(c)), d = g.clone().sub(ctl.target); ctl.target.add(d); cam.position.add(d);
      if (opts.embed) { const y = bodyYaw(), e = camYaw === null ? 0 : Math.atan2(Math.sin(y - camYaw), Math.cos(y - camYaw)), s = Math.abs(e) > .6 ? e : e * .06; camYaw = camYaw === null ? y : camYaw + s; cam.position.sub(ctl.target).applyAxisAngle(UP, s).add(ctl.target); } }
    lights();
  }
  const UP = new THREE.Vector3(0, 1, 0), bodyYaw = () => { v.set(1, 0, 0).applyQuaternion(S.G[0].quaternion); return Math.atan2(v.y, v.x); };
  function lights() { const g = ctl.target; sun.position.set(g.x + .8, g.y + 2.2, g.z + .9); sun.target.position.copy(g); rim.position.set(g.x - 1.5, g.y + .8, g.z - 1.6); rim.target.position.copy(g); }

  // ---- 體積有限元場景
  function femBuild() {
    const g = new THREE.BufferGeometry(); S.fp = new Float32Array(S.nv * 3); S.fc = new Float32Array(S.nv * 3); g.setIndex(S.tri); g.setAttribute('position', new THREE.BufferAttribute(S.fp, 3)); g.setAttribute('color', new THREE.BufferAttribute(S.fc, 3));
    S.fm = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .45, side: THREE.DoubleSide })); S.fm.castShadow = true; S.fm.frustumCulled = false;
    const h = new THREE.Group(); h.rotation.y = Math.PI / 2; h.position.z = .2; h.scale.setScalar(4); h.add(S.fm);
    S.fw = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x0b0e13, transparent: true, opacity: .45 })); S.fw.geometry.setIndex(S.edges); S.fw.geometry.setAttribute('position', g.attributes.position); S.fw.frustumCulled = false; h.add(S.fw);
    const tm = new THREE.MeshStandardMaterial({ color: 0xdcd6c0, roughness: .4 }); S.tend = mesh(new THREE.CylinderGeometry(.004, .004, 1, 12), tm); S.tend.rotation.x = Math.PI / 2; h.add(S.tend); const t0 = mesh(new THREE.CylinderGeometry(.004, .004, .03, 12), tm, 0, 0, -.015); t0.rotation.x = Math.PI / 2; h.add(t0); dyn.add(h);
    ctl.target.set(.12, .2, 0); cam.position.set(.35, .45, .85);
  }
  function femFrame(i) {
    const a = B.fem(i); for (let k = 0; k < S.nv; k++) { for (let n = 0; n < 3; n++) S.fp[3 * k + n] = a.x[3 * k + n] * S.xscale; heat(a.a[k] / 255, c3); S.fc.set(c3, 3 * k); }
    S.fm.geometry.attributes.position.needsUpdate = S.fm.geometry.attributes.color.needsUpdate = true; S.fm.geometry.computeVertexNormals();
    const z = S.fp[3 * S.nv - 1]; S.tend.scale.y = .035; S.tend.position.z = z + .0175;
    $('.tv-err').textContent = `${S.F_fem[i].toFixed(0)} N`; $('.tv-errlab').textContent = T(`體積有限元的肌腱力；線段肌束模型同一刻 ${S.F_line[i].toFixed(0)} N`, `tendon force in the volumetric model; the line model gives ${S.F_line[i].toFixed(0)} N`);
    $('.mv-raster').style.display = 'none'; $('.tv-time').textContent = `${S.t[i].toFixed(3)} s`; $('.tv-scrub').value = i; mind(S.t[i]); lights();
  }

  function build() {
    if (dyn) world.remove(dyn); dyn = new THREE.Group(); world.add(dyn); S.di = -2; S.pulse = 0; frame = 0;
    $('.tv-scene').textContent = T(S.label, S.label_en); $('.tv-scrub').max = S.n - 1; $('.mv-sel').style.display = S.mus?.length ? '' : 'none'; $('.mv-skin').style.display = S.mus?.length ? '' : 'none';
    grid.visible = true; if (S.kind === 'fem') { S.mus = []; femBuild(); setFrame(0); return; }
    S.thigh = ['FL', 'FR', 'RL', 'RR'].map(L => S.bodies.indexOf(L + '_thigh')); skeleton(); if (S.mus.length) muscles();
    S.bmesh = S.beacons.map((b, j) => { const m = new THREE.Mesh(new THREE.CylinderGeometry(.3, .3, .012, 40, 1, true), new THREE.MeshBasicMaterial({ color: 0xffd166, transparent: true, side: THREE.DoubleSide })); m.rotation.x = Math.PI / 2; m.position.set(b[0], b[1], .008); dyn.add(m); const p = new THREE.Mesh(new THREE.CylinderGeometry(.004, .004, .5, 8), m.material); p.rotation.x = Math.PI / 2; p.position.set(b[0], b[1], .25); dyn.add(p); return m; });
    if (S.depot) S.beacons.forEach((b, j) => {                                  // 站牌：字母、顏色、燈數
      const cv = document.createElement('canvas'); cv.width = 256; cv.height = 160; const x = cv.getContext('2d'), c = { red: '#d8434e', blue: '#3b7ddd', green: '#2f9e62', yellow: '#e8c33a', white: '#eef2f6', black: '#15181d' }[S.depot.color[j]], dark = 'yellow white'.includes(S.depot.color[j]);
      x.fillStyle = c; x.fillRect(0, 0, 256, 160); x.strokeStyle = j === S.depot.dock ? '#7dffb0' : '#8fa0b3'; x.lineWidth = j === S.depot.dock ? 14 : 6; x.strokeRect(3, 3, 250, 154);
      x.fillStyle = dark ? '#15181d' : '#fff'; x.font = 'bold 84px system-ui'; x.textAlign = 'center'; x.fillText('ABCDEF'[j], 128, 88); for (let k = 0; k < S.depot.lamps[j]; k++) { x.beginPath(); x.arc(128 + (k - (S.depot.lamps[j] - 1) / 2) * 24, 124, 8, 0, 7); x.fill(); }
      const tx = new THREE.CanvasTexture(cv); tx.colorSpace = THREE.SRGBColorSpace; const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tx })); sp.scale.set(.32, .2, 1); sp.position.set(b[0], b[1], .58); dyn.add(sp);
    });
    const om = new THREE.MeshStandardMaterial({ color: 0x4b5a6b, roughness: .8 });
    S.obs.forEach(o => { const m = mesh(new THREE.CylinderGeometry(o[2], o[2], o[3], 28), om, o[0], o[1], o[3] / 2); m.rotation.x = Math.PI / 2; dyn.add(m); });
    if (S.ridge) { const r = S.ridge, m = mesh(new THREE.BoxGeometry(.06, .9, r[3]), new THREE.MeshStandardMaterial({ color: 0x8a6a4a }), r[0], r[1], r[3] / 2); m.rotation.z = r[2]; dyn.add(m); }
    if (S.slip) { S.slipm = new THREE.Mesh(new THREE.CircleGeometry(S.slip[2], 40), new THREE.MeshStandardMaterial({ color: 0x3d7fa8, transparent: true, opacity: .4, roughness: .05 })); S.slipm.position.set(S.slip[0], S.slip[1], .0015); dyn.add(S.slipm); } else S.slipm = null;
    S.arrow = new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), .24, 0xe0435a, .07, .05); S.arrow.visible = false; dyn.add(S.arrow);
    const se = $('.mv-mus'); se.innerHTML = S.mus.map((m, i) => `<option value="${i}">${m.name} ${T(m.act, m.act_en)}</option>`).join(''); sel = S.sel0 || 0; se.value = sel;
    const X = B.pose(0), x = X[0] * S.pscale, y = X[1] * S.pscale; ctl.target.set(x, .2, -y); cam.position.set(x + .75, .42, -y + 1.05); setFrame(0);
  }
  async function load(i) {
    $('.tv-load').style.display = ''; const f = idx.scenes[i].file, meta = await (await fetch(`${base}${f}.json`)).json(), buf = await (await fetch(`${base}${f}.bin`)).arrayBuffer();
    const O = meta.off, off = (n, k) => O[n][0] + O[n][1] * k;
    B = { pose: k => new Int16Array(buf, off('pose', k), O.pose[1] / 2), af: k => new Uint8Array(buf, off('af', k), O.af[1]), u8: (n, k) => new Uint8Array(buf, off(n, k), O[n][1]), i8: (n, k) => new Int8Array(buf, off(n, k), O[n][1]), spk: k => new Uint8Array(buf, off('spk', k), O.spk[1]),
      fem: k => ({ x: new Int16Array(buf, off('x', k), O.x[1] / 2), a: new Uint8Array(buf, off('a', k), O.a[1]) }) };
    S = { ...meta, ...{ label: idx.scenes[i].label, label_en: idx.scenes[i].label_en, sub: idx.scenes[i].sub, sub_en: idx.scenes[i].sub_en } }; speed = S.speed || 1; $('.tv-speed').textContent = speed + '×'; build(); $('.tv-load').style.display = 'none';
    root.querySelectorAll('.tv-pick button').forEach((b, k) => b.setAttribute('aria-pressed', k === i));
  }
  function resize() { const w = stage.clientWidth, h = stage.clientHeight; renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }
  new ResizeObserver(resize).observe(stage); resize();
  let last = performance.now();
  function tick(now) { const dt = Math.min(.1, (now - last) / 1000); last = now; if (S && playing) { const n = frame + dt * speed / S.dt; const o = frame | 0; if (n >= S.n - 1) frame = 0; else frame = n; if ((frame | 0) !== o) { const f = frame; setFrame(f); } } ctl.update(); renderer.render(scene, cam); requestAnimationFrame(tick); }
  if (!opts.capture && !opts.embed) requestAnimationFrame(tick);
  $('.tv-play').onclick = e => { playing = !playing; e.target.textContent = playing ? T('暫停', 'Pause') : T('播放', 'Play'); }; if (!playing) $('.tv-play').textContent = T('播放', 'Play');
  $('.tv-scrub').oninput = e => setFrame(+e.target.value);
  const sp = [1, .5, .25, .1]; $('.tv-speed').onclick = e => { speed = sp[(sp.indexOf(speed) + 1) % sp.length]; e.target.textContent = speed + '×'; };
  $('.tv-follow').onclick = e => { follow = !follow; e.target.setAttribute('aria-pressed', follow); };
  $('.mv-skin').onclick = e => { skin = !skin; e.target.setAttribute('aria-pressed', !skin); setFrame(frame); };
  $('.mv-mus').onchange = e => { sel = +e.target.value; setFrame(frame); };
  idx.scenes.forEach((s, i) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = T(s.label, s.label_en); b.onclick = () => load(i); $('.tv-pick').appendChild(b); });
  await load(opts.start ?? +(new URLSearchParams(location.search).get('scene') || 0));
  const render = () => { ctl.update(); renderer.render(scene, cam); };
  return { render, resize, highlight: m => { S.hi = m; }, bodyView: (f, l, u, ahead = 0, height = .2) => { const a = bodyYaw(), k = Math.max(1, 1.45 / cam.aspect); camYaw = a; aim = [ahead, height]; f *= k; l *= k; setFrame(frame); cam.position.copy(ctl.target).add(new THREE.Vector3(f * Math.cos(a) - l * Math.sin(a), u, -(f * Math.sin(a) + l * Math.cos(a)))); }, get n() { return S.n; }, get meta() { return S; }, cam, ctl, load, setFrame: f => { setFrame(f); ctl.update(); renderer.render(scene, cam); }, view: (dx, dy, dz) => { cam.position.copy(ctl.target).add(new THREE.Vector3(dx, dy, dz)); } };
}
