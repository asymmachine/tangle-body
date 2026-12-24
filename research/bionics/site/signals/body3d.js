// 3D 身體回放：沿用第 16 章的 muscle_viewer.js（嵌入模式），時間由 signals.js 的時間軸給
import { mountMuscle } from './assets/muscle_viewer.js';
const box = document.getElementById('body3d'), views = document.getElementById('views');
const VIEW = { all: () => [.75, 1.05, .32], side: () => [0, 1.25, .04], leg: L => [L < 2 ? .15 : -.15, L % 2 ? -.72 : .72, .04, L < 2 ? .19 : -.19, .17] };   // 鏡頭的前、左、上，和對準身體前方多少、離地多高（公尺）
try {
  const V = await mountMuscle(box, { base: 'data/body/', embed: true }); let leg = 0, mode = 'all', seen = true, busy = false;
  const paint = () => { if (busy) return; busy = true; requestAnimationFrame(() => { busy = false; if (seen) V.render(); }); };
  const look = () => { V.bodyView(...VIEW[mode](leg)); paint(); };
  V.ctl.enableZoom = V.ctl.enablePan = V.ctl.enableDamping = false; box.querySelector('canvas').style.touchAction = 'pan-y'; V.ctl.addEventListener('change', paint);
  new ResizeObserver(() => { V.resize(); paint(); }).observe(box);
  new IntersectionObserver(e => { seen = e.at(-1).isIntersecting; if (seen) window.viewer?.redraw(); }).observe(box);
  window.sync3d = (t, sel, L) => { if (!seen) return; const turn = L !== leg; leg = L; V.highlight(sel < 28 ? sel : -1); V.setFrame((t - V.meta.t[0]) / V.meta.dt); if (turn && mode === 'leg') look(); };
  views.onclick = e => { const b = e.target.closest('button'); if (!b) return; mode = b.dataset.v; [...views.children].forEach(x => x.setAttribute('aria-pressed', x === b)); look(); };
  while (!window.viewer) await new Promise(r => setTimeout(r, 50));
  window.viewer.redraw(); requestAnimationFrame(() => requestAnimationFrame(look));
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) window.viewer.toggle(true);
} catch (e) { console.error(e); box.innerHTML = '<div class="tv-load">這個瀏覽器開不了 3D 畫面，下面的波形不受影響</div>'; views.hidden = true; }
