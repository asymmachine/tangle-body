// 用無頭 Chromium 把 3D 回放錄成 MP4：node render_video.js <site_url> <scene_index> <out.mp4> [width] [height] [fps] [orbit_deg]
// 逐幀 setFrame + 截圖 → ffmpeg（H.264, yuv420p, faststart）。需要：playwright、ffmpeg。
const { chromium } = require('playwright');
const { spawn } = require('child_process');
(async () => {
  const [url, si, out, W = '1280', H = '720', fps = '30', orbit = '50'] = process.argv.slice(2);
  const b = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: +W, height: +H }, deviceScaleFactor: 1 });
  p.on('pageerror', e => console.log('pageerror', e.message));
  await p.goto(url + (url.includes('?') ? '&' : '?') + 'capture=1&scene=' + si);
  await p.waitForFunction('window.api && window.api.frames > 0', null, { timeout: 120000 });
  await p.addStyleTag({ content: '.tv-ctl,.tv-pick,.tv-desc{display:none!important}.tv-stage{position:fixed!important;left:0;top:0;width:' + W + 'px;height:' + H + 'px!important;z-index:9;min-height:0}' });
  await p.waitForTimeout(500);
  const F = await p.evaluate(() => window.api.frames);
  const dtms = await p.evaluate(() => window.api.dtms);
  // 影片時間 = 模擬時間（1×），每個影格取最近的回放幀
  const total = Math.round(F * dtms / 1000 * +fps);
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', fps, '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', '-preset', 'medium', '-movflags', '+faststart', out], { stdio: ['pipe', 'inherit', 'inherit'] });
    for (let k = 0; k < total; k++) {
    const f = Math.min(F - 1, Math.round(k / +fps * 1000 / dtms));
    await p.evaluate(([f, a]) => { window.api.orbit(a); window.api.setFrame(f); }, [f, (+orbit * Math.PI / 180) / total]);
    ff.stdin.write(await p.screenshot({ type: 'jpeg', quality: 92, clip: { x: 0, y: 0, width: +W, height: +H } }));
    if (k % 100 === 0) console.log(`frame ${k}/${total}`);
  }
  ff.stdin.end(); await new Promise(r => ff.on('close', r)); await b.close(); console.log('wrote', out);
})();
