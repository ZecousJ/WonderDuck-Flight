// node render.mjs still 12.5,30 | node render.mjs beats [正则] [比例,…] | node render.mjs full [并行数] [只重渲的分段号,…]
import { spawn, execFileSync } from 'node:child_process';
import { createServer } from 'node:http'; import { once } from 'node:events'; import { createReadStream, existsSync, readFileSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile, stat } from 'node:fs/promises'; import os from 'node:os'; import path from 'node:path'; import { fileURLToPath } from 'node:url'; import { setTimeout as delay } from 'node:timers/promises';
const src = path.dirname(fileURLToPath(import.meta.url)), root = path.join(src, '..'), B = path.join(root, 'build'), three = path.resolve(process.env.THREE_DIR ?? path.join(root, '../../../microduck-simulator/app/node_modules/three'));
if (!existsSync(path.join(three, 'build/three.module.js'))) throw Error('找不到 three.js：' + three + '，用 THREE_DIR 指定目录');
const json = f => JSON.parse(readFileSync(path.join(B, f), 'utf8')), FPS = 30;
const data = { tl: json('timeline.json'), manifest: json('manifest.json'), leads: json('leads.json') };
const html = `<!doctype html><meta charset=utf-8><script type=importmap>{"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}</script><canvas id=c width=1920 height=1080></canvas><script type=module src=/src/engine.js></script>`;
const sinks = new Map();
const server = createServer(async (q, r) => {
  const u = new URL(q.url, 'http://x');
  if (q.method === 'POST') { const ch = []; for await (const x of q) ch.push(x); const s = sinks.get(u.searchParams.get('s')); try { await s(Buffer.concat(ch), u.searchParams); r.end('ok'); } catch (e) { r.writeHead(500).end(String(e)); } return; }
  if (u.pathname === '/') { r.setHeader('content-type', 'text/html'); return r.end(html); }
  if (u.pathname === '/data') { r.setHeader('content-type', 'application/json'); return r.end(JSON.stringify(data)); }
  const f = u.pathname.startsWith('/three/') ? path.join(three, u.pathname.slice(7)) : path.join(root, decodeURIComponent(u.pathname));
  if (!existsSync(f) || !(f.startsWith(three) || f.startsWith(root))) return r.writeHead(404).end();
  r.setHeader('content-type', /\.m?js$/.test(f) ? 'text/javascript' : 'application/octet-stream'); r.setHeader('content-length', (await stat(f)).size); createReadStream(f).pipe(r);
});
server.listen(0, '127.0.0.1'); await once(server, 'listening'); const base = `http://127.0.0.1:${server.address().port}`;
const live = new Set();
async function browser() {
  const prof = await mkdtemp(path.join(os.tmpdir(), 'wdvid-'));
  const ch = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless=new', '--use-gl=angle', '--use-angle=metal', '--remote-debugging-port=0', '--user-data-dir=' + prof, '--no-first-run', '--disable-extensions', '--disable-background-networking', '--disable-sync', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--ignore-gpu-blocklist', base], { stdio: 'ignore' });
  live.add(ch); let port; for (let i = 0; i < 200 && !port; i++) { try { port = (await readFile(path.join(prof, 'DevToolsActivePort'), 'utf8')).split('\n')[0]; } catch { await delay(100); } }
  const pg = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(p => p.type === 'page'), ws = new WebSocket(pg.webSocketDebuggerUrl); await once(ws, 'open');
  let id = 0; const pend = new Map(); ws.onmessage = ({ data }) => { const r = JSON.parse(data); if (r.method === 'Runtime.exceptionThrown') console.error('EXC', r.params.exceptionDetails.exception?.description); if (r.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(r.params.type)) console.error('CON', r.params.args.map(a => a.value ?? a.description).join(' ').slice(0, 300)); const p = pend.get(r.id); if (p) { pend.delete(r.id); r.error ? p[1](Error(r.error.message)) : p[0](r.result); } };
  ws.onclose = () => { for (const p of pend.values()) p[1](Error('Chrome 断开')); };
  const send = (method, params = {}) => new Promise((a, b) => { pend.set(++id, [a, b]); ws.send(JSON.stringify({ id, method, params })); });
  const ev = async e => { const r = await send('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
  await send('Runtime.enable'); for (let i = 0; i < 200 && !(await ev('!!window.api')); i++) await delay(50);
  const info = await ev(`fetch('/data').then(r=>r.json()).then(d=>api.init(d))`);
  await ev(`window.post=(s,q,type,ql)=>new Promise(ok=>document.getElementById('c').toBlob(ok,type,ql)).then(b=>fetch('/f?s='+s+'&'+q,{method:'POST',body:b})).then(r=>{if(!r.ok)throw Error('sink')})`);
  return { ev, info, close: async () => { ws.close(); ch.kill(); await once(ch, 'exit').catch(() => {}); live.delete(ch); await rm(prof, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } };
}
process.on('SIGINT', () => { for (const c of live) c.kill(); process.exit(1); });
const [mode = 'still', a1, a2] = process.argv.slice(2);
try {
  if (mode === 'full') {
    const N = Number(a1 || 4), total = Math.round(data.tl.total * FPS), seg = path.join(B, 'seg'); const only = a2 && a2.split(',').map(Number); if (!only) await rm(seg, { recursive: true, force: true }); await mkdir(seg, { recursive: true });
    const size = 450, jobs = []; for (let i = 0; i < total; i += size) jobs.push([jobs.length, i, Math.min(total, i + size)]); const T0 = Date.now(); let done = 0, next = 0;
    await Promise.all(Array.from({ length: N }, async (_, k) => {
      const br = await browser();
      while (next < jobs.length) {
        const [n, a, z] = jobs[next++]; if (only && !only.includes(n)) continue; const f = path.join(seg, String(n).padStart(4, '0') + '.mp4');
        const ff = spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(FPS), '-i', '-', '-vf', 'scale=in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p', '-g', '60', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', f], { stdio: ['pipe', 'inherit', 'inherit'] });
        const ex = once(ff, 'exit'); sinks.set('v' + n, async b => { if (!ff.stdin.write(b)) await once(ff.stdin, 'drain'); done++; });
        await br.ev(`(async()=>{for(let i=${a};i<${z};i++){api.frame((i+.5)/${FPS});await post('v${n}','i='+i,'image/jpeg',.95)}})()`);
        ff.stdin.end(); const [c] = await ex; if (c) throw Error('ffmpeg ' + c); const el = (Date.now() - T0) / 1000; console.log(`seg ${n + 1}/${jobs.length}  ${done}/${total}  ${(done / el).toFixed(1)} fps  剩 ${((total - done) / (done / el) / 60).toFixed(1)} min`);
      }
      await br.close();
    }));
    await writeFile(path.join(seg, 'list.txt'), jobs.map(j => `file '${String(j[0]).padStart(4, '0')}.mp4'`).join('\n')); console.log('frames', done);
  } else {
    const dir = path.join(B, 'still'); await mkdir(dir, { recursive: true });
    const fr = (a2 ?? '0.6,0.97').split(',').map(Number), times = mode === 'still' ? a1.split(',').map(t => [+t, 't' + t]) : data.tl.beats.filter(b => new RegExp(a1 || '.').test(b.chapter + '/' + b.id)).flatMap(b => fr.map(u => [b.t0 + Math.min(b.dur - 0.05, u * b.dur), `${b.chapter}_${b.id}_${Math.round(u * 100)}`]));
    const N = Math.min(3, Math.ceil(times.length / 8)); let nx = 0; sinks.set('s', async (b, q) => writeFile(path.join(dir, q.get('n') + '.jpg'), b));
    await Promise.all(Array.from({ length: N }, async () => { const br = await browser(); if (!nx) console.log(br.info); while (nx < times.length) { const [t, n] = times[nx++]; const T = Date.now(); await br.ev(`api.frame(${t})`); await br.ev(`post('s','n=${n}','image/jpeg',.92)`); if (times.length < 6) console.log(n, Date.now() - T, 'ms'); } const h = await br.ev('window.hiddenTags||[]'); if (h.length) console.log('被遮挡标签', h.join(' | ')); await br.close(); }));
    console.log('stills', times.length);
  }
} finally { for (const c of live) c.kill(); server.closeAllConnections(); server.close(); }
