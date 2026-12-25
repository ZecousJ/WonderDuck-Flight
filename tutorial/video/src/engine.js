// 逐帧确定性渲染：frame(t) 只依赖 t。三维用 three.js，版面用 2D canvas 叠加。
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const W = 1920, H = 1080, FOV = 24;
const V = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z), MM = a => V(...a).multiplyScalar(0.001);
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = x => { x = clamp(x); return x * x * (3 - 2 * x); };
const easeOut = x => 1 - (1 - clamp(x)) ** 3, easeIO = x => { x = clamp(x); return x < 0.5 ? 4 * x ** 3 : 1 - (2 - 2 * x) ** 3 / 2; };
const INK = '#1b2430', MUTE = '#5c6a79', ORANGE = '#ef7a12', RED = '#df3426', BLUE = '#1d6be0', TEAL = '#0e8a7d', LINE = '#d5dce4';
const KIND = { part: ORANGE, bolt: RED, nut: BLUE, wire: TEAL, warn: RED };

let head, data, scene, cam, renderer, composer, gtao, key, out, g, bgTex;
const pieces = new Map(), thumbs = new Map(), photos = {};
const AX = V(-0.050523, 0, 0.095);
const TILT = /^(05_|d_nut|pin_|lock|06_|donor|fixing_horn|nut_hub|washer_hub|fixing_hub|Arc_|motor_|T7_mount|tie[01]|prop_|nut_[LR]$)/;
const PRINT = /^(0\d|1\d_|cap|Arc_|neck_ear|skid_rear|wago_)/;
const re = s => new RegExp('^(?:' + s + ')');
const sel = s => { const r = re(s); return [...pieces.values()].filter(p => r.test(p.name)); };

const FINISH = [
  [/^(01_|neck_ear|wago_)/, '#27a598', 0.5, 0.02], [/^(05_|04d_|08_)/, '#f3a21b', 0.46, 0.02], [/^(04_)/, '#56616f', 0.55, 0.03], [/^02_/, '#6a7686', 0.55, 0.03],
  [/^11_/, '#4d5866', 0.55, 0.03], [/^03_/, '#5b6776', 0.56, 0.03], [/^07_/, '#4a5563', 0.55, 0.03], [/^10_/, '#8a96a4', 0.55, 0.02], [/^13_/, '#7a8795', 0.55, 0.02],
  [/^skid/, '#4b5563', 0.55, 0.03], [/^cap/, '#b9c2cc', 0.5, 0.02], [/^06_horn_plate/, '#7d8a99', 0.5, 0.03], [/^04b/, '#8894a2', 0.5, 0.03], [/^09_/, '#3f4a57', 0.5, 0.03],
  [/^Arc_/, '#2f3741', 0.5, 0.03], [/^CF328/, '#1d2126', 0.33, 0.15], [/^(donor)/, '#23282e', 0.45, 0.05], [/^06_horn_adapter/, '#2f363e', 0.35, 0.6],
  [/^(band_|tie|MTF_strap|UBEC_tie|battery_rear)/, '#17191d', 0.65, 0.0], [/^UBEC/, '#262c34', 0.45, 0.1],
];

export async function init(d) {
  data = d;
  out = document.getElementById('c'); g = out.getContext('2d', { alpha: false });
  renderer = new T.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(1); renderer.setSize(W, H, false);
  renderer.toneMapping = T.NeutralToneMapping; renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFSoftShadowMap;
  scene = new T.Scene(); cam = new T.PerspectiveCamera(FOV, W / H, 0.01, 10); cam.up.set(0, 0, 1);
  const pm = new T.PMREMGenerator(renderer), room = new RoomEnvironment(); scene.environment = pm.fromScene(room, 0.03).texture; scene.environmentIntensity = 0.62;
  scene.environmentRotation = new T.Euler(Math.PI / 2, 0, 0);
  scene.add(new T.HemisphereLight(0xffffff, 0xcfd6de, 0.75));
  key = new T.DirectionalLight(0xfff8ee, 2.3); key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.bias = -0.0004; key.shadow.normalBias = 0.0006; key.shadow.radius = 4;
  scene.add(key, key.target);
  const fill = new T.DirectionalLight(0xdfeaff, 0.5); fill.position.set(-2, 3, -1.5); scene.add(fill); head = new T.DirectionalLight(0xffffff, 0.85); scene.add(head, head.target);

  const loader = new GLTFLoader(), [pack, detail] = await Promise.all(['/build/pack.glb', '/build/detail.glb'].map(u => loader.loadAsync(u)));
  const raw = o => o.userData?.name ?? o.name, fasten = new Map(data.manifest.fasteners.map(f => [f.part_name, f])), nuts = new Set(data.manifest.nuts.map(n => n.name));
  const det = new Map();
  const byIdx = detail.parser.json.nodes; // 原始名（three 会清洗名字）
  for (const o of detail.scene.children) { const a = detail.parser.associations.get(o); det.set((byIdx[a?.nodes]?.name ?? raw(o)).replace(/\.\d+$/, ''), o); }
  const swap = { FC_MicoAir405v2: 'D|FC', BusLinker_V3: 'D|BUS', MicoAir_MTF02P: 'D|FLOW', battery_6S1P_21700: 'D|BAT', UBEC_Hobbywing_5A: 'D|UBEC', tilt_servo_R: 'D|SERVO L', tilt_servo_L: 'D|SERVO R' };
  for (const s of 'LR') { swap['motor_' + s] = 'D|MOTOR ' + s; swap['prop_' + s] = 'D|PROP ' + s; swap['nut_' + s] = 'D|NUT ' + s; swap['ESC_XRotor40A_' + s] = 'D|ESC ' + s; }
  for (const s of '+ABC') swap['WAGO_221_413_' + s] = 'D|WAGO ' + s;
  const pIdx = pack.parser.json.nodes;
  for (const o of [...pack.scene.children]) {
    const a = pack.parser.associations.get(o), name = pIdx[a?.nodes]?.name ?? raw(o), h = new T.Group();
    if (swap[name]) { const q = det.get(swap[name]); if (!q) throw Error('no detail ' + swap[name]); h.add(q); det.delete(swap[name]); }
    else { h.add(o); o.rotateOnWorldAxis(V(1, 0, 0), Math.PI / 2); }
    add(name, h, !swap[name], fasten.get(name), nuts.has(name));
  }
  for (const [n, o] of det) { const h = new T.Group(); h.add(o); add(n.replace('|', ':').replace(/ → /g, '>').replace(/ /g, '_'), h, false); }
  // 相线
  const meta = data.leads, bin = new Float32Array(await (await fetch('/build/leads.bin')).arrayBuffer());
  ['#f08a1c', '#19a596', '#8a5bd8'].forEach((c, j) => { for (const s of 'LR') {
    const m = meta[`lead_${s}${j}`], geo = new T.BufferGeometry(), n = m.verts * 3;
    const fr = Array.from({ length: m.frames }, (_, k) => bin.subarray(m.offset + k * n, m.offset + (k + 1) * n));
    geo.setAttribute('position', new T.BufferAttribute(fr[18].slice(), 3)); geo.setIndex(m.tri); geo.computeVertexNormals();
    const h = new T.Group(); h.add(new T.Mesh(geo, new T.MeshStandardMaterial({ color: c, roughness: 0.45 }))); add(`lead_${s}${j}`, h, false).frames = fr;
  } });
  for (const p of pieces.values()) if (/^(W:|lead_)/.test(p.name)) orderAlong(p);
  buildPad();
  for (const [k, u] of [['fc8p', '/assets/micoair-ports.png'], ['bus', '/assets/buslinker.webp'], ['logo', '/assets/hiwonder_logo_orange.png']]) { const i = new Image(); i.src = u; await i.decode(); photos[k] = i; }
  for (const [w, f] of [['400', 'Regular'], ['500', 'Medium'], ['700', 'Semibold']]) { const ff = new FontFace('MiSans', `url(/assets/MiSans-${f}.ttf)`, { weight: w }); await ff.load(); document.fonts.add(ff); }

  // 背景
  const bc = new OffscreenCanvas(W, H), b = bc.getContext('2d'), gr = b.createRadialGradient(W * 0.42, H * 0.42, 100, W * 0.45, H * 0.5, W * 0.72);
  gr.addColorStop(0, '#f1f4f7'); gr.addColorStop(1, '#d9e0e8'); b.fillStyle = gr; b.fillRect(0, 0, W, H);
  bgTex = new T.CanvasTexture(bc); bgTex.colorSpace = T.SRGBColorSpace; photos.bg = bc;

  makeThumbs();
  scene.background = bgTex;
  const rt = new T.WebGLRenderTarget(W, H, { type: T.HalfFloatType, samples: 8 });
  composer = new EffectComposer(renderer, rt); composer.setPixelRatio(1); composer.setSize(W, H);
  composer.addPass(new RenderPass(scene, cam));
  gtao = new GTAOPass(scene, cam, W, H); gtao.blendIntensity = 0.85;
  gtao.updateGtaoMaterial({ radius: 0.012, distanceExponent: 1.4, thickness: 0.02, scale: 1.1, samples: 16, distanceFallOff: 1, screenSpaceRadius: false });
  gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 5, rings: 2, samples: 12 });
  const u = gtao._overrideVisibility ? '_' : '', hideFn = u + 'overrideVisibility', showFn = u + 'restoreVisibility'; // three r17x 起方法名带下划线
  const ov = gtao[hideFn].bind(gtao);
  gtao[hideFn] = () => { ov(); scene.background = null; for (const p of pieces.values()) if (p.h.visible && p.alpha < 0.98) { p.h.visible = false; p.cut = true; } };
  const rs = gtao[showFn].bind(gtao); gtao[showFn] = () => { scene.background = bgTex; for (const p of pieces.values()) if (p.cut) { p.h.visible = true; p.cut = false; } rs(); };
  composer.addPass(gtao); composer.addPass(new OutputPass());
  compile();
  return { pieces: pieces.size, total: data.tl.total };
}

function add(name, h, pack, screw, nut) {
  const mats = [], own = new Map();
  h.traverse(m => {
    if (!m.isMesh) return;
    const src = Array.isArray(m.material) ? m.material : [m.material];
    const c = src.map(s => {
      if (own.has(s)) return own.get(s);
      const x = s.clone(); own.set(s, x); mats.push(x); return x;
    });
    m.material = c.length > 1 ? c : c[0]; m.castShadow = m.receiveShadow = true;
  });
  if (pack) {
    const steel = screw || nut || /^(washer|bearing|pin_)/.test(name), f = FINISH.find(f => f[0].test(name));
    for (const m of mats) {
      if (steel) { m.color.set('#c3cad2'); m.metalness = 0.5; m.roughness = 0.36; }
      else if (f) { m.color.set(f[1]); m.roughness = f[2]; m.metalness = f[3]; }
    }
    if (PRINT.test(name) || /^(donor|CF328|UBEC_H)/.test(name)) h.traverse(m => {
      if (!m.isMesh) return;
      const e = new T.LineSegments(new T.EdgesGeometry(m.geometry, 32), new T.LineBasicMaterial({ color: 0x0e141b, transparent: true, opacity: 0.3 }));
      e.userData.edge = true; m.add(e);
    });
  }
  for (const m of mats) { m.userData = { c: m.color.clone(), o: m.opacity, t: m.transparent, e: m.emissive ? m.emissive.clone() : null, ei: m.emissiveIntensity }; m.envMapIntensity = 1; }
  scene.add(h); h.updateMatrixWorld(true);
  const box = new T.Box3().setFromObject(h, true), p = { name, h, mats, screw, nut, pack, box, center: box.getCenter(V()), side: 0, alpha: 1 };
  p.side = Math.abs(p.center.y) < 0.002 ? 0 : Math.sign(p.center.y); p.edges = []; h.traverse(o => { if (o.userData.edge) p.edges.push(o); });
  p.tilt = TILT.test(name); pieces.set(name, p); return p;
}

// 线材三角形按沿线距离排序，用 drawRange 生长
function orderAlong(p) {
  p.h.traverse(m => {
    if (!m.isMesh) return;
    const geo = m.geometry, pos = geo.attributes.position, idx = Array.from(geo.index.array), key = new Map(), id = new Int32Array(pos.count); let n = 0;
    for (let i = 0; i < pos.count; i++) { const k = [pos.getX(i), pos.getY(i), pos.getZ(i)].map(v => Math.round(v * 2e6)).join(); if (!key.has(k)) key.set(k, n++); id[i] = key.get(k); }
    const adj = Array.from({ length: n }, () => []), P = new Float32Array(n * 3); for (let i = 0; i < pos.count; i++) P.set([pos.getX(i), pos.getY(i), pos.getZ(i)], id[i] * 3);
    for (let i = 0; i < idx.length; i += 3) for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) { adj[id[idx[i + a]]].push(id[idx[i + b]]); adj[id[idx[i + b]]].push(id[idx[i + a]]); }
    const run = s => { // 桶式最短路近似：Bellman 队列
      const d = new Float32Array(n).fill(Infinity), q = [s]; d[s] = 0; const inq = new Uint8Array(n);
      for (let h = 0; h < q.length; h++) { const u = q[h]; inq[u] = 0; for (const w of adj[u]) { const l = d[u] + Math.hypot(P[u * 3] - P[w * 3], P[u * 3 + 1] - P[w * 3 + 1], P[u * 3 + 2] - P[w * 3 + 2]); if (l < d[w] - 1e-7) { d[w] = l; if (!inq[w]) { inq[w] = 1; q.push(w); } } } }
      return d;
    };
    const far = d => { let b = 0, v = -1; for (let i = 0; i < n; i++) if (d[i] < Infinity && d[i] > v) { v = d[i]; b = i; } return b; };
    const d = run(far(run(0))), tri = []; for (let i = 0; i < idx.length; i += 3) tri.push([Math.min(1e9, d[id[idx[i]]] + d[id[idx[i + 1]]] + d[id[idx[i + 2]]]), idx[i], idx[i + 1], idx[i + 2]]);
    tri.sort((a, b) => a[0] - b[0]); geo.setIndex(tri.flatMap(t => t.slice(1))); m.userData.count = idx.length;
  });
}

// 鞍座内侧硅胶片：取朝向机身的承托面外偏 0.9 mm
function buildPad() {
  const src = pieces.get('01_saddle'); const v = []; const a = V(), b = V(), c = V(), n = V();
  src.h.traverse(m => { if (!m.isMesh) return; const q = m.geometry.attributes.position, ix = m.geometry.index;
    for (let i = 0; i < (ix ? ix.count : q.count); i += 3) {
      [a, b, c].forEach((p, k) => p.fromBufferAttribute(q, ix ? ix.getX(i + k) : i + k).applyMatrix4(m.matrixWorld));
      n.copy(b).sub(a).cross(c.clone().sub(a)); if (n.lengthSq() < 1e-18) continue; n.normalize(); const o = a.clone().add(b).add(c).divideScalar(3);
      const inward = -n.y * Math.sign(o.y), top = -n.z;
      if (o.z > 0.0408 && o.z < 0.0503 && Math.abs(o.y) < 0.0355 && (top > 0.5 || (inward > 0.5 && Math.abs(o.y) > 0.027)) && Math.abs(n.x) < 0.3) for (const p of [a, b, c]) v.push(...p.clone().addScaledVector(n, 0.0009).toArray());
    } });
  const geo = new T.BufferGeometry(); geo.setAttribute('position', new T.Float32BufferAttribute(v, 3)); geo.computeVertexNormals();
  const h = new T.Group(); h.add(new T.Mesh(geo, new T.MeshStandardMaterial({ color: '#ff9a3c', roughness: 0.8, side: T.DoubleSide }))); add('PAD', h, false);
}

function makeThumbs() {
  const want = new Set(); for (const c of data.tl.chapters) for (const m of c.card?.mats ?? []) want.add(m[0]); for (const b of data.tl.beats) for (const u of b.use ?? []) want.add(u[0]);
  const w = 360, h = 270, c2 = new T.PerspectiveCamera(20, w / h, 0.001, 10); c2.up.set(0, 0, 1);
  renderer.setSize(w, h, false); renderer.setClearColor(0, 0); scene.background = null; key.castShadow = false;
  for (const s of want) {
    const list = s === '.33prints' ? [...pieces.values()].filter(p => PRINT.test(p.name) && !/adapter/.test(p.name)) : s === 'W:USB' ? sel('W:USB|H:USB') : /^(W:|H:JR|H:Phase)/.test(s) ? sel(s) : sel(s).slice(0, /skid|cap\[|prop_|04_arm\b/.test(s) ? 9 : 1);
    if (!list.length) throw Error('thumb ' + s);
    const box = new T.Box3(); for (const p of pieces.values()) { p.h.visible = list.includes(p); if (p.h.visible) box.union(p.box); }
    const dir = (/^(03_|13_|10_|11_)/.test(s) ? V(-0.8, -0.8, 0.6) : /WAGO/.test(s) ? V(-0.35, -1, 0.5) : /MicoAir_M|^MicoAir/.test(s) ? V(-0.5, 0.6, -0.9) : V(0.8, -0.75, 0.62)).normalize(), ctr = box.getCenter(V());
    const [r, u] = basis(dir); let hx = 0, hy = 0, hz = 0;
    for (const k of corners(box)) { k.sub(ctr); hx = Math.max(hx, Math.abs(k.dot(r))); hy = Math.max(hy, Math.abs(k.dot(u))); hz = Math.max(hz, k.dot(dir)); }
    const tn = Math.tan(10 * Math.PI / 180), dist = Math.max(hy / tn, hx / tn / (w / h)) * 1.1 + hz; c2.near = dist * 0.05; c2.far = dist * 4; c2.updateProjectionMatrix();
    c2.position.copy(ctr).addScaledVector(dir, dist); c2.lookAt(ctr); key.position.copy(c2.position).addScaledVector(u, dist * 0.7).addScaledVector(r, -dist * 0.5); key.target.position.copy(ctr); key.target.updateMatrixWorld();
    renderer.render(scene, c2); const cv = new OffscreenCanvas(w, h); cv.getContext('2d').drawImage(renderer.domElement, 0, 0); thumbs.set(s, cv);
  }
  key.castShadow = true; renderer.setSize(W, H, false);
}
const hull = p => { // 26 个方向的极值顶点（零件坐标）
  if (p.hull) return p.hull; const D = [], v = V(); for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-1, 0, 1]) if (x || y || z) D.push([V(x, y, z).normalize(), -1e9, V()]);
  const I = new T.Matrix4().copy(p.h.matrixWorld).invert();
  p.h.traverse(m => { if (!m.isMesh) return; const q = m.geometry.attributes.position, L = I.clone().multiply(m.matrixWorld); for (let i = 0; i < q.count; i++) { v.fromBufferAttribute(q, i).applyMatrix4(L); for (const d of D) { const k = v.dot(d[0]); if (k > d[1]) { d[1] = k; d[2].copy(v); } } } });
  return p.hull = D.map(d => d[2]);
};
const basis = d => { const r = V(0, 0, 1).cross(d).normalize(); return [r, d.clone().cross(r).normalize()]; };
const corners = b => [0, 1, 2, 3, 4, 5, 6, 7].map(i => V(i & 1 ? b.max.x : b.min.x, i & 2 ? b.max.y : b.min.y, i & 4 ? b.max.z : b.min.z));

// ── 时间线编译 ──
const chap = new Map(), missing = [];
function compile() {
  for (const c of data.tl.chapters) {
    const bs = data.tl.beats.filter(b => b.chapter === c.id); c.t0 = bs[0].t0; c.t1 = bs.at(-1).t0 + bs.at(-1).dur; c.beats = bs;
    const st = new Map(), vis = re(c.setup.vis);
    for (const p of pieces.values()) st.set(p.name, { v0: p.name !== 'PAD' && vis.test(p.name), vis: [], gh: [], mo: [], sh: [], hold: [], pu: [], gr: [], tint: [] });
    let seq = 0;
    for (const b of bs) {
      const ta = a => a === 0 ? b.t0 : b.t0 + b.lead + a * b.speech, end = b.t0 + b.dur;
      for (const a of b.act ?? []) {
        if (a.k === 'tilt') { b.tilt = a.keys.map(([u, d]) => [ta(u), d]); continue; }
        if (a.k === 'pad') { st.get('PAD').vis.push([ta(a.at), 1, seq++]); continue; }
        const L = a.k === 'lift' || a.k === 'slide' ? [...pieces.values()] : sel(a.sel); if (!L.length) missing.push(b.chapter + '/' + b.id + ' ' + a.sel);
        const keys = [...new Set(L.map(p => p.name.replace(/_-?1(?=_|$)/, '_#').replace(/([_L-]?)[LR](?=\d?$|_|\d)/, '#')))].sort();
        for (const p of L) {
          const s = st.get(p.name), i = keys.indexOf(p.name.replace(/_-?1(?=_|$)/, '_#').replace(/([_L-]?)[LR](?=\d?$|_|\d)/, '#')), t = ta(a.at ?? 0) + i * (a.st ?? 0), dur = a.dur, y = d => [0, d * (p.side || 1), 0];
          const come = (off, kind, spin) => { s.vis.push([b.t0, 0, 1e6 + seq++], [t, 1, 1e6 + seq++]); s.mo.push({ t, dur, off: MM(off), spin, bs: b.t0 }); if (kind) s.tint.push([t, end, kind]); else s.pu.push([t, dur + 0.7]); };
          if (a.k === 'in') come(a.off);
          else if (a.k === 'inY') come(y(a.d));
          else if (a.k === 'nut') come(a.off, 'nut');
          else if (a.k === 'nutR') { const o = p.center.clone().sub(V(AX.x, p.center.y, AX.z)).normalize().multiplyScalar(a.r); come(o.toArray(), 'nut'); }
          else if (a.k === 'bolt') { if (!p.screw) { missing.push('not screw ' + p.name); continue; } come(p.screw.axis.map(x => -x * a.dist), 'bolt', V(...p.screw.axis)); }
          else if (a.k === 'out') { const o = typeof a.off === 'number' ? p.screw.axis.map(x => -x * a.off) : a.off; s.mo.push({ t, dur, off: MM(o), out: true, spin: p.screw && V(...p.screw.axis), bs: b.t0 }); s.vis.push([t + dur, 0, seq++]); if (p.screw) s.tint.push([b.t0, end, 'bolt']); }
          else if (a.k === 'wire') { s.vis.push([b.t0, 0, 1e6 + seq++], [t, 1, 1e6 + seq++]); s.gr.push([t, dur]); }
          else if (a.k === 'show' || a.k === 'hide') s.vis.push([t, +(a.k === 'show'), seq++]);
          else if (a.k === 'ghost' || a.k === 'solid') s.gh.push([t, +(a.k === 'ghost')]);
          else if (a.k === 'shift') s.sh.push({ t, dur, a: MM(a.from), b: MM(a.to), bs: b.t0 });
          else if (a.k === 'shiftY') s.sh.push({ t, dur, a: MM(y(a.d)), b: V(), bs: b.t0 });
          else if (a.k === 'holdY') s.hold.push({ t0: b.t0, t1: end, add: MM(y(a.d)) });
          else if (a.k === 'gather') s.hold.push({ t0: b.t0, t1: end, at: V((a.x ?? 0) / 1000, a.y / 1000, (a.z ?? 0) / 1000), flip: a.flip });
          else if (a.k === 'pulse') s.pu.push([t, a.dur]);
          else if (a.k === 'lift') s.sh.push({ t, dur, a: V(), b: V(0, 0, a.z / 1000), bs: b.t0, until: end });
          else if (a.k === 'slide') s.sh.push({ t, dur, bump: MM(a.v), bs: b.t0 });
          else throw Error(a.k);
        }
      }
      for (const x of [...(b.tags ?? []).map(t => t[1]), ...(b.cam ? [b.cam[1]] : [])]) if (!sel(x).length) missing.push(b.id + ' sel ' + x);
    }
    for (const s of st.values()) s.vis = s.vis.sort((x, y) => x[0] - y[0] || x[2] - y[2]).filter((e, i, A) => A[i + 1]?.[0] !== e[0]); // 同一时刻只留最后一条
    chap.set(c.id, st);
  }
  if (missing.length) throw Error('选择器无匹配:\n' + missing.join('\n'));
}
const beatAt = t => { const B = data.tl.beats; let i = B.findIndex(b => t < b.t0 + b.dur); return i < 0 ? B.length - 1 : i; };

function poseOf(p, s, t, b) { // 偏移（不含倾转）
  const o = V(); let from = 0; s.mo.forEach((m, i) => { if (!m.out && t >= m.bs) from = i; });
  for (const m of s.mo.slice(from)) { const u = clamp((t - m.t) / m.dur), e = m.spin ? easeIO(u) : easeOut(u); if (t < m.bs) continue; o.addScaledVector(m.off, m.out ? easeIO(u) : 1 - e); }
  for (const m of s.sh) {
    if (t < m.bs || (m.until && t > m.until)) continue; const u = (t - m.t) / m.dur;
    if (m.bump) o.addScaledVector(m.bump, Math.sin(Math.PI * smooth(u)) * (u > 0 && u < 1 ? 1 : 0)); else o.add(m.a.clone().lerp(m.b, easeIO(u)));
  }
  for (const h of s.hold) if (t >= h.t0 && t < h.t1) o.add(h.add ?? h.at.clone().sub(p.center));
  return o;
}
const visAt = (s, t) => { let v = s.v0 ? 1 : 0; for (const e of s.vis) { if (e[0] > t) break; v = e[1]; } return v; };
function settle(p, s, t, b) { // 段首位置与上一段末尾不同的零件，平滑移过去而不是跳过去
  const x = (t - b.t0) / 0.9; if (x >= 1 || x < 0) return null; const q = data.tl.beats[data.tl.beats.indexOf(b) - 1];
  if (!q || q.card || q.chapter !== b.chapter || !visAt(s, b.t0 - 1e-3) || !visAt(s, b.t0 + 1e-6)) return null;
  const d = poseOf(p, s, b.t0 - 1e-3, q).sub(poseOf(p, s, b.t0 + 1e-6, b)); return d.lengthSq() < 1e-10 ? null : d.multiplyScalar(1 - easeIO(x));
}
function tiltAt(b, t) { const k = b.tilt; if (!k) return 0; if (t <= k[0][0]) return k[0][1]; for (let i = 1; i < k.length; i++) if (t < k[i][0]) return k[i - 1][1] + (k[i][1] - k[i - 1][1]) * smooth((t - k[i - 1][0]) / (k[i][0] - k[i - 1][0])); return k.at(-1)[1]; }
const Cb = new T.Color(RED), Cn = new T.Color(BLUE), Co = new T.Color('#ff7a00'), EXC = V(-0.05, 0, 0.05);
let explodeK = 0, saddle;

function apply(b, t) {
  saddle ??= [...pieces.keys()].find(n => n.startsWith('01_'));
  const st = chap.get(b.chapter), deg = tiltAt(b, t), qT = new T.Quaternion().setFromAxisAngle(V(0, 1, 0), deg * Math.PI / 180);
  explodeK = 0; if (b.explode) { const [a, m, z] = b.explode.map(u => b.t0 + b.lead + u * b.speech); explodeK = easeIO((t - a) / (m - a)) * (1 - easeIO((t - z) / 1.6)); }
  for (const p of pieces.values()) {
    const s = st.get(p.name); let v = s.v0 ? 1 : 0, pv = v, tv = -1e9;
    for (const e of s.vis) { if (e[0] > t) break; if (e[1] !== v) { pv = v; v = e[1]; tv = e[0]; } }
    let al = v ? (pv ? 1 : clamp((t - tv) / 0.22)) : (pv ? (1 - clamp((t - tv) / 0.36)) ** 2 : 0);
    if (al <= 0) { p.h.visible = false; p.alpha = 0; continue; }
    p.h.visible = true;
    let gk = 0; for (const [tt, on] of s.gh) if (tt <= t) gk = on ? Math.max(gk, smooth((t - tt) / 0.5)) : gk * (1 - smooth((t - tt) / 0.5));
    al *= 1 - gk * 0.78;
    const host = p.name === 'PAD' ? pieces.get(saddle) : p, hs = p.name === 'PAD' ? st.get(saddle) : s, tp = v ? t : Math.min(t, tv - 1e-3); // 硅胶片跟随鞍座；淡出时停在原位
    const o = poseOf(host, hs, tp, b), q = new T.Quaternion(), hold = s.hold.find(h => h.flip && tp >= h.t0 && tp < h.t1), sd = v && settle(host, hs, t, b); if (sd) o.add(sd);
    if (explodeK && p.pack !== undefined) { const d = p.center.clone().sub(EXC); o.add(V(d.x * 1.5, d.y * 0.62, d.z * 1.5).multiplyScalar(explodeK)); if (p.screw) o.addScaledVector(V(...p.screw.axis), -0.03 * explodeK); }
    let piv = p.center;
    if (hold) q.setFromAxisAngle(V(1, 0, 0), Math.PI);
    for (const m of s.mo) if (m.spin && t >= m.bs && t < m.t + m.dur + 0.1) { const u = clamp((t - m.t) / m.dur); q.premultiply(new T.Quaternion().setFromAxisAngle(m.spin, (m.out ? -1 : 1) * Math.PI * 5 * easeIO(u))); piv = V(...p.screw.seat_mm).multiplyScalar(0.001); }
    if (b.spin && /^prop_/.test(p.name)) { q.setFromAxisAngle(V(0, 0, 1), p.side * (t - b.t0) * 3.1); piv = V(AX.x, p.side * 0.19, 0); }
    // 先绕自身，再平移，再随倾转轴
    const M = new T.Matrix4().makeTranslation(piv.x + o.x, piv.y + o.y, piv.z + o.z).multiply(new T.Matrix4().makeRotationFromQuaternion(q)).multiply(new T.Matrix4().makeTranslation(-piv.x, -piv.y, -piv.z));
    if (p.tilt && deg) M.premultiply(new T.Matrix4().makeTranslation(AX.x, 0, AX.z).multiply(new T.Matrix4().makeRotationFromQuaternion(qT)).multiply(new T.Matrix4().makeTranslation(-AX.x, 0, -AX.z)));
    p.h.matrixAutoUpdate = false; p.h.matrix.copy(M); p.h.matrixWorldNeedsUpdate = true; p.M = M;
    if (p.frames) { const f = (deg + 90) / 5, i = Math.min(35, Math.floor(f)), k = f - i, m = p.h.children[0]; if (p.last !== deg) { const A = p.frames[i], B = p.frames[i + 1], P = m.geometry.attributes.position.array; for (let j = 0; j < P.length; j++) P[j] = A[j] + (B[j] - A[j]) * k; m.geometry.attributes.position.needsUpdate = true; m.geometry.computeVertexNormals(); p.last = deg; } }
    const gr = s.gr.filter(x => t >= x[0]).at(-1); p.h.traverse(m => { if (m.userData.count) m.geometry.setDrawRange(0, gr ? Math.floor(m.userData.count / 3 * smooth((t - gr[0]) / gr[1])) * 3 : Infinity); });
    let tk = 0, tc = Cb; for (const [a, z, k] of s.tint) if (t >= a) { const x = t < z ? 1 : 1 - clamp((t - z) / 0.7); if (x > tk) { tk = x; tc = k === 'nut' ? Cn : Cb; } }
    let pk = 0; for (const [a, d] of s.pu) if (t >= a && t < a + d) pk = Math.max(pk, smooth((t - a) / 0.25) * smooth((a + d - t) / 0.6) * (0.75 + 0.25 * Math.cos((t - a) * 5)));
    p.alpha = al;
    for (const m of p.mats) {
      const u = m.userData, tr = al < 0.995 || u.t; if (m.transparent !== tr) { m.transparent = tr; m.needsUpdate = true; } m.opacity = u.o * al; m.depthWrite = al > 0.6 && !(u.t && u.o < 0.7);
      m.color.copy(u.c); if (pk) m.color.lerp(Co, 0.75 * pk); if (tk) m.color.lerp(tc, tk);
      if (m.emissive) { m.emissive.copy(u.e); m.emissiveIntensity = u.ei; if (pk) { m.emissive.lerp(Co, 1); m.emissiveIntensity = 0.26 * pk; } else if (tk) { m.emissive.copy(tc); m.emissiveIntensity = 0.22 * tk; } }
    }
    for (const e of p.edges) e.material.opacity = 0.3 * (gk ? Math.max(0.5, al) : al);
  }
}

// ── 镜头 ──
const hasPanel = b => !!(b.use || b.panel || b.panel2 || b.legend);
function camPose(b, t) {
  if (!b.cam) return null;
  if (!b.pose) {
    const [d, s, m] = b.cam, dir = V(...d).normalize(), te = b.t0 + b.dur - 0.05, st = chap.get(b.chapter), box = new T.Box3(), pts = [];
    for (const p of sel(s)) { const x = st.get(p.name), noLift = { ...x, sh: x.sh.filter(k => !k.until && !k.bump), mo: x.mo.filter(k => !k.out) }; const o = poseOf(p, noLift, te, b); for (const c of hull(p)) { const q = c.clone().add(o); pts.push(q); box.expandByPoint(q); } }
    const ctr = box.getCenter(V()), [r, u] = basis(dir); let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9, z1 = -1e9;
    for (const k of pts) { const q = k.clone().sub(ctr), x = q.dot(r), y = q.dot(u); x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); z1 = Math.max(z1, q.dot(dir)); }
    ctr.addScaledVector(r, (x0 + x1) / 2).addScaledVector(u, (y0 + y1) / 2);
    const P = hasPanel(b), aw = b.hero ? 1250 : P ? 1180 : 1560, ah = 700, tn = Math.tan(FOV * Math.PI / 360), dist = Math.max((y1 - y0) / 2 / (tn * ah / H), (x1 - x0) / 2 / (tn * aw / H)) * m + z1 * 0.6;
    b.pose = { dir, ctr, dist, cx: b.hero ? 1180 : P ? 725 : 960, cy: 545, r: Math.max(x1 - x0, y1 - y0) / 2 };
  }
  const p = b.pose, k = clamp((t - b.t0) / b.dur, 0, 1), a = (b.drift ?? 7) * (k - 0.5) * Math.PI / 180;
  return { ...p, dir: p.dir.clone().applyAxisAngle(V(0, 0, 1), a) };
}
function setCam(b, i, t) {
  let p = camPose(b, t); const q = data.tl.beats[i - 1], x = (t - b.t0) / 1.25;
  if (q && q.chapter === b.chapter && q.cam && x < 1) {
    const o = camPose(q, q.t0 + q.dur), e = easeIO(x);
    const az = v => Math.atan2(v.y, v.x), el = v => Math.asin(v.z); let da = az(p.dir) - az(o.dir); da = ((da + 3 * Math.PI) % (2 * Math.PI)) - Math.PI; const A = az(o.dir) + da * e, E = el(o.dir) + (el(p.dir) - el(o.dir)) * e;
    p = { dir: V(Math.cos(A) * Math.cos(E), Math.sin(A) * Math.cos(E), Math.sin(E)), ctr: o.ctr.clone().lerp(p.ctr, e), dist: Math.exp(Math.log(o.dist) + (Math.log(p.dist) - Math.log(o.dist)) * e), cx: o.cx + (p.cx - o.cx) * e, cy: p.cy, r: o.r + (p.r - o.r) * e };
  }
  const dist = p.dist * (1 + 0.3 * explodeK); cam.position.copy(p.ctr).addScaledVector(p.dir, dist); cam.near = Math.max(0.004, dist - 0.75); cam.far = dist + 1.2; cam.lookAt(p.ctr);
  cam.setViewOffset(W, H, W / 2 - p.cx, H / 2 - p.cy, W, H); cam.updateProjectionMatrix(); cam.updateMatrixWorld(true);
  const [r, u] = basis(p.dir), R = Math.max(0.05, p.r * 1.5) * (1 + explodeK); key.position.copy(p.ctr).addScaledVector(p.dir, 0.8).addScaledVector(u, 0.75).addScaledVector(r, -0.55); key.target.position.copy(p.ctr); key.target.updateMatrixWorld(); head.position.copy(cam.position); head.target.position.copy(p.ctr); head.target.updateMatrixWorld();
  const s = key.shadow.camera; s.left = s.bottom = -R; s.right = s.top = R; s.near = 0.1; s.far = 2.6; s.updateProjectionMatrix();
}
const project = v => { const q = v.clone().project(cam); return [(q.x + 1) / 2 * W, (1 - q.y) / 2 * H]; };

// ── 版面 ──
const F = (s, w = 500) => `${w} ${s}px MiSans, "PingFang SC", sans-serif`;
const text = (s, x, y, size, color = INK, w = 500, al = 'left') => { g.font = F(size, w); g.fillStyle = color; g.textAlign = al; g.textBaseline = 'middle'; g.fillText(s, x, y); g.textAlign = 'left'; };
const width = (s, size, w = 500) => { g.font = F(size, w); return g.measureText(s).width; };
const rr = (x, y, w, h, r, fill, stroke, lw = 1.5) => { g.beginPath(); g.roundRect(x, y, w, h, r); if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = lw; g.stroke(); } };
const card = (x, y, w, h) => { g.save(); g.shadowColor = 'rgba(30,45,65,.14)'; g.shadowBlur = 26; g.shadowOffsetY = 8; rr(x, y, w, h, 16, 'rgba(255,255,255,.96)'); g.restore(); rr(x, y, w, h, 16, null, LINE); };
const fit = (s, max, size, w) => { while (width(s, size, w) > max && size > 15) size -= 1; return size; };
const alpha = (a, f) => { g.save(); g.globalAlpha *= clamp(a); f(); g.restore(); };
const thumb = (k, x, y, w, h) => { const c = thumbs.get(k), s = Math.min(w / c.width, h / c.height); g.drawImage(c, x + (w - c.width * s) / 2, y + (h - c.height * s) / 2, c.width * s, c.height * s); };
const tick = (x, y, c) => { g.strokeStyle = c; g.lineWidth = 4; g.lineCap = 'round'; g.lineJoin = 'round'; g.beginPath(); g.moveTo(x - 7, y); g.lineTo(x - 2, y + 6); g.lineTo(x + 8, y - 7); g.stroke(); };

const leave = (b, t) => smooth((b.t0 + b.dur - t) / 0.28); // 段末淡出
function header(b, t) {
  const c = data.tl.chapters.find(c => c.id === b.chapter), a = smooth((t - b.t0) / 0.35) * leave(b, t), wa = b.warn ? smooth((t - b.t0 - 0.1) / 0.4) * leave(b, t) : 0;
  if (!b.hero) for (const [y0, y1, a] of [[0, 235 + 65 * wa, 0.93], [1080, 985, 0.9]]) { const q = g.createLinearGradient(0, y0, 0, y1); q.addColorStop(0, `rgba(232,237,242,${a})`); q.addColorStop(0.6, `rgba(232,237,242,${a * 0.72})`); q.addColorStop(1, 'rgba(232,237,242,0)'); g.fillStyle = q; g.fillRect(0, Math.min(y0, y1), W, Math.abs(y1 - y0)); }
  g.drawImage(photos.logo, W - 60 - 180, 42, 180, 180 * photos.logo.height / photos.logo.width);
  if (b.hero) return;
  let x = 60; const lab = c.step ? `第 ${c.step} 步 / 10` : c.title, w = width(lab, 26, 700) + 36; rr(x, 40, w, 46, 10, ORANGE); text(lab, x + 18, 64, 26, '#fff', 700);
  if (c.step) text(c.title, x + w + 18, 64, 26, MUTE, 500);
  alpha(a, () => text(b.title, 58, 124, 50, INK, 700));
  if (b.warn) alpha(smooth((t - b.t0 - 0.5) / 0.4) * leave(b, t), () => { const s = 27, w = width(b.warn, s, 700) + 78; rr(60, 164, w, 50, 10, '#fff0ee', RED, 2); rr(72, 174, 30, 30, 15, RED); text('!', 87, 190, 24, '#fff', 700, 'center'); text(b.warn, 116, 190, s, '#b3261a', 700); });
}
function subtitle(b, t) {
  const s = b.subs.find(([a, z]) => t - b.t0 >= a && t - b.t0 < z + 0.12); if (!s) return;
  const size = fit(s[2], 1500, 40, 500), w = width(s[2], size, 500) + 64; rr((W - w) / 2, 938, w, 68, 14, 'rgba(22,29,39,.88)'); text(s[2], W / 2, 973, size, '#fff', 500, 'center');
}
function progress(t) {
  const C = data.tl.chapters, x0 = 60, x1 = W - 60, gap = 6, T0 = data.tl.total, sc = (x1 - x0 - gap * (C.length - 1)) / T0; let x = x0;
  for (const c of C) { const w = (c.t1 - c.t0) * sc, on = t >= c.t0 && t < c.t1; rr(x, 1056, w, 7, 3.5, '#c3ccd6'); const k = clamp((t - c.t0) / (c.t1 - c.t0)); if (k > 0) rr(x, 1056, Math.max(7, w * k), 7, 3.5, ORANGE); if (w > 44) text((c.step ? c.step + ' ' : '') + c.short, x + 1, 1038, 18, on ? '#b45a08' : '#7c8896', on ? 700 : 500); x += w + gap; }
}
function panels(b, t) {
  if (!hasPanel(b)) return; const X = 1420, w = 440; let y = 236; const a = smooth((t - b.t0 - 0.15) / 0.45), dx = (1 - a) * 26;
  const hot = i => { const h = b.panel?.hot; if (!h) return 1; const at = b.t0 + b.lead + h[i] * b.speech, nx = h[i + 1] !== undefined ? b.t0 + b.lead + h[i + 1] * b.speech : 1e9; return t < at ? 0 : t < nx ? 2 : 1; };
  alpha(a * leave(b, t), () => { g.translate(dx, 0);
    if (b.use) {
      const n = b.use.length, h = 58 + n * 98; card(X, y, w, h); text('这一步要拿', X + 24, y + 33, 24, MUTE, 700);
      b.use.forEach(([k, name, q, kind], i) => { const yy = y + 58 + i * 98, c = KIND[kind ?? 'part']; if (i) { g.fillStyle = '#e8edf2'; g.fillRect(X + 20, yy - 1, w - 40, 1.5); } rr(X + 20, yy + 8, 5, 74, 2.5, c); thumb(k, X + 34, yy + 5, 108, 81); const [n1, n2] = name.split(' · '), qs = fit(q, 100, 27, 700), nw = w - 156 - 22 - width(q, qs, 700) - 14; text(n1, X + 156, yy + (n2 ? 32 : 45), fit(n1, nw, 25, 700), INK, 700); if (n2) text(n2, X + 156, yy + 62, fit(n2, nw, 20, 500), MUTE, 500); text(q, X + w - 22, yy + 45, qs, c, 700, 'right'); });
      y += h + 18;
    }
    if (b.photo) {
      const h = 330; card(X, y, w, h); g.save(); g.beginPath(); g.roundRect(X + 12, y + 12, w - 24, h - 24, 10); g.clip();
      if (b.photo === 'fc8p') { const S = 306, ox = X + (w - S) / 2, oy = y + 12, k = S / 456; g.save(); g.translate(ox + S / 2, oy + S / 2); g.rotate(Math.PI / 2); g.drawImage(photos.fc8p, 317, 371, 456, 456, -S / 2, -S / 2, S, S); g.restore(); g.restore(); g.save(); rr(ox + 398 * k, oy + 232 * k, 56 * k, 140 * k, 6, null, RED, 4); text('8P', ox + S + 12, oy + 302 * k, 24, RED, 700); text('↑', X + 40, oy + 24, 30, MUTE, 700, 'center'); text('机头', X + 40, oy + 56, 19, MUTE, 700, 'center'); }
      else { const i = photos.bus, s = Math.min((w - 24) / i.width, (h - 24) / i.height); g.drawImage(i, X + (w - i.width * s) / 2, y + (h - i.height * s) / 2, i.width * s, i.height * s); }
      g.restore(); y += h + 18;
    }
    if (b.legend) { const R = [[RED, '螺钉', '正在拧的'], [BLUE, '螺母', '正在埋的'], [ORANGE, '零件', '当前要装的'], [TEAL, '线材', '正在接的']], h = 64 + R.length * 64; card(X, y, w, h); text('颜色含义', X + 24, y + 35, 24, MUTE, 700); R.forEach(([c, n, d], i) => { const yy = y + 92 + i * 64; rr(X + 26, yy - 17, 34, 34, 8, c); text(n, X + 80, yy, 28, INK, 700); text(d, X + 160, yy, 24, MUTE); }); }
    if (b.panel2) { const h = 330; card(X, y, w, h); text(b.panel2.title, X + 24, y + 35, 24, MUTE, 700); b.panel2.cells.forEach(([n, d, c], i) => { const xx = X + 24 + (i % 2) * 200, yy = y + 64 + (i >> 1) * 122, at = b.t0 + b.lead + [0.36, 0.48, 0.6, 0.72][i] * b.speech, on = t >= at; rr(xx, yy, 190, 110, 12, on ? (c === 'red' ? '#fdeae8' : '#eef2f6') : '#f7f9fb', on ? (c === 'red' ? RED : '#4d5a69') : LINE, on ? 2.5 : 1.5); text(n, xx + 28, yy + 56, 56, on ? (c === 'red' ? RED : INK) : '#aeb8c3', 700); text(d, xx + 172, yy + 56, 25, on ? INK : '#aeb8c3', 500, 'right'); }); y += h + 18; }
    const p = b.panel; if (!p) return;
    if (p.type === 'term') { const h = 90 + p.lines.length * 42; rr(X, y, w, h, 16, '#161d27'); text(p.title, X + 24, y + 34, 21, '#8fa0b3', 700); p.lines.forEach((l, i) => { if (hot(i)) { g.font = `500 ${19.5}px Menlo, monospace`; g.fillStyle = l.startsWith('$') || l.startsWith(' ') ? '#ffb45e' : '#9fe0b4'; g.textBaseline = 'middle'; g.fillText(l, X + 24, y + 82 + i * 42); } }); return; }
    const rh = p.type === 'check' ? 74 : 60, h = 62 + p.rows.length * rh + 8; card(X, y, w, h); text(p.title, X + 24, y + 35, fit(p.title, w - 48, 24, 700), MUTE, 700);
    p.rows.forEach((r, i) => {
      const yy = y + 62 + i * rh, s = hot(i), c = s ? INK : '#a3aeba'; if (s === 2) rr(X + 12, yy + 3, w - 24, rh - 6, 10, '#fff1e2', ORANGE, 2);
      if (p.type === 'check') { rr(X + 26, yy + rh / 2 - 15, 30, 30, 8, s ? '#e6f5ee' : '#f1f4f7', s ? '#17915b' : '#c4cdd6', 2); if (s) tick(X + 41, yy + rh / 2, '#17915b'); wrap(r, X + 72, yy + rh / 2, w - 96, 23, c); }
      else if (p.type === 'table') { const cw = [0, 1, 2].map(k => Math.max(...p.rows.map(q => width(q[k], 24, 700)))), sc = Math.min(1, (w - 56 - 44) / (cw[0] + cw[1] + cw[2])), gp = Math.min(48, (w - 56 - sc * (cw[0] + cw[1] + cw[2])) / 2), cx = [28, 28 + cw[0] * sc + gp, 28 + (cw[0] + cw[1]) * sc + 2 * gp]; r.forEach((v, k) => text(v, X + cx[k], yy + rh / 2, 24 * sc, v === '✕' ? RED : c, k === 0 || s === 2 ? 700 : 500)); }
      else { const vw = Math.min(230, width(r[1], 24, 700)); text(r[1], X + w - 26, yy + rh / 2, fit(r[1], 230, 24, 700), s ? '#b45a08' : '#a3aeba', 700, 'right'); text(r[0], X + 28, yy + rh / 2, fit(r[0], w - 70 - vw, 24, 500), c, 500); }
    });
  });
}
function wrap(s, x, y, w, size, color) { g.font = F(size, 500); const L = ['']; for (const ch of s) { if (g.measureText(L.at(-1) + ch).width > w) L.push(ch); else L[L.length - 1] += ch; } L.forEach((l, i) => text(l, x, y + (i - (L.length - 1) / 2) * size * 1.3, size, color, 500)); }

const ray = new T.Raycaster();
function visibleAnchor(tag, solids) { // 朝镜头、未被遮挡、靠近零件中心的真实表面点
  let fall = null; const P = sel(tag[1]).filter(p => p.h.visible).map(p => ({ p, c: p.center.clone().applyMatrix4(p.M) })).sort((a, b) => a.c.distanceTo(cam.position) - b.c.distanceTo(cam.position)).slice(0, 8);
  for (const { p, c } of P) {
    const dir = cam.position.clone().sub(c).normalize(), diag = p.box.getSize(V()).length() || 1, C = [], I = new T.Matrix4().copy(p.h.matrixWorld).invert();
    p.h.traverse(m => { if (!m.isMesh) return; const q = m.geometry.attributes.position, st = Math.max(1, Math.floor(q.count / 900)), L = I.clone().multiply(m.matrixWorld);
      for (let i = 0; i < q.count; i += st) { const v = V().fromBufferAttribute(q, i).applyMatrix4(L), w = v.clone().applyMatrix4(p.M).sub(c), dp = w.dot(dir); C.push([Math.sqrt(Math.max(0, w.lengthSq() - dp * dp)) - 0.35 * dp, v]); } });
    C.sort((a, b) => a[0] - b[0]); fall ??= { p, a: C[0][1] };
    for (let k = 0; k < 48; k++) { // 前密后疏地试
      const v = C[Math.min(C.length - 1, Math.floor((k / 48) ** 2 * C.length * 0.9))][1], w = v.clone().applyMatrix4(p.M), sc = project(w); if (sc[0] < 40 || sc[0] > 1880 || sc[1] < 130 || sc[1] > 925) continue;
      const d = w.distanceTo(cam.position); ray.set(cam.position, w.clone().sub(cam.position).normalize()); ray.near = cam.near; ray.far = d - Math.max(0.0012, diag * 0.01);
      if (!solids.some(m => ray.intersectObject(m, false).length)) return { p, a: v, ok: true };
    }
  }
  return fall && { ...fall, ok: false };
}
function prepTags(b, i) {
  const tm = u => b.t0 + b.lead + u * b.speech, end = b.t0 + b.dur - 0.05; b.anch = new Map(); let lastT = null, solids;
  const pose = t => { if (t === lastT) return; lastT = t; apply(b, t); setCam(b, i, t); scene.updateMatrixWorld(true); solids = []; for (const p of pieces.values()) if (p.h.visible && p.alpha > 0.6) p.h.traverse(m => { if (m.isMesh) solids.push(m); }); };
  for (const x of b.tags) { const e = Math.min(end, x[4] ? tm(x[4]) : end), T1 = [e, (tm(x[3]) + e) / 2, tm(x[3]) + 0.9]; let best = null; for (const t of T1) { pose(Math.min(t, end)); let r = visibleAnchor(x, solids); if (!r?.ok && /×/.test(x[0])) { const q = visibleAnchor([0, x[1].replace(/(_-?[\d.]+)$/, '')], solids); if (q?.ok) r = q; } if (r && (!best || r.ok)) best = r; if (r?.ok) break; } if (!best) throw Error('no anchor ' + b.id + ' ' + x[1]); if (!best.ok) (window.hiddenTags ??= []).push(b.chapter + '/' + b.id + ' ' + x[0]); b.anch.set(x, best); }
  pose(end); const mid = b.pose?.cx ?? 960, L = b.tags.map(x => ({ x, pt: tagPt(b, x) })).sort((p, q) => p.pt[0] - q.pt[0]); b.side = new Map(L.map(o => [o.x, o.pt[0] < mid ? 'l' : 'r']));
  if (L.length > 2) { if (L.at(-1).pt[0] < mid) b.side.set(L.at(-1).x, 'r'); if (L[0].pt[0] >= mid) b.side.set(L[0].x, 'l'); }
  b.ord = L.sort((p, q) => p.pt[1] - q.pt[1]).map(o => o.x);
}
const tagPt = (b, x) => { const { p, a } = b.anch.get(x); return project(a.clone().applyMatrix4(p.M ?? new T.Matrix4())); };
function tags(b, t) {
  if (!b.tags) return; const L = b.ord.map(x => { const at = b.t0 + b.lead + x[3] * b.speech, un = x[4] ? b.t0 + b.lead + x[4] * b.speech : 1e9; return { x, a: smooth((t - at) / 0.35) * (1 - smooth((t - un) / 0.3)) * leave(b, t), at, un, pt: tagPt(b, x) }; }), xr = hasPanel(b) ? 1392 : 1860;
  for (const sd of 'lr') {
    const G = L.filter(o => b.side.get(o.x) === sd && t < o.un + 0.3); let y = b.warn ? 262 : 222; const ys = G.map(o => { const v = Math.max(y, o.pt[1] - 60); y = v + 66; return v; }), over = Math.max(0, (ys.at(-1) ?? 0) - 880); G.forEach((o, i) => { o.y = Math.min(ys[i] - over, 880); });
    for (const o of G) if (o.a > 0) alpha(o.a, () => {
      const c = KIND[o.x[2]], s = 26, tw = width(o.x[0], s, 700) + 34, ex = sd === 'l' ? Math.max(60, Math.min(o.pt[0] - 150 - tw, 330)) : Math.min(xr - tw, Math.max(o.pt[0] + 150, 1010)), lx = sd === 'l' ? ex + tw : ex, k = easeOut((t - o.at) / 0.5);
      g.lineCap = 'round'; const px = lx + (o.pt[0] - lx) * k, py = o.y + (o.pt[1] - o.y) * k; for (const [col, lw] of [['rgba(255,255,255,.9)', 6], [c, 2.6]]) { g.beginPath(); g.moveTo(lx, o.y); g.lineTo(px, py); g.strokeStyle = col; g.lineWidth = lw; g.stroke(); }
      g.beginPath(); g.arc(o.pt[0], o.pt[1], 8 * k, 0, 7); g.fillStyle = '#fff'; g.fill(); g.lineWidth = 3.5; g.strokeStyle = c; g.stroke();
      rr(ex, o.y - 24, tw, 48, 10, c); text(o.x[0], ex + 17, o.y + 1, s, '#fff', 700);
    });
  }
}
function arrow3(a, z, c, lab, k) { if (k <= 0) return; const p = project(a), q = project(a.clone().lerp(z, k)), an = Math.atan2(q[1] - p[1], q[0] - p[0]); g.strokeStyle = g.fillStyle = c; g.lineWidth = 11; g.lineCap = 'round'; g.beginPath(); g.moveTo(...p); g.lineTo(q[0] - 20 * Math.cos(an), q[1] - 20 * Math.sin(an)); g.stroke(); g.beginPath(); g.moveTo(q[0] + 14 * Math.cos(an), q[1] + 14 * Math.sin(an)); for (const s of [2.5, -2.5]) g.lineTo(q[0] + 32 * Math.cos(an + s), q[1] + 32 * Math.sin(an + s)); g.fill(); if (k > 0.8) { const w = width(lab, 34, 700) + 36, X = clamp(q[0] + 80 * Math.cos(an), 60 + w / 2, W - 60 - w / 2), Y = q[1] + 56 * Math.sin(an); rr(X - w / 2, Y - 28, w, 56, 12, c); text(lab, X, Y + 2, 34, '#fff', 700, 'center'); } }

function chapterCard(b, t) {
  const c = data.tl.chapters.find(c => c.id === b.chapter), u = t - b.t0; g.drawImage(photos.bg, 0, 0);
  g.drawImage(photos.logo, W - 240, 42, 180, 180 * photos.logo.height / photos.logo.width);
  const a = smooth(u / 0.4), dx = (1 - easeOut(u / 0.7)) * -40;
  alpha(a, () => { g.translate(dx, 0); if (c.step) { text(String(c.step).padStart(2, '0'), 92, 330, 230, ORANGE, 700); text('第 ' + c.step + ' 步，共 10 步', 104, 490, 30, MUTE, 500); } else text('准备', 96, 350, 170, ORANGE, 700);
    let L = [c.title]; if (width(c.title, 54, 700) > 510) { const cut = [...c.title.matchAll(/[、：]|(?=与)/g)].map(m => m.index + m[0].length).filter(i => i > 1).sort((p, q) => Math.abs(p - c.title.length / 2) - Math.abs(q - c.title.length / 2))[0]; L = [c.title.slice(0, cut), c.title.slice(cut)]; } L.forEach((l, i) => text(l, 100, 570 + i * 72, 54, INK, 700));
    if (b.warn) { const y = 590 + L.length * 72, P = b.warn.split('，'); rr(100, y, 500, 46 + P.length * 44, 12, '#fff0ee', RED, 2.5); P.forEach((l, i) => text(l, 124, y + 46 + i * 44, 27, '#b3261a', 700)); } });
  const M = c.card.mats, cols = M.length > 9 ? 4 : 3, rows = Math.ceil(M.length / cols), X = 680, wA = 1180, gp = 18, cw = (wA - gp * (cols - 1)) / cols, ch = Math.min(258, (740 - gp * (rows - 1)) / rows), Y = 140 + (760 - rows * ch - gp * (rows - 1)) / 2;
  M.forEach(([k, n, q, kind], i) => alpha(smooth((u - 0.35 - i * 0.09) / 0.4), () => { const x = X + (i % cols) * (cw + gp), y = Y + Math.floor(i / cols) * (ch + gp) + (1 - easeOut((u - 0.35 - i * 0.09) / 0.5)) * 24, col = KIND[kind ?? 'part']; card(x, y, cw, ch); rr(x + 16, y + 16, 7, 30, 3.5, col); thumb(k, x + 26, y + 10, cw - 52, ch - 92); text(n, x + 20, y + ch - 58, fit(n, cw - 40, 25, 700), INK, 700); const Q = /^[\d /]+$/.test(q) ? '×' + q : q; text(Q, x + 20, y + ch - 24, fit(Q, cw - 40, 24, 500), col, 700); }));
}

export function frame(t) {
  const i = beatAt(t), b = data.tl.beats[i], c = data.tl.chapters.find(c => c.id === b.chapter);
  if (b.card) chapterCard(b, t);
  else {
    if (b.tags && !b.anch) prepTags(b, i); apply(b, t); setCam(b, i, t); scene.updateMatrixWorld(); composer.render(); g.drawImage(renderer.domElement, 0, 0);
    if (b.compass) { const f = u => easeOut((t - b.t0 - b.lead - u * b.speech) / 0.7), z = -0.135, o = V(-0.02, 0, z); arrow3(o, V(0.27, 0, z), ORANGE, '前 · 机头', f(0.2)); arrow3(o, V(-0.02, 0.22, z), TEAL, '左', f(0.4)); arrow3(o, V(-0.02, -0.22, z), BLUE, '右', f(0.55)); }
    if (!b.hero) head_(b, t); tags(b, t); panels(b, t);
    if (b.big) alpha(smooth((t - b.t0 - 0.8) / 0.4), () => { const [x, y] = project(V(AX.x, 0.19, 0.183)); g.strokeStyle = RED; g.lineWidth = 16; g.beginPath(); g.arc(x, y, 150, 0, 7); g.moveTo(x - 106, y - 106); g.lineTo(x + 106, y + 106); g.stroke(); rr(x + 190, y - 48, 300, 96, 16, RED); text(b.big, x + 340, y + 3, 50, '#fff', 700, 'center'); });
    if (b.hero) { const u = t - b.t0, a = smooth((u - 0.2) / 0.6) * (b.end ? 1 : leave(b, t)); alpha(a, () => { const e = b.end; text(e ? '装配完成' : '装配教程', 90, 250, 104, INK, 700); text('WonderDuck Twin-7 飞行背包', 96, 350, 46, ORANGE, 700); text(e ? '首次试飞必须系留' : '10 步 · 从零件到台架首检', 96, 412, 30, MUTE, 500); text('T7-PETG-v3-21700　工程打样版 2026.12.25', 96, 458, 24, MUTE, 500); }); }
  }
  if (b.hero || b.card) head_(b, t); subtitle(b, t); progress(t);
  const a = Math.min((t - c.t0) / 0.35, (c.t1 - t) / 0.35), cardEdge = b.card ? (b.t0 + b.dur - t) / 0.3 : data.tl.beats[i - 1]?.card ? (t - b.t0) / 0.3 : 1, f = clamp(Math.min(a, cardEdge));
  if (f < 1) { g.save(); g.globalAlpha = 1 - f; g.drawImage(photos.bg, 0, 0); g.restore(); if (b.card || cardEdge < 1) progress(t); }
}
const head_ = (b, t) => { if (!b.card) header(b, t); };
window.api = { init, frame, beatAt, pieces, sel, get gl() { return renderer; } };
