// 离线合成旁白（默认 Qwen3-TTS 音色克隆，可用 TTS_ENGINE=tingting 切回 macOS 婷婷），逐句出 wav，写 timeline.json 与整轨 narration.wav。
import { chapters } from './storyboard.mjs';
import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const dir = path.dirname(fileURLToPath(import.meta.url)), B = path.join(dir, '../build');
const ENGINE = process.env.TTS_ENGINE ?? 'qwen';
const A = path.join(B, ENGINE === 'qwen' ? 'voice_qwen' : 'voice');
mkdirSync(A, { recursive: true });
const VOICE = 'com.apple.voice.compact.zh-CN.Tingting', RATE = '0.57', SR = 48000;
const QWEN_TAG = process.env.QWEN_TAG ?? 'qwen3-tts-1.7b-base-v1';
const cn = '零一二三四五六七八九';
export const speakTingting = t => t
  .replace(/WonderDuck/g, 'Wonder Duck').replace(/Twin-7/g, 'Twin 7').replace(/BusLinker/g, 'Bus Linker').replace(/XRotor 40A/g, 'X Rotor 40 安')
  .replace(/USB-C/g, 'U S B C').replace(/USB 3\.0/g, 'U S B 3.0').replace(/RK3566/g, 'R K 三五六六').replace(/21700/g, '二一七零零').replace(/2809/g, '二八零九')
  .replace(/DIN 7991/g, 'D I N 七九九一').replace(/115200/g, '十一万五千二百').replace(/6S1P/g, '6 S 1 P').replace(/6S/g, '6 S').replace(/2S/g, '2 S').replace(/XT60/g, 'X T 60')
  .replace(/ST3×12/g, 'S T 3 乘 12').replace(/M(\d(?:\.\d)?)×(\d+)/g, 'M $1 乘 $2').replace(/UART(\d)/g, 'U ART $1').replace(/VBUS/g, 'V BUS').replace(/TTL/g, 'T T L').replace(/DJI/g, 'D J I')
  .replace(/(?<!\d)0(\d) 号/g, (_, d) => '零' + cn[d] + '号').replace(/(?<![\d.])2 (颗|只|根|块|片|段|条)/g, '两$1').replace(/正 ([123])/g, '正$1');
export const speakQwen = t => t
  .replace(/WonderDuck/g, 'Wonder Duck').replace(/Twin-7/g, 'Twin 7').replace(/BusLinker/g, 'Bus Linker').replace(/Micolink/g, 'Mico link').replace(/XRotor 40A/g, 'X Rotor 40 安')
  .replace(/USB-C/g, 'U S B C').replace(/USB 3\.0/g, 'U S B 3.0').replace(/RK3566/g, 'R K 三五六六').replace(/21700/g, '二一七零零').replace(/2809/g, '二八零九')
  .replace(/DIN 7991/g, 'D I N 七九九一').replace(/115200/g, '十一万五千二百').replace(/6S1P/g, '6 S 1 P').replace(/6S/g, '6 S').replace(/2S/g, '2 S').replace(/XT60/g, 'X T 60')
  .replace(/ST3×12/g, 'S T 3 乘 12').replace(/M(\d(?:\.\d)?)×(\d+)/g, 'M$1 乘 $2').replace(/UART(\d)/g, 'U A R T $1').replace(/VBUS/g, 'V bus').replace(/TTL/g, 'T T L').replace(/DJI/g, 'D J I').replace(/WAGO/g, '瓦戈')
  .replace(/(?<!\d)0(\d) 号/g, (_, d) => '零' + cn[d] + '号').replace(/(?<![\d.])2 (颗|只|根|块|片|段|条)/g, '两$1').replace(/正 ([123])/g, '正$1');
export const speak = ENGINE === 'qwen' ? speakQwen : speakTingting;
const items = [], jobs = [];
for (const c of chapters) for (const b of c.beats) {
  b.sent = b.text.match(/[^。！？]+[。！？]?/g).map(s => s.trim()).filter(Boolean).map(s => {
    const say = speak(s), key = ENGINE === 'qwen' ? (QWEN_TAG + say) : (VOICE + RATE + say);
    const id = createHash('sha1').update(key).digest('hex').slice(0, 16);
    if (!jobs.some(j => j.id === id)) jobs.push({ id, raw: s, say, text: say });
    return { s, id };
  });
  items.push([c, b]);
}
const wavPath = id => path.join(A, id + (ENGINE === 'qwen' ? '_48k.wav' : '.wav'));
const missing = jobs.filter(j => !existsSync(wavPath(j.id)));
if (ENGINE === 'qwen') {
  const jobsFile = path.join(A, 'jobs.json');
  writeFileSync(jobsFile, JSON.stringify(jobs.map(({ id, raw, say }) => ({ id, raw, say })), null, 2));
  if (process.env.EXPORT_JOBS_ONLY === '1') { console.log('exported', jobs.length, 'jobs to', jobsFile); process.exit(0); }
  const rawMissing = jobs.filter(j => !existsSync(path.join(A, j.id + '.wav')));
  if (rawMissing.length && process.env.SKIP_SYNTH !== '1') {
    // 默认取 QWEN_KIT 目录（~/video-kit）里的文件，各项可用环境变量单独指定
    const kit = process.env.QWEN_KIT ?? path.join(homedir(), 'video-kit'), lost = [];
    const pick = (env, rel, need = true) => {
      if (process.env[env]) return process.env[env];
      const f = path.join(kit, rel);
      if (need && !existsSync(f)) lost.push(`${env}（默认 ${f}）`);
      return f;
    };
    const py = pick('QWEN_PYTHON', 'python/bin/python'), model = pick('QWEN_MODEL', 'models/tts');
    const refAudio = pick('QWEN_REF_AUDIO', 'voice/voice_ref.wav'), refText = pick('QWEN_REF_TEXT', 'voice/voice_ref.txt');
    const sv = pick('QWEN_SENSEVOICE', 'models/sensevoice', false);
    if (lost.length) throw Error('Qwen3-TTS 缺少：' + lost.join('、') + '。用 QWEN_KIT 或对应环境变量指定，或设 TTS_ENGINE=tingting 改用 macOS 婷婷');
    if (!existsSync(path.join(sv, 'model.int8.onnx'))) console.warn('没有 SenseVoice 模型，跳过配音质检：' + sv);
    execFileSync(py, [path.join(dir, 'synth_qwen.py'), '--jobs', jobsFile, '--out-dir', A, '--ref-audio', refAudio, '--ref-text', refText, '--model', model, '--sensevoice', sv], { stdio: 'inherit' });
  }
  for (const j of jobs) {
    const srcWav = path.join(A, j.id + '.wav'), dstWav = wavPath(j.id);
    if (!existsSync(srcWav)) throw Error('missing qwen wav: ' + srcWav);
    if (!existsSync(dstWav) || process.env.REBUILD_48K === '1') {
      execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', srcWav, '-af',
        'silenceremove=start_periods=1:start_silence=0.02:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB,areverse',
        '-ar', String(SR), '-ac', '1', '-c:a', 'pcm_s16le', dstWav]);
    }
  }
} else if (missing.length) {
  const bin = path.join(B, 'tts');
  if (!existsSync(bin)) execFileSync('swiftc', ['-O', path.join(dir, 'tts.swift'), '-o', bin], { stdio: 'inherit' });
  const N = 6, tmp = path.join(A, 'tmp'); mkdirSync(tmp, { recursive: true });
  await Promise.all(Array.from({ length: N }, (_, k) => new Promise((ok, no) => {
    const part = missing.filter((_, i) => i % N === k); if (!part.length) return ok();
    const f = path.join(tmp, k + '.json'); writeFileSync(f, JSON.stringify(part));
    spawn(bin, [VOICE, RATE, f, tmp], { stdio: 'ignore' }).on('exit', c => c ? no(Error('tts ' + c)) : ok());
  })));
  for (const j of missing) execFileSync('ffmpeg', ['-v', 'error', '-y', '-i', path.join(tmp, j.id + '.wav'), '-af',
    'silenceremove=start_periods=1:start_silence=0.02:start_threshold=-48dB,areverse,silenceremove=start_periods=1:start_silence=0.05:start_threshold=-48dB,areverse', '-ar', String(SR), '-ac', '1', '-c:a', 'pcm_s16le', wavPath(j.id)]);
}
const pcm = id => { const b = readFileSync(wavPath(id)); let o = 12; while (b.toString('latin1', o, o + 4) !== 'data') o += 8 + b.readUInt32LE(o + 4); return b.subarray(o + 8, o + 8 + b.readUInt32LE(o + 4)); };
// 字幕分段：句内按标点切，长度 ≤ 26，时间按字数分配
const chunk = s => { const p = s.match(/[^，、；：]+[，、；：]?/g) ?? [s]; const out = []; for (const x of p) { if (out.length && (out.at(-1) + x).length <= 25) out[out.length - 1] += x; else out.push(x); } return out; };
const weight = s => speak(s).replace(/[A-Za-z]+/g, m => 'x'.repeat(Math.ceil(m.length / 2))).replace(/\s/g, '').length;
let t = 0; const tl = [], sound = [];
for (const [c, b] of items) {
  const lead = b.card ? 0.7 : 0.45; let u = lead; const subs = [];
  for (const { s, id } of b.sent) {
    const d = pcm(id), len = d.length / 2 / SR; sound.push([t + u, d]);
    const cs = chunk(s), w = cs.map(weight), W = w.reduce((a, x) => a + x, 0); let v = u;
    cs.forEach((x, i) => { const l = len * w[i] / W; subs.push([+v.toFixed(3), +(v + l).toFixed(3), x.replace(/[，、；：。]$/, '')]); v += l; });
    u += len + 0.3;
  }
  const speech = u - 0.3 - lead; let end = u - 0.3 + 0.75;
  for (const a of b.act ?? []) if (a.dur && a.at <= 1) end = Math.max(end, lead + a.at * speech + a.dur + 6 * (a.st ?? 0) + 0.4);
  if (b.card) end = Math.max(end, 5.5); if (b.end) end += 2.5;
  end = Math.round(end * 30) / 30; const { sent, ...rest } = b;
  tl.push({ ...rest, chapter: c.id, t0: +t.toFixed(4), dur: +end.toFixed(4), lead, speech: +speech.toFixed(3), subs }); t = Math.round((t + end) * 30) / 30;
}
const buf = Buffer.alloc(Math.ceil(t * SR) * 2); for (const [at, d] of sound) d.copy(buf, Math.round(at * SR) * 2);
const h = Buffer.alloc(44); h.write('RIFF', 0); h.writeUInt32LE(36 + buf.length, 4); h.write('WAVEfmt ', 8); h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20); h.writeUInt16LE(1, 22); h.writeUInt32LE(SR, 24); h.writeUInt32LE(SR * 2, 28); h.writeUInt16LE(2, 32); h.writeUInt16LE(16, 34); h.write('data', 36); h.writeUInt32LE(buf.length, 40);
writeFileSync(path.join(B, 'narration.wav'), Buffer.concat([h, buf]));
writeFileSync(path.join(B, 'timeline.json'), JSON.stringify({ total: t, chapters: chapters.map(({ beats, ...c }) => c), beats: tl }));
const ts = x => { const ms = Math.round(x * 1000); const p = (n, k = 2) => String(n).padStart(k, '0'); return `${p(Math.floor(ms / 3600000))}:${p(Math.floor(ms / 60000) % 60)}:${p(Math.floor(ms / 1000) % 60)},${p(ms % 1000, 3)}`; };
let k = 1; writeFileSync(path.join(B, 'subs.srt'), tl.flatMap(b => b.subs.map(([a, z, s]) => `${k++}\n${ts(b.t0 + a)} --> ${ts(b.t0 + z)}\n${s}\n`)).join('\n'));
for (const c of chapters) { const bs = tl.filter(b => b.chapter === c.id); console.log(c.id, c.title, bs[0].t0.toFixed(1), bs.reduce((a, b) => a + b.dur, 0).toFixed(1)); }
console.log('total', t.toFixed(1), 's', (t / 60).toFixed(2), 'min; synthesized', jobs.length, 'longest sub', Math.max(...tl.flatMap(b => b.subs.map(s => s[2].length))));
