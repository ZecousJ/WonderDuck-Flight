// Render the six 1600×1000 Twin-7 PETG v3 21700 wiring sheets from local reference photos.
// Run from any directory: node design/render_wiring_diagrams.mjs
import { createServer } from 'node:http';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';

const output = fileURLToPath(new URL('../tutorial/images/', import.meta.url));
const photos = new Map();
for (const name of [
  '221-413.jpg',
  'buslinker.webp',
  'hx-08lcm.jpg',
  'micoair-ports.png',
  'mtf-orientation.webp',
  'rk3566.png',
  'rp2.jpg',
  'ubec.jpg',
  'xt60-split.jpg',
  'xt60h.jpg',
]) {
  const source = await readFile(path.join(output, 'wiring', name));
  const format = name.endsWith('.jpg') ? 'jpeg' : path.extname(name).slice(1);
  photos.set(name, `data:image/${format};base64,${source.toString('base64')}`);
}

const ink = '#172e3c',
  muted = '#4e6574',
  line = '#ced9e0',
  red = '#b72828',
  black = '#253241';
const teal = '#006c66',
  blue = '#195e9f',
  amber = '#9a5109',
  purple = '#67429b';
const paper = '#ffffff',
  light = '#f4f7fa',
  mint = '#edf9f6',
  ice = '#eef6fd',
  sand = '#fff6e8',
  rose = '#fff2ef';
const esc = str => String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

function rect(x, y, w, h, fill = paper, edge = 'none', r = 10, width = 1.5) {
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${edge}" stroke-width="${width}"/>`;
}
function text(x, y, value, size = 18, color = ink, weight = 500, anchor = 'start') {
  return `<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${color}" text-anchor="${anchor}">${esc(value)}</text>`;
}
const mid = (x, y, value, size, color, weight) => text(x, y, value, size, color, weight, 'middle');
function pathLine(d, color = muted, width = 3, dash = '') {
  const ds = dash ? ` stroke-dasharray="${dash}"` : '';
  return `<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"${ds}/>`;
}
function marker(x, y, d, color = teal) {
  return (
    pathLine(`M${x} ${y} ${d}`, paper, 6) +
    pathLine(`M${x} ${y} ${d}`, color, 2.5) +
    `<circle cx="${x}" cy="${y}" r="5.5" fill="${color}" stroke="white" stroke-width="2"/>`
  );
}
function photo(name, x, y, w, h) {
  return `<image x="${x}" y="${y}" width="${w}" height="${h}" href="${photos.get(name)}" preserveAspectRatio="xMidYMid meet"/>`;
}
function detail(name, x, y, w, h, viewBox, sw, sh) {
  return `<svg x="${x}" y="${y}" width="${w}" height="${h}" viewBox="${viewBox}" overflow="hidden">${photo(name, 0, 0, sw, sh)}</svg>`;
}
function box(x, y, w, h, title, rows, color = teal, fill = mint) {
  return (
    rect(x, y, w, h, fill, color) +
    mid(x + w / 2, y + 30, title, 18.5, color, 700) +
    rows.map((s, i) => mid(x + w / 2, y + 57 + i * 24, s, 16, ink)).join('')
  );
}
function note(y, title, lines, color = blue, fill = ice) {
  return (
    rect(22, y, 712, 58 + lines.length * 25, fill) +
    rect(22, y, 5, 58 + lines.length * 25, color, 'none', 2) +
    text(44, y + 29, title, 18.5, color, 700) +
    lines.map((s, i) => text(44, y + 57 + i * 25, s, 16.5)).join('')
  );
}
function lanes(x, y, w, title, items, color = teal, dy = 42) {
  return (
    rect(x, y, w, 44 + items.length * dy, light, line) +
    rect(x, y, w, 44, color, 'none', 8) +
    text(x + 16, y + 29, title, 18, paper, 700) +
    items
      .map(([a, b, c], i) => {
        const cy = y + 44 + dy * i;
        return (
          (i ? pathLine(`M${x} ${cy} h${w}`, line, 1) : '') +
          text(x + 16, cy + dy / 2 + 6, a, 16.5, c || color, 700) +
          text(x + w - 16, cy + dy / 2 + 6, b, 16.5, ink, 500, 'end')
        );
      })
      .join('')
  );
}
function paired(x1, x2, y) {
  return pathLine(`M${x1} ${y - 8} H${x2}`, red, 4) + pathLine(`M${x1} ${y + 8} H${x2}`, black, 4);
}

function sheet(step, slug, title, subtitle, left, right, footer) {
  const panel = ([name, svg], side) => `
    <article><h2><span>${side}</span>${esc(name)}</h2>
      <svg viewBox="0 0 756 645" xmlns="http://www.w3.org/2000/svg" width="756" height="645">
        ${rect(4, 4, 748, 637, paper, line, 12)}
        ${svg}
      </svg>
    </article>`;
  return {
    file: `step${step}w_wiring_${slug}.png`,
    html: `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>
      *{box-sizing:border-box}
      body{margin:0;width:1600px;height:1000px;background:#f3f6f8;color:${ink};font:19px 'PingFang SC','Hiragino Sans GB','Helvetica Neue',sans-serif}
      header{margin:26px 40px 0;border-top:4px solid ${ink};padding-top:14px;position:relative}
      small,footer{font-size:16px;color:${muted}}
      h1{margin:6px 0 4px;font-size:34px;line-height:1.35;letter-spacing:.4px}
      .sub{margin:0;font-size:18px;color:#334e5e}
      aside{position:absolute;right:0;top:30px;padding:10px 18px;border-radius:8px;font-size:17px;font-weight:700;background:${rose};color:${red};border:1px solid #ebc2ba}
      main{display:flex;margin:18px 36px 0;gap:16px}
      article{width:756px;border-top:2px solid #bdcdd6;padding-top:9px}
      h2{margin:0 0 8px 6px;font-size:21px;color:#1e3a4c;line-height:30px}
      h2 span{font:700 18px/28px Helvetica,sans-serif;background:${teal};color:white;padding:3px 8px;margin-right:12px;border-radius:5px}
      #note{margin:12px 40px 0;padding:11px 16px;background:#e1f2ee;border-left:5px solid ${teal};border-radius:5px;font-size:18px;color:#153d42;font-weight:600}
      footer{position:absolute;left:40px;right:40px;bottom:19px;border-top:1px solid #b6c3ca;padding-top:11px;display:flex;justify-content:space-between}
    </style>
    <header>
      <small>WONDERDUCK　/　T7 v3 21700 · 双 7 寸外转子背包　·　装配与接线</small>
      <h1>步骤 ${step}　${esc(title)}</h1>
      <p class="sub">${esc(subtitle)}</p>
      <aside>${step === '09' ? '首次通电前 · 隔离双电调 XT60 并拆桨' : '断电装配 · 拔掉 6S、原机 2S 与 USB'}</aside>
    </header>
    <main>${panel(left, 'A')}${panel(right, 'B')}</main>
    <p id="note">${esc(footer)}</p>
    <footer><span>按实物丝印与端到端通断核线。图中红、黑表示正极与地，线束外观颜色可能不同。</span><span>WonderDuck T7 v3 21700　/　${step}W</span></footer></html>`,
  };
}

function phaseSet(y, side, sideTag, rotation) {
  return (
    box(24, y, 210, 152, `${side} 40A OPTO（${sideTag}）`, ['3.5 mm 香蕉母头 ×3', '无 BEC · 仅信号与地'], blue, ice) +
    box(522, y, 210, 152, `${side} XING2 2809（${sideTag}）`, [`1250KV · ${rotation}`, 'GF 7040 三叶桨']) +
    [0, 1, 2]
      .map(i => {
        const cy = y + 34 + 44 * i;
        const lbl = ['相 A · 83 mm 弧', '相 B · 88 mm 弧', '相 C · 93 mm 弧'][i];
        const col = ['#d97706', '#0d9488', '#7c3aed'][i];
        return (
          pathLine(`M234 ${cy} H522`, col, 4.5) +
          rect(294, cy - 15, 168, 30, paper, col, 6, 1.5) +
          mid(378, cy + 5, lbl, 14.5, col, 700)
        );
      })
      .join('') +
    mid(129, y + 128, 'U / V / W', 17, blue, 700) +
    mid(627, y + 128, '水平内出线', 16.5, teal, 700)
  );
}

const SHEETS = [
  sheet(
    '02',
    'of_ubec_wago',
    '下视光流无胶滑槽、+Y 侧 UBEC 与 −Y 四格 WAGO',
    '全机免胶装配：MTF-02P 滑槽加黑扎带后挡；UBEC 绑在 03 的 +Y 侧托；四只 WAGO 装入 −Y 专用四格卡座。',
    [
      'MTF-02P　·　03 底面 22.10 mm 无胶滑槽',
      `
      ${detail('mtf-orientation.webp', 30, 82, 344, 204, '665 432 320 218', 1083, 832)}
      ${mid(202, 48, '↑   机头  +X（机腹仰视）', 20, teal, 700)}
      ${marker(292, 182, 'H384 V88 H410', blue)}
      ${text(420, 92, 'SH1.0-4P 口朝机身左侧 +Y', 18.5, blue, 700)}
      ${text(420, 124, '从 −X 沿 22.10 mm 滑槽推至前挡', 16.5)}
      ${text(420, 156, '1 根 2.5 mm 黑扎带围合后缘防脱', 16.5, teal, 700)}
      ${text(420, 188, '全机不用胶水，光窗完全留空', 16.5)}
      ${text(420, 220, 'MicoAssistant 设为 Micolink', 16.5)}
      ${lanes(
        28,
        304,
        700,
        '步骤 04/09 接飞控正面 UART2 4P（严禁插背面 9 V DJI 口）',
        [
          ['模块 5 V / GND', '飞控正面 UART2 5 V / GND，同名相接'],
          ['模块 TX', '飞控 RX2（交叉连接）'],
          ['模块 RX', '飞控 TX2（交叉连接）'],
        ],
        blue,
        42,
      )}
      ${note(492, '上电后在动力隔离状态验轴（镜头距地 ≥ 80 mm）', [
        '保持机身水平先向前（+X）平移，再向左（+Y）平移，确认光流主轴极性正确。',
        '向下 42° 视场已核验零遮挡；原厂 SH1.0-4P 线绕过防撞架外侧上引至控制仓。',
      ])}
    `,
    ],
    [
      '+Y 侧 UBEC 5A（7.4 V）与 −Y 侧四格 WAGO 221-413',
      `
      ${photo('ubec.jpg', 26, 20, 270, 178)}
      ${marker(102, 60, 'H298 V46 H322', teal)}
      ${text(330, 52, '好盈 UBEC 5A（+Y 侧托双扎带）', 18.5, teal, 700)}
      ${text(330, 82, '17 mm 边沿 Z，扎带位 X = −108 / −82 mm', 15.5)}
      ${text(330, 110, '跳帽短接靠电容两针 = 7.4 V 输出', 16, amber, 700)}
      ${text(330, 138, '带磁环输出先单独实测 +7.4 V 再进蓝 2P', 15.5)}
      ${text(330, 166, '输入 IN+ / IN− 经顶盖上方横跨至 −Y WAGO', 15.5)}
      ${pathLine('M26 212 H730', line, 1.5)}
      ${photo('221-413.jpg', 26, 224, 154, 108)}
      ${text(194, 250, '−Y 四格卡座 · 从外看：上排 + / C，下排 B / A', 18, ink, 700)}
      ${text(194, 280, 'wago_retainer 压条锁 2×M3×12，12 根扳手免拆直翻', 15.5, teal, 700)}
      ${text(194, 308, '两根 22 AWG 跳线：A3→B1（外绕）、B3→C1（中隙转上排）', 15.5)}
      ${[
        ['正 +', '一分三支路3 +', '飞控 VBAT', 'UBEC IN+'],
        ['负 A', '一分三支路3 −', 'UBEC IN−', '跳线 → B1'],
        ['负 B', '跳线 ← A3', '飞控 GND', '跳线 → C1'],
        ['负 C', '跳线 ← B3', '左 40A JR 地', '右 40A JR 地'],
      ]
        .map(([tag, ...ports], i) => {
          const y = 342 + 49 * i;
          return (
            rect(26, y, 704, 42, i === 0 ? rose : light, line, 6, 1) +
            rect(26, y, 100, 42, i === 0 ? red : black, 'none', 6) +
            mid(76, y + 27, tag, 17, paper, 700) +
            ports.map((port, n) => mid([230, 434, 632][n], y + 27, port, 15.5, port.includes('跳线') ? blue : ink, 600)).join('')
          );
        })
        .join('')}
      ${note(
        546,
        '剥线 11 mm · 每孔一芯 ≥ 0.14 mm²（细线先接续 22–24 AWG，勿夹杜邦针）',
        ['电调粗动力线走 XT60 一分三主分电，严禁接入这四只低流 WAGO 端子。'],
        red,
        rose,
      )}
    `,
    ],
    '步骤 02 完成空仓底层预处理：MTF-02P 无胶固定、UBEC 实测 7.4 V 后断电待接、四只 WAGO 按 + / C / B / A 就位锁压条。',
  ),

  sheet(
    '03',
    'esc_power',
    '好盈 XRotor 40A 6S OPTO 与 XT60 一分三主分电',
    '实购双路好盈 XRotor 40A 6S 多轴无 BEC 单电调（56×25.2×12.4 mm，40 g）配 XT60 一分三 12 AWG 主分电，全机零 QS8-S。',
    [
      'XRotor 40A 6S OPTO ×2　·　无 BEC 免退针',
      `
      ${box(28, 36, 224, 240, 'XRotor 40A 6S OPTO', ['56 × 25.2 × 12.4 mm · 40 g', '6S 40A 持续 / 60A 瞬时', '400 Hz PWM 油门刷新', '长线版 · 3.5 mm 母头', 'OPTO 光耦无 BEC'], blue, ice)}
      ${[
        ['白线 PWM', '左接飞控 PWM1，右接 PWM2', teal],
        ['黑线 GND', '左、右分别接 WAGO 负 C2、C3', black],
        ['无 5V 红线', 'OPTO 原厂无 BEC，无需退针绝缘', blue],
        ['机臂固定', '56 mm 跨双绑带，侧垫 1 mm 硅胶', amber],
      ]
        .map(([a, b, c], i) => {
          const y = 66 + i * 60;
          return (
            pathLine(`M252 ${y} h98`, c, 4) +
            rect(342, y - 22, 386, 44, light, line, 7) +
            text(354, y + 6, a, 15.5, c, 700) +
            text(448, y + 6, b, 15.5)
          );
        })
        .join('')}
      ${note(306, '为什么换装 XRotor 40A 后余量依然充足？', [
        '双 2809 + GF 7040 实机约 2.445 kg，悬停单路电流仅 ~15.8 A，台架满油门单路 ~30.4 A。',
        'XRotor 40A 持续 40 A / 瞬时 60 A，且较旧 80A 减重约 78 g，并自带 400 Hz 多轴响应。',
      ])}
      ${note(
        460,
        '油门行程（1000–2000 µs）独立校准提醒',
        [
          '装机前在拆桨独立台架确认双电调油门行程一致（飞控开机仅发 1000 µs 怠速脉宽）。',
          'CAD 槽宽 36.1 mm 为原 80A 示意包络，实装 25.2 mm 宽电调时侧向垫 1 mm 软硅胶防晃。',
        ],
        amber,
        sand,
      )}
    `,
    ],
    [
      'XT60 一分三并联线（12 AWG）　·　台架隔离双电调',
      `
      ${photo('xt60-split.jpg', 34, 24, 232, 166)}
      ${photo('xt60h.jpg', 504, 24, 214, 150)}
      ${box(274, 30, 222, 92, '6S1P 21700 主插', ['XT60 母头（22.2 V）', 'EVE 50PL 5000mAh 25C'], red, rose)}
      ${pathLine('M378 122 V176', red, 5)}${pathLine('M392 122 V176', black, 5)}
      ${box(88, 176, 580, 74, 'XT60 一分三并联主分电线（12 AWG）', ['两路 XT60 直插左右 XRotor 40A，第三路压接冷压端子进 WAGO 低流分电'], amber, sand)}
      ${[138, 378, 618]
        .map(
          (x, i) =>
            pathLine(`M${x - 6} 250 V326`, red, 5) +
            pathLine(`M${x + 6} 250 V326`, black, 5) +
            rect(x - 42, 268, 84, 30, sand, amber, 6) +
            mid(x, 289, '支路 ' + [1, 3, 2][i], 15.5, amber, 700),
        )
        .join('')}
      ${box(28, 326, 216, 114, '左 XRotor 40A', ['XT60 动力输入', '台架联调：断开绝缘'], blue, ice)}
      ${box(264, 326, 228, 114, '低流支路（常通）', ['压接端子 → WAGO + / A', '供飞控 VBAT + UBEC'])}
      ${box(512, 326, 216, 114, '右 XRotor 40A', ['XT60 动力输入', '台架联调：断开绝缘'], blue, ice)}
      ${note(
        476,
        '布线与载流安全守则',
        [
          '两路电调 XT60 绕过压盖螺钉，从 +Y 侧进分线器，接头与余线留在侧框内不挡后抽换电。',
          '台架联调仅接支路 3（断开双电调 XT60 并拆桨）；实飞总流 ~31.5 A 悬停 / 60.7 A 满油门。',
        ],
        red,
        rose,
      )}
    `,
    ],
    '双 XRotor 40A 为 OPTO 无 BEC，省去退红针步骤；台架联调全程断开两路电调 XT60，仅经第三路向 WAGO 低流分电供电。',
  ),

  sheet(
    '04',
    'fc_bay',
    '控制仓开盖低压接线（飞控 8P · 串口 · 背面 USB-C）',
    '面向机头俯视正面，飞控白箭头指向机身右侧（−Y），背面 USB-C 朝向机尾（−X）。按板端丝印逐芯测通断。',
    [
      'MicoAir405v2　·　右下 8P 针序与串口定位',
      `
      <g transform="rotate(90 242 268)">${detail('micoair-ports.png', 72, 98, 340, 340, '317 371 456 456', 1078, 1676)}</g>
      ${rect(370, 265, 53, 116, 'none', amber, 6, 4)}
      ${marker(173, 112, 'V64 H120', blue)}
      ${mid(115, 50, 'UART2 · MTF-02P', 17, blue, 700)}
      ${marker(242, 112, 'V64 H310', teal)}
      ${mid(312, 50, 'UART4 · BusLinker', 17, teal, 700)}
      ${marker(89, 278, 'H55 V225', muted)}
      ${mid(50, 213, 'I²C 留空', 15, muted, 700)}
      ${marker(172, 419, 'V464 H102', blue)}
      ${mid(140, 488, 'UART1 · 预留 RP2', 17, blue, 700)}
      ${text(258, 488, '背面 USB-C 朝 −X ↓', 15.5, purple, 700)}
      ${pathLine('M424 269 L447 88 M424 378 L447 483', amber, 1.5)}
      ${lanes(
        449,
        36,
        280,
        '8P · 下端起，向上读 ↑',
        [
          ['Curr', '留空绝缘', muted],
          ['RX5', '留空绝缘', muted],
          ['PWM4', '留空绝缘', muted],
          ['PWM3', '留空绝缘', muted],
          ['PWM2', '右 40A 白线 S2', blue],
          ['PWM1', '左 40A 白线 S1', blue],
          ['VBAT', 'WAGO 正 +2', red],
          ['GND', 'WAGO 负 B2', black],
        ],
        amber,
        51,
      )}
      ${note(
        508,
        'SH1.0-8P 转杜邦母 · 20 cm（07 后窗已对 USB-C 扇形让位 1.81 mm）',
        [
          'VBAT 与 GND 是最下相邻两针：SH 细线先可靠接续至 22–24 AWG 再入 WAGO +2 / B2。',
          '两路电调 JR 地线进 WAGO 负 C2 / C3；先不装 08 顶盖，也不插背面 USB-C 弯头。',
        ],
        red,
        rose,
      )}
    `,
    ],
    [
      'UART4 接 BusLinker V3.0　·　UART1 预留 ELRS RP2',
      `
      ${photo('buslinker.webp', 26, 36, 310, 236)}
      ${lanes(
        350,
        26,
        380,
        'BusLinker V3.0（+Y 侧板位）',
        [
          ['③ 1.25T', '接舵机一分二（左 21 / 右 22）'],
          ['④ 跳线帽', '插上方两针（TTL 模式）'],
          ['⑤ RX / TX', '接飞控 TX4 / RX4（交叉）'],
          ['⑤ GND', '接飞控 GND（5 V 退针绝缘！）'],
          ['⑦ 蓝 2P', '接 UBEC 实测 7.4 V（严禁 6S）'],
        ],
        teal,
        43,
      )}
      ${pathLine('M30 308 H726', line, 1.5)}
      ${photo('rp2.jpg', 34, 316, 236, 236)}
      ${marker(182, 370, 'H286', blue)}
      ${marker(200, 396, 'H286', teal)}
      ${marker(220, 422, 'H286', red)}
      ${marker(238, 448, 'H286', black)}
      ${text(304, 344, '预留 ELRS RP2（飞行联锁）', 19.5, blue, 700)}
      ${text(304, 376, '接收机 RX　←　飞控 TX1', 16.5, blue, 700)}
      ${text(304, 402, '接收机 TX　→　飞控 RX1', 16.5, teal, 700)}
      ${text(304, 428, '接收机 5V　←　飞控 5 V', 16.5, red, 700)}
      ${text(304, 454, '接收机 −　  ↔　飞控 GND', 16.5, black, 700)}
      ${text(304, 490, '协议：CRSF 420 kbps · CH5 独立授权开关', 16)}
      ${note(
        536,
        '飞行前必须配置独立遥控联锁',
        ['CH5 < 1100 或 CRSF 帧中断 > 500 ms 时，F405 自动锁死并输出 1000 µs 停桨。'],
        amber,
        sand,
      )}
    `,
    ],
    '步骤 04 保持 08 顶盖敞开，暂不插背面 USB-C；待步骤 08 上机锁颈前耳后，再在步骤 09 合盖并插入 90° USB-C 圆线弯头。',
  ),

  sheet(
    '06',
    'tilt_bus',
    '内缩倾转舵机总线（左 21 / 右 22）与 09 护罩出线',
    '两只 HX-08LCM 内缩于左右机臂内侧，共用 BusLinker 一条 7.4 V 总线。装机前逐只单独设 ID 并回中。',
    [
      '1.25T 一分二总线　·　左 21（+Y），右 22（−Y）',
      `
      ${box(198, 28, 360, 78, '幻尔 BusLinker V3.0（控制仓 +Y 侧）', ['③ 1.25T 独立倾转舵机总线口'], blue, ice)}
      ${pathLine('M378 106 V158', teal, 5)}
      ${box(198, 158, 360, 78, 'MX1.25-3P 一公二母分线', ['10 cm 分接线 · 走 02 短梁后沿'])}
      ${pathLine('M198 197 H186 V344 M558 197 H570 V344', teal, 5)}
      ${[186, 570]
        .map(
          (x, i) =>
            rect(x - 144, 266, 288, 44, light, line) +
            mid(x, 294, '300 mm 同向 3P 延长线', 16.5, ink, 600) +
            box(
              x - 150,
              344,
              300,
              96,
              (i ? '右' : '左') + ' HX-08LCM（ID ' + (i ? 22 : 21) + '）',
              ['机身 ' + (i ? '−Y 侧（装 04b_L / 09_L）' : '+Y 侧（装 04b_R / 09_R）'), '断电单只设 ID 后回中'],
              teal,
              mint,
            ),
        )
        .join('')}
      ${note(
        476,
        '独立总线防混接提示',
        [
          '两条支路均走 GND / 7.4 V / DATA，与原机腿颈 15 路舵机总线（/dev/ttyS3）完全独立。',
          '7.4 V 仅来自 UBEC 经 BusLinker 蓝 2P 输出；严禁将 6S 电池直通舵机口。',
        ],
        amber,
        sand,
      )}
    `,
    ],
    [
      '先插 3P 线并卸副舵盘，再锁 09 护罩',
      `
      ${photo('hx-08lcm.jpg', 46, 16, 360, 360)}
      ${marker(136, 214, 'H362 V96 H408', teal)}
      ${text(422, 102, 'HX-08LCM 3P 总线座', 18.5, teal, 700)}
      ${text(422, 136, '1. 卸下背面黑色 Ø13 副舵盘', 16.5, red, 700)}
      ${text(422, 168, '2. 3P 插头沿键位压到底', 16.5)}
      ${text(422, 200, '3. 整束线从 09 后槽引出', 16.5)}
      ${text(422, 232, '4. 贴紧外法兰锁 4×M2×5', 16.5, blue, 700)}
      ${text(422, 272, '内缩中置零件镜像提醒：', 17, amber, 700)}
      ${text(422, 302, '• 机身左侧 (+Y) 装 _R 后缀件', 15.5)}
      ${text(422, 330, '• 机身右侧 (−Y) 装 _L 后缀件', 15.5)}
      ${note(404, '断电全行程手感检查', [
        '手动倾转 05 电机座 ±90°，确认 D 轴、内轴承、钢法兰与 09 护罩无卡滞、无夹线。',
      ])}
      ${note(
        514,
        '上电台架验向',
        ['先在动力隔离状态确认左 21 / 右 22 在线、回中平齐，且前倾/后倾同步同向。'],
        amber,
        sand,
      )}
    `,
    ],
    '左右 3P 延长线分别贴标 21 / 22，经 09 护罩后槽沿 02 短梁后沿回到控制仓，确认全倾转过程无拉扯。',
  ),

  sheet(
    '07',
    'motor_phase',
    'XING2 2809 水平内出线与 ±90° 倾转避桨走线',
    '电机水平内出线经 05_shoe 柱侧双扎带梳槽下引，以 83 / 88 / 93 mm 自由弧段接 XRotor 40A，全倾转零碰桨。',
    [
      '三相 3.5 mm 香蕉头直插 · 断电核对转向',
      `
      ${mid(378, 40, '电调端（3.5 mm 母）　　　自由弧段 ×3　　　电机端（水平内出线）', 16.5, muted, 600)}
      ${phaseSet(64, '左', '+Y', 'CCW 桨')}
      ${phaseSet(248, '右', '−Y', 'CW 桨')}
      ${note(
        428,
        '8× DIN 912 M3×10 直装电机前必查线圈净距',
        [
          '05 沉孔承压 4.30 mm + 护弧盘 2.50 mm = 6.80 mm，M3×10 名义伸入电机底座 3.20 mm。',
          '拧紧前肉眼透过底座孔确认螺钉尾部不顶电机漆包线圈；无需低头钉或垫片。',
        ],
        red,
        rose,
      )}
      ${note(556, '调相只允许在断电停稳后操作', ['若单侧旋向相反，先断电停稳再对调任意两根相线，并套好热缩绝缘套。'], amber, sand)}
    `,
    ],
    [
      '05_shoe 贴柱双扎带与 ±90° 自由弧段净空',
      `
      ${rect(32, 30, 692, 290, light, line, 10)}
      <!-- Stylized side-view clearance schematic of 05_shoe + prop disc + R9 pillar + 83/88/93mm arcs -->
      ${rect(86, 62, 330, 14, '#334155', '#0f172a', 4)}
      ${mid(251, 52, 'GF 7040 桨盘（Ø177.8 mm · 护弧尖隙 6.6 mm）', 15, ink, 700)}
      ${rect(210, 82, 82, 42, '#475569', ink, 6)}
      ${mid(251, 109, '2809 电机', 14.5, paper, 700)}
      ${rect(206, 124, 90, 12, '#d4933a', amber, 3)}
      ${text(324, 134, 'Guard 护弧盘 2.5 mm', 14, amber, 700)}
      ${rect(222, 136, 58, 126, '#328a91', teal, 6)}
      ${mid(251, 206, '05 立柱', 15, paper, 700)}
      <!-- Two black zip ties -->
      ${rect(216, 168, 70, 9, black, 'none', 2)}
      ${rect(216, 218, 70, 9, black, 'none', 2)}
      ${marker(286, 172, 'H452 V154 H486', teal)}
      ${text(496, 159, '2× 2.5 mm 黑扎带', 16, teal, 700)}
      ${text(496, 182, '锁头朝 +X（前侧）', 14.5, muted)}
      <!-- Three colored phase arcs from motor exit down pillar and curving to ESC -->
      ${pathLine('M292 114 Q316 122 308 164 V240 Q314 294 422 276 T564 252', '#d97706', 4)}
      ${pathLine('M292 119 Q322 128 314 168 V244 Q322 302 430 284 T564 264', '#0d9488', 4)}
      ${pathLine('M292 124 Q328 134 320 172 V248 Q330 310 438 292 T564 276', '#7c3aed', 4)}
      ${box(562, 224, 146, 76, 'XRotor 40A', ['04 臂下绑带固定'], blue, ice)}
      ${text(370, 228, '自由弧段 83 / 88 / 93 mm', 15.5, purple, 700)}
      ${text(370, 250, '最小弯径 10.35 mm', 14.5, muted)}
      ${lanes(
        28,
        336,
        700,
        '181 姿态（−90° 至 +90°）实测安全净空',
        [
          ['自由段至桨面最小净距', '40.66 mm（零碰桨）', teal],
          ['贴柱段至桨面最小净距', '15.38 mm（经 R9 梳槽下引）', blue],
          ['相邻相线线皮最小间距', '1.31 mm（三线顺排无互绞）', purple],
          ['护弧 Guard 至桨尖间隙', '6.60 mm（三肋短弧护桨）', amber],
        ],
        teal,
        40,
      )}
      ${note(556, '联调阶段先不装桨！', ['完成光流、飞控、倾转与油门方向全部台架验收后，最后再锁上 GF 7040 与 M5 防松桨螺母。'], red, rose)}
    `,
    ],
    '三相线紧贴 05 立柱内侧梳槽以两根 2.5 mm 黑扎带绑紧（锁头朝 +X），手动摆满 ±90° 确认自由弧段顺滑不入桨盘。',
  ),

  sheet(
    '09',
    'cross_head_bench',
    '跨框双弯头 USB-C 圆线（VBUS 隔离）与上电首检',
    'RK3566 USB 3.0 Host Type-C 经 196 mm 双 90° 超软圆线（Ø3.0，断开 5 V VBUS）直连飞控背面 USB-C，原机 2S 与背包 6S 电源严格隔离。',
    [
      '跨框 USB-C 通信　·　D+ / D− / GND / CC',
      `
      ${photo('rk3566.png', 28, 22, 344, 182)}
      ${marker(149, 64, 'V34 H396', blue)}
      ${text(406, 40, 'RK3566 USB 3.0 Host Type-C', 18, blue, 700)}
      ${text(406, 68, '（非角落 5 V 供电/OTG 口）', 15.5, red, 700)}
      ${text(406, 98, '头端 90° 弯头向下出线', 16)}
      ${text(406, 126, '圆线经颈部左侧绕过 08 盖上方', 16)}
      ${text(406, 154, '飞控端 90° 弯头向上出线沿 +X 直插', 16)}
      ${text(406, 182, '设备号 /dev/ttyACM* · Protocol v3', 15.5, teal, 700)}
      ${box(28, 222, 206, 108, '原机 RK3566', ['独立 2S 7.4 V 供电', 'USB 3.0 Host Type-C'], blue, ice)}
      ${box(262, 222, 232, 108, '196 mm 圆线 · Ø3.0', ['D+ / D− / GND / CC', '5 V VBUS 断开隔离！'], red, rose)}
      ${box(522, 222, 206, 108, '飞控背面 USB-C', ['背包 6S 独立降压供电', '07 窗口让位 1.81 mm'], teal, mint)}
      ${pathLine('M234 268 H262 M494 268 H522', purple, 4)}
      ${pathLine('M234 286 H262 M494 286 H522', black, 3)}
      ${note(352, '装配顺序：先锁 08 顶盖，再插飞控背面弯头', [
        '合盖前先移开 XT60 与 USB-C 弯头，从上方沿 −Z 落座锁 08（2×M2.5×8），再插入弯头。',
        '07 已为弯头开扇形让位（净距 1.81 mm，兼容 12.6×6.6 mm 实物弯头），无需拆盖即可插拔。',
      ])}
      ${note(
        494,
        '头部运动软限位（保留 2° 余量，防挤伤控制仓与线束）',
        [
          'HOME 俯仰角下：转头 ±120° 与歪头 ±17° 可同时到位。',
          '颈俯仰 20° 时头俯仰上限 27.5°；在 27.5° 歪头 ±17° 时，转头限 ±51.3°。',
        ],
        amber,
        sand,
      )}
    `,
    ],
    [
      '断电验线清单与 6S1P 21700 台架首检顺序',
      `
      ${lanes(
        26,
        24,
        704,
        '① 断电万用表五项必查（拔掉 6S、2S 与 USB）',
        [
          ['飞控 8P 电源', '右下 8P 最下端 GND→WAGO B2，上邻 VBAT→WAGO +2'],
          ['WAGO 四格', '+ 独立，A3→B1→B3→C1 连通，主正负无短路低阻'],
          ['舵机 7.4 V', 'UBEC 输出至 BusLinker 蓝 2P 极性正确，与 6S 完全隔离'],
          ['双电调隔离', '左右 XRotor 40A XT60 已断开绝缘，双桨已拆下'],
          ['USB-C VBUS', '核实跨框线 5 V 开路，D+ / D− / GND / CC 导通'],
        ],
        teal,
        45,
      )}
      ${box(26, 308, 342, 128, '6S1P 21700 实装电池规范', ['2×3 · 推荐 EVE 50PL 5000mAh', 'XT60 (+Y 上窗) + XH 7P (−Y 上窗)', '总重 ≤ 465 g（兼容仓 48×80×70）'], amber, sand)}
      ${box(388, 308, 342, 128, '② 分段上电与零油门首检', ['先接 6S 支路3 + 原机 2S，查 ttyACM*', 'bench-check --spin-pct 0 验传感', '验左 21 / 右 22 倾转扫角与回中'], blue, ice)}
      ${note(
        462,
        '③ 实飞解锁前最终闸门',
        [
          '仅在台架零推进全部绿灯、且完成 ELRS RP2 CH5 授权与 500 ms 失控停桨测试后，',
          '才可断开电源、接回双路 XRotor 40A XT60 并安装 GF 7040 三叶桨进入系留试飞。',
        ],
        red,
        rose,
      )}
    `,
    ],
    '换电安全：停桨断电 → 拔 XT60 与平衡头 → 卸 13 后壳 2×M3×16 → 松绑带后抽 90 mm（UBEC / WAGO / 双防撞架常驻不拆）。',
  ),
];

async function run() {
  const pageMap = new Map(SHEETS.map(s => ['/' + s.file, s.html]));
  const server = createServer((req, res) => {
    const u = new URL(req.url, 'http://localhost').pathname;
    if (pageMap.has(u)) {
      res.setHeader('Content-Type', 'text/html; charset=utf-8');
      res.end(pageMap.get(u));
      return;
    }
    res.writeHead(404).end();
  });

  const profile = await mkdtemp('/tmp/wd-wiring-guide-');
  let chrome, socket, exited;
  const stop = () => chrome?.kill('SIGTERM');
  process.once('SIGINT', stop);
  process.once('SIGTERM', stop);

  try {
    await mkdir(output, { recursive: true });
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    const base = `http://127.0.0.1:${server.address().port}`;

    chrome = spawn(
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      [
        '--headless=new',
        '--remote-debugging-port=0',
        '--user-data-dir=' + profile,
        '--no-first-run',
        '--disable-extensions',
        '--disable-background-networking',
        '--disable-sync',
        'about:blank',
      ],
      { stdio: 'ignore' },
    );
    exited = once(chrome, 'exit');

    let port;
    for (let i = 0; i < 200 && !port; i++) {
      try {
        port = (await readFile(path.join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0];
      } catch {
        await delay(100);
      }
    }
    if (!port) throw Error('Chrome did not start');
    const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    socket = new WebSocket(pages.find(p => p.type === 'page').webSocketDebuggerUrl);
    await once(socket, 'open');

    let id = 0;
    const pending = new Map();
    socket.onmessage = ({ data }) => {
      const r = JSON.parse(data);
      const p = pending.get(r.id);
      if (p) {
        pending.delete(r.id);
        r.error ? p.reject(Error(r.error.message)) : p.resolve(r.result);
      }
    };
    const send = (method, params = {}) =>
      new Promise((resolve, reject) => {
        pending.set(++id, { resolve, reject });
        socket.send(JSON.stringify({ id, method, params }));
      });

    await send('Page.enable');
    await send('Emulation.setDeviceMetricsOverride', { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false });

    for (const s of SHEETS) {
      const loaded = new Promise(resolve => {
        const onLoad = ({ data }) => {
          if (JSON.parse(data).method !== 'Page.loadEventFired') return;
          socket.removeEventListener('message', onLoad);
          resolve();
        };
        socket.addEventListener('message', onLoad);
      });
      await send('Page.navigate', { url: `${base}/${s.file}` });
      await loaded;
      await send('Runtime.evaluate', { expression: 'document.fonts.ready', awaitPromise: true });
      const { data } = await send('Page.captureScreenshot', {
        format: 'png',
        clip: { x: 0, y: 0, width: 1600, height: 1000, scale: 1 },
      });
      const outPath = path.join(output, s.file);
      await writeFile(outPath, Buffer.from(data, 'base64'));
      console.log('Rendered', s.file);
    }
  } finally {
    socket?.close();
    chrome?.kill('SIGTERM');
    await exited?.catch(() => {});
    server.close();
    await rm(profile, { recursive: true, force: true });
    process.off('SIGINT', stop);
    process.off('SIGTERM', stop);
  }
}

run().catch(e => {
  console.error(e);
  process.exit(1);
});
