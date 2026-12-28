// Render all 15 Twin-7 PETG v3 21700 1600×1000 exploded mechanical plates.
// Run from any directory: node design/render_assembly_guide.mjs
import { createServer } from 'node:http';
import { createReadStream } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';

const root = fileURLToPath(new URL('../', import.meta.url));
const app = path.resolve(root, '../microduck-simulator/app');
const oem = path.join(app, 'public/robot/wonderduck');
const output = path.join(root, 'tutorial/images');

// Each layer selects whole CAD part roots by anchored regex against exact STEP solid names.
function plates(manifest) {
  const layer = (select, finish, move, label, extra = {}) => ({ select, finish, move, label, ...extra });
  const ref = (s, l, e) => layer(s, 'ref', null, l, e);
  const ghost = (s, l, e) => layer(s, 'ghost', null, l, e);
  const gold = (s, l, m, e) => layer(s, 'gold', m, l, e);
  const teal = (s, l, m, e) => layer(s, 'teal', m, l, e);
  const orig = (s, l, m, e) => layer(s, 'original', m, l, e);
  const nut = (s, l, m, e) => layer(s, 'nut', m, l, e);
  const bolt = (s, l, d = 18, e) => layer(s, 'bolt', d, l, e);
  const panel = (title, view, layers, opts = {}) => ({ title, view, layers, ...opts });

  const rear = [-1, 0.65, 0.46];
  const front = [1, 0.65, 0.5];
  const all = orig('.*');
  const totalKg = (manifest.sliced_465g_total_g / 1000).toFixed(3);

  return [
    [
      '00_overview',
      '整机与配平基准',
      `HOME 姿态　/　CAD 估算 ${totalKg} kg（465 g 电池）　/　33 件 PETG　/　121 钉 · 78 螺母　/　轴距 380 mm`,
      panel('背侧 · 双 7 寸外转子与 21700 电池仓', rear, [all], { robot: 'all' }),
      panel('前侧 · 免拆肩壳与独立颈前耳', front, [all], {
        robot: 'all',
        badge: `约 ${totalKg} kg　/　33 件 PETG　/　121 钉 · 78 螺母　/　X_axis = ${manifest.X_axis_mm.toFixed(2)} mm`,
      }),
    ],
    [
      '01_bridge_saddle_bay',
      '背架、鞍座与电池仓前壁对锁',
      '01 鞍座舌板沿 −X 推入 11 压肩锁紧；03 前壁从空仓沿 +X 用 4×DIN 7991 M3×10 沉头钉（头径 ≤Ø6.0）对锁 11。',
      panel('轴测 · 01 推入 11，03 前壁沉头对锁', [-0.78, -0.62, 0.48], [
        gold('11_frame_bridge$', '11 三点背架'),
        teal('01_saddle$', '01 鞍座 · 沿 −X 推入', [22, 0, 0]),
        ghost('03_battery_shelf$', '03 空电池仓（透视）'),
        bolt('fixing_saddle_', '鞍座 2×M3×8 · −Z', 24, { pick: 'fixing_saddle_-40.5' }),
        bolt('fixing_bay_', 'DIN 7991 M3×10 ×4 · +X', 26, { pick: 'fixing_bay_-11_13' }),
      ]),
      panel('局部透视 · 11 与 01 预埋螺母（14 颗）', [0.86, -0.54, -0.52], [
        ghost('11_frame_bridge$|01_saddle$'),
        nut('nut_saddle_', '鞍座 M3 ×2', [0, 0, -10], { pick: 'nut_saddle_-40.5' }),
        nut('nut_bay_', '前壁 M3 ×4（+X 侧入）', [12, 0, 0], { pick: 'nut_bay_-11_13' }),
        nut('nut_front_L', null, [0, -12, 0]),
        nut('nut_front_R', '前耳 M3 ×2（01 内侧往外）', [0, 12, 0]),
        nut('nut_shelf_', '仓架 M2.5 ×2（01 顶入）', [0, 0, 10], { pick: 'nut_shelf_-1' }),
        nut('back_nut0_', '前排 M3 ×2（01 下入）', [0, 0, -10], { pick: 'back_nut0_R' }),
        nut('back_nut1_', '后排 M3 ×2（11 后侧平推）', [-12, 0, 0], { pick: 'back_nut1_R' }),
      ], { fit: '11_frame_bridge$|01_saddle$|nut_saddle_|nut_bay_|nut_front_|nut_shelf_|back_nut' }),
    ],
    [
      '02_bay_accessories',
      '空仓外设、电池顶盖与双防撞架',
      'MTF-02P 先不插线，滑入 03 底槽后从 +Y 侧壁缺口插线，再用 2.5 mm 黑扎带后挡；UBEC 绑于 +Y 侧托；顶盖 10 与双防撞架外侧锁紧。',
      panel('仰视 · MTF-02P 无胶滑槽与仓内螺母', [-0.52, -0.72, -0.92], [
        ghost('03_battery_shelf$'),
        orig('MicoAir_MTF02P$', 'MTF-02P · 沿 +X 滑入 22.1 槽', [-26, 0, 0]),
        teal('MTF_strap$', '黑扎带后挡（全机免胶）', [-14, 0, -8]),
        nut('nut_skid_L_', null, [0, -10, 0]),
        nut('nut_skid_R_', '防撞架 M3 ×4（内侧嵌入）', [0, 10, 0], { pick: 'nut_skid_R_84' }),
        nut('nut_rear_shell_1$', null, [0, 12, 0]),
        nut('nut_rear_shell_-1$', '后壳 M3 ×2（两侧嵌入）', [0, -12, 0]),
      ], { fit: '03_battery_shelf$|MicoAir_MTF02P$|MTF_strap$|nut_skid_|nut_rear_shell_' }),
      panel('左后轴测 · UBEC、10 顶盖与后防撞架', [-0.76, 0.72, 0.5], [
        ref('03_battery_shelf$'),
        orig('UBEC_Hobbywing_5A$', 'UBEC 5A（+Y 侧托）', [0, 15, 0]),
        teal('UBEC_tie_', 'UBEC 黑扎带 ×2', [0, 22, 0], { pick: 'UBEC_tie_-1' }),
        gold('10_battery_cowl$', '10 电池顶盖', [0, 0, 18]),
        nut('nut_battery_cap_L_', '顶盖 M3 ×4（侧入）', [0, 10, 0], { pick: 'nut_battery_cap_L_111' }),
        nut('nut_battery_cap_R_', null, [0, -10, 0]),
        bolt('fixing_battery_cap_', '顶盖 4×M3×12 · −Z', 24, { pick: 'fixing_battery_cap_L_111' }),
        teal('skid_rear_L$', '防撞架 skid_rear ×2', [0, 16, 0]),
        teal('skid_rear_R$', null, [0, -16, 0]),
        bolt('fixing_skid_', '防撞架 4×M3×35', 22, { pick: 'fixing_skid_L_111' }),
      ]),
    ],
    [
      '02b_wago_holder',
      '−Y 侧 WAGO 221-413 四格卡座与防脱压条',
      '从 −Y 看上排 + / C、下排 B / A；压条锁 2×M3×12，不拆压条即可自由翻起全部 12 根扳手。',
      panel('−Y 外侧特写 · 四格端子与防脱压条', [-0.52, -1.0, 0.34], [
        ref('03_battery_shelf$'),
        orig('WAGO_221_413_\\+$', '上左 +（6S 正）', [0, -12, 0]),
        orig('WAGO_221_413_C$', '上右 C（JR 地）', [0, -12, 0]),
        orig('WAGO_221_413_B$', '下左 B（飞控地）', [0, -12, 0]),
        orig('WAGO_221_413_A$', '下右 A（总负）', [0, -12, 0]),
        gold('wago_retainer$', 'wago_retainer 压条', [0, -30, 0]),
        bolt('fixing_wago_', '压条 2×M3×12 · +Y', 42, { pick: 'fixing_wago_1' }),
      ], { fit: 'WAGO_221_413_|wago_retainer$|fixing_wago_' }),
      panel('透视 · 立柱螺母入口与扳手让位窗', [-0.82, 0.64, 0.38], [
        ghost('03_battery_shelf$|wago_retainer$'),
        orig('WAGO_221_413_', '四只 WAGO 就位（扳手可全开）', null, { pick: 'WAGO_221_413_+' }),
        nut('nut_wago_', '立柱 M3 ×2（+Y 侧嵌入）', [0, 14, 0], { pick: 'nut_wago_1' }),
        bolt('fixing_wago_', '2×M3×12 对锁', 18, { pick: 'fixing_wago_0' }),
      ], { fit: 'WAGO_221_413_|wago_retainer$|nut_wago_|fixing_wago_' }),
    ],
    [
      '03_beam_tube_arms',
      '短梁、328 mm 方碳管、六压盖与机臂',
      '先把 328 mm 方碳管横穿 02 并居中，再从两侧套上左右 04 机臂；6 块压盖用 12×M3×18 交替夹紧（免胶、不打孔）。',
      panel('俯轴测 · 328 mm 方管、6 压盖与电调位', [0.54, -0.45, 0.92], [
        teal('02_short_beam$', '02 短梁'),
        ref('04_arm_esc_', '左右 04 机臂', null, { pick: '04_arm_esc_R' }),
        gold('CF328$', '328 mm 方碳管', [0, 0, 26], { aimOffset: [0, 95, 0] }),
        gold('cap[012]_', '6 压盖 cap0–2', [0, 0, 44], { pick: 'cap1_L' }),
        bolt('clamp_bolt', '12×M3×18 · −Z', 56, { pick: 'clamp_bolt10_L' }),
        orig('ESC_XRotor40A_', 'XRotor 40A 电调', null, { pick: 'ESC_XRotor40A_R' }),
        teal('band_', '4 条绑带', null, { pick: 'band_R0' }),
      ]),
      panel('仰视透视 · 臂根 4×M3×8 与底面螺母窝', [0.42, -0.32, -0.94], [
        ghost('02_short_beam$|04_arm_esc_'),
        nut('clamp_nut', '压盖 M3 ×12', [0, 0, -10], { pick: 'clamp_nut10_R' }),
        nut('nut_yoke_', '臂根 M3 ×4', [0, 0, 8], { pick: 'nut_yoke_-1_-5' }),
        bolt('fixing_yoke_', '臂根 4×M3×8', 16, { pick: 'fixing_yoke_-1_-5' }),
        nut('nut_pcb_', '仓脚 M2.5 ×4', [0, 0, -10], { pick: 'nut_pcb_-1_-5.7' }),
        nut('nut_beam_', '滑座 M3 ×2（上入）', [0, 0, 10], { pick: 'nut_beam_-1' }),
      ], { fit: '02_short_beam$|clamp_nut|nut_yoke_|fixing_yoke_|nut_pcb_|nut_beam_' }),
    ],
    [
      '03b_beam_to_frame',
      '短梁推进骨架落座锁紧至鞍座与背架',
      '02 落座 01/11 后先锁上排前 2×M3×12 与后 2×M3×16，再由下方锁滑座 2×M3×10 与仓架 2×M2.5×9。',
      panel('上侧轴测 · 02 前后四颗圆柱头落座锁紧', [-0.82, -0.62, 0.56], [
        ref('01_saddle$|11_frame_bridge$|03_battery_shelf$|10_battery_cowl$'),
        teal('02_short_beam$', '02 短梁落座 01 / 11'),
        ref('CF328$|04_arm_esc_|cap[012]_'),
        bolt('back_bolt0_', '前排 2×M3×12（02→01）', 26, { pick: 'back_bolt0_R' }),
        bolt('back_bolt1_', '后排 2×M3×16（02→11）', 26, { pick: 'back_bolt1_R' }),
      ], { fit: '01_saddle$|11_frame_bridge$|02_short_beam$|back_bolt' }),
      panel('仰视透视 · 下方滑座 M3×10 与仓架 M2.5×9', [0.64, -0.44, -0.84], [
        ghost('01_saddle$|02_short_beam$|03_battery_shelf$|11_frame_bridge$'),
        nut('nut_beam_|nut_shelf_', '已埋螺母（02 与 01）', null, { pick: 'nut_beam_-1' }),
        bolt('fixing_beam_', '滑座 2×M3×10 · +Z', 20, { pick: 'fixing_beam_-1' }),
        bolt('fixing_shelf_', '仓架 2×M2.5×9 · +Z', 20, { pick: 'fixing_shelf_-1' }),
      ], { fit: '01_saddle$|02_short_beam$|fixing_beam_|fixing_shelf_', installedNuts: true }),
    ],
    [
      '04_controller_bay',
      '控制仓底壳、10 颗螺母与双电路板',
      '07 翻底托住 10 颗螺母（4×M3 + 6×M2.5）；先锁仓脚再放双板；飞控 USB-C 朝 −X 后窗（已让位 1.81 mm）。',
      panel('07 翻底 · 10 颗螺母工位', [0.22, -0.14, -1.0], [
        gold('07_controller_lower$', '07 控制仓底壳'),
        nut('nut_fc_', '飞控柱 M3 ×4', [0, 0, -9], { pick: 'nut_fc_-1_1' }),
        nut('nut_bus_', '总线板柱 M2.5 ×4', [0, 0, -9], { pick: 'nut_bus_1_1' }),
        nut('nut_lid_', '顶盖边耳 M2.5 ×2', [0, 0, -9], { pick: 'nut_lid_1' }),
      ]),
      panel('敞盖俯轴测 · 先仓脚后双板', [-0.68, 0.42, 0.96], [
        ref('02_short_beam$'),
        gold('07_controller_lower$'),
        teal('FC_MicoAir405v2$', '−Y 飞控 · USB-C 朝 −X', [0, 0, 14]),
        orig('BusLinker_V3$', '+Y 总线板', [0, 0, 14]),
        bolt('fixing_pcb_', '仓脚 4×M2.5×8', 10, { pick: 'fixing_pcb_1_-5.7' }),
        bolt('fixing_fc_', '飞控 4×M3×8', 28, { pick: 'fixing_fc_-1_1' }),
        bolt('fixing_bus_', '总线板 4×M2.5×8', 28, { pick: 'fixing_bus_1_1' }),
      ], { fit: '07_controller_lower$|FC_MicoAir405v2$|BusLinker_V3$|fixing_pcb_|fixing_fc_|fixing_bus_' }),
    ],
    [
      '05_outboard_ear_shoe',
      '外耳轴承、电机倾转座与 Ø4×60 D 轴',
      '左侧（+Y）示例，右侧镜像。F684ZZ 法兰朝内入 04d；外耳落座锁 4×M3×18；D 轴扁面朝 +X 穿入，4×M3×8 顶丝锁轴。',
      panel('外轴承入外耳 · 从上落座锁 M3×18', [0.76, 0.62, 0.56], [
        ref('04_arm_esc_L$', '04 左臂（含挡舌）'),
        teal('bearing_outboard_L$', '外轴承 F684ZZ（法兰朝内）', [0, -14, 24]),
        gold('04d_outer_ear_L$', '04d 外耳 · 沿 −Z 落座', [0, 0, 24]),
        nut('ear_nut._L$', '外耳 M3 ×2', [0, 0, -10], { pick: 'ear_nut0_L' }),
        bolt('ear_bolt._L$', '外耳 2×M3×18 · −Z', 40, { pick: 'ear_bolt0_L' }),
      ], { fit: '04d_outer_ear_L$|bearing_outboard_L$|ear_bolt._L$|ear_nut._L$|04_arm_esc_L$' }),
      panel('05 就位 · 外侧穿 D 轴与平端顶丝锁轴', [0.88, 0.46, 0.44], [
        ghost('04_arm_esc_L$|04d_outer_ear_L$'),
        ref('bearing_inboard_L$|bearing_outboard_L$', '双 F684ZZ 轴承', null, { pick: 'bearing_inboard_L' }),
        teal('05_shoe_L$', '05 电机倾转座'),
        gold('pin_L$', 'Ø4×60 D 轴（扁面朝 +X）', [0, 28, 0]),
        nut('d_nut._L$', '轮毂 M3 ×2（+X 预埋）', [10, 0, 0], { pick: 'd_nut0_L' }),
        bolt('lock._L$', 'M3×8 平端顶丝 ×2 · −X', 22, { pick: 'lock0_L' }),
      ], { fit: '04d_outer_ear_L$|05_shoe_L$|pin_L$|lock._L$|d_nut._L$|bearing_.*_L$' }),
    ],
    [
      '06_coupler_stack',
      '钢法兰、双孔圈联接板与主舵盘',
      '左侧（+Y）示例（舵机内缩中置，+Y 侧装后缀 _R 件）。先装小孔圈 M2×5，再装大孔圈 M3×8 + DIN 433 平垫片。',
      panel('台面先组小孔圈 · 06 板 + 主舵盘', [0.76, 0.62, 0.36], [
        teal('06_horn_plate_R$', '06 板（+Y 侧装 _R）'),
        orig('donor_horn_R$', '原厂主舵盘', [0, -14, 0]),
        bolt('fixing_horn_R_', '小孔圈 4×M2×5', 14, { pick: 'fixing_horn_R_0' }),
        nut('nut_hub_R_', '外缘径向推入 4×M3', 'rim_L', { pick: 'nut_hub_R_0' }),
      ]),
      panel('轴向叠层 · 钢法兰与正交顶丝', [0.92, -0.34, 0.34], [
        ref('bearing_inboard_L$', '内轴承 F684ZZ'),
        teal('pin_L$', 'Ø4×60 D 轴'),
        gold('06_horn_adapter_R$', 'Ø4 钢法兰'),
        teal('06_horn_plate_R$', '06 板与主舵盘', [0, -18, 0]),
        orig('donor_horn_R$', null, [0, -18, 0]),
        teal('washer_hub_R_', 'DIN 433 ×4', [0, 8, 0], { pick: 'washer_hub_R_0' }),
        bolt('fixing_hub_R_', '4×M3×8', 18, { pick: 'fixing_hub_R_0' }),
        bolt('fixing_hub_lock_R', '2×M3×5 顶丝', 12, { pick: 'fixing_hub_lock_R' }),
      ], { fit: 'bearing_inboard_L$|06_horn_adapter_R$|06_horn_plate_R$|donor_horn_R$|fixing_hub_R_|fixing_hub_lock_R' }),
    ],
    [
      '06b_servo_mount_cover',
      '内缩倾转舵机座与后出线护罩',
      '左侧（+Y）示例（04b_R / 09_R 装于左臂 04_L）。04 舵机座螺母从顶部放入；拆副舵盘，插线后再锁 09 护罩。',
      panel('左臂内侧 · 04b 舵机座与顶部螺母槽', [0.64, -0.78, 0.52], [
        ghost('04_arm_esc_L$'),
        ref('06_horn_adapter_R$|06_horn_plate_R$|donor_horn_R$'),
        orig('tilt_servo_R$', 'HX-08LCM（左 ID 21）', null, { aimOffset: [0, -14, 10] }),
        gold('04b_servo_mount_R$', '04b 舵机座（+Y 装 _R）', null, { aimOffset: [10, 0, -12] }),
        nut('nut_carrier_R_', '04 顶槽放入 2×M3', [0, 0, 14], { pick: 'nut_carrier_R_1' }),
        bolt('fixing_servo_R_', '前法兰 4×M2×6', 12, { pick: 'fixing_servo_R_0_1' }),
        bolt('fixing_carrier_R_', '座至臂 2×M3×12', 14, { pick: 'fixing_carrier_R_1' }),
      ], { fit: '04b_servo_mount_R$|tilt_servo_R$|06_horn_adapter_R$|nut_carrier_R_|fixing_servo_R_|fixing_carrier_R_' }),
      panel('左内后 · 3P 线由后槽引出并装 09 护罩', [-0.76, -0.88, 0.44], [
        orig('tilt_servo_R$', '后槽引出 3P 线'),
        ref('04b_servo_mount_R$'),
        gold('09_servo_cover_R$', '09 护罩（+Y 装 _R）', [0, -14, 0]),
        bolt('fixing_servocap_R_', '外法兰 4×M2×5', 26, { pick: 'fixing_servocap_R_0_1' }),
      ], { fit: 'tilt_servo_R$|04b_servo_mount_R$|09_servo_cover_R$|fixing_servocap_R_' }),
    ],
    [
      '07_motor_guard_prop',
      '护桨弧、2809 电机直装与 7 寸三叶桨',
      '8× DIN 912 M3×10 从立柱侧面放入，用 2.5 mm 球头内六角斜着锁紧（伸入电机 3.2 mm）；桨尖间隙 6.6 mm。',
      panel('仰轴测 · 护弧与电机共用 4×DIN 912 M3×10', [0.82, 0.56, -0.46], [
        ref('05_shoe_L$', '05 倾转座（Ø19 孔圆，沉孔 Ø6.36）'),
        gold('Arc_L$', 'Guard-L 短弧护桨', [0, 0, 12]),
        orig('motor_L$', 'XING2 2809 1250KV', [0, 0, 26]),
        bolt('T7_mount_L', 'DIN 912 M3×10 ×4 · 侧面放入', 22, { pick: 'T7_mount_L0' }),
        teal('tie._L$', '贴柱相线扎带 ×2', [10, 0, 0], { pick: 'tie0_L' }),
      ], { fit: '05_shoe_L$|Arc_L$|motor_L$|T7_mount_L|tie._L$' }),
      panel('俯轴测 · GF 7040 三叶桨与桨螺母', [-0.66, 0.72, 0.62], [
        ref('04_arm_esc_L$|04d_outer_ear_L$|05_shoe_L$'),
        gold('Arc_L$', 'Guard-L（桨尖间隙 6.6 mm）'),
        orig('motor_L$', '2809 电机（水平内出线）'),
        teal('prop_L$', 'GF 7040 三叶桨（台架先拆桨）', [0, 0, 18]),
        gold('nut_L$', 'M5 防松桨螺母', [0, 0, 32]),
      ], { fit: '05_shoe_L$|Arc_L$|motor_L$|prop_L$|nut_L$' }),
    ],
    [
      '08_oem_3points',
      '免拆肩壳推入与原机后部三孔复锁',
      '原机肩部 6 颗自攻钉无需拆卸！空仓沿 +X 推入 90 mm，01 下垫 1 mm 无背胶软硅胶片，复锁原机 3×ST3×12。',
      panel('HOME 背侧 · 保留肩壳，空仓沿 +X 推入', rear, [
        gold('11_frame_bridge$', '11 背架沿 +X 推入 90 mm', [-24, 0, 0]),
        teal('01_saddle$', '01 外抱鞍座（下垫 1 mm 硅胶片）', [-24, 0, 0]),
      ], { robot: 'before' }),
      panel('背架局部 · 原机电池架透视与 3 颗 ST3×12', [-1, 0.65, -0.46], [
        gold('11_frame_bridge$'),
        ref('01_saddle$'),
        bolt('fixing_frame_rear_22', '左后耳 ST3×12 · +X', 18),
        bolt('fixing_frame_rear_-', '右后耳 ST3×12 · +X', 18),
        bolt('fixing_frame_bottom$', '底孔 ST3×12 · +Z', 18),
      ], { robot: 'mount', fit: '11_frame_bridge$|fixing_frame_' }),
    ],
    [
      '08b_neck_ears',
      '左右独立颈前耳侧装（4×M2×8 + 2×M3×14）',
      '拆原颈架上/后 4 颗钉（保留中央与下钉）；左右耳板侧装，统一锁 4×DIN 912 M2×8（啮合 1.90 mm）与 2×M3×14。',
      panel('左侧（+Y）侧装 · 2×M2×8 + M3×14', [0.62, 0.92, 0.4], [
        ref('01_saddle$', '01 鞍座前耳位'),
        gold('neck_ear_L$', 'neck_ear_L 左耳 · 沿 −Y 侧装', [0, 14, 0]),
        bolt('fixing_neck_L_', 'DIN 912 M2×8 ×2 · −Y', 26, { pick: 'fixing_neck_L_top' }),
        bolt('fixing_front_L$', 'M3×14 · 对锁 01', 26),
        nut('nut_front_L$', '01 预埋 M3'),
      ], { robot: 'neck', fit: '01_saddle$|neck_ear_L$|fixing_neck_L_|fixing_front_L$', installedNuts: true }),
      panel('右侧（−Y）侧装 · 2×M2×8 + M3×14', [0.62, -0.92, 0.4], [
        ref('01_saddle$', '01 鞍座前耳位'),
        teal('neck_ear_R$', 'neck_ear_R 右耳 · 沿 +Y 侧装', [0, -14, 0]),
        bolt('fixing_neck_R_', 'DIN 912 M2×8 ×2 · +Y', 26, { pick: 'fixing_neck_R_top' }),
        bolt('fixing_front_R$', 'M3×14 · 对锁 01', 26),
        nut('nut_front_R$', '01 预埋 M3'),
      ], { robot: 'neck', fit: '01_saddle$|neck_ear_R$|fixing_neck_R_|fixing_front_R$', installedNuts: true }),
    ],
    [
      '09_lid_usbc_harness',
      '控制仓合盖、USB-C 跨框口与后舱分区',
      '先移开 XT60 与 USB-C 弯头，从上方落座锁 08 顶盖（2×M2.5×8），再插入飞控背面 90° USB-C 弯头。07、08 必须同为 v3 件。',
      panel('08 从上方落座 · 先锁盖再插背面 USB-C', [-0.85, -0.58, 0.52], [
        ref('02_short_beam$|07_controller_lower$'),
        teal('FC_MicoAir405v2$', '飞控（USB-C 净空 1.81 mm）'),
        orig('BusLinker_V3$', 'BusLinker V3.0'),
        gold('08_controller_lid$', 'v3 低顶 08 · 沿 −Z 落座', [0, 0, 26]),
        bolt('fixing_lid_', '边耳 2×M2.5×8', 36, { pick: 'fixing_lid_-1' }),
      ], { fit: '07_controller_lower$|08_controller_lid$|FC_MicoAir405v2$|BusLinker_V3$|fixing_lid_', ports: 'fc' }),
      panel('后舱透视 · WAGO / UBEC / 光流分区', [-0.9, -0.56, -0.34], [
        ghost('03_battery_shelf$|10_battery_cowl$|skid_rear_|08_controller_lid$'),
        ref('07_controller_lower$'),
        orig('WAGO_221_413_', '−Y 四格 WAGO', null, { pick: 'WAGO_221_413_+' }),
        orig('UBEC_Hobbywing_5A$', '+Y UBEC 5A'),
        orig('MicoAir_MTF02P$', '底面 MTF-02P'),
        gold('BusLinker_V3$', '7.4 V 进蓝 2P'),
      ], { fit: '03_battery_shelf$|10_battery_cowl$|07_controller_lower$|WAGO_221_413_|UBEC_Hobbywing_5A$|MicoAir_MTF02P$', ports: 'bus' }),
    ],
    [
      '10_battery_shell_swap',
      '装入 6S1P 21700 电池、后壳与后抽换电',
      '装入 6S1P 21700（≤465 g），系紧 15×200 绑带，主插/平衡头穿左右上窗，锁 13 后壳 2×M3×16；换电全外设常驻。',
      panel('装电池与 13 后壳 · 引线穿左右上窗', [-0.78, -0.82, 0.44], [
        ghost('03_battery_shelf$|10_battery_cowl$|skid_rear_'),
        orig('UBEC_Hobbywing_5A$'),
        orig('WAGO_221_413_'),
        orig('battery_6S1P_21700$', '6S1P 21700（2×3 · ≤465 g）', [-26, 0, 0]),
        teal('battery_rear_strap$', '15×200 穿环绑带', [-14, 0, 0]),
        gold('13_rear_shell$', '13 后壳（双上窗出线）', [-58, 0, 0]),
        bolt('fixing_rear_shell_', '后壳 2×M3×16 · +X', 68, { pick: 'fixing_rear_shell_-1' }),
      ], { fit: '03_battery_shelf$|10_battery_cowl$|battery_6S1P_21700$|13_rear_shell$|fixing_rear_shell_' }),
      panel('后抽 90 mm 换电 · WAGO / UBEC / 防撞架常驻', [-0.62, 0.88, 0.42], [
        ref('03_battery_shelf$|10_battery_cowl$|skid_rear_|wago_retainer$', '03 / 10 / 防撞架 / WAGO 常驻', null, { pick: '10_battery_cowl' }),
        orig('UBEC_Hobbywing_5A$', '+Y UBEC 不拆'),
        orig('WAGO_221_413_'),
        orig('battery_6S1P_21700$', '电池沿 −X 抽出 90 mm', [-90, 0, 0]),
      ], { withdraw: true, fit: '03_battery_shelf$|10_battery_cowl$|skid_rear_|battery_6S1P_21700$' }),
    ],
  ];
}

const html = `<!doctype html><meta charset="utf-8"><script type="importmap">{"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}</script><style>
*{box-sizing:border-box}body{margin:0;width:1600px;height:1000px;overflow:hidden;background:#f4f6f9;color:#19232d;font:20px 'PingFang SC','Hiragino Sans GB','Helvetica Neue',sans-serif}header{margin:32px 40px 0;border-top:4px solid #263845;padding-top:16px}small,footer{font-size:17px;color:#405968}h1{margin:7px 0;font-size:39px}aside{position:absolute;right:42px;top:83px;display:flex;gap:18px;font-size:17px}i{display:inline-block;width:12px;height:12px;margin-right:5px}main{display:flex;margin:20px 32px;gap:16px}article{position:relative;width:760px;height:714px;overflow:hidden;border-top:1px solid #a3afb7}article h2{font-size:22px;margin:13px 10px;color:#263c49}article img{position:absolute;top:100px;left:0;width:760px;height:510px}article svg{position:absolute;inset:0;width:100%;height:100%}.tag{position:absolute;padding:6px 10px;background:#f4f6f9;border-bottom:2px solid;font-size:18px;font-weight:600;white-space:nowrap}footer{position:absolute;left:40px;right:40px;bottom:27px;border-top:1px solid #a3afb7;padding-top:13px;display:flex;justify-content:space-between}#note{position:absolute;bottom:83px;left:40px;margin:0;font-size:21px;color:#1e4149}.ax{position:absolute;bottom:4px;right:10px;font-size:15px;color:#546772}
</style><header><small>WONDERDUCK　/　T7 v3 21700 · 双 7 寸装配图册 · 2026.12.25</small><h1></h1></header><aside></aside><main></main><p id="note"></p><footer><span>HOME　　+X 前　/　+Y 左　/　+Z 上</span><span>尺寸：mm　　·　　正交投影</span></footer>`;

async function studio({ parts, fasteners, rig, poses, sheets }) {
  const T = await import('three');
  const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
  const { RoomEnvironment } = await import('three/addons/environments/RoomEnvironment.js');
  const { MeshoptDecoder } = await import('/decoder.mjs');
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const [pack, base, updates] = await Promise.all(['/pack', '/base', '/updates'].map(u => loader.loadAsync(u)));
  const scene = new T.Scene();
  const home = new T.Group();
  scene.add(home);

  const renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1.5);
  renderer.setSize(760, 510, false);
  renderer.setClearColor(0xf4f6f9);
  const env = new RoomEnvironment();
  const pm = new T.PMREMGenerator(renderer);
  scene.environment = pm.fromScene(env).texture;
  scene.environmentIntensity = 0.55;
  env.dispose();
  pm.dispose();
  scene.add(new T.AmbientLight(0xffffff, 0.65));
  for (const [xyz, power] of [[[2, -3, 5], 2.2], [[-2, 3, -3], 1.25]]) {
    const l = new T.DirectionalLight(0xfffcf7, power);
    l.position.set(...xyz);
    scene.add(l);
  }

  const V = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z);
  const vec = a => V(...a);
  const finishes = {
    ref: '#a8a7a2',
    ghost: '#8b999f',
    gold: '#d4933a',
    teal: '#328a91',
    bolt: '#dc2626',
    nut: '#2563eb',
    original: '#426074',
  };
  const idTarget = new T.WebGLRenderTarget(760, 510);
  const idPixels = new Uint8Array(760 * 510 * 4);
  const maskMaterial = i => new T.MeshBasicMaterial({ color: new T.Color().setRGB(i / 255, 0, 0), toneMapped: false });
  const masks = [maskMaterial(0)];
  const mat = Object.fromEntries(
    Object.entries(finishes).map(([k, color]) => [
      k,
      new T.MeshStandardMaterial({
        color,
        roughness: 0.57,
        metalness: ['nut', 'bolt'].includes(k) ? 0.25 : 0.05,
        transparent: k === 'ghost',
        opacity: k === 'ghost' ? 0.19 : 1,
        depthWrite: k !== 'ghost',
      }),
    ]),
  );

  const original = new Map();
  const pieces = new Map();
  const screws = new Map(fasteners.map(s => [s.part_name, s]));
  const rawName = o => o.userData?.name ?? o.name;
  const packNodes = new Map(pack.scene.children.map(o => [rawName(o), o]));
  if (packNodes.size !== 282 || parts.length !== 282) {
    throw Error(`Expected 282 unique GLB roots, got packNodes=${packNodes.size} parts=${parts.length}`);
  }
  for (const p of parts) {
    const n = packNodes.get(p.name);
    if (!n) throw Error('Missing GLB root ' + p.name);
    const holder = new T.Group();
    scene.add(holder);
    holder.add(n);
    n.rotateOnWorldAxis(V(1, 0, 0), Math.PI / 2);
    let meshes = 0;
    n.traverse(m => {
      if (m.isMesh) {
        original.set(m, m.material);
        meshes++;
      }
    });
    if (!meshes) throw Error('Empty root ' + p.name);
    pieces.set(p.name, { holder, center: vec(p.com_m) });
  }

  const shell = new Set([
    'p_trunk_base_02',
    'p_trunk_base_03',
    'p_left_hip_pitch_05',
    'p_right_hip_pitch_05',
    'p_head_roll_05',
    'p_left_ankle_01',
    'p_right_ankle_01',
    'p_head_yaw_02',
  ]);
  const palette = (n, key) =>
    n.traverse(m => {
      if (m.isMesh) {
        m.material = m.material.clone();
        m.material.color.set(shell.has(key) ? 0xf98e27 : 0x262a30);
      }
    });
  const sources = new Map(base.scene.children.map(n => [rawName(n), n]));
  const revisions = [...updates.scene.children];
  const oldScrews = [];
  const mountPlates = [];
  const neckParts = [];

  for (const b of rig.bodies) {
    const g = new T.Group();
    const edits = revisions.filter(n => n.userData.body === b.name);
    if (!poses[b.name]) continue;
    g.matrix.fromArray(poses[b.name]);
    g.matrixAutoUpdate = false;
    home.add(g);
    const isNeckBody = ['trunk_base', 'neck_pitch'].includes(b.name);
    if (!edits.some(n => n.userData.replacesBodyVisuals)) {
      for (const s of b.geoms) {
        const n = sources.get(s.mesh).clone();
        palette(n, s.mesh);
        n.position.fromArray(s.pos);
        const [w, x, y, z] = s.quat;
        n.quaternion.set(x, y, z, w);
        g.add(n);
        if (s.mesh === 'p_trunk_base_07') mountPlates.push(n);
        if (isNeckBody) neckParts.push(n);
      }
    }
    for (const n of edits) {
      if (n.userData.paletteMesh) palette(n, n.userData.paletteMesh);
      g.add(n);
      if (isNeckBody) neckParts.push(n);
      if (rawName(n) === 'visual_trunk_base_15') {
        const boxes = [
          [-33.14, 22.61, 34.85, 3.55, 2.4, 2.4],
          [-33.14, -22.62, 34.85, 3.55, 2.4, 2.4],
          [-32.67, -0.02, -32.88, 2.4, 2.4, 3.55],
        ];
        const geo = n.geometry;
        const pos = geo.attributes.position;
        const idx = geo.index.array;
        const groups = [[], [], [], []];
        const which = Array.from({ length: pos.count }, (_, i) =>
          boxes.findIndex(q =>
            [pos.getX(i), pos.getY(i), pos.getZ(i)].every((v, k) => Math.abs(v * 1000 - q[k]) < q[k + 3]),
          ),
        );
        for (let i = 0; i < idx.length; i += 3) {
          const [a, b2, c] = idx.subarray(i, i + 3);
          groups[which[a] === which[b2] && which[a] === which[c] ? which[a] + 1 : 0].push(a, b2, c);
        }
        for (let i = 1; i <= 3; i++) {
          if (!groups[i].length) throw Error('Missing original screw ' + i);
          const mesh = n.clone();
          mesh.geometry = geo.clone();
          mesh.geometry.setIndex(groups[i]);
          mesh.position.addScaledVector(i < 3 ? V(-1, 0, 0) : V(0, 0, -1), 0.019);
          g.add(mesh);
          oldScrews.push(mesh);
        }
        geo.setIndex(groups[0]);
        mountPlates.push(n);
      }
    }
  }

  const oemMaterials = new Map();
  home.traverse(m => {
    if (m.isMesh) oemMaterials.set(m, m.material);
  });
  const matches = (name, s) => new RegExp('^(?:' + s + ')').test(name);
  const el = (tag, parent, txt = '', cls = '') => {
    const e = document.createElement(tag);
    e.className = cls;
    e.textContent = txt;
    parent.append(e);
    return e;
  };
  function svgEl(tag, p, attrs) {
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    p.append(n);
    return n;
  }

  const legend = document.querySelector('aside');
  for (const [k, t] of [
    ['gold', '本步新增件'],
    ['bolt', '本步螺钉（红）'],
    ['nut', '本步螺母（蓝）'],
    ['ref', '已装参考件（灰）'],
  ]) {
    const s = el('span', legend, t);
    const i = document.createElement('i');
    i.style.background = finishes[k];
    s.prepend(i);
  }

  function bounds(node) {
    return new T.Box3().setFromObject(node);
  }

  function view(p, parent, index) {
    const article = el('article', parent);
    el('h2', article, (index ? 'B' : 'A') + '　' + p.title);
    const moves = [];
    const labels = [];
    const fit = [];
    const displayed = [];

    home.visible = !!p.robot;
    if (home.visible) {
      for (const [m, material] of oemMaterials) {
        if (p.robot === 'mount') {
          m.visible = mountPlates.some(n => n === m || n.getObjectById(m.id));
          m.material = mat.ghost;
        } else if (p.robot === 'neck') {
          m.visible = neckParts.some(n => n === m || n.getObjectById(m.id));
          m.material = material;
        } else {
          m.visible = true;
          m.material = material;
        }
      }
      oldScrews.forEach(m => {
        m.visible = p.robot === 'before';
        m.material = mat.bolt;
      });
      if (p.robot === 'all' || p.robot === 'before') fit.push(home);
    }

    for (const row of p.layers) {
      if (![...pieces.keys()].some(k => matches(k, row.select))) {
        throw Error('No part for ' + row.select + ' in panel ' + p.title);
      }
    }

    for (const [name, { holder, center }] of pieces) {
      const row = p.layers.findLast(r => matches(name, r.select));
      holder.visible = !!row;
      if (!row) continue;
      const s = screws.get(name);
      let d = Array.isArray(row.move) ? vec(row.move) : V();
      if (typeof row.move === 'number') {
        if (!s) throw Error('Numeric explode move on non-screw ' + name);
        d = vec(s.axis).multiplyScalar(-row.move);
      }
      if (row.move === 'rim_L') {
        const axis = pieces.get('pin_L').center;
        d = V(center.x - axis.x, 0, center.z - axis.z).normalize().multiplyScalar(10);
      }
      d.multiplyScalar(0.001);
      holder.position.copy(d);
      holder.updateMatrixWorld(true);

      const finish = p.installedNuts && row.finish === 'nut' ? 'ref' : row.finish;
      holder.traverse(m => {
        if (m.isMesh) {
          m.material = finish === 'original' ? original.get(m) : mat[finish];
          m.renderOrder = 0;
        }
      });
      const at = s ? vec(s.seat_mm).multiplyScalar(0.001) : center.clone();
      const pos = at.clone().add(d);
      displayed.push({ row, pos, name, holder });
      if (!p.fit || matches(name, p.fit)) fit.push(holder);
      if (d.lengthSq()) {
        const to = row.arrowTo ? at.clone().add(vec(row.arrowTo).multiplyScalar(0.001)) : at;
        moves.push({ a: p.withdraw ? to : pos, b: p.withdraw ? pos : to, k: finish });
      }
    }

    scene.updateMatrixWorld(true);
    const cam = new T.OrthographicCamera(-1, 1, 1, -1, 0.001, 10);
    const dir = vec(p.view).normalize();
    cam.up.set(0, 0, 1);
    cam.position.copy(dir);
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld();
    const right = V().setFromMatrixColumn(cam.matrixWorld, 0);
    const up = V().setFromMatrixColumn(cam.matrixWorld, 1);

    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const n of fit) {
      n.traverseVisible(m => {
        if (!m.isMesh) return;
        const b = bounds(m);
        for (const x of [b.min.x, b.max.x]) {
          for (const y of [b.min.y, b.max.y]) {
            for (const z of [b.min.z, b.max.z]) {
              const v = V(x, y, z);
              const a = v.dot(right);
              const h2 = v.dot(up);
              minX = Math.min(minX, a);
              maxX = Math.max(maxX, a);
              minY = Math.min(minY, h2);
              maxY = Math.max(maxY, h2);
            }
          }
        }
      });
    }
    const h = Math.max(((maxX - minX) * 510) / 760, maxY - minY) * 0.56;
    const w = (h * 760) / 510;
    const mid = right
      .clone()
      .multiplyScalar((minX + maxX) / 2)
      .addScaledVector(up, (maxY + minY) / 2);
    cam.position.copy(mid).add(dir);
    cam.lookAt(mid);
    Object.assign(cam, { left: -w, right: w, top: h, bottom: -h });
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld();

    const active = displayed.filter(
      d => ['bolt', 'nut'].includes(d.row.finish) && !(p.installedNuts && d.row.finish === 'nut'),
    );
    if (active.length) {
      const saved = [];
      scene.traverseVisible(m => {
        if (!m.isMesh) return;
        saved.push([m, m.material, m.visible]);
        if (m.material === mat.ghost) m.visible = false;
        else m.material = masks[0];
      });
      active.forEach(({ holder }, i) => {
        masks[i + 1] ??= maskMaterial(i + 1);
        holder.traverseVisible(m => {
          if (m.isMesh) m.material = masks[i + 1];
        });
      });
      renderer.setRenderTarget(idTarget);
      renderer.setClearColor(0);
      renderer.render(scene, cam);
      renderer.readRenderTargetPixels(idTarget, 0, 0, 760, 510, idPixels);
      const counts = new Uint32Array(active.length + 1);
      for (let i = 0; i < idPixels.length; i += 4) counts[idPixels[i]]++;
      const buried = active.filter((_, i) => counts[i + 1] < 4);
      if (buried.length) {
        article.querySelector('h2').append(' · 局部透视');
        for (const d of buried) {
          d.holder.traverseVisible(m => {
            if (m.isMesh) {
              m.material = m.material.clone();
              m.material.depthTest = false;
              m.renderOrder = 1;
            }
          });
        }
        renderer.render(scene, cam);
        renderer.readRenderTargetPixels(idTarget, 0, 0, 760, 510, idPixels);
        counts.fill(0);
        for (let i = 0; i < idPixels.length; i += 4) counts[idPixels[i]]++;
        for (const d of buried) {
          d.holder.traverseVisible(m => {
            if (m.isMesh) m.material.dispose();
          });
        }
      }
      for (const [m, material, visible] of saved) {
        m.material = material;
        m.visible = visible;
      }
      renderer.setRenderTarget(null);
      renderer.setClearColor(0xf4f6f9);
      for (const d of buried) {
        d.holder.traverseVisible(m => {
          if (m.isMesh) {
            const k = 'xray' + d.row.finish;
            if (!mat[k]) {
              mat[k] = m.material.clone();
              mat[k].depthTest = false;
              mat[k].transparent = true;
              mat[k].depthWrite = false;
            }
            m.material = mat[k];
          }
        });
      }
      const hidden = active.filter((_, i) => counts[i + 1] < 4);
      if (hidden.length) {
        window.occlusions.push(p.title + '：紧固件投影不足 4 像素：' + hidden.map(d => d.name).join(', '));
      }
    }

    renderer.render(scene, cam);
    const img = el('img', article);
    img.src = renderer.domElement.toDataURL();
    const svg = svgEl('svg', article, { viewBox: '0 0 760 714' });
    svg.style.height = '714px';
    const project = v => {
      const q = v.clone().project(cam);
      return { x: (q.x + 1) * 380, y: 100 + (1 - q.y) * 255 };
    };
    const line = (a, b, k, width, dash = '') =>
      svgEl('line', svg, { x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: k, 'stroke-width': width, 'stroke-dasharray': dash });
    function arrow(a, b, color, width = 2) {
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const len = Math.hypot(dx, dy);
      if (len < 5) return;
      line(a, b, color, width, '6 4');
      const u = dx / len;
      const v = dy / len;
      const sz = Math.min(9, len * 0.45);
      svgEl('polygon', svg, {
        points: `${b.x},${b.y} ${b.x - sz * u + sz * 0.45 * v},${b.y - sz * v - sz * 0.45 * u} ${b.x - sz * u - sz * 0.45 * v},${b.y - sz * v + sz * 0.45 * u}`,
        fill: color,
      });
    }
    for (const m of moves) arrow(project(m.a), project(m.b), finishes[m.k]);

    for (const row of p.layers.filter(r => r.label)) {
      const candidates = displayed.filter(e => e.row === row);
      if (!candidates.length) throw Error('Masked label ' + row.label);
      const item = (row.pick && candidates.find(e => e.name === row.pick)) || candidates[0];
      const aimPos = row.aimOffset ? item.pos.clone().add(vec(row.aimOffset).multiplyScalar(0.001)) : item.pos;
      const aim = project(aimPos);
      let best = Infinity;
      let anchor = aim;
      item.holder.traverseVisible(m => {
        if (!m.isMesh) return;
        const a = m.geometry.attributes.position;
        for (let i = 0; i < a.count; i += Math.max(1, Math.floor(a.count / 1500))) {
          const v = V().fromBufferAttribute(a, i).applyMatrix4(m.matrixWorld);
          const q = project(v);
          const score = Math.hypot(q.x - aim.x, q.y - aim.y) - v.dot(dir) * 0.4;
          if (score < best) {
            best = score;
            anchor = q;
          }
        }
      });
      labels.push({ anchor, text: row.label, k: row.finish });
    }

    labels.sort((a, b) => a.anchor.y - b.anchor.y);
    const split = Math.ceil(labels.length / 2);
    for (const [i, items] of [labels.slice(0, split), labels.slice(split)].entries()) {
      const row = items.sort((a, b) => a.anchor.x - b.anchor.x);
      const maxRight = i ? 616 : 752;
      let end = 8;
      for (const l of row) {
        l.tag = el('div', article, l.text, 'tag');
        const width = l.tag.offsetWidth;
        l.x = Math.max(end, Math.min(maxRight - width, l.anchor.x - width / 2));
        end = l.x + width + 10;
      }
      end = maxRight;
      for (const l of row.toReversed()) {
        l.x = Math.min(l.x, end - l.tag.offsetWidth);
        end = l.x - 10;
      }
      for (const l of row) {
        const y = i ? 620 : 54;
        const color = finishes[l.k];
        Object.assign(l.tag.style, { left: l.x + 'px', top: y + 'px', borderColor: color });
        const x = l.x + l.tag.offsetWidth / 2;
        svgEl('polyline', svg, {
          points: `${x},${i ? y : y + l.tag.offsetHeight} ${x},${i ? y - 8 : y + 46} ${l.anchor.x},${l.anchor.y}`,
          fill: 'none',
          stroke: '#526675',
          'stroke-width': 1.2,
        });
        svgEl('circle', svg, { cx: l.anchor.x, cy: l.anchor.y, r: 3.6, fill: color, stroke: 'white', 'stroke-width': 1 });
      }
    }

    const basePt = { x: 663, y: 678 };
    for (const [axis, text, col] of [
      [V(1, 0, 0), 'X', '#a94a38'],
      [V(0, 1, 0), 'Y', '#327557'],
      [V(0, 0, 1), 'Z', '#345b91'],
    ]) {
      const u = axis.dot(right);
      const v = -axis.dot(up);
      const q = { x: basePt.x + u * 27, y: basePt.y + v * 27 };
      line(basePt, q, col, 2);
      const n = svgEl('text', svg, {
        x: basePt.x + u * 39,
        y: basePt.y + v * 33 + 4,
        fill: col,
        'text-anchor': 'middle',
        'font-size': 13,
      });
      n.textContent = text;
    }

    if (p.badge) {
      const badge = el('div', article, p.badge, 'tag');
      Object.assign(badge.style, { top: '616px', left: '16px', color: '#214951', fontSize: '16px' });
    }
    if (p.ports) {
      const vendor = el('img', article);
      vendor.src = '/ports/' + p.ports;
      Object.assign(vendor.style, {
        top: '660px',
        left: '8px',
        width: '135px',
        height: '118px',
        objectFit: 'contain',
        background: 'white',
      });
      article.style.height = '788px';
      const text = el(
        'div',
        article,
        p.ports === 'fc'
          ? '微空 MicoAir405v2 接口图（原厂视向）\n正面箭头朝上 · 右上 8P 从右向左为 GND、VBAT、PWM1、PWM2。\nUART4 → BusLinker　/　UART2 → 光流　/　背面 USB-C → RK3566'
          : '幻尔 BusLinker V3.0 接口图（原厂编号）\n③ 1.25T 舵机分支（左 21 / 右 22）　④ TTL 选择　⑤ 串口排针\n⑦ 蓝色 2P：仅接 UBEC 实测 7.4 V（严禁接 6S）',
      );
      Object.assign(text.style, {
        position: 'absolute',
        top: '680px',
        left: '152px',
        whiteSpace: 'pre-line',
        fontSize: '15.5px',
        lineHeight: '1.5',
      });
      return Promise.all([vendor.decode(), img.decode()]);
    }
    return img.decode();
  }

  window.occlusions = [];
  window.draw = async i => {
    const [id, title, note, ...panels] = sheets[i];
    document.querySelector('h1').textContent = id.split('_')[0].toUpperCase() + '　' + title;
    document.querySelector('#note').textContent = note;
    const main = document.querySelector('main');
    main.replaceChildren();
    await Promise.all(panels.map((p, j) => view(p, main, j)));
    document.querySelector('#note').hidden = panels.some(p => p.ports);
    await document.fonts.ready;
    const tags = [...document.querySelectorAll('.tag')].map(n => [
      n.getBoundingClientRect(),
      n.parentElement.getBoundingClientRect(),
    ]);
    let outside = 0;
    let cross = 0;
    tags.forEach(([a, b], idx) => {
      if (a.left < b.left || a.right > b.right || a.top < b.top || a.bottom > b.bottom) outside++;
      for (const [c] of tags.slice(idx + 1)) {
        if (a.left < c.right && a.right > c.left && a.top < c.bottom && a.bottom > c.top) cross++;
      }
    });
    if (outside || cross) throw Error(`${id}: ${cross} overlaps, ${outside} outside`);
    return tags.length;
  };
  return { parts: pieces.size, meshes: original.size, fasteners: screws.size };
}

async function run() {
  const json = async f => JSON.parse(await readFile(f, 'utf8'));
  const [manifest, rig, poses] = await Promise.all(
    [
      path.join(root, 'design/t7_guide_manifest.json'),
      path.join(oem, 'kinematics.json'),
      path.join(root, 'design/home-frames.json'),
    ].map(json),
  );
  const sheets = plates(manifest);
  const config = { parts: manifest.parts, fasteners: manifest.fasteners, sheets, rig, poses };
  const routes = new Map([
    ['/pack', path.join(root, 'design/t7_guide_pack.glb')],
    ['/base', path.join(oem, 'robot_visual.glb')],
    ['/updates', path.join(oem, 'visual_updates.glb')],
    ['/decoder.mjs', process.env.THREE_DIR ? path.join(process.env.THREE_DIR, 'examples/jsm/libs/meshopt_decoder.module.js') : path.join(app, 'node_modules/meshoptimizer/meshopt_decoder.mjs')],
  ]);
  // Load manufacturer port reference images locally (no external network dependency)
  const portImages = new Map([
    ['/ports/fc', ['image/png', await readFile(path.join(output, 'wiring/micoair-ports.png'))]],
    ['/ports/bus', ['image/webp', await readFile(path.join(output, 'wiring/buslinker.webp'))]],
  ]);

  const server = createServer(async (req, res) => {
    try {
      const u = new URL(req.url, 'http://localhost').pathname;
      if (portImages.has(u)) {
        const [mime, bytes] = portImages.get(u);
        res.setHeader('Content-Type', mime);
        res.end(bytes);
        return;
      }
      if (u === '/') {
        res.setHeader('Content-Type', 'text/html; charset=utf-8');
        res.end(html);
        return;
      }
      const f = routes.get(u) ?? (u.startsWith('/three/') ? path.join(process.env.THREE_DIR ?? path.join(app, 'node_modules/three'), u.slice(7)) : null);
      if (!f) {
        res.writeHead(404).end();
        return;
      }
      res.setHeader('Content-Type', /\.m?js$/.test(f) ? 'text/javascript' : 'application/octet-stream');
      res.setHeader('Content-Length', (await stat(f)).size);
      createReadStream(f).pipe(res);
    } catch (e) {
      res.writeHead(500).end(String(e));
    }
  });

  const profile = await mkdtemp('/tmp/wd-assembly-guide-');
  let chrome, socket, exited;
  const stop = () => chrome?.kill('SIGTERM');
  process.once('SIGINT', stop);
  process.once('SIGTERM', stop);

  try {
    await mkdir(output, { recursive: true });
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    const url = `http://127.0.0.1:${server.address().port}`;
    chrome = spawn(
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      [
        '--headless=new',
        '--use-gl=angle',
        '--use-angle=metal',
        '--remote-debugging-port=0',
        '--user-data-dir=' + profile,
        '--no-first-run',
        '--disable-extensions',
        '--disable-background-networking',
        '--disable-sync',
        url,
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
    socket.onclose = () => {
      for (const p of pending.values()) p.reject(Error('Chrome disconnected'));
    };
    const send = (method, params = {}) =>
      new Promise((resolve, reject) => {
        pending.set(++id, { resolve, reject });
        socket.send(JSON.stringify({ id, method, params }));
      });
    const evaluate = async expression => {
      const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
      return r.result.value;
    };

    await send('Emulation.setDeviceMetricsOverride', { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false });
    while (!(await evaluate('!!document.querySelector("main")'))) await delay(40);
    console.log('Scene:', await evaluate(`(${studio})(${JSON.stringify(config)})`));
    for (let i = 0; i < sheets.length; i++) {
      const count = await evaluate(`draw(${i})`);
      const name = 'step' + sheets[i][0] + '.png';
      const { data } = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
      await writeFile(path.join(output, name), Buffer.from(data, 'base64'));
      console.log(`${name}: ${count} labels`);
    }
    const hidden = await evaluate('window.occlusions');
    if (hidden.length) throw Error(hidden.join('\n'));
    console.log('0 label overlaps, 0 out-of-bounds labels, 0 occluded fasteners');
  } finally {
    socket?.close();
    stop();
    if (exited) await exited;
    server.closeAllConnections();
    server.close();
    await rm(profile, { recursive: true, force: true, maxRetries: 6, retryDelay: 150 });
    process.off('SIGINT', stop);
    process.off('SIGTERM', stop);
  }
}

await run();
