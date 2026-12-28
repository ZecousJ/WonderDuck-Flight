# WonderDuck Flight · T7 v3 双 7 寸桨飞行套件

给 WonderDuck 双足机器人背上的倾转双旋翼飞行套件。33 件 PETG 打印件，全机用螺钉装配，不用胶。原机肩壳和肩部 6 颗螺钉不拆。

![整机](twin7/petg_v3_21700/views/hero.png)

> **当前状态：可以打样，还没有实飞验证。** 装配和上电前先看完下面的[已知问题](#已知问题)。

## 从这里开始

| 我想要 | 打开 |
|---|---|
| 打印 | [33 件 STL 打样包](twin7/petg_v3_21700/WonderDuck-T7-PETG-v3-21700-打样包.zip) · [逐件摆放和支撑](twin7/petg_v3_21700/checks/print_guide.json) |
| 装配 | [图文教程](tutorial/组装图文教程.md) · [装配视频（Release 下载）](https://github.com/ZecousJ/WonderDuck-Flight/releases/tag/kit-v3-21700) |
| 接线 | [交互接线图](tutorial/wonderduck_6s_wiring_diagram.html)，下载仓库后用浏览器打开 |
| 改设计 | [总装 STEP](twin7/petg_v3_21700/cad/T7-PETG-v3-21700.step) · [单件 STEP](twin7/petg_v3_21700/cad/) |
| 查数据 | [技术说明与力学检查](twin7/petg_v3_21700/README.md) |
| 飞控 | [MicoAir405v2 固件](firmware/micoair405v2_flight_node/README.md) |
| 上位机 | [RK3566 程序](host/wonderduck_flight/README.md) · [策略文件](host/policies/) |

3D 装配视图需要本地网页服务。在仓库根目录运行下面的命令，再打开 <http://localhost:8000/twin7/viewer/>。

```bash
python3 -m http.server 8000
```

## 主要规格

| 项目 | 数值 |
|---|---|
| 电机 / 桨 | iFlight XING2 2809 1250KV ×2 / Gemfan 7040 对转 |
| 电调 | 好盈 XRotor 40A 6S OPTO ×2 |
| 电池 | 6S1P 21700，兼容仓 48 × 80 × 70 mm，约 465 g |
| 飞控 / 光流 | MicoAir405v2 / MTF-02P |
| 倾转 | HX-08LCM ×2，±90° |
| 轴距 / 横梁 | 380 mm / 10 × 10 × 328 mm 方碳管 |
| 估算总重（含机器人） | 约 2.44 kg，四壁 25% 填充、465 g 电池 |

## 已知问题

1. **2026-12-28 以前的 `05` 和护弧装不上电机。** 旧件把孔打成了边长 19 mm 的正方形，XING2 2809 的四孔其实在 Ø19 mm 圆周上（相邻 13.44 mm）。`05_shoe_L/R` 和 `Guard-L/R` 要重新打印，可直接用 [4 件改件包](twin7/petg_v3_21700/WonderDuck-T7-电机座改件-4件.zip)。装配视频和 Release 里的 Blender 文件仍是旧电机座，这一步以[图文教程步骤 7](tutorial/组装图文教程.md) 为准。新件还没有实物试装。
2. **旧的 `03` 会挡住光流插头。** 2026-12-25 起，`03_battery_shelf` 的 STL 和 STEP 已加插头缺口。在这之前打印的件要按[图文教程步骤 2](tutorial/组装图文教程.md) 手工切一个 10 mm 缺口。新缺口还没有实物试装。
3. **碳管可能卡在机臂里。** `04_arm_esc` 方孔每侧只有 0.15 mm 间隙，孔内支撑没清干净就会卡住，处理方法见步骤 3。
4. **原机 `robotd` 仍未写入头部限位。** 飞行上位机（`wonderduck_flight` 控制器与 HX 舵机发送层）现已内置 T7 v3 头颈软限位（下颈 `neck_pitch` ID 30 上限 27.5°、上头后仰避让、歪头 ±17° 时转头收紧至 ±51.3°）；但若单独运行原机 `robotd`，其本身仍无此限位，飞行时保持 `robotd` 停止。
5. **上位机默认已切至 T7 v3 参数。** 未显式传参时自动加载 `host/policies/airframe.json`（2.439 kg、0.055 s 滞后）与 `thrust_cal.json`（XING2 2809 + GF 7040）；装机后建议实称整机并通过 `--mass-kg` 填入实测重量。
6. **限流 45 A 时推力不够做大倾角。** 前倾 45° 的竖直推重比只有 0.82–0.93，会掉高度。整包需要能持续放电 70 A。
7. **USB-C 圆软线没有实物验证。** 模型里最紧处只剩 0.23 mm，装好后先断电用手试转头部。

质量、推重比、续航和强度都是计算值，没有实测。

## 目录

```text
twin7/petg_v3_21700/   结构：STL、STEP、检查数据、渲染图、建模代码
twin7/viewer/          3D 装配视图
tutorial/              图文教程、接线图、步骤图、视频字幕和制作代码
design/                教程出图和校验脚本
firmware/              飞控固件源码与编译产物
host/                  上位机程序与策略文件
```

教程改动后可运行校验，需要 Python 和 NumPy、Pillow：

```bash
python3 design/verify_assembly_guide.py
```

`design/render_*.mjs` 和部分上位机测试还依赖原机展示网格或仿真工程，不在本仓库。

## 第三方内容

- 原机 WonderDuck 的三维网格没有收录，仓库里的 3D 模型只含飞行套件。原机软件见 [Hiwonder/wonderduck](https://github.com/Hiwonder/wonderduck)。
- `tutorial/images/wiring/` 里的产品图和引脚图归各厂商所有，仅用于辨认接口。
- `twin7/viewer/vendor/three/` 是 [three.js](https://github.com/mrdoob/three.js)，MIT 许可。
