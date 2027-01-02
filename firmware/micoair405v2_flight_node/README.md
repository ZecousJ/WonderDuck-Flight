# WonderDuck 6S 飞控固件 · MicoAir405v2

> 用在 T7 v3 时，下文的 QS8-S 和 Skywalker 80A 说明来自早期版本，电调、分电和接线以[图文教程](../../tutorial/组装图文教程.md)为准。固件不含头部限位，见[上位机说明](../../host/wonderduck_flight/README.md)。

STM32F405 与 [RK3566 上位机](../../host/wonderduck_flight/README.md)默认通过 **USB-C to USB-C（USB CDC 串口，帧头 `0xAA 0x55` 封装 Protocol v3）** 交换 50 Hz 控制与遥测帧（同时保留 I²C1 地址 `0x32` 作可选备用）。BMI088 以 1 kHz 采样，陀螺和加速度低通截止频率分别为 35 Hz、20 Hz。遥测每 20 ms 更新一组惯性均值。电调 PWM 和本地角速度阻尼运行在 400 Hz。

## 固件选择

| 产物 | 允许运行的模式 | 联锁 |
|---|---|---|
| [飞行 BIN](../micoair405v2_flight_node.bin) · [HEX](../micoair405v2_flight_node.hex) | BenchSafe、BenchCalib、Flight | 须有 UART1 CRSF 授权 |
| [无遥控台架 BIN](../micoair405v2_bench_only_no_rc.bin) | 仅 BenchSafe，油门固定为零、±90° 全行程倾转 | 不接收 CRSF，拒绝 Flight 和 BenchCalib |

两版 BenchSafe 均只接受零油门，非零请求锁定。台架断开 QS8-S 一拖三的两路 XT60，只经第三路端子给飞控和 UBEC 输入供电。BenchCalib 供独立推力台架标定使用，协议上限 100%。Flight 绝对上限为 95%，另受每个命令帧 `flags[7:4]` 中的油门上限约束。有效档位从 25% 至 95%，间隔 5 个百分点。横滚差动不足时回撤总距，失联接管仍受同一上限约束。

遥测第 4 字节的最高位标识无遥控台架固件，位 6–4 为模式，低四位为阶段。使用配套上位机和读数工具。飞行版仍要求独立 CRSF 授权。VBAT 与仿真共用 20 ms 滤波，每次计入新值的 15%。

## 接口与安装方向

[微空接口图](https://micoair.com/wp-content/uploads/2024/01/MicoAir405v2_Ports.png) · [微空手册](https://micoair.com/zh/docs/flight-controller/micoair405v2/micoair405v2-flight-controller-manual) · [整机接线图](../../tutorial/wonderduck_6s_wiring_diagram.html)

正面朝上、白箭头朝右、USB-C 朝机身后方。按此视角，板右侧两个 8P 座中选下方带 PWM1–4 的座。从最下端向上依次为 **GND、VBAT、PWM1、PWM2、PWM3、PWM4、RX5、Curr**。按板端核对线束通断，不用线色判定极性。装机前按到货电调说明独立确认两侧油门行程。若为 Skywalker 80A V2，可参考[好盈说明书](https://www.hobbywing.com/en/uploads/file/20250930/64b726be7a56c9f415385f77683cdc46.pdf)。飞控启动时发送 1000 µs 中立命令。

| 外设 | 引脚 | 连接 |
|---|---|---|
| USB-C（主通信） | PA11 / PA12 | 直连 RK3566 USB 3.0 Host Type-C 口（**必须经 VBUS 5 V 电源隔离头 / 断 5 V 软线**，只通 D+/D-/GND）。传输 Protocol v4/v3 二进制帧（`[0xAA, 0x55] + 12B 指令`，轮询 `[0xAA, 0x55, 0xD4, 0x5A]` 返回 `[0xAA, 0x55] + 36B 遥测` 含 SPL06 相对气压高度，兼容 v3 `0xD3` 32B 遥测），空闲 2.5 s 自动恢复 2 Hz 文本诊断，全程兼容 `KILL` / `BOOTDFU` / `HX*` / `FLOW*` 文本命令 |
| I²C1（可选备用） | PB6 / PB7 | 仍保持从机地址 `0x32` 兼容，默认悬空不接；仅在旧板卡或接 `/dev/i2c-3` 无源分线时作为备用（5 V/3.3 V 须挑空绝缘） |
| PWM1 / PWM2 | PB0_ALT1 / PB1_ALT1，TIM3_CH3 / CH4 | 左 / 右套餐 80 A 电调。按到货针序只接 PWM 和地，BEC 输出针和未用辅助线分别绝缘 |
| 电池电压 | PC0，ADC1_IN10 | VBAT 分压系数 21.2。低电压位为 <20.2 V，临界位为 <19.5 V，仅在测到 ≥6 V 时有效 |
| UART1 | PA9 / PA10，420000 bps | 2.4 GHz ELRS 接收机，CRSF，5 V 供电，TX/RX 交叉，CH5 授权 |
| USART2 | PA2 / PA3，115200 bps | MTF-02P，使用正面 5 V 的 4P 串口，背面 DJI 6P 供电为 9 V |
| UART4 | PA0 / PA1，1 Mbps | BusLinker V3.0 的 TTL 口，TX/RX 交叉、共地，5 V 挑空。外置 UBEC 7.4 V 供舵机 |
| BMI088 | PB13 / PC2 / PC3，片选 PC13 / PC14 | SPI2，按装机朝向换算到前、左、上坐标系 |
| SPL06-001（板载气压计） | PB13 / PC2 / PC3，片选 PA4 | SPI2，32 Hz / 8× 过采样；上电取 16 帧地面参考气压，输出相对绝对高度（`baro_alt_mm`），供上位机实现悬停绝对定高与降落相对离地高度分离 |

[MTF-02P](https://micoair.com/en/docs/sensors/sensors/mtf-02-02p-sensors) 用 MicoAssistant 选择 Micolink，检查协议跳线和安装方向。固件也能解析已经输出的 INAV MSP v2 帧。台架上分别前移、左移验证两轴方向。测距接收范围 20–6000 mm，距最后一帧超过 120 ms 标记无效。

倾转舵机左 ID 21、右 ID 22。两侧目标最多每 10 ms 更新一次，每 20 ms 交替回读一侧的扭矩使能与位置寄存器。扭矩状态与请求不符时立即清除该侧有效位，连续超过 250 ms 没有有效回复时也清除有效位，角度上报为未知。位置在线仍需按实测角度判断回中与跟随。USB 台架命令 `HXCENTER <id>` 回读扭矩开启且偏差在 ±2° 内才报告成功，`HXRELAX <id>` 回读扭矩关闭后确认卸力。

## 联锁和失联

- 飞行固件在收到有效 CRSF 通道帧且 CH5 原始值 ≥1100 时允许解锁。低于该门槛或距最后一个有效通道帧超过 500 ms 时，F405 锁定并将两路电调指令置为 1000 µs。该联锁独立于 RK3566 和 Wi-Fi，依赖接收机和 F405 主循环。500 ms 从最后有效帧起计。射频丢失延迟、叶轮停转时间及台架物理断电须分别确认。
- Flight 在 150 ms 未收到有效主机命令时进入本地接管。双路零指令直接锁定。未观测到离地且上一帧平均油门低于 35% 时停止输出。已观测到离地时，自动降落的短时低油门不会清除离地状态。飞控保留有离地测距时的带动力总距，恢复量受电压估算和当前限幅约束。接管后总距随时间降低，最长 5 s 后锁定。接管俯仰增益按舵机 50–90 ms 延迟整定，并沿用离地飞行时主机的平均倾转作为配平。
- 触地判定采用传感器相对躯干的前后偏置 −85.6 mm、垂直偏置 −43.5 mm 以及 HOME 脚底高度差 111.85 mm。机体竖直轴向上分量 >0.72、机体 Z 向比力 >0.60g、脚底估计净空 ≤15 mm 时，至少 4 个不同测距帧须覆盖 100 ms，帧间隔 ≤50 ms，首末高度变化对应的平均速度 ≤0.16 m/s。只有新测距帧能完成确认。
- 有过离地测距、随后测距失效时，短时积分垂直加速度。须在最后有效测距 2.2 s 内依次观察到下降、近地冲击和约 60 ms 直立静稳，才可触发惯性触地停机。失效超时仍为 5 s。惯性判据尚需实物验证。
- 重复帧不延长主机命令时限。失联期间有效命令可恢复 Active，前向序号窗口为 16。主机根据遥测回显的最后接收序号恢复。已锁定时须重新申请解锁。

## 构建与烧录

本机回归在本目录运行。

```bash
g++ -std=c++17 -O2 -Wall -Wextra test_micoair405v2_flight.cpp -o /tmp/test_micoair405v2
/tmp/test_micoair405v2
```

两版使用独立的输出目录。飞行版与台架版的编译选项不能混用。

```bash
fqbn=STMicroelectronics:stm32:GenF4:pnum=GENERIC_F405RGTX,usb=CDCgen,xserial=generic,opt=o2std
arduino-cli compile --fqbn "$fqbn" --output-dir build .
arduino-cli compile --fqbn "$fqbn" --output-dir build_bench \
  --build-property "compiler.cpp.extra_flags=-DWD_BENCH_ONLY_NO_RC=1" .
cp build/micoair405v2_flight_node.ino.bin ../micoair405v2_flight_node.bin
cp build/micoair405v2_flight_node.ino.hex ../micoair405v2_flight_node.hex
cp build_bench/micoair405v2_flight_node.ino.bin ../micoair405v2_bench_only_no_rc.bin
```

断开动力电池与电调供电。按住 BOOT 插入 USB-C，松开 BOOT 进入 DFU。按用途选择对应产物，以下命令烧录无遥控台架版。

```bash
dfu-util -a 0 -s 0x08000000:leave -D ../micoair405v2_bench_only_no_rc.bin
```

重启后打开 USB-C 串口，速率设为 115200。每 0.5 s 输出飞控状态、VBAT、测距、光流、帧数、姿态、角速度和倾转角。若 UART2 收到字节却没有有效帧，检查串口速率、协议与跳线。

## 实机验证边界

失联总距来自估算模型。载压、质量、推力响应和姿态都会影响实际下降速度，接管最长时间也不等于预计触地时间。台架版的联锁位不能作为遥控有效的证明。实物上应单独核对电调行程、倾转带载跟随、测距安装高度、CRSF 停机响应与供电能力。
