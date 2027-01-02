# WonderDuck 6S 背包上位机 · RK3566 / MicoAir405v2

> **用在 T7 v3（7 寸桨）前必读**
>
> - 上位机（CLI、Web 控制台与控制器）现已默认从 `--assets` 目录自动加载 [airframe.json](../policies/airframe.json)（T7 PETG v3，2.439 kg、0.055 s 响应滞后）与 [thrust_cal.json](../policies/thrust_cal.json)（XING2 2809 1250KV + GF 7040），不再回退到早期 70 mm 涵道参数；装机后仍建议实称整机并显式传 `--mass-kg <实称质量>`。
> - v3 头部/颈部软限位已写入上位机控制器与 HX 舵机发送层（[constants.py](wonderduck_flight/constants.py) / [controller.py](wonderduck_flight/controller.py) / [hw_wonderduck.py](wonderduck_flight/hw_wonderduck.py)）：下颈关节 `neck_pitch`（ID 30）上限 27.5°、上头关节 `head_pitch`（ID 31）后仰避让、下颈超过 HOME 后随歪头幅度把转头收紧至 ±51.3°。注意原机独立的 `robotd` 仍无此限位，装机后请保持 `robotd` 停止。
> - 接线与电调/分电规格请以 v3 [图文教程](../../tutorial/组装图文教程.md)和[接线图](../../tutorial/wonderduck_6s_wiring_diagram.html)为准（好盈 XRotor 40A OPTO ×2 + XT60 一拖三，非早期 80A/涵道）。

**当前只做网页零推进联调。** 首次上电前断开并绝缘左右电调动力支路，仅给飞控和 UBEC 供电，先看遥测、检查 IMU 与光流方向、确认双舵机回中。未确认安全前禁止动力点动、扫点、系留离地和抛飞。

[整机接线图](../../tutorial/wonderduck_6s_wiring_diagram.html) · 物料规格 · 采购清单 · [F405 固件与烧录](../../firmware/micoair405v2_flight_node/README.md) · CAD 配平

测试在本目录用 `PYTHONPATH=. pytest tests`（或 `uv run --extra onnx --with pytest --with scipy pytest`）运行，需要 NumPy、SciPy 和 ONNX Runtime。依赖外部仿真工程的测试会自动跳过。

## 接线与固件

- 飞控正面朝上，白箭头指向机身右侧。右侧两个 8P 中使用下方的 PWM1–4 插座，从最下端向上依次为 GND、VBAT、PWM1、PWM2、PWM3、PWM4、RX5、Curr。按[微空板端图](https://micoair.com/wp-content/uploads/2024/01/MicoAir405v2_Ports.png)逐芯核对，线端视图须辨认镜像。**主机通信采用 USB-C to USB-C 直连**：幻尔 RK3566 核心板 USB-C 口默认处于 `otg` 从机模式（不对外供 5 V），执行 `echo host | sudo tee /sys/devices/platform/fe8a0000.usb2-phy/otg_mode`（`systemd` 服务启动时自动切换）后，通过 **196 mm 双 90° 弯头 Ø3.0 mm 超软硅胶圆线（仅接 D+、D−、GND、CC，VBUS 开路；勿用扁平 FPC 线）**直插飞控背面 USB-C，默认 `--transport usb --usb-port auto` 自动识别 STM32 CDC（`/dev/serial/by-id/usb-STMicroelectronics_GENERIC_F405RGTX_*` → `/dev/ttyACM0`）。原 I²C1 `0x32` 仅作可选备用（传 `--i2c-bus 5` 或 `--i2c-bus 3` 即可切换）。
- MTF-02P 接正面 5 V 的 UART2 4P。用 MicoAssistant 选择 Micolink，核对[硬件协议选择与安装方向](https://micoair.com/en/docs/sensors/sensors/mtf-02-02p-sensors)。光窗朝下，机身坐标 +X 向前、+Y 向左、+Z 向上，测距和光流分别验收。
- UART4 接 BusLinker V3.0，TTL 模式、TX/RX 交叉、共地，5 V 挑空。蓝色 2P 只接确认极性和 7.4 V 输出后的 UBEC。HX-08LCM 左侧 ID 21，右侧 ID 22。单独检查回中、机械限位及导线松量。
- [无遥控台架版](../../firmware/micoair405v2_bench_only_no_rc.bin)仅允许零推进 BenchSafe，拒绝 Flight、BenchCalib 和非零油门。面板标明无遥控台架固件。[飞行版](../../firmware/micoair405v2_flight_node.bin)要求 UART1 接收 ELRS/CRSF CH5 授权。遥控联锁独立于 RK3566 和 Wi-Fi，依赖接收机与 F405。拨杆停机、射频失联、叶轮停止及物理断电分别确认。

## 同步文件

在本目录执行。默认目标目录是机器人上的 `/opt/robot/flight`。可将实际登录地址和目标目录传给脚本。

```bash
./scripts/deploy_to_robot.sh wonderduck@192.168.149.1
```

脚本同步 Python 包、systemd 模板、[部署策略](../policies/policy.json)、8 个 ONNX 文件、eso-wave.json 及两版固件。文件同步完成后，固件仍需按用途单独烧录，服务也需另行安装。机器人端按 [pyproject.toml](pyproject.toml) 准备 Python 及 NumPy。部署脚本会用服务实际采用的 `/usr/bin/python3` 导入 NumPy 和 ONNX Runtime，传输后在板上逐个执行模型自检。上位机优先使用含板载 SPL06-001 气压计数据的 Protocol v4（并自动向下兼容 v3）。

## V5 策略与时序

全动作包使用 17 帧步态、63 维航向站立、70 维滑步退出 / 触地 / 起身后接管、69 维太空漫步与 17 帧四向起身。Web 控制台只在显式接管腿部总线（`--with-leg-servos`）时加载地面网络，状态快照中的 `models` 和 `leg_control` 分别表示已加载网络和腿部反馈状态。默认不抢占 robotd。CLI 的 `--no-ground-onnx` 只适合隔离调试，不能用于验收腿部动作。

在部署目录运行离线自检，无需连接飞控，不打开串口或 I²C。

```sh
/usr/bin/python3 -B -m wonderduck_flight.check_models assets
```

自检输出单网络 CPU 推理耗时。CLI 每 500 帧输出整轮平均值、P99、最大耗时及超过 20 ms 的次数。Web 状态中的 `loop_max_ms` 和 `loop_overruns` 覆盖最近 500 帧。估计器按实际采样间隔更新，长间隔会清空运动历史与扰动估计。策略仍按 50 Hz 训练，持续超时须单独排查。

控制器按左右关节反馈和机身姿态计算脚底站点高度。没有有效关节数据时仍使用固定腿长估计。上位机收到已确认触地或故障停机信号时保持原有停机优先级。

CLI 手柄的 Back + X 为按住式腿部起身请求。仅在飞控停机、未请求解锁、腿部及 IMU 反馈有效且机身已经倾倒时接收。一次最多 240 帧，松开即退出，禁止推进输出，起身时不接受解锁。该模式仅取网络的关节输出，没有验证零推进下的实物起身能力。避免在腿部活动范围内放置物品。

## 推进隔离后的台架检查

在机器人上运行。先读取一次当前状态，再执行零油门验向。后者会驱动倾转舵机，须给两侧留出活动空间。

```bash
export PYTHONPATH=/opt/robot/flight
ls -l /dev/ttyACM* /dev/serial/by-id/*
python3 -m wonderduck_flight status --once
python3 -m wonderduck_flight bench-check --spin-pct 0
# 如需切回备用 I²C 总线，追加 --i2c-bus 3 或 --i2c-bus 5
```

| 项目 | 判读 |
|---|---|
| 供电 | 将 `vbat` 与实际电池端电压比较。只接 USB 时有 IMU 数据不能证明电池支路接通。 |
| BMI088 | 按提示平放、抬头、抬左侧。水平时 Z 向比力为正，抬头时 X 向比力为正、Y 轴角速度为负，抬左侧时 Y 向比力和 X 轴角速度均为正。 |
| MTF-02P | 在有纹理的平面上记录基准。抬高约 20 cm 后保持水平，分两段向前、向左平移，单段采样期间不折返。对应轴的有符号中位数应为正且大于另一轴幅值。光流融合下限为 80 mm。 |
| 双倾转 | 同向 +10°、−10°、差动及回中，各段末实际角度与目标相差应在 3° 内。联锁断开、飞控退出 ACTIVE、丢失反馈或角度不符时程序报错。还要目视核对左右机械方向。 |

网页控制台默认端口 8095，启动时处于 BenchSafe。使用台架固件并保持电调动力输入断开。网页与 CLI 控制程序互斥，`status` 只读。若只需熟悉界面，可在本目录用内存遥测运行，无须连接硬件。

```bash
python3 -m wonderduck_flight web --sim --host 127.0.0.1 --assets ../policies
```

[CLI 服务模板](systemd/wonderduck-flight.service)默认使用 BenchSafe，会接管原机腿部舵机并与 `robotd` 互斥。[网页服务模板](systemd/wonderduck-flight-web.service)默认不接管腿部总线。未接管腿部时，面板单独说明关节姿态未经验证，普通起飞要求在 HOME 高度附近连续静置 160 ms。两者默认从 [constants.py](wonderduck_flight/constants.py) 读取 CAD 估算质量。安装完电池、线束及全部附件后称整机，`--mass-kg` 以 kg 填入实际总质量。自定义部署目录时同步调整模板内的路径。

## 控制逻辑

[状态估计](wonderduck_flight/estimator.py)和[模式控制](wonderduck_flight/controller.py)以 50 Hz 运行。F405 负责 1 kHz IMU 采样、32 Hz 板载 SPL06-001 气压计采样和 400 Hz 内环。高度通道将 **绝对海拔高度（`z_world` = 气压计 + IMU + 连续面 ToF）** 与 **下方地形高程（`terrain_z`） / 相对离地高度（`agl_z` / `foot_clearance`）** 分离：悬停模式用陀螺仪和倾转舵机实测角度在线计算“平衡前倾”（重心偏后时让俯仰力矩为零的推力前倾角），不依赖光流；首次起飞从 4.5° 起步（2027-01-01 实测 2.4–3.3°，01-02 三次起飞实测 4.2–4.8°），之后随自配平文件保存，旧文件没有 `balance_tilt_rad` 时同样从 3.5° 起步。机身会以同样角度略微抬头，这是重心偏后时的正常悬停姿态。悬停时不操作即锁死绝对高度，不受桌沿/箱子等下方地形台阶干扰；降落时以相对离地高度平稳着陆（支持从桌面起飞后降落到更低地面）。[推力换算](wonderduck_flight/thrust_cal.py)按单侧曲线、实时端电压和实际生效的上限，取较弱一侧计算推重比。Flight 最高 95%，按 5 个百分点向下取整。限高以躯干原点为准，HOME 脚底约低 0.112 m。

**悬停俯仰与光流标定（2027-01-02）。** 推力作用在倾转轴上，只比重心高 50 mm，所以俯仰增益约 54 rad/s² 每 rad；`flight_20240618_054651` 实测 52–71。此前按桨面高度取 142–220，俯仰控制在真机上欠阻尼，那次飞行因此越摆越大，到 ±30°。悬停参数和配平跟踪已按实测值重算。光流对机身转动的刻度约 1.9，对平移明显偏小（实测需乘 2.6–5，床单上最差），因此平移按 3.0、转动补偿按 1.9 分开标定，并在线估计水平加速度零偏，防止姿态误差变成持续漂移。[闭环测试](tests/test_hover_closed_loop.py)按这些实测值建模，仍不能代替系留试飞。

| 条件 | 处理 |
|---|---|
| 解锁、倒计时与首次给油 | 检查硬件联锁、IMU、遥测、测距、电压、双侧倾转及启用的腿部总线。Flight 静置电压门槛 22.4 V（按实飞日志悬停压降 1.7–2.1 V、起飞峰值约 2.6 V 留余量）、横滚与俯仰各不超过 20°、估算推重比至少 1.05。首次给油还要求当前测距有效、两侧回中误差各不超过 3°。地面后空翻与太空漫步同样受限。起飞面不必水平：机身在 20° 以内倾斜时可以直接起飞，离地后由姿态控制自行找平，侧倾越大，离地时的横移越多。 |
| 持续推力不足或低压 | 运行中推重比低于 1.05 或带载电压低于 19.5 V，任一条件持续 5 帧即触发保护。空中强制降落，触地停机。悬停模式的各类降落与悬停使用同一套容忍舵机延迟的姿态律。太空漫步停止推进。低压锁跨普通解锁和模式切换保留。 |
| 换电确认 | 更换电池后，在地面、飞控已上锁、遥测与测距有效且电压达标时，网页点「已换电」，手柄按住 Back 再按下方面键（Xbox A）。确认后保持上锁。换电由操作者确认。 |
| 倾转与腿部 | 估计器保留最后实测角。倾转反馈失效或单侧跟随偏差超过 15° 持续 250 ms，空中强制降落。腿部总线按左右腿关键关节反馈及读写结果判定，持续故障触发降落。接管腿部时（`--with-leg-servos`）默认卸力坐姿待命，地面未解锁飞行时优先使用躯干内置 IMU（`/dev/i2c-5`），不插 6S 飞行套件也可按手柄 `Start` 或网页「坐姿自主起立」经 `sit-to-stand.onnx` 自主撑起并平滑交接至负重站姿/行走（含倾倒 `limp_fall` 与 ≥62°C 过温自动卸力保护）。 |
| 高度或通信中断 | 读取失败的周期不融合缓存、不首次给油。空中姿态可测时，测距连续失效 3 个控制周期，主机停止发送飞行指令。工作高度内光流失效时，悬停模式先保持水平，持续 0.5 s 后由主机强制降落，期间没有水平位置修正，会随气流漂移；悬停模式的各类主机降落过程中，摇杆仍可前后、左右平移和转向，离地约 10 cm 以下逐渐失效（倾转舵机故障、遥控或网页断联触发的降落除外）；其他模式仍按 3 个控制周期交给 F405。主机 100 ms 未获遥测也停止发令。F405 150 ms 未收到新指令就本地接管。 |
| 失去操作端 | 手柄断开或主控网页失去心跳，在地面撤销使能，在空中请求强制降落。网页急停等待新的 IDLE / LOCKED 回报；未确认时保留告警，使用独立遥控联锁，远离涵道。 |

[手柄驱动](wonderduck_flight/hw_wonderduck.py)按 Linux 报告的轴与按键识别布局。通用蓝牙 PS3 的扳机按数字键读取。连接后先回中，初始化事件不触发动作。左右肩键同时按下为软件急停。使用不同手柄前应在推进隔离下核对映射。

空中为美国手布局，油门仍用扳机：

| 手柄 | 空中动作 |
|---|---|
| R2 / L2 | 上升 / 下降 |
| 左杆 左右 | 左转 / 右转 |
| 左杆 上下 | 不接功能 |
| 右杆 上下 | 前进 / 后退 |
| 右杆 左右 | 左移 / 右移 |
| ○ | 自动降落 |
| L1 + R1 | 急停 |

室外抛飞接管在室内模式下禁用。所需脚底净空包含失重检测延迟、一个采样周期、92 ms 响应假设下的起转与制动距离及末段余量。接管时优先制动，再逐步回到目标高度。网页上限仅约束接管后的高度目标。该功能只作离线验证。

## 网页控制与重启

页面操纵帧包含本次页面单调递增的序号和最近收到的飞控遥测时间。后台拒绝逆序、超出 350 ms 时限以及上次解锁周期的输入。急停立即冻结本页操纵和心跳，单次请求限时 250 ms，最多发送三次。未收到停机确认时保留告警。失去网页心跳约 0.70 s 后，地面撤销使能，空中请求强制降落。断网降落不等同于急停。

若 F405 仍在 Flight ACTIVE 或 FAILSAFE，关闭服务只释放连接，新进程在收到 IDLE 或 LOCKED 之前保持只读监测，显式急停仍可用。确认停机后才能再次解锁。无遥控台架固件及飞行固件必须与本版主机配套更新。

## 实机边界

[QS8-S 主口](https://www.qs-connectors.com/product-page/qs8-s-110a-anti-spark-battery-connector-500v-dc-gold-pin-pa66-ul94-v0-plug)额定 110 A。两路 [XT60](https://www.china-amass.net/xt60-f-product/) 参考额定各 35 A。22.2 V 等推悬停估算每路 39.3–41.8 A，满电 95% 估算合计 121 A，另有控制支路。未通过带载验收。

第三路接低流端子组。沿用库存 WAGO 221-413 四只，正一只、负三只。压接端头与线径和接线口须匹配，细绞线下限为 0.14 mm²。见[接线图](../../tutorial/wonderduck_6s_wiring_diagram.html#fl_wago)。

[好盈 Skywalker 80A V2](https://www.hobbywing.com/products/skywalker-v2) 标准版输入无插头，三相为 4.0 mm 母。若涵道为 3.5 mm 公，使用 4.0 mm 公转 3.5 mm 母。电调信号线仅接 PWM 和地，红线和反推黄线分别绝缘。两侧电调油门行程需在装机前按[厂家说明](https://www.hobbywing.com/en/uploads/file/20250930/64b726be7a56c9f415385f77683cdc46.pdf)单独确认，和推力标定分开。

内置推力曲线为估算。实装左右推力、响应时间、受载倾转、低压与遥控停机均需独立实测。现有台架的电池接头和保险规格不支持直接据此进行双涵道带载验证。离线回归见飞控闭环及[控制器测试](tests/test_control_margin.py)。
