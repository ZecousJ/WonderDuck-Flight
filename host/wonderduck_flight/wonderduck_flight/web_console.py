"""Zero-dependency RK3566 Web Flight Console (50 Hz RT control loop + HTTP/SSE server).

Runs natively on WonderDuck RK3566 (Ubuntu 20.04 / Python 3.8+) with only the Python
standard library and NumPy. Reuses the exact same `WonderDuckFlightController`,
`FlightStateEstimator`, `ThrustCalibration`, `ArmSupervisor`, and `ArmTakeoffInterlock`
as `wonderduck_flight.cli`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from typing import Any
from urllib.parse import urlparse
import numpy as np

from .cli import (
    ArmSupervisor,
    ArmTakeoffInterlock,
    TLM_LINK_LOST_S,
    TLM_MAX_AGE_S,
    TOF_ARM_MAX_AGE_S,
    flight_tof_arm_gate,
    imu_sign_check,
    leg_feedback_ok,
    takeoff_level,
    tilt_at_target,
    tilt_centered,
)
from .constants import (
    CRIT_VBAT_V,
    CTRL_DT,
    DEFAULT_FC_TRANSPORT,
    DEFAULT_FC_USB_PORT,
    DEFAULT_JOYSTICK_DEV,
    DEFAULT_IMU_I2C_ADDR,
    DEFAULT_IMU_I2C_BUS,
    DEFAULT_PICO_I2C_ADDR,
    DEFAULT_PICO_I2C_BUS,
    DEFAULT_SERVO_PORT,
    GRAVITY,
    HOME_POSE_14,
    HOME_POSE_15,
    JOINT_LIMITS_15,
    LOW_VBAT_V,
    MAX_TAKEOFF_TILT_DEG,
    MIN_FLIGHT_VBAT_V,
    TRUNK_TO_FOOT_Z_M,
    MTF02P_MOUNT_OFFSET_X_M,
    MTF02P_MOUNT_OFFSET_Z_M,
    ROBOT_MASS_KG,
    load_airframe_defaults,
)
from .controller import MIN_FLIGHT_TWR, AutoTrimState, WonderDuckFlightController
from .estimator import FlightStateEstimator
from .hw_wonderduck import FlightCommandInput, GamepadInput, HxServoBus, TrunkI2cImu, TrunkImuSample
from .pico_i2c import (
    LinuxI2CTransport,
    LinuxUsbCdcTransport,
    MAX_TILT_NEUTRAL_OFFSET_DEG,
    MockPicoTransport,
    PicoFlightLink,
    PicoFault,
    PicoMode,
    PicoPhase,
    PicoTelemetry,
    load_servo_neutral_deg,
    quantize_flight_throttle_cap,
    save_servo_neutral_deg,
)
from .thrust_cal import SpoolObserver, ThrustCalibration

STATIC_DIR = Path(__file__).resolve().parent / "web_static"

# Hard backend safety ceilings
BENCH_MAX_THR_WEB = 0.0
BENCH_MAX_TILT_DEG = 70.0      # +/-70 deg in BenchSafe (15 deg margin inside ~85 deg bracket collision)
BENCH_SWEEP = ((45.0, 45.0, 0.7), (-45.0, -45.0, 0.8), (45.0, -45.0, 0.7), (0.0, 0.0, 0.6))
CONTROL_LEASE_S = 0.35         # deadman release timeout for hold-to-climb/move buttons
HEARTBEAT_TIMEOUT_S = 0.70     # browser disconnect watchdog while armed/airborne
MAX_ARM_TILT_DEG = 20.0        # refuse FLIGHT arming if tilted > 20 deg
TAKEOFF_PULSE_S = 0.28         # short synthetic up pulse for one-click takeoff
IDLE_SPIN_THROTTLE = 0.18      # 18% gentle idle spin (~0.28 N/motor, <3% body weight) above 15% ESC deadzone


def _quat_to_euler_deg(q: np.ndarray) -> tuple[float, float, float]:
    """Convert [w, x, y, z] quaternion to intrinsic ZYX (roll, pitch, yaw) in degrees."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi * 0.5, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _accel_to_rp_deg(accel: tuple[float, float, float]) -> tuple[float, float]:
    """Compute static roll/pitch (deg) directly from FLU accelerometer specific force."""
    ax, ay, az = float(accel[0]), float(accel[1]), float(accel[2])
    roll = math.degrees(math.atan2(ay, az))
    pitch = math.degrees(math.atan2(-ax, math.hypot(ay, az)))
    return roll, pitch


@dataclass
class WebConsoleConfig:
    assets_dir: Path
    transport: str = DEFAULT_FC_TRANSPORT
    usb_port: str = DEFAULT_FC_USB_PORT
    i2c_bus: int = DEFAULT_PICO_I2C_BUS
    i2c_addr: int = DEFAULT_PICO_I2C_ADDR
    sim: bool = False
    host: str = "0.0.0.0"
    port: int = 8095
    mass_kg: float | None = None
    max_throttle: float = 0.95
    tethered_max_z_m: float = 0.25
    thrust_lut: str | None = None
    auto_trim_file: str | None = "auto_trim.json"
    servo_neutral_file: str | None = None
    servo_port: str = DEFAULT_SERVO_PORT
    imu_bus: int = DEFAULT_IMU_I2C_BUS
    imu_addr: int = DEFAULT_IMU_I2C_ADDR
    use_leg_servos: bool = False
    enable_flips: bool = False
    hover_only: bool = False
    joystick: str = DEFAULT_JOYSTICK_DEV
    wait_usb: bool = False
    start_mode: str = "bench_safe"
    indoor_safe_mode: bool = True
    indoor_tilt_cutoff_deg: float = 55.0
    toss_to_hover: bool = False
    toss_delay_ms: int = 240
    toss_min_tof_m: float = 0.60
    # T7 real-hardware MTF-02P optical-flow calibration (mounted FRD rotated 90 deg CW under
    # 03_battery_shelf, MSP v2 scale ~1.65x; measured corr(fx,gx)=-0.935, corr(fy,gy)=+0.867).
    flow_swap_xy: bool = True
    # Forward is higher than the gyro-derived 1.65: the 065055/063448 videos (380 mm motor spacing) and the
    # accelerometer both give 2.2-2.8, i.e. 1.65 hid about a third of the backward drift.
    flow_axis_sign: tuple[float, float] = (-2.3, -1.65)  # (forward, left)
    flow_max_weight: float = 0.28
    flow_gyro_gate_rad_s: float = 0.85


class _SystemdHelper:
    """Whitelisted read/control helper for stock WonderDuck `robotd.service`.

    Polls `systemctl is-active robotd` on a low-frequency background daemon thread so
    the 50 Hz flight control loop NEVER forks a subprocess or stalls under `_lock`.
    """

    def __init__(self, sim: bool = False) -> None:
        self.sim = sim
        self._sim_active = False
        self._cached_state = "inactive" if sim else "unknown"
        self._poll_stop = threading.Event()
        self._poll_thread: threading.Thread | None = None

    def _poll_once(self) -> str:
        if self.sim:
            self._cached_state = "active" if self._sim_active else "inactive"
            return self._cached_state
        try:
            res = subprocess.run(
                ["systemctl", "is-active", "robotd"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
                check=False,
            )
            out = (res.stdout or "").strip()
            self._cached_state = out if out else "unknown"
        except Exception:
            self._cached_state = "unavailable"
        return self._cached_state

    def start_polling(self) -> None:
        if self.sim or (self._poll_thread is not None and self._poll_thread.is_alive()):
            return
        self._poll_stop.clear()

        def _worker() -> None:
            while not self._poll_stop.is_set():
                self._poll_once()
                self._poll_stop.wait(2.5)

        self._poll_thread = threading.Thread(target=_worker, name="wd-robotd-poll", daemon=True)
        self._poll_thread.start()

    def stop_polling(self) -> None:
        self._poll_stop.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=0.5)
            self._poll_thread = None

    def status(self, force: bool = False) -> str:
        if self.sim:
            return "active" if self._sim_active else "inactive"
        if force:
            return self._poll_once()
        return self._cached_state

    def set_running(self, start: bool) -> tuple[bool, str]:
        if self.sim:
            self._sim_active = bool(start)
            return True, f"sim robotd -> {'active' if start else 'inactive'}"
        action = "start" if start else "stop"
        for cmd in (["systemctl", action, "robotd"], ["sudo", "-n", "systemctl", action, "robotd"]):
            try:
                res = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if res.returncode == 0:
                    st = self.status(force=True)
                    return True, f"robotd {action} ok (state={st})"
                err = (res.stderr or res.stdout or "").strip()
            except Exception as exc:
                err = str(exc)
        return False, f"无法{('启动' if start else '停止')} robotd（需要 root 或 sudo 免密）: {err}"


class _FlightBlackboxLogger:
    """50 Hz flight blackbox CSV recorder (pre-trigger 0.5s + full flight + post-stop 0.5s tail).

    Designed to run AFTER the F405 USB/I2C command write each tick so disk I/O never delays
    real-time actuator commands, while flushing every 0.1 s and fsyncing on disarm/kill so
    sudden battery disconnect right after a crash still preserves every frame.
    """

    HEADER = (
        "t_s,dt_ms,fc_mode,fc_phase,fc_fault,ctrl_phase,ctrl_submode,arm_req,killed,kill_reason,"
        "vbat_v,tof_mm,tof_ok,baro_m,flow_vx,flow_vy,flow_q,flow_ok,"
        "ax,ay,az,gx,gy,gz,roll_deg,pitch_deg,yaw_deg,z_est,z_tgt,vx,vy,vz,clr_m,"
        "in_up,in_down,in_vx,in_strafe,in_wz,"
        "cmd_fL_n,cmd_fR_n,cmd_thrL_pct,cmd_thrR_pct,cmd_tiltL_deg,cmd_tiltR_deg,"
        "meas_tiltL_deg,meas_tiltR_deg,srvL_ok,srvR_ok\n"
    )

    def __init__(self, log_dir: Path | None, max_files: int = 40) -> None:
        self.log_dir = log_dir
        self.max_files = max(5, int(max_files))
        self._pre: deque[str] = deque(maxlen=25)
        self._fp = None
        self._path: Path | None = None
        self._t0: float = 0.0
        self._ticks_since_flush: int = 0
        self._tail_remaining: int = 0
        self.last_file: str = ""

    def _prune(self) -> None:
        if self.log_dir is None:
            return
        try:
            files = sorted(self.log_dir.glob("flight_*.csv"))
            for old in files[: max(0, len(files) - self.max_files)]:
                old.unlink()
        except OSError:
            pass

    def _open_new(self, now: float) -> None:
        if self.log_dir is None:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            path = self.log_dir / f"flight_{ts}.csv"
            if path.exists():
                path = self.log_dir / f"flight_{ts}_{int((now % 1.0) * 1000):03d}.csv"
            fp = path.open("w", encoding="utf-8", buffering=4096)
            fp.write(self.HEADER)
            for row in self._pre:
                fp.write(row)
            self._pre.clear()
            fp.flush()
            self._fp = fp
            self._path = path
            self._t0 = now
            self._ticks_since_flush = 0
            self.last_file = str(path)
            self._prune()
        except OSError:
            self._fp = None
            self._path = None

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
                os.fsync(self._fp.fileno())
            except OSError:
                pass
            try:
                self._fp.close()
            except OSError:
                pass
            self._fp = None
            self._path = None
        self._tail_remaining = 0

    def record(self, active: bool, force_flush: bool, now: float, row_str: str) -> None:
        if self.log_dir is None:
            return
        if active:
            if self._fp is None:
                self._open_new(now)
            self._tail_remaining = 25
            if self._fp is not None:
                try:
                    self._fp.write(row_str)
                    self._ticks_since_flush += 1
                    if force_flush or self._ticks_since_flush >= 5:
                        self._fp.flush()
                        if force_flush:
                            os.fsync(self._fp.fileno())
                        self._ticks_since_flush = 0
                except OSError:
                    self.close()
        elif self._fp is not None:
            try:
                self._fp.write(row_str)
                self._fp.flush()
            except OSError:
                self.close()
                return
            self._tail_remaining -= 1
            if self._tail_remaining <= 0:
                self.close()
        else:
            self._pre.append(row_str)


class FlightWebRuntime:
    """Thread-safe 50 Hz flight/bench controller backing the HTTP/SSE web console."""

    def __init__(self, cfg: WebConsoleConfig, transport=None) -> None:
        self.cfg = cfg
        if cfg.hover_only and cfg.indoor_tilt_cutoff_deg == 55.0:
            cfg.indoor_tilt_cutoff_deg = 35.0
        if cfg.sim:
            cfg.auto_trim_file = None
            cfg.servo_neutral_file = None
        elif cfg.servo_neutral_file is None:
            if cfg.auto_trim_file:
                cfg.servo_neutral_file = str(Path(cfg.auto_trim_file).with_name("servo_neutral.json"))
            else:
                cfg.servo_neutral_file = "servo_neutral.json"
        self._lock = threading.RLock()
        self._pico_lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._usb_waiting = False
        self._last_usb_probe_s = 0.0
        self._usb_err_streak = 0
        if transport is None:
            if cfg.sim:
                transport = MockPicoTransport()
                transport.tof_mm = round(1000 * (TRUNK_TO_FOOT_Z_M + MTF02P_MOUNT_OFFSET_Z_M))
            elif cfg.transport == "usb":
                try:
                    transport = LinuxUsbCdcTransport(cfg.usb_port)
                except (FileNotFoundError, OSError):
                    if not cfg.wait_usb:
                        raise
                    transport = None
                    self._usb_waiting = True
            else:
                transport = LinuxI2CTransport(cfg.i2c_bus)
        init_max_thr = quantize_flight_throttle_cap(cfg.max_throttle)
        init_neutral_l, init_neutral_r = 0.0, 0.0
        if cfg.servo_neutral_file and Path(cfg.servo_neutral_file).exists():
            try:
                init_neutral_l, init_neutral_r = load_servo_neutral_deg(cfg.servo_neutral_file)
            except Exception:
                init_neutral_l, init_neutral_r = 0.0, 0.0
        self._init_neutral_deg = (init_neutral_l, init_neutral_r)
        self.pico = PicoFlightLink(
            transport if transport is not None else MockPicoTransport(),
            addr=cfg.i2c_addr,
            max_throttle_cap=init_max_thr,
            tilt_offset_l_deg=init_neutral_l,
            tilt_offset_r_deg=init_neutral_r,
        )
        if self._usb_waiting:
            self.pico.last_telemetry = None
        if cfg.sim:
            self._link_label = "SIM 仿真"
        elif self._usb_waiting:
            self._link_label = "USB 等待飞控上电 (/dev/ttyACM*)"
        elif cfg.transport == "usb":
            self._link_label = f"USB {getattr(transport, 'path', cfg.usb_port)}"
        else:
            self._link_label = f"/dev/i2c-{cfg.i2c_bus} 0x{cfg.i2c_addr:02x}"
        default_mass_kg, _default_peak_n, default_tau_s = load_airframe_defaults(cfg.assets_dir)
        if cfg.mass_kg is None:
            cfg.mass_kg = default_mass_kg
        bundled_lut = Path(cfg.assets_dir) / "thrust_cal.json"
        if cfg.thrust_lut:
            self.cal = ThrustCalibration.load(cfg.thrust_lut)
        elif bundled_lut.exists():
            self.cal = ThrustCalibration.load(bundled_lut)
        else:
            self.cal = ThrustCalibration.twin7_21700()
        self.spool = SpoolObserver(tau_s=default_tau_s)
        self.estimator = FlightStateEstimator(
            flow_axis_sign=(1.0, 1.0) if cfg.sim else cfg.flow_axis_sign,
            flow_swap_xy=False if cfg.sim else cfg.flow_swap_xy,
            flow_max_weight=0.65 if cfg.sim else cfg.flow_max_weight,
            flow_gyro_gate_rad_s=0.0 if cfg.sim else cfg.flow_gyro_gate_rad_s,
            use_baro=not cfg.indoor_safe_mode,
        )
        self.peak_thr = min(init_max_thr, self.cal.max_calibrated_throttle)

        init_trim = AutoTrimState()
        if cfg.auto_trim_file and Path(cfg.auto_trim_file).exists():
            try:
                init_trim = AutoTrimState.load(cfg.auto_trim_file)
            except Exception:
                init_trim = AutoTrimState()

        self.controller = WonderDuckFlightController(
            assets_dir=cfg.assets_dir,
            load_ground_onnx=cfg.use_leg_servos,
            peak_thrust_n=max(2.0, self.cal.max_available_force(self.peak_thr)),
            robot_mass_kg=cfg.mass_kg,
            enable_flips=cfg.enable_flips,
            hover_only=cfg.hover_only,
            tethered_max_z_m=cfg.tethered_max_z_m,
            enable_auto_trim=True,
            initial_auto_trim=init_trim,
            indoor_safe_mode=cfg.indoor_safe_mode,
            indoor_tilt_cutoff_deg=cfg.indoor_tilt_cutoff_deg,
            toss_to_hover=cfg.toss_to_hover and not cfg.indoor_safe_mode,
            toss_delay_ms=cfg.toss_delay_ms,
            toss_min_tof_m=cfg.toss_min_tof_m,
        )

        self.servos: HxServoBus | None = None
        self.leg_servo_status = "disabled"
        self._leg_mode = "limp"  # "limp" -> "sit_to_stand" | "homing" -> "policy"
        self._homing_start_s = 0.0
        self._homing_duration_s = 1.5
        self._homing_start_q = HOME_POSE_14.copy()
        self._sit_started_s = 0.0
        self._sit_fall_ticks = 0
        self._fall_tilt_ticks = 0
        self._last_joints_14 = HOME_POSE_14.copy()
        self._leg_max_temp_c = 0.0
        self._leg_temp_tick = 0
        self._legs_ready = False
        self._servo_err_streak = 0
        self._servo_fault_autoland = False
        self._servo_fault_logged = False
        self._trunk_imu: TrunkI2cImu | None = None
        self._trunk_imu_err_streak = 0
        self._last_trunk_imu: TrunkImuSample | None = None
        self._estop_unconfirmed = False
        self._estop_error = ""
        self._estop_issued_at_s = 0.0
        if cfg.use_leg_servos and not cfg.sim:
            try:
                self._trunk_imu = TrunkI2cImu(cfg.imu_bus, cfg.imu_addr)
            except Exception:
                self._trunk_imu = None
            attach_legs = True
            if not self._usb_waiting:
                try:
                    if self.pico.read_telemetry().flight_in_progress:
                        self.leg_servo_status = "detached (F405 in flight)"
                        attach_legs = False
                except (ValueError, OSError):
                    pass
            if attach_legs:
                self._try_attach_leg_servos()

        # Head-only level-gaze hold (IDs 30..34 ONLY, legs stay completely untouched/torque-off)
        # Active automatically in pure-hover mode (when full leg bus is not owned by FlightWebRuntime).
        self._head_bus: HxServoBus | None = None
        self._head_hold_active = False
        self._head_overtemp_lock = False
        self._head_ramp_start_s = 0.0
        self._head_ramp_dur_s = 0.8
        self._head_ramp_q0 = HOME_POSE_15[5:10].copy()
        self._head_target_q5 = HOME_POSE_15[5:10].copy()  # neck +23.55°, head +20.04°, yaw/roll/mouth 0° = level gaze
        self._head_temp_check_tick = 0
        self._head_max_temp_c = 0.0
        self._body_vbat_v: float | None = None
        self._body_vbat_poll_tick = 0
        if not cfg.use_leg_servos and not cfg.sim:
            try:
                hb = HxServoBus(cfg.servo_port)
                hb.set_head_torque(False)
                try:
                    hb.read_head_feedback()
                    self._body_vbat_v = hb.last_head_vbat_v
                except Exception:
                    pass
                self._head_bus = hb
            except Exception:
                self._head_bus = None

        self.robotd = _SystemdHelper(sim=cfg.sim)
        self.gamepad: GamepadInput | None = None if cfg.sim else GamepadInput(
            cfg.joystick, hover_only=cfg.hover_only
        )
        self._gamepad_fault_autoland = False
        self.arm = ArmSupervisor()
        self.takeoff_gate = ArmTakeoffInterlock()

        # Mode & dynamic safety settings (only edited under self._lock)
        self.pico_mode = PicoMode.FLIGHT if str(cfg.start_mode).lower() == "flight" else PicoMode.BENCH_SAFE
        self.tethered_max_z_m = float(cfg.tethered_max_z_m)
        self.max_throttle = init_max_thr
        self.indoor_safe_mode = bool(cfg.indoor_safe_mode)
        self.indoor_tilt_cutoff_deg = float(max(30.0, min(75.0, cfg.indoor_tilt_cutoff_deg)))
        self.toss_to_hover = bool(cfg.toss_to_hover) and not self.indoor_safe_mode
        self.toss_delay_ms = int(max(120, min(350, cfg.toss_delay_ms)))
        self.toss_min_tof_m = float(max(0.35, cfg.toss_min_tof_m))
        self.allow_no_tof = False
        self.allow_no_vbat = False
        self.allow_partial_servos = False

        # Pilot lease & heartbeat
        self.active_client_id: str | None = None
        self._arm_started_s = 0.0
        self._control_seq = 0
        self.last_heartbeat_s: float = 0.0
        self._heartbeat_tripped = False
        self._arming_started_s: float | None = None

        # Live flight control inputs (with deadman expiration)
        self._ctrl_up = 0.0
        self._ctrl_down = 0.0
        self._ctrl_vx = 0.0
        self._ctrl_strafe = 0.0
        self._ctrl_wz = 0.0
        self._ctrl_expires_s = 0.0
        self._takeoff_pulse_until_s = 0.0
        self._pending_autoland = False
        self._idle_spin_active = False
        self._idle_spin_warn_s = 0.0
        self._takeoff_ramp_start_s = -10.0
        self._prev_ctrl_phase = "ground"

        # BenchSafe controls (tilt and automated sweep)
        self._bench_tilt_l_deg = 0.0
        self._bench_tilt_r_deg = 0.0
        self._bench_out_l_deg = 0.0
        self._bench_out_r_deg = 0.0
        self._bench_sweep_start_s: float | None = None
        self._bench_sweep_stage = 0

        # Telemetry & ring buffers
        self._last_tilt_cmd = (0.0, 0.0)
        self._last_thr_cmd = (0.0, 0.0)
        self._last_force_cmd = (0.0, 0.0)
        self._last_tof_valid_s = -1e9
        self._read_ok = False
        self._i2c_errors = 0
        self._tick_count = 0
        self._loop_hz = 0.0
        self._loop_ms = deque(maxlen=500)
        self._previous_tick = None
        self._hz_window_t0 = time.monotonic()
        self._hz_window_ticks = 0
        self._recent_tlm: deque[PicoTelemetry] = deque(maxlen=40)
        self._events: deque[dict[str, Any]] = deque(maxlen=60)
        bb_dir = (
            None
            if cfg.sim
            else (
                Path(cfg.auto_trim_file).resolve().parent / "logs"
                if cfg.auto_trim_file
                else Path("/opt/robot/flight/logs")
            )
        )
        self._blackbox = _FlightBlackboxLogger(bb_dir)
        self._imu_checks: dict[str, dict[str, Any]] = {}
        self._snapshot: dict[str, Any] = {}
        self._snapshot_bytes: bytes = b"{}"

        self._log("info", f"网页飞行上位机已启动（{self._link_label}）")
        if init_neutral_l != 0.0 or init_neutral_r != 0.0:
            self._log(
                "info",
                f"已加载舵机中位偏置: L={init_neutral_l:+.1f}°, R={init_neutral_r:+.1f}° ({cfg.servo_neutral_file})",
            )
        self._refresh_snapshot_locked(None, None, time.monotonic())

    def _try_attach_leg_servos(self) -> None:
        """Attach /dev/ttyS3 in SAFE LIMP (torque OFF) mode — NEVER energize or kick legs on connect!"""
        try:
            bus = HxServoBus(self.cfg.servo_port)
            bus.set_torque(False)
            bus.configure_motion_registers()
            bus.set_position_p_gain(15)
            self.servos = bus
            self._leg_mode = "limp"
            self._fall_tilt_ticks = 0
            self.leg_servo_status = "attached (limp - press Start to stand)"
            self._log("info", "腿部总线已挂载（卸力待命，P=15）；机身放平后按手柄 Start 平滑起立")
        except Exception as exc:
            self.servos = None
            self._leg_mode = "limp"
            self.leg_servo_status = f"detached ({exc})"

    def _set_legs_limp_locked(self, reason: str) -> None:
        if self.servos is not None:
            try:
                self.servos.set_torque(False)
            except Exception:
                pass
        if self._leg_mode != "limp":
            self._leg_mode = "limp"
            self._fall_tilt_ticks = 0
            self.leg_servo_status = "attached (limp - press Start to stand)"
            self._log("warn", reason)

    def _step_head_hold_locked(self, want_hold: bool, now: float) -> None:
        """Smoothly hold neck/head/mouth (IDs 30..34 ONLY) at level gaze when armed; release when disarmed."""
        hb = self._head_bus
        if hb is None or self.servos is not None:
            return
        if not want_hold:
            self._head_overtemp_lock = False
            if self._head_hold_active:
                try:
                    hb.set_head_torque(False)
                except Exception:
                    pass
                self._head_hold_active = False
            self._body_vbat_poll_tick += 1
            if self._body_vbat_poll_tick >= 100:  # 0.5 Hz body 2S battery poll while idle
                self._body_vbat_poll_tick = 0
                try:
                    hb.read_head_feedback()
                    if hb.last_head_vbat_v is not None:
                        self._body_vbat_v = hb.last_head_vbat_v
                except Exception:
                    pass
            return
        if self._head_overtemp_lock:
            return
        if not self._head_hold_active:
            try:
                pos5, temps5, ok5 = hb.read_head_feedback()
                if hb.last_head_vbat_v is not None:
                    self._body_vbat_v = hb.last_head_vbat_v
                max_t = float(np.max(temps5[ok5])) if bool(np.any(ok5)) else 0.0
                self._head_max_temp_c = max_t
                if max_t >= 58.0:
                    self._head_overtemp_lock = True
                    self._log("warn", f"头部舵机温度过高 ({max_t:.0f}°C)，跳过平视锁定保护舵机")
                    return
                lo5 = JOINT_LIMITS_15[5:10, 0]
                hi5 = JOINT_LIMITS_15[5:10, 1]
                self._head_ramp_q0 = np.clip(pos5, lo5, hi5)
                self._head_ramp_start_s = now
                self._head_temp_check_tick = 0
                hb.configure_head_motion(kp=12)
                hb.write_head_targets_5(self._head_ramp_q0)
                hb.set_head_torque(True)
                self._head_hold_active = True
                self._log("info", "头部已平滑锁定至平视姿态（仅 ID 30–34，P=12，双腿保持卸力）")
            except Exception as exc:
                self._log("warn", f"头部平视锁定失败（不影响飞行）: {exc}")
                return
        # Cosine ease-in-out ramp over 0.8s from current pose to level HOME gaze
        frac = min(1.0, max(0.0, (now - self._head_ramp_start_s) / self._head_ramp_dur_s))
        alpha = 0.5 * (1.0 - math.cos(math.pi * frac))
        q5 = self._head_ramp_q0 + alpha * (self._head_target_q5 - self._head_ramp_q0)
        try:
            hb.write_head_targets_5(q5)
        except Exception:
            pass
        self._head_temp_check_tick += 1
        if self._head_temp_check_tick >= 25:  # 2 Hz thermal guard
            self._head_temp_check_tick = 0
            try:
                _pos5, temps5, ok5 = hb.read_head_feedback()
                if hb.last_head_vbat_v is not None:
                    self._body_vbat_v = hb.last_head_vbat_v
                max_t = float(np.max(temps5[ok5])) if bool(np.any(ok5)) else 0.0
                self._head_max_temp_c = max_t
                if max_t >= 58.0:
                    hb.set_head_torque(False)
                    self._head_hold_active = False
                    self._head_overtemp_lock = True
                    self._log("warn", f"头部舵机温度达 {max_t:.0f}°C，已自动卸力防过热")
            except Exception:
                pass

    def _begin_soft_homing_locked(
        self,
        tlm: PicoTelemetry | None,
        now: float,
        *,
        prefer_homing: bool = False,
    ) -> tuple[bool, str]:
        if self.servos is None:
            return False, "腿部串口未连接"
        # Prefer body built-in IMU (/dev/i2c-5) on the ground, with F405 BMI088 fallback
        ti = self._last_trunk_imu
        if ti is not None:
            roll_deg, flu_pitch_deg, _ = _quat_to_euler_deg(ti.quat)
            pitch_deg = -flu_pitch_deg
        elif tlm is not None and self._read_ok and tlm.imu_ok:
            roll_deg, flu_pitch_deg = _accel_to_rp_deg(tlm.accel_mps2)
            pitch_deg = -flu_pitch_deg
        else:
            return False, "未收到有效本体 IMU (/dev/i2c-5) 或飞控 IMU，禁止腿部上力起立"

        if self._leg_max_temp_c >= 60.0:
            msg = f"舵机温度过高 ({self._leg_max_temp_c:.0f}°C ≥ 60°C)，请先冷却后再起立"
            self._log("warn", msg)
            return False, msg

        use_sit_rl = (not prefer_homing) and self.controller.has_sit_to_stand()
        max_r = 35.0 if use_sit_rl else 25.0
        max_p = 45.0 if use_sit_rl else 25.0
        if abs(roll_deg) > max_r or abs(pitch_deg) > max_p:
            msg = f"机身倾角过大（R={roll_deg:+.1f}°, P={pitch_deg:+.1f}°，需 |R|≤{max_r:.0f}° 且 |P|≤{max_p:.0f}°），拒绝起立"
            self._log("warn", msg)
            return False, msg
        try:
            self.servos.configure_motion_registers()
            self.servos.set_position_p_gain(15)
            self.servos.set_torque(True)
        except Exception as exc:
            msg = f"腿部上力失败: {exc}"
            self._log("err", msg)
            return False, msg
        self._fall_tilt_ticks = 0
        self._sit_fall_ticks = 0
        if use_sit_rl:
            self.controller.begin_sit_to_stand(self._last_joints_14)
            self._sit_started_s = now
            self._leg_mode = "sit_to_stand"
            self.leg_servo_status = "sit-to-stand (坐姿自主起立中)"
            self._log("ok", "启动纯双腿坐姿自主起立（P=15，不开桨），站稳后自动切入平衡与行走")
            return True, "ok"
        if not prefer_homing and not self.controller.has_sit_to_stand():
            self._log("warn", "未检测到 sit-to-stand.onnx 模型，自动回退至 1.5s 柔和回中站姿（建议轻扶防倾倒）")
        self._homing_start_q = self._last_joints_14.copy()
        self._homing_start_s = now
        self._leg_mode = "homing"
        self.leg_servo_status = "homing (1.5s 柔和回负重站姿)"
        self._log("ok", "开始 1.5s 柔和回 2.15kg 负重站姿 standSpawn（P=15），请轻扶机身防倾倒")
        return True, "ok"

    def _step_ground_legs_locked(
        self,
        st,
        joints_14: np.ndarray,
        joint_vel_14: np.ndarray,
        policy_targets_14: np.ndarray | None,
        now: float,
    ) -> tuple[bool, str]:
        """Step leg servos across sit_to_stand / homing / policy with limp_fall & thermal safety."""
        if self.servos is None or self.controller.killed or self._leg_mode == "limp":
            return False, ""
        # Thermal guard while disarmed on ground
        if self.controller.phase == "ground" and not self.arm.requested and self._leg_max_temp_c >= 62.0:
            self._set_legs_limp_locked(f"检测到腿/头舵机温度达 {self._leg_max_temp_c:.0f}°C，已自动卸力防过热")
            return False, ""

        up_z = float(st.rotmat[8])
        if self._leg_mode == "sit_to_stand":
            if up_z < 0.40:
                self._sit_fall_ticks += 1
                if self._sit_fall_ticks >= 12:
                    self._set_legs_limp_locked("坐姿起立过程中检测到机身倾翻 (>66°)，已触发自动卸力保护")
                    return False, ""
            else:
                self._sit_fall_ticks = 0
            if (now - self._sit_started_s) > 5.5:
                self._set_legs_limp_locked("坐姿起立超时 (5.5s 未进入稳定站立)，已自动卸力保护舵机")
                return False, ""
            q_cmd, ready = self.controller.step_sit_to_stand(st, joints_14, joint_vel_14)
            try:
                self.servos.write_targets_14(q_cmd)
            except Exception as exc:
                return True, f"起立下发异常: {exc}"
            if ready:
                self.controller.finish_sit_to_stand_handoff()
                self._leg_mode = "policy"
                self._fall_tilt_ticks = 0
                self.leg_servo_status = "standing / policy active"
                self._log("ok", "坐姿自主起立完成！已 0.4s 平滑交接至地面站立/行走策略")
            return False, ""

        if self._leg_mode == "homing":
            target_stand = self.controller.stand_spawn_joints_14
            frac = min(1.0, max(0.0, (now - self._homing_start_s) / self._homing_duration_s))
            alpha = 0.5 * (1.0 - math.cos(math.pi * frac))
            q_cmd = self._homing_start_q + alpha * (target_stand - self._homing_start_q)
            try:
                self.servos.write_targets_14(q_cmd)
            except Exception as exc:
                return True, f"回中下发异常: {exc}"
            if frac >= 1.0:
                self.controller.finish_sit_to_stand_handoff(
                    blend_from_q14=target_stand,
                    last_action_offset_14=self.controller.stand_spawn_prev_14,
                )
                self._leg_mode = "policy"
                self._fall_tilt_ticks = 0
                self.leg_servo_status = "standing / policy active"
                self._log("ok", "已平稳回到 2.15kg 负重站姿，地面平衡/行走策略已启用")
            return False, ""

        if self._leg_mode == "policy":
            # Stock robotd limp_fall safety: on ground while disarmed, relax legs if fallen (>45 deg for 0.2s)
            if self.controller.phase == "ground" and not self.arm.requested and up_z < 0.707:
                self._fall_tilt_ticks += 1
                if self._fall_tilt_ticks >= 10:
                    self._set_legs_limp_locked("检测到机身倾倒 (>45°)，已触发 limp_fall 腿部自动卸力保护")
                    return False, ""
            else:
                self._fall_tilt_ticks = 0
            if policy_targets_14 is not None:
                try:
                    self.servos.write_targets_14(policy_targets_14)
                except Exception as exc:
                    return True, f"下发异常: {exc}"
        return False, ""

    def _log(self, level: str, msg: str) -> None:
        if not hasattr(self, "_events"):
            return
        entry = {
            "ts": time.strftime("%H:%M:%S"),
            "level": level,
            "msg": msg,
        }
        with self._lock:
            self._events.append(entry)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.robotd.start_polling()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop_main, name="wd-flight-50hz", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self.robotd.stop_polling()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.cfg.auto_trim_file and self.controller.auto_trim.learned_ticks >= 25:
            try:
                self.controller.auto_trim.save(self.cfg.auto_trim_file)
            except Exception:
                pass
        try:
            self._blackbox.close()
        except Exception:
            pass
        try:
            self.pico.close()
        except Exception:
            pass
        if self.servos is not None:
            try:
                self.servos.close()
            except Exception:
                pass
            self.servos = None
        if self._head_bus is not None:
            try:
                self._head_bus.close(release_all_torque=False)
            except Exception:
                pass
            self._head_bus = None
        if self._trunk_imu is not None:
            try:
                self._trunk_imu.close()
            except Exception:
                pass
            self._trunk_imu = None
        if self.gamepad is not None:
            try:
                self.gamepad.close()
            except Exception:
                pass
            self.gamepad = None

    def _try_attach_usb_fc(self, now: float) -> bool:
        """Low-CPU periodic USB hot-attach when flight kit starts unpowered."""
        if (now - self._last_usb_probe_s) < 1.0:
            return False
        self._last_usb_probe_s = now
        try:
            new_tr = LinuxUsbCdcTransport(self.cfg.usb_port)
        except (FileNotFoundError, OSError):
            return False
        with self._pico_lock, self._lock:
            old_tr = self.pico.transport
            self.pico.transport = new_tr
            self.pico.last_telemetry = None
            self.pico.inherited_flight = False
            self.pico._sent_command = False
            self._usb_waiting = False
            self._usb_err_streak = 0
            self._link_label = f"USB {getattr(new_tr, 'path', self.cfg.usb_port)}"
            try:
                old_tr.close()
            except Exception:
                pass
            self._log("ok", f"已自动连接飞控 {self._link_label}")
            if self.cfg.use_leg_servos and self.servos is None:
                try:
                    if not self.pico.read_telemetry().flight_in_progress:
                        self._try_attach_leg_servos()
                except (ValueError, OSError):
                    pass
        return True

    def _loop_main(self) -> None:
        next_tick = time.monotonic()
        while not self._stop_evt.is_set():
            if self._usb_waiting:
                now = time.monotonic()
                if not self._try_attach_usb_fc(now):
                    # When legs are actively standing/rising/walking WITHOUT flight kit USB, run full 50 Hz!
                    if self.servos is not None and self._leg_mode != "limp":
                        if now < next_tick:
                            self._stop_evt.wait(next_tick - now)
                            if self._stop_evt.is_set():
                                break
                        next_tick += CTRL_DT
                        start = time.monotonic()
                        if start >= next_tick:
                            next_tick = start + CTRL_DT
                        self.step_once()
                        self._loop_ms.append((time.monotonic() - start) * 1000)
                        continue
                    # Low-CPU 10 Hz idle wait (still polls gamepad Start + body IMU + 1 Hz body voltage!)
                    self._poll_idle_ground_only(now)
                    self._stop_evt.wait(0.10)
                    next_tick = time.monotonic()
                    continue
                next_tick = time.monotonic()
            now = time.monotonic()
            if now < next_tick:
                self._stop_evt.wait(next_tick - now)
                if self._stop_evt.is_set():
                    break
            next_tick += CTRL_DT
            start = time.monotonic()
            if start >= next_tick:
                next_tick = start + CTRL_DT
            self.step_once()
            self._loop_ms.append((time.monotonic() - start) * 1000)

    def _read_trunk_imu(self) -> TrunkImuSample | None:
        if self._trunk_imu is None:
            return None
        try:
            sample = self._trunk_imu.read()
            if sample is not None:
                self._trunk_imu_err_streak = 0
                self._last_trunk_imu = sample
                return sample
            self._trunk_imu_err_streak += 1
            if self._trunk_imu_err_streak >= 5:
                self._last_trunk_imu = None
            return None
        except Exception:
            self._trunk_imu_err_streak += 1
            if self._trunk_imu_err_streak >= 5:
                self._last_trunk_imu = None
            if self._trunk_imu_err_streak >= 10:
                try:
                    self._trunk_imu.close()
                except Exception:
                    pass
                self._trunk_imu = None
                self._last_trunk_imu = None
            return None

    def _poll_idle_ground_only(self, now: float) -> None:
        """Low-CPU 10 Hz idle poll while waiting for FC USB (keeps gamepad Start, body IMU & 2S VBAT live)."""
        ti = self._read_trunk_imu()
        if self.servos is not None:
            self._body_vbat_poll_tick += 1
            if self._body_vbat_poll_tick >= 10:  # ~1 Hz
                self._body_vbat_poll_tick = 0
                try:
                    fb = self.servos.read_feedback()
                    self._last_joints_14 = fb.positions_14.copy()
                    if bool(np.any(fb.ok_mask)):
                        vv = fb.volts_15[fb.ok_mask]
                        vv = vv[vv > 3.0]
                        if vv.size > 0:
                            self._body_vbat_v = float(np.median(vv))
                        self._leg_max_temp_c = float(np.max(fb.temps_c_15[fb.ok_mask]))
                except Exception:
                    pass
        gp_cmd = self.gamepad.poll(airborne=False) if self.gamepad is not None else None
        with self._lock:
            self._loop_hz = 0.0
            if gp_cmd is not None:
                if gp_cmd.emergency_kill:
                    self.controller.killed = True
                    self.controller.kill_reason = "gamepad_estop"
                    self._set_legs_limp_locked("急停触发，腿部保持卸力")
                if gp_cmd.req_start_stand and not self.controller.killed and self._leg_mode == "limp" and self.servos is not None:
                    self._begin_soft_homing_locked(None, now)
            st = None
            if ti is not None:
                st = self.estimator.update(None, ti, (0.0, 0.0), np.zeros(2), dt=0.10, joints_14=self._last_joints_14)
            self._refresh_snapshot_locked(None, st, now)

    def _toss_clearance(self, tlm: PicoTelemetry | None) -> float:
        if tlm is None or tlm.vbat_v < MIN_FLIGHT_VBAT_V:
            return math.inf
        peak = self.cal.max_available_force(self.peak_thr, tlm.vbat_v)
        return self.controller.toss_required_clearance_m(self.toss_delay_ms, peak)

    def _toss_height_ok(self, required: float, now: float) -> bool:
        if self.estimator.foot_clearance < required:
            return False
        # Span more than the F405's 120 ms range sample lifetime before accepting a release.
        last = now
        for sample in reversed(self._recent_tlm):
            if last - sample.rx_time_s > TLM_MAX_AGE_S or not sample.tof_valid:
                return False
            if sample.tof_m - MTF02P_MOUNT_OFFSET_Z_M - TRUNK_TO_FOOT_Z_M < required:
                return False
            last = sample.rx_time_s
            if now - last >= 0.16:
                return True
        return False

    def _ground_reference_ok(self, now: float) -> bool:
        # Require more than one sensor lifetime at steady ground height.
        # In pure-hover mode (use_leg_servos=False), allow taking off from a seated upright pose
        # (tof ~20-100 mm -> trunk height ~0.045-0.145 m) instead of requiring standing HOME height.
        last = now
        heights = []
        for sample in reversed(self._recent_tlm):
            if last - sample.rx_time_s > TLM_MAX_AGE_S or not sample.tof_valid or not sample.imu_ok:
                return False
            ax, ay, az = sample.accel_mps2
            norm = math.hypot(ax, ay, az)
            if abs(norm - GRAVITY) > 0.5 or math.hypot(*sample.gyro_rad_s) > 0.16:
                return False
            height = ((sample.tof_m - MTF02P_MOUNT_OFFSET_Z_M) * az - MTF02P_MOUNT_OFFSET_X_M * ax) / norm
            heights.append(height)
            last = sample.rx_time_s
            if now - last >= 0.16:
                steady = (max(heights) - min(heights)) < 0.015
                med = float(np.median(heights))
                if self.cfg.use_leg_servos or self.servos is not None:
                    return steady and abs(med - TRUNK_TO_FOOT_Z_M) <= 0.022
                return steady and (0.025 <= med <= 0.165)
        return False

    def _evaluate_prearm_locked(self, tlm: PicoTelemetry | None, now: float) -> dict[str, Any]:
        if tlm is None:
            return {
                "can_arm_bench": False,
                "can_arm_flight": False,
                "can_launch": False,
                "launch_reasons": ["未收到飞控 I²C 遥测"],
                "reasons_bench": ["未收到飞控 I²C 遥测"],
                "reasons_flight": ["未收到飞控 I²C 遥测"],
                "items": [],
            }
        tlm_fresh = self._read_ok and (now - tlm.rx_time_s) <= TLM_MAX_AGE_S
        tof_recent = (now - self._last_tof_valid_s) <= TOF_ARM_MAX_AGE_S
        roll_deg, flu_pitch_deg = _accel_to_rp_deg(tlm.accel_mps2)
        pitch_deg = -flu_pitch_deg  # Match PFD convention: nose UP = positive pitch
        level_ok = abs(roll_deg) <= MAX_ARM_TILT_DEG and abs(pitch_deg) <= MAX_ARM_TILT_DEG
        servos_ok = bool(tlm.servo_l_ok and tlm.servo_r_ok)
        vbat_ok = bool(tlm.vbat_v >= MIN_FLIGHT_VBAT_V and not tlm.vbat_crit)
        peak = self.cal.max_available_force(self.peak_thr, tlm.vbat_v) if tlm.vbat_v >= 12.0 else 0.0
        twr = 2.0 * peak / self.controller.weight
        centered = tilt_centered(tlm)
        legs_ok = self._legs_ready and self._servo_err_streak < 5
        battery_locked = self.controller.vbat_landed_lock

        items = [
            {"id": "link", "label": "I²C 链路", "ok": tlm_fresh, "detail": "50 Hz 正常" if tlm_fresh else "遥测超时"},
            {"id": "estop", "label": "软件急停", "ok": not self.controller.killed, "detail": "已复位" if not self.controller.killed else "急停锁定"},
            {"id": "interlock", "label": "遥控联锁", "ok": tlm.interlock_closed and not tlm.bench_only,
             "detail": "台架固件无遥控授权" if tlm.bench_only else ("闭合" if tlm.interlock_closed else "断开")},
            {"id": "imu", "label": "BMI088 IMU", "ok": bool(tlm.imu_ok), "detail": "在线" if tlm.imu_ok else "故障"},
            {"id": "level", "label": "机身水平", "ok": level_ok, "detail": f"R={roll_deg:+.1f}° P={pitch_deg:+.1f}°"},
            {"id": "tof", "label": "MTF-02P 测距", "ok": tlm.tof_valid, "detail": f"{tlm.tof_m * 1000:.0f} mm" if tlm.tof_valid else "无效"},
            {"id": "servos", "label": "双倾转舵机", "ok": servos_ok, "detail": f"L={'OK' if tlm.servo_l_ok else '--'} R={'OK' if tlm.servo_r_ok else '--'}"},
            {"id": "vbat", "label": "6S 电池电压", "ok": vbat_ok and not battery_locked, "detail": "需换电" if battery_locked else f"{tlm.vbat_v:.2f} V"},
            {"id": "thrust", "label": "估算推重比", "ok": twr >= MIN_FLIGHT_TWR, "detail": f"{twr:.3f}" if peak else "未知"},
            {"id": "center", "label": "给油前回中", "ok": centered, "detail": "已回中" if centered else "待回中"},
        ]
        if self.cfg.use_leg_servos or self.servos is not None:
            items.append({"id": "legs", "label": "双腿反馈", "ok": legs_ok, "detail": "正常" if legs_ok else "异常"})

        reasons_bench: list[str] = []
        if self.pico.inherited_flight:
            reasons_bench.append("飞控仍在接管上次飞行")
        if not tlm_fresh:
            reasons_bench.append("未收到实时飞控遥测")
        if self._estop_unconfirmed:
            reasons_bench.append("未收到飞控停机确认")
        if battery_locked:
            reasons_bench.append("低压保护已锁定，请更换电池并确认")
        if self.controller.killed:
            reasons_bench.append("处于急停锁定，请先点「复位急停」")
        if not tlm.interlock_closed:
            reasons_bench.append("硬件联锁断开")
        if not tlm.imu_ok:
            reasons_bench.append("飞控 BMI088 IMU 故障")

        if tlm.fault == PicoFault.RANGE:
            reasons_bench.append("飞控拒绝模式或指令")
        reasons_flight = list(reasons_bench)
        if tlm.bench_only:
            reasons_flight.append("飞控拒绝 Flight，检查固件和模式")
        if tlm.mode != PicoMode.FLIGHT or tlm.phase == PicoPhase.LOCKED:
            reasons_flight.append("等待飞控确认 Flight 模式")
        if not level_ok:
            reasons_flight.append(f"机身倾角过大（R={roll_deg:+.1f}°, P={pitch_deg:+.1f}°，需 ≤±{MAX_ARM_TILT_DEG:.0f}°）")
        ok_tof, _ = flight_tof_arm_gate(PicoMode.FLIGHT, self.cfg.sim, self.allow_no_tof, tof_recent)
        if not ok_tof:
            reasons_flight.append("MTF-02P 激光测距无效（1s 内无有效高度）")
        if not servos_ok and not self.allow_partial_servos and not self.cfg.sim:
            reasons_flight.append("左右倾转舵机（ID 21/22）未全部在线")
        if not vbat_ok and not self.allow_no_vbat and not self.cfg.sim:
            reasons_flight.append(f"6S 电池电压不足（当前 {tlm.vbat_v:.2f} V，需 ≥{MIN_FLIGHT_VBAT_V:.1f} V）")

        if self._servo_err_streak >= 5 or (self.cfg.use_leg_servos and self.servos is None) or (self.servos is not None and not self.arm.requested and not legs_ok):
            reasons_flight.append("双腿关键舵机反馈或下发异常")
        if self.servos is not None and self._leg_mode != "policy":
            reasons_flight.append("双腿尚未起立就绪（放平机身后按手柄 Start 柔和起立）")
        if vbat_ok and twr < MIN_FLIGHT_TWR:
            reasons_flight.append(f"当前油门上限的估算推重比 {twr:.3f} 低于 {MIN_FLIGHT_TWR:.2f}")
        if self.toss_to_hover:
            required = self._toss_clearance(tlm)
            if not self._toss_height_ok(required, now):
                reasons_flight.append("抛飞制动净空不足或有效测距不连续")
        launch_reasons = list(reasons_flight)
        if not self.toss_to_hover and self.controller.phase == "ground":
            stable = True if self._idle_spin_active else self._ground_reference_ok(now)
            items.append({"id":"ground", "label":"地面基准", "ok":stable, "detail": "怠速就绪" if self._idle_spin_active else ("静置稳定" if stable else "检查站姿和测距")})
            if not stable:
                launch_reasons.append("起飞前需在 HOME 高度附近静置并连续收到有效反馈")
            if self.cfg.hover_only:
                flat, roll_f, nose_up = takeoff_level(self.estimator.quat)
                items.append({"id": "takeoff_level", "label": "起飞水平", "ok": flat, "detail": f"R={roll_f:+.1f}° P={nose_up:+.1f}°"})
                if not flat:
                    launch_reasons.append(f"起飞面不平（R={roll_f:+.1f}°, P={nose_up:+.1f}°，需 ≤±{MAX_TAKEOFF_TILT_DEG:.0f}°），请垫平后再起飞")
        if self.servos is None and not self.cfg.use_leg_servos:
            items.append({"id":"legs", "label":"腿部总线", "ok":None, "detail":"未接管，未验证关节姿态"})
        if self.servos is not None and not legs_ok and self._servo_err_streak < 5:
            launch_reasons.append("双腿关键舵机未就绪")
        if not centered:
            launch_reasons.append("左右倾转舵机尚未回中")
        if now - tlm.rx_time_s > TLM_MAX_AGE_S or not tlm.tof_valid or not vbat_ok:
            launch_reasons.append("首次给油需要有效的实时测距和电压")
        return {
            "can_launch": not launch_reasons,
            "launch_reasons": launch_reasons,
            "can_arm_bench": not reasons_bench and tlm.mode == PicoMode.BENCH_SAFE,
            "can_arm_flight": len(reasons_flight) == 0,
            "reasons_bench": reasons_bench,
            "reasons_flight": reasons_flight,
            "items": items,
        }

    def _confirm_fc_stop_locked(self, trigger_label: str) -> tuple[bool, str, str]:
        """Send up to 3 IDLE stop commands and verify fresh post-trigger IDLE/LOCKED telemetry."""
        self._estop_issued_at_s = time.monotonic()
        fc_confirmed = False
        last_err = ""
        ack_phase = "UNKNOWN"
        for _ in range(3):
            try:
                tlm_ack = self.pico.send_idle(mode=self.pico_mode, idle_servo_torque=False, read_back=True)
                if (
                    tlm_ack is not None
                    and tlm_ack.rx_time_s >= self._estop_issued_at_s
                    and tlm_ack.phase in (PicoPhase.IDLE, PicoPhase.LOCKED)
                ):
                    ack_phase = tlm_ack.phase.name
                    fc_confirmed = True
                    break
                if tlm_ack is not None:
                    ack_phase = tlm_ack.phase.name
            except Exception as exc:
                last_err = str(exc)
        if fc_confirmed:
            self._estop_unconfirmed = False
            self._estop_error = ""
            self._snapshot.update(killed=self.controller.killed, arm_requested=False, estop_unconfirmed=False, estop_error="")
            self._log("err" if self.controller.killed else "info", f"{trigger_label}，飞控已确认 {ack_phase}")
            return True, ack_phase, ""
        err_msg = (
            f"{trigger_label}未收到飞控断力确认（phase={ack_phase}, err={last_err or 'no_ack'}）！"
            "上位机已停止下发使能，请立即使用独立停机装置并远离涵道！"
        )
        self._estop_unconfirmed = True
        self._estop_error = err_msg
        self._snapshot.update(killed=self.controller.killed, arm_requested=False, estop_unconfirmed=True, estop_error=err_msg)
        self._log("err", err_msg)
        return False, ack_phase, err_msg

    def _is_control_owner_locked(self, client_id: str | None) -> bool:
        """Only the page that armed the FC may control it until disarm."""
        return not self.arm.requested or (bool(client_id) and client_id == self.active_client_id)

    def _advance_sweep(self, tlm: PicoTelemetry, now: float) -> None:
        if self._bench_sweep_start_s is None:
            return
        left, right, duration = BENCH_SWEEP[self._bench_sweep_stage]
        if now - self._bench_sweep_start_s < duration:
            return
        off_l, off_r = self.pico.tilt_neutral_offset_deg
        eff_l = max(-BENCH_MAX_TILT_DEG, min(BENCH_MAX_TILT_DEG, left + off_l)) - off_l
        eff_r = max(-BENCH_MAX_TILT_DEG, min(BENCH_MAX_TILT_DEG, right + off_r)) - off_r
        if not tilt_at_target(tlm, math.radians(eff_l), math.radians(eff_r)):
            self.arm.kill()
            self._bench_sweep_start_s = None
            self._log("err", f"台架自检中止，舵机未到达目标 {eff_l:+.1f}° / {eff_r:+.1f}°")
            return
        self._bench_sweep_stage += 1
        if self._bench_sweep_stage == len(BENCH_SWEEP):
            self._bench_sweep_start_s = None
            self._bench_tilt_l_deg = self._bench_tilt_r_deg = 0.0
            self._bench_out_l_deg = self._bench_out_r_deg = 0.0
            self._log("ok", "台架摆动自检通过，双侧到达各段目标并回中")
        else:
            self._bench_sweep_start_s = now

    def step_once(self) -> None:
        now = time.monotonic()

        elapsed_s = CTRL_DT if self._previous_tick is None or now <= self._previous_tick else now - self._previous_tick
        self._previous_tick = now
        # 1. Read leg servo feedback if attached (combine read + ok_mask + write health per tick!)
        tick_servo_fault = False
        tick_servo_reason = ""
        if self.servos is not None:
            try:
                fb = self.servos.read_feedback()
                joints_14, joint_vel_14 = fb.positions_14, fb.velocities_14
                self._last_joints_14 = joints_14.copy()
                if bool(np.any(fb.ok_mask)):
                    vv = fb.volts_15[fb.ok_mask]
                    vv = vv[vv > 3.0]
                    if vv.size > 0:
                        self._body_vbat_v = float(np.median(vv))
                    self._leg_max_temp_c = float(np.max(fb.temps_c_15[fb.ok_mask]))
                if not leg_feedback_ok(fb):
                    tick_servo_fault = True
                    tick_servo_reason = "腿部关键舵机未响应"
            except Exception as exc:
                tick_servo_fault = True
                tick_servo_reason = f"读取异常: {exc}"
                joints_14 = self._last_joints_14.copy()
                joint_vel_14 = np.zeros(14, dtype=np.float64)
        else:
            joints_14 = HOME_POSE_14.copy()
            joint_vel_14 = np.zeros(14, dtype=np.float64)

        # 1b. Read body built-in I2C IMU (/dev/i2c-5) if available
        trunk_imu_sample = self._read_trunk_imu()

        # 2. Read fresh telemetry from MicoAir405v2 over USB/I2C WITHOUT holding self._lock
        read_ok = False
        read_err = False
        if not self._usb_waiting:
            with self._pico_lock:
                try:
                    self.pico.read_telemetry()
                    read_ok = True
                except (OSError, ValueError):
                    read_ok = False
                    read_err = True

        io_action: tuple[Any, ...] | None = None
        confirm_indoor_kill_label: str | None = None
        bb_entry: tuple[bool, bool, float, str] | None = None
        with self._lock:
            self._read_ok = read_ok
            if read_err:
                self._i2c_errors += 1
                self._usb_err_streak += 1
                # If flight kit USB was unplugged/powered off while safely disarmed on ground, drop to low-CPU wait!
                if (
                    self.cfg.wait_usb
                    and self.cfg.transport == "usb"
                    and not self.cfg.sim
                    and self._usb_err_streak >= 25
                    and not self.arm.requested
                    and self.controller.phase == "ground"
                ):
                    tr_path = getattr(self.pico.transport, "path", "")
                    if not tr_path or not Path(tr_path).exists():
                        try:
                            self.pico.transport.close()
                        except Exception:
                            pass
                        self.pico.transport = MockPicoTransport()
                        self.pico.last_telemetry = None
                        self._usb_waiting = True
                        self._usb_err_streak = 0
                        self._link_label = "USB 等待飞控上电 (/dev/ttyACM*)"
                        self._log("warn", "飞控 USB 已断开，进入低功耗等待上电状态")
                        self._refresh_snapshot_locked(None, None, time.monotonic())
                        return
            else:
                self._usb_err_streak = 0
            tlm = self.pico.last_telemetry
            now = time.monotonic()
            self._legs_ready = self.servos is not None and not tick_servo_fault
            self._tick_count += 1
            self._hz_window_ticks += 1
            if now - self._hz_window_t0 >= 0.5:
                self._loop_hz = self._hz_window_ticks / max(1e-3, now - self._hz_window_t0)
                self._hz_window_t0 = now
                self._hz_window_ticks = 0

            # Poll PS3 / Xbox gamepad on every tick (Ground=stock, Air=R2/L2/L-stick-fwd+yaw/R-stick-strafe)
            gp_cmd = (
                self.gamepad.poll(airborne=(self.controller.phase != "ground"))
                if self.gamepad is not None
                else None
            )
            if gp_cmd is not None and self.gamepad is not None:
                if gp_cmd.emergency_kill:
                    self.controller.killed = True
                    self.controller.kill_reason = "gamepad_estop"
                    self.arm.kill()
                    self._ctrl_up = self._ctrl_down = self._ctrl_vx = self._ctrl_strafe = self._ctrl_wz = 0.0
                    self._takeoff_pulse_until_s = 0.0
                    self._bench_sweep_start_s = None
                    if self.controller.phase == "ground":
                        self._set_legs_limp_locked("急停触发，腿部已自动卸力")
                    confirm_indoor_kill_label = "手柄触发紧急停机 (L1+R1)"
                if gp_cmd.req_rest_legs and self.controller.phase == "ground" and not self.arm.requested:
                    self._set_legs_limp_locked("手柄长按 Start，腿部已卸力休息")
                if gp_cmd.req_start_stand and self.controller.phase == "ground" and not self.arm.requested and not self.controller.killed:
                    if self._leg_mode == "limp":
                        self._begin_soft_homing_locked(tlm, now)
                if self.gamepad.disconnected:
                    if self.pico_mode == PicoMode.FLIGHT and self.controller.phase != "ground":
                        if not self._gamepad_fault_autoland:
                            self._gamepad_fault_autoland = True
                            self._log("warn", "手柄蓝牙/USB 断连，自动触发不可取消平稳降落！")
                    elif self.arm.requested and self.active_client_id == "gamepad":
                        self.arm.kill()
                        self._log("warn", "手柄在地面断连，已自动上锁")
                if gp_cmd.req_arm_toggle and not gp_cmd.emergency_kill:
                    if not self.arm.requested:
                        if self.pico_mode != PicoMode.FLIGHT:
                            self._log("warn", "当前在台架模式 (BENCH_SAFE)，请先切至悬停试飞模式再用手柄解锁")
                        else:
                            prearm_gp = self._evaluate_prearm_locked(tlm, now)
                            if not prearm_gp["can_arm_flight"]:
                                self._log("err", f"手柄解锁被拒绝: {'；'.join(prearm_gp['reasons_flight'])}")
                            else:
                                self.active_client_id = "gamepad"
                                self._arm_started_s = now
                                self._control_seq = 0
                                self.last_heartbeat_s = now
                                self._pending_autoland = False
                                self._ctrl_expires_s = 0.0
                                self._heartbeat_tripped = False
                                self._servo_fault_autoland = False
                                self._servo_fault_logged = False
                                self._gamepad_fault_autoland = False
                                self._ctrl_up = self._ctrl_down = 0.0
                                self._takeoff_pulse_until_s = 0.0
                                self.estimator.reset_ground_origin()
                                self.controller.reset()
                                self.arm.requested = True
                                self.arm.engaged = False
                                self._log("ok", "手柄 (Select+Start) 已发起飞行解锁请求，等待飞控 2s 倒计时...")
                    else:
                        if self.controller.phase != "ground" or self.controller.fc_handoff or self.pico.inherited_flight:
                            self._log("warn", "空中禁止直接上锁，请按 ○ 降落或 L1+R1 急停")
                        else:
                            self.arm.kill()
                            if self.active_client_id == "gamepad":
                                self.active_client_id = None
                            self._log("info", "手柄 (Select+Start) 已在地面上锁")
                if gp_cmd.req_battery_swap and self.controller.vbat_landed_lock:
                    if (
                        not self.arm.requested
                        and tlm is not None
                        and tlm.phase in (PicoPhase.LOCKED, PicoPhase.IDLE)
                        and self._read_ok
                        and tlm.tof_valid
                        and self.estimator.grounded_est
                        and tlm.vbat_v >= MIN_FLIGHT_VBAT_V
                        and not tlm.vbat_crit
                        and self.controller.confirm_battery_swap()
                    ):
                        self._log("ok", "手柄确认更换 6S 电池，低电压锁定已解除")

            if tlm is None:
                # Pure-ground standalone mode (6S flight kit unplugged): run 50 Hz sit-to-stand / stand / walk using body IMU!
                st_gnd = None
                out_gnd = None
                ti_eff = trunk_imu_sample or self._last_trunk_imu
                imu_fresh = (
                    ti_eff is not None
                    and self._trunk_imu_err_streak < 5
                    and (now - float(ti_eff.timestamp_s)) <= 0.15
                )
                if imu_fresh and ti_eff is not None:
                    st_gnd = self.estimator.update(
                        None, ti_eff, (0.0, 0.0), np.zeros(2), dt=elapsed_s,
                        joints_14=joints_14 if self._legs_ready else None,
                    )
                if self.servos is not None and self._leg_mode != "limp":
                    if not imu_fresh or st_gnd is None:
                        self._set_legs_limp_locked("纯地面模式下本体 IMU 失效或数据超时，腿部已自动卸力")
                    elif tick_servo_fault:
                        self._servo_err_streak += 1
                        if self._servo_err_streak >= 3:
                            self._set_legs_limp_locked(
                                f"纯地面模式下腿部舵机反馈持续异常 ({tick_servo_reason})，已自动卸力保护"
                            )
                    else:
                        if self._leg_mode == "policy":
                            g_cmd = gp_cmd if gp_cmd is not None else FlightCommandInput()
                            out_gnd = self.controller.step(
                                st_gnd, joints_14, joint_vel_14,
                                FlightCommandInput(
                                    vx_twist=g_cmd.vx_twist,
                                    vy_twist=g_cmd.vy_twist,
                                    wz_twist=g_cmd.wz_twist,
                                ),
                                vbat_v=None,
                                grounded_hint=True,
                                edf_armed=False,
                                elapsed_s=elapsed_s,
                            )
                        w_fault, w_reason = self._step_ground_legs_locked(
                            st_gnd, joints_14, joint_vel_14,
                            out_gnd.joint_targets_14 if out_gnd is not None else None,
                            now,
                        )
                        if w_fault:
                            self._servo_err_streak += 1
                            if self._servo_err_streak >= 3:
                                self._set_legs_limp_locked(
                                    f"纯地面模式下腿部舵机写入持续异常 ({w_reason})，已自动卸力保护"
                                )
                        else:
                            self._servo_err_streak = 0
                else:
                    self._servo_err_streak = 0
                self._step_head_hold_locked(False, now)
                self._refresh_snapshot_locked(None, st_gnd, now, out=out_gnd)
                return

            tlm_age = max(0.0, time.monotonic() - tlm.rx_time_s)
            if self.pico.inherited_flight and not self.controller.killed:
                self._refresh_snapshot_locked(tlm, None, now)
                return
            tlm_fresh = self._read_ok and tlm_age <= TLM_MAX_AGE_S
            if tlm_fresh and (not self._recent_tlm or self._recent_tlm[-1] is not tlm):
                self._recent_tlm.append(tlm)
                if tlm.tof_valid:
                    self._last_tof_valid_s = tlm.rx_time_s

            # Observe lock after engagement OR open interlock (revokes arm request — no automatic re-arm!)
            if self.arm.observe(tlm.phase, interlock_closed=tlm.interlock_closed):
                self._bench_sweep_start_s = None
                self._arming_started_s = None
                self._log(
                    "warn",
                    f"飞控锁定或硬件联锁断开 (fault={tlm.fault.name}, interlock={int(tlm.interlock_closed)})，已自动撤回解锁请求",
                )
                if not self.controller.killed:
                    self.controller.reset()

            # Continuous pre-arm / countdown gate: abort immediately if any condition degrades before ACTIVE!
            if self.arm.requested and tlm.phase in (PicoPhase.LOCKED, PicoPhase.IDLE, PicoPhase.ARMING):
                prearm_cd = self._evaluate_prearm_locked(tlm, now)
                if self.pico_mode == PicoMode.FLIGHT and not prearm_cd["can_arm_flight"]:
                    self.arm.kill()
                    self._arming_started_s = None
                    self._takeoff_pulse_until_s = 0.0
                    self._log("err", f"解锁倒计时中断（安全门禁失效）: {'；'.join(prearm_cd['reasons_flight'])}")
                elif self.pico_mode == PicoMode.BENCH_SAFE and not prearm_cd["can_arm_bench"]:
                    self.arm.kill()
                    self._arming_started_s = None
                    self._log("err", f"台架解锁中断: {'；'.join(prearm_cd['reasons_bench'])}")

            # Track arming timer for UI countdown
            if tlm.phase == PicoPhase.ARMING and self.arm.requested:
                if self._arming_started_s is None:
                    self._arming_started_s = now
            else:
                self._arming_started_s = None

            # Browser heartbeat watchdog while armed or airborne (skipped when gamepad owns flight!)
            hb_age = now - self.last_heartbeat_s if self.last_heartbeat_s > 0.0 else 999.0
            if self.arm.requested and self.active_client_id != "gamepad" and hb_age > HEARTBEAT_TIMEOUT_S:
                if not self._heartbeat_tripped:
                    self._heartbeat_tripped = True
                    if self.pico_mode == PicoMode.FLIGHT and self.controller.phase != "ground":
                        self._pending_autoland = True
                        self._log("warn", f"主控端网页心跳超时 ({hb_age:.1f}s)，自动触发不可取消平稳降落！")
                    else:
                        self.arm.kill()
                        self._bench_sweep_start_s = None
                        self._log("warn", f"主控端网页心跳超时 ({hb_age:.1f}s)，已撤销使能")

            # Auto-disarm after heartbeat-triggered autoland touches down
            if self._heartbeat_tripped and self.arm.requested and self.pico_mode == PicoMode.FLIGHT:
                if self.controller.phase == "ground":
                    self.arm.kill()
                    self._log("info", "断连自动降落结束，已撤销使能")

            # Deadman expiration for manual controls
            if now > self._ctrl_expires_s:
                self._ctrl_up = 0.0
                self._ctrl_down = 0.0
                self._ctrl_vx = 0.0
                self._ctrl_strafe = 0.0
                self._ctrl_wz = 0.0

            # 3. Update 50 Hz sensor fusion estimator
            # Prefer body built-in IMU (/dev/i2c-5) on the ground while disarmed (matches stock robotd);
            # switch to flight-proven 1 kHz F405 BMI088 whenever armed or airborne!
            use_trunk_imu = (
                trunk_imu_sample
                if (trunk_imu_sample is not None and (not self.arm.requested) and self.controller.phase == "ground")
                else None
            )
            st = self.estimator.update(tlm if tlm_fresh else None, use_trunk_imu, self._last_tilt_cmd, self.spool.act, dt=elapsed_s,
                                       joints_14=joints_14 if self._legs_ready else None)

            # 4. Compute control output depending on BENCH_SAFE vs FLIGHT mode
            mode = self.pico_mode
            self.pico.max_throttle_cap = BENCH_MAX_THR_WEB if mode == PicoMode.BENCH_SAFE else self.max_throttle
            self.controller.tethered_max_z_m = self.tethered_max_z_m
            self.controller.indoor_safe_mode = self.indoor_safe_mode
            self.estimator.use_baro = not self.indoor_safe_mode
            self.controller.indoor_tilt_cutoff_deg = self.indoor_tilt_cutoff_deg
            self.controller.toss_to_hover = self.toss_to_hover and not self.indoor_safe_mode and tlm_fresh and tlm.tof_valid
            self.controller.toss_delay_ms = self.toss_delay_ms
            self.controller.toss_min_tof_m = self.toss_min_tof_m

            live_vbat = tlm.vbat_v if tlm.vbat_v > 12.0 else None
            if live_vbat is not None:
                peak_eff = self.cal.max_available_force(min(self.max_throttle, self.cal.max_calibrated_throttle), live_vbat)
                self.controller.update_live_peak_thrust(peak_eff)

            out = None
            thr_l_out = 0.0
            thr_r_out = 0.0
            tilt_l_out = 0.0
            tilt_r_out = 0.0

            if mode == PicoMode.FLIGHT:
                web_active = (now < self._takeoff_pulse_until_s) or (now <= self._ctrl_expires_s)
                gp_active = gp_cmd is not None and (
                    gp_cmd.up > 0.04 or gp_cmd.down > 0.04
                    or abs(gp_cmd.vx_twist) > 0.01 or abs(gp_cmd.vy_twist) > 0.01
                    or abs(gp_cmd.wz_twist) > 0.01 or abs(gp_cmd.strafe) > 0.01
                    or gp_cmd.req_autoland or gp_cmd.emergency_kill
                )
                use_gp = (gp_cmd is not None) and (gp_active or not web_active)
                up_eff = (
                    gp_cmd.up
                    if use_gp and gp_cmd is not None
                    else (1.0 if now < self._takeoff_pulse_until_s else self._ctrl_up)
                )
                motors_live = bool(
                    self.arm.requested
                    and not self.controller.killed
                    and tlm.phase in (PicoPhase.ACTIVE, PicoPhase.FAILSAFE)
                )
                starting_on_ground = self.controller.phase == "ground"
                if not motors_live or not starting_on_ground:
                    self._idle_spin_active = False
                if motors_live and starting_on_ground and gp_cmd is not None and gp_cmd.req_idle_spin:
                    self._toggle_idle_spin_locked(tlm, now)
                if motors_live and starting_on_ground and self.cfg.hover_only and not self._idle_spin_active and up_eff > 0.04:
                    up_eff = 0.0
                    self._ctrl_up = 0.0
                    self._takeoff_pulse_until_s = 0.0
                    if (now - self._idle_spin_warn_s) >= 1.5:
                        self._idle_spin_warn_s = now
                        self._log("warn", "请先按手柄 ✕ 键（或网页「进入怠速」）进入 18% 怠速状态，再按 R2 起飞")
                toss_falling = self.toss_to_hover and math.hypot(*tlm.accel_mps2) < 0.35 * GRAVITY
                if motors_live and starting_on_ground and (up_eff > 0.04 or (self.toss_to_hover and not toss_falling)):
                    prearm_go = self._evaluate_prearm_locked(tlm, now)
                    if not prearm_go["can_launch"]:
                        self.arm.kill()
                        self._idle_spin_active = False
                        motors_live = False
                        up_eff = 0.0
                        self._ctrl_up = 0.0
                        self._takeoff_pulse_until_s = 0.0
                        self._log("err", f"离地前自检不通过，已拒绝起飞并上锁: {'；'.join(prearm_go['launch_reasons'])}")

                if motors_live and starting_on_ground and toss_falling:
                    if not (tlm_fresh and tlm.tof_valid and tilt_centered(tlm) and (self._legs_ready or not self.cfg.use_leg_servos)
                            and tlm.vbat_v >= MIN_FLIGHT_VBAT_V and self._servo_err_streak < 5):
                        self.arm.kill()
                        motors_live = False
                        self._log("err", "抛飞接管前反馈异常，已撤销使能")

                fault_land_now = (
                    (self._servo_fault_autoland or self._gamepad_fault_autoland or self._heartbeat_tripped)
                    and self.controller.phase != "ground"
                )
                if fault_land_now:
                    cmd_in = FlightCommandInput(
                        vx_twist=0.0,
                        vy_twist=0.0,
                        strafe=0.0,
                        wz_twist=0.0,
                        up=0.0,
                        down=0.0,
                        req_autoland=True,
                        req_fault_autoland=True,
                        emergency_kill=self.controller.killed,
                    )
                elif use_gp and gp_cmd is not None:
                    cmd_in = FlightCommandInput(
                        vx_twist=gp_cmd.vx_twist,
                        vy_twist=gp_cmd.vy_twist,
                        wz_twist=gp_cmd.wz_twist,
                        strafe=gp_cmd.strafe,
                        up=up_eff,
                        down=gp_cmd.down,
                        boost=gp_cmd.boost,
                        berserk=gp_cmd.berserk,
                        req_autoland=gp_cmd.req_autoland or self._pending_autoland,
                        req_flip=gp_cmd.req_flip,
                        getup_held=gp_cmd.getup_held,
                        req_toggle_spacewalk=gp_cmd.req_toggle_spacewalk,
                        emergency_kill=self.controller.killed or gp_cmd.emergency_kill,
                    )
                else:
                    cmd_in = FlightCommandInput(
                        vx_twist=self._ctrl_vx,
                        vy_twist=0.0,
                        strafe=self._ctrl_strafe,
                        wz_twist=self._ctrl_wz,
                        up=up_eff,
                        down=self._ctrl_down,
                        req_autoland=self._pending_autoland,
                        emergency_kill=self.controller.killed,
                    )
                self._pending_autoland = False

                cmd_ctrl = self.takeoff_gate.filter(cmd_in, motors_live)
                accel_norm = (
                    float(math.sqrt(
                        tlm.accel_mps2[0] ** 2 + tlm.accel_mps2[1] ** 2 + tlm.accel_mps2[2] ** 2
                    ))
                    if (tlm_fresh and tlm.imu_ok)
                    else None
                )
                was_killed = self.controller.killed
                was_handoff = self.controller.fc_handoff
                out = self.controller.step(
                    st, joints_14, joint_vel_14, cmd_ctrl,
                    vbat_v=live_vbat,
                    grounded_hint=self.estimator.grounded_est,
                    edf_armed=motors_live,
                    accel_norm_mps2=accel_norm, elapsed_s=elapsed_s,
                )
                if out.phase == "takeoff" and self._prev_ctrl_phase == "ground":
                    self._takeoff_ramp_start_s = now
                elif out.phase == "ground":
                    self._takeoff_ramp_start_s = -10.0
                self._prev_ctrl_phase = out.phase
                if out.phase != "ground":
                    self._idle_spin_active = False
                if self.controller.fc_handoff and not was_handoff:
                    self._log("warn", "下视测距或光流持续失效，已暂停发送飞行指令，等待飞控接管")
                if self.controller.fault_landed_lock and self.arm.requested:
                    self.arm.kill()
                    self._log("warn", "外设故障降落结束，已撤销使能")
                if self.controller.killed and not was_killed:
                    self.arm.kill()
                    self._ctrl_up = 0.0
                    self._ctrl_down = 0.0
                    self._takeoff_pulse_until_s = 0.0
                    confirm_indoor_kill_label = (
                        f"触发室内大倾角停桨保护 (>{self.indoor_tilt_cutoff_deg:.0f}°)"
                    )
                if self.controller.toss_triggered:
                    self.controller.toss_triggered = False
                    self.toss_to_hover = False
                    self._log(
                        "ok",
                        f"检测到失重 {self.toss_delay_ms} ms，已开始制动，脚底净空 {st.foot_clearance:.2f} m",
                    )
                if self.controller.vbat_landed_lock and self.arm.requested:
                    self.arm.kill()
                    self._log("warn", "低压强制降落结束，已撤销使能，请更换 6S 电池")
                if self.controller.phase == "ground" and self._gamepad_fault_autoland:
                    self._gamepad_fault_autoland = False
                    if self.arm.requested:
                        self.arm.kill()
                        self._log("info", "手柄断连自动降落结束，已撤销使能")
                if self.controller.phase == "ground" and self._servo_fault_autoland:
                    self._servo_fault_autoland = False
                    self._servo_fault_logged = False
                    if self.arm.requested:
                        self.arm.kill()
                        self._log("info", "腿部总线故障降落结束，已撤销使能")

                if self.servos is not None and not self.controller.killed:
                    leg_wr_fault, leg_wr_reason = self._step_ground_legs_locked(
                        st, joints_14, joint_vel_14, out.joint_targets_14, now
                    )
                    if leg_wr_fault:
                        tick_servo_fault = True
                        tick_servo_reason = (
                            f"{tick_servo_reason}；{leg_wr_reason}" if tick_servo_reason else leg_wr_reason
                        )

                if self.servos is not None:
                    if tick_servo_fault:
                        self._servo_err_streak += 1
                        if starting_on_ground and out.edf_active:
                            self.arm.kill()
                            self._log("err", "首次给油前腿部通信失败，已撤销使能")
                        if self._servo_err_streak >= 5 and self.controller.phase != "ground":
                            self._servo_fault_autoland = True
                            if not self._servo_fault_logged:
                                self._servo_fault_logged = True
                                self._log(
                                    "warn",
                                    f"腿部串口持续异常 ({tick_servo_reason})，已保持飞行控制并触发不可取消平稳降落！",
                                )
                    else:
                        self._servo_err_streak = 0
                        if self.controller.phase == "ground":
                            self._servo_fault_logged = False

                if not self.arm.requested or self.controller.killed:
                    io_action = ("idle", PicoMode.FLIGHT)
                    self.spool.reset()
                    self._last_tilt_cmd = (0.0, 0.0)
                    self._last_thr_cmd = (0.0, 0.0)
                    self._last_force_cmd = (0.0, 0.0)
                elif tlm.phase == PicoPhase.LOCKED:
                    io_action = ("idle", PicoMode.FLIGHT)
                    self.spool.reset()
                    self._last_tilt_cmd = (0.0, 0.0)
                    self._last_thr_cmd = (0.0, 0.0)
                    self._last_force_cmd = (0.0, 0.0)
                elif tlm.phase in (PicoPhase.IDLE, PicoPhase.ARMING):
                    io_action = ("cmd", PicoMode.FLIGHT, 0.0, 0.0, 0.0, 0.0)
                    self.spool.reset()
                    self._last_tilt_cmd = (0.0, 0.0)
                    self._last_thr_cmd = (0.0, 0.0)
                    self._last_force_cmd = (0.0, 0.0)
                elif tlm_age > TLM_LINK_LOST_S or self.controller.fc_handoff:
                    pass
                else:
                    if not out.edf_active and self._idle_spin_active and out.phase == "ground":
                        thr_l_out = min(self.max_throttle, IDLE_SPIN_THROTTLE)
                        thr_r_out = min(self.max_throttle, IDLE_SPIN_THROTTLE)
                        tilt_l_out = 0.0
                        tilt_r_out = 0.0
                        io_action = ("cmd", PicoMode.FLIGHT, thr_l_out, thr_r_out, tilt_l_out, tilt_r_out)
                        self.spool.reset()
                        self._last_tilt_cmd = (0.0, 0.0)
                        self._last_thr_cmd = (thr_l_out, thr_r_out)
                        self._last_force_cmd = (
                            self.cal.throttle_to_force(thr_l_out, "L", live_vbat),
                            self.cal.throttle_to_force(thr_r_out, "R", live_vbat),
                        )
                    else:
                        thr_l_out = self.cal.force_to_throttle(float(out.edf_forces_n[0]), "L", live_vbat) if out.edf_active else 0.0
                        thr_r_out = self.cal.force_to_throttle(float(out.edf_forces_n[1]), "R", live_vbat) if out.edf_active else 0.0
                        thr_l_out = max(0.0, min(self.max_throttle, thr_l_out))
                        thr_r_out = max(0.0, min(self.max_throttle, thr_r_out))
                        # Smooth 0.65 s takeoff collective ramp (18% -> max_throttle) to eliminate instant
                        # rotational shock torque on 7-inch prop nuts while preserving full roll differential.
                        if out.edf_active and out.phase == "takeoff" and self._takeoff_ramp_start_s > 0.0:
                            t_ramp = max(0.0, now - self._takeoff_ramp_start_s)
                            if t_ramp < 0.65:
                                ramp_cap = IDLE_SPIN_THROTTLE + (t_ramp / 0.65) * max(0.0, self.max_throttle - IDLE_SPIN_THROTTLE)
                                raw_col = 0.5 * (thr_l_out + thr_r_out)
                                raw_diff = 0.5 * (thr_l_out - thr_r_out)
                                col_eff = min(raw_col, ramp_cap)
                                diff_lim = min(col_eff, self.max_throttle - col_eff)
                                diff_eff = max(-diff_lim, min(diff_lim, raw_diff))
                                thr_l_out = col_eff + diff_eff
                                thr_r_out = col_eff - diff_eff
                        tilt_l_out = float(out.tilt_rad[0]) if out.edf_active else 0.0
                        tilt_r_out = float(out.tilt_rad[1]) if out.edf_active else 0.0
                        io_action = ("cmd", PicoMode.FLIGHT, thr_l_out, thr_r_out, tilt_l_out, tilt_r_out)
                        self.spool.step(
                            self.cal.throttle_to_force(thr_l_out, "L", live_vbat),
                            self.cal.throttle_to_force(thr_r_out, "R", live_vbat),
                            elapsed_s,
                        )
                        self._last_tilt_cmd = (tilt_l_out, tilt_r_out)
                        self._last_thr_cmd = (thr_l_out, thr_r_out)
                        self._last_force_cmd = (float(out.edf_forces_n[0]), float(out.edf_forces_n[1]))
            else:
                # In BENCH_SAFE mode: if armed for tilt bench test, keep legs limp; if disarmed, allow ground stand/walk!
                if self.servos is not None and self.arm.requested and self._leg_mode != "limp":
                    self._set_legs_limp_locked("台架已解锁，腿部自动卸力安全态")
                elif self.servos is not None and (not self.arm.requested) and (not self.controller.killed) and self._leg_mode != "limp":
                    out_b = None
                    if self._leg_mode == "policy":
                        g_cmd = gp_cmd if gp_cmd is not None else FlightCommandInput()
                        out_b = self.controller.step(
                            st, joints_14, joint_vel_14,
                            FlightCommandInput(
                                vx_twist=g_cmd.vx_twist,
                                vy_twist=g_cmd.vy_twist,
                                wz_twist=g_cmd.wz_twist,
                            ),
                            vbat_v=live_vbat,
                            grounded_hint=True,
                            edf_armed=False,
                            elapsed_s=elapsed_s,
                        )
                    self._step_ground_legs_locked(
                        st, joints_14, joint_vel_14,
                        out_b.joint_targets_14 if out_b is not None else None,
                        now,
                    )
                if self.arm.requested and tlm.phase == PicoPhase.ACTIVE:
                    if not tlm_fresh or not tlm.imu_ok:
                        self.arm.kill()
                        self._log("err", "台架遥测失效，已撤销使能")
                    else:
                        self._advance_sweep(tlm, now)
                if not self.arm.requested or self.controller.killed:
                    io_action = ("idle", PicoMode.BENCH_SAFE)
                    self.spool.reset()
                    self._bench_sweep_start_s = None
                    self._bench_out_l_deg = self._bench_tilt_l_deg
                    self._bench_out_r_deg = self._bench_tilt_r_deg
                    self._last_tilt_cmd = (0.0, 0.0)
                    self._last_thr_cmd = (0.0, 0.0)
                    self._last_force_cmd = (0.0, 0.0)
                elif tlm.phase == PicoPhase.LOCKED:
                    io_action = ("idle", PicoMode.BENCH_SAFE)
                    self._bench_out_l_deg = self._bench_tilt_l_deg
                    self._bench_out_r_deg = self._bench_tilt_r_deg
                    self._last_tilt_cmd = (0.0, 0.0)
                    self._last_thr_cmd = (0.0, 0.0)
                elif tlm.phase in (PicoPhase.IDLE, PicoPhase.ARMING):
                    io_action = ("cmd", PicoMode.BENCH_SAFE, 0.0, 0.0, 0.0, 0.0)
                    self._bench_out_l_deg = 0.0
                    self._bench_out_r_deg = 0.0
                    self._last_tilt_cmd = (0.0, 0.0)
                    self._last_thr_cmd = (0.0, 0.0)
                else:
                    if self._bench_sweep_start_s is not None:
                        tl_d, tr_d, _ = BENCH_SWEEP[self._bench_sweep_stage]
                        self._bench_out_l_deg = tl_d
                        self._bench_out_r_deg = tr_d
                        thr_l_out, thr_r_out = 0.0, 0.0
                    else:
                        target_l = max(-BENCH_MAX_TILT_DEG, min(BENCH_MAX_TILT_DEG, self._bench_tilt_l_deg))
                        target_r = max(-BENCH_MAX_TILT_DEG, min(BENCH_MAX_TILT_DEG, self._bench_tilt_r_deg))
                        dl = target_l - self._bench_out_l_deg
                        dr = target_r - self._bench_out_r_deg
                        self._bench_out_l_deg = target_l if abs(dl) < 0.05 else self._bench_out_l_deg + 0.40 * dl
                        self._bench_out_r_deg = target_r if abs(dr) < 0.05 else self._bench_out_r_deg + 0.40 * dr
                        tl_d = self._bench_out_l_deg
                        tr_d = self._bench_out_r_deg
                    tilt_l_out = math.radians(tl_d)
                    tilt_r_out = math.radians(tr_d)
                    io_action = ("cmd", PicoMode.BENCH_SAFE, thr_l_out, thr_r_out, tilt_l_out, tilt_r_out)
                    self._last_tilt_cmd = (tilt_l_out, tilt_r_out)
                    self._last_thr_cmd = (thr_l_out, thr_r_out)
                    self._last_force_cmd = (0.0, 0.0)

            want_head_hold = bool(
                self.arm.requested
                and not self.controller.killed
                and tlm.phase in (PicoPhase.IDLE, PicoPhase.ARMING, PicoPhase.ACTIVE, PicoPhase.FAILSAFE)
            )
            self._step_head_hold_locked(want_head_hold, now)
            self._refresh_snapshot_locked(tlm, st, now, out=out)
            if not self.cfg.sim:
                bb_active = bool(
                    self.arm.requested
                    or tlm.phase in (PicoPhase.ARMING, PicoPhase.ACTIVE, PicoPhase.FAILSAFE)
                    or self.controller.phase != "ground"
                )
                bb_flush = bool(confirm_indoor_kill_label is not None or self.controller.killed)
                s_st = self._snapshot.get("state") or {}
                in_u = gp_cmd.up if (mode == PicoMode.FLIGHT and 'use_gp' in locals() and use_gp and gp_cmd is not None) else (1.0 if now < self._takeoff_pulse_until_s else self._ctrl_up)
                in_d = gp_cmd.down if (mode == PicoMode.FLIGHT and 'use_gp' in locals() and use_gp and gp_cmd is not None) else self._ctrl_down
                in_vx = gp_cmd.vx_twist if (mode == PicoMode.FLIGHT and 'use_gp' in locals() and use_gp and gp_cmd is not None) else self._ctrl_vx
                in_st = gp_cmd.strafe if (mode == PicoMode.FLIGHT and 'use_gp' in locals() and use_gp and gp_cmd is not None) else self._ctrl_strafe
                in_wz = gp_cmd.wz_twist if (mode == PicoMode.FLIGHT and 'use_gp' in locals() and use_gp and gp_cmd is not None) else self._ctrl_wz
                mt_l = "" if tlm.tilt_l_rad is None else f"{math.degrees(tlm.tilt_l_rad):.2f}"
                mt_r = "" if tlm.tilt_r_rad is None else f"{math.degrees(tlm.tilt_r_rad):.2f}"
                bb_row = (
                    f"{now:.3f},{elapsed_s * 1000.0:.2f},{tlm.mode.name},{tlm.phase.name},{tlm.fault.name},"
                    f"{self.controller.phase},{s_st.get('ctrl_submode', '')},{int(self.arm.requested)},{int(self.controller.killed)},{self.controller.kill_reason},"
                    f"{tlm.vbat_v:.2f},{tlm.tof_m * 1000.0:.1f},{int(tlm.tof_valid)},{tlm.baro_alt_m:.3f},"
                    f"{tlm.flow_vx_cms_at_1m:.1f},{tlm.flow_vy_cms_at_1m:.1f},{int(tlm.flow_quality)},{int(tlm.flow_valid)},"
                    f"{tlm.accel_mps2[0]:.3f},{tlm.accel_mps2[1]:.3f},{tlm.accel_mps2[2]:.3f},"
                    f"{tlm.gyro_rad_s[0]:.4f},{tlm.gyro_rad_s[1]:.4f},{tlm.gyro_rad_s[2]:.4f},"
                    f"{s_st.get('roll_deg', 0.0)},{s_st.get('pitch_deg', 0.0)},{s_st.get('yaw_deg', 0.0)},"
                    f"{float(st.pos[2]):.4f},{s_st.get('z_target_m', 0.0)},{float(st.vel_world[0]):.3f},{float(st.vel_world[1]):.3f},{float(st.vel_world[2]):.3f},{float(st.foot_clearance):.4f},"
                    f"{in_u:.3f},{in_d:.3f},{in_vx:.3f},{in_st:.3f},{in_wz:.3f},"
                    f"{self._last_force_cmd[0]:.3f},{self._last_force_cmd[1]:.3f},"
                    f"{self._last_thr_cmd[0] * 100.0:.2f},{self._last_thr_cmd[1] * 100.0:.2f},"
                    f"{math.degrees(self._last_tilt_cmd[0]):.2f},{math.degrees(self._last_tilt_cmd[1]):.2f},"
                    f"{mt_l},{mt_r},{int(tlm.servo_l_ok)},{int(tlm.servo_r_ok)}\n"
                )
                bb_entry = (bb_active, bb_flush, now, bb_row)

        if confirm_indoor_kill_label is not None:
            with self._pico_lock, self._lock:
                self._confirm_fc_stop_locked(confirm_indoor_kill_label)
        elif io_action is not None:
            write_err = False
            with self._pico_lock:
                try:
                    if io_action[0] == "idle":
                        self.pico.send_idle(mode=io_action[1], idle_servo_torque=False, read_back=False)
                    else:
                        _, m_out, tl_o, tr_o, al_o, ar_o = io_action
                        self.pico.send_command(m_out, tl_o, tr_o, al_o, ar_o, enable=True, read_back=False)
                except (OSError, ValueError):
                    write_err = True
            if write_err:
                with self._lock:
                    self._i2c_errors += 1

        if bb_entry is not None:
            self._blackbox.record(*bb_entry)

    def _refresh_snapshot_locked(self, tlm: PicoTelemetry | None, st, now: float, out=None) -> None:
        prearm = self._evaluate_prearm_locked(tlm, now)
        if st is not None:
            roll_deg, flu_pitch_deg, yaw_deg = _quat_to_euler_deg(st.quat)
            pitch_deg = -flu_pitch_deg  # Aviation PFD display convention: nose UP = positive pitch
            z_est_m = float(st.pos[2])
            vz_est = float(st.vel_world[2])
            vx_est = float(st.vel_world[0])
            vy_est = float(st.vel_world[1])
        elif tlm is not None:
            roll_deg, flu_pitch_deg = _accel_to_rp_deg(tlm.accel_mps2)
            pitch_deg = -flu_pitch_deg
            yaw_deg = 0.0
            z_est_m = float(tlm.tof_m)
            vz_est = vx_est = vy_est = 0.0
        else:
            roll_deg = pitch_deg = yaw_deg = 0.0
            z_est_m = vz_est = vx_est = vy_est = 0.0

        arm_rem = 0.0
        if self._arming_started_s is not None and tlm is not None and tlm.phase == PicoPhase.ARMING:
            arm_rem = max(0.0, 2.0 - (now - self._arming_started_s))

        if (
            self._estop_unconfirmed
            and tlm is not None
            and tlm.rx_time_s >= self._estop_issued_at_s
            and (now - tlm.rx_time_s) <= 0.25
            and tlm.phase in (PicoPhase.IDLE, PicoPhase.LOCKED)
        ):
            self._estop_unconfirmed = False
            self._estop_error = ""

        trm = self.controller.auto_trim
        required = self._toss_clearance(tlm)
        self._snapshot = {
            "server_time_s": round(now, 3),
            "sim": self.cfg.sim,
            "transport": self.cfg.transport,
            "usb_port": getattr(self.pico.transport, "path", self.cfg.usb_port) if self.cfg.transport == "usb" else None,
            "link_label": self._link_label,
            "i2c_bus": self.cfg.i2c_bus,
            "loop_hz": round(self._loop_hz, 1),
            "loop_max_ms": round(max(self._loop_ms, default=0), 2),
            "loop_overruns": sum(ms > 20 for ms in self._loop_ms),
            "models": sorted(self.controller.sessions),
            "hover_only": bool(self.cfg.hover_only),
            "require_idle_spin": bool(self.cfg.hover_only),
            "idle_spin": bool(self._idle_spin_active),
            "usb_waiting": bool(self._usb_waiting),
            "gamepad": {
                "connected": bool(self.gamepad is not None and self.gamepad.connected),
                "name": self.gamepad.device_name if self.gamepad is not None else "",
                "disconnected": bool(self.gamepad is not None and self.gamepad.disconnected),
            },
            "leg_control": self._legs_ready,
            "leg_mode": self._leg_mode,
            "has_sit_to_stand": bool(self.controller.has_sit_to_stand()),
            "trunk_imu_ok": bool(self._last_trunk_imu is not None),
            "leg_max_temp_c": round(self._leg_max_temp_c, 1),
            "i2c_errors": self._i2c_errors,
            "mode": self.pico_mode.name,
            "inherited_flight": self.pico.inherited_flight,
            "active_client_id": self.active_client_id,
            "arm_requested": self.arm.requested,
            "arming_remaining_s": round(arm_rem, 2),
            "killed": bool(self.controller.killed),
            "kill_reason": self.controller.kill_reason,
            "estop_unconfirmed": bool(self._estop_unconfirmed),
            "estop_error": self._estop_error,
            "tethered_max_z_m": round(self.tethered_max_z_m, 3),
            "max_throttle": round(self.max_throttle, 3),
            "safety": {
                "indoor_safe_mode": self.indoor_safe_mode,
                "indoor_tilt_cutoff_deg": round(self.indoor_tilt_cutoff_deg, 1),
                "toss_to_hover": self.toss_to_hover,
                "toss_delay_ms": int(self.toss_delay_ms),
                "toss_required_clearance_m": math.ceil(required * 100) / 100 if math.isfinite(required) else None,
                "foot_clearance_m": round(self.estimator.foot_clearance, 3),
                "vbat_landed_lock": bool(self.controller.vbat_landed_lock),
                "fc_handoff": bool(self.controller.fc_handoff),
                "toss_drop_cm": round(0.5 * 9.81 * (self.toss_delay_ms / 1000.0) ** 2 * 100.0, 1),
            },
            "overrides": {
                "allow_no_tof": self.allow_no_tof,
                "allow_no_vbat": self.allow_no_vbat,
                "allow_partial_servos": self.allow_partial_servos,
            },
            "robotd": self.robotd.status(),
            "leg_servos": self.leg_servo_status,
            "body_vbat_v": None if self._body_vbat_v is None else round(float(self._body_vbat_v), 2),
            "head_hold": {
                "available": self._head_bus is not None,
                "active": bool(self._head_hold_active),
                "max_temp_c": round(self._head_max_temp_c, 1),
            },
            "fc": None if tlm is None else {
                "version": tlm.version,
                "seq": tlm.seq,
                "mode": tlm.mode.name,
                "phase": tlm.phase.name,
                "fault": tlm.fault.name,
                "rx_time_s": tlm.rx_time_s,
                "age_ms": round(max(0.0, (time.monotonic() - tlm.rx_time_s) * 1000.0), 1),
                "bench_only": tlm.bench_only,
                "interlock_closed": tlm.interlock_closed and not tlm.bench_only,
                "imu_ok": bool(tlm.imu_ok),
                "tof_valid": bool(tlm.tof_valid),
                "flow_valid": bool(tlm.flow_valid),
                "servo_l_ok": bool(tlm.servo_l_ok),
                "servo_r_ok": bool(tlm.servo_r_ok),
                "vbat_v": round(tlm.vbat_v, 2),
                "vbat_low": bool(6.0 <= tlm.vbat_v < LOW_VBAT_V),
                "vbat_crit": bool(6.0 <= tlm.vbat_v < CRIT_VBAT_V),
                "tof_mm": round(tlm.tof_m * 1000.0, 1),
                "baro_ok": bool(tlm.baro_ok),
                "baro_alt_m": round(tlm.baro_alt_m, 3),
                "flow_vx": round(tlm.flow_vx_cms_at_1m, 1),
                "flow_vy": round(tlm.flow_vy_cms_at_1m, 1),
                "flow_q": int(tlm.flow_quality),
                "accel": [round(v, 2) for v in tlm.accel_mps2],
                "gyro": [round(v, 3) for v in tlm.gyro_rad_s],
                "tilt_l_deg": None if tlm.tilt_l_rad is None else round(math.degrees(tlm.tilt_l_rad), 1),
                "tilt_r_deg": None if tlm.tilt_r_rad is None else round(math.degrees(tlm.tilt_r_rad), 1),
            },
            "state": {
                "roll_deg": round(roll_deg, 1),
                "pitch_deg": round(pitch_deg, 1),
                "yaw_deg": round(yaw_deg, 1),
                "z_est_m": round(z_est_m, 3),
                "z_agl_m": round(float(self.estimator.agl_z), 3),
                "terrain_z_m": round(float(self.estimator.terrain_z), 3),
                "z_target_m": round(
                    min(float(self.controller.z), self.tethered_max_z_m)
                    if self.controller.phase == "ground"
                    else float(self.controller.z),
                    3,
                ),
                "vx_mps": round(vx_est, 2),
                "vy_mps": round(vy_est, 2),
                "vz_mps": round(vz_est, 2),
                "ctrl_phase": self.controller.phase,
                "ctrl_submode": (
                    "idle_spin"
                    if (self._idle_spin_active and self.controller.phase == "ground")
                    else (out.submode if out is not None else ("bench" if self.pico_mode == PicoMode.BENCH_SAFE else "ground"))
                ),
                "autoland": bool(self.controller.auto_land or self.controller.pending_auto_land),
                "thr_l_pct": round(self._last_thr_cmd[0] * 100.0, 1),
                "thr_r_pct": round(self._last_thr_cmd[1] * 100.0, 1),
                "force_l_n": round(self._last_force_cmd[0], 2),
                "force_r_n": round(self._last_force_cmd[1], 2),
                "cmd_tilt_l_deg": round(math.degrees(self._last_tilt_cmd[0]), 1),
                "cmd_tilt_r_deg": round(math.degrees(self._last_tilt_cmd[1]), 1),
            },
            "bench": {
                "tilt_l_deg": round(self._bench_tilt_l_deg, 1),
                "tilt_r_deg": round(self._bench_tilt_r_deg, 1),
                "neutral_l_deg": round(self.pico.tilt_neutral_offset_deg[0], 1),
                "neutral_r_deg": round(self.pico.tilt_neutral_offset_deg[1], 1),
                "sweep_active": self._bench_sweep_start_s is not None,
            },
            "auto_trim": {
                "col_n": round(trm.col_n, 2),
                "diff_n": round(trm.diff_n, 2),
                "pitch_deg": round(math.degrees(trm.pitch_rad), 2),
                "balance_tilt_deg": round(math.degrees(trm.balance_tilt_rad), 2),
                "yaw_deg": round(math.degrees(trm.yaw_rad), 2),
                "learned_ticks": int(trm.learned_ticks),
            },
            "prearm": prearm,
            "imu_checks": dict(self._imu_checks),
            "blackbox_file": self._blackbox.last_file,
            "events": list(self._events)[-20:],
        }
        self._snapshot_bytes = json.dumps(self._snapshot, ensure_ascii=False).encode("utf-8")

    # --- Public API Actions (called from HTTP handler threads) ---

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._snapshot)

    def get_snapshot_bytes(self) -> bytes:
        with self._lock:
            return self._snapshot_bytes

    def heartbeat(self, client_id: str | None, rx_time_s: float | None) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            owner = self.arm.requested and self._is_control_owner_locked(client_id)
            tlm = self.pico.last_telemetry
            fresh = (
                isinstance(rx_time_s, (int, float)) and tlm is not None
                and now - tlm.rx_time_s <= TLM_LINK_LOST_S
                and now - CONTROL_LEASE_S <= rx_time_s <= tlm.rx_time_s
            )
            if owner and fresh:
                # Only the time of the last frame seen by the pilot advances the lease.
                self.last_heartbeat_s = max(self.last_heartbeat_s, rx_time_s)
            return {"ok": bool(owner and fresh), "owner": owner, "server_time_s": round(now, 3)}

    def set_mode(self, mode_name: str) -> tuple[int, dict[str, Any]]:
        mode_u = str(mode_name).upper()
        if mode_u not in ("BENCH_SAFE", "FLIGHT"):
            return 400, {"ok": False, "error": f"不支持的模式: {mode_name}"}
        with self._pico_lock, self._lock:
            if self.controller.killed:
                return 409, {"ok": False, "error": "处于急停锁定状态，请先点「复位急停」后再切换运行模式"}
            tlm = self.pico.last_telemetry
            if self.arm.requested or (tlm is not None and tlm.phase not in (PicoPhase.LOCKED, PicoPhase.IDLE)):
                return 409, {"ok": False, "error": "请先上锁（IDLE/LOCKED）后再切换运行模式"}
            target = PicoMode[mode_u]
            if tlm is None or not self._read_ok or time.monotonic() - tlm.rx_time_s > TLM_MAX_AGE_S:
                return 409, {"ok": False, "error": "等待实时飞控状态"}
            if target == PicoMode.FLIGHT and (tlm.bench_only or not tlm.interlock_closed):
                return 409, {"ok": False, "error": "台架固件或遥控联锁未授权，不能选择 Flight"}
            try:
                self.pico.send_idle(mode=target)
            except (ValueError, OSError):
                self._read_ok = False
                return 503, {"ok": False, "error": "飞控未确认模式"}
            self.pico_mode = target
            self._bench_tilt_l_deg = 0.0
            self._bench_tilt_r_deg = 0.0
            self._bench_out_l_deg = 0.0
            self._bench_out_r_deg = 0.0
            self._bench_sweep_start_s = None
            self.controller.reset()
            self._log("info", f"已切换至 {'悬停试飞 (FLIGHT)' if mode_u == 'FLIGHT' else '台架联调 (BENCH_SAFE)'} 模式")
            return 200, {"ok": True, "mode": mode_u}

    def update_config(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if not self._is_control_owner_locked(payload.get("client_id")):
                return 409, {"ok": False, "error": "仅主控端可调整限高"}
            if self.arm.requested and payload.keys() - {"client_id", "tethered_max_z_m"}:
                return 409, {"ok": False, "error": "请先上锁再更改安全设置"}
            indoor = bool(payload.get("indoor_safe_mode", self.indoor_safe_mode))
            toss = bool(payload.get("toss_to_hover", self.toss_to_hover and not indoor))
            if indoor and toss:
                return 409, {"ok": False, "error": "室内模式禁止抛飞"}
            delay = int(round(float(payload.get("toss_delay_ms", self.toss_delay_ms))))
            delay = max(140, min(280, delay))
            cap = quantize_flight_throttle_cap(payload.get("max_throttle", self.max_throttle))
            if toss and not self.arm.requested:
                tlm = self.pico.last_telemetry
                if tlm is None or not tilt_centered(tlm) or tlm.vbat_v < MIN_FLIGHT_VBAT_V:
                    return 409, {"ok": False, "error": "抛飞需双倾转舵机回中及正常电压"}
                peak = self.cal.max_available_force(cap, tlm.vbat_v)
                required = self.controller.toss_required_clearance_m(delay, peak)
                if not self._toss_height_ok(required, time.monotonic()):
                    return 409, {"ok": False, "error": "抛飞制动净空不足或有效测距不连续"}
            if "tethered_max_z_m" in payload:
                val = float(payload["tethered_max_z_m"])
                self.tethered_max_z_m = max(0.15, min(2.00, val))
                self.controller.tethered_max_z_m = self.tethered_max_z_m
            self.max_throttle = cap
            self.peak_thr = min(cap, self.cal.max_calibrated_throttle)
            self.indoor_safe_mode = indoor
            self.toss_to_hover = toss
            self.toss_delay_ms = delay
            for flag in ("allow_no_tof", "allow_no_vbat", "allow_partial_servos"):
                if flag in payload:
                    setattr(self, flag, bool(payload[flag]))
            return 200, {
                "ok": True,
                "tethered_max_z_m": self.tethered_max_z_m,
                "max_throttle": self.max_throttle,
                "indoor_safe_mode": self.indoor_safe_mode,
                "toss_to_hover": self.toss_to_hover,
                "toss_delay_ms": self.toss_delay_ms,
            }

    def arm_request(self, client_id: str | None) -> tuple[int, dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            tlm = self.pico.last_telemetry
            if self.arm.requested or (tlm is not None and tlm.phase in (PicoPhase.ARMING, PicoPhase.ACTIVE, PicoPhase.FAILSAFE)):
                return 409, {"ok": False, "error": "当前已处于解锁或飞行状态，禁止重复发起解锁"}
            prearm = self._evaluate_prearm_locked(tlm, now)
            if self.pico_mode == PicoMode.BENCH_SAFE:
                if not prearm["can_arm_bench"]:
                    msg = "；".join(prearm["reasons_bench"])
                    self._log("err", f"拒绝解锁 (BENCH_SAFE): {msg}")
                    return 409, {"ok": False, "error": msg}
            else:
                if not prearm["can_arm_flight"]:
                    msg = "；".join(prearm["reasons_flight"])
                    self._log("err", f"拒绝解锁 (FLIGHT): {msg}")
                    return 409, {"ok": False, "error": msg}

            if not client_id:
                return 409, {"ok": False, "error": "解锁需要主控页面标识"}
            self.active_client_id = str(client_id)
            self._arm_started_s = now
            self._control_seq = 0
            self.last_heartbeat_s = now
            self._pending_autoland = False
            self._ctrl_expires_s = 0.0
            self._heartbeat_tripped = False
            self._servo_fault_autoland = False
            self._servo_fault_logged = False
            self._ctrl_up = 0.0
            self._ctrl_down = 0.0
            self._takeoff_pulse_until_s = 0.0
            self._idle_spin_active = False
            self._bench_sweep_start_s = None
            self._bench_tilt_l_deg = self._bench_tilt_r_deg = 0.0
            self._bench_out_l_deg = self._bench_out_r_deg = 0.0
            self.estimator.reset_ground_origin()
            self.controller.reset()
            self.arm.requested = True
            self.arm.engaged = False
            self._log("ok", f"发起 {self.pico_mode.name} 解锁（2.0 s 中立自检倒计时）")
            return 200, {"ok": True}

    def disarm_request(self, client_id: str | None) -> tuple[int, dict[str, Any]]:
        with self._pico_lock, self._lock:
            if not self._is_control_owner_locked(client_id):
                return 409, {"ok": False, "error": "仅主控端可上锁"}
            if self.controller.phase != "ground" or self.controller.fc_handoff or self.pico.inherited_flight:
                return 409, {"ok": False, "error": "空中请先平稳降落，紧急情况可直接急停"}
            self.arm.kill()
            self._servo_fault_autoland = False
            self._servo_fault_logged = False
            self._ctrl_up = 0.0
            self._ctrl_down = 0.0
            self._takeoff_pulse_until_s = 0.0
            self._idle_spin_active = False
            self._bench_sweep_start_s = None
            if not self.controller.killed:
                self.controller.reset()
            confirmed, phase, error = self._confirm_fc_stop_locked("上锁请求")
            if not confirmed:
                return 503, {"ok": False, "fc_confirmed": False, "phase": phase, "error": error}
            return 200, {"ok": True, "fc_confirmed": True, "phase": phase}

    def estop(self) -> tuple[int, dict[str, Any]]:
        with self._pico_lock, self._lock:
            self.controller.killed = True
            self.controller.kill_reason = "operator_estop"
            self.arm.kill()
            self._servo_fault_autoland = False
            self._ctrl_up = 0.0
            self._ctrl_down = 0.0
            self._ctrl_vx = 0.0
            self._ctrl_strafe = 0.0
            self._ctrl_wz = 0.0
            self._takeoff_pulse_until_s = 0.0
            self._bench_sweep_start_s = None
            if self.controller.phase == "ground":
                self._set_legs_limp_locked("触发急停，腿部已自动卸力")
            self._step_head_hold_locked(False, time.monotonic())
            try:
                self.pico.motor_stop(timeout_s=0.15)
            except Exception:
                pass
            fc_confirmed, ack_phase, err_msg = self._confirm_fc_stop_locked("触发紧急停机 (E-STOP)")
            if fc_confirmed:
                return 200, {"ok": True, "host_killed": True, "fc_confirmed": True, "phase": ack_phase}
            return 503, {"ok": False, "host_killed": True, "fc_confirmed": False, "phase": ack_phase, "error": err_msg}

    def _stopped_locked(self) -> bool:
        tlm = self.pico.last_telemetry
        return (
            not self.arm.requested and not self._estop_unconfirmed
            and tlm is not None and tlm.phase in (PicoPhase.IDLE, PicoPhase.LOCKED)
            and time.monotonic() - tlm.rx_time_s <= TLM_LINK_LOST_S
        )

    def confirm_battery_swap(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            tlm = self.pico.last_telemetry
            if tlm is None or not self._stopped_locked() or not self.estimator.grounded_est or not tlm.tof_valid:
                return 409, {"ok": False, "error": "换电复位需要已上锁、有效测距并确认在地面"}
            if tlm.vbat_crit or tlm.vbat_v < MIN_FLIGHT_VBAT_V:
                return 409, {"ok": False, "error": "新电池电压不足"}
            if not self.controller.vbat_landed_lock or not self.controller.confirm_battery_swap():
                return 409, {"ok": False, "error": "当前不处于可复位的低压锁定状态"}
            self._log("info", "操作员已确认更换电池，保持上锁")
            return 200, {"ok": True}

    def reset_estop(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if not self.controller.killed or not self._stopped_locked():
                return 409, {"ok": False, "error": "复位需要急停锁定和飞控停机确认"}
            self._servo_fault_autoland = False
            self._servo_fault_logged = False
            self.controller.reset()
            self._estop_unconfirmed = False
            self._estop_error = ""
            self._snapshot["killed"] = False
            self._snapshot["arm_requested"] = False
            self._snapshot["estop_unconfirmed"] = False
            self._snapshot["estop_error"] = ""
            self._log("info", "已复位软件急停，当前保持上锁安全态")
            return 200, {"ok": True}

    def _accept_control(self, seq: int, rx: float, now: float) -> bool:
        tlm = self.pico.last_telemetry
        if (not self.arm.requested or self._heartbeat_tripped or self.controller.killed
                or self._estop_unconfirmed or self.controller.fc_handoff or not self._read_ok
                or tlm is None or tlm.phase != PicoPhase.ACTIVE or tlm.mode != PicoMode.FLIGHT
                or now - tlm.rx_time_s > TLM_MAX_AGE_S or now - self.last_heartbeat_s > CONTROL_LEASE_S
                or not isinstance(seq, int) or seq <= self._control_seq
                or not isinstance(rx, (float, int)) or not self._arm_started_s <= rx <= tlm.rx_time_s
                or now - rx > CONTROL_LEASE_S):
            return False
        self._control_seq = seq
        return True

    def _toggle_idle_spin_locked(self, tlm: PicoTelemetry | None, now: float) -> tuple[int, dict[str, Any]]:
        if self.pico_mode != PicoMode.FLIGHT:
            return 409, {"ok": False, "error": "仅在 FLIGHT 模式下支持怠速预转"}
        if not self.arm.requested or tlm is None or tlm.phase != PicoPhase.ACTIVE:
            return 409, {"ok": False, "error": "请先解锁并等待 2 秒进入 ACTIVE"}
        if self.controller.killed:
            return 409, {"ok": False, "error": "急停未复位"}
        if self.controller.phase != "ground" or self.controller.fc_handoff:
            return 409, {"ok": False, "error": "仅在地面静止时可切换怠速状态"}
        if self._idle_spin_active:
            self._idle_spin_active = False
            self._log("info", "已退出怠速预转，双桨停转")
            return 200, {"ok": True, "idle_spin": False}
        prearm = self._evaluate_prearm_locked(tlm, now)
        if not prearm["can_launch"]:
            msg = "；".join(prearm["launch_reasons"])
            self._log("err", f"拒绝进入怠速（安全门禁未通过）: {msg}")
            return 409, {"ok": False, "error": msg}
        self._idle_spin_active = True
        self.estimator.reset_ground_origin()
        self._log("ok", f"已进入怠速预转 ({IDLE_SPIN_THROTTLE * 100:.0f}% 油门)：确认双桨平稳后按 R2 起飞，再按 ✕ 停转，L1+R1 急停")
        return 200, {"ok": True, "idle_spin": True}

    def toggle_idle_spin(self, client_id: str | None) -> tuple[int, dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if not self._is_control_owner_locked(client_id):
                return 409, {"ok": False, "error": f"当前控制权由主控端 ({self.active_client_id}) 持有"}
            return self._toggle_idle_spin_locked(self.pico.last_telemetry, now)

    def trigger_takeoff(self, client_id: str | None, seq: int, rx: float) -> tuple[int, dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            tlm = self.pico.last_telemetry
            if self.pico_mode != PicoMode.FLIGHT:
                return 409, {"ok": False, "error": "仅在 FLIGHT 模式下可执行起飞"}
            if not self.arm.requested or tlm is None or tlm.phase != PicoPhase.ACTIVE:
                return 409, {"ok": False, "error": "请先解锁并等待 2 秒进入 ACTIVE 后再起飞"}
            if self.controller.killed:
                return 409, {"ok": False, "error": "急停未复位"}
            if not self._is_control_owner_locked(client_id):
                return 409, {"ok": False, "error": f"当前控制权由主控端 ({self.active_client_id}) 持有，无法起飞"}
            if self.controller.phase != "ground" or self.controller.fc_handoff or now < self._takeoff_pulse_until_s:
                return 409, {"ok": False, "error": "已进入起飞或飞行阶段，无法重复起飞"}
            if self.toss_to_hover:
                return 409, {"ok": False, "error": "抛飞待命期间禁止普通起飞"}
            if self.controller.post_land_wait_neutral or self.controller.sim_time < self.controller.post_land_cooldown_until:
                return 409, {"ok": False, "error": "着地后请先回中并等待 1 秒"}
            if self.cfg.hover_only and not self._idle_spin_active:
                return 409, {"ok": False, "error": "请先点击「进入怠速 (18%)」或按手柄 ✕ 键进入怠速状态后再起飞"}
            prearm = self._evaluate_prearm_locked(tlm, now)
            if not prearm["can_launch"]:
                msg = "；".join(prearm["launch_reasons"])
                self.arm.kill()
                self._log("err", f"拒绝一键起飞（安全门禁失效）: {msg}")
                return 409, {"ok": False, "error": msg}
            if not self._accept_control(seq, rx, now):
                return 409, {"ok": False, "error": "起飞请求过期或控制链异常"}
            self._takeoff_pulse_until_s = now + TAKEOFF_PULSE_S
            self._log("ok", f"一键起飞指令已下发（限高 {self.tethered_max_z_m:.2f} m）")
            return 200, {"ok": True}

    def trigger_autoland(self, client_id: str | None) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if not self.arm.requested or not self._is_control_owner_locked(client_id):
                return 409, {"ok": False, "error": "仅已解锁的主控端可请求降落"}
            if self.controller.phase == "ground" or self.controller.fc_handoff:
                return 409, {"ok": False, "error": "当前未在上位机飞行控制中"}
            self._takeoff_pulse_until_s = 0.0
            self._ctrl_expires_s = 0.0
            self._ctrl_up = 0.0
            self._arm_started_s = time.monotonic()
            self._pending_autoland = True
            self._log("info", "一键平稳降落 (AutoLand) 已触发")
            return 200, {"ok": True}

    def set_flight_control(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            cid = payload.get("client_id")
            if not self._is_control_owner_locked(cid):
                return 409, {"ok": False, "error": f"当前控制权由主控端 ({self.active_client_id}) 持有"}
            if not self.arm.requested or self.pico_mode != PicoMode.FLIGHT or self.controller.fc_handoff:
                return 409, {"ok": False, "error": "当前无法控制飞行"}
            if self.toss_to_hover and self.controller.phase == "ground":
                return 409, {"ok": False, "error": "抛飞待命期间禁止手动操纵"}
            if not self._accept_control(payload.get("seq"), payload.get("rx_time_s"), now):
                return 409, {"ok": False, "error": "操纵请求过期或顺序异常"}
            self._ctrl_up = max(0.0, min(1.0, float(payload.get("up", 0.0))))
            self._ctrl_down = max(0.0, min(1.0, float(payload.get("down", 0.0))))
            self._ctrl_vx = max(-0.30, min(0.30, float(payload.get("vx", 0.0))))
            self._ctrl_strafe = max(-0.50, min(0.50, float(payload.get("strafe", 0.0))))
            self._ctrl_wz = max(-0.80, min(0.80, float(payload.get("wz", 0.0))))
            self._ctrl_expires_s = payload['rx_time_s'] + CONTROL_LEASE_S
            return 200, {"ok": True}

    def set_bench_control(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if self.pico_mode != PicoMode.BENCH_SAFE:
                return 409, {"ok": False, "error": "仅在 BENCH_SAFE 模式下可用台架控制"}
            cid = payload.get("client_id")
            if not self._is_control_owner_locked(cid):
                return 409, {"ok": False, "error": f"当前控制权由主控端 ({self.active_client_id}) 持有"}
            tlm = self.pico.last_telemetry
            if not self.arm.requested or tlm is None or tlm.phase != PicoPhase.ACTIVE:
                return 409, {"ok": False, "error": "请先解锁台架并等待 ACTIVE"}
            if payload.get("thr_l_pct") or payload.get("thr_r_pct"):
                return 409, {"ok": False, "error": "台架模式仅接受零油门"}
            if "tilt_l_deg" in payload:
                self._bench_tilt_l_deg = max(-BENCH_MAX_TILT_DEG, min(BENCH_MAX_TILT_DEG, float(payload["tilt_l_deg"])))
                self._bench_sweep_start_s = None
            if "tilt_r_deg" in payload:
                self._bench_tilt_r_deg = max(-BENCH_MAX_TILT_DEG, min(BENCH_MAX_TILT_DEG, float(payload["tilt_r_deg"])))
                self._bench_sweep_start_s = None
            if payload.get("start_sweep"):
                self._bench_sweep_stage = 0
                self._bench_sweep_start_s = now
                self._log("info", "开始台架舵机自动摆动自检（0% 油门，+45°/-45°/差动/回中）")
            return 200, {"ok": True}

    def servo_neutral_action(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action", "set")).lower()
        side = str(payload.get("side", "both")).upper()
        if side not in ("BOTH", "L", "R"):
            return 400, {"ok": False, "error": f"不支持的舵机选择: {side}"}
        ids = (21, 22) if side == "BOTH" else ((21,) if side == "L" else (22,))
        with self._pico_lock, self._lock:
            cid = payload.get("client_id")
            if not self._is_control_owner_locked(cid):
                return 409, {"ok": False, "error": f"当前控制权由主控端 ({self.active_client_id}) 持有"}

            if action == "reset":
                tlm = self.pico.last_telemetry
                if self.arm.requested or (tlm is not None and tlm.phase not in (PicoPhase.IDLE, PicoPhase.LOCKED)):
                    return 409, {"ok": False, "error": "清除舵机硬件中位偏置 (Reg 31=0) 请先上锁卸力 (IDLE)"}
                presents: dict[int, int] = {}
                for sid in ids:
                    ok, present, detail = self.pico.reset_servo_midpoint(sid)
                    if not ok:
                        return 503, {"ok": False, "error": f"舵机 ID {sid} 清除硬件中位失败: {detail}"}
                    presents[sid] = present
                # Also clear any legacy host-side software offset
                cur_l, cur_r = self.pico.tilt_neutral_offset_deg
                new_l = 0.0 if side in ("BOTH", "L") else cur_l
                new_r = 0.0 if side in ("BOTH", "R") else cur_r
                self.pico.set_tilt_neutral_offset_deg(new_l, new_r)
                if side in ("BOTH", "L"):
                    self._bench_tilt_l_deg = 0.0
                    self._bench_out_l_deg = 0.0
                if side in ("BOTH", "R"):
                    self._bench_tilt_r_deg = 0.0
                    self._bench_out_r_deg = 0.0
                self._bench_sweep_start_s = None
                if self.cfg.servo_neutral_file:
                    p = Path(self.cfg.servo_neutral_file)
                    try:
                        if p.exists():
                            p.unlink()
                    except OSError:
                        pass
                try:
                    self.pico.read_telemetry()
                except (OSError, ValueError):
                    pass
                self._log("info", f"已清除舵机硬件中位偏置 (Reg 31=0): {presents}")
                return 200, {
                    "ok": True,
                    "mode": "hardware",
                    "tilt_l_offset_deg": 0.0,
                    "tilt_r_offset_deg": 0.0,
                    "present_l": presents.get(21),
                    "present_r": presents.get(22),
                }

            if action != "set":
                return 400, {"ok": False, "error": f"未知操作: {action}"}

            tlm = self.pico.last_telemetry
            if tlm is None or not self._read_ok:
                return 503, {"ok": False, "error": "飞控遥测无效，无法执行舵机中位校准"}
            is_relaxed = (not self.arm.requested) and (tlm.phase in (PicoPhase.IDLE, PicoPhase.LOCKED))
            is_bench_active = (
                self.pico_mode == PicoMode.BENCH_SAFE
                and self.arm.requested
                and tlm.phase == PicoPhase.ACTIVE
            )
            if not (is_relaxed or is_bench_active):
                return 409, {"ok": False, "error": "请先上锁卸力 (IDLE) 后手扶标定，或在 BENCH_SAFE ACTIVE 态标定"}
            if side in ("BOTH", "L") and not tlm.servo_l_ok:
                return 409, {"ok": False, "error": "左舵机 (ID 21) 未在线，无法设置中位"}
            if side in ("BOTH", "R") and not tlm.servo_r_ok:
                return 409, {"ok": False, "error": "右舵机 (ID 22) 未在线，无法设置中位"}

            presents = {}
            for sid in ids:
                ok, present, detail = self.pico.calibrate_servo_midpoint(sid)
                if not ok:
                    return 503, {"ok": False, "error": f"舵机 ID {sid} 硬件中位校准失败: {detail}"}
                presents[sid] = present

            # Hardware encoder is now calibrated to 2048 (0.0 deg) in NVS: clear legacy software offset on calibrated side(s)
            cur_l, cur_r = self.pico.tilt_neutral_offset_deg
            new_off_l = 0.0 if side in ("BOTH", "L") else cur_l
            new_off_r = 0.0 if side in ("BOTH", "R") else cur_r
            self.pico.set_tilt_neutral_offset_deg(new_off_l, new_off_r)
            if side in ("BOTH", "L"):
                self._bench_tilt_l_deg = 0.0
                self._bench_out_l_deg = 0.0
            if side in ("BOTH", "R"):
                self._bench_tilt_r_deg = 0.0
                self._bench_out_r_deg = 0.0
            self._bench_sweep_start_s = None
            if self.cfg.servo_neutral_file:
                p = Path(self.cfg.servo_neutral_file)
                try:
                    if p.exists() and new_off_l == 0.0 and new_off_r == 0.0:
                        p.unlink()
                except OSError:
                    pass
            if is_bench_active:
                try:
                    self.pico.send_command(
                        PicoMode.BENCH_SAFE,
                        0.0,
                        0.0,
                        math.radians(self._bench_out_l_deg),
                        math.radians(self._bench_out_r_deg),
                        enable=True,
                        read_back=False,
                    )
                except (OSError, ValueError):
                    pass
            try:
                self.pico.read_telemetry()
            except (OSError, ValueError):
                pass
            state_tag = "卸力手动" if is_relaxed else "台架解锁"
            self._log(
                "ok",
                f"舵机硬件中位校准成功 [{state_tag}] (Reg40=128 → 2048): "
                + ", ".join(f"ID{k}={v}" for k, v in presents.items())
                + "，两侧保持完整 ±90° 行程",
            )
            return 200, {
                "ok": True,
                "mode": "hardware",
                "relaxed": is_relaxed,
                "side": side,
                "tilt_l_offset_deg": round(new_off_l, 1),
                "tilt_r_offset_deg": round(new_off_r, 1),
                "present_l": presents.get(21),
                "present_r": presents.get(22),
            }

    def motor_test_action(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action", "bump")).lower()
        with self._pico_lock, self._lock:
            if action == "stop":
                ok, detail = self.pico.motor_stop()
                self._log("info", "已停止拆桨电机转向点动")
                return (200 if ok else 503), {"ok": ok, "detail": detail}
            if action != "bump":
                return 400, {"ok": False, "error": f"未知电机测试操作: {action}"}
            if payload.get("props_removed") is not True:
                return 400, {"ok": False, "error": "必须勾选确认「已拆桨」才能点动测试电机转向"}
            if self.controller.killed:
                return 409, {"ok": False, "error": "处于急停锁定状态，请先复位急停"}
            if self.pico_mode != PicoMode.BENCH_SAFE:
                return 409, {"ok": False, "error": "仅在 BENCH_SAFE 模式下允许拆桨电机点动"}
            tlm = self.pico.last_telemetry
            if tlm is None or not self._read_ok:
                return 503, {"ok": False, "error": "飞控遥测无效"}
            is_relaxed = (not self.arm.requested) and (tlm.phase in (PicoPhase.IDLE, PicoPhase.LOCKED))
            is_bench_active = self.arm.requested and tlm.phase == PicoPhase.ACTIVE
            if not (is_relaxed or is_bench_active):
                return 409, {"ok": False, "error": "请在 IDLE 态或 BENCH_SAFE ACTIVE（舵机上力保平）态下点动测转向"}
            if is_bench_active and not self._is_control_owner_locked(payload.get("client_id")):
                return 409, {"ok": False, "error": f"当前控制权由主控端 ({self.active_client_id}) 持有"}
            side = str(payload.get("side", "")).upper()
            if side not in ("L", "R"):
                return 400, {"ok": False, "error": f"请选择单侧电机 (L 或 R)，收到: {side}"}
            try:
                pct = int(round(float(payload.get("pct", 8))))
                dur_ms = int(round(float(payload.get("duration_ms", 1000))))
            except (TypeError, ValueError):
                return 400, {"ok": False, "error": "油门百分比或点动时长格式错误"}
            if pct < 1 or pct > 15:
                return 400, {"ok": False, "error": "拆桨转向测试油门硬上限为 1% ~ 15%"}
            if dur_ms < 100 or dur_ms > 2000:
                return 400, {"ok": False, "error": "单次点动时长硬上限为 100 ~ 2000 ms"}
            ok, detail = self.pico.motor_bump(side, pct, dur_ms)
            if not ok:
                return 503, {"ok": False, "error": f"电机点动失败: {detail}"}
            exp = "左电机 L (PWM1，俯视应逆时针 CCW)" if side == "L" else "右电机 R (PWM2，俯视应顺时针 CW)"
            self._log("ok", f"拆桨转向点动: {exp} · {pct}% × {dur_ms} ms")
            return 200, {"ok": True, "side": side, "pct": pct, "duration_ms": dur_ms, "detail": detail}

    def run_imu_check(self, step: str) -> tuple[int, dict[str, Any]]:
        if step not in ("flat", "nose_up", "left_up"):
            return 400, {"ok": False, "error": f"不支持的 IMU 检测项: {step}"}
        with self._lock:
            if self.arm.requested:
                return 409, {"ok": False, "error": "请先上锁再做 IMU 方向自检"}
            samples = list(self._recent_tlm)[-25:]
        if len(samples) < 5:
            return 503, {"ok": False, "error": "有效飞控遥测样本不足，请稍后再试"}
        accels = [s.accel_mps2 for s in samples]
        gyros = [s.gyro_rad_s for s in samples]
        ok, detail = imu_sign_check(step, accels, gyros)
        res = {"step": step, "ok": ok, "detail": detail, "ts": time.strftime("%H:%M:%S")}
        with self._lock:
            self._imu_checks[step] = res
            self._log("ok" if ok else "err", f"IMU 自检 [{step}]: {'PASS' if ok else 'FAIL'} ({detail})")
        return 200, {"ok": True, "result": res}

    def auto_trim_action(self, action: str) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if action == "reset":
                if self.arm.requested or self.controller.phase != "ground":
                    return 409, {"ok": False, "error": "已解锁或飞行中禁止清零四轴自配平，请先降落并上锁"}
                self.controller.auto_trim = AutoTrimState()
                if self.cfg.auto_trim_file and Path(self.cfg.auto_trim_file).exists():
                    try:
                        Path(self.cfg.auto_trim_file).unlink()
                    except OSError:
                        pass
                self._log("info", "四轴自配平参数已清零")
                return 200, {"ok": True}
            if action == "save":
                if not self.cfg.auto_trim_file:
                    return 400, {"ok": False, "error": "未配置 auto_trim.json 路径"}
                self.controller.auto_trim.save(self.cfg.auto_trim_file)
                self._log("ok", f"已保存四轴自配平参数 -> {self.cfg.auto_trim_file}")
                return 200, {"ok": True}
            return 400, {"ok": False, "error": f"未知操作: {action}"}

    def legs_action(self, action: str) -> tuple[int, dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if self.servos is None:
                return 409, {"ok": False, "error": "当前未接管腿部舵机总线（需以 --with-leg-servos 启动）"}
            if self.arm.requested or self.controller.phase != "ground":
                return 409, {"ok": False, "error": "飞行解锁或空中状态下禁止手动切换腿部起立/卸力"}
            if self.controller.killed:
                return 409, {"ok": False, "error": "处于急停锁定状态，请先复位急停"}
            if action in ("stand", "sit_to_stand"):
                if self._leg_mode != "limp":
                    return 200, {"ok": True, "leg_mode": self._leg_mode}
                ok, msg = self._begin_soft_homing_locked(self.pico.last_telemetry, now, prefer_homing=False)
                return (200 if ok else 409), {"ok": ok, "message": msg, "leg_mode": self._leg_mode}
            if action == "homing":
                if self._leg_mode != "limp":
                    return 200, {"ok": True, "leg_mode": self._leg_mode}
                ok, msg = self._begin_soft_homing_locked(self.pico.last_telemetry, now, prefer_homing=True)
                return (200 if ok else 409), {"ok": ok, "message": msg, "leg_mode": self._leg_mode}
            if action == "limp":
                self._set_legs_limp_locked("网页请求腿部卸力休息")
                return 200, {"ok": True, "leg_mode": self._leg_mode}
            return 400, {"ok": False, "error": f"未知腿部指令: {action}"}

    def robotd_action(self, action: str) -> tuple[int, dict[str, Any]]:
        if action not in ("stop", "start"):
            return 400, {"ok": False, "error": f"未知操作: {action}"}
        with self._lock:
            if self.arm.requested or self.pico.inherited_flight or self.servos is not None:
                return 409, {"ok": False, "error": "飞行或上位机占用腿部总线时禁止切换 robotd"}
        ok, msg = self.robotd.set_running(start=(action == "start"))
        self._log("ok" if ok else "err", msg)
        return (200 if ok else 500), {"ok": ok, "message": msg, "robotd": self.robotd.status(force=True)}


def _make_handler(runtime: FlightWebRuntime):
    class FlightWebHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def handle(self) -> None:
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError, TimeoutError):
                return

        def log_message(self, fmt: str, *args: Any) -> None:  # silence noisy 20 Hz polling logs
            return

        def _send_json(self, code: int, data: dict[str, Any]) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_static(self, rel_path: str, content_type: str) -> None:
            fpath = (STATIC_DIR / rel_path).resolve()
            if not str(fpath).startswith(str(STATIC_DIR.resolve())) or not fpath.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
                return
            raw = fpath.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store, must-revalidate")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            if length > 65536:
                raise ValueError("request body too large")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_static("index.html", "text/html; charset=utf-8")
                return
            if path == "/styles.css":
                self._send_static("styles.css", "text/css; charset=utf-8")
                return
            if path == "/app.js":
                self._send_static("app.js", "application/javascript; charset=utf-8")
                return
            if path == "/api/state":
                body = runtime.get_snapshot_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                try:
                    while not runtime._stop_evt.is_set():
                        chunk = b"data: " + runtime.get_snapshot_bytes() + b"\n\n"
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        time.sleep(0.05)  # 20 Hz UI telemetry push
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return
            self._send_json(404, {"ok": False, "error": f"unknown endpoint: {path}"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"invalid JSON: {exc}"})
                return

            if path == "/api/heartbeat":
                self._send_json(200, runtime.heartbeat(body.get("client_id"), body.get("rx_time_s")))
            elif path == "/api/mode":
                code, res = runtime.set_mode(str(body.get("mode", "")))
                self._send_json(code, res)
            elif path == "/api/config":
                code, res = runtime.update_config(body)
                self._send_json(code, res)
            elif path == "/api/arm":
                code, res = runtime.arm_request(body.get("client_id"))
                self._send_json(code, res)
            elif path == "/api/disarm":
                code, res = runtime.disarm_request(body.get("client_id"))
                self._send_json(code, res)
            elif path == "/api/estop":
                code, res = runtime.estop()
                self._send_json(code, res)
            elif path == "/api/reset-estop":
                code, res = runtime.reset_estop()
                self._send_json(code, res)
            elif path == "/api/battery-swap":
                code, res = runtime.confirm_battery_swap()
                self._send_json(code, res)
            elif path == "/api/takeoff":
                code, res = runtime.trigger_takeoff(body.get("client_id"), body.get("seq"), body.get("rx_time_s"))
                self._send_json(code, res)
            elif path == "/api/idle-spin":
                code, res = runtime.toggle_idle_spin(body.get("client_id"))
                self._send_json(code, res)
            elif path == "/api/autoland":
                code, res = runtime.trigger_autoland(body.get("client_id"))
                self._send_json(code, res)
            elif path == "/api/control":
                code, res = runtime.set_flight_control(body)
                self._send_json(code, res)
            elif path == "/api/bench":
                code, res = runtime.set_bench_control(body)
                self._send_json(code, res)
            elif path in ("/api/bench/neutral", "/api/servo/neutral"):
                code, res = runtime.servo_neutral_action(body)
                self._send_json(code, res)
            elif path == "/api/bench/motor-test":
                code, res = runtime.motor_test_action(body)
                self._send_json(code, res)
            elif path == "/api/check/imu":
                code, res = runtime.run_imu_check(str(body.get("step", "")))
                self._send_json(code, res)
            elif path == "/api/autotrim":
                code, res = runtime.auto_trim_action(str(body.get("action", "")))
                self._send_json(code, res)
            elif path == "/api/legs/stand":
                code, res = runtime.legs_action("stand")
                self._send_json(code, res)
            elif path == "/api/legs/homing":
                code, res = runtime.legs_action("homing")
                self._send_json(code, res)
            elif path == "/api/legs/limp":
                code, res = runtime.legs_action("limp")
                self._send_json(code, res)
            elif path == "/api/system/robotd":
                code, res = runtime.robotd_action(str(body.get("action", "")))
                self._send_json(code, res)
            else:
                self._send_json(404, {"ok": False, "error": f"unknown endpoint: {path}"})

    return FlightWebHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


def serve_web_console(cfg: WebConsoleConfig) -> int:
    """Start the 50 Hz flight runtime + HTTP/SSE web console and block until SIGINT/SIGTERM."""
    runtime = FlightWebRuntime(cfg)
    server = ReusableThreadingHTTPServer((cfg.host, cfg.port), _make_handler(runtime))
    stop_called = False

    def _on_signal(_signum, _frame):
        nonlocal stop_called
        if not stop_called:
            stop_called = True
            threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    runtime.start()
    print(
        f"[web] WonderDuck 6S Flight Web Console listening on http://{cfg.host}:{cfg.port} "
        f"| {runtime._link_label} "
        f"| tethered_max_z={runtime.tethered_max_z_m:.2f}m max_thr={runtime.max_throttle:.2f}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        print("[web] Closing web console. Active flight stays with the F405.", flush=True)
        server.server_close()
        runtime.stop()
    return 0
