"""Command-line interface for WonderDuck RK3566 / RK3588 flight runtime & bench tools."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import select
import signal
import sys
import time
import numpy as np

from .constants import (
    CTRL_DT,
    DEFAULT_FC_TRANSPORT,
    DEFAULT_FC_USB_PORT,
    DEFAULT_IMU_I2C_ADDR,
    DEFAULT_IMU_I2C_BUS,
    DEFAULT_JOYSTICK_DEV,
    DEFAULT_PICO_I2C_ADDR,
    DEFAULT_PICO_I2C_BUS,
    DEFAULT_SERVO_PORT,
    FULL_VBAT_V,
    HOME_POSE_14,
    JOINT_IDS_15,
    LEG_INDICES,
    MAX_TAKEOFF_TILT_DEG,
    MIN_FLIGHT_VBAT_V,
    MIN_FLOW_TOF_M,
    ROBOT_MASS_KG,
    TWIN7_ROBOT_MASS_KG,
    load_airframe_defaults,
)
from .controller import MIN_FLIGHT_TWR, AutoTrimState, WonderDuckFlightController
from .estimator import FlightStateEstimator
from .hw_wonderduck import FlightCommandInput, GamepadInput, HxServoBus, ServoFeedback15, TrunkI2cImu
from .pico_i2c import (
    LinuxI2CTransport,
    LinuxUsbCdcTransport,
    MockPicoTransport,
    PicoFault,
    PicoFlightLink,
    PicoMode,
    PicoPhase,
    PicoTelemetry,
    load_servo_neutral_deg,
    quantize_flight_throttle_cap,
)
from .thrust_cal import SpoolObserver, ThrustCalibration, normalize_thrust


def _fmt_tlm(t: PicoTelemetry) -> str:
    tl = "---" if t.tilt_l_rad is None else f"{math.degrees(t.tilt_l_rad):+5.1f}deg"
    tr = "---" if t.tilt_r_rad is None else f"{math.degrees(t.tilt_r_rad):+5.1f}deg"
    interlock = "BENCH_ONLY" if t.bench_only else str(int(t.interlock_closed))
    return (
        f"v{t.version} seq={t.seq:3d} {t.mode.name:<11s} {t.phase.name:<6s} fault={t.fault.name:<8s} "
        f"interlock={interlock} imu={int(t.imu_ok)} "
        f"vbat={t.vbat_v:5.2f}V{'[NO VBAT]' if t.vbat_v < 6.0 else ''}{'[LOW]' if t.vbat_low else ''}{'[CRIT]' if t.vbat_crit else ''} "
        f"tof={t.tof_m:4.2f}m({int(t.tof_valid)}) "
        f"baro={t.baro_alt_m:+5.2f}m({int(t.baro_ok)}) "
        f"flow=({t.flow_vx_cms_at_1m:+5.0f},{t.flow_vy_cms_at_1m:+5.0f})q={t.flow_quality:3d}({int(t.flow_valid)}) "
        f"tilt=({tl},{tr})"
    )


def _resolve_transport_args(args: argparse.Namespace) -> tuple[str, str, int]:
    raw_i2c_bus = getattr(args, "i2c_bus", None)
    i2c_bus = DEFAULT_PICO_I2C_BUS if raw_i2c_bus is None else int(raw_i2c_bus)
    transport = getattr(args, "transport", None)
    if transport is None:
        transport = "i2c" if raw_i2c_bus is not None else DEFAULT_FC_TRANSPORT
    usb_port = getattr(args, "usb_port", DEFAULT_FC_USB_PORT)
    return transport, usb_port, i2c_bus


def _open_pico(args: argparse.Namespace, max_throttle: float = 1.0, exclusive: bool = True) -> PicoFlightLink:
    off_l, off_r = 0.0, 0.0
    if getattr(args, "sim", False):
        transport = MockPicoTransport()
    else:
        kind, usb_port, i2c_bus = _resolve_transport_args(args)
        if kind == "usb":
            transport = LinuxUsbCdcTransport(usb_port, exclusive=exclusive)
        else:
            transport = LinuxI2CTransport(i2c_bus, exclusive=exclusive)
        neutral_path = getattr(args, "servo_neutral_file", None)
        if not neutral_path:
            atf = getattr(args, "auto_trim_file", None)
            cand = Path(atf).with_name("servo_neutral.json") if atf else Path("servo_neutral.json")
            if cand.is_file():
                neutral_path = str(cand)
        if neutral_path:
            try:
                off_l, off_r = load_servo_neutral_deg(neutral_path)
            except Exception:
                off_l, off_r = 0.0, 0.0
    return PicoFlightLink(
        transport,
        addr=args.i2c_addr,
        max_throttle_cap=max_throttle,
        tilt_offset_l_deg=off_l,
        tilt_offset_r_deg=off_r,
    )


# Telemetry freshness for the 50 Hz flight loop (#N8).
TLM_MAX_AGE_S = 0.04    # older than two ticks: do not feed it to the estimator
TLM_LINK_LOST_S = 0.10  # host is flying blind: stop commanding and let the F405 Failsafe take over
BENCH_MAX_THROTTLE = 0.0

# IMU sign check thresholds. The accelerometer reports specific force in body FLU, so when the robot
# sits still it reads world-up: flat -> az ~ +9.81; nose raised -> ax > 0; left side raised -> ay > 0.
# Gyro is right-handed about FLU axes: raising the nose is a negative pitch rate (gy < 0); raising
# the left side is a positive roll rate (gx > 0).
IMU_FLAT_MIN_AZ = 8.0
IMU_FLAT_MAX_XY = 2.5
IMU_TILT_MIN_ACC = 3.0     # ~18 deg of tilt
IMU_TILT_MIN_RATE = 0.5    # rad/s peak while tilting by hand
TOF_LIFT_MIN_DELTA_M = 0.08
FLOW_MOVE_MIN_CMS = 5.0
TOF_ARM_MAX_AGE_S = 1.0
TILT_TOLERANCE_RAD = math.radians(3.0)

IMU_SIGN_STEPS: tuple[tuple[str, str], ...] = (
    ("flat", "Set the robot flat and still"),
    ("nose_up", "Hold the robot with the NOSE RAISED ~30 deg (tail down), keep still"),
    ("left_up", "Hold the robot with the LEFT side RAISED ~30 deg, keep still"),
    ("raise_nose_motion", "From flat, slowly RAISE THE NOSE ~30 deg during the next 2 s"),
    ("raise_left_motion", "From flat, slowly RAISE THE LEFT SIDE ~30 deg during the next 2 s"),
)


def imu_sign_check(
    step: str,
    accels: list[tuple[float, float, float]],
    gyros: list[tuple[float, float, float]],
) -> tuple[bool, str]:
    """Evaluate one IMU sign-check step from telemetry samples (FLU frame)."""
    if not accels:
        return False, "no telemetry samples"
    a = np.mean(np.asarray(accels, dtype=np.float64), axis=0)
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    if step == "flat":
        ok = az > IMU_FLAT_MIN_AZ and abs(ax) < IMU_FLAT_MAX_XY and abs(ay) < IMU_FLAT_MAX_XY
        return ok, f"accel=({ax:+.2f},{ay:+.2f},{az:+.2f}) expect az>{IMU_FLAT_MIN_AZ}, |ax|,|ay|<{IMU_FLAT_MAX_XY}"
    if step == "nose_up":
        return ax > IMU_TILT_MIN_ACC, f"ax={ax:+.2f} m/s^2, expect ax>+{IMU_TILT_MIN_ACC} with nose raised"
    if step == "left_up":
        return ay > IMU_TILT_MIN_ACC, f"ay={ay:+.2f} m/s^2, expect ay>+{IMU_TILT_MIN_ACC} with left side raised"
    g = np.asarray(gyros, dtype=np.float64) if gyros else np.zeros((1, 3))
    if step == "raise_nose_motion":
        gy = g[:, 1]
        peak = float(gy[np.argmax(np.abs(gy))])
        return peak < -IMU_TILT_MIN_RATE, f"peak gy={peak:+.2f} rad/s, expect < -{IMU_TILT_MIN_RATE} while raising the nose"
    if step == "raise_left_motion":
        gx = g[:, 0]
        peak = float(gx[np.argmax(np.abs(gx))])
        return peak > IMU_TILT_MIN_RATE, f"peak gx={peak:+.2f} rad/s, expect > +{IMU_TILT_MIN_RATE} while raising the left side"
    raise ValueError(f"unknown IMU check step {step!r}")


def _sample_telemetry(link: PicoFlightLink, seconds: float) -> list[PicoTelemetry]:
    samples: list[PicoTelemetry] = []
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        try:
            samples.append(link.read_telemetry())
        except (OSError, ValueError):
            pass
        time.sleep(CTRL_DT)
    return samples


def _sample_imu(link: PicoFlightLink, seconds: float) -> tuple[list, list]:
    samples = _sample_telemetry(link, seconds)
    return [t.accel_mps2 for t in samples], [t.gyro_rad_s for t in samples]


def tof_flow_check(
    baseline_samples: list[PicoTelemetry],
    forward_samples: list[PicoTelemetry],
    left_samples: list[PicoTelemetry],
) -> tuple[bool, str]:
    """Check signed motion in the same forward/left frame used by the estimator."""
    base_tof = [t.tof_m for t in baseline_samples if t.tof_valid]
    if not base_tof:
        return (
            False,
            "MTF-02P tof_valid=0 (no valid Micolink range frames). "
            "MTF-02P ships in AUTO mode (ArduPilot/PX4/INAV only); set protocol to Micolink "
            "via MicoAssistant and check back solder jumpers & UART2 TX/RX wiring.",
        )
    base_m = float(np.median(base_tof))
    min_height = max(MIN_FLOW_TOF_M, base_m + TOF_LIFT_MIN_DELTA_M)
    details = []
    for axis, (direction, samples) in enumerate((("forward +X", forward_samples), ("left +Y", left_samples))):
        flow = [
            (t.flow_vx_cms_at_1m, t.flow_vy_cms_at_1m)
            for t in samples
            if t.tof_valid and t.tof_m >= min_height and t.flow_valid
            and math.hypot(t.flow_vx_cms_at_1m, t.flow_vy_cms_at_1m) >= FLOW_MOVE_MIN_CMS
        ]
        if not flow:
            return False, f"{direction}: no valid motion with ToF >= {min_height:.3f} m and Micolink flow >= {FLOW_MOVE_MIN_CMS:g} cm/s at 1 m."
        med = np.median(flow, axis=0)
        details.append(f"{direction}: ({med[0]:+.1f}, {med[1]:+.1f}) cm/s at 1 m")
        cross_axis = np.median(np.abs(np.asarray(flow)[:, 1 - axis]))
        if med[axis] < FLOW_MOVE_MIN_CMS or med[axis] <= cross_axis:
            return False, f"{details[-1]} — check MTF-02P orientation and axis signs."
    return True, ", ".join(details)


def tilt_at_target(tlm: PicoTelemetry, left_rad: float, right_rad: float) -> bool:
    return (
        tlm.servo_l_ok and tlm.servo_r_ok
        and tlm.tilt_l_rad is not None and tlm.tilt_r_rad is not None
        and abs(tlm.tilt_l_rad - left_rad) <= TILT_TOLERANCE_RAD
        and abs(tlm.tilt_r_rad - right_rad) <= TILT_TOLERANCE_RAD
    )


def tilt_centered(tlm: PicoTelemetry) -> bool:
    return tilt_at_target(tlm, 0.0, 0.0)


def leg_feedback_ok(fb: ServoFeedback15) -> bool:
    return all(fb.ok_mask[i] for i in LEG_INDICES)


def takeoff_level(quat: np.ndarray) -> tuple[bool, float, float]:
    """(level enough for a hover-only takeoff, roll deg, nose-up deg) from the filtered attitude.

    Raw accelerometer angles jitter by 1-3 deg while the props idle.
    """
    w, x, y, z = (float(v) for v in quat)
    roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    nose_up = -math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
    return max(abs(roll), abs(nose_up)) <= MAX_TAKEOFF_TILT_DEG, roll, nose_up


def flight_tof_arm_gate(
    pico_mode: PicoMode,
    sim: bool,
    allow_no_tof: bool,
    tof_valid_recent: bool,
) -> tuple[bool, str]:
    """Refuse hardware Flight arming if MTF-02P ToF is absent unless --allow-no-tof is set."""
    if pico_mode == PicoMode.FLIGHT and not sim and not allow_no_tof and not tof_valid_recent:
        return (
            False,
            "Refusing Flight arm: no valid MTF-02P ToF telemetry in the last 1.0 s. "
            "Switch MTF-02P from factory AUTO to Micolink in MicoAssistant (or pass --allow-no-tof for bench debug).",
        )
    return True, "ok"


def evaluate_flight_arm_gate(
    pico_mode: PicoMode,
    tlm: PicoTelemetry | None,
    *,
    tlm_fresh: bool,
    killed: bool,
    tof_recent: bool,
    sim: bool = False,
    allow_no_tof: bool = False,
    allow_no_vbat: bool = False,
    allow_partial_servos: bool = False,
    require_center: bool = False,
    legs_ok: bool = True,
    battery_locked: bool = False,
    twr: float | None = None,
    max_tilt_deg: float = 20.0,
    min_vbat_v: float = MIN_FLIGHT_VBAT_V,
) -> tuple[bool, str]:
    """Unified pre-arm / countdown / pre-liftoff safety gate shared by CLI and tests."""
    if tlm is None or not tlm_fresh:
        return False, "Refusing arm: no fresh flight controller I2C telemetry."
    if killed:
        return False, "Refusing arm: software E-STOP is latched."
    if pico_mode == PicoMode.FLIGHT and tlm.bench_only:
        return False, "Bench-only firmware cannot enter Flight."
    if not tlm.interlock_closed:
        return False, "Refusing arm: hardware interlock / E-stop is open."
    if not tlm.imu_ok:
        return False, "Refusing arm: MicoAir405v2 BMI088 IMU is not OK."
    if pico_mode == PicoMode.FLIGHT and battery_locked:
        return False, "Replace the battery and confirm the swap before arming."
    if pico_mode == PicoMode.FLIGHT and not sim:
        if not legs_ok:
            return False, "Refusing Flight arm: leg servo bus fault or missing leg feedback."
        ax, ay, az = tlm.accel_mps2
        roll_d = math.degrees(math.atan2(ay, az))
        pitch_d = math.degrees(math.atan2(-ax, math.hypot(ay, az)))
        if abs(roll_d) > max_tilt_deg or abs(pitch_d) > max_tilt_deg:
            return (
                False,
                f"Refusing Flight arm: robot tilted too far (R={roll_d:+.1f}deg, P={-pitch_d:+.1f}deg; require <= +/-{max_tilt_deg:.0f} deg).",
            )
        if require_center:
            if not tlm.tof_valid:
                return False, "No live range measurement before thrust."
            if not tilt_centered(tlm):
                return False, "Both tilt servos must return to within 3 deg of centre before thrust."
        ok_tof, reason_tof = flight_tof_arm_gate(pico_mode, sim, allow_no_tof, tof_recent)
        if not ok_tof:
            return False, reason_tof
        if not allow_partial_servos and not (tlm.servo_l_ok and tlm.servo_r_ok):
            return (
                False,
                f"Refusing Flight arm: tilt servos offline (L={int(tlm.servo_l_ok)}, R={int(tlm.servo_r_ok)}). "
                "Both ID 21 & ID 22 must be online (or pass --allow-partial-servos for bench debug).",
            )
        if (require_center or not allow_no_vbat) and (tlm.vbat_v < min_vbat_v or tlm.vbat_crit):
            return (
                False,
                f"Refusing Flight arm: 6S battery too low ({tlm.vbat_v:.2f}V < {min_vbat_v:.1f}V; require >= {min_vbat_v / 6:.2f} V/cell).",
            )
        if twr is not None and twr < MIN_FLIGHT_TWR:
            return False, f"Available thrust at the current cap is insufficient (TWR {twr:.3f} < {MIN_FLIGHT_TWR:.2f})."
    return True, "ok"


class ArmTakeoffInterlock:
    """Blocks aerial commands while ESCs are not ACTIVE and requires neutral up-stick upon entering ACTIVE."""

    def __init__(self) -> None:
        self._was_live = False
        self._wait_up_release = False

    def filter(self, cmd: FlightCommandInput, motors_live: bool) -> FlightCommandInput:
        if not motors_live:
            self._was_live = False
            self._wait_up_release = False
            return FlightCommandInput(
                vx_twist=cmd.vx_twist,
                vy_twist=cmd.vy_twist,
                wz_twist=cmd.wz_twist,
                strafe=cmd.strafe,
                req_fault_autoland=cmd.req_fault_autoland,
                emergency_kill=cmd.emergency_kill,
                head=cmd.head.copy(),
            )
        if not self._was_live:
            self._was_live = True
            if cmd.up > 0.04:
                self._wait_up_release = True
        if self._wait_up_release:
            if cmd.up <= 0.04:
                self._wait_up_release = False
            else:
                return FlightCommandInput(
                    vx_twist=cmd.vx_twist,
                    vy_twist=cmd.vy_twist,
                    wz_twist=cmd.wz_twist,
                    strafe=cmd.strafe,
                    down=cmd.down,
                    req_autoland=cmd.req_autoland,
                    req_fault_autoland=cmd.req_fault_autoland,
                    emergency_kill=cmd.emergency_kill,
                    head=cmd.head.copy(),
                )
        return cmd


def _read_line_with_keepalive(
    prompt: str,
    keepalive_fn,
    stream=None,
    interval_s: float = CTRL_DT,
) -> str:
    """Read a line from stdin while sending periodic keepalive frames so BenchCalib never times out."""
    in_stream = sys.stdin if stream is None else stream
    print(prompt, end="", flush=True)
    selectable = True
    try:
        in_stream.fileno()
    except (AttributeError, OSError, ValueError):
        selectable = False
    if selectable:
        while True:
            ready, _, _ = select.select([in_stream], [], [], interval_s)
            if ready:
                line = in_stream.readline()
                if line == "":
                    raise EOFError("End of input while waiting for operator entry")
                return line.strip()
            keepalive_fn()
    line = in_stream.readline()
    if line == "":
        raise EOFError("End of input while waiting for operator entry")
    return line.strip()


class ArmSupervisor:
    """Operator arm request that is dropped whenever the flight controller locks after engaging (#N9).

    A lock after the motors were enabled (RC kill, Failsafe touchdown, sensor fault, ...) must never be
    followed by an automatic re-arm: the operator has to request arming again explicitly.
    """

    def __init__(self) -> None:
        self.requested = False
        self.engaged = False

    def toggle(self) -> bool:
        self.requested = not self.requested
        self.engaged = False
        return self.requested

    def kill(self) -> None:
        self.requested = False
        self.engaged = False

    def observe(self, phase: PicoPhase, interlock_closed: bool = True) -> bool:
        """Returns True when an arm request was just revoked by a lock or open interlock."""
        if not self.requested:
            return False
        if not interlock_closed:
            # Never keep a stale arm request latched while hardware E-STOP / interlock is open;
            # closing the switch later MUST require an explicit fresh operator arm request!
            self.requested = False
            self.engaged = False
            return True
        if phase in (PicoPhase.ARMING, PicoPhase.ACTIVE, PicoPhase.FAILSAFE):
            self.engaged = True
            return False
        if phase == PicoPhase.LOCKED and self.engaged:
            self.requested = False
            self.engaged = False
            return True
        return False


def cmd_status(args: argparse.Namespace) -> int:
    link = _open_pico(args, exclusive=False)
    period = 1.0 / max(0.5, args.hz)
    try:
        while True:
            tlm = link.read_telemetry()
            print(_fmt_tlm(tlm), flush=True)
            if args.once:
                return 0
            time.sleep(period)
    except KeyboardInterrupt:
        return 0
    finally:
        link.transport.close()


def _arm_loop(
    link: PicoFlightLink,
    mode: PicoMode,
    timeout_s: float = 4.0,
    sleep_fn=time.sleep,
    clock_fn=time.monotonic,
) -> bool:
    t0 = clock_fn()
    if link.read_telemetry().flight_in_progress:
        print("Flight in progress. Leaving control with the F405.")
        return False
    tlm = link.send_idle(mode=mode)
    while clock_fn() - t0 < timeout_s:
        if not tlm.interlock_closed or not tlm.imu_ok:
            print(f"ERROR: Interlock or IMU unavailable: {_fmt_tlm(tlm)}")
            return False
        if tlm.mode == mode and tlm.phase == PicoPhase.IDLE and tlm.seq == link.seq:
            break
        sleep_fn(CTRL_DT)
        tlm = link.read_telemetry()
    else:
        print(f"ERROR: F405 did not confirm IDLE in {mode.name}.")
        return False
    while clock_fn() - t0 < timeout_s:
        tlm = link.send_command(mode, 0.0, 0.0, 0.0, 0.0, enable=True)
        if tlm.phase == PicoPhase.LOCKED or not tlm.interlock_closed or not tlm.imu_ok:
            print(f"ERROR: Interlock or arming fault: {_fmt_tlm(tlm)}")
            return False
        if tlm.phase == PicoPhase.ACTIVE and tlm.mode == mode:
            return True
        sleep_fn(CTRL_DT)
    print("ERROR: Arming timed out.")
    return False


def _bench_frame(
    link: PicoFlightLink, left: float = 0.0, right: float = 0.0, *, settled: bool = True,
) -> PicoTelemetry:
    tlm = link.send_command(PicoMode.BENCH_SAFE, 0.0, 0.0, left, right, enable=True)
    if (
        tlm.mode != PicoMode.BENCH_SAFE or tlm.phase != PicoPhase.ACTIVE
        or not tlm.interlock_closed or not tlm.imu_ok or tlm.fault != PicoFault.OK
        or not tlm.servo_l_ok or not tlm.servo_r_ok or tlm.tilt_l_rad is None or tlm.tilt_r_rad is None
    ):
        raise RuntimeError(f"BenchSafe lost interlock, sensor feedback or ACTIVE state: {_fmt_tlm(tlm)}")
    if settled and not tilt_at_target(tlm, left, right):
        raise RuntimeError(f"Measured tilt outside 3 deg of target: {_fmt_tlm(tlm)}")
    return tlm


def cmd_bench_check(args: argparse.Namespace) -> int:
    """Zero-throttle IMU, flow and tilt checks."""
    link = _open_pico(args, max_throttle=BENCH_MAX_THROTTLE)
    interactive = not getattr(args, "non_interactive", False) and not getattr(args, "sim", False)
    try:
        tlm = link.read_telemetry()
        print("Initial:", _fmt_tlm(tlm))
        ax, ay, az = tlm.accel_mps2
        print(f"  IMU Accel (FLU, expect ~[0, 0, +9.81] when flat): ax={ax:+.2f}, ay={ay:+.2f}, az={az:+.2f} m/s^2")
        if interactive:
            print("IMU sign check (measured, no yes/no guessing). Motors stay off.")
            for step, instruction in IMU_SIGN_STEPS:
                input(f"  [{step}] {instruction}, then press Enter...")
                window = 2.0 if step.endswith("_motion") else 1.0
                accels, gyros = _sample_imu(link, window)
                ok, detail = imu_sign_check(step, accels, gyros)
                print(f"    {'PASS' if ok else 'FAIL'}: {detail}")
                if not ok:
                    print("Aborted IMU sign check. Fix the BMI088 rotation (rotateSensorToBodyFlu) before flight.")
                    return 1
            if not getattr(args, "skip_tof_check", False):
                print("MTF-02P optical-flow / ToF check (Micolink protocol verification). Motors stay off.")
                input("  [tof_base] Place the robot flat on the floor over a textured surface, then press Enter...")
                base_samples = _sample_telemetry(link, 0.6)
                input("  [forward] Lift ~20 cm, hold level, press Enter and move FORWARD (+X) for 2 s without returning...")
                forward = _sample_telemetry(link, 2.0)
                input("  [left] Hold at the same height, press Enter and move LEFT (+Y) for 2 s without returning...")
                left = _sample_telemetry(link, 2.0)
                ok_tf, detail_tf = tof_flow_check(base_samples, forward, left)
                print(f"    {'PASS' if ok_tf else 'FAIL'}: {detail_tf}")
                if not ok_tf:
                    print("Aborted MTF-02P check. Verify Micolink mode and mounting orientation.")
                    return 1
            input("  Place the robot on its secured stand, clear both ducts, then press Enter...")
        print("Arming in BENCH_SAFE (zero throttle, +/-15 deg tilt)...")
        if not _arm_loop(link, PicoMode.BENCH_SAFE):
            return 1
        print("Armed. Checking tilt feedback at +10, -10, differential and centre.")
        for label, tl_deg, tr_deg, dur in (
            ("BOTH +10 deg (pitch forward / nozzles tilt back)", 10.0, 10.0, 1.0),
            ("BOTH -10 deg (pitch back / nozzles tilt forward)", -10.0, -10.0, 1.0),
            ("DIFF +10/-10 deg (yaw)", 10.0, -10.0, 1.0),
            ("CENTER 0 deg", 0.0, 0.0, 0.5),
        ):
            print(f"  -> {label}")
            steps = int(dur / CTRL_DT)
            for tick in range(steps):
                tlm = _bench_frame(link, math.radians(tl_deg), math.radians(tr_deg), settled=tick == steps - 1)
                time.sleep(CTRL_DT)
            print("    ", _fmt_tlm(tlm))
        if interactive:
            print("  Confirm both ducts tilted symmetrically in the expected directions? [y/N] ", end="", flush=True)
            while not select.select([sys.stdin], [], [], CTRL_DT)[0]:
                _bench_frame(link)
            ans = sys.stdin.readline().strip().lower()
            if ans not in ("y", "yes"):
                print("Aborted tilt sign check. Flip kTiltSignL / kTiltSignR in firmware if reversed.")
                return 1

        print("Requested bench checks passed.")
        return 0
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        print(f"Bench check aborted: {exc}")
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted; disarming.")
        return 130
    finally:
        link.close()


def run_calibrate_thrust(
    link: PicoFlightLink,
    points: list[float],
    hold_s: float = 2.0,
    read_entry_fn=None,
    sleep_fn=time.sleep,
    clock_fn=time.monotonic,
) -> ThrustCalibration | None:
    """Execute BenchCalib thrust sweep while keeping 50 Hz keepalive active during operator input."""
    forces_l: list[float] = []
    forces_r: list[float] = []
    reference_voltage = FULL_VBAT_V
    voltage_exp = ThrustCalibration().voltage_exp
    hold_steps = max(1, int(round(hold_s / CTRL_DT)))

    if not _arm_loop(link, PicoMode.BENCH_CALIB, sleep_fn=sleep_fn, clock_fn=clock_fn):
        return None

    for side, out_list in (("L", forces_l), ("R", forces_r)):
        print(f"\n=== Calibrating side {side} ===")
        for thr in points:
            if thr == 0.0:
                out_list.append(0.0)
                continue

            # Verify controller is still ACTIVE before ramping.
            # NEVER silently re-arm after an E-STOP / hardware / sensor / range fault!
            tlm_pre = link.send_command(PicoMode.BENCH_CALIB, 0.0, 0.0, 0.0, 0.0, enable=True)
            if tlm_pre.phase != PicoPhase.ACTIVE:
                if (not tlm_pre.interlock_closed) or tlm_pre.fault in (
                    PicoFault.PHYSICAL,
                    PicoFault.SENSOR,
                    PicoFault.RANGE,
                ):
                    link.send_idle(mode=PicoMode.BENCH_CALIB, idle_servo_torque=False, read_back=False)
                    print(
                        f"ERROR: Flight controller locked before {side} @ {thr * 100:.0f}% "
                        f"(phase={tlm_pre.phase.name}, fault={tlm_pre.fault.name}, "
                        f"interlock={int(tlm_pre.interlock_closed)}). Aborting calibration without auto-rearm!",
                        flush=True,
                    )
                    return None
                print(
                    f"  [calib] Controller paused before {side} @ {thr * 100:.0f}% "
                    f"(phase={tlm_pre.phase.name}, fault={tlm_pre.fault.name}); re-arming...",
                    flush=True,
                )
                if not _arm_loop(link, PicoMode.BENCH_CALIB, sleep_fn=sleep_fn, clock_fn=clock_fn):
                    return None

            print(f"Ramping {side} to {thr * 100:.0f}% for {hold_s:.1f}s...", flush=True)
            point_voltages: list[float] = []
            for _ in range(hold_steps):
                tl = thr if side == "L" else 0.0
                tr = thr if side == "R" else 0.0
                tlm = link.send_command(PicoMode.BENCH_CALIB, tl, tr, 0.0, 0.0, enable=True)
                if tlm.phase != PicoPhase.ACTIVE:
                    link.send_command(PicoMode.BENCH_CALIB, 0.0, 0.0, 0.0, 0.0, enable=False, read_back=False)
                    print(
                        f"ERROR: Flight controller left ACTIVE mid-sweep at {side} @ {thr * 100:.0f}% "
                        f"(phase={tlm.phase.name}, fault={tlm.fault.name}). Aborting calibration!",
                        flush=True,
                    )
                    return None
                if tlm.vbat_v > 12.0:
                    point_voltages.append(tlm.vbat_v)
                sleep_fn(CTRL_DT)

            # Ramp back to zero throttle and keep sending 50 Hz BenchCalib keepalive while waiting for input!
            for _ in range(5):
                link.send_command(PicoMode.BENCH_CALIB, 0.0, 0.0, 0.0, 0.0, enable=True)
                sleep_fn(CTRL_DT)

            prompt = f"  Enter measured thrust for {side} @ {thr * 100:.0f}% in GRAMS (g): "

            def _keepalive() -> PicoTelemetry:
                return link.send_command(PicoMode.BENCH_CALIB, 0.0, 0.0, 0.0, 0.0, enable=True)

            if read_entry_fn is not None:
                raw = str(read_entry_fn(prompt, _keepalive)).strip()
            else:
                raw = _read_line_with_keepalive(prompt, _keepalive, interval_s=CTRL_DT)

            grams = float(raw)
            if not point_voltages:
                print("ERROR: no battery voltage recorded for this thrust reading.")
                return None
            point_voltage = float(np.mean(point_voltages[len(point_voltages) // 2:]))
            normalized_force = normalize_thrust(
                grams * 9.80665e-3, point_voltage, reference_voltage, voltage_exp
            )
            out_list.append(normalized_force)

    return ThrustCalibration(
        nominal_vbat_v=reference_voltage,
        voltage_exp=voltage_exp,
        throttle_points=tuple(points),
        thrust_l_n=tuple(forces_l),
        thrust_r_n=tuple(forces_r),
    )


def cmd_calibrate_thrust(args: argparse.Namespace) -> int:
    """Guided BenchCalib thrust stand sweep to generate `thrust_lut.json`."""
    print("WARNING: Ensure robot is rigidly bolted to thrust stand and safety shield is closed!")
    link = _open_pico(args, max_throttle=args.max_throttle)
    points = [0.0, 0.10, 0.25, 0.40, 0.55, 0.70, 0.85, min(1.0, args.max_throttle)]
    points = sorted(set(p for p in points if p <= args.max_throttle + 1e-6))
    try:
        cal = run_calibrate_thrust(link, points, hold_s=args.hold_s)
        if cal is None:
            return 1
        try:
            cal.validate()
        except ValueError as exc:
            print(f"ERROR: measured thrust table rejected: {exc}")
            return 1
        cal.save(args.out)
        print(f"Saved thrust LUT normalized to {cal.nominal_vbat_v:.2f} V -> {args.out}")
        return 0
    except (KeyboardInterrupt, EOFError):
        print("\nAborted; disarming.")
        return 130
    finally:
        link.close()


def cmd_run(args: argparse.Namespace) -> int:
    """Main 50 Hz WonderDuck flight & ground runtime loop."""
    stop_flag = False

    def _on_sig(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    req_max_thr = float(args.max_throttle)
    if args.bench_safe:
        args.max_throttle = min(BENCH_MAX_THROTTLE, max(0.0, req_max_thr))
    else:
        args.max_throttle = quantize_flight_throttle_cap(req_max_thr)
    if abs(args.max_throttle - req_max_thr) > 1e-6:
        print(
            f"[run] Effective F405 command limit: {args.max_throttle:.2f} (requested {req_max_thr:.3f}).",
            flush=True,
        )
    if args.sim:
        args.auto_trim_file = None
    kind, usb_port, _i2c_bus = _resolve_transport_args(args)
    if getattr(args, "wait_usb", False) and not args.sim and kind == "usb":
        waited = False
        while not stop_flag:
            try:
                pico = _open_pico(args, max_throttle=args.max_throttle)
                if waited:
                    print(f"[run] MicoAir405v2 USB detected ({getattr(pico.transport, 'path', usb_port)}); starting control loop.", flush=True)
                break
            except (FileNotFoundError, OSError):
                if not waited:
                    print("[run] Waiting for MicoAir405v2 USB-C (/dev/ttyACM*) ... (flight kit unpowered; CPU idle)", flush=True)
                    waited = True
                time.sleep(1.0)
        if stop_flag:
            return 0
    else:
        pico = _open_pico(args, max_throttle=args.max_throttle)
    if args.require_cal and not args.thrust_lut:
        print("ERROR: --require-cal set but no --thrust-lut provided. Run `calibrate-thrust` first.")
        pico.transport.close()
        return 2
    default_mass_kg, _default_peak_n, default_tau_s = load_airframe_defaults(args.assets)
    eff_mass_kg = default_mass_kg if args.mass_kg is None else float(args.mass_kg)
    bundled_lut = Path(args.assets) / "thrust_cal.json"
    if args.thrust_lut:
        cal = ThrustCalibration.load(args.thrust_lut)
    elif bundled_lut.exists():
        cal = ThrustCalibration.load(bundled_lut)
        if not args.bench_safe and not args.sim:
            print(f"[run] Loaded Twin-7 thrust curve from {bundled_lut} (mass={eff_mass_kg:.3f} kg).", flush=True)
    else:
        cal = ThrustCalibration.twin7_21700()
        if not args.bench_safe and not args.sim:
            print(f"[run] Using built-in Twin-7 21700 thrust curve (mass={eff_mass_kg:.3f} kg).", flush=True)
    spool = SpoolObserver(tau_s=default_tau_s)
    estimator = FlightStateEstimator()
    # Inform controller of the real effective peak thrust under --max-throttle cap (#14 anti-windup).
    # Never credit thrust beyond the measured table: extrapolated thrust is a guess (#N7).
    peak_thr = min(args.max_throttle, cal.max_calibrated_throttle)
    if args.max_throttle > cal.max_calibrated_throttle + 1e-6:
        print(
            f"[run] WARN: --max-throttle {args.max_throttle:.2f} exceeds the thrust LUT range "
            f"({cal.max_calibrated_throttle:.2f}); controller peak limited to the measured range. "
            "Re-run calibrate-thrust up to the flight cap.",
            flush=True,
        )
    eff_peak = cal.max_available_force(peak_thr)
    init_trim = AutoTrimState()
    if args.auto_trim_file and Path(args.auto_trim_file).exists():
        try:
            init_trim = AutoTrimState.load(args.auto_trim_file)
            print(f"[run] Loaded saved hardware Auto-Trim from {args.auto_trim_file}: {init_trim.to_dict()}", flush=True)
        except Exception as exc:
            print(f"[run] WARN: Failed to load {args.auto_trim_file} ({exc}); starting from zero trim.", flush=True)
    hover_only = bool(getattr(args, "hover_only", False))
    enable_spacewalk = not (hover_only or getattr(args, "no_spacewalk", False))
    enable_getup = not (hover_only or getattr(args, "no_getup", False))
    controller = WonderDuckFlightController(
        assets_dir=args.assets,
        load_ground_onnx=not args.no_ground_onnx,
        peak_thrust_n=max(2.0, eff_peak),
        robot_mass_kg=eff_mass_kg,
        enable_flips=(not args.no_flips) and (not hover_only),
        enable_spacewalk=enable_spacewalk,
        enable_getup=enable_getup,
        hover_only=hover_only,
        tethered_max_z_m=args.tethered_max_z,
        enable_auto_trim=not args.no_auto_trim,
        initial_auto_trim=init_trim,
        indoor_safe_mode=not getattr(args, "outdoor_unrestricted", False),
        enable_ground_hop_save=False,
    )

    if not args.sim and not args.no_servos:
        try:
            if pico.read_telemetry().flight_in_progress:
                pico.transport.close()
                print("[run] F405 still in flight. Leg bus left untouched.")
                return 2
        except (ValueError, OSError):
            pico.transport.close()
            print("[run] Cannot confirm flight state before taking the leg bus.")
            return 2
    servos = None if args.sim or args.no_servos else HxServoBus(args.servo_port)
    trunk_imu = None
    if not args.sim and not args.no_trunk_imu:
        try:
            trunk_imu = TrunkI2cImu(args.imu_bus, args.imu_addr)
        except OSError as exc:
            print(f"[run] WARN: Trunk I2C IMU unavailable ({exc}); falling back to MicoAir405v2 BMI088.")
    gamepad = None if args.sim else GamepadInput(args.joystick, hover_only=hover_only)

    pico_mode = PicoMode.BENCH_SAFE if args.bench_safe else PicoMode.FLIGHT
    arm = ArmSupervisor()
    takeoff_gate = ArmTakeoffInterlock()
    last_tilt_cmd = (0.0, 0.0)
    tick_count = 0
    i2c_err_count = 0
    trunk_imu_err_streak = 0
    servo_err_streak = 0
    servo_fault_autoland = False
    gamepad_fault_autoland = False
    last_joints_14 = HOME_POSE_14.copy()
    stale_count = 0
    last_tof_valid_s = -1e9
    next_tick = time.monotonic()
    previous_tick = None
    durations = []
    overruns = 0

    try:
        if servos is not None:
            servos.configure_motion_registers()
            servos.set_torque(True)

        print(
            f"[run] WonderDuck Flight Runtime ready | mode={pico_mode.name} "
            f"max_thr={args.max_throttle:.2f} tethered_z={args.tethered_max_z} "
            f"onnx={sorted(controller.sessions.keys())}",
            flush=True,
        )

        while not stop_flag:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            next_tick += CTRL_DT
            now = time.monotonic()
            if now >= next_tick:
                next_tick = now + CTRL_DT
            elapsed_s = CTRL_DT if previous_tick is None or now <= previous_tick else now - previous_tick
            previous_tick = now

            # 1. Read pilot input & handle gamepad disconnect fail-safe
            cmd_in = gamepad.poll(airborne=(controller.phase != "ground")) if gamepad is not None else FlightCommandInput()
            if gamepad is not None and getattr(gamepad, "disconnected", False):
                if controller.phase != "ground":
                    if not gamepad_fault_autoland:
                        gamepad_fault_autoland = True
                        print("[run] WARN: Gamepad disconnected airborne -> triggering uncancellable AutoLand!", flush=True)
                elif arm.requested:
                    arm.kill()
                    print("[run] WARN: Gamepad disconnected on ground -> disarmed immediately!", flush=True)

            request_arm = cmd_in.req_arm_toggle and not arm.requested and not cmd_in.emergency_kill
            if cmd_in.emergency_kill:
                arm.kill()
            elif cmd_in.req_arm_toggle and arm.requested:
                if controller.phase != "ground" or controller.fc_handoff:
                    print("[run] Airborne: land before disarming, or use emergency stop.", flush=True)
                else:
                    arm.kill()
                    print("[run] Disarm requested.", flush=True)

            # 2. Read hardware sensors (15-joint HX bus, trunk IMU, fresh MicoAir405v2 telemetry)
            # Fault-tolerant leg serial read: combine read+write+ok_mask health per tick!
            tick_servo_fault = False
            tick_servo_reason = ""
            if servos is not None:
                try:
                    fb = servos.read_feedback()
                    joints_14, joint_vel_14 = fb.positions_14, fb.velocities_14
                    last_joints_14 = joints_14.copy()
                    if not leg_feedback_ok(fb):
                        tick_servo_fault = True
                        missing = [JOINT_IDS_15[i] for i in LEG_INDICES if not fb.ok_mask[i]]
                        tick_servo_reason = f"no valid feedback from leg servo IDs {missing}"
                except (OSError, ValueError, RuntimeError) as exc:
                    tick_servo_fault = True
                    tick_servo_reason = f"read error: {exc}"
                    joints_14 = last_joints_14.copy()
                    joint_vel_14 = np.zeros(14, dtype=np.float64)
            else:
                joints_14 = HOME_POSE_14.copy()
                joint_vel_14 = np.zeros(14, dtype=np.float64)

            imu_sample = None
            if trunk_imu is not None:
                try:
                    imu_sample = trunk_imu.read()
                    trunk_imu_err_streak = 0
                except (OSError, ValueError, RuntimeError) as exc:
                    trunk_imu_err_streak += 1
                    if trunk_imu_err_streak in (1, 5):
                        print(f"[run] WARN: Trunk I2C IMU read error #{trunk_imu_err_streak}: {exc}", flush=True)
                    if trunk_imu_err_streak >= 5:
                        print("[run] WARN: Trunk I2C IMU offline -> falling back to MicoAir405v2 BMI088!", flush=True)
                        try:
                            trunk_imu.close()
                        except Exception:
                            pass
                        trunk_imu = None

            # Telemetry is read at the start of every tick so the estimator sees this tick's IMU/ToF,
            # not the frame read back after last tick's command (#N8).
            try:
                pico.read_telemetry()
                received_this_tick = True
            except (OSError, ValueError) as exc:
                received_this_tick = False
                i2c_err_count += 1
                if i2c_err_count <= 5 or i2c_err_count % 25 == 0:
                    print(f"[run] WARN: I2C telemetry read error #{i2c_err_count}: {exc}", flush=True)
            tlm = pico.last_telemetry
            if tlm is None:
                tick_count += 1
                if args.max_ticks and tick_count >= args.max_ticks:
                    break
                continue
            if pico.inherited_flight and not cmd_in.emergency_kill:
                continue
            tlm_age = time.monotonic() - tlm.rx_time_s
            tlm_fresh = received_this_tick and tlm_age <= TLM_MAX_AGE_S
            if tlm_fresh and tlm.tof_valid:
                last_tof_valid_s = now
            if not tlm_fresh:
                stale_count += 1
                if stale_count <= 5 or stale_count % 25 == 0:
                    print(f"[run] WARN: telemetry stale ({tlm_age * 1000:.0f} ms); estimator skips it", flush=True)

            # A lock after engagement OR open hardware interlock revokes arm request: no auto re-arm (#N9).
            if arm.observe(tlm.phase, interlock_closed=tlm.interlock_closed):
                print(
                    f"[run] Flight controller LOCKED/interlock open (fault={tlm.fault.name}, "
                    f"interlock={int(tlm.interlock_closed)}) -> disarmed. Press arm again to re-arm.",
                    flush=True,
                )
                if not controller.killed:
                    controller.reset()

            # 3. Run 50 Hz sensor fusion estimator (stale telemetry is not fused)
            st = estimator.update(tlm if tlm_fresh else None, imu_sample, last_tilt_cmd, spool.act, dt=elapsed_s,
                                  joints_14=joints_14 if servos is not None and not tick_servo_fault else None)

            # 4. Dynamically shrink controller peak thrust envelope as 6S battery voltage sags, then step policy
            live_vbat = tlm.vbat_v if tlm.vbat_v > 12.0 else None
            if live_vbat is not None:
                controller.update_live_peak_thrust(cal.max_available_force(peak_thr, live_vbat))
            motors_live = bool(
                arm.requested
                and not controller.killed
                and tlm.phase in (PicoPhase.ACTIVE, PicoPhase.FAILSAFE)
            )
            cmd_ctrl = takeoff_gate.filter(cmd_in, motors_live)

            stopped = tlm.phase in (PicoPhase.LOCKED, PicoPhase.IDLE)
            if cmd_in.req_battery_swap and controller.vbat_landed_lock:
                if (
                    not arm.requested and not request_arm and stopped and tlm_fresh
                    and tlm.tof_valid and estimator.grounded_est
                    and tlm.vbat_v >= MIN_FLIGHT_VBAT_V and not tlm.vbat_crit
                    and controller.confirm_battery_swap()
                ):
                    print("[run] Battery swap confirmed. Still disarmed.", flush=True)
                else:
                    print("[run] Battery reset requires ground contact, disarmed state and a charged battery.", flush=True)

            countdown = arm.requested and (stopped or tlm.phase == PicoPhase.ARMING)
            launching = (
                motors_live and pico_mode == PicoMode.FLIGHT and controller.ground_thrust_requested(cmd_ctrl)
                and (not controller.sw_active or cmd_ctrl.up > 0.04 or cmd_ctrl.req_flip)
            )
            if request_arm or countdown or launching:
                ok_gate, reason = evaluate_flight_arm_gate(
                    pico_mode, tlm,
                    tlm_fresh=tlm_fresh,
                    killed=controller.killed,
                    tof_recent=now - last_tof_valid_s <= TOF_ARM_MAX_AGE_S,
                    sim=args.sim,
                    allow_no_tof=args.allow_no_tof,
                    allow_no_vbat=args.allow_no_vbat,
                    allow_partial_servos=args.allow_partial_servos,
                    require_center=launching,
                    legs_ok=(servo_err_streak < 5 if countdown else not tick_servo_fault and servo_err_streak == 0),
                    battery_locked=controller.vbat_landed_lock,
                    twr=2.0 * controller.peak_thrust / controller.weight if live_vbat is not None else None,
                )
                if ok_gate and launching and hover_only and not args.sim:
                    flat, roll_f, nose_up = takeoff_level(estimator.quat)
                    if not flat:
                        ok_gate = False
                        reason = f"Uneven takeoff surface (R={roll_f:+.1f}deg, P={nose_up:+.1f}deg; require <= +/-{MAX_TAKEOFF_TILT_DEG:.0f} deg)."
                if cmd_in.getup_held or controller.getup_frames is not None:
                    ok_gate, reason = False, "Release ground recovery before arming."
                if request_arm and not stopped:
                    ok_gate, reason = False, "Flight controller is not in IDLE or LOCKED."
                if not ok_gate:
                    arm.kill()
                    motors_live = False
                    cmd_ctrl = takeoff_gate.filter(cmd_in, False)
                    print(f"[run] Arm or launch refused: {reason}", flush=True)
                elif request_arm:
                    controller.reset()
                    servo_fault_autoland = False
                    gamepad_fault_autoland = False
                    arm.toggle()
                    print("[run] Arm requested.", flush=True)

            fault_land_now = (servo_fault_autoland or gamepad_fault_autoland) and controller.phase != "ground"
            if fault_land_now:
                cmd_ctrl = FlightCommandInput(
                    vx_twist=0.0,
                    vy_twist=0.0,
                    wz_twist=0.0,
                    strafe=0.0,
                    up=0.0,
                    down=0.0,
                    req_autoland=True,
                    req_fault_autoland=True,
                    emergency_kill=cmd_ctrl.emergency_kill,
                    head=cmd_ctrl.head.copy(),
                )
            cmd_ctrl.getup_held = bool(
                cmd_in.getup_held and not arm.requested and not request_arm and stopped
                and tlm_fresh and tlm.imu_ok and servos is not None and not tick_servo_fault
                and not controller.fc_handoff and not pico.inherited_flight
            )
            accel_norm = (
                float(math.sqrt(tlm.accel_mps2[0] ** 2 + tlm.accel_mps2[1] ** 2 + tlm.accel_mps2[2] ** 2))
                if (tlm_fresh and tlm.imu_ok)
                else None
            )
            was_killed = controller.killed
            out = controller.step(
                st, joints_14, joint_vel_14, cmd_ctrl,
                vbat_v=live_vbat,
                grounded_hint=estimator.grounded_est,
                edf_armed=motors_live,
                accel_norm_mps2=accel_norm, elapsed_s=elapsed_s,
            )
            if controller.killed and not was_killed:
                arm.kill()
                print(f"[run] SAFETY CUTOFF ({controller.kill_reason}) -> disarmed!", flush=True)
            if controller.phase == "ground" and arm.requested:
                if controller.vbat_landed_lock:
                    arm.kill()
                    print("[run] Low battery: disarmed. Replace the pack, then hold Back and press the south button to confirm.", flush=True)
                elif controller.fault_landed_lock or servo_fault_autoland or gamepad_fault_autoland:
                    arm.kill()
                    print("[run] Fault landing complete. Disarmed.", flush=True)
            # 5. Send 14-DoF joint targets to HX servo bus (fault-tolerant: NEVER crash flight loop!)
            if servos is not None and not controller.killed:
                try:
                    servos.write_targets_14(out.joint_targets_14)
                except (OSError, ValueError, RuntimeError) as exc:
                    tick_servo_fault = True
                    tick_servo_reason = f"{tick_servo_reason}; write error: {exc}" if tick_servo_reason else f"write error: {exc}"

            if servos is not None:
                if tick_servo_fault:
                    servo_err_streak += 1
                    if servo_err_streak in (1, 5) or servo_err_streak % 25 == 0:
                        print(
                            f"[run] WARN: leg servo fault #{servo_err_streak} (keeping EDF loop alive): {tick_servo_reason}",
                            flush=True,
                        )
                    if (launching and out.edf_active) or (servo_err_streak >= 5 and controller.phase == "ground" and arm.requested):
                        arm.kill()
                        print("[run] Leg servo fault on ground: thrust inhibited.", flush=True)
                    elif servo_err_streak >= 5 and controller.phase != "ground" and not servo_fault_autoland:
                        servo_fault_autoland = True
                        print("[run] WARN: persistent leg servo fault airborne -> triggering uncancellable AutoLand!", flush=True)
                else:
                    servo_err_streak = 0

            # 6. Send voltage-compensated throttle & tilt to MicoAir405v2 (fault-tolerant try/except #21!)
            try:
                if not arm.requested or controller.killed:
                    pico.send_idle(mode=pico_mode, idle_servo_torque=False, read_back=False)
                    spool.reset()
                    last_tilt_cmd = (0.0, 0.0)
                else:
                    vbat = tlm.vbat_v if tlm.vbat_v > 12.0 else None
                    if tlm.phase == PicoPhase.LOCKED:
                        # Only reached before the motors engaged (e.g. boot lock): request Idle.
                        pico.send_idle(mode=pico_mode, read_back=False)
                        spool.reset()
                        last_tilt_cmd = (0.0, 0.0)
                    elif tlm.phase in (PicoPhase.IDLE, PicoPhase.ARMING):
                        pico.send_command(pico_mode, 0.0, 0.0, 0.0, 0.0, enable=True, read_back=False)
                        spool.reset()
                        last_tilt_cmd = (0.0, 0.0)
                    elif tlm_age > TLM_LINK_LOST_S or controller.fc_handoff:
                        # A range-loss handoff stays with the F405 even if the bus recovers.
                        pass
                    else:
                        # ACTIVE or FAILSAFE (seamless mid-air resume when host link recovers!)
                        thr_l = cal.force_to_throttle(float(out.edf_forces_n[0]), "L", vbat) if out.edf_active else 0.0
                        thr_r = cal.force_to_throttle(float(out.edf_forces_n[1]), "R", vbat) if out.edf_active else 0.0
                        tl = float(out.tilt_rad[0]) if out.edf_active else 0.0
                        tr = float(out.tilt_rad[1]) if out.edf_active else 0.0
                        pico.send_command(pico_mode, thr_l, thr_r, tl, tr, enable=True, read_back=False)
                        spool.step(
                            cal.throttle_to_force(min(thr_l, args.max_throttle), "L", vbat),
                            cal.throttle_to_force(min(thr_r, args.max_throttle), "R", vbat),
                            elapsed_s,
                        )
                        last_tilt_cmd = (tl, tr)
            except (OSError, ValueError) as exc:
                i2c_err_count += 1
                if i2c_err_count <= 5 or i2c_err_count % 25 == 0:
                    print(f"[run] WARN: I2C transient error #{i2c_err_count} (keeping loop alive; F405 holds/failsafes): {exc}", flush=True)

            tick_count += 1
            if tick_count % 25 == 0:
                trm = controller.auto_trim
                print(
                    f"[t={controller.sim_time:6.2f}s] {out.phase}/{out.submode:<11s} "
                    f"z={st.pos[2]:4.2f}m vz={st.vel_world[2]:+5.2f} "
                    f"F=({out.edf_forces_n[0]:4.1f},{out.edf_forces_n[1]:4.1f})N "
                    f"trim=({trm.col_n:+.1f}N,{trm.diff_n:+.1f}N,{math.degrees(trm.pitch_rad):+.1f}d) "
                    f"| {_fmt_tlm(tlm)}",
                    flush=True,
                )
            duration = time.monotonic() - previous_tick
            durations.append(duration)
            overruns += int(duration > CTRL_DT)
            if len(durations) >= 500 or (args.max_ticks and tick_count >= args.max_ticks):
                print(f"[loop] n={len(durations)} mean={1000*np.mean(durations):.2f}ms "
                      f"p99={1000*np.percentile(durations,99):.2f}ms max={1000*max(durations):.2f}ms "
                      f"over20ms={overruns}", flush=True)
                durations.clear()
                overruns = 0
            if args.max_ticks and tick_count >= args.max_ticks:
                break
        return 0
    finally:
        if args.auto_trim_file and not args.no_auto_trim and controller.auto_trim.learned_ticks >= 25:
            try:
                controller.auto_trim.save(args.auto_trim_file)
                print(f"[run] Saved learned hardware Auto-Trim -> {args.auto_trim_file}: {controller.auto_trim.to_dict()}", flush=True)
            except Exception as exc:
                print(f"[run] WARN: Could not save Auto-Trim ({exc})", flush=True)
        print("[run] Closing host link. Active flight stays with the F405.", flush=True)
        pico.close()
        if servos is not None:
            servos.close()
        if trunk_imu is not None:
            trunk_imu.close()
        if gamepad is not None:
            gamepad.close()


def cmd_web(args: argparse.Namespace) -> int:
    from .web_console import WebConsoleConfig, serve_web_console

    kind, usb_port, i2c_bus = _resolve_transport_args(args)
    cfg = WebConsoleConfig(
        assets_dir=Path(args.assets),
        transport=kind,
        usb_port=usb_port,
        i2c_bus=i2c_bus,
        i2c_addr=args.i2c_addr,
        sim=bool(args.sim),
        host=args.host,
        port=int(args.port),
        mass_kg=None if args.mass_kg is None else float(args.mass_kg),
        max_throttle=float(args.max_throttle),
        tethered_max_z_m=float(args.tethered_max_z),
        thrust_lut=args.thrust_lut,
        auto_trim_file=args.auto_trim_file or None,
        servo_port=args.servo_port,
        imu_bus=int(getattr(args, "imu_bus", DEFAULT_IMU_I2C_BUS)),
        imu_addr=int(getattr(args, "imu_addr", DEFAULT_IMU_I2C_ADDR)),
        use_leg_servos=bool(args.with_leg_servos),
        hover_only=bool(getattr(args, "hover_only", False)),
        joystick=getattr(args, "joystick", DEFAULT_JOYSTICK_DEV),
        wait_usb=bool(getattr(args, "wait_usb", False)),
        start_mode=getattr(args, "start_mode", "bench_safe"),
    )
    return serve_web_console(cfg)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wonderduck_flight", description="WonderDuck 6S Flight Runtime (RK3566 / RK3588)")
    sub = p.add_subparsers(dest="command", required=True)

    def add_fc_link(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--transport",
            choices=("usb", "i2c"),
            default=None,
            help="MicoAir405v2 host transport: usb (default, RK3566 USB 3.0 Type-C -> F405 USB-C CDC) or i2c (legacy fallback)",
        )
        sp.add_argument(
            "--usb-port",
            default=DEFAULT_FC_USB_PORT,
            help="MicoAir405v2 USB-C CDC port (default auto -> STM32 /dev/ttyACM*)",
        )
        sp.add_argument(
            "--i2c-bus",
            type=int,
            default=None,
            help="Legacy fallback I2C bus (e.g. 3 or 5); implies --transport i2c when --transport is omitted",
        )
        sp.add_argument("--i2c-addr", type=lambda x: int(x, 0), default=DEFAULT_PICO_I2C_ADDR, help="Legacy F405 I2C address (default 0x32)")
        sp.add_argument("--sim", action="store_true", help="Use in-memory MockPicoTransport (no hardware required)")

    sp_st = sub.add_parser("status", help="Read live 32-byte v3 telemetry from F405 without arming")
    add_fc_link(sp_st)
    sp_st.add_argument("--hz", type=float, default=5.0)
    sp_st.add_argument("--once", action="store_true")
    sp_st.set_defaults(func=cmd_status)

    sp_bc = sub.add_parser("bench-check", help="Safe BenchSafe IMU sign, MTF-02P ToF/flow, tilt-sign & low-throttle spin check")
    add_fc_link(sp_bc)
    sp_bc.add_argument("--spin-pct", type=float, choices=[0.0], default=0.0, help="BenchSafe only accepts zero throttle")
    sp_bc.add_argument("--skip-tof-check", action="store_true", help="Skip interactive MTF-02P ToF/flow verification")
    sp_bc.add_argument("--non-interactive", action="store_true", help="Skip interactive confirmation prompts")
    sp_bc.set_defaults(func=cmd_bench_check)

    sp_cal = sub.add_parser("calibrate-thrust", help="Guided BenchCalib sweep to produce thrust_lut.json")
    add_fc_link(sp_cal)
    sp_cal.add_argument("--max-throttle", type=float, default=0.85)
    sp_cal.add_argument("--hold-s", type=float, default=2.0)
    sp_cal.add_argument("--out", default="thrust_lut.json")
    sp_cal.set_defaults(func=cmd_calibrate_thrust)

    sp_run = sub.add_parser(
        "run", help="Run full 50 Hz WonderDuck flight & ground controller",
        epilog="Start + Back: arm/disarm on ground. LB + RB: emergency stop. After a battery swap, hold Back and press the south button while disarmed.",
    )
    add_fc_link(sp_run)
    sp_run.add_argument("--assets", required=True, help="Directory with policy.json & *.onnx")
    sp_run.add_argument("--servo-port", default=DEFAULT_SERVO_PORT, help="HX servo serial port (default /dev/ttyS3)")
    sp_run.add_argument("--imu-bus", type=int, default=DEFAULT_IMU_I2C_BUS, help="Trunk IMU I2C bus (default 5)")
    sp_run.add_argument("--imu-addr", type=lambda x: int(x, 0), default=DEFAULT_IMU_I2C_ADDR)
    sp_run.add_argument("--joystick", default=DEFAULT_JOYSTICK_DEV, help="Linux joydev path for Xbox, PS3 or Switch Pro")
    sp_run.add_argument("--thrust-lut", default=None, help="Optional calibrated thrust_lut.json path")
    sp_run.add_argument("--require-cal", action="store_true", help="Refuse to start without --thrust-lut")
    sp_run.add_argument("--mass-kg", type=float, default=None, help=f"Total robot mass in kg (default from airframe.json / T7 v3 {TWIN7_ROBOT_MASS_KG:.3f})")
    sp_run.add_argument("--max-throttle", type=float, default=0.95, help="Hard software & F405 inner-loop throttle ceiling (0.25..0.95, default 0.95)")
    sp_run.add_argument("--tethered-max-z", type=float, default=None, help="Optional ceiling height (m) for tethered tests")
    sp_run.add_argument("--bench-safe", action="store_true", help="Stay in F405 BenchSafe mode (zero throttle, +/-15 deg)")
    sp_run.add_argument("--allow-no-tof", action="store_true", help="Permit no ToF for arming only. Live range is required for thrust.")
    sp_run.add_argument("--allow-no-vbat", action="store_true", help="Permit no VBAT for arming only. Battery checks apply before thrust.")
    sp_run.add_argument("--allow-partial-servos", action="store_true", help="Permit partial tilt feedback for arming only. Both servos must centre before thrust.")
    sp_run.add_argument("--outdoor-unrestricted", action="store_true", help="Disable indoor >55 deg tilt cutoff (outdoor full-attitude flight only)")
    sp_run.add_argument("--no-flips", action="store_true", help="Disable 360 deg flips")
    sp_run.add_argument("--no-spacewalk", action="store_true", help="Disable Spacewalk (skip loading spacewalk/glide-stand ONNX)")
    sp_run.add_argument("--no-getup", action="store_true", help="Disable flight/ground getup (skip loading recover/post-rise ONNX)")
    sp_run.add_argument("--hover-only", action="store_true", help="Hover & ground control only (disables spacewalk, flips, getup, boost/berserk)")
    sp_run.add_argument("--wait-usb", action="store_true", help="Idle-wait for MicoAir405v2 /dev/ttyACM* instead of exiting when flight kit is unpowered")
    sp_run.add_argument("--no-servos", action="store_true", help="Run EDF backpack only without opening /dev/ttyS3")
    sp_run.add_argument("--no-trunk-imu", action="store_true", help="Use MicoAir405v2 BMI088 instead of /dev/i2c-5 0x50")
    sp_run.add_argument("--no-ground-onnx", action="store_true", help="Skip loading ONNX ground networks")
    sp_run.add_argument("--auto-trim-file", default="auto_trim.json", help="Path to load/save learned 4-axis hardware Auto-Trim JSON ('' to disable persistence)")
    sp_run.add_argument("--no-auto-trim", action="store_true", help="Disable online 4-axis hardware Auto-Trim integrator")
    sp_run.add_argument("--max-ticks", type=int, default=0, help="Stop after N ticks (0 = run forever)")
    sp_run.set_defaults(func=cmd_run)

    sp_web = sub.add_parser("web", help="Launch RK3566 browser-based flight console (http://<robot-ip>:8095)")
    add_fc_link(sp_web)
    sp_web.add_argument("--assets", required=True, help="Directory with policy.json & *.onnx")
    sp_web.add_argument("--host", default="0.0.0.0", help="HTTP bind host (default 0.0.0.0)")
    sp_web.add_argument("--port", type=int, default=8095, help="HTTP port (default 8095)")
    sp_web.add_argument("--mass-kg", type=float, default=None, help=f"Total robot mass in kg (default from airframe.json / T7 v3 {TWIN7_ROBOT_MASS_KG:.3f})")
    sp_web.add_argument("--max-throttle", type=float, default=0.95, help="Initial flight throttle ceiling (0.25..0.95)")
    sp_web.add_argument("--tethered-max-z", type=float, default=0.25, help="Initial tethered ceiling height in m (default 0.25)")
    sp_web.add_argument("--thrust-lut", default=None, help="Optional calibrated thrust_lut.json path")
    sp_web.add_argument("--auto-trim-file", default="auto_trim.json", help="Path to load/save 4-axis Auto-Trim JSON")
    sp_web.add_argument("--servo-port", default=DEFAULT_SERVO_PORT, help="HX leg servo serial port (default /dev/ttyS3)")
    sp_web.add_argument("--imu-bus", type=int, default=DEFAULT_IMU_I2C_BUS, help="Body trunk IMU I2C bus (default 5)")
    sp_web.add_argument("--imu-addr", type=lambda x: int(x, 0), default=DEFAULT_IMU_I2C_ADDR, help="Body trunk IMU I2C addr (default 0x50)")
    sp_web.add_argument("--with-leg-servos", action="store_true", help="Attach 15-joint leg HX servo bus (stop robotd first)")
    sp_web.add_argument("--hover-only", action="store_true", help="Hover & ground control only (disables spacewalk, flips, getup, boost/berserk)")
    sp_web.add_argument("--joystick", default=DEFAULT_JOYSTICK_DEV, help="Linux joydev path for PS3/Xbox gamepad (default /dev/input/js0)")
    sp_web.add_argument("--wait-usb", action="store_true", help="Start HTTP server even while flight kit USB is unpowered; auto-attach when powered on")
    sp_web.add_argument("--start-mode", choices=("bench_safe", "flight"), default="bench_safe", help="Initial mode (default bench_safe; flight starts disarmed)")
    sp_web.set_defaults(func=cmd_web)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
