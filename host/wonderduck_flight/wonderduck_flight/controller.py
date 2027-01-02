"""Complete 50 Hz WonderDuck flight & ground policy state machine for real hardware.

Ports the full arbitration stack from `flight-pack.js` + `policy-control.js`:
  1. Hardware/software Kill Switch & 6S critical low-voltage forced AutoLand
  2. `spin360` 360° pirouette + backflip with safe mid-flip interrupt & re-trigger queue
  3. `airRecover` 360° singularity-free PPO (`airRecoverActor` 5060 v2)
  4. `autoLand` PPO zero-fall landing (`autolandActor`)
  5. Normal flight (`lqrCore` + `flightActor`, 10 km/h boost, automatic landing flare)
  6. Airborne `airPose` anti-stiction PI leg hold
  7. Ground ONNX policies (`ground.onnx`, `heading-stand.onnx`, `spacewalk.onnx`, `recover.onnx`)
     plus silent-normal `standCatch` sub-1g anti-tip pulse.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Any
import numpy as np

from .constants import (
    TRUNK_TO_FOOT_Z_M,
    CRIT_VBAT_V,
    CTRL_DT,
    GRAVITY,
    HOME_POSE_14,
    JOINT_LIMITS_14,
    PEAK_THRUST_N,
    ROBOT_MASS_KG,
    THRUST_TAU_S,
    TILT_LIMIT_FLIGHT_RAD,
    TILT_LIMIT_RECOVER_RAD,
    clamp_t7_v3_head_envelope_14,
    load_airframe_defaults,
)
from .flight_feedback import (
    FlightState,
    FlipState,
    ParsedFlightPolicy,
    _axis_angle_error,
    _eval_mlp,
    air_recover_controls,
    autoland_controls,
    berserk_controls,
    clip,
    flight_controls,
    flip_controls,
    wb_air_recover_controls,
    wb_flight_eval,
    wrap_angle,
    yaw_of,
)
from .flight_observer import FlightObserver, ParsedEsoWave
from .hw_wonderduck import FlightCommandInput


MIN_FLIGHT_TWR = 1.05
TOSS_SPOOL_S = 0.092  # Slow end of the project's 42–92 ms EDF response envelope.
REFERENCE_LOSS_S = 3 * CTRL_DT
LAUNCH_RANGE_LOSS_S = 0.24
# Hover-only: the host still has attitude and height without optical flow, while the F405 has no flow either.
# Ride through short dropouts level, then let the host land instead of stopping commands in midair.
HOVER_FLOW_LOSS_LAND_S = 0.50
HOVER_LAND_STICK_MPS = 0.35    # stick speed kept during hover-only landings, same as in hover
HOVER_FLOW_COAST_TAU_S = 0.60  # fade-out of the inertial velocity estimate without flow updates

# Forward tilt that balances the aft CG, before the first flight has measured it. The servo readback averaged
# 2.4-3.3 deg in the 2027-01-01 hovers and 4.1-4.6 deg on 2027-01-02.
BALANCE_TILT_SEED_RAD = math.radians(3.5)
BALANCE_TILT_LIMITS_RAD = (-0.03, 0.14)
# Balance observer: d(pitch rate)/dt = GAIN * (measured tilt - balance tilt). No optical flow involved.
BALANCE_PITCH_GAIN = 200.0     # rad/s^2 per rad, upper end of the measured 142-220: a low value rings with 60 ms servos
BALANCE_OBS_BW_RAD_S = 3.0


@dataclass
class AutoTrimState:
    """Online adaptive hardware trim for CG shift, L/R thrust asymmetry, servo zero & mass/sag offset."""

    col_n: float = 0.0        # per-duct collective thrust offset (N), clamped [-3.5, +3.5]
    diff_n: float = 0.0       # roll differential thrust offset (N, +L / -R), clamped [-2.4, +2.4]
    pitch_rad: float = 0.0    # legacy field (always 0.0; see balance_tilt_rad)
    yaw_rad: float = 0.0      # scissor yaw tilt offset (rad, +L / -R), clamped [-0.08, +0.08]
    learned_ticks: int = 0
    balance_tilt_rad: float = BALANCE_TILT_SEED_RAD  # hover-only: forward tilt with zero pitch torque (rad)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "col_n": round(float(self.col_n), 5),
            "diff_n": round(float(self.diff_n), 5),
            "pitch_rad": round(float(self.pitch_rad), 6),
            "balance_tilt_rad": round(float(self.balance_tilt_rad), 6),
            "yaw_rad": round(float(self.yaw_rad), 6),
            "learned_ticks": int(self.learned_ticks),
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AutoTrimState":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            col_n=clip(float(data.get("col_n", 0.0)), -3.5, 3.5),
            diff_n=clip(float(data.get("diff_n", 0.0)), -2.4, 2.4),
            pitch_rad=0.0,  # legacy files: ignore stale attitude-learned pitch (see step())
            yaw_rad=clip(float(data.get("yaw_rad", 0.0)), -0.08, 0.08),
            learned_ticks=int(data.get("learned_ticks", 0)),
            # `hover_pitch_rad` in older files was a partial position trim, not this angle: start from the seed.
            balance_tilt_rad=clip(float(data.get("balance_tilt_rad", BALANCE_TILT_SEED_RAD)), *BALANCE_TILT_LIMITS_RAD),
        )


@dataclass
class StepOutput:
    """Commands emitted at 50 Hz to both the 14-DoF leg/head servos and Pico backpack."""

    phase: str                  # "ground" | "takeoff" | "air"
    submode: str                # "ground" | "getup" | "spacewalk" | "stand_catch" | "flight" | "air_recover" | "spin360" | "autoland" | "toss_brake" | "fc_handoff" | "killed"
    edf_forces_n: np.ndarray    # [fL, fR] N
    tilt_rad: np.ndarray        # [tL, tR] rad
    joint_targets_14: np.ndarray  # rad (14 policy joints, clamped to JOINT_LIMITS_14)
    edf_active: bool


class _OnnxRunner:
    """Thin wrapper around onnxruntime.InferenceSession (lazy optional import)."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        self.in_dim = int(self.sess.get_inputs()[0].shape[-1])

    def run(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        out = self.sess.run([self.out_name], {self.in_name: x})[0]
        return np.asarray(out[0], dtype=np.float64)


class WonderDuckFlightController:
    """Unified aerial + ground controller for RK3566 / RK3588 real hardware."""

    def __init__(
        self,
        assets_dir: str | Path,
        load_ground_onnx: bool = True,
        peak_thrust_n: float | None = None,
        robot_mass_kg: float | None = None,
        enable_flips: bool = True,
        enable_spacewalk: bool = True,
        enable_getup: bool = True,
        hover_only: bool = False,
        tethered_max_z_m: float | None = None,
        enable_auto_trim: bool = True,
        initial_auto_trim: AutoTrimState | None = None,
        indoor_safe_mode: bool = False,
        indoor_tilt_cutoff_deg: float = 55.0,
        toss_to_hover: bool = False,
        toss_delay_ms: int = 240,
        toss_min_tof_m: float = 0.60,
        enable_ground_hop_save: bool = False,
    ):
        self.assets_dir = Path(assets_dir)
        raw_cfg = json.loads((self.assets_dir / "policy.json").read_text(encoding="utf-8"))
        self.cfg = ParsedFlightPolicy(raw_cfg)
        eso_path = self.assets_dir / "eso-wave.json"
        if self.cfg.eso_wave is None and eso_path.exists():
            self.cfg.eso_wave = ParsedEsoWave(json.loads(eso_path.read_text(encoding="utf-8")))
        if self.cfg.eso_wave is None:
            raise ValueError("缺少 eso-wave.json")
        self.cfg.eso_wave.check()
        self.observer = FlightObserver(
            CTRL_DT,
            com_x=self.cfg.eso_wave.com_x,
            com_z=self.cfg.eso_wave.com_z,
            roll_torque_gain=self.cfg.eso_wave.roll_torque_gain,
            diff_per_alpha=self.cfg.eso_wave.diff_per_alpha,
        )
        for field, width, size in (
            ("actor", 19, 4), ("motion_actor", 122, 4), ("boost_actor", 24, 4),
            ("sprint_actor", 22, 2), ("landing_pose_actor", 16, 4),
            ("autoland_actor", 16, 4), ("forced_landing_actor", 16, 4),
            ("air_recover_actor", 19, 4), ("flip_actor", 28, 5), ("glide_exit", 46, 1),
        ):
            net = getattr(self.cfg, field)
            if not net or net[0][0].shape[1] != width or not all(np.isfinite(a).all() for layer in net for a in layer):
                raise ValueError(f"policy.json: {field} 缺失或输入维度错误")
            sample = _eval_mlp(np.zeros(width), net)
            if sample.shape != (size,) or not np.isfinite(sample).all():
                raise ValueError(f"policy.json: {field} 输出错误")
        default_mass_kg, default_peak_n, _default_tau_s = load_airframe_defaults(self.assets_dir)
        eff_peak = default_peak_n if peak_thrust_n is None else float(peak_thrust_n)
        eff_mass = default_mass_kg if robot_mass_kg is None else float(robot_mass_kg)
        self.nominal_peak_thrust = float(eff_peak)
        self.peak_thrust = float(eff_peak)
        self.mass = float(eff_mass)
        self.weight = self.mass * GRAVITY
        self.max_accel = (2.0 * self.peak_thrust) / self.mass
        self.upward_reserve = self.max_accel - GRAVITY
        self.hover_only = bool(hover_only)
        self.enable_flips = bool(enable_flips) and not self.hover_only
        self.enable_spacewalk = bool(enable_spacewalk) and not self.hover_only
        self.enable_getup = bool(enable_getup) and not self.hover_only
        self.tethered_max_z_m = tethered_max_z_m
        self.enable_auto_trim = bool(enable_auto_trim)
        self.auto_trim = initial_auto_trim if initial_auto_trim is not None else AutoTrimState()
        self.indoor_safe_mode = bool(indoor_safe_mode)
        self.indoor_tilt_cutoff_deg = float(clip(indoor_tilt_cutoff_deg, 30.0, 75.0))
        self.toss_to_hover = bool(toss_to_hover) and not self.indoor_safe_mode
        self.toss_delay_ms = int(clip(toss_delay_ms, 120, 350))
        self.toss_min_tof_m = float(max(0.35, toss_min_tof_m))
        # Disabled by default on real hardware: prevents uncommanded 95% throttle ground jumps
        # when tilted on the bench or settling after touchdown!
        self.enable_ground_hop_save = bool(enable_ground_hop_save) and not self.indoor_safe_mode

        for name in ("joints", "prev"):
            values = np.asarray((self.cfg.stand_spawn or {}).get(name), dtype=float)
            if values.shape != (14,) or not np.isfinite(values).all():
                raise ValueError(f"无效的 standSpawn.{name}")
        self.stand_spawn_joints_14 = np.asarray(self.cfg.stand_spawn["joints"], dtype=np.float64)
        self.stand_spawn_prev_14 = np.asarray(self.cfg.stand_spawn["prev"], dtype=np.float64)
        self.sessions: dict[str, _OnnxRunner] = {}
        if load_ground_onnx:
            self._load_onnx_models()

        self.vbat_landed_lock = False
        self.vbat_forced_land = False
        self.reset()

    def update_live_peak_thrust(self, eff_peak_n: float) -> None:
        """Update single-duct available peak thrust (N) in real time as 6S battery voltage sags."""
        self.peak_thrust = max(2.0, float(eff_peak_n))
        self.max_accel = (2.0 * self.peak_thrust) / self.mass
        self.upward_reserve = self.max_accel - GRAVITY

    def _trim_tilt_pair(self) -> tuple[float, float]:
        ref_l = float(self.cfg.ref[7]) if len(self.cfg.ref) > 8 else 0.0
        ref_r = float(self.cfg.ref[8]) if len(self.cfg.ref) > 8 else 0.0
        return (
            ref_l + self.auto_trim.pitch_rad + self.auto_trim.yaw_rad,
            ref_r + self.auto_trim.pitch_rad - self.auto_trim.yaw_rad,
        )

    def _apply_auto_trim(self, cmds: np.ndarray, flim: float) -> np.ndarray:
        """Overlay learned 4-axis hardware trim with roll-priority thrust allocation."""
        if not self.enable_auto_trim:
            return cmds
        f_l = float(cmds[0]) + self.auto_trim.col_n + self.auto_trim.diff_n
        f_r = float(cmds[1]) + self.auto_trim.col_n - self.auto_trim.diff_n
        peak = self.peak_thrust
        diff = clip(0.5 * (f_l - f_r), -0.5 * peak, 0.5 * peak)
        col = clip(0.5 * (f_l + f_r), abs(diff), max(abs(diff), peak - abs(diff)))
        t_l = clip(float(cmds[2]) + self.auto_trim.pitch_rad + self.auto_trim.yaw_rad, -flim, flim)
        t_r = clip(float(cmds[3]) + self.auto_trim.pitch_rad - self.auto_trim.yaw_rad, -flim, flim)
        return np.array([col + diff, col - diff, t_l, t_r], dtype=np.float64)

    def _load_onnx_models(self) -> None:
        mapping = {
            "walk": "ground.onnx",
            "stand": "stand-loaded.onnx",
            "heading_stand": "heading-stand.onnx",
            "touchdown_stand": self.cfg.touchdown_stand_policy or "touchdown-stand.onnx",
        }
        if self.enable_spacewalk:
            mapping["glide_stand"] = self.cfg.glide_stand_policy or "glide-stand.onnx"
            mapping["spacewalk"] = "spacewalk.onnx"
        if self.enable_getup:
            mapping["getup_stand"] = self.cfg.getup_stand_policy or "post-rise.onnx"
            mapping["recover"] = "recover.onnx"
        widths = {"walk": 1037, "stand": 1037, "heading_stand": 63, "glide_stand": 70,
                  "touchdown_stand": 70, "getup_stand": 70, "spacewalk": 68, "recover": 1241}
        for key, fname in mapping.items():
            try:
                session = _OnnxRunner(self.assets_dir / fname)
                expected_input = {1037: "gait_history", 1241: "recovery_supply_history", 70: "glide_motion"}.get(widths[key])
                if expected_input and session.in_name != expected_input:
                    raise ValueError(f"需要 {expected_input} 输入")
                if key == "spacewalk" and session.in_name == "glide_intent":
                    width = 71
                elif key == "spacewalk" and session.in_name in ("glide_supply", "glide_supply_brake"):
                    width = 69
                else:
                    width = widths[key]
                sample = session.run(np.zeros(width))
                size = 18 if key in ("recover", "spacewalk") else 14
                if sample.shape != (size,) or not np.isfinite(sample).all():
                    raise ValueError("输出维度错误或包含非有限值")
                self.sessions[key] = session
            except Exception as exc:
                raise RuntimeError(f"模型自检失败 {fname}: {exc}") from exc

        # Optional pure-legs Sit-to-Stand policy (`sit-to-stand.onnx`, 4x48=192D proprioceptive history)
        sit_path = self.assets_dir / "sit-to-stand.onnx"
        if sit_path.exists():
            try:
                sit_sess = _OnnxRunner(sit_path)
                if sit_sess.in_dim != 192:
                    raise ValueError(f"期望 192D 输入，实际 {sit_sess.in_dim}")
                sample = sit_sess.run(np.zeros(192))
                if sample.shape != (14,) or not np.isfinite(sample).all():
                    raise ValueError("输出维度错误或包含非有限值")
                self.sessions["sit_to_stand"] = sit_sess
            except Exception as exc:
                raise RuntimeError(f"模型自检失败 sit-to-stand.onnx: {exc}") from exc

    def reset(self) -> None:
        self.vbat_landed_lock |= self.vbat_forced_land
        self.phase = "ground"
        self.killed = False
        self.kill_reason = ""
        self.indoor_tilt_ticks = 0
        self.freefall_ticks = 0
        self.toss_triggered = False
        self.toss_braking = False
        self.x = 0.0
        self.y = 0.0
        self.z = 0.35
        self.yaw = 0.0
        self.takeoff_z = 0.40
        self.braking = False
        self.brake_ticks = 0
        self.was_moving = False
        self.wind_int = np.zeros(3, dtype=np.float64)
        self.vx_air_cmd = 0.0
        self.vy_air_cmd = 0.0
        self.flare_ticks = 0
        self.auto_land_flare_ticks = 0
        self.auto_land_ge_trim = 0.0
        self._last_air_tilt = np.zeros(2, dtype=np.float64)
        self.td_tilt_hold = np.zeros(2, dtype=np.float64)
        self.foot_ticks = 0
        self.contact_ticks = 0
        self.landed_at = -10.0
        self.sim_time = 0.0

        self.auto_land = False
        self.pending_auto_land = False
        self.auto_land_anchor: tuple[float, float] | None = None
        self.spin360: FlipState | None = None
        self.spin_request = False
        self.spin_queued = False
        self.air_recover = False
        self.air_recover_calm = 0
        self.indoor_tilt_ticks = 0
        self.freefall_ticks = 0
        self.hop_save_ticks = 0
        self.hop_save_active = False

        self.spacewalk = False
        self.sw_active = False
        self.sw_stop_ticks = 0
        self.sw_clock = math.pi * 0.5
        self.sw_ref_yaw: float | None = None
        self.sw_prev18 = np.zeros(18, dtype=np.float64)
        self.sw_last_command = np.zeros(3, dtype=np.float64)
        self.sw_edf_cmd = np.zeros(4, dtype=np.float64)
        self.sw_exit_at = -10.0
        self.berserk_latched = False
        self.air_move_brake = False
        self.air_move_brake_ticks = 0
        self.observer.reset()

        self.stand_catch = False
        self.stand_catch_ticks = 0
        self.stand_catch_cooldown = 0
        self.vbat_crit_ticks = 0
        self.low_margin_ticks = 0
        self.vbat_forced_land = False
        self.fault_forced_land = False
        self.fault_landed_lock = False
        self.fc_handoff = False
        self.post_land_wait_neutral = False
        self.post_land_cooldown_until = -10.0
        self.takeoff_started_at = -10.0
        self.launch_height = None
        self.lift_seen = False
        self.last_takeoff_rejected_reason = ""

        self.air_int = np.zeros(14, dtype=np.float64)
        self.tilt_obs = np.zeros(2, dtype=np.float64)
        self.balance_tilt = float(self.auto_trim.balance_tilt_rad)
        self._balance_rate = 0.0
        self._land_steering = False
        self.pt_lp = 0.0
        self.pt_obs = 0.0
        self.pt_dc = 0.0
        self.pt_pipe = [0.0, 0.0, 0.0]
        self.xy_int_w = np.zeros(2, dtype=np.float64)
        self.wb_prev_flight_18 = np.zeros(18, dtype=np.float64)
        self.wb_prev_rec_18 = np.zeros(18, dtype=np.float64)
        self.wb_limb_delta_14 = np.zeros(14, dtype=np.float64)
        self.landing_pose_blend = 0.0

        # Ground ONNX state
        self.last_action_14 = np.zeros(14, dtype=np.float64)
        self.last_target_offset_14 = np.zeros(14, dtype=np.float64)
        self.has_last_target = False
        self.prev_owned: bool | None = None
        self.stand_hold_steps = 0
        self.stand_heading: float | None = None
        self.was_turning = False
        self.vx_ground = 0.0
        self.yaw_ground = 0.0
        self.ground_heading: float | None = None
        self._history_session: _OnnxRunner | None = None
        self._ground_frames: np.ndarray | None = None
        self._motion_frames: list[np.ndarray] = []
        self._sit_hist: np.ndarray | None = None
        self._sit_cmd_14: np.ndarray | None = None
        self._sit_steady_ticks: int = 0
        self._ground_blend_from: np.ndarray | None = None
        self._ground_blend_ticks: int = 0
        self._ground_blend_total: int = 20
        self.getup_frames = None
        self.getup_held = False
        self.handoff_stand = None
        self.sw_exit_pending = False
        self.boost_braking = False
        self.sprint_plan = None
        self.step_phase = None

    def confirm_battery_swap(self) -> bool:
        """Clear only after the operator confirms a fresh battery while disarmed."""
        if self.phase != "ground" or not self.vbat_landed_lock:
            return False
        self.vbat_landed_lock = False
        return True

    def ground_thrust_requested(self, cmd: FlightCommandInput) -> bool:
        if self.phase != "ground":
            return False
        flip = cmd.req_flip and self.enable_flips and not self.indoor_safe_mode and self.tethered_max_z_m is None
        walking = self.enable_spacewalk and (self.spacewalk != cmd.req_toggle_spacewalk)
        return cmd.up > 0.04 or flip or (
            walking and (self.sw_active or any((cmd.vx_twist, cmd.vy_twist, cmd.strafe, cmd.wz_twist)))
        )

    def braking_distance(
        self, vz: float, force_sum: float, *, peak_thrust_n: float | None = None, tau_s: float = THRUST_TAU_S
    ) -> float:
        if vz >= 0.0:
            return 0.0
        max_accel = self.max_accel if peak_thrust_n is None else 2.0 * peak_thrust_n / self.mass
        reserve = max_accel - GRAVITY
        if reserve <= 0.0:
            return float("inf")
        shortfall = max(0.0, max_accel - force_sum / self.mass) * tau_s
        lo, hi = 0.0, (shortfall - vz) / reserve
        for _ in range(10):
            t = 0.5 * (lo + hi)
            if vz + reserve * t - shortfall * (-math.expm1(-t / tau_s)) < 0.0:
                lo = t
            else:
                hi = t
        return -(vz * hi + 0.5 * reserve * hi * hi - shortfall * (hi + tau_s * math.expm1(-hi / tau_s)))

    def toss_required_clearance_m(
        self, delay_ms: int | None = None, peak_thrust_n: float | None = None
    ) -> float:
        """Foot clearance before release, including sampling delay, spool-up and braking."""
        peak = self.peak_thrust if peak_thrust_n is None else peak_thrust_n
        if 2.0 * peak < MIN_FLIGHT_TWR * self.weight:
            return math.inf
        delay = self.toss_delay_ms if delay_ms is None else delay_ms
        t = (math.ceil(delay / (CTRL_DT * 1000.0)) + 1) * CTRL_DT
        stop = self.braking_distance(-GRAVITY * t, 0.0, peak_thrust_n=peak, tau_s=TOSS_SPOOL_S)
        return 0.5 * GRAVITY * t * t + max(self.toss_min_tof_m, stop + 0.18)

    def _enter_air(self, st: FlightState, launch: bool) -> None:
        self._history_session = None
        self.x = float(st.pos[0])
        self.y = float(st.pos[1])
        self.z = float(st.pos[2])
        self.yaw = yaw_of(st.quat)
        self.phase = "takeoff" if launch else "air"
        self.takeoff_started_at = self.sim_time
        home_ok = (
            (0.025 <= self.z <= 0.165)
            if self.hover_only
            else (abs(self.z - TRUNK_TO_FOOT_Z_M) <= 0.022)
        )
        self.launch_height = self.z if launch and home_ok and abs(st.vel_world[2]) < 0.16 else None
        self.lift_seen = not launch
        self.takeoff_z = max(self.z + 0.28, 0.40)
        if self.tethered_max_z_m is not None:
            self.takeoff_z = min(self.takeoff_z, self.tethered_max_z_m)
        self.braking = not launch
        self.brake_ticks = 0
        self.wind_int.fill(0.0)
        self.vx_air_cmd = 0.0
        self.vy_air_cmd = 0.0
        self.flare_ticks = 0
        self.auto_land_flare_ticks = 0
        self.auto_land_ge_trim = 0.0
        self._last_air_tilt = np.zeros(2, dtype=np.float64)
        self.td_tilt_hold = np.zeros(2, dtype=np.float64)
        self._motion_frames.clear()
        self.boost_braking = False
        self.sprint_plan = None
        self.handoff_stand = None
        self.sw_exit_pending = False
        self.step_phase = None
        self.foot_ticks = 0
        self.contact_ticks = 0
        self.auto_land = False
        self.pending_auto_land = False
        self.auto_land_anchor = None
        self.spin360 = None
        self.spin_queued = False
        self.air_recover = False
        self.air_recover_calm = 0
        self.indoor_tilt_ticks = 0
        self.freefall_ticks = 0
        self.hop_save_ticks = 0
        self.hop_save_active = False
        self.air_int.fill(0.0)
        self.tilt_obs.fill(0.0)
        self.balance_tilt = float(self.auto_trim.balance_tilt_rad)
        self._balance_rate = 0.0
        self._land_steering = False
        self.pt_lp = 0.0
        self.pt_obs = 0.0
        self.pt_dc = 0.0
        self.pt_pipe = [0.0, 0.0, 0.0]
        self.xy_int_w.fill(0.0)
        self.stand_catch = False
        self.stand_catch_ticks = 0
        self.ground_heading = None

    def _air_pose(self, joints_14: np.ndarray, st: FlightState, cmd: FlightCommandInput) -> np.ndarray:
        preparing = (
            self.cfg.landing_approach is not None
            and self.phase == "air"
            and (cmd.down > cmd.up + 0.04 or self.auto_land)
        )
        pose_target = clip((0.20 - float(st.pos[2])) / 0.075, 0.0, 1.0) if preparing else 0.0
        self.landing_pose_blend += clip(pose_target - self.landing_pose_blend, -6.0 * CTRL_DT, 6.0 * CTRL_DT)
        if self.landing_pose_blend > 0.0 and self.cfg.stand_spawn and "joints" in self.cfg.stand_spawn:
            spawn_j = np.asarray(self.cfg.stand_spawn["joints"], dtype=np.float64)
            target = HOME_POSE_14 + (spawn_j - HOME_POSE_14) * self.landing_pose_blend
        else:
            target = HOME_POSE_14.copy()
        if (self.auto_land or cmd.down > cmd.up + .04) and self.phase == "air":
            obs = np.r_[.4 * st.pos[2], .4 * st.vel_world[2], st.vel_world[:2], 2 * st.rotmat[6:8],
                        st.omega_body, st.foot_clearance, st.tilt_pos, st.act / self.nominal_peak_thrust,
                        2 * self.peak_thrust / self.weight - 1, self.peak_thrust / self.nominal_peak_thrust - 1]
            blend = np.clip(self.landing_pose_blend + _eval_mlp(obs, self.cfg.landing_pose_actor), 0, 1)
            frac = blend[[3, 3, 0, 1, 2, 3, 3, 3, 3, 3, 3, 0, 1, 2]]
            target = HOME_POSE_14 + (np.asarray(self.cfg.stand_spawn["joints"]) - HOME_POSE_14) * frac
        elif self.phase == "air" and (self.cfg.whole_body_air_actor is not None or self.cfg.wb_air_recover_actor is not None):
            wb_gain = max(0.0, 1.0 - float(self.landing_pose_blend))
            if wb_gain > 1e-3:
                target = np.clip(target + wb_gain * self.wb_limb_delta_14, JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1])
        err = target - joints_14
        self.air_int = np.clip(self.air_int + np.clip(err, -0.45, 0.45) * (3.2 * CTRL_DT), -0.55, 0.55)
        out = target + self.air_int + 0.40 * err
        return np.clip(out, JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1])

    def _ground_offset(self, st: FlightState, walk_bias: bool) -> tuple[np.ndarray, float] | None:
        w = self.cfg.walk_bias if walk_bias else self.cfg.stand_bias
        if w is None or self.cfg.landing_bias is None:
            return None
        r = st.rotmat
        roll = clip(float(w[8]) * math.atan2(r[7], r[8]) + float(w[9]) * float(st.omega_body[0]), -0.25, 0.25)
        decay = clip(1.0 - (self.sim_time - self.landed_at) / max(1e-3, float(self.cfg.landing_bias[3])), 0.0, 1.0)
        leg = [float(w[i]) + (float(w[i + 3]) if walk_bias else 0.0) + float(self.cfg.landing_bias[i]) * decay for i in range(3)]
        leg[0] += clip(float(w[6]) * math.asin(clip(-r[6], -1.0, 1.0)) + float(w[7]) * float(st.omega_body[1]), -0.35, 0.35)
        bias = np.array([0.0, roll, leg[0], leg[1], leg[2], 0.0, 0.0, 0.0, 0.0, 0.0, roll, -leg[0], -leg[1], -leg[2]], dtype=np.float64)
        return bias, math.exp(float(w[10]))

    def _glide_motion(self, st: FlightState) -> np.ndarray:
        yaw = yaw_of(st.quat)
        c, s = math.cos(yaw), math.sin(yaw)
        x, y, z = st.vel_world
        return np.r_[c*x + s*y, c*y - s*x, z, st.act / self.nominal_peak_thrust, st.tilt_pos / 1.22]

    def _handoff(self, name: str | None, previous=None):
        self.handoff_stand = self.sessions.get(name)
        self._history_session = None
        self.stand_heading = self.ground_heading = self.step_phase = None
        self.stand_hold_steps = 0
        self.prev_owned = None
        self.has_last_target = False
        self.vx_ground = self.yaw_ground = 0.0
        self.last_action_14[:] = 0.0 if previous is None else previous

    def _cycle(self, twist):
        vx, _, wz = twist
        cycle = self.cfg.gait_cycle
        if cycle is None or abs(vx) + abs(wz) <= .05:
            self.step_phase = None
            return 0.0
        straight, turn = int(vx < 0), 2 + int(wz < 0)
        total = abs(vx) + .35*abs(wz)
        mix = abs(vx)/total
        if self.step_phase is None:
            self.step_phase = cycle.get("startPhasesRad", [0]*4)[straight if mix >= .5 else turn]
        params = np.asarray(cycle["params"])
        f, stride, lift, sway, lead, toe, hip, knee, ankle, yaw, amp = mix*params[straight] + (1-mix)*params[turn]
        self.step_phase = (self.step_phase + math.tau*f*CTRL_DT) % math.tau
        level = min(total/.15, 1.)
        delta = np.zeros(14)
        for i, base in enumerate((0, 9)):
            sign = 1-2*i
            a = self.step_phase + math.pi*i
            xyz = [stride*(vx-sign*wz*.05*yaw)*math.cos(a)/(4*f),
                   lift*max(0., -math.sin(a))*level, toe*math.sin(a)*level]
            delta[base:base+2] = amp*wz*math.cos(a), sway*math.sin(self.step_phase+lead)*level
            delta[base+2:base+5] = np.clip(np.asarray(cycle["ik"][i]) @ xyz, -1.1, 1.1) + sign*level*np.array([hip,knee,ankle])
        return delta

    def _getup_targets(self, st, joints, velocities):
        """One manually held, propulsion-isolated recovery attempt."""
        r = st.rotmat
        if self.getup_frames is None:
            self.getup_origin = st.pos[:2].copy()
            self.getup_peak = 0.
            self.getup_ticks = 0
            self._handoff(None)
        dx, dy = st.pos[:2] - self.getup_origin
        self.getup_peak = max(self.getup_peak, math.hypot(dx, dy))
        if self.getup_ticks >= 240 or self.getup_peak > .75:
            self.getup_frames = None
            self.handoff_stand = None
            return np.clip(joints, JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1])
        if r[8] > .90 and st.surface_z > .075 and st.foot_clearance < .012 and abs(st.vel_world[2]) < .45:
            self.getup_frames = None
            self._handoff("getup_stand", self.last_action_14)
            return self._step_ground_onnx(st, joints, velocities, FlightCommandInput())
        yaw = yaw_of(st.quat)
        c, s = math.cos(yaw), math.sin(yaw)
        frame = np.zeros(73, dtype=np.float32)
        frame[:6] = np.r_[st.omega_body, -r[6:9]]
        frame[6:20] = joints - HOME_POSE_14
        frame[20:34] = velocities
        frame[34:48] = self.last_action_14
        frame[48:50] = np.clip([(st.pos[2]-.11)*5, st.vel_world[2]*1.5], -3, 3)
        frame[50:52] = np.clip(np.asarray(st.foot_z)*10, 0, 3)
        frame[52:54] = np.clip(st.tilt_pos/(math.pi/2), -1, 1)
        frame[54:56] = np.clip(st.act/self.nominal_peak_thrust, 0, 1.5)
        frame[61] = clip((1-r[8])*2.5, 0, 5)
        side = 0 if -r[6] > .5 else 1 if r[6] > .8 and r[8] < .30 else 2 if r[7] < 0 else 3
        frame[62+side] = 1
        vx, vy = self._glide_motion(st)[:2]
        frame[66:71] = np.clip([8*(dx*c+dy*s), 8*(dy*c-dx*s), vx, vy, 6*self.getup_peak], -3, 3)
        frame[71:73] = -1  # No thrust available while disarmed.
        if self.getup_frames is None:
            self.getup_frames = np.tile(frame, (17, 1))
        else:
            self.getup_frames[1:] = self.getup_frames[:-1]
            self.getup_frames[0] = frame
        self.getup_ticks += 1
        raw = self.sessions["recover"].run(self.getup_frames.ravel())
        if not np.isfinite(raw).all():
            self.getup_frames = None
            self.handoff_stand = None
            return joints.copy()
        self.last_action_14 = raw[:14].copy()
        return np.clip(HOME_POSE_14 + raw[:14], JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1])

    def _step_ground_onnx(
        self,
        st: FlightState,
        joints_14: np.ndarray,
        joint_vel_14: np.ndarray,
        cmd: FlightCommandInput,
    ) -> np.ndarray:
        if "walk" not in self.sessions and "heading_stand" not in self.sessions:
            return HOME_POSE_14.copy()

        # Ground command smoothing (matches flight-pack.js groundCommand)
        vxy_g = math.hypot(float(st.vel_world[0]), float(st.vel_world[1]))
        wxy_g = math.hypot(float(st.omega_body[0]), float(st.omega_body[1]))
        sw_exit_age = self.sim_time - self.sw_exit_at
        sw_busy = (
            self.sw_exit_at > 0.0
            and sw_exit_age < 0.85
            and (sw_exit_age < 0.45 or self.stand_catch or vxy_g > 0.18 or wxy_g > 0.85)
        )
        if self.sim_time - self.landed_at < 0.5 or sw_busy:
            self.vx_ground = 0.0
            self.yaw_ground = 0.0
            twist = np.zeros(3, dtype=np.float64)
        else:
            vx_in, vy_in, wz_in = cmd.vx_twist, cmd.vy_twist, cmd.wz_twist
            vx_stick = max(1.0, math.hypot(vx_in / 0.3, wz_in * 0.45))
            turn_stick = max(1.0, math.hypot(vx_in / 0.3 * 0.65, wz_in))
            turn = 0.95 * wz_in / turn_stick
            if not self.spacewalk and abs(vx_in) > 0.001 and abs(turn) < 0.001:
                heading = yaw_of(st.quat)
                if self.ground_heading is None:
                    self.ground_heading = heading
                gain = 1.2 if vx_in > 0 else 0.45
                cap = 0.28 if vx_in > 0 else 0.14
                turn = clip(gain * wrap_angle(self.ground_heading - heading), -cap, cap)
            else:
                self.ground_heading = None
            straight = vx_in > .10 and abs(vy_in) + abs(wz_in) < .001
            forward = .115 + .05 * clip((vx_in-.10)/.20, 0, 1) if straight else .5*vx_in/vx_stick
            self.vx_ground += clip(forward - self.vx_ground, -0.48 * CTRL_DT, 0.48 * CTRL_DT)
            self.yaw_ground += clip(turn - self.yaw_ground, -2.40 * CTRL_DT, 2.40 * CTRL_DT)
            twist = np.array([self.vx_ground, 0.5 * vy_in, self.yaw_ground], dtype=np.float64)

        moving = float(np.linalg.norm(twist)) > 0.05
        if moving:
            self.handoff_stand = None
            self.stand_hold_steps = 40 if getattr(self.sessions.get("walk"), "in_name", "") == "gait_history" else 10
            slot = "walk"
            walk_bias = True
        elif self.stand_hold_steps > 0:
            walk_bias = self.stand_hold_steps > 25
            self.stand_hold_steps -= 1
            slot = "walk"
        else:
            slot = "stand"
            walk_bias = False

        if slot == "stand" and self._history_session is self.sessions.get("walk") and getattr(self._history_session, "in_name", "") == "gait_history":
            slot = "walk"
        if slot == "stand" and self.handoff_stand is not None:
            sess = self.handoff_stand
            cur_owned = True
        elif slot == "stand" and "heading_stand" in self.sessions:
            sess = self.sessions["heading_stand"]
            cur_owned = True
        elif slot == "walk" and "walk" in self.sessions:
            sess = self.sessions["walk"]
            cur_owned = False
        else:
            sess = self.sessions.get("stand") or self.sessions.get("walk")
            cur_owned = False
        if sess is None:
            return HOME_POSE_14.copy()

        corr = None if cur_owned else self._ground_offset(st, walk_bias)
        if self.has_last_target and self.prev_owned is not None and self.prev_owned != cur_owned:
            if cur_owned:
                self.last_action_14 = self.last_target_offset_14.copy()
            elif corr is not None:
                self.last_action_14 = self.last_target_offset_14 - corr[0]

        r = st.rotmat
        grav_body = np.array([-r[6], -r[7], -r[8]], dtype=np.float64)
        obs = np.zeros(61, dtype=np.float64)
        obs[0:3] = st.omega_body
        obs[3:6] = grav_body
        obs[6:20] = joints_14 - HOME_POSE_14
        if corr is not None:
            obs[6:20] -= corr[0]
        obs[20:34] = joint_vel_14
        obs[34:48] = self.last_action_14
        obs[48:51] = twist
        obs[51:55] = cmd.head[:4]

        heading = yaw_of(st.quat)
        if cur_owned or sess.in_dim == 63:
            if not self.prev_owned or self.stand_heading is None or self.stand_catch:
                self.stand_heading = heading
            err = self.stand_heading - heading
            obs_run = np.concatenate([obs, [math.sin(err), 1.0 - math.cos(err)]])
        else:
            self.stand_heading = None
            obs_run = obs

        if sess is self.handoff_stand:
            obs_run = np.r_[obs_run, self._glide_motion(st)]

        # Each run of the temporal gait starts with 16 copies of its first observation.
        if sess.in_dim == 17 * obs.size:
            if self._ground_frames is None:
                self._ground_frames = np.empty((17, obs.size), dtype=np.float32)
            if self._history_session is sess:
                self._ground_frames[1:] = self._ground_frames[:-1]
                self._ground_frames[0] = obs
            else:
                self._ground_frames[:] = obs
            self._history_session = sess
            obs_run = self._ground_frames.reshape(-1)
        else:
            self._history_session = None
        raw = sess.run(obs_run)
        if not np.all(np.isfinite(raw)) or raw.shape[0] != 14:
            self._history_session = None
            return HOME_POSE_14.copy()
        if slot == "walk":
            raw = np.clip(raw + self._cycle(twist), -2.7, 2.7)
        else:
            self.step_phase = None
        if not cur_owned and slot == "stand":
            raw[[0, 1, 9, 10]] *= 0.55

        self.last_action_14 = raw.copy()
        targets = HOME_POSE_14 + raw
        if corr is not None:
            targets = targets + corr[0]
        self.last_target_offset_14 = targets - HOME_POSE_14
        self.has_last_target = True
        self.prev_owned = cur_owned
        targets = np.clip(targets, JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1])
        if self._ground_blend_ticks > 0 and self._ground_blend_from is not None:
            total = max(1, self._ground_blend_total)
            done_frac = float(total - self._ground_blend_ticks + 1) / float(total)
            alpha = 0.5 * (1.0 - math.cos(math.pi * clip(done_frac, 0.0, 1.0)))
            targets = self._ground_blend_from + alpha * (targets - self._ground_blend_from)
            self._ground_blend_ticks -= 1
            if self._ground_blend_ticks <= 0:
                self._ground_blend_from = None
        return np.clip(targets, JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1])

    def has_sit_to_stand(self) -> bool:
        return "sit_to_stand" in self.sessions

    def begin_sit_to_stand(self, joints_14: np.ndarray) -> bool:
        """Initialize pure-legs sit-to-stand from the robot's actual sitting joint angles (zero frame-0 slam)."""
        if "sit_to_stand" not in self.sessions:
            return False
        q14 = np.asarray(joints_14, dtype=np.float64)
        self._sit_cmd_14 = np.clip(q14 - HOME_POSE_14, -2.7, 2.7)
        self._sit_hist = None
        self._sit_steady_ticks = 0
        return True

    def step_sit_to_stand(
        self,
        st: FlightState,
        joints_14: np.ndarray,
        joint_vel_14: np.ndarray,
        *,
        ema_alpha: float = 0.50,
    ) -> tuple[np.ndarray, bool]:
        """Run 1 tick of pure-legs Sit-to-Stand RL (zero EDF, pure proprioceptive IMU + leg encoders).

        Returns `(joint_targets_14, ready_for_stand_handoff)`.
        """
        sess = self.sessions.get("sit_to_stand")
        q14 = np.asarray(joints_14, dtype=np.float64)
        dq14 = np.asarray(joint_vel_14, dtype=np.float64)
        if sess is None:
            return self.stand_spawn_joints_14.copy(), True
        if self._sit_cmd_14 is None:
            self._sit_cmd_14 = np.clip(q14 - HOME_POSE_14, -2.7, 2.7)

        r = st.rotmat
        grav_body = np.array([-r[6], -r[7], -r[8]], dtype=np.float64)
        frame = np.concatenate([
            np.asarray(st.omega_body, dtype=np.float64),
            grav_body,
            q14 - HOME_POSE_14,
            dq14,
            self._sit_cmd_14,
        ]).astype(np.float32)
        if self._sit_hist is None:
            self._sit_hist = np.tile(frame, (4, 1))
        else:
            self._sit_hist[1:] = self._sit_hist[:-1]
            self._sit_hist[0] = frame

        raw = sess.run(self._sit_hist.reshape(-1))
        if not np.all(np.isfinite(raw)) or raw.shape[0] != 14:
            return np.clip(HOME_POSE_14 + self._sit_cmd_14, JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1]), False
        raw = np.clip(raw, -2.7, 2.7)
        act = np.clip(self._sit_cmd_14 + float(ema_alpha) * (raw - self._sit_cmd_14), -2.7, 2.7)
        self._sit_cmd_14 = act
        targets = np.clip(HOME_POSE_14 + act, JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1])

        # Pure proprioceptive standing completion detector (requires NO ToF or optical flow!)
        up = float(r[8])
        omega_norm = float(np.linalg.norm(st.omega_body))
        dq_rms = float(np.sqrt(np.mean(dq14 ** 2)))
        # Legs extended into standing knee range (~20..70 deg bend, symmetric) & upright & calm
        kl, kr = abs(float(q14[3])), abs(float(q14[12]))
        near_stand_pose = (0.30 <= kl <= 1.22) and (0.30 <= kr <= 1.22) and abs(kl - kr) < 0.35
        steady = (up >= 0.95) and (omega_norm < 0.55) and (dq_rms < 0.90) and near_stand_pose
        self._sit_steady_ticks = (self._sit_steady_ticks + 1) if steady else 0
        return targets, (self._sit_steady_ticks >= 30)

    def finish_sit_to_stand_handoff(
        self,
        blend_from_q14: np.ndarray | None = None,
        last_action_offset_14: np.ndarray | None = None,
        blend_ticks: int = 20,
    ) -> None:
        """Warm-start ground stand/walk policy with smooth cosine blend (zero handoff jerk)."""
        act_off = (
            np.asarray(last_action_offset_14, dtype=np.float64).copy()
            if last_action_offset_14 is not None
            else (self._sit_cmd_14.copy() if self._sit_cmd_14 is not None else self.stand_spawn_prev_14.copy())
        )
        from_q = (
            np.asarray(blend_from_q14, dtype=np.float64).copy()
            if blend_from_q14 is not None
            else np.clip(HOME_POSE_14 + act_off, JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1])
        )
        self.reset()
        self.landed_at = -5.0
        self.last_action_14 = np.clip(act_off, -2.7, 2.7)
        self.last_target_offset_14 = np.clip(act_off, -2.7, 2.7)
        self.has_last_target = True
        self.prev_owned = True
        self._ground_blend_from = from_q
        self._ground_blend_total = max(1, int(blend_ticks))
        self._ground_blend_ticks = self._ground_blend_total

    def _step_spacewalk(
        self,
        st: FlightState,
        joints_14: np.ndarray,
        joint_vel_14: np.ndarray,
        cmd: FlightCommandInput,
        feet_contact: tuple[bool, bool] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        sess = self.sessions.get("spacewalk")
        r = st.rotmat
        up_z = float(r[8])
        if not self.enable_spacewalk or not self.spacewalk or self.phase != "ground" or sess is None:
            self.sw_active = False
            self.sw_stop_ticks = 0
            return None
        if up_z <= 0.72 or (self.sim_time - self.landed_at) < 0.35:
            if self.sw_exit_pending:
                self.sw_exit_pending = self.spacewalk = False
            self.sw_active = False
            self.sw_stop_ticks = 0
            self.sw_edf_cmd.fill(0.0)
            return None

        if self.sw_exit_pending:
            cmd = FlightCommandInput()
        cmd_vx = clip((cmd.vx_twist / 0.30) * 0.46, -0.40, 0.52)
        cmd_vy = clip((cmd.vy_twist / 0.30 + cmd.strafe) * 0.28, -0.30, 0.30)
        cmd_wz = clip(cmd.wz_twist * 1.3, -1.3, 1.3)
        yw = yaw_of(st.quat)
        cy, sy = math.cos(yw), math.sin(yw)
        vx_b = cy * float(st.vel_world[0]) + sy * float(st.vel_world[1])
        vy_b = -sy * float(st.vel_world[0]) + cy * float(st.vel_world[1])
        moving = (abs(cmd_vx) + abs(cmd_vy) + abs(cmd_wz)) > 0.05
        vxy_now = math.hypot(vx_b, vy_b)
        clr_now = max(0.0, float(st.foot_clearance))
        if moving:
            self.sw_last_command[:] = cmd_vx, cmd_vy, cmd_wz
            self.sw_stop_ticks = 0
        elif self.sw_active:
            self.sw_stop_ticks += 1
        if not moving and not self.sw_active:
            return None
        transfer = False
        if not moving:
            elapsed = self.sw_stop_ticks - 1
            if elapsed >= 35:
                transfer = True
            elif elapsed % 5 == 0:
                feet = st.foot_z or (clr_now, clr_now)
                supported = all(feet_contact) if feet_contact else max(feet) < .012
                exit_obs = np.r_[self._glide_motion(st), st.omega_body, r[6:9], np.asarray(feet)*10,
                                 float(supported), elapsed/35, joints_14-HOME_POSE_14, joint_vel_14*.1,
                                 2*self.peak_thrust/self.weight-1]
                transfer = _eval_mlp(exit_obs, self.cfg.glide_exit, False)[0] > 0
        if transfer:
            if self.sw_exit_pending:
                self.spacewalk = False
            self.sw_exit_pending = False
            self._handoff("glide_stand")
            if self.sw_active or float(self.sw_edf_cmd[0] + self.sw_edf_cmd[1]) > 1.0:
                self.sw_exit_at = self.sim_time
                self.vx_ground = 0.0
                self.yaw_ground = 0.0
            self.sw_active = False
            self.sw_stop_ticks = 0
            self.sw_edf_cmd.fill(0.0)
            self.sw_ref_yaw = None
            self.sw_clock = math.pi * 0.5
            return None
        if not self.sw_active:
            self._history_session = None
            self.step_phase = None
            self.sw_ref_yaw = yw
            self.sw_clock = math.pi * 0.5
            self.sw_stop_ticks = 0
            self.sw_prev18[:14] = joints_14 - HOME_POSE_14
            self.sw_prev18[14:] = 0.0
            self.sw_active = True
        if abs(cmd_wz) > 0.05 or not moving:
            self.sw_ref_yaw = wrap_angle((self.sw_ref_yaw if self.sw_ref_yaw is not None else yw) + cmd_wz * CTRL_DT)
        yerr = wrap_angle((self.sw_ref_yaw if self.sw_ref_yaw is not None else yw) - yw)

        unit = self.cfg.spacewalk_thrust_unit_n if self.cfg.spacewalk_thrust_unit_n > 1.0 else self.peak_thrust
        supply = getattr(sess, "in_name", "") in ("glide_supply", "glide_supply_brake") or getattr(sess, "in_dim", 68) == 69
        intent = getattr(sess,"in_name","") == "glide_intent"
        obs = np.zeros(71 if intent else 69 if supply else 68, dtype=np.float64)
        if intent:
            obs[68:71] = self.sw_last_command
        obs[0:3] = st.omega_body
        obs[3:6] = np.array([-r[6], -r[7], -r[8]], dtype=np.float64)
        obs[6:20] = joints_14 - HOME_POSE_14
        obs[20:34] = joint_vel_14
        obs[34:52] = self.sw_prev18
        obs[52:55] = [vx_b, vy_b, float(st.vel_world[2])]
        obs[55:58] = [cmd_vx, cmd_vy, cmd_wz]
        obs[58] = (float(st.pos[2]) - 0.115) * 5.0
        obs[59] = clip(clr_now * 10.0, 0.0, 3.0)
        obs[60] = math.sin(yerr)
        obs[61] = 1.0 - math.cos(yerr)
        obs[62] = clip(float(st.tilt_pos[0]) / 1.22, -1.0, 1.0)
        obs[63] = clip(float(st.tilt_pos[1]) / 1.22, -1.0, 1.0)
        obs[64] = clip(float(st.act[0]) / unit, 0.0, 1.5)
        obs[65] = clip(float(st.act[1]) / unit, 0.0, 1.5)
        obs[66] = math.sin(self.sw_clock)
        obs[67] = math.cos(self.sw_clock)
        if supply:
            obs[68] = (2.0 * self.peak_thrust) / self.weight - 1.0

        raw = sess.run(obs)
        if raw.shape[0] != 18 or not np.all(np.isfinite(raw)):
            return None
        legs = np.clip(raw[:14], -2.7, 2.7)
        th_l = clip(float(raw[14]), 0.0, 0.88 * self.peak_thrust / unit)
        th_r = clip(float(raw[15]), 0.0, 0.88 * self.peak_thrust / unit)
        max_sum = 0.976 * self.weight / unit
        if th_l + th_r > max_sum:
            sc = max_sum / (th_l + th_r)
            th_l *= sc
            th_r *= sc
        tl = clip(float(raw[16]), -0.62, 0.62)
        tr = clip(float(raw[17]), -0.62, 0.62)
        self.sw_prev18[:14] = legs
        self.sw_prev18[14:18] = [th_l, th_r, tl, tr]
        self.sw_edf_cmd[:] = [th_l * unit, th_r * unit, tl, tr]

        spd_cmd = math.hypot(cmd_vx, cmd_vy) + 0.22 * abs(cmd_wz)
        freq = clip(0.38 + 0.08 * spd_cmd, 0.40, 0.44) if spd_cmd > 0.05 else 0.0
        if spd_cmd > 0.05:
            dphi = 2.0 * math.pi * freq * CTRL_DT
            half_pi = 0.5 * math.pi
            three_half_pi = 1.5 * math.pi
            two_pi = 2.0 * math.pi
            phi_raw = self.sw_clock + dphi
            if feet_contact is None and st.foot_z is not None:
                feet_contact = tuple(z < .012 for z in st.foot_z)
            if feet_contact is not None:
                l_hit, r_hit = bool(feet_contact[0]), bool(feet_contact[1])
            else:
                touching_now = clr_now < 0.025
                in_left_half = (self.sw_clock <= half_pi + 1e-3) or (self.sw_clock >= 1.75 * math.pi)
                l_hit = touching_now and in_left_half
                r_hit = touching_now and (not in_left_half)
            if l_hit and not r_hit and (self.sw_clock <= half_pi + 1e-3 or self.sw_clock >= 1.75 * math.pi):
                self.sw_clock = half_pi + dphi
            elif r_hit and not l_hit and (0.75 * math.pi <= self.sw_clock <= three_half_pi + 1e-3):
                self.sw_clock = three_half_pi + dphi
            elif not l_hit and self.sw_clock <= half_pi + 1e-4 and phi_raw >= half_pi:
                self.sw_clock = half_pi
            elif not r_hit and self.sw_clock <= three_half_pi + 1e-4 and phi_raw >= three_half_pi:
                self.sw_clock = three_half_pi
            else:
                self.sw_clock = phi_raw % two_pi
        else:
            self.sw_clock = 0.5 * math.pi
        targets = np.clip(HOME_POSE_14 + legs, JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1])
        return targets, self.sw_edf_cmd.copy()

    def _finish_landing(
        self, st: FlightState, joints: np.ndarray, velocities: np.ndarray, cmd: FlightCommandInput
    ) -> StepOutput:
        self.phase = "ground"
        self.vbat_landed_lock |= self.vbat_forced_land
        self.fault_landed_lock |= self.fault_forced_land
        self.toss_braking = False
        self.vbat_forced_land = self.fault_forced_land = False
        self.auto_land = self.pending_auto_land = self.air_recover = False
        self.hop_save_ticks = 0
        self.hop_save_active = False
        self.spin360 = None
        self.spin_request = self.spin_queued = False
        self.spacewalk = self.sw_active = False
        self.sw_edf_cmd.fill(0.0)
        self.stand_catch = False
        self.stand_catch_ticks = 0
        self.landed_at = self.sim_time
        self._handoff("touchdown_stand", self.cfg.stand_spawn["prev"])
        self.auto_land_flare_ticks = 0
        self.auto_land_ge_trim = 0.0
        self._motion_frames.clear()
        self.boost_braking = False
        self.sprint_plan = None
        self.sw_exit_pending = False
        self.step_phase = None
        self.post_land_wait_neutral = True
        self.post_land_cooldown_until = self.sim_time + 1.0
        self.foot_ticks = self.contact_ticks = 0
        self.wb_prev_flight_18.fill(0.0)
        self.wb_prev_rec_18.fill(0.0)
        self.wb_limb_delta_14.fill(0.0)
        if str(self.cfg.raw.get("lqrMode", "")).startswith("sysid_delay_robust"):
            self.td_tilt_hold = self._last_air_tilt.copy()
        else:
            self.td_tilt_hold.fill(0.0)
        return StepOutput(
            phase="ground", submode="ground",
            edf_forces_n=np.zeros(2), tilt_rad=self.td_tilt_hold.copy(),
            joint_targets_14=self._step_ground_onnx(st, joints, velocities, cmd), edf_active=False,
        )

    def step(
        self,
        st: FlightState,
        joints_14: np.ndarray,
        joint_vel_14: np.ndarray,
        cmd: FlightCommandInput,
        vbat_v: float | None = None,
        grounded_hint: bool | None = None,
        feet_contact: tuple[bool, bool] | None = None,
        edf_armed: bool = True,
        accel_norm_mps2: float | None = None,
        elapsed_s: float = CTRL_DT,
    ) -> StepOutput:
        out = self._step_unclamped(
            st,
            joints_14,
            joint_vel_14,
            cmd,
            vbat_v=vbat_v,
            grounded_hint=grounded_hint,
            feet_contact=feet_contact,
            edf_armed=edf_armed,
            accel_norm_mps2=accel_norm_mps2,
            elapsed_s=elapsed_s,
        )
        out.joint_targets_14 = clamp_t7_v3_head_envelope_14(out.joint_targets_14)
        return out

    def _hover_nav_state(self, st: FlightState) -> FlightState:
        """State for the hover law: no delayed tilt readback, and no position chasing without optical flow."""
        vel = st.vel_world
        if st.flow_age_s >= REFERENCE_LOSS_S:
            vel = vel.copy()
            vel[:2] *= math.exp(-st.flow_age_s / HOVER_FLOW_COAST_TAU_S)
            self.x, self.y = float(st.pos[0]), float(st.pos[1])
        return replace(st, vel_world=vel, tilt_pos=self.cfg.ref[7:9].copy(), tilt_vel=np.zeros(2, dtype=np.float64))

    def _track_balance_tilt(self, st: FlightState, clr_now: float, touching: bool, *, landing: bool) -> None:
        """Learn the forward tilt that balances the aft CG from the gyro and the measured tilt servos.

        Runs without optical flow, so the aircraft stops leaning back even over a featureless bed sheet.
        """
        if not self.enable_auto_trim:
            return
        rate = float(st.omega_body[1])
        lifted = (float(st.pos[2]) - self.launch_height) if self.launch_height is not None else clr_now
        if touching or lifted < 0.035 or clr_now < 0.025 or float(st.rotmat[8]) < 0.95 or st.tilt_fault:
            self._balance_rate = rate
            if self.phase == "takeoff":  # drop what the last touchdown did to the live value
                self.balance_tilt = float(self.auto_trim.balance_tilt_rad)
            return
        tilt = 0.5 * float(st.tilt_pos[0] + st.tilt_pos[1])
        err = rate - self._balance_rate
        bw = BALANCE_OBS_BW_RAD_S
        self._balance_rate += CTRL_DT * (BALANCE_PITCH_GAIN * (tilt - self.balance_tilt) + 2.0 * bw * err)
        self.balance_tilt = clip(
            self.balance_tilt - CTRL_DT * (bw * bw / BALANCE_PITCH_GAIN) * err, *BALANCE_TILT_LIMITS_RAD
        )
        if self.phase == "air" and not landing:  # ground effect must not leak into the saved trim
            self.auto_trim.balance_tilt_rad += 0.04 * (self.balance_tilt - self.auto_trim.balance_tilt_rad)

    def _hover_land_attitude(
        self, st: FlightState, cmds: np.ndarray, flim: float, clr_now: float, touching: bool, cmd: FlightCommandInput,
    ) -> np.ndarray:
        """Keep the AutoLand collective but fly the descent with the same attitude law as the hover.

        The AutoLand LQR/actor attitude gains assume undelayed actuators. On the real servos (60-90 ms) they
        oscillate, and switching gains on the down stick gave a 12 N left/right step in flight_20240618_065055.
        """
        px, py = float(st.pos[0]), float(st.pos[1])
        hold = 0.25 * clip((clr_now - 0.03) / 0.05, 0.0, 1.0)  # release the hold point before the feet touch
        # The pilot can still steer away from obstacles, fading out just above the ground. Fault landings
        # without a pilot link arrive here with the sticks already zeroed by the caller.
        stick_w = clip((clr_now - 0.03) / 0.07, 0.0, 1.0)
        fwd, side = clip(cmd.vx_twist / 0.30, -1.0, 1.0), clip(cmd.strafe, -1.0, 1.0)
        steering = abs(fwd) + abs(side) > 0.04
        if steering or self._land_steering:
            if not self._land_steering or not steering:
                self.x, self.y = px, py
            self._land_steering = steering
        v_max = HOVER_LAND_STICK_MPS * stick_w if steering else 0.0
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        vx_ref, vy_ref = v_max * (cy * fwd - sy * side), v_max * (sy * fwd + cy * side)
        self.x += vx_ref * CTRL_DT
        self.y += vy_ref * CTRL_DT
        yaw_rate = 0.65 * stick_w * clip(cmd.wz_twist, -1.0, 1.0)
        self.yaw = wrap_angle(self.yaw + yaw_rate * CTRL_DT)
        self.x, self.y = clip(self.x, px - hold, px + hold), clip(self.y, py - hold, py + hold)
        self.vx_air_cmd = self.vy_air_cmd = 0.0
        self.z = float(st.pos[2])
        self.braking = self.was_moving = False
        base = flight_controls(
            self.cfg, st, self.x, self.y, self.z, self.yaw, self.nominal_peak_thrust, flim,
            wind_int=self.wind_int, observer=self.observer, weight=self.weight, available=2.0 * self.peak_thrust,
        )
        col = 0.5 * (float(cmds[0]) + float(cmds[1]))
        diff = 0.5 * (float(base[0]) - float(base[1]))
        out = np.array([col + diff, col - diff, base[2], base[3]], dtype=np.float64)
        saturated = max(float(st.act[0]), float(st.act[1])) >= 0.96 * self.peak_thrust
        return self._hover_stabilize(
            st, out, flim, vx_ref=vx_ref, vy_ref=vy_ref, speed=0.0, yaw_rate=yaw_rate,
            clr_now=clr_now, touching=touching, saturated=saturated, landing=True,
        )

    def _hover_stabilize(
        self, st: FlightState, cmds: np.ndarray, flim: float, *, vx_ref: float, vy_ref: float, speed: float,
        yaw_rate: float, clr_now: float, touching: bool, saturated: bool, landing: bool = False,
    ) -> np.ndarray:
        """Delay-safe hover-only attitude law. `landing` keeps the collective already in `cmds`."""
        z_now, vz, upright = float(st.pos[2]), float(st.vel_world[2]), float(st.rotmat[8])
        exr_h, eyr_h, ezr_h = _axis_angle_error(st.quat, self.yaw)
        tilt_mag_h = math.hypot(exr_h, eyr_h)
        # Smoothly blend out gentle hover retune above 15-23 deg so large upsets keep full authority.
        hover_w = clip((0.40 - tilt_mag_h) / 0.15, 0.0, 1.0)
        cy_h, sy_h = math.cos(self.yaw), math.sin(self.yaw)
        dx_raw_w = float(st.pos[0]) - self.x
        dy_raw_w = float(st.pos[1]) - self.y
        dx_b_raw = cy_h * dx_raw_w + sy_h * dy_raw_w
        vx_b = cy_h * (float(st.vel_world[0]) - vx_ref) + sy_h * (float(st.vel_world[1]) - vy_ref)
        vy_b = -sy_h * (float(st.vel_world[0]) - vx_ref) + cy_h * (float(st.vel_world[1]) - vy_ref)
        if hover_w > 0.0:
            K_diff = 0.5 * (self.cfg.gain[0] - self.cfg.gain[1])
            dx_w = dx_raw_w + float(self.wind_int[0])
            dy_w = dy_raw_w + float(self.wind_int[1])
            dy_b = -sy_h * dx_w + cy_h * dy_w
            act_diff = 0.5 * (float(st.act[0]) - float(st.act[1]))
            col_u = 0.5 * (float(cmds[0]) + float(cmds[1]))
            diff_u = 0.5 * (float(cmds[0]) - float(cmds[1]))
            # Real-hardware 50 Hz USB transport delay (~50 ms) + fast XING2 2809 motor (~25 ms):
            # Retune roll (Kp,Kd,Kact,Kxy) to (0.50,0.45,0.75,0.45) for <0.75 deg roll std & tight XY hold.
            diff_adj = (
                0.50 * float(K_diff[3]) * exr_h
                + 0.55 * float(K_diff[11]) * float(st.omega_body[0])
                + 0.25 * (float(K_diff[16]) - float(K_diff[17])) * act_diff
                + 0.55 * (float(K_diff[9]) * vy_b + float(K_diff[1]) * dy_b)
            )
            diff_u = clip(diff_u + hover_w * diff_adj, -0.5 * self.peak_thrust, 0.5 * self.peak_thrust)
            if self.tethered_max_z_m is not None and not landing:
                # Restore crisp indoor tethered altitude stiffness & damping (K_z~20, K_vz~11.3) so liftoff
                # arrests cleanly at tethered_max_z_m instead of coasting +8 cm into the tent ceiling.
                col_u -= hover_w * (7.0 * (z_now - self.z) + 3.5 * (vz - speed))
            col_u = clip(col_u, abs(diff_u), max(abs(diff_u), self.peak_thrust - abs(diff_u)))
            cmds[0] = col_u + diff_u
            cmds[1] = col_u - diff_u

        # F405-coordinated 3-band Pitch+X compensator (DC boost + mid-band lead + HF roll-off):
        # Replaces commit 1b4f711's 3-tick Smith predictor (which caused a 5.5 Hz pitch limit cycle
        # starting on the bed at tof=20mm AND crushed DC pitch stiffness to 0.33, causing +12.6 deg
        # nose-up stall). Pitch rate damping is handled solely by the zero-USB-delay F405 400 Hz
        # inner loop (-42 ddeg/(rad/s), kd_host=0). On the host:
        #   1) 52 ms 1st-order LPF (self.pt_lp) rolls off the ~2.5 Hz F405/servo resonance
        #   2) 85 ms mid-band lead (-0.50*self.pt_obs) preserves phase margin under slow servos (tau_s=85 ms)
        #   3) 0.52 s DC restoration (+0.78*self.pt_dc -> kp_dc=0.681, kx_dc=0.236) arrests aft-CoM /
        #      thrust-bias backward drift.
        # Verified damped across the full 63-corner pitch grid Gp=100..220 rad/s^2/rad x d_srv=20..60 ms
        # (with 25 ms USB delay, including 12 s runs at 100/142/180/200/220 x 60 ms) AND slow-servo 3D
        # (tau_s=85 ms, d_usb=40 ms, d_bus=20 ms: 13/14 clean cold and 13/14 warm+noisy).
        lifted_height = (z_now - self.launch_height) if self.launch_height is not None else clr_now
        airborne_xy = (lifted_height >= 0.035 or clr_now >= 0.04 or self.phase == "air") and (not touching)
        if self.phase == "takeoff" and (not self.lift_seen or lifted_height < 0.025):
            # Keep XY & slow pitch trim anchored while feet are still seated on bed/ground
            self.x, self.y = float(st.pos[0]), float(st.pos[1])
            dx_raw_w = dy_raw_w = dx_b_raw = 0.0
            self.xy_int_w.fill(0.0)
            self.pt_dc = 0.0
        if airborne_xy and upright > 0.90 and abs(vx_ref) < 1e-4 and abs(vy_ref) < 1e-4 and not saturated and not self.air_move_brake:
            self.xy_int_w[0] = clip(float(self.xy_int_w[0]) + dx_raw_w * CTRL_DT, -1.6, 1.6)
            self.xy_int_w[1] = clip(float(self.xy_int_w[1]) + dy_raw_w * CTRL_DT, -1.6, 1.6)
        elif upright <= 0.90 or saturated:
            self.xy_int_w *= 0.90
        xi_b = cy_h * float(self.xy_int_w[0]) + sy_h * float(self.xy_int_w[1])
        if self.enable_auto_trim:
            # The tilt axis sits above an aft CG, so level flight needs the thrust tilted forward by
            # `balance_tilt` AND the body nose-up by the same angle. Without the nose-up reference the attitude
            # loop only finds the tilt by letting the nose rise further, which accelerates backward.
            eyr_h += self.balance_tilt

        pt_raw = (
            -(
                0.17 * dx_b_raw
                + 0.12 * vx_b
                + 0.49 * eyr_h
                + 0.10 * xi_b
                + 0.50 * self.pt_obs
            )
            + 0.78 * self.pt_dc
        )
        alpha_lp = 1.0 - math.exp(-CTRL_DT / 0.052)
        self.pt_lp += alpha_lp * (pt_raw - self.pt_lp)
        pt_fb = clip(self.pt_lp, -0.45, 0.45)
        pt_trim = self.balance_tilt if self.enable_auto_trim else 0.0
        # Keep the delay-safe hover pitch law active across the full indoor tilt envelope
        # (never blend back into the unretuned zero-delay LQR pitch gain at 15 deg tilt!).
        pt_u = clip(pt_fb + pt_trim, -0.45, 0.45)
        # Measured real yaw plant is G_yaw=-215 rad/s^2/rad with 80-100 ms HX-08LCM bus lag:
        # Delay-robust linear PD + zero-delay servo observer (Kp=0.063, Kd=0.042, Kobs=0.30).
        yt_obs = 0.5 * (float(self.tilt_obs[0]) - float(self.tilt_obs[1]))
        wz_err_h = float(st.omega_body[2]) - yaw_rate
        yt_u = clip(0.063 * ezr_h + 0.042 * wz_err_h - 0.30 * yt_obs, -0.30, 0.30)
        cmds[2] = clip(pt_u + yt_u, -flim, flim)
        cmds[3] = clip(pt_u - yt_u, -flim, flim)
        alpha_pt = 1.0 - math.exp(-CTRL_DT / 0.085)
        alpha_dc = 1.0 - math.exp(-CTRL_DT / 0.52)
        self.pt_obs += alpha_pt * (pt_fb - self.pt_obs)
        self.pt_dc += alpha_dc * (pt_fb - self.pt_dc)
        self.pt_pipe = [pt_fb, self.pt_pipe[0], self.pt_pipe[1]]
        alpha_t = 1.0 - math.exp(-CTRL_DT / 0.055)
        self.tilt_obs += alpha_t * (cmds[2:4] - self.tilt_obs)
        return cmds

    def _step_unclamped(
        self,
        st: FlightState,
        joints_14: np.ndarray,
        joint_vel_14: np.ndarray,
        cmd: FlightCommandInput,
        vbat_v: float | None = None,
        grounded_hint: bool | None = None,
        feet_contact: tuple[bool, bool] | None = None,
        edf_armed: bool = True,
        accel_norm_mps2: float | None = None,
        elapsed_s: float = CTRL_DT,
    ) -> StepOutput:
        self.sim_time += elapsed_s
        if elapsed_s > 1.8*CTRL_DT or (not edf_armed and self.phase != "ground"):
            self._motion_frames.clear()
            self._history_session = None
            self.getup_frames = None
            self.observer.reset()
        r = st.rotmat
        upright = float(r[8])
        vz = float(st.vel_world[2])
        vxy_now = math.hypot(float(st.vel_world[0]), float(st.vel_world[1]))
        wxy_now = math.hypot(float(st.omega_body[0]), float(st.omega_body[1]))
        wz_now = abs(float(st.omega_body[2]))
        clr_now = max(0.0, float(st.foot_clearance))

        # 0. Emergency kill switch
        if cmd.emergency_kill:
            self.killed = True
            if not self.kill_reason:
                self.kill_reason = "emergency_kill"
        if self.killed:
            self.phase = "ground"
            self.auto_land = self.pending_auto_land = self.air_recover = False
            self.spin360 = None
            return StepOutput(
                phase="ground",
                submode="killed",
                edf_forces_n=np.zeros(2, dtype=np.float64),
                tilt_rad=np.zeros(2, dtype=np.float64),
                joint_targets_14=HOME_POSE_14.copy(),
                edf_active=False,
            )

        begin_getup = self.enable_getup and cmd.getup_held and not self.getup_held and upright < .65
        self.getup_held = bool(self.enable_getup and cmd.getup_held)
        if not self.enable_getup or edf_armed or not cmd.getup_held or st.foot_z is None:
            self.getup_frames = None

        # 0.5 Disarmed / pre-ACTIVE EDF interlock: never latch takeoff, flip, spacewalk, or air-recover
        # while the flight controller ESCs are not armed & active (prevents sudden throttle surge on arm!).
        if not edf_armed:
            self.phase = "ground"
            self.auto_land = self.pending_auto_land = self.air_recover = False
            self.air_recover_calm = 0
            self.auto_land_anchor = None
            self.spin360 = None
            self.spin_request = self.spin_queued = False
            self.spacewalk = False
            self.sw_exit_pending = False
            self.sw_active = False
            self.sw_edf_cmd.fill(0.0)
            self.stand_catch = False
            self.stand_catch_ticks = 0
            self.vbat_crit_ticks = 0
            self.low_margin_ticks = 0
            self.fc_handoff = False
            self.vbat_landed_lock |= self.vbat_forced_land
            self.vbat_forced_land = False
            self.fault_forced_land = False
            self.indoor_tilt_ticks = 0
            self.freefall_ticks = 0
            self.toss_triggered = False
            self.toss_braking = False
            recovering = (begin_getup or self.getup_frames is not None) and st.foot_z is not None and "recover" in self.sessions
            if recovering:
                targets_14 = self._getup_targets(st, joints_14, joint_vel_14)
            else:
                targets_14 = self._step_ground_onnx(st, joints_14, joint_vel_14, cmd)
            return StepOutput(
                phase="ground",
                submode="getup" if recovering else "ground",
                edf_forces_n=np.zeros(2, dtype=np.float64),
                tilt_rad=np.zeros(2, dtype=np.float64),
                joint_targets_14=targets_14,
                edf_active=False,
            )

        twr_now = 2.0 * self.peak_thrust / self.weight
        has_hover_margin = twr_now >= MIN_FLIGHT_TWR
        critical_vbat = vbat_v is not None and vbat_v < CRIT_VBAT_V
        powered = self.phase != "ground" or self.sw_active
        self.vbat_crit_ticks = self.vbat_crit_ticks + 1 if powered and critical_vbat else 0
        self.low_margin_ticks = self.low_margin_ticks + 1 if powered and not has_hover_margin else 0
        # Five consecutive 50 Hz updates reject isolated spikes while preserving
        # the same lift reserve used at takeoff, even with a reduced PWM cap.
        if self.vbat_crit_ticks >= 5:
            self.vbat_forced_land = True
        flow_loss_s = HOVER_FLOW_LOSS_LAND_S if self.hover_only else REFERENCE_LOSS_S
        if powered and (self.low_margin_ticks >= 5 or st.tilt_fault or st.flow_age_s >= flow_loss_s or cmd.req_fault_autoland):
            self.fault_forced_land = True
        if self.phase == "ground" and self.sw_active and st.range_age_s >= REFERENCE_LOSS_S:
            self.fault_forced_land = True
        forced_land = self.fault_forced_land or self.vbat_forced_land
        if forced_land and self.phase == "ground":
            self.observer.reset()
            return self._finish_landing(st, joints_14, joint_vel_14, cmd)

        touching_obs = st.range_age_s == 0.0 and (clr_now < 0.020 if grounded_hint is None else bool(grounded_hint))
        # Engage causal outdoor-gust ESO observer in free-air flight (off during indoor/tethered bench bias trims)
        eso_allowed = (not self.indoor_safe_mode) and (self.tethered_max_z_m is None) and (self.phase == "air")
        if self.phase != "ground" and st.accel_body is not None:
            # MJCF imu site is rotated -90 degrees around the trunk Y axis.
            ax, ay, az = st.accel_body / GRAVITY
            self._motion_frames.insert(0, np.r_[self._glide_motion(st)[:3], r[6:8], az, ay, -ax])
            del self._motion_frames[43:]
        else:
            self._motion_frames.clear()
        if self.phase != "air" or self.auto_land or self.air_recover or self.spin360 or self.berserk_latched:
            self.boost_braking = False
        self.observer.update(
            self.sim_time, r, st.vel_world, st.omega_body, st.tilt_pos, st.act, self.weight,
            eso_allowed and not touching_obs and not self.air_recover and not forced_land and upright > 0.75,
        )

        if self.phase == "ground" and cmd.up <= 0.04:
            self.post_land_wait_neutral = False
        takeoff_allowed = (
            not self.vbat_landed_lock and not self.fault_landed_lock
            and not self.post_land_wait_neutral and self.sim_time >= self.post_land_cooldown_until
            and not st.tilt_fault and not critical_vbat and has_hover_margin
            and st.range_age_s == 0.0
        )
        if self.ground_thrust_requested(cmd):
            self.last_takeoff_rejected_reason = (
                f"insufficient_twr ({twr_now:.3f} < {MIN_FLIGHT_TWR})" if not has_hover_margin else ""
            )

        # Edge-triggered user commands
        if cmd.req_toggle_spacewalk and self.enable_spacewalk:
            prev_sw = self.spacewalk
            if self.sw_exit_pending:
                self.sw_exit_pending = False
            elif self.spacewalk and self.sw_active:
                self.sw_exit_pending = True
            else:
                self.spacewalk = not self.spacewalk
            if not self.spacewalk:
                if prev_sw and (self.sw_active or float(self.sw_edf_cmd[0] + self.sw_edf_cmd[1]) > 1.0):
                    self.sw_exit_at = self.sim_time
                    self.vx_ground = 0.0
                    self.yaw_ground = 0.0
                self.sw_active = False
                self.sw_edf_cmd.fill(0.0)
        if (cmd.req_autoland or forced_land) and self.phase != "ground":
            self.berserk_latched = False
            self.spin360 = None
            self.spin_request = self.spin_queued = False
            self.auto_land_anchor = None
            if self.indoor_safe_mode:
                self.air_recover = False
                self.air_recover_calm = 0
            if self.air_recover:
                self.pending_auto_land = True
                self.auto_land = False
            else:
                self.pending_auto_land = False
                self.auto_land = True
        if (cmd.req_flip and self.enable_flips and not self.indoor_safe_mode
                and self.tethered_max_z_m is None and not forced_land and not self.toss_braking
                and has_hover_margin and not critical_vbat and not st.tilt_fault):
            self.pending_auto_land = False
            if self.spin360 is not None:
                if self.spin360.stage >= 1:
                    self.spin_queued = True
            elif self.air_recover:
                self.spin_queued = True
            else:
                self.spin_request = True

        # Process queued/new spin360 request
        if self.spin_request:
            self.spin_request = False
            if self.phase == "ground" and takeoff_allowed and clr_now < 0.12 and upright > 0.80:
                self._enter_air(st, launch=True)
                self.spin360 = FlipState(
                    stage=0, land_after=True,
                    anchor_x=float(st.pos[0]), anchor_y=float(st.pos[1]),
                    z0=float(st.pos[2]), start_yaw=yaw_of(st.quat),
                )
            elif self.phase != "ground":
                if self.cfg.air_recover_actor is not None and (
                    self.air_recover or upright < 0.90 or wxy_now > 2.4 or wz_now > 3.2 or vxy_now > 2.2
                ):
                    self.air_recover = True
                    self.air_recover_calm = 0
                    self.spin_queued = True
                    self.auto_land = self.pending_auto_land = False
                else:
                    self.auto_land = self.pending_auto_land = False
                    if float(st.pos[2]) < 0.35:
                        self.phase = "takeoff"
                        self.takeoff_z = max(float(st.pos[2]) + 0.35, 0.55)
                    self.spin360 = FlipState(
                        stage=0, land_after=False,
                        anchor_x=float(st.pos[0]), anchor_y=float(st.pos[1]),
                        z0=max(float(st.pos[2]), 0.28), start_yaw=yaw_of(st.quat),
                    )

        # --- GROUND PHASE ---
        if self.phase == "ground":
            freefall_ok = (
                takeoff_allowed
                and self.toss_to_hover
                and not self.indoor_safe_mode
                and accel_norm_mps2 is not None
                and float(accel_norm_mps2) < 0.35 * GRAVITY
                and clr_now >= self.toss_min_tof_m
                and (self.freefall_ticks > 0 or clr_now >= self.toss_required_clearance_m())
            )
            if freefall_ok:
                self.freefall_ticks += 1
            else:
                self.freefall_ticks = 0
            req_freefall_ticks = math.ceil(self.toss_delay_ms / (CTRL_DT * 1000.0))
            want_ground_takeoff = takeoff_allowed and cmd.up > cmd.down + 0.04 and clr_now < 0.18 and upright > 0.72
            if want_ground_takeoff:
                self.last_takeoff_rejected_reason = ""
                self.freefall_ticks = 0
                self.sw_active = False
                self._enter_air(st, launch=True)
            elif (freefall_ok and self.freefall_ticks >= req_freefall_ticks
                    and clr_now >= self.braking_distance(vz, 0.0, tau_s=TOSS_SPOOL_S) + 0.18):
                self.last_takeoff_rejected_reason = ""
                self.freefall_ticks = 0
                self.sw_active = False
                self._enter_air(st, launch=False)
                self.toss_triggered = True
                self.toss_braking = True
            else:
                sw = (
                    self._step_spacewalk(st, joints_14, joint_vel_14, cmd, feet_contact=feet_contact)
                    if takeoff_allowed or self.sw_active
                    else None
                )
                if sw is not None:
                    targets_14, edf4 = sw
                    if str(self.cfg.raw.get("lqrMode", "")).startswith("sysid_delay_robust"):
                        ge_trim = clip(4.0 * max(0.0, clr_now - 0.080) + 0.55 * max(0.0, vz), 0.0, 0.32)
                        edf4 = edf4.copy()
                        col_sw = 0.5 * (edf4[0] + edf4[1]) * (1.0 - ge_trim)
                        diff_sw = 0.76 * (0.5 * (edf4[0] - edf4[1])) - 0.48 * float(st.omega_body[0])
                        diff_sw = clip(diff_sw, -col_sw, col_sw)
                        edf4[0] = clip(col_sw + diff_sw, 0.0, self.peak_thrust)
                        edf4[1] = clip(col_sw - diff_sw, 0.0, self.peak_thrust)
                    return StepOutput(
                        phase="ground", submode="spacewalk",
                        edf_forces_n=edf4[:2], tilt_rad=edf4[2:4],
                        joint_targets_14=targets_14, edf_active=True,
                    )

                targets_14 = self._step_ground_onnx(st, joints_14, joint_vel_14, cmd)

                # Two-stage Pre-Fall Emergency Rescue (mirrors flight-pack.js):
                # Stage 2: severe imminent fall -> pure PPO airRecoverActor (5060 v2) micro-hop save -> PPO autoLand!
                # Stage 1: mild wobble / Spacewalk exit -> gentle sub-1g directional cushion (0.0 N in normal stand/walk).
                if self.stand_catch_cooldown > 0:
                    self.stand_catch_cooldown -= 1
                up_dot = float(st.omega_body[1]) * float(r[6]) - float(st.omega_body[0]) * float(r[7])
                up_pred = upright + up_dot * 0.16
                walking_intent = max(abs(cmd.vx_twist), abs(cmd.vy_twist), abs(cmd.wz_twist)) > .02
                near_floor = clr_now < 0.24
                recent_land = self.landed_at > 0.2 and (self.sim_time - self.landed_at) < 1.0
                recent_sw_exit = self.sw_exit_at > 0.0 and (self.sim_time - self.sw_exit_at) < 0.85
                ground_rescue_ok = (
                    self.enable_ground_hop_save
                    and not self.indoor_safe_mode
                    and takeoff_allowed
                    and self.handoff_stand is None and (self.sim_time - self.landed_at) >= 3.0
                )
                walking_mode = walking_intent or abs(self.vx_ground) > 0.05 or abs(self.yaw_ground) > 0.05
                recent_catch = recent_land or recent_sw_exit
                has_t7 = self.cfg.att_gains is not None
                severe_fall_now = (
                    ground_rescue_ok
                    and self.cfg.air_recover_actor is not None
                    and upright > 0.54
                    and (
                        upright < 0.84
                        or (upright < 0.91 and up_dot < -0.18)
                        or (up_pred < 0.82 and upright < 0.95 and up_dot < -0.28 and wxy_now > 2.0)
                        or (wxy_now > 3.1 and upright < (0.91 if walking_mode else (0.965 if recent_catch else 0.992)) and ((not walking_mode and not recent_catch) or up_dot < -0.15))
                    )
                )
                if severe_fall_now:
                    self._enter_air(st, launch=False)
                    self.air_recover = True
                    self.air_recover_calm = 0
                    self.pending_auto_land = True
                    self.hop_save_ticks = 16
                    self.hop_save_active = True
                    gx_p, gy_p = -float(r[6]), -float(r[7])
                    if has_t7:
                        diff_p = clip(5.5 * gy_p - 1.6 * float(st.omega_body[0]), -0.18 * self.peak_thrust, 0.18 * self.peak_thrust)
                        pt_p = clip(-(0.36 * gx_p + 0.11 * float(st.omega_body[1])), -0.30, 0.30)
                    else:
                        diff_p = clip(9.0 * gy_p - 2.4 * float(st.omega_body[0]), -0.22 * self.peak_thrust, 0.22 * self.peak_thrust)
                        pt_p = clip(-(0.58 * gx_p + 0.11 * float(st.omega_body[1])), -0.42, 0.42)
                    col_p = self.peak_thrust - abs(diff_p)
                    flim = min(self.cfg.tilt_limit, TILT_LIMIT_FLIGHT_RAD)
                    tl0, tr0 = (0.0, 0.0) if has_t7 else self._trim_tilt_pair()
                    return StepOutput(
                        phase="air", submode="air_recover",
                        edf_forces_n=np.array([col_p + diff_p, col_p - diff_p], dtype=np.float64),
                        tilt_rad=np.array([clip(tl0 + pt_p, -flim, flim), clip(tr0 + pt_p, -flim, flim)], dtype=np.float64),
                        joint_targets_14=self._air_pose(joints_14, st, cmd), edf_active=True,
                    )

                sw_threat = recent_sw_exit and (
                    upright < 0.96 or up_pred < 0.91 or wxy_now > 1.2
                    or clr_now > 0.018 or vz < -0.16 or vxy_now > 0.28
                )
                land_threat = recent_land and not walking_intent and clr_now < 0.09 and (vxy_now > 0.26 or upright < 0.92 or wxy_now > 1.9)
                mild_tip = not walking_intent and clr_now < 0.12 and (upright < 0.89 or wxy_now > 2.4)
                threatened = (
                    ground_rescue_ok
                    and self.stand_catch_cooldown == 0
                    and near_floor
                    and upright > 0.66
                    and (sw_threat or land_threat or mild_tip)
                )
                if threatened:
                    self.stand_catch = True
                    self.stand_catch_ticks += 1
                elif self.stand_catch:
                    self.stand_catch_ticks += 1
                    calm = upright > (0.990 if has_t7 else 0.965) and up_dot > (-0.08 if has_t7 else -0.15) and vxy_now < 0.18 and wxy_now < 0.90 and (not recent_sw_exit or (clr_now < 0.020 and abs(vz) < 0.14))
                    if calm or upright <= 0.66 or not near_floor or self.stand_catch_ticks > 38:
                        if self.stand_catch_ticks > 38:
                            self.stand_catch_cooldown = 16
                        self.stand_catch = False
                        self.stand_catch_ticks = 0

                if self.stand_catch:
                    gx, gy = -float(r[6]), -float(r[7])
                    tilt_sin = math.hypot(gx, gy)
                    sev = clip(max(
                        (tilt_sin - 0.06) / 0.22 if has_t7 else (0.965 - upright) / 0.14,
                        (0.92 - up_pred) / 0.18,
                        wxy_now / 2.5,
                        clip((clr_now - 0.012) / 0.05, 0.0, 1.0) * 0.75 if (recent_sw_exit and clr_now > 0.016) else 0.0,
                    ), 0.0, 1.0)
                    plant_fade = clip(1.0 - (self.stand_catch_ticks - 22) / 16.0, 0.25, 1.0) if self.stand_catch_ticks > 22 else 1.0
                    max_total = ((0.78 if has_t7 else 0.92) if recent_sw_exit else (0.62 if has_t7 else 0.66)) * self.weight * plant_fade
                    col = 0.5 * clip(sev * max_total, 0.0, max_total)
                    if recent_sw_exit and (clr_now > 0.016 or vz < -0.14) and self.stand_catch_ticks <= 26:
                        target_f = clip((0.52 if has_t7 else 0.68) * self.weight - 14.0 * (vz + 0.14) + 55.0 * max(0.0, clr_now - 0.016), 0.30 * self.weight, max_total)
                        col = max(col, 0.5 * target_f)
                    if has_t7:
                        diff = clip(4.8 * gy - 1.3 * float(st.omega_body[0]), -0.15 * self.peak_thrust, 0.15 * self.peak_thrust)
                        pt = clip(-(0.55 * gx + 0.14 * float(st.omega_body[1])), -0.34, 0.34)
                    else:
                        diff = clip(7.5 * gy - 1.6 * float(st.omega_body[0]), -0.22 * self.peak_thrust, 0.22 * self.peak_thrust)
                        pt = clip(-(0.55 * gx + 0.10 * float(st.omega_body[1])), -0.35, 0.35)
                    f_l = clip(col + diff, 0.0, self.peak_thrust)
                    f_r = clip(col - diff, 0.0, self.peak_thrust)
                    if f_l + f_r > max_total:
                        sc = max_total / (f_l + f_r)
                        f_l *= sc
                        f_r *= sc
                    flim = min(self.cfg.tilt_limit, TILT_LIMIT_FLIGHT_RAD)
                    tl0, tr0 = (0.0, 0.0) if has_t7 else self._trim_tilt_pair()
                    return StepOutput(
                        phase="ground", submode="stand_catch",
                        edf_forces_n=np.array([f_l, f_r], dtype=np.float64),
                        tilt_rad=np.array([clip(tl0 + pt, -flim, flim), clip(tr0 + pt, -flim, flim)], dtype=np.float64),
                        joint_targets_14=targets_14, edf_active=True,
                    )

                if (self.sim_time - self.landed_at) < 0.22 and float(np.max(np.abs(self.td_tilt_hold))) > 0.004:
                    self.td_tilt_hold *= 0.80
                    g_tilt = self.td_tilt_hold.copy()
                else:
                    self.td_tilt_hold.fill(0.0)
                    g_tilt = np.zeros(2, dtype=np.float64)
                return StepOutput(
                    phase="ground", submode="ground",
                    edf_forces_n=np.zeros(2, dtype=np.float64),
                    tilt_rad=g_tilt,
                    joint_targets_14=targets_14, edf_active=False,
                )

        # --- AIR / TAKEOFF PHASE ---
        # Indoor Safety Mode: cut EDF throttle and latch killed if grabbed/tilted sharply indoors
        # (>55 deg sustained 120 ms, or >70 deg immediately) instead of triggering full-throttle airRecover.
        if self.indoor_safe_mode:
            tilt_cos_lim = math.cos(math.radians(clip(self.indoor_tilt_cutoff_deg, 30.0, 75.0)))
            hard_cos_lim = math.cos(math.radians(min(75.0, self.indoor_tilt_cutoff_deg + 15.0)))
            if upright < hard_cos_lim:
                self.indoor_tilt_ticks = 6
            elif upright < tilt_cos_lim:
                self.indoor_tilt_ticks += 1
            else:
                self.indoor_tilt_ticks = 0
            if self.indoor_tilt_ticks >= 6:
                self.killed = True
                self.kill_reason = "indoor_tilt_cutoff"
                self.phase = "ground"
                self.auto_land = self.pending_auto_land = self.air_recover = False
                self.spin360 = None
                return StepOutput(
                    phase="ground",
                    submode="killed",
                    edf_forces_n=np.zeros(2, dtype=np.float64),
                    tilt_rad=np.zeros(2, dtype=np.float64),
                    joint_targets_14=HOME_POSE_14.copy(),
                    edf_active=False,
                )

        # Short dropouts during inversion are expected. Once a level aircraft
        # loses its height reference, leave the F405 in charge through landing.
        stationary = False
        if self.phase == "takeoff" and self.launch_height is not None:
            climb = float(st.pos[2]) - self.launch_height
            self.lift_seen |= climb > 0.015 or vz > 0.16
            stationary = abs(climb) < 0.010 and abs(vz) < 0.08 and upright > 0.97 and wxy_now < 0.4
            if (not self.lift_seen and stationary and st.range_age_s >= LAUNCH_RANGE_LOSS_S
                    and accel_norm_mps2 is not None and abs(accel_norm_mps2 - GRAVITY) < 0.5):
                self.fault_forced_land = True
                return self._finish_landing(st, joints_14, joint_vel_14, cmd)
        awaiting_lift = self.phase == "takeoff" and not self.lift_seen and stationary
        lost_range = st.range_age_s >= (LAUNCH_RANGE_LOSS_S if awaiting_lift else REFERENCE_LOSS_S)
        lost_flow = (
            not self.hover_only
            and st.flow_age_s >= REFERENCE_LOSS_S and self.phase == "air" and not self.toss_braking
        )
        if self.fc_handoff or ((lost_range or lost_flow) and upright > 0.52):
            self.fc_handoff = True
            self.fault_forced_land = True
            self.spin360 = None
            return StepOutput(
                phase=self.phase, submode="fc_handoff",
                edf_forces_n=np.zeros(2), tilt_rad=np.zeros(2),
                joint_targets_14=HOME_POSE_14.copy(), edf_active=False,
            )

        # Never retain an un-executable air_recover state in indoor_safe_mode (Audit #2)!
        if self.indoor_safe_mode and self.air_recover:
            self.air_recover = False
            self.air_recover_calm = 0
            if self.pending_auto_land:
                self.pending_auto_land = False
                self.auto_land = True

        if self.hop_save_ticks > 0:
            self.hop_save_ticks -= 1
        use_launch_clr = (
            self.hover_only and self.phase == "takeoff" and self.launch_height is not None
        )
        eff_clr = max(0.0, float(st.pos[2]) - self.launch_height) if use_launch_clr else clr_now
        touching = st.range_age_s == 0.0 and (
            eff_clr < 0.020
            if grounded_hint is None
            else (bool(grounded_hint) and eff_clr < 0.020 if use_launch_clr else bool(grounded_hint))
        )

        # Audit #3: Takeoff cancellation & blocked-liftoff timeout (never stay pegged at 95% on ground!)
        if self.phase == "takeoff":
            takeoff_elapsed = self.sim_time - self.takeoff_started_at
            down_cancel = cmd.down > cmd.up + 0.04
            ground_stuck_timeout = takeoff_elapsed >= 1.20
            released_on_ground = takeoff_elapsed >= 0.65 and cmd.up <= 0.04
            no_progress = self.launch_height is not None and not self.lift_seen and stationary and st.range_age_s == 0
            if (touching or no_progress) and (down_cancel or forced_land or ground_stuck_timeout or released_on_ground):
                return self._finish_landing(st, joints_14, joint_vel_14, cmd)
            if ground_stuck_timeout and not self.lift_seen:
                self.fault_forced_land = True
            if down_cancel or forced_land or self.fault_forced_land:
                self.phase = "air"
                self.auto_land = True
            elif float(st.pos[2]) >= self.takeoff_z - 0.025 or upright < 0.78 or wxy_now > 4.2:
                self.phase = "air"

        self.contact_ticks = self.contact_ticks + 1 if (self.phase == "air" and touching) else 0
        forced_or_autoland = self.auto_land or self.vbat_forced_land or self.fault_forced_land
        landing_ready = touching and abs(vz) < 0.22 and (
            (upright > 0.985 and vxy_now < 0.14)
            or (upright > 0.94 and self.contact_ticks >= 6)
            or (forced_or_autoland and upright > 0.65 and vxy_now < 0.20 and self.contact_ticks >= 12)
        )
        want_land_touchdown = (
            cmd.up <= cmd.down
            or self.contact_ticks >= 6
            or self.auto_land
            or self.vbat_forced_land
            or self.fault_forced_land
            or (self.spin360 is not None and self.spin360.stage == 2 and self.spin360.land_after)
        )
        allow_td_during_recover = (not self.air_recover) or forced_land or self.indoor_safe_mode or self.contact_ticks >= 6
        self.foot_ticks = (
            self.foot_ticks + 1
            if (self.phase == "air" and allow_td_during_recover and self.hop_save_ticks == 0 and landing_ready and want_land_touchdown)
            else 0
        )
        # Never extend forced descent or a loss-of-reference stop to wait for a stance.
        if self.foot_ticks >= 2:
            return self._finish_landing(st, joints_14, joint_vel_14, cmd)

        air_joints = self._air_pose(joints_14, st, cmd)

        # A release can start far above the hover target. Arrest the fall first,
        # then approach that target with the normal 0.35 m/s ceiling return rate.
        if self.toss_braking and upright > 0.78 and not self.air_recover:
            self.z = float(st.pos[2])
            excess = 0.0 if self.tethered_max_z_m is None else max(0.0, self.z - self.tethered_max_z_m)
            if vz >= -0.14 and (excess <= 0.015 or self.auto_land):
                self.toss_braking = False
            else:
                descent = -min(0.35, 2.2 * excess)
                if self.auto_land:
                    descent = 0.0
                # Use the ground catch attitude gains during collective saturation.
                wx, wy, wz = st.omega_body
                diff = clip(-7.5 * r[7] - 1.6 * wx, -0.22 * self.peak_thrust, 0.22 * self.peak_thrust)
                pitch = clip(0.55 * r[6] - 0.10 * wy, -0.35, 0.35)
                yaw = clip(0.078 * wz, -0.15, 0.15)
                tl, tr = self._trim_tilt_pair()
                # Velocity response time 0.2 s, longer than two slow EDF time constants.
                col = 0.5 * self.mass * (GRAVITY + (descent - vz) / 0.20) / upright
                col = clip(col, abs(diff), self.peak_thrust - abs(diff))
                return StepOutput(
                    phase="air", submode="toss_brake", edf_active=True,
                    edf_forces_n=np.array([col + diff, col - diff]),
                    tilt_rad=np.array([tl + pitch + yaw, tr + pitch - yaw]), joint_targets_14=air_joints,
                )

        # Manual override cancels user-requested AutoLand / Spin360 cleanly through airRecover if upset,
        # but NEVER cancels critical-low-battery (`vbat_forced_land`) or peripheral-fault (`fault_forced_land`),
        # and NEVER enters air_recover when indoor_safe_mode is ON (Audit #2 / #7)!
        manual_input = (
            cmd.up > 0.04
            or cmd.down > 0.04
            or abs(cmd.strafe) > 0.05
            or abs(cmd.vx_twist) > 0.05
            or abs(cmd.wz_twist) > 0.05
        )
        override_auto = (cmd.up > 0.04) if self.hop_save_active else manual_input
        if (
            not self.vbat_forced_land
            and not self.fault_forced_land
            and (self.auto_land or self.pending_auto_land or self.spin360 is not None or self.spin_queued)
            and override_auto
        ):
            was_flipping = self.spin360 is not None
            self.auto_land = self.pending_auto_land = False
            self.hop_save_active = False
            self.auto_land_anchor = None
            self.spin360 = None
            self.spin_queued = False
            if (
                not self.indoor_safe_mode
                and self.cfg.air_recover_actor is not None
                and (upright < 0.92 or wxy_now > 2.4 or wz_now > 3.5 or (was_flipping and upright < 0.95))
            ):
                self.air_recover = True
                self.air_recover_calm = 0
            else:
                self.air_recover = False
                self.air_recover_calm = 0
                self.x, self.y = float(st.pos[0]), float(st.pos[1])
                self.z = max(0.32, float(st.pos[2]))
                if self.tethered_max_z_m is not None:
                    self.z = min(self.z, float(self.tethered_max_z_m))
                self.yaw = yaw_of(st.quat)
                self.vx_air_cmd = clip(float(st.vel_world[0]), -2.0, 2.0)
                self.vy_air_cmd = clip(float(st.vel_world[1]), -2.0, 2.0)
                self.wind_int.fill(0.0)

        # Mid-flip external-upset safety valve
        if self.spin360 is not None:
            flip_upset = (self.spin360.stage == 0 and upright < 0.55) or (
                self.spin360.stage == 2 and clr_now < 0.48 and (upright < 0.55 or vz < -2.6)
            )
            if not self.indoor_safe_mode and self.cfg.air_recover_actor is not None and flip_upset:
                self.spin360 = None
                self.spin_queued = False
                self.air_recover = True
                self.air_recover_calm = 0

        # Priority 1: Active Spin360
        if self.spin360 is not None:
            rate = -float(st.omega_body[1])
            self.spin360.elapsed += CTRL_DT
            cmds = flip_controls(
                self.cfg, st, self.spin360, self.peak_thrust, TILT_LIMIT_RECOVER_RAD, clr_now,
                reserve=(2.0 * self.peak_thrust) / self.weight - 1.0,
                weight=self.weight, available=2.0 * self.peak_thrust, observer=self.observer,
            )
            if self.spin360.stage >= 1:
                self.phase = "air"
            if self.spin360.stage == 0:
                wz_s = float(st.omega_body[2])
                self.spin360.yaw_spun += wz_s * CTRL_DT
                if not self.spin360.yaw_done and self.spin360.yaw_spun >= 5.75 and abs(wz_s) <= 2.2:
                    self.spin360.yaw_done = True
            elif self.spin360.stage == 1:
                self.spin360.spun += rate * CTRL_DT
                fp = self.cfg.flip_params
                kick_rate = float(fp.get("kickRate", 4.6)) if fp else 4.6
                kick_spun = float(fp.get("kickSpun", 0.80)) if fp else 0.80
                exit_spun = float(fp.get("exitSpun", 5.40)) if fp else 5.40
                exit_up = float(fp.get("exitUp", 0.72)) if fp else 0.72
                exit_rate = float(fp.get("exitRate", 4.5)) if fp else 4.5
                if not self.spin360.kicked and (rate >= kick_rate or self.spin360.spun >= kick_spun):
                    self.spin360.kicked = True
                if (
                    (self.spin360.spun >= exit_spun and upright >= exit_up and rate < exit_rate)
                    or (self.spin360.spun >= 4.70 and rate <= 1.2)
                    or self.spin360.elapsed >= 4.40
                ):
                    self.spin360.stage = 2
                    self.spin360.hold_ticks = 0
            elif self.spin360.stage == 2:
                self.spin360.spun += rate * CTRL_DT
                if self.spin_queued and self.spin360.land_after:
                    self.spin360.land_after = False
                xy_err = math.hypot(float(st.pos[0]) - self.spin360.anchor_x, float(st.pos[1]) - self.spin360.anchor_y)
                centered = (xy_err <= 0.12 and vxy_now <= 0.16 and clr_now < 0.75) or (self.spin360.elapsed >= 6.5 and clr_now < 0.75)
                if self.spin360.land_after and upright > 0.993 and abs(st.omega_body[1]) < 0.65 and abs(st.omega_body[0]) < 0.65 and centered:
                    self.yaw = self.spin360.start_yaw
                    self.auto_land_anchor = None
                    self.spin360 = None
                    self.auto_land = True
                elif not self.spin360.land_after:
                    caught = (
                        upright >= 0.965 and abs(st.omega_body[1]) <= 0.90 and abs(st.omega_body[0]) <= 0.90
                        and abs(vz) <= 0.22 and vxy_now <= 0.22 and xy_err <= 0.14
                        and abs(float(st.pos[2]) - self.spin360.z0) <= 0.16 and float(st.pos[2]) >= 0.20
                    )
                    chain_ready = self.spin_queued and upright >= 0.95 and wxy_now <= 1.5 and abs(vz) <= 0.60 and vxy_now <= 0.60 and float(st.pos[2]) >= 0.35
                    self.spin360.hold_ticks = self.spin360.hold_ticks + 1 if (caught or chain_ready) else 0
                    if (chain_ready and self.spin360.hold_ticks >= 4) or self.spin360.hold_ticks >= 12 or self.spin360.elapsed >= 8.6:
                        self.x, self.y, self.z = self.spin360.anchor_x, self.spin360.anchor_y, self.spin360.z0
                        self.yaw = self.spin360.start_yaw
                        self.spin360 = None
                        if self.spin_queued:
                            self.spin_queued = False
                            self.spin_request = True
            return StepOutput(
                phase=self.phase, submode="spin360",
                edf_forces_n=cmds[:2], tilt_rad=cmds[2:4],
                joint_targets_14=air_joints, edf_active=True,
            )

        # Priority 2: Universal 360° Aerial Attitude Recovery (`airRecoverActor` 5060 v2)
        berserk_env = cmd.berserk or self.berserk_latched
        if self.cfg.air_recover_actor is not None and not self.indoor_safe_mode:
            stop_dist = self.braking_distance(vz, float(st.act[0] + st.act[1]))
            dive_emg = vz < -2.2 and clr_now < stop_dist + 0.35 and (not self.auto_land or vz < -2.6) and (cmd.down <= cmd.up + 0.04 or vz < -2.6)
            boost_env = bool(getattr(cmd, "boost", False)) or self.boost_braking
            severe_upset = (
                (upright < 0.42 or wxy_now > 7.2 or (wz_now > 7.8 and upright < 0.75) or dive_emg)
                if berserk_env
                else (
                    (upright < 0.70 or wxy_now > 5.2 or (wz_now > 7.0 and upright < 0.84) or (vxy_now > 3.8 and upright < 0.80) or dive_emg)
                    if boost_env
                    else (
                        upright < 0.78
                        or wxy_now > 4.2
                        or (wz_now > 6.5 and upright < 0.92)
                        or (vxy_now > 2.8 and upright < 0.88)
                        or dive_emg
                    )
                )
            )
            if not self.air_recover and severe_upset:
                self.air_recover = True
                self.air_recover_calm = 0
                self.phase = "air"
                if self.auto_land:
                    self.pending_auto_land = True
                    self.auto_land = False
            if self.air_recover:
                self.phase = "air"
                if self.hop_save_ticks > 9 and clr_now < 0.15 and upright > 0.50:
                    gx_p, gy_p = -float(r[6]), -float(r[7])
                    diff_p = clip(9.0 * gy_p - 2.4 * float(st.omega_body[0]), -0.22 * self.peak_thrust, 0.22 * self.peak_thrust)
                    col_p = self.peak_thrust - abs(diff_p)
                    pt_p = clip(-(0.58 * gx_p + 0.11 * float(st.omega_body[1])), -0.42, 0.42)
                    flim = min(self.cfg.tilt_limit, TILT_LIMIT_FLIGHT_RAD)
                    tl0, tr0 = self._trim_tilt_pair()
                    cmds = np.array([col_p + diff_p, col_p - diff_p, clip(tl0 + pt_p, -flim, flim), clip(tr0 + pt_p, -flim, flim)], dtype=np.float64)
                else:
                    wb_rec = wb_air_recover_controls(
                        self.cfg, st, joints_14, joint_vel_14, HOME_POSE_14,
                        self.peak_thrust, TILT_LIMIT_RECOVER_RAD, clr_now,
                        weight=self.weight, live_peak=self.peak_thrust,
                        prev_act_18=self.wb_prev_rec_18,
                    )
                    if wb_rec is not None:
                        self.wb_prev_rec_18[:] = wb_rec[0]
                        cmds = wb_rec[1]
                        self.wb_limb_delta_14[:] = wb_rec[2]
                        air_joints = self._air_pose(joints_14, st, cmd)
                    else:
                        self.wb_limb_delta_14.fill(0.0)
                        cmds = air_recover_controls(
                            self.cfg, st, self.peak_thrust, TILT_LIMIT_RECOVER_RAD, clr_now,
                            weight=self.weight, live_peak=self.peak_thrust,
                        )
                self.x, self.y = float(st.pos[0]), float(st.pos[1])
                self.z = max(0.35, float(st.pos[2]))
                self.wind_int.fill(0.0)
                want_fast = manual_input or self.pending_auto_land or self.spin_queued
                min_clr_exit = 0.06 if self.pending_auto_land else 0.14
                calm_fast = (self.hop_save_ticks == 0) and (
                    (upright > 0.94 and wxy_now < 1.7 and wz_now < 2.5 and vz > -0.95 and clr_now > min_clr_exit)
                    if want_fast
                    else (upright > 0.95 and wxy_now < 1.4 and wz_now < 2.2 and abs(vz) < 0.95 and vxy_now < 1.6 and clr_now > 0.14)
                )
                # Shifted-CoM / IMU-bias static hover equilibrium can sit at 18..26 deg (upright 0.89..0.94)
                # with near-zero angular & linear rates; allow a clean settled exit so air_recover never deadlocks!
                calm_eq = (
                    (self.hop_save_ticks == 0)
                    and upright > 0.88
                    and wxy_now < 0.85
                    and wz_now < 1.2
                    and abs(vz) < 0.70
                    and vxy_now < 0.85
                    and clr_now > min_clr_exit
                )
                calm_delay = (
                    str(self.cfg.raw.get("lqrMode", "")).startswith("sysid_delay_robust")
                    and (self.hop_save_ticks == 0)
                    and upright > 0.90
                    and wxy_now < 2.6
                    and wz_now < 3.2
                    and abs(vz) < 1.35
                    and clr_now > min_clr_exit
                )
                if calm_fast:
                    self.air_recover_calm += 3 if want_fast else 2
                elif calm_delay:
                    self.air_recover_calm += 2
                elif calm_eq:
                    self.air_recover_calm += 1
                else:
                    self.air_recover_calm = 0
                if self.air_recover_calm >= (6 if want_fast else 10):
                    self.air_recover = False
                    self.air_recover_calm = 0
                    self.braking = False
                    self.x, self.y = float(st.pos[0]), float(st.pos[1])
                    self.z = max(0.32, float(st.pos[2]))
                    self.yaw = yaw_of(st.quat)
                    self.vx_air_cmd = clip(float(st.vel_world[0]), -2.0, 2.0)
                    self.vy_air_cmd = clip(float(st.vel_world[1]), -2.0, 2.0)
                    self.wind_int.fill(0.0)
                    if self.pending_auto_land:
                        self.pending_auto_land = False
                        self.auto_land = True
                        self.auto_land_anchor = None
                    elif self.spin_queued:
                        self.spin_queued = False
                        self.spin_request = True
                return StepOutput(
                    phase="air", submode="air_recover",
                    edf_forces_n=cmds[:2], tilt_rad=cmds[2:4],
                    joint_targets_14=air_joints, edf_active=True,
                )

        # Priority 3: AutoLand PPO
        approach_height = .70 if math.hypot(cmd.vx_twist, cmd.vy_twist, cmd.wz_twist) < .05 else .44
        ctrl_final_land = self.phase == "air" and cmd.down > cmd.up + 0.04 and clr_now < approach_height and vxy_now < 2.8
        if self.auto_land or ctrl_final_land:
            self.phase = "air"
            land_yaw = self.yaw
            flim = min(self.cfg.tilt_limit, TILT_LIMIT_FLIGHT_RAD)
            clr_al = max(0.0, clr_now - 0.003)
            if not forced_land and clr_al < 0.20 and vxy_now > 0.30:
                self.auto_land_flare_ticks = min(100, self.auto_land_flare_ticks + 1)
            elif clr_al > 0.26:
                self.auto_land_flare_ticks = 0
            max_flare_al = 0.68 if self.auto_land_flare_ticks >= 55 else (0.46 if self.auto_land_flare_ticks >= 26 else 0.30)
            if (not forced_land or self.hover_only) and clr_al < 0.24:
                vz_now = float(st.vel_world[2])
                if clr_al < 0.026 and upright > 0.92 and vz_now > -0.16:
                    # Gentle final-2.6cm ground-effect cut-in: bleed lift just below 1.0g before foot contact (zero bounce, zero slam!)
                    self.auto_land_ge_trim = max(-5.4, self.auto_land_ge_trim - 0.22)
                elif vz_now > -0.10:
                    self.auto_land_ge_trim = max(-5.2, self.auto_land_ge_trim - 0.095)
                elif vz_now < -0.22:
                    self.auto_land_ge_trim = min(0.0, self.auto_land_ge_trim + 0.08)
            elif clr_al > 0.32:
                self.auto_land_ge_trim = 0.0
            self.wb_limb_delta_14 *= 0.80
            self.wb_prev_flight_18.fill(0.0)
            st_land = self._hover_nav_state(st) if self.hover_only else st
            cmds = autoland_controls(
                self.cfg, st_land, land_yaw, self.peak_thrust, flim,
                clr_al, self.weight,
                self.auto_land_anchor if self.auto_land else None,
                observer=None if forced_land else self.observer,
                nominal_peak=self.nominal_peak_thrust,
                # Hover-only descends with the gentle profile even when forced, and a forced landing never
                # climbs again to bleed off drift.
                forced=forced_land and not self.hover_only,
                max_flare_vxy=math.inf if (forced_land and self.hover_only) else max_flare_al,
                col_offset=self.auto_land_ge_trim,
            )
            if self.hover_only:
                self._track_balance_tilt(st, clr_now, touching, landing=True)
                cmds = self._hover_land_attitude(st_land, cmds, flim, clr_now, touching, cmd)
            cmds = self._apply_auto_trim(cmds, flim)
            self._last_air_tilt[:] = cmds[2:4]
            return StepOutput(
                phase="air", submode="autoland",
                edf_forces_n=cmds[:2], tilt_rad=cmds[2:4],
                joint_targets_14=air_joints, edf_active=True,
            )
        self.auto_land_flare_ticks = 0
        self.auto_land_ge_trim = 0.0
        self._last_air_tilt = np.zeros(2, dtype=np.float64)
        self.td_tilt_hold = np.zeros(2, dtype=np.float64)

        # Priority 4: Normal flight (`lqrCore` + `flightActor`, 10 km/h sprint boost, auto flare)
        speed = 0.75 * (cmd.up - cmd.down) if cmd.up >= cmd.down else 0.55 * (cmd.up - cmd.down)
        z_now = float(st.pos[2])
        at_ceiling = False
        if self.tethered_max_z_m is not None:
            z_cap = float(self.tethered_max_z_m)
            self.takeoff_z = min(self.takeoff_z, z_cap)
            headroom = z_cap - z_now
            if speed > 0.0:
                if headroom <= 0.0:
                    # Strictly zero upward feedforward at/above ceiling and gently arrest any overshoot!
                    speed = clip(2.2 * headroom, -0.35, 0.0)
                    at_ceiling = True
                else:
                    speed = min(speed, 2.2 * headroom)
                    if headroom < 0.04:
                        at_ceiling = True
            elif z_now > z_cap + 0.015:
                speed = min(speed, clip(-2.2 * (z_now - (z_cap + 0.015)), -0.35, 0.0))
                at_ceiling = True

        if speed < 0.0:
            soft_lim = min(0.55, 0.16 + 0.85 * clr_now) if clr_now < 0.55 else 0.55
            if vxy_now > 0.75 and clr_now < 0.75:
                soft_lim = min(soft_lim, 0.26)
            elif vxy_now > 0.35 and clr_now < 0.45:
                soft_lim = min(soft_lim, 0.28)
            speed = max(speed, -soft_lim)
            if clr_now < 0.24 and vxy_now > 0.18 and upright > 0.85 and self.flare_ticks < 40 and not at_ceiling:
                self.flare_ticks += 1
                speed = clip(1.6 * (0.18 - clr_now), 0.0, 0.22)
            elif clr_now >= 0.70:
                self.flare_ticks = 0
            if cmd.down > cmd.up + 0.04:
                self.wind_int[2] *= 0.85
        else:
            self.flare_ticks = 0

        moving = abs(speed) > 0.003 and not at_ceiling
        if self.phase == "takeoff":
            self.z = self.takeoff_z
            if self.tethered_max_z_m is None:
                speed = max(0.0, speed)
            else:
                self.z = min(self.z, float(self.tethered_max_z_m))
        elif moving:
            self.braking = False
            self.brake_ticks = 0
            z_lead = 0.14 if (speed < 0.0 and clr_now < 0.35) else 0.30
            z_floor_cmd = float(st.terrain_z) + 0.065
            self.z = max(z_floor_cmd, clip(self.z + speed * CTRL_DT, z_now - z_lead, z_now + 0.30))
        elif at_ceiling and self.tethered_max_z_m is not None:
            self.braking = False
            self.brake_ticks = 0
            self.z = float(self.tethered_max_z_m)
        else:
            if self.was_moving:
                self.braking = True
                self.brake_ticks = 0
            if self.braking:
                self.z = z_now
                if upright < 0.92:
                    self.x, self.y = float(st.pos[0]), float(st.pos[1])
                    self.brake_ticks = 0
                elif abs(vz) < 0.35:
                    self.brake_ticks += 1
                if (
                    (abs(vz) < 0.025 and upright > 0.97)
                    or (self.brake_ticks >= 12 and upright > 0.95 and abs(vz) < 0.28)
                    or (self.brake_ticks >= 25 and upright > 0.94)
                ):
                    self.braking = False
                    self.brake_ticks = 0
        self.was_moving = moving

        if self.tethered_max_z_m is not None:
            self.z = min(self.z, float(self.tethered_max_z_m))

        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        land_taper = clip((clr_now - 0.26) / 0.54, 0.0, 1.0) if (cmd.down > cmd.up + 0.04 and clr_now < 0.80) else 1.0
        raw_fwd = clip(cmd.vx_twist / 0.30, -1.0, 1.0)
        raw_side = clip(cmd.strafe, -1.0, 1.0)
        allow_berserk = (
            (not self.hover_only)
            and (self.tethered_max_z_m is None)
            and (not self.indoor_safe_mode)
            and (not self.vbat_forced_land)
        )
        allow_boost = (not self.hover_only) and bool(cmd.boost)
        berserk_moving = allow_berserk and cmd.berserk and (abs(raw_fwd) > 0.04 or abs(raw_side) > 0.04)
        if not berserk_moving and not self.berserk_latched:
            self.sprint_plan = None
        elif not self.sprint_plan or self.sprint_plan[0] != berserk_moving or self.sim_time >= self.sprint_plan[1]-1e-8:
            obs = np.r_[st.pos[0]/12.3, st.pos[1]/8.1, z_now, st.vel_world[:2]/6, vz, r[6:9],
                        st.omega_body/4, cy, sy, raw_fwd, raw_side, cmd.wz_twist, st.act/self.weight,
                        twr_now-1, float(berserk_moving), self.z-z_now]
            decel, transfer = 1/(1+np.exp(-_eval_mlp(obs, self.cfg.sprint_actor, False)))
            self.sprint_plan = berserk_moving, self.sim_time+.10, decel, transfer
        if berserk_moving:
            self.berserk_latched = True
            self.braking = False
        elif self.berserk_latched and not cmd.berserk and vxy_now <= max(.95, 1.6*self.sprint_plan[3]) and upright > 0.90 and wxy_now < 2.6:
            self.berserk_latched = False
            self.x, self.y = float(st.pos[0]), float(st.pos[1])
            self.z = max(0.32, self.z)
            self.vx_air_cmd = clip(float(st.vel_world[0]), -1.6, 1.6)
            self.vy_air_cmd = clip(float(st.vel_world[1]), -1.6, 1.6)
            self.wind_int.fill(0.0)
        if berserk_moving or self.berserk_latched:
            self.phase = "air"
            z_cmd = max(0.22 if cmd.down > cmd.up + 0.04 else 0.60, self.z)
            turn_mag = abs(clip(cmd.wz_twist, -1.0, 1.0))
            turn_speed_scale = 1.0 - 0.38 * turn_mag
            b_fwd = (raw_fwd * 10.5 * turn_speed_scale if cmd.berserk else raw_fwd * (2.40 if cmd.boost else 1.00)) * land_taper
            b_side = (raw_side * 6.5 if cmd.berserk else raw_side * (1.85 if cmd.boost else 0.80)) * land_taper
            vx_des_b = cy * b_fwd - sy * b_side
            vy_des_b = sy * b_fwd + cy * b_side
            limit = min(.62, math.acos(clip(1.035/max(1.08, .89*twr_now), .72, .985)))
            decel = self.sprint_plan[2]*min(3.8, GRAVITY*math.tan(limit))
            room = np.array([12.3, 8.1])-.75
            upper = np.maximum(0, room-st.pos[:2]-.42*np.maximum(0, st.vel_world[:2]))
            lower = np.maximum(0, room+st.pos[:2]-.42*np.maximum(0, -st.vel_world[:2]))
            vx_des_b, vy_des_b = np.clip([vx_des_b, vy_des_b], -np.sqrt(2*decel*lower), np.sqrt(2*decel*upper))
            yaw_rate_b = clip(cmd.wz_twist, -1.0, 1.0) * 1.75
            self.yaw = wrap_angle(self.yaw + yaw_rate_b * CTRL_DT)
            self.x, self.y = float(st.pos[0]), float(st.pos[1])
            self.wind_int.fill(0.0)
            flim = min(self.cfg.tilt_limit, TILT_LIMIT_FLIGHT_RAD)
            cmds = berserk_controls(self.cfg, st, z_cmd, self.yaw, vx_des_b, vy_des_b, speed, yaw_rate_b, self.peak_thrust, flim, self.weight)
            return StepOutput(
                phase="air", submode="berserk",
                edf_forces_n=cmds[:2], tilt_rad=cmds[2:4],
                joint_targets_14=air_joints, edf_active=True,
            )
        translating_now = (abs(raw_fwd) + abs(raw_side)) > 0.04
        if self.phase == "air" and allow_boost and translating_now:
            self.boost_braking = True
        elif translating_now or moving or abs(cmd.wz_twist) > .04 or (np.linalg.norm(st.vel_world) < .45 and upright > .94):
            self.boost_braking = False
        if self.phase == "air" and translating_now:
            self.air_move_brake = True
            self.air_move_brake_ticks = 0
        fwd_max = 2.40 if allow_boost else (0.35 if (self.hover_only and self.indoor_safe_mode) else 1.00)
        side_max = 1.85 if allow_boost else (0.35 if (self.hover_only and self.indoor_safe_mode) else 0.80)
        yaw_rate_max = 0.65 if (self.hover_only and self.indoor_safe_mode) else 1.50
        forward = raw_fwd * fwd_max * land_taper
        side = raw_side * side_max * land_taper
        vx_des = cy * forward - sy * side
        vy_des = sy * forward + cy * side
        dv_max = 6.5 * CTRL_DT
        self.vx_air_cmd += clip(vx_des - self.vx_air_cmd, -dv_max, dv_max)
        self.vy_air_cmd += clip(vy_des - self.vy_air_cmd, -dv_max, dv_max)
        prev_x, prev_y = self.x, self.y
        xy_lead = 0.72 if allow_boost else 0.55
        if cmd.down > cmd.up + 0.04 and (clr_now < 0.32 or (clr_now < 0.65 and vxy_now > 0.75)):
            self.x += 0.28 * (float(st.pos[0]) - self.x)
            self.y += 0.28 * (float(st.pos[1]) - self.y)
            self.vx_air_cmd *= 0.75
            self.vy_air_cmd *= 0.75
        if self.air_move_brake and not translating_now and self.phase == "air":
            self.air_move_brake_ticks += 1
            self.vx_air_cmd *= 0.60
            self.vy_air_cmd *= 0.60
            self.x, self.y = float(st.pos[0]), float(st.pos[1])
            self.wind_int[0] = 0.0
            self.wind_int[1] = 0.0
            if (vxy_now < 0.28 and math.hypot(self.vx_air_cmd, self.vy_air_cmd) < 0.04) or self.air_move_brake_ticks >= 24:
                self.vx_air_cmd = 0.0
                self.vy_air_cmd = 0.0
                self.air_move_brake = False
        self.x = clip(self.x + self.vx_air_cmd * CTRL_DT, float(st.pos[0]) - xy_lead, float(st.pos[0]) + xy_lead)
        self.y = clip(self.y + self.vy_air_cmd * CTRL_DT, float(st.pos[1]) - xy_lead, float(st.pos[1]) + xy_lead)
        vx_ref = 0.0 if ((cmd.down > cmd.up + 0.04 and clr_now < 0.35) or (self.air_move_brake and not translating_now)) else clip((self.x - prev_x) / CTRL_DT, -2.9, 2.9)
        vy_ref = 0.0 if ((cmd.down > cmd.up + 0.04 and clr_now < 0.35) or (self.air_move_brake and not translating_now)) else clip((self.y - prev_y) / CTRL_DT, -2.9, 2.9)
        self.yaw = wrap_angle(self.yaw + clip(cmd.wz_twist, -1.0, 1.0) * yaw_rate_max * CTRL_DT)

        saturated = max(float(st.act[0]), float(st.act[1])) >= 0.96 * self.peak_thrust
        if self.phase == "air" and upright > 0.90 and abs(vx_ref) < 1e-4 and abs(vy_ref) < 1e-4 and not moving and not saturated:
            has_eso = eso_allowed and (self.cfg.eso_wave is not None) and (not self.enable_auto_trim)
            wi_decay = (0.84 if self.observer.calm() else 0.982) if has_eso else 1.0
            wi_gain = (0.18 if self.observer.calm() else 0.38) if has_eso else 0.75
            wi_lim = 0.35 if has_eso else 0.65
            self.wind_int[0] = clip(self.wind_int[0] * wi_decay + wi_gain * (float(st.pos[0]) - self.x) * CTRL_DT, -wi_lim, wi_lim)
            self.wind_int[1] = clip(self.wind_int[1] * wi_decay + wi_gain * (float(st.pos[1]) - self.y) * CTRL_DT, -wi_lim, wi_lim)
            self.wind_int[2] = clip(self.wind_int[2] + 0.90 * (float(st.pos[2]) - self.z) * CTRL_DT, -0.45, 0.45)
        elif upright <= 0.90 or saturated:
            self.wind_int *= 0.90

        flim = min(self.cfg.tilt_limit, TILT_LIMIT_FLIGHT_RAD)
        # Online 4-axis Auto-Trim Integrator (strictly airborne, contact-frozen & anti-windup):
        # Absorbs fore-aft CG shift / tilt zero bias, L/R EDF thrust mismatch, yaw swirl & mass/sag offset.
        if (
            self.enable_auto_trim
            and self.phase in ("takeoff", "air")
            and not touching
            and clr_now >= 0.025
            and upright > 0.90
            and wxy_now < 1.8
        ):
            exr, eyr, ezr = _axis_angle_error(st.quat, self.yaw)
            tilt_sat = max(abs(float(st.tilt_pos[0])), abs(float(st.tilt_pos[1]))) >= 0.92 * flim
            quasi_hover = math.hypot(vx_ref, vy_ref) < 0.08 and vxy_now < 0.45
            if quasi_hover:
                if not saturated:
                    self.auto_trim.diff_n = clip(self.auto_trim.diff_n - 2.4 * exr * CTRL_DT, -2.4, 2.4)
                # No attitude-based pitch learning: with one tilt axis 36 mm above the CG, a fore-aft CG error
                # physically REQUIRES a steady body pitch (tan(delta) = dx / h). Driving body pitch to zero fights
                # that equilibrium and parks the robot 17-23 cm off its hold point (MuJoCo-verified). The LQR
                # position integrator (wind_int) already absorbs CG / servo-zero pitch error with 0 cm drift.
                self.auto_trim.learned_ticks += 1
            if abs(cmd.wz_twist) < 0.03 and wz_now < 1.2 and not tilt_sat:
                yaw_trim_gain = 0.04 if self.hover_only else 0.16
                self.auto_trim.yaw_rad = clip(
                    self.auto_trim.yaw_rad + yaw_trim_gain * (ezr + 0.25 * float(st.omega_body[2])) * CTRL_DT,
                    -0.08,
                    0.08,
                )
            if self.phase == "air" and not moving and abs(vz) < 0.65 and not saturated:
                dz_err = float(st.pos[2]) - self.z
                new_col = clip(
                    self.auto_trim.col_n - (1.35 * dz_err + 0.55 * vz) * CTRL_DT,
                    -3.5,
                    3.5,
                )
                if self.tethered_max_z_m is not None and z_now >= float(self.tethered_max_z_m) - 0.01:
                    new_col = min(new_col, self.auto_trim.col_n)
                self.auto_trim.col_n = new_col

        motion_hist = None
        use_motion = (
            (not self.hover_only)
            and self.cfg.motion_actor is not None
            and self.phase == "air" and not self.boost_braking
            and len(self._motion_frames) > 0
        )
        if use_motion:
            lags = (0, 1, 2, 3, 5, 8, 12, 16, 21, 27, 34, 42)
            last_i = len(self._motion_frames) - 1
            motion_hist = np.concatenate([self._motion_frames[min(lag, last_i)] for lag in lags])

        wb_air = (
            wb_flight_eval(
                self.cfg, st, joints_14, joint_vel_14, HOME_POSE_14,
                self.x, self.y, self.z, self.yaw, self.nominal_peak_thrust,
                vx=vx_ref, vy=vy_ref, speed=speed,
                weight=self.weight, available=2.0 * self.peak_thrust,
                prev_act_18=self.wb_prev_flight_18,
            )
            if (self.phase == "air" and not self.boost_braking and not self.hover_only)
            else None
        )
        if wb_air is not None:
            self.wb_prev_flight_18[:] = wb_air[0]
            wb_rotor_delta = wb_air[1]
            self.wb_limb_delta_14[:] = wb_air[2]
            air_joints = self._air_pose(joints_14, st, cmd)
        else:
            wb_rotor_delta = None
            self.wb_limb_delta_14.fill(0.0)

        # In pure hover-only hardware mode, replace 60-80 ms delayed positive tilt-readback feedback
        # (-K_pt[tL,tR] = +0.378*pt_meas, -K_yt[tL,tR] = +0.634*yt_meas) with a zero-delay internal
        # tilt observer lead compensator (mirroring SpoolObserver on roll) and avoid double-damping
        # pitch rate on top of the F405 400 Hz inner loop (-42 ddeg/(rad/s)).
        st_ctrl = self._hover_nav_state(st) if self.hover_only else st
        cmds = flight_controls(
            self.cfg, st_ctrl, self.x, self.y, self.z, self.yaw, self.nominal_peak_thrust, flim,
            vx=vx_ref, vy=vy_ref, speed=speed, yaw_rate=yaw_rate_max * cmd.wz_twist, wind_int=self.wind_int,
            observer=self.observer, weight=self.weight, available=2.0 * self.peak_thrust,
            actor_override=self.cfg.boost_actor if self.boost_braking else (self.cfg.motion_actor if use_motion else None),
            motion_history=motion_hist,
            wb_rotor_delta=wb_rotor_delta,
        )
        if self.hover_only:
            self._land_steering = False
            self._track_balance_tilt(st, clr_now, touching, landing=False)
            cmds = self._hover_stabilize(
                st_ctrl, cmds, flim, vx_ref=vx_ref, vy_ref=vy_ref, speed=speed,
                yaw_rate=yaw_rate_max * cmd.wz_twist, clr_now=clr_now, touching=touching, saturated=saturated,
            )
        cmds = self._apply_auto_trim(cmds, flim)
        # Continuous predictive tethered ceiling backstop (zero step discontinuity when descending):
        # 1) Predictive climb braking before crossing tethered_max_z_m arrests takeoff overshoot.
        # 2) Smooth collective cap above tethered_max_z_m that relaxes cleanly when already descending.
        if self.tethered_max_z_m is not None:
            z_cap = float(self.tethered_max_z_m)
            diff_c = 0.5 * (float(cmds[0]) - float(cmds[1]))
            col_c = 0.5 * (float(cmds[0]) + float(cmds[1]))
            z_pred = z_now + 0.14 * max(0.0, vz)
            if z_pred > z_cap:
                col_c -= 12.0 * (z_pred - z_cap)
            if z_now > z_cap:
                over = z_now - z_cap
                over_w = clip(over / 0.030, 0.0, 1.0)
                climb_w = clip((vz + 0.35) / 0.35, 0.0, 1.0)
                cap_w = climb_w * over_w
                cap_frac = clip(1.04 - 3.5 * over - 0.55 * max(0.0, vz), 0.55, 1.04)
                col_cap = 0.5 * self.weight * cap_frac
                eff_cap = col_cap + (1.0 - cap_w) * max(0.0, col_c - col_cap)
                col_c = min(col_c, max(abs(diff_c), eff_cap))
            col_c = clip(col_c, abs(diff_c), max(abs(diff_c), self.peak_thrust - abs(diff_c)))
            cmds[0] = clip(col_c + diff_c, 0.0, self.peak_thrust)
            cmds[1] = clip(col_c - diff_c, 0.0, self.peak_thrust)
        return StepOutput(
            phase=self.phase, submode="flight",
            edf_forces_n=cmds[:2], tilt_rad=cmds[2:4],
            joint_targets_14=air_joints, edf_active=True,
        )
