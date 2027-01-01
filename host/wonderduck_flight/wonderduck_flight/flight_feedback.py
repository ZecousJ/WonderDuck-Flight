"""Python/NumPy flight feedback for the deployed policy and measured thrust limits."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np

from .constants import GRAVITY
from .flight_observer import FlightObserver, ParsedEsoWave


TWO_PI = 2.0 * math.pi

_FLIGHT_SCALE = np.array(
    [2, 2, 3, 2, 2, 2, 3, 3, 1, 1, 2, 0.5, 0.5, 0.5, 0.2, 0.2, 0.12, 0.12, 4],
    dtype=np.float64,
)
_AUTOLAND_SCALE = np.array(
    [0.4, 0.4, 1, 1, 2, 2, 2, 0.5, 0.5, 0.5, 2, 2, 0.12, 0.12],
    dtype=np.float64,
)
_FLIP_SCALE = np.array(
    [
        1.5, 1.5, 1.2, 0.7,
        0.5, 0.5, 0.4,
        1, 1, 1, 1, 1,
        0.15, 0.08, 0.15,
        1,
        0.65, 0.65,
        1, 1,
        1, 1,
        1, 1,
    ],
    dtype=np.float64,
)
_AIR_RECOVER_SCALE = np.array(
    [1, 1, 1, 0.12, 0.12, 0.12, 0.25, 0.25, 0.25, 0.25, 0.5, 0.65, 0.65, 0.15, 0.15, 1, 1, 0.25],
    dtype=np.float64,
)
_AIR_RECOVER_PERM = np.array(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11, 14, 13, 16, 15, 17],
    dtype=np.int64,
)
_AIR_RECOVER_SIGN = np.array(
    [1, -1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    dtype=np.float64,
)

# Exact 18-DoF Whole-Body Aerial Disturbance Rejection & Recovery symmetry tables
# (bit-for-bit identical to sim/flight/wholebody_air_actor.py and flight-feedback.js!)
_WB_LEG14_PERM = [9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4]
_WB_LEG14_SIGN = [-1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
_WB_ACT18_PERM = np.array([1, 0, 3, 2] + [4 + i for i in _WB_LEG14_PERM], dtype=np.int64)
_WB_ACT18_SIGN = np.array([1.0, 1.0, 1.0, 1.0] + _WB_LEG14_SIGN, dtype=np.float64)
_WB_FLIGHT_SCALE = np.array(
    [1, 1, 1, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.8, 0.8, 0.8, 2, 2, 2.5, 1.5, 1.5, 0.2, 0.2, 1, 1, 1, 1]
    + [1.5] * 14 + [0.15] * 14 + [1.0] * 18,
    dtype=np.float64,
)
_WB_FLIGHT_PERM = np.array(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 15, 18, 17, 20, 19, 21, 22]
    + [23 + i for i in _WB_LEG14_PERM] + [37 + i for i in _WB_LEG14_PERM] + [51 + int(i) for i in _WB_ACT18_PERM],
    dtype=np.int64,
)
_WB_FLIGHT_SIGN = np.array(
    [1, -1, 1, -1, 1, -1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    + _WB_LEG14_SIGN + _WB_LEG14_SIGN + _WB_ACT18_SIGN.tolist(),
    dtype=np.float64,
)
_WB_REC_SCALE = np.array(
    _AIR_RECOVER_SCALE.tolist() + [1.0] + [1.5] * 14 + [0.15] * 14 + [1.0] * 18,
    dtype=np.float64,
)
_WB_REC_PERM = np.array(
    _AIR_RECOVER_PERM.tolist() + [18] + [19 + i for i in _WB_LEG14_PERM]
    + [33 + i for i in _WB_LEG14_PERM] + [47 + int(i) for i in _WB_ACT18_PERM],
    dtype=np.int64,
)
_WB_REC_SIGN = np.array(
    _AIR_RECOVER_SIGN.tolist() + [1.0] + _WB_LEG14_SIGN + _WB_LEG14_SIGN + _WB_ACT18_SIGN.tolist(),
    dtype=np.float64,
)
_WB_DEFAULT_FLIGHT_ROTOR_SCALE = np.array([2.2, 2.2, 0.16, 0.16], dtype=np.float64)
_WB_DEFAULT_FLIGHT_LIMB_SCALE = np.array([0.25, 0.38, 0.48, 0.45, 0.30, 0.55, 0.45, 0.35, 0.35, 0.25, 0.38, 0.48, 0.45, 0.30], dtype=np.float64)
_WB_DEFAULT_REC_LIMB_SCALE = np.array([0.32, 0.48, 0.62, 0.58, 0.35, 0.68, 0.55, 0.42, 0.42, 0.32, 0.48, 0.62, 0.58, 0.35], dtype=np.float64)


def clip(value: float, lo: float, hi: float) -> float:
    return hi if value > hi else (lo if value < lo else value)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to row-major 3x3 rotation matrix (flat 9)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
            2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
            2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy),
        ],
        dtype=np.float64,
    )


def yaw_of(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class FlightState:
    """Robot kinematic & actuator state consumed by all aerial feedback controllers."""

    pos: np.ndarray        # [x, y, z] world m
    quat: np.ndarray       # [w, x, y, z] unit quaternion (body -> world)
    vel_world: np.ndarray  # [vx, vy, vz] world m/s
    omega_body: np.ndarray # [wx, wy, wz] body rad/s
    tilt_pos: np.ndarray   # [tL, tR] rad
    tilt_vel: np.ndarray   # [dtL, dtR] rad/s
    act: np.ndarray        # [actL, actR] estimated EDF thrust N
    foot_clearance: float  # min foot clearance above floor m
    range_age_s: float = 0.0
    tilt_fault: bool = False
    flow_age_s: float = 0.0
    accel_body: np.ndarray | None = None
    foot_z: tuple[float, float] | None = None
    terrain_z: float = 0.0
    agl_z: float | None = None

    @property
    def surface_z(self) -> float:
        return float(self.pos[2]) - float(self.terrain_z) if self.agl_z is None else float(self.agl_z)

    @property
    def rotmat(self) -> np.ndarray:
        return quat_to_rotmat(self.quat)


@dataclass
class FlipState:
    stage: int = 0
    kicked: bool = False
    yaw_spun: float = 0.0
    yaw_done: bool = False
    land_after: bool = False
    anchor_x: float = 0.0
    anchor_y: float = 0.0
    z0: float = 0.35
    start_yaw: float = 0.0
    elapsed: float = 0.0
    spun: float = 0.0
    hold_ticks: int = 0


class ParsedFlightPolicy:
    """Pre-converted NumPy weights from `policy.json` for zero-overhead 50 Hz inference."""

    def __init__(self, raw: dict[str, Any]):
        self.raw = raw
        self.ref = np.asarray(raw["ref"], dtype=np.float64)
        self.trim = np.asarray(raw["trim"], dtype=np.float64)
        self.gain = np.asarray(raw["gain"], dtype=np.float64)
        self.flight_gain = (
            np.asarray(raw["flightGain"], dtype=np.float64)
            if raw.get("flightGain") is not None
            else None
        )
        self.tilt_limit = float(raw.get("tiltLimit", 1.22))
        self.residual_scale = np.asarray(
            raw.get("residualScale", [0.35, 0.35, 0.045, 0.045]), dtype=np.float64
        )
        self.actor = self._parse_mlp(raw.get("actor"), layers=2)
        self.motion_actor = self._parse_mlp(raw.get("motionActor"), layers=2)
        self.sprint_actor = self._parse_mlp(raw.get("sprintActor"), layers=2)
        self.landing_pose_actor = self._parse_mlp(raw.get("landingPoseActor"), layers=3)
        self.boost_actor = self._parse_mlp(raw.get("boostActor"), layers=2)
        self.autoland_actor = self._parse_mlp(raw.get("autolandActor"), layers=3)
        self.forced_landing_actor = self._parse_mlp(raw.get("forcedLandingActor"), layers=3)
        self.flip_actor = self._parse_mlp(raw.get("flipActor"), layers=3)
        self.air_recover_actor = self._parse_mlp(raw.get("airRecoverActor"), layers=3)
        self.whole_body_air_actor = self._parse_mlp(raw.get("wholeBodyAirActor"), layers=3)
        self.whole_body_air_meta = raw.get("wholeBodyAirActor") or {}
        self.wb_air_recover_actor = self._parse_mlp(raw.get("wbAirRecoverActor"), layers=3)
        self.wb_air_recover_meta = raw.get("wbAirRecoverActor") or {}
        self.glide_exit = self._parse_mlp(raw.get("glideExit"), layers=2)
        self.eso_wave: ParsedEsoWave | None = ParsedEsoWave(raw["esoWave"]) if raw.get("esoWave") else None
        self.spacewalk_thrust_unit_n = float(raw.get("spacewalkThrustUnitN", 20.299800872802734))
        self.flip_yaw_gain = float(raw.get("flipYawGain", 1.0))
        self.att_gains = raw.get("attGains") or {}
        self.berserk_gains = raw.get("berserkGains") or {}
        self.flip_params = raw.get("flipParams") or None
        self.glide_stand_policy = raw.get("glideStandPolicy")
        self.touchdown_stand_policy = raw.get("touchdownStandPolicy")
        self.getup_stand_policy = raw.get("getupStandPolicy")
        self.stand_spawn = raw.get("standSpawn")
        self.landing_approach = raw.get("landingApproach")
        self.walk_bias = np.asarray(raw["walk"], dtype=np.float64) if "walk" in raw else None
        self.stand_bias = np.asarray(raw["stand"], dtype=np.float64) if "stand" in raw else None
        self.landing_bias = np.asarray(raw["landing"], dtype=np.float64) if "landing" in raw else None
        self.gait_cycle = raw.get("gaitCycle")
        self.onnx_recover = bool(raw.get("onnxRecover", False))
        self.closed_loop_recover = bool(raw.get("closedLoopRecover", False))

    @staticmethod
    def _parse_mlp(net: dict[str, Any] | None, layers: int) -> list[tuple[np.ndarray, np.ndarray]] | None:
        if not net:
            return None
        out = []
        for idx in range(0, layers * 2, 2):
            w_key, b_key = f"{idx}.weight", f"{idx}.bias"
            if w_key not in net or b_key not in net:
                return None
            out.append((np.asarray(net[w_key], dtype=np.float64), np.asarray(net[b_key], dtype=np.float64)))
        return out


def _eval_mlp(x: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]], tanh_last: bool = True) -> np.ndarray:
    h = x
    for i, (w, b) in enumerate(layers):
        h = w @ h + b
        if i < len(layers) - 1 or tanh_last:
            h = np.tanh(h)
    return h


def _axis_angle_error(quat: np.ndarray, yaw: float) -> tuple[float, float, float]:
    h = math.cos(0.5 * yaw)
    s = math.sin(0.5 * yaw)
    qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    rw = h * qw + s * qz
    rx = h * qx + s * qy
    ry = h * qy - s * qx
    rz = h * qz - s * qw
    n = math.sqrt(rx * rx + ry * ry + rz * rz)
    if n > 1e-8:
        sgn = 1.0 if rw > 0.0 else (-1.0 if rw < 0.0 else 0.0)
        k = 2.0 * math.atan2(n, abs(rw)) * sgn / n
    else:
        k = 2.0
    return k * rx, k * ry, k * rz


def flight_error(
    cfg: ParsedFlightPolicy,
    st: FlightState,
    x: float,
    y: float,
    z: float,
    yaw: float,
    peak: float,
    tilt_limit: float | None = None,
    vx: float = 0.0,
    vy: float = 0.0,
    speed: float = 0.0,
    yaw_rate: float = 0.0,
) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    exr, eyr, ezr = _axis_angle_error(st.quat, yaw)
    dx = float(st.pos[0]) - x
    dy = float(st.pos[1]) - y
    ex = float(st.vel_world[0]) - vx
    ey = float(st.vel_world[1]) - vy

    return np.array(
        [
            cy * dx + sy * dy,
            -sy * dx + cy * dy,
            float(st.pos[2]) - z,
            exr, eyr, ezr,
            float(st.tilt_pos[0]) - cfg.ref[7],
            float(st.tilt_pos[1]) - cfg.ref[8],
            cy * ex + sy * ey,
            -sy * ex + cy * ey,
            float(st.vel_world[2]) - speed,
            float(st.omega_body[0]),
            float(st.omega_body[1]),
            float(st.omega_body[2]) - yaw_rate,
            float(st.tilt_vel[0]),
            float(st.tilt_vel[1]),
            float(st.act[0]) - cfg.trim[0],
            float(st.act[1]) - cfg.trim[1],
        ],
        dtype=np.float64,
    )


def lqr_core(
    cfg: ParsedFlightPolicy,
    st: FlightState,
    x: float,
    y: float,
    z: float,
    yaw: float,
    peak: float,
    tilt_limit: float | None = None,
    vx: float = 0.0,
    vy: float = 0.0,
    speed: float = 0.0,
    yaw_rate: float = 0.0,
    wind_int: np.ndarray | None = None,
    use_flight_actor: bool = False,
    residual_override: np.ndarray | None = None,
    observer: FlightObserver | None = None,
    weight: float | None = None,
    available: float | None = None,
    actor_override: list[tuple[np.ndarray, np.ndarray]] | None = None,
    motion_history: np.ndarray | None = None,
    wave_scale: float = 1.0,
    wb_rotor_delta: np.ndarray | None = None,
) -> np.ndarray:
    state = flight_error(cfg, st, x, y, z, yaw, peak, tilt_limit, vx, vy, speed, yaw_rate)
    cy, sy = math.cos(yaw), math.sin(yaw)
    exr, eyr, ezr = state[3:6]
    residual = np.zeros(4, dtype=np.float64)
    net = cfg.actor if actor_override is None else actor_override
    eff_weight = float(cfg.trim[0] + cfg.trim[1]) if weight is None else float(weight)
    eff_avail = 2.0 * peak if available is None else float(available)
    if residual_override is not None:
        residual = np.tanh(np.asarray(residual_override, dtype=np.float64))
    elif use_flight_actor and net is not None:
        obs_in = np.empty(19, dtype=np.float64)
        obs_in[:18] = state
        obs_in[18] = speed
        obs = np.clip(obs_in * _FLIGHT_SCALE, -6.0, 6.0)
        width = net[0][0].shape[1]
        if width in (24, 120, 122):
            ix, iy, iz = wind_int if wind_int is not None else (0.0, 0.0, 0.0)
            vx_world, vy_world = st.vel_world[:2]
            obs = np.r_[obs, cy * vx_world + sy * vy_world, -sy * vx_world + cy * vy_world,
                        cy * ix + sy * iy, -sy * ix + cy * iy, iz]
        if width in (120, 122):
            hist = np.zeros(96, dtype=np.float64) if motion_history is None else np.asarray(motion_history, dtype=np.float64)
            obs = np.r_[obs, hist]
        if width == 122:
            obs = np.r_[obs, eff_avail / max(1e-3, eff_weight) - 1.0, eff_avail / max(1e-3, 2.0 * peak) - 1.0]
        if obs.shape[0] == width:
            residual = _eval_mlp(obs, net, tanh_last=True)

    eff = state.copy()
    live_peak = min(peak, 0.5 * available) if available is not None else peak
    live_twr = (2.0 * live_peak) / max(1e-3, float(weight)) if weight is not None else 1.3
    if wind_int is not None:
        eff[0] += cy * float(wind_int[0]) + sy * float(wind_int[1])
        eff[1] += -sy * float(wind_int[0]) + cy * float(wind_int[1])
        eff[2] += float(wind_int[2])
    if use_flight_actor and live_twr < 1.16 and (float(st.pos[2]) < z - 0.06 or float(st.vel_world[2]) < -0.35):
        xy_cap = clip((live_twr - 1.01) / 0.15, 0.38, 1.0)
        eff[0] *= xy_cap
        eff[1] *= xy_cap
        eff[8] *= xy_cap
        eff[9] *= xy_cap

    up_z_now = 1.0 - 2.0 * (float(st.quat[1]) ** 2 + float(st.quat[2]) ** 2)
    eso = (
        observer.compute(
            cfg.eso_wave,
            yaw,
            up_z_now,
            eff_weight,
            eff_avail,
            use_flight_actor,
            float(st.omega_body[2]),
            wave_scale=wave_scale,
        )
        if observer is not None
        else None
    )
    if eso is not None:
        eff[3] -= eso["exRef"]
        eff[4] -= eso["eyRef"]
        eff[11] -= eso["wxRef"]

    gain = (
        cfg.flight_gain
        if ((use_flight_actor or residual_override is not None) and cfg.flight_gain is not None)
        else cfg.gain
    )
    if wb_rotor_delta is not None:
        u = cfg.trim - (gain @ eff) + np.asarray(wb_rotor_delta, dtype=np.float64)
    else:
        u = cfg.trim - (gain @ eff) + residual * cfg.residual_scale
    ag = cfg.att_gains
    if eso is not None:
        u[0] += eso["colFf"] + eso["diffBias"]
        u[1] += eso["colFf"] - eso["diffBias"]
        wz_err = float(st.omega_body[2]) - yaw_rate
        yaw_damp_gain = float(ag.get("yawDampGain", 0.055))
        yaw_damp = clip(yaw_damp_gain * wz_err, -0.08, 0.08) if (use_flight_actor and abs(wz_err) > 0.18) else 0.0
        u[2] += eso["tiltFf"] + yaw_damp
        u[3] += eso["tiltFf"] - yaw_damp
    lim = cfg.tilt_limit if tilt_limit is None else float(tilt_limit)

    blend_start = float(ag.get("blendStart", 0.30))
    blend_width = float(ag.get("blendWidth", 0.35))
    tilt_mag = math.hypot(exr, eyr)
    if tilt_mag > blend_start:
        alpha = clip((tilt_mag - blend_start) / blend_width, 0.0, 1.0)
        up_z = 1.0 - 2.0 * (float(st.quat[1]) ** 2 + float(st.quat[2]) ** 2)
        trim_col = 0.5 * (cfg.trim[0] + cfg.trim[1])
        diff_rec = clip(
            -(
                float(ag.get("rollKp", 14.0)) * exr
                + float(ag.get("rollKd", 3.0)) * float(st.omega_body[0])
                + float(ag.get("rollActKd", 0.0)) * (float(st.act[0]) - float(st.act[1]))
            ),
            -0.50 * peak,
            0.50 * peak,
        )
        brake = (
            (-26.0 * (float(st.vel_world[2]) - speed) - 16.0 * (float(st.pos[2]) - z))
            * min(1.0, up_z / 0.55)
            if up_z > 0.15
            else 0.0
        )
        pitch_boost = 0.52 * peak if (abs(eyr) > 0.75 and up_z < 0.45) else 0.0
        col_rec = clip(max(trim_col * max(0.35, up_z), pitch_boost) + brake, 0.22 * peak, peak)
        pitch_tilt = clip(-(float(ag.get("pitchKp", 1.55)) * eyr + float(ag.get("pitchKd", 0.32)) * float(st.omega_body[1])), -lim, lim)
        yaw_tilt = clip(float(ag.get("yawKp", 0.35)) * ezr + float(ag.get("yawKd", 0.12)) * (float(st.omega_body[2]) - yaw_rate), -0.35, 0.35)
        u_rec = np.array(
            [col_rec + diff_rec, col_rec - diff_rec, pitch_tilt + yaw_tilt, pitch_tilt - yaw_tilt],
            dtype=np.float64,
        )
        u = (1.0 - alpha) * u + alpha * u_rec

    diff = clip(0.5 * (u[0] - u[1]), -0.5 * live_peak, 0.5 * live_peak)
    collective = clip(0.5 * (u[0] + u[1]), abs(diff), live_peak - abs(diff))
    return np.array(
        [collective + diff, collective - diff, clip(u[2], -lim, lim), clip(u[3], -lim, lim)],
        dtype=np.float64,
    )


def flight_controls(
    cfg: ParsedFlightPolicy,
    st: FlightState,
    x: float,
    y: float,
    z: float,
    yaw: float,
    peak: float,
    tilt_limit: float | None = None,
    vx: float = 0.0,
    vy: float = 0.0,
    speed: float = 0.0,
    yaw_rate: float = 0.0,
    wind_int: np.ndarray | None = None,
    observer: FlightObserver | None = None,
    weight: float | None = None,
    available: float | None = None,
    actor_override: list[tuple[np.ndarray, np.ndarray]] | None = None,
    motion_history: np.ndarray | None = None,
    wave_scale: float = 1.0,
    wb_rotor_delta: np.ndarray | None = None,
) -> np.ndarray:
    return lqr_core(
        cfg, st, x, y, z, yaw, peak, tilt_limit,
        vx=vx, vy=vy, speed=speed, yaw_rate=yaw_rate, wind_int=wind_int,
        use_flight_actor=True, observer=observer, weight=weight, available=available,
        actor_override=actor_override, motion_history=motion_history, wave_scale=wave_scale,
        wb_rotor_delta=wb_rotor_delta,
    )


def berserk_controls(
    cfg: ParsedFlightPolicy,
    st: FlightState,
    z: float,
    yaw: float,
    vx: float,
    vy: float,
    speed: float,
    yaw_rate: float,
    peak: float,
    tilt_limit: float | None,
    weight: float,
) -> np.ndarray:
    """Bit-for-bit match to TWR-aware `berserkControls` in `flight-feedback.js`."""
    r = st.rotmat
    cy, sy = math.cos(yaw), math.sin(yaw)
    mass = weight / 9.81
    twr = (2.0 * peak) / max(1e-3, weight)

    eff_twr = max(1.08, twr * 0.89)
    tilt_base = min(0.62, math.acos(clip(1.035 / eff_twr, 0.72, 0.985)))
    alt_deficit = max(0.0, (z - float(st.pos[2])) - 0.08)
    sink_scale = clip(1.0 + 0.75 * min(0.0, float(st.vel_world[2]) + 0.15) - 1.4 * alt_deficit, 0.25, 1.0)
    tilt_max = tilt_base * sink_scale
    a_horiz_max = min(8.5, 9.81 * math.tan(tilt_max))

    ax_w = 2.8 * (vx - float(st.vel_world[0]))
    ay_w = 2.8 * (vy - float(st.vel_world[1]))
    a_norm = math.hypot(ax_w, ay_w)
    if a_norm > a_horiz_max and a_norm > 1e-5:
        s = a_horiz_max / a_norm
        ax_w *= s
        ay_w *= s
    a_vert_max = max(1.2, (twr * 0.97 - 1.0) * 9.81)
    az_w = clip(9.81 + 7.6 * (z - float(st.pos[2])) + 5.4 * (speed - float(st.vel_world[2])), 5.8, 9.81 + a_vert_max)

    a_fwd = cy * ax_w + sy * ay_w
    a_left = -sy * ax_w + cy * ay_w

    az_ref = max(8.0, az_w)
    pitch_des = math.atan2(a_fwd, az_ref)
    roll_des = -math.atan2(a_left, az_ref)
    tilt_mag = math.hypot(pitch_des, roll_des)
    if tilt_mag > tilt_max and tilt_mag > 1e-5:
        s = tilt_max / tilt_mag
        pitch_des *= s
        roll_des *= s

    up_z = max(0.18, float(r[8]))
    roll_cur = math.atan2(float(r[7]), up_z)
    pitch_cur = math.atan2(-float(r[6]), up_z)
    cur_yaw = yaw_of(st.quat)
    yaw_err = wrap_angle(cur_yaw - yaw)

    pt_avg = 0.5 * (float(st.tilt_pos[0]) + float(st.tilt_pos[1]))
    thrust_up_z = clip(float(r[6]) * math.sin(pt_avg) + float(r[8]) * math.cos(pt_avg), 0.68, 1.0)
    total_f = mass * az_w / thrust_up_z
    act_avg = 0.5 * (float(st.act[0]) + float(st.act[1]))
    col_target = 0.5 * total_f - 0.24 * (act_avg - 0.5 * total_f)
    lim = min(cfg.tilt_limit if tilt_limit is None else float(tilt_limit), 1.22)

    bg = cfg.berserk_gains
    diff_lim = min(0.22 * peak, max(0.12 * peak, 0.55 * (peak - min(peak, 0.82 * peak))))
    diff = clip(
        -(
            float(bg.get("rollKp", 18.0)) * (roll_cur - roll_des)
            + float(bg.get("rollKd", 3.4)) * float(st.omega_body[0])
            + float(bg.get("rollActKd", 0.65)) * (float(st.act[0]) - float(st.act[1]))
        ),
        -diff_lim,
        diff_lim,
    )
    col = clip(max(0.22 * peak, col_target), abs(diff), peak - abs(diff))

    pitch_trim = 0.5 * (cfg.trim[2] + cfg.trim[3])
    yaw_trim = 0.5 * (cfg.trim[2] - cfg.trim[3])
    pitch_err = clip(pitch_cur - pitch_des, -0.65, 0.65)
    pt_vel = 0.5 * (float(st.tilt_vel[0]) + float(st.tilt_vel[1]))
    pt_damp = float(bg.get("tiltVelKd", 0.0)) * pt_vel
    pt = clip(pitch_trim - (float(bg.get("pitchKp", 0.64)) * pitch_err + float(bg.get("pitchKd", 0.14)) * float(st.omega_body[1]) + pt_damp), -0.42, 0.42)
    yt = clip(yaw_trim + float(bg.get("yawKp", 0.14)) * yaw_err + float(bg.get("yawKd", 0.055)) * (float(st.omega_body[2]) - yaw_rate), -0.20, 0.20)
    return np.array([col + diff, col - diff, clip(pt + yt, -lim, lim), clip(pt - yt, -lim, lim)], dtype=np.float64)


def autoland_controls(
    cfg: ParsedFlightPolicy,
    st: FlightState,
    yaw: float,
    peak: float,
    tilt_limit: float | None,
    foot_clearance: float,
    weight: float,
    anchor: tuple[float, float] | None = None,
    observer: FlightObserver | None = None,
    nominal_peak: float | None = None,
    forced: bool = False,
    max_flare_vxy: float = 0.30,
    col_offset: float = 0.0,
) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    exr, eyr, ezr = _axis_angle_error(st.quat, yaw)
    vxb = cy * float(st.vel_world[0]) + sy * float(st.vel_world[1])
    vyb = -sy * float(st.vel_world[0]) + cy * float(st.vel_world[1])
    clr = max(0.0, float(foot_clearance))
    vz = float(st.vel_world[2])
    vxy = math.hypot(vxb, vyb)

    raw = np.array(
        [
            clr, vz, vxb, vyb, exr, eyr, ezr,
            float(st.omega_body[0]), float(st.omega_body[1]), float(st.omega_body[2]),
            float(st.tilt_pos[0]) - cfg.ref[7], float(st.tilt_pos[1]) - cfg.ref[8],
            float(st.act[0]) - cfg.trim[0], float(st.act[1]) - cfg.trim[1],
        ],
        dtype=np.float64,
    )
    net = (cfg.forced_landing_actor or cfg.autoland_actor) if (forced and 2.0 * peak <= weight) else cfg.autoland_actor
    if net is not None:
        obs = np.clip(raw * _AUTOLAND_SCALE, -6.0, 6.0)
        width = net[0][0].shape[1]
        if width == 16:
            nom_pk = peak if nominal_peak is None else float(nominal_peak)
            obs = np.r_[obs, (2.0 * peak) / max(1e-3, weight) - 1.0, (2.0 * peak) / max(1e-3, 2.0 * nom_pk) - 1.0]
        if obs.shape[0] == width:
            act = _eval_mlp(obs, net, tanh_last=True)
        else:
            act = np.zeros(4, dtype=np.float64)
    else:
        act = np.zeros(4, dtype=np.float64)

    lim = cfg.tilt_limit if tilt_limit is None else float(tilt_limit)
    a_max = max(0.0, (2.0 * peak - weight) / (weight / GRAVITY))
    a_brake = 0.30 * a_max
    clr_brake = max(0.0, clr - 0.18 - max(0.0, -vz) * 0.13 - min(0.28, 0.22 * vxy))
    is_delay_robust = str(cfg.raw.get("lqrMode", "")).startswith("sysid_delay_robust")
    if a_max == 0.0:
        v_des = 0.0
    elif clr <= 0.26:
        if vxy > max_flare_vxy and clr < 0.20:
            v_des = clip(1.5 * (0.20 - clr), 0.0, 0.24)
        else:
            v_scale = clip(1.0 - 1.2 * vxy, 0.45, 1.0)
            v_des = -(0.12 + 0.48 * clr) * v_scale
    elif is_delay_robust and not forced:
        # Smooth, delay-safe controlled descent (avoids free-fall dive & ground-effect bounce!)
        v_des = -min(0.65, 0.24 + 0.55 * (clr - 0.26))
    else:
        v_des = -min(3.4, math.sqrt(2.0 * a_brake * clr_brake) + 0.14)

    x_ref, y_ref = float(st.pos[0]), float(st.pos[1])
    if anchor is not None and clr > 0.05:
        w = clip((clr - 0.05) / 0.14, 0.0, 1.0)
        x_ref += w * clip(1.35 * (anchor[0] - x_ref), -0.30, 0.30)
        y_ref += w * clip(1.35 * (anchor[1] - y_ref), -0.30, 0.30)
    z_ref = max(0.05, float(st.pos[2]) + clip(v_des * 0.24, -0.35, 0.25))
    wave_scale = clip((clr - 0.06) / 0.10, 0.0, 1.0)

    u = lqr_core(
        cfg, st, x_ref, y_ref, z_ref, yaw, peak, lim,
        speed=v_des, use_flight_actor=False,
        observer=None if forced else observer, weight=weight, available=2.0 * peak,
        wave_scale=wave_scale,
    )
    col_p = 0.5 * (u[0] + u[1])
    diff_p = 0.5 * (u[0] - u[1])
    pt_p = 0.5 * (u[2] + u[3])
    yt_p = 0.5 * (u[2] - u[3])
    up_z = 1.0 - 2.0 * (float(st.quat[1]) ** 2 + float(st.quat[2]) ** 2)
    if (not is_delay_robust) and vz > v_des + 0.24 and clr > 0.70 and vxy < 0.55 and up_z > 0.85:
        col_p = 0.14 * peak
    if is_delay_robust and not forced:
        # Preserve 40-60 ms phase margin on roll during descent, keep full pitch flare authority, & pierce <15cm GE!
        res_col_scale = (0.16 if clr < 0.26 else 0.24) * peak
        diff = clip(diff_p + act[1] * 0.05 * peak, -0.45 * peak, 0.45 * peak)
        collective = clip(col_p + float(col_offset) + act[0] * res_col_scale, max(0.16 * peak, abs(diff)), peak - abs(diff))
        pitch_tilt = clip(pt_p + act[2] * 0.26, -lim, lim)
        yaw_tilt = clip(yt_p + act[3] * 0.10, -0.35, 0.35)
    else:
        res_col_scale = (0.18 if clr < 0.26 else 0.45) * peak
        diff = clip(diff_p + act[1] * 0.24 * peak, -0.48 * peak, 0.48 * peak)
        collective = clip(col_p + float(col_offset) + act[0] * res_col_scale, max(0.10 * peak, abs(diff)), peak - abs(diff))
        if a_max < 2.0 and vz < min(0.0, v_des) and vz * vz >= 2.0 * a_max * clr:
            collective = peak - abs(diff)
        collective = clip(collective, abs(diff), peak - abs(diff))
        pitch_tilt = clip(pt_p + act[2] * 0.30, -lim, lim)
        yaw_tilt = clip(yt_p + act[3] * 0.16, -0.35, 0.35)
    return np.array(
        [
            collective + diff,
            collective - diff,
            clip(pitch_tilt + yaw_tilt, -lim, lim),
            clip(pitch_tilt - yaw_tilt, -lim, lim),
        ],
        dtype=np.float64,
    )


def flip_controls(
    cfg: ParsedFlightPolicy,
    st: FlightState,
    flip: FlipState,
    peak: float,
    flip_lim: float,
    foot_clearance: float,
    reserve: float | None = None,
    weight: float | None = None,
    available: float | None = None,
    observer: FlightObserver | None = None,
) -> np.ndarray:
    yaw = flip.start_yaw
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx = float(st.pos[0]) - flip.anchor_x
    dy = float(st.pos[1]) - flip.anchor_y
    dx_b = cy * dx + sy * dy
    dy_b = -sy * dx + cy * dy
    dz = float(st.pos[2]) - flip.z0
    clr = max(0.0, float(foot_clearance))
    vx_b = cy * float(st.vel_world[0]) + sy * float(st.vel_world[1])
    vy_b = -sy * float(st.vel_world[0]) + cy * float(st.vel_world[1])
    vz = float(st.vel_world[2])
    r = st.rotmat
    bx_x = cy * r[0] + sy * r[3]
    bx_y = -sy * r[0] + cy * r[3]
    bx_z = r[6]
    bz_y = -sy * r[2] + cy * r[5]
    bz_z = r[8]
    trim = 0.5 * (cfg.trim[0] + cfg.trim[1])
    eff_weight = float(cfg.trim[0] + cfg.trim[1]) if weight is None else float(weight)
    eff_avail = 2.0 * peak if available is None else float(available)
    live_peak = min(peak, 0.5 * eff_avail)
    eff_reserve = (eff_avail / max(1e-3, eff_weight) - 1.0) if reserve is None else float(reserve)

    def eval_net(stage_val: int) -> np.ndarray:
        raw = np.array(
            [
                dx_b, dy_b, dz, clr,
                vx_b, vy_b, vz,
                bx_x, bx_y, bx_z, bz_y, bz_z,
                float(st.omega_body[0]), float(st.omega_body[1]), float(st.omega_body[2]),
                flip.spun / TWO_PI,
                float(st.tilt_pos[0]), float(st.tilt_pos[1]),
                (float(st.act[0]) - trim) / peak, (float(st.act[1]) - trim) / peak,
                1.0 if flip.land_after else 0.0,
                0.5 * stage_val,
                flip.yaw_spun / TWO_PI,
                1.0 if flip.yaw_done else 0.0,
            ],
            dtype=np.float64,
        )
        net = cfg.flip_actor
        if net is None:
            return np.zeros(5, dtype=np.float64)
        width = net[0][0].shape[1]
        if width not in (24, 25, 28):
            return np.zeros(5, dtype=np.float64)
        obs = np.clip(raw * _FLIP_SCALE, -6.0, 6.0)
        if width >= 25:
            obs = np.r_[obs, eff_reserve]
        if width == 28:
            obs = np.r_[obs, flip.elapsed / 10.0, float(flip.kicked), flip.hold_ticks / 12.0]
        out = _eval_mlp(obs, net, tanh_last=True)
        if out.shape[0] >= 5:
            return out
        return np.append(out, 0.0)

    fp = cfg.flip_params
    a = eval_net(flip.stage)
    if flip.stage == 0:
        low_twr = (
            clip((0.28 - eff_reserve) / 0.14, 0.0, 1.0)
            if flip.land_after
            else clip((0.24 - eff_reserve) / 0.12, 0.0, 1.0)
        )
        dz_base = (float(fp.get("dzGround", 1.98)) if fp else 1.98) if flip.land_after else (float(fp.get("dzAir", 1.85)) if fp else 1.85)
        dz_base += ((float(fp.get("dzGroundLowTwr", 0.14)) if fp else 0.14) if flip.land_after else (float(fp.get("dzAirLowTwr", 0.55)) if fp else 0.55)) * low_twr
        vz_base = (float(fp.get("vzGround", 3.88)) if fp else 3.88) if flip.land_after else (float(fp.get("vzAir", 3.80)) if fp else 3.80)
        vz_base -= ((float(fp.get("vzGroundLowTwr", 0.82)) if fp else 0.82) if flip.land_after else (float(fp.get("vzAirLowTwr", 0.70)) if fp else 0.70)) * low_twr
        dz_min = (float(fp.get("dzGroundMin", 1.66)) if fp else 1.66) if flip.land_after else (float(fp.get("dzAirMin", 1.50)) if fp else 1.50)
        dz_min += ((float(fp.get("dzGroundMinLowTwr", 0.10)) if fp else 0.10) if flip.land_after else (float(fp.get("dzAirMinLowTwr", 0.50)) if fp else 0.50)) * low_twr
        vz_min = (float(fp.get("vzGroundMin", 3.58)) if fp else 3.58) if flip.land_after else (float(fp.get("vzAirMin", 3.55)) if fp else 3.55)
        vz_min -= ((float(fp.get("vzGroundMinLowTwr", 0.78)) if fp else 0.78) if flip.land_after else (float(fp.get("vzAirMinLowTwr", 0.65)) if fp else 0.65)) * low_twr
        clr_min = (float(fp.get("clrGroundMin", 1.90)) if fp else 1.90) if flip.land_after else (float(fp.get("clrAirMin", 1.80)) if fp else 1.80)
        clr_min += ((float(fp.get("clrGroundMinLowTwr", 0.18)) if fp else 0.18) if flip.land_after else (float(fp.get("clrAirMinLowTwr", 0.65)) if fp else 0.65)) * low_twr
        dz_req = max(dz_min, dz_base - 0.30 * float(a[4]))
        vz_req = max(vz_min, vz_base - 0.25 * float(a[4]))
        act_ready = 0.5 * (float(st.act[0]) + float(st.act[1])) >= min(0.85 * peak, 1.18 * trim)
        duct_sym = abs(float(st.tilt_pos[0]) - float(st.tilt_pos[1])) <= 0.08
        level_ready = float(r[8]) >= (float(fp.get("entryUpMin", 0.0)) if fp else 0.0)
        yaw_settled = (
            flip.yaw_done
            and abs(float(st.omega_body[2])) <= (float(fp.get("entryWzMax", 1.20)) if fp else 1.20)
            and abs(float(st.omega_body[0])) <= (float(fp.get("entryWxMax", 0.65)) if fp else 0.65)
            and duct_sym
            and level_ready
        )
        alt_valve = (
            flip.yaw_spun >= 5.75
            and clr >= (float(fp.get("altClrMin", 2.45)) if fp else 2.45) + 0.35 * low_twr
            and vz >= (float(fp.get("altVzMin", 3.65)) if fp else 3.65) - 0.65 * low_twr
            and abs(float(st.omega_body[2])) <= 1.40
            and duct_sym
            and act_ready
            and level_ready
        )
        if (
            (yaw_settled and act_ready and clr >= clr_min and dz >= dz_req and vz >= vz_req)
            or alt_valve
            or (flip.elapsed >= (float(fp.get("timeoutSoft", 3.70)) if fp else 3.70) and clr >= (float(fp.get("timeoutClrMin", 2.00)) if fp else 2.00) and vz >= (float(fp.get("timeoutVzMin", 3.45)) if fp else 3.45) - 0.55 * low_twr)
            or flip.elapsed >= 4.50
        ):
            flip.stage = 1
            flip.kicked = False
            flip.spun = 0.0
            a = eval_net(1)

    flim = min(cfg.tilt_limit, flip_lim)
    wx, wy, wz = float(st.omega_body[0]), float(st.omega_body[1]), float(st.omega_body[2])

    if flip.stage == 0:
        roll_err = math.atan2(r[7], max(0.05, r[8]))
        pitch_err = math.atan2(-r[6], max(0.05, r[8]))
        yaw_err = math.atan2(bx_y, bx_x)
        spin_gate = clip((clr - 0.03) / 0.05, 0.0, 1.0) if flip.land_after else 1.0
        yaw_rem = TWO_PI - flip.yaw_spun
        yaw_gain = cfg.flip_yaw_gain
        if not flip.yaw_done and yaw_rem > 0.45:
            wz_des = spin_gate * min(float(fp.get("s0YawSpeedMax", 8.8)) if fp else 8.8, math.sqrt(2.0 * (float(fp.get("s0YawAccel", 14.0)) if fp else 14.0) * max(0.0, yaw_rem)))
            yt = clip(0.060 * yaw_gain * (wz - wz_des) + float(a[3]) * 0.06, -0.38, 0.38)
        elif not flip.yaw_done:
            yt = clip((0.24 * yaw_err + 0.065 * wz) * yaw_gain + float(a[3]) * 0.04, -0.26, 0.26)
        else:
            yt = clip((0.28 * yaw_err + 0.075 * wz) * yaw_gain + float(a[3]) * 0.04, -0.20, 0.20)
        col_ref = 0.5 * eff_weight if (fp and fp.get("weightAwareS0")) else trim
        col_base = min(peak, (float(fp.get("s0ColScale", 1.32)) if fp else 1.32) * col_ref)
        col = clip(col_base + float(a[0]) * 0.22 * peak, min(0.78 * peak, 0.95 * col_ref), peak)
        ex_w = flip.anchor_x - float(st.pos[0])
        ey_w = flip.anchor_y - float(st.pos[1])
        ex_cur = r[0] * ex_w + r[3] * ey_w
        ey_cur = r[1] * ex_w + r[4] * ey_w
        vbx_cur = r[0] * float(st.vel_world[0]) + r[3] * float(st.vel_world[1])
        vby_cur = r[1] * float(st.vel_world[0]) + r[4] * float(st.vel_world[1])
        roll_des = clip(-0.14 * ey_cur + 0.16 * vby_cur, -0.16, 0.16)
        eso_s0 = observer.compute(None, yaw, float(r[8]), eff_weight, eff_avail, False, wz) if observer is not None else None
        diff = clip(
            -(
                (float(fp.get("s0RollKp", 12.0)) if fp else 12.0) * (roll_err - roll_des)
                + (float(fp.get("s0RollKd", 2.6)) if fp else 2.6) * wx
                + (float(fp.get("s0RollActKd", 0.0)) if fp else 0.0) * (float(st.act[0]) - float(st.act[1]))
            ) + (eso_s0["diffBias"] if eso_s0 else 0.0) + float(a[1]) * 0.10 * peak,
            -0.26 * peak,
            0.26 * peak,
        )
        col = clip(col, abs(diff), peak - abs(diff))
        pre_vx = (float(fp.get("s0PreVx", 1.45)) if fp else 1.45) * clip((vz - (float(fp.get("s0PreVxVz", 2.2)) if fp else 2.2)) / 1.3, 0.0, 1.0)
        pitch_des = (
            clip(0.12 * ex_cur - 0.16 * (vbx_cur - pre_vx) + float(a[2]) * 0.18, -0.18, 0.24)
            if flip.yaw_done
            else clip(0.12 * ex_cur - 0.14 * vbx_cur + float(a[2]) * 0.06, -0.14, 0.14)
        )
        pt = clip(-((float(fp.get("s0PitchKp", 1.15)) if fp else 1.15) * (pitch_err - pitch_des) + (float(fp.get("s0PitchKd", 0.24)) if fp else 0.24) * wy), -0.40, 0.40)
        return np.array([col + diff, col - diff, clip(pt + yt, -flim, flim), clip(pt - yt, -flim, flim)])

    if flip.stage == 1:
        rate = -wy
        low_twr1 = 0.0 if flip.land_after else clip((0.24 - eff_reserve) / 0.12, 0.0, 1.0)
        if fp:
            brake_at = TWO_PI - clip(
                float(fp.get("s1BrakeGain", 0.24)) * max(0.0, rate) + (0.0 if flip.land_after else float(fp.get("s1LowTwrBrake", 0.20)) * low_twr1),
                float(fp.get("s1BrakeMin", 1.65)),
                float(fp.get("s1BrakeMax", 2.95)),
            )
        else:
            brake_at = (
                TWO_PI - clip(0.15 * max(0.0, rate), 1.25, 2.15)
                if flip.land_after
                else TWO_PI - clip(0.165 * max(0.0, rate) + 0.26 * low_twr1, 1.35, 2.45)
            )
        if not flip.kicked:
            col_p, pt_p = peak, -min(flip_lim, float(fp.get("s1KickTilt", flip_lim)) if fp else flip_lim)
        elif flip.spun < brake_at or (flip.spun < (float(fp.get("s1CoastSpun", 5.15)) if fp else 5.15) and rate < 2.5):
            col_p, pt_p = 0.0, (float(fp.get("s1CoastTilt", 0.90)) if fp else 0.90)
        elif fp and fp.get("smoothBrakeThrust"):
            up_gate = clip((bz_z - float(fp.get("s1ThrustBzMin", 0.15))) / float(fp.get("s1ThrustBzSpan", 0.55)), float(fp.get("s1BrakeColMin", 0.32)), 1.0)
            col_p = up_gate * peak if (bz_z >= float(fp.get("s1ThrustBzCut", -0.15)) or flip.spun >= 4.60) else 0.0
            over = max(0.0, flip.spun - TWO_PI)
            pt_p = clip(float(fp.get("s1BrakePtGain", 0.155)) * max(0.0, rate) - float(fp.get("s1OverGain", 0.85)) * over, -0.45, float(fp.get("s1BrakePtMax", 1.15)))
        else:
            near_up = flip.spun >= 4.95 or bz_z >= 0.35
            col_p = peak if near_up else (clip(0.55 * peak, 0.40 * peak, 0.75 * peak) if bz_z >= 0.05 else 0.0)
            pt_p = clip(0.115 * max(0.0, rate), 0.0, 1.05)
        col = clip(col_p + float(a[0]) * 0.22 * peak, 0.0, peak)
        diff_lim = 0.28 * col
        roll_now = math.atan2(r[7], max(0.15, bz_z)) if bz_z > 0.25 else 0.0
        roll_level = -(float(fp.get("s1RollKp", 7.5)) if fp else 7.5) * roll_now * clip((bz_z - 0.25) / 0.45, 0.0, 1.0) if bz_z > 0.25 else 0.0
        lag_damp = -(float(fp.get("s1LagDamp", 0.35)) if fp else 0.35) * (float(st.act[0]) - float(st.act[1])) if col > 1.0 else 0.0
        diff = clip(roll_level - (float(fp.get("s1RollKd", 2.8)) if fp else 2.8) * wx + lag_damp + float(a[1]) * 0.08 * col, -diff_lim, diff_lim)
        col = clip(col, abs(diff), peak - abs(diff))
        pt = clip(pt_p + float(a[2]) * 0.26, -flip_lim, flip_lim)
        yt = clip((float(fp.get("s1YawKd", 0.06)) if fp else 0.06) * wz + float(a[3]) * 0.05, -0.10, 0.10) if col > 1.0 else 0.0
        return np.array([col + diff, col - diff, clip(pt + yt, -flip_lim, flip_lim), clip(pt - yt, -flip_lim, flip_lim)])

    # stage === 2
    vxy = math.hypot(vx_b, vy_b)
    ex = flip.anchor_x - float(st.pos[0])
    ey = flip.anchor_y - float(st.pos[1])
    xy_err = math.hypot(ex, ey)
    w_att = clip((0.94 - bz_z) / 0.10, 0.0, 1.0)
    w_vz_fast = clip((-0.45 - vz) / 0.30, 0.0, 1.0)
    arrest_w = max(w_att, w_vz_fast)
    pos_w = 1.0 - arrest_w
    w_boost = arrest_w * clip((-0.20 - vz) / 0.20, 0.0, 1.0)
    v_des = 0.0
    if not flip.land_after:
        gx = pos_w * clip(1.50 * ex, -0.70, 0.70)
        gy = pos_w * clip(1.50 * ey, -0.70, 0.70)
        z_hold_mid = flip.z0 + clip((xy_err - 0.12) / 0.12, 0.0, 1.0) * max(0.0, 0.42 - flip.z0)
        gz_nom = clip(z_hold_mid - float(st.pos[2]), -0.35, 0.45)
        gz = (1.0 - w_boost) * gz_nom + w_boost * max(gz_nom, 0.95)
        z_tgt = float(st.pos[2]) + gz
    else:
        clr_pos = clip((clr - 0.14) / 0.14, 0.0, 1.0)
        level_hold = clip((0.993 - bz_z) / 0.025, 0.0, 1.0) * clip((clr - 0.12) / 0.10, 0.0, 1.0)
        ret_blend = max(level_hold, clip((xy_err - 0.08) / 0.08, 0.0, 1.0) * clip((clr - 0.10) / 0.10, 0.0, 1.0))
        w_pos = pos_w * max(ret_blend, clr_pos)
        gx = w_pos * clip(2.00 * ex, -0.80, 0.80)
        gy = w_pos * clip(2.00 * ey, -0.80, 0.80)
        v_hold = clip(1.6 * (0.72 - float(st.pos[2])), -0.55, 0.55)
        if clr <= 0.28:
            vxy_climb = clip((vxy - 0.28) / 0.12, 0.0, 1.0) * clip((0.20 - clr) / 0.08, 0.0, 1.0)
            v_soft = -(0.11 + 0.48 * clr) * clip(1.0 - 1.2 * vxy, 0.45, 1.0)
            v_desc = (1.0 - vxy_climb) * v_soft + vxy_climb * clip(1.5 * (0.20 - clr), 0.0, 0.22)
        else:
            v_desc = -min(1.65, 0.24 + 1.05 * max(0.0, clr - 0.16))
        v_des = pos_w * (ret_blend * v_hold + (1.0 - ret_blend) * v_desc)
        z_tgt = max(0.06, float(st.pos[2]) + v_des * 0.22 + 0.95 * w_boost)

    wave_scale = clip((clr - 0.06) / 0.10, 0.0, 1.0) if flip.land_after else 1.0
    u = lqr_core(
        cfg, st, float(st.pos[0]) + gx, float(st.pos[1]) + gy, z_tgt, yaw,
        peak, flim, speed=v_des, use_flight_actor=False,
        observer=observer, weight=eff_weight, available=eff_avail, wave_scale=wave_scale,
    )
    res_gate = pos_w
    low_twr2 = clip((0.24 - eff_reserve) / 0.12, 0.0, 1.0)
    two_a = max(2.0, 2.0 * max(0.85, 9.81 * max(0.0, eff_reserve) * 0.85))
    brake_vz = clip((-0.55 - vz) / 0.40, 0.0, 1.0) * clip((bz_z - 0.72) / 0.14, 0.0, 1.0)
    floor_pad = 0.26 if flip.land_after else (0.28 + 0.34 * low_twr2)
    brake_floor = clip((bz_z - 0.72) / 0.14, 0.0, 1.0) if (vz < -0.35 and (vz * vz / two_a + floor_pad) > clr) else 0.0
    brake_full = max(brake_vz, brake_floor)
    col_lqr = 0.5 * (u[0] + u[1])
    col = clip((1.0 - brake_full) * col_lqr + brake_full * live_peak + res_gate * float(a[0]) * 0.18 * live_peak, 0.10 * live_peak, live_peak)
    diff = clip(0.5 * (u[0] - u[1]) + res_gate * float(a[1]) * 0.14 * live_peak, -0.26 * live_peak, 0.26 * live_peak)
    col = clip(col, abs(diff), live_peak - abs(diff))
    pt = clip(0.5 * (u[2] + u[3]) + res_gate * float(a[2]) * 0.20, -flim, flim)
    yt = clip(0.5 * (u[2] - u[3]) + res_gate * float(a[3]) * 0.12, -0.32, 0.32)
    return np.array([col + diff, col - diff, clip(pt + yt, -flim, flim), clip(pt - yt, -flim, flim)])


def air_recover_controls(
    cfg: ParsedFlightPolicy,
    st: FlightState,
    peak: float,
    recover_lim: float = 1.22,
    foot_clearance: float | None = None,
    weight: float | None = None,
    live_peak: float | None = None,
) -> np.ndarray:
    """Bit-for-bit identical to `airRecoverControls` in `flight-feedback.js` & `train_air_recover_cuda.py`."""
    net = cfg.air_recover_actor
    supply = net is not None and net[0][0].shape[1] == 19
    eff_weight = float(cfg.trim[0] + cfg.trim[1]) if weight is None else float(weight)
    if supply and live_peak is not None:
        peak = float(live_peak)
    r = st.rotmat
    gx, gy, gz = -r[6], -r[7], -r[8]
    vx, vy, vz = float(st.vel_world[0]), float(st.vel_world[1]), float(st.vel_world[2])
    vxb = r[0] * vx + r[3] * vy + r[6] * vz
    vyb = r[1] * vx + r[4] * vy + r[7] * vz
    vzb = r[2] * vx + r[5] * vy + r[8] * vz
    clr = st.foot_clearance if foot_clearance is None else float(foot_clearance)

    raw = np.array(
        [
            gx, gy, gz,
            float(st.omega_body[0]), float(st.omega_body[1]), float(st.omega_body[2]),
            vxb, vyb, vzb,
            vz,
            clip(clr, 0.0, 3.0),
            float(st.tilt_pos[0]), float(st.tilt_pos[1]),
            float(st.tilt_vel[0]), float(st.tilt_vel[1]),
            float(st.act[0]) / peak, float(st.act[1]) / peak,
            math.hypot(vx, vy),
        ],
        dtype=np.float64,
    )
    lim = min(1.22, float(recover_lim))
    if net is None or net[0][0].shape[1] != raw.shape[0] + int(supply):
        trim_col = 0.5 * (cfg.trim[0] + cfg.trim[1])
        return np.array([trim_col, trim_col, 0.0, 0.0], dtype=np.float64)

    obs = np.clip(raw * _AIR_RECOVER_SCALE, -6.0, 6.0)
    obs_m = obs[_AIR_RECOVER_PERM] * _AIR_RECOVER_SIGN
    if supply:
        reserve = 2.0 * peak / max(1e-3, eff_weight) - 1.0
        obs = np.r_[obs, reserve]
        obs_m = np.r_[obs_m, reserve]
    o1 = _eval_mlp(obs, net, tanh_last=False)
    o2 = _eval_mlp(obs_m, net, tanh_last=False)
    a0 = math.tanh(0.5 * (o1[0] + o2[1]))
    a1 = math.tanh(0.5 * (o1[1] + o2[0]))
    a2 = math.tanh(0.5 * (o1[2] + o2[3]))
    a3 = math.tanh(0.5 * (o1[3] + o2[2]))
    return np.array(
        [0.5 * (a0 + 1.0) * peak, 0.5 * (a1 + 1.0) * peak, a2 * lim, a3 * lim],
        dtype=np.float64,
    )


def wb_flight_eval(
    cfg: ParsedFlightPolicy,
    st: FlightState,
    joints_14: np.ndarray,
    joint_vel_14: np.ndarray,
    home_14: np.ndarray,
    x: float,
    y: float,
    z: float,
    yaw: float,
    peak: float,
    vx: float = 0.0,
    vy: float = 0.0,
    speed: float = 0.0,
    weight: float | None = None,
    available: float | None = None,
    prev_act_18: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Bit-for-bit NumPy port of `wbFlightEval` / `WholeBodyFlightActor` (69D -> 18D)."""
    net = cfg.whole_body_air_actor
    if net is None or net[0][0].shape[1] != 69:
        return None
    r = st.rotmat
    cy, sy = math.cos(yaw), math.sin(yaw)
    vx_b = cy * float(st.vel_world[0]) + sy * float(st.vel_world[1])
    vy_b = -sy * float(st.vel_world[0]) + cy * float(st.vel_world[1])
    vz_w = float(st.vel_world[2])
    vx_ref_b = cy * vx + sy * vy
    vy_ref_b = -sy * vx + cy * vy
    dx = float(st.pos[0]) - x
    dy = float(st.pos[1]) - y
    eff_weight = float(cfg.trim[0] + cfg.trim[1]) if weight is None else float(weight)
    eff_avail = 2.0 * peak if available is None else float(available)
    live_peak = min(peak, 0.5 * eff_avail)
    prev18 = np.zeros(18, dtype=np.float64) if prev_act_18 is None else np.asarray(prev_act_18, dtype=np.float64)
    raw = np.concatenate(
        [
            np.array(
                [
                    -r[6], -r[7], -r[8],
                    float(st.omega_body[0]), float(st.omega_body[1]), float(st.omega_body[2]),
                    vx_b, vy_b, vz_w,
                    vx_b - vx_ref_b, vy_b - vy_ref_b, vz_w - speed,
                    clip(cy * dx + sy * dy, -1.5, 1.5), clip(-sy * dx + cy * dy, -1.5, 1.5), clip(float(st.pos[2]) - z, -1.0, 1.0),
                    float(st.tilt_pos[0]), float(st.tilt_pos[1]),
                    float(st.tilt_vel[0]), float(st.tilt_vel[1]),
                    float(st.act[0]) / max(1e-3, live_peak), float(st.act[1]) / max(1e-3, live_peak),
                    eff_avail / max(1e-3, eff_weight) - 1.0, eff_avail / max(1e-3, 2.0 * peak) - 1.0,
                ],
                dtype=np.float64,
            ),
            np.asarray(joints_14, dtype=np.float64) - np.asarray(home_14, dtype=np.float64),
            np.asarray(joint_vel_14, dtype=np.float64),
            prev18,
        ]
    )
    obs = np.clip(raw * _WB_FLIGHT_SCALE, -6.0, 6.0)
    obs_m = obs[_WB_FLIGHT_PERM] * _WB_FLIGHT_SIGN
    o1 = _eval_mlp(obs, net, tanh_last=False)
    o2 = _eval_mlp(obs_m, net, tanh_last=False)
    sym = 0.5 * (o1 + o2[_WB_ACT18_PERM] * _WB_ACT18_SIGN)
    meta = cfg.whole_body_air_meta
    if meta.get("equilibriumZero"):
        eq_tilt = float(meta.get("eqTiltObs", 0.002140126526))
        obs_eq = np.zeros(69, dtype=np.float64)
        obs_eq[2] = -1.0
        obs_eq[15] = eq_tilt
        obs_eq[16] = eq_tilt
        act_eq = clip(1.0 / max(0.25, 1.0 + float(obs[21])), 0.0, 6.0)
        obs_eq[19] = act_eq
        obs_eq[20] = act_eq
        obs_eq[21] = obs[21]
        obs_eq[22] = obs[22]
        o_eq = _eval_mlp(obs_eq, net, tanh_last=False)
        sym = sym - 0.5 * (o_eq + o_eq[_WB_ACT18_PERM] * _WB_ACT18_SIGN)
    act18 = np.tanh(sym)
    r_sc = np.asarray(meta.get("rotorResScale", _WB_DEFAULT_FLIGHT_ROTOR_SCALE), dtype=np.float64)
    l_sc = np.asarray(meta.get("limbScale", _WB_DEFAULT_FLIGHT_LIMB_SCALE), dtype=np.float64)
    rotor_delta = act18[:4] * r_sc
    limb_delta = np.zeros(14, dtype=np.float64) if meta.get("freezeLimbs") else act18[4:] * l_sc
    return act18, rotor_delta, limb_delta


def wb_air_recover_controls(
    cfg: ParsedFlightPolicy,
    st: FlightState,
    joints_14: np.ndarray,
    joint_vel_14: np.ndarray,
    home_14: np.ndarray,
    peak: float,
    recover_lim: float = 1.22,
    foot_clearance: float | None = None,
    weight: float | None = None,
    live_peak: float | None = None,
    prev_act_18: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Bit-for-bit NumPy port of `wbAirRecoverControls` / `WholeBodyAirRecoverActor` (65D -> 18D)."""
    net = cfg.wb_air_recover_actor
    if net is None or net[0][0].shape[1] != 65:
        return None
    eff_weight = float(cfg.trim[0] + cfg.trim[1]) if weight is None else float(weight)
    if live_peak is not None:
        peak = float(live_peak)
    r = st.rotmat
    vx, vy, vz = float(st.vel_world[0]), float(st.vel_world[1]), float(st.vel_world[2])
    vxb = r[0] * vx + r[3] * vy + r[6] * vz
    vyb = r[1] * vx + r[4] * vy + r[7] * vz
    vzb = r[2] * vx + r[5] * vy + r[8] * vz
    clr = st.foot_clearance if foot_clearance is None else float(foot_clearance)
    prev18 = np.zeros(18, dtype=np.float64) if prev_act_18 is None else np.asarray(prev_act_18, dtype=np.float64)
    raw = np.concatenate(
        [
            np.array(
                [
                    -r[6], -r[7], -r[8],
                    float(st.omega_body[0]), float(st.omega_body[1]), float(st.omega_body[2]),
                    vxb, vyb, vzb,
                    vz,
                    clip(clr, 0.0, 3.0),
                    float(st.tilt_pos[0]), float(st.tilt_pos[1]),
                    float(st.tilt_vel[0]), float(st.tilt_vel[1]),
                    float(st.act[0]) / max(1e-3, peak), float(st.act[1]) / max(1e-3, peak),
                    math.hypot(vx, vy),
                    2.0 * peak / max(1e-3, eff_weight) - 1.0,
                ],
                dtype=np.float64,
            ),
            np.asarray(joints_14, dtype=np.float64) - np.asarray(home_14, dtype=np.float64),
            np.asarray(joint_vel_14, dtype=np.float64),
            prev18,
        ]
    )
    obs = np.clip(raw * _WB_REC_SCALE, -6.0, 6.0)
    obs_m = obs[_WB_REC_PERM] * _WB_REC_SIGN
    o1 = _eval_mlp(obs, net, tanh_last=False)
    o2 = _eval_mlp(obs_m, net, tanh_last=False)
    act18 = np.tanh(0.5 * (o1 + o2[_WB_ACT18_PERM] * _WB_ACT18_SIGN))
    lim = min(1.22, float(recover_lim))
    meta = cfg.wb_air_recover_meta
    l_sc = np.asarray(meta.get("limbScale", _WB_DEFAULT_REC_LIMB_SCALE), dtype=np.float64)
    limb_delta = np.zeros(14, dtype=np.float64) if meta.get("freezeLimbs") else act18[4:] * l_sc
    cmds = np.array([0.5 * (act18[0] + 1.0) * peak, 0.5 * (act18[1] + 1.0) * peak, act18[2] * lim, act18[3] * lim], dtype=np.float64)
    if str(cfg.raw.get("lqrMode", "")).startswith("sysid_delay_robust"):
        up_z = float(r[8])
        if up_z > 0.86:
            # Once righted out of the tumble, gently damp 40-60ms bang-bang roll chatter without touching pitch braking!
            alpha = clip((up_z - 0.86) / 0.10, 0.0, 0.70)
            col = 0.5 * (cmds[0] + cmds[1])
            diff_nn = 0.5 * (cmds[0] - cmds[1])
            diff_damp = 0.45 * diff_nn - 1.1 * float(st.omega_body[0])
            diff = clip((1.0 - alpha) * diff_nn + alpha * diff_damp, -0.45 * peak, 0.45 * peak)
            col = clip(col, abs(diff), peak - abs(diff))
            cmds[0] = col + diff
            cmds[1] = col - diff
    return act18, cmds, limb_delta
