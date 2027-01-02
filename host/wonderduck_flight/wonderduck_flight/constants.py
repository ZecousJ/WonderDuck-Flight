"""Hardware and model constants aligned with Hiwonder/wonderduck (hx.rs & model.rs)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

# Control timing (50 Hz, matches MuJoCo 5 ms x 4 decimation and robotd)
CTRL_DT: float = 0.02
CTRL_HZ: float = 50.0

# CAD mass includes the 50 mm, 357 g battery envelope and a 100 g harness allowance (70mm EDF baseline).
ROBOT_MASS_KG: float = 2.601029
GRAVITY: float = 9.81
ROBOT_WEIGHT_N: float = ROBOT_MASS_KG * GRAVITY
PEAK_THRUST_N: float = 20.2997655  # Assumed per-EDF peak, 2.30 kgf * 90% installed @ 25.2 V.
THRUST_TAU_S: float = 0.045    # first-order EDF spool time constant

# Twin-7 PETG v3 21700 (XING2 2809 1250KV + GF 7040, 2x40 g XRotor 40A OPTO, 6S1P 21700 465 g, ±190 mm span, Z_prop = 178.45 mm)
# Exact values from twin7/petg_v3_21700/checks/balance.json.
TWIN7_ROBOT_MASS_KG: float = 2.438949420505312
TWIN7_SOLID_MASS_KG: float = 2.7268228447837273
TWIN7_PEAK_THRUST_N: float = 20.52252         # iFlight XING2 2809 1250KV + GF 7040 bench max (2092 gf @ 23.56 V)
TWIN7_FLIGHT_CAP_N: float = 19.496394         # 95% flight ceiling per motor
TWIN7_THRUST_TAU_S: float = 0.055             # 7-inch open-prop first-order spool lag
TWIN7_NOMINAL_BENCH_VBAT_V: float = 23.56     # Datasheet 6S bench reference (715.28 W / 30.36 A)
TWIN7_PEAK_CURRENT_PER_MOTOR_A: float = 30.36 # Bench 100% current per motor (60.72 A dual total)
TWIN7_COM_OFFSET_M: tuple[float, float, float] = (-0.050517470602426734, -5.156476273635862e-05, 0.0444578465751941)
TILT_LIMIT_FLIGHT_RAD: float = 1.22
TILT_LIMIT_RECOVER_RAD: float = 1.22  # ~69.9 deg (15 deg margin inside ~85 deg real-hardware bracket collision)
FULL_VBAT_V: float = 25.2             # 6S full charge (4.20 V/cell, reference for 2.30 kgf * 90% = 20.30 N)
NOMINAL_VBAT_V: float = 22.2          # 6S nominal under load (3.70 V/cell)
LOW_VBAT_V: float = 20.2              # 3.37 V/cell under load -> warn / finish maneuver (6S1P 21700 5000mAh)
MAX_TAKEOFF_TILT_DEG: float = 5.0      # hover-only: flight_20240618_045334 left a sloped bed 8.7 deg nose-up and shot backward
MIN_FLIGHT_VBAT_V: float = 22.4       # 3.73 V/cell resting. The 2027-01-01/02 logs sag 1.7-3.0 V, so 21.6 V crossed CRIT_VBAT_V right after liftoff
CRIT_VBAT_V: float = 19.5             # 3.25 V/cell under load -> forced autoland (~1.35x TWR @ 2.15 kg, rests ~21.5 V)

# MTF-02P physical mounting offset relative to trunk_base origin (from design/mechanism.py: bx=-85.6 mm, z=-43.5 mm)
# Mounted under 03_battery_shelf facing -Z; foot sole sits ~0.112 m below trunk origin.
TRUNK_TO_FOOT_Z_M: float = 0.111848115018488
MTF02P_MOUNT_OFFSET_X_M: float = -0.0856
MTF02P_MOUNT_OFFSET_Z_M: float = -0.0435
MIN_FLOW_TOF_M: float = 0.08          # MicoAir MTF-02P official minimum optical-flow working height (80 mm)

# Exact 15-joint layout from Hiwonder/wonderduck duck-control/src/model.rs & hx.rs
NUM_JOINTS_15: int = 15
NUM_POLICY_JOINTS: int = 14
MOUTH_INDEX: int = 9

JOINT_NAMES_15: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

POLICY_JOINT_INDICES: tuple[int, ...] = tuple(
    i for i in range(NUM_JOINTS_15) if i != MOUTH_INDEX
)
POLICY_JOINT_NAMES: tuple[str, ...] = tuple(
    JOINT_NAMES_15[i] for i in POLICY_JOINT_INDICES
)

# HX servo IDs in JOINT_NAMES_15 order
JOINT_IDS_15: tuple[int, ...] = (
    20, 21, 22, 23, 24,  # left leg
    30, 31, 32, 33, 34,  # neck, head, mouth
    10, 11, 12, 13, 14,  # right leg
)
LEG_INDICES = tuple(i for i, joint_id in enumerate(JOINT_IDS_15) if 10 <= joint_id <= 14 or 20 <= joint_id <= 24)
HX_IMU_ID: int = 200
HX_COUNTS_PER_REV: float = 4096.0
HX_JOINT_DIRECTIONS_15: tuple[int, ...] = (-1,) * NUM_JOINTS_15

# Exact physical home encoder targets from duck-control/src/hx.rs
PHYSICAL_HOME_ENCODER_TARGETS_15: tuple[int, ...] = (
    2055, 2096, 2300, 2048, 1796,
    1780, 1820, 2048, 2048, 2048,
    2041, 2000, 1796, 2048, 2300,
)

# Decoded home pose in radians (exact match to robot-definition.json!)
HOME_POSE_15: np.ndarray = np.array(
    [
        d * ((2.0 * math.pi * raw / HX_COUNTS_PER_REV) - math.pi)
        for d, raw in zip(HX_JOINT_DIRECTIONS_15, PHYSICAL_HOME_ENCODER_TARGETS_15)
    ],
    dtype=np.float64,
)
HOME_POSE_14: np.ndarray = HOME_POSE_15[list(POLICY_JOINT_INDICES)].copy()

# Mechanical travel limits from duck-control/src/model.rs, tightened for Twin-7 PETG v3 head/pod clearance.
# Note: in WonderDuck's URDF/kinematics.json, joint index 5 (`neck_pitch`, ID 30, HOME = +23.55 deg) drives
# the lower neck body attached to `trunk_base` (positive = lean back toward 08_controller_lid); joint index 6
# (`head_pitch`, ID 31, HOME = +20.04 deg) drives the upper head hinge (positive = nose down / away from lid).
_D2R = math.pi / 180.0
T7_V3_NECK_HOME_DEG: float = float(math.degrees(HOME_POSE_15[5]))  # 23.5546875 deg
T7_V3_NECK_PITCH_MAX_DEG: float = 27.5       # v3 head.json stop (32.7 deg contact minus margin)
T7_V3_NECK_PITCH_MAX_RAD: float = T7_V3_NECK_PITCH_MAX_DEG * _D2R
T7_V3_YAW_MAX_DEG: float = 120.0
T7_V3_ROLL_MAX_DEG: float = 17.0
T7_V3_YAW_AT_LIMIT_ROLL17_DEG: float = 51.3  # v3 head.json stop at neck_pitch=27.5 deg, |head_roll|=17 deg
T7_V3_MAX_NECK_MINUS_HEAD_DEG: float = 7.5   # 27.5 - 20.0 deg keeps upper head clear of lowered 08 lid

JOINT_LIMITS_15: np.ndarray = np.array(
    [
        (-26.0 * _D2R, 30.0 * _D2R),                 # left_hip_yaw
        (-40.0 * _D2R, 26.0 * _D2R),                 # left_hip_roll
        (-110.0 * _D2R, 43.0 * _D2R),                # left_hip_pitch
        (-70.0 * _D2R, 74.0 * _D2R),                 # left_knee
        (-83.0 * _D2R, 70.0 * _D2R),                 # left_ankle
        (-130.0 * _D2R, T7_V3_NECK_PITCH_MAX_RAD),   # neck_pitch (ID 30, T7 v3 upper stop 27.5 deg)
        (-90.0 * _D2R, 90.0 * _D2R),                 # head_pitch (ID 31)
        (-120.0 * _D2R, 120.0 * _D2R),               # head_yaw (ID 32)
        (-17.0 * _D2R, 17.0 * _D2R),                 # head_roll (ID 33)
        (0.0, 39.375 * _D2R),                        # mouth (ID 34)
        (-30.0 * _D2R, 20.0 * _D2R),                 # right_hip_yaw
        (-26.0 * _D2R, 40.0 * _D2R),                 # right_hip_roll
        (-43.0 * _D2R, 110.0 * _D2R),                # right_hip_pitch
        (-74.0 * _D2R, 70.0 * _D2R),                 # right_knee
        (-70.0 * _D2R, 83.0 * _D2R),                 # right_ankle
    ],
    dtype=np.float64,
)
JOINT_LIMITS_14: np.ndarray = JOINT_LIMITS_15[list(POLICY_JOINT_INDICES)].copy()


def _clamp_t7_v3_head_in_place(out: np.ndarray) -> np.ndarray:
    """Enforce Twin-7 PETG v3 collision-free head/neck envelope on indices 5..8 in place.

    Indices 5..8 are identical in both 14-joint policy order and 15-joint full order:
      5 = neck_pitch (ID 30), 6 = head_pitch (ID 31), 7 = head_yaw (ID 32), 8 = head_roll (ID 33).
    """
    neck_rad = float(out[5])
    if neck_rad > T7_V3_NECK_PITCH_MAX_RAD:
        neck_rad = T7_V3_NECK_PITCH_MAX_RAD
        out[5] = neck_rad

    neck_deg = math.degrees(neck_rad)
    # Prevent backward upper-head tilt into the lowered 08 lid when the lower neck leans back (>7.5 deg).
    if neck_deg > T7_V3_MAX_NECK_MINUS_HEAD_DEG:
        min_head_rad = (neck_deg - T7_V3_MAX_NECK_MINUS_HEAD_DEG) * _D2R
        if float(out[6]) < min_head_rad:
            out[6] = min_head_rad

    # Between HOME (23.55 deg) and the 27.5 deg neck stop, tighten |head_yaw| linearly with |head_roll|
    # down to +/-51.3 deg at (neck_pitch=27.5 deg, |head_roll|=17 deg) per checks/head.json.
    if neck_deg > T7_V3_NECK_HOME_DEG:
        span = max(1e-6, T7_V3_NECK_PITCH_MAX_DEG - T7_V3_NECK_HOME_DEG)
        t_neck = min(1.0, (neck_deg - T7_V3_NECK_HOME_DEG) / span)
        t_roll = min(1.0, abs(math.degrees(float(out[8]))) / T7_V3_ROLL_MAX_DEG)
        max_yaw_rad = (
            T7_V3_YAW_MAX_DEG - t_neck * t_roll * (T7_V3_YAW_MAX_DEG - T7_V3_YAW_AT_LIMIT_ROLL17_DEG)
        ) * _D2R
        out[7] = float(np.clip(out[7], -max_yaw_rad, max_yaw_rad))
    return out


def clamp_t7_v3_head_envelope_14(targets_14: np.ndarray) -> np.ndarray:
    """Clamp 14-joint policy targets to JOINT_LIMITS_14 and the T7 v3 head/neck clearance envelope."""
    out = np.clip(np.asarray(targets_14, dtype=np.float64), JOINT_LIMITS_14[:, 0], JOINT_LIMITS_14[:, 1])
    return _clamp_t7_v3_head_in_place(out)


def clamp_t7_v3_head_envelope_15(targets_15: np.ndarray) -> np.ndarray:
    """Clamp 15-joint servo targets to JOINT_LIMITS_15 and the T7 v3 head/neck clearance envelope."""
    out = np.clip(np.asarray(targets_15, dtype=np.float64), JOINT_LIMITS_15[:, 0], JOINT_LIMITS_15[:, 1])
    return _clamp_t7_v3_head_in_place(out)


def load_airframe_defaults(assets_dir: str | Path | None) -> tuple[float, float, float]:
    """Return `(mass_kg, flight_cap_peak_n, spool_tau_s)` from `<assets_dir>/airframe.json`, defaulting to T7 v3."""
    mass_kg = TWIN7_ROBOT_MASS_KG
    peak_n = TWIN7_FLIGHT_CAP_N
    tau_s = TWIN7_THRUST_TAU_S
    if assets_dir is not None:
        cfg_path = Path(assets_dir) / "airframe.json"
        if cfg_path.exists():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    mass_kg = float(data.get("petg_mass_kg", mass_kg))
                    peak_n = float(data.get("flight_cap_peak_n", data.get("bench_peak_n", peak_n)))
                    tau_s = float(data.get("spool_tau_s", tau_s))
            except (OSError, ValueError, TypeError):
                pass
    return mass_kg, peak_n, tau_s

# Default Linux device paths on WonderDuck (RK3566 / RK3588)
DEFAULT_SERVO_PORT: str = "/dev/ttyS3"   # HX bus (use /dev/ttyS2 for Dynamixel)
DEFAULT_FC_TRANSPORT: str = "usb"        # "usb" (RK3566 USB 3.0 Host Type-C -> MicoAir405v2 USB-C CDC, VBUS-isolated) or "i2c"
DEFAULT_FC_USB_PORT: str = "auto"        # Auto-detect STM32F405 CDC (/dev/serial/by-id/*STM* or /dev/ttyACM*)
DEFAULT_FC_USB_BAUD: int = 115200
DEFAULT_FC_I2C_BUS: int = 5              # Optional legacy I2C fallback (/dev/i2c-5 or /dev/i2c-3) -> MicoAir405v2 I2C1
DEFAULT_FC_I2C_ADDR: int = 0x32
DEFAULT_PICO_I2C_BUS: int = DEFAULT_FC_I2C_BUS    # backward-compatible alias
DEFAULT_PICO_I2C_ADDR: int = DEFAULT_FC_I2C_ADDR  # backward-compatible alias
DEFAULT_IMU_I2C_BUS: int = 5             # /dev/i2c-5 -> trunk WitMotion IMU (legacy; default uses F405 BMI088)
DEFAULT_IMU_I2C_ADDR: int = 0x50
DEFAULT_JOYSTICK_DEV: str = "/dev/input/js0"
