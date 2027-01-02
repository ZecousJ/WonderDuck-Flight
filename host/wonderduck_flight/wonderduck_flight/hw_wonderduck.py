"""Native hardware drivers aligned bit-for-bit with Hiwonder/wonderduck (RK3566 / RK3588).

Includes:
  - `HxServoBus`: 1 Mbps UART driver on `/dev/ttyS3` matching `duck-control/src/hx.rs`
    (`SYNC_READ 0x82`, `SYNC_WRITE 0x83`, exact 15-joint IDs, directions, limits).
  - `TrunkI2cImu`: Linux I2C reader on `/dev/i2c-5` addr `0x50` matching
    `duck-control/src/i2c_imu.rs` (`MOUNT = [0.5, 0.5, -0.5, -0.5]`, coherence check).
  - `GamepadInput`: Non-blocking Linux `/dev/input/js0` controller input.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
import math
import os
import select
import struct
import time
import numpy as np

from .constants import (
    DEFAULT_IMU_I2C_ADDR,
    DEFAULT_IMU_I2C_BUS,
    DEFAULT_JOYSTICK_DEV,
    DEFAULT_SERVO_PORT,
    HOME_POSE_15,
    HX_COUNTS_PER_REV,
    HX_JOINT_DIRECTIONS_15,
    JOINT_IDS_15,
    JOINT_LIMITS_15,
    NUM_JOINTS_15,
    POLICY_JOINT_INDICES,
    clamp_t7_v3_head_envelope_15,
)
from .pico_i2c import _I2C_M_RD, _I2C_RDWR, _I2CMsg, _I2CRdwrData


# --- Quaternion helpers matching duck-control/src/imu.rs ---
def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[1:]


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_rotate(quat_conj(q), v)


# --- HX Servo Bus (/dev/ttyS3, 1 Mbps) ---
_HX_BROADCAST = 0xFE
_HX_WRITE = 0x03
_HX_SYNC_READ = 0x82
_HX_SYNC_WRITE = 0x83

_HX_POSITION_P_GAIN = 21
_HX_TORQUE_ENABLE = 40
_HX_ACCELERATION = 41
_HX_GOAL_POSITION = 42
_HX_RUNNING_TIME = 44
_HX_GOAL_SPEED = 46
_HX_NVS_LOCK = 55
_HX_PRESENT_POSITION = 56
_HX_PRESENT_LEN = 12


def hx_signed_magnitude(raw: int, sign_bit: int) -> int:
    mask = (1 << sign_bit) - 1
    mag = raw & mask
    return -mag if (raw & (1 << sign_bit)) else mag


def hx_decode_position(index: int, raw: int) -> float:
    """Exact match to `decode_position` in `duck-control/src/hx.rs`."""
    if raw > 4095:
        raise ValueError(f"HX raw position out of range: {raw}")
    d = HX_JOINT_DIRECTIONS_15[index]
    return float(d) * ((2.0 * math.pi * float(raw) / HX_COUNTS_PER_REV) - math.pi)


def hx_encode_position(index: int, rad: float) -> int:
    """Exact match to `encode_position` in `duck-control/src/hx.rs`."""
    lo, hi = float(JOINT_LIMITS_15[index, 0]), float(JOINT_LIMITS_15[index, 1])
    clamped = max(lo, min(hi, float(rad)))
    d = HX_JOINT_DIRECTIONS_15[index]
    raw = round(HX_COUNTS_PER_REV * (math.pi + float(d) * clamped) / (2.0 * math.pi))
    return max(0, min(4095, int(raw)))


def hx_packet(dev_id: int, inst: int, params: bytes) -> bytes:
    body = bytes((dev_id, len(params) + 2, inst)) + params
    chk = (~sum(body)) & 0xFF
    return b"\xff\xff" + body + bytes((chk,))


def hx_sync_read_packet(ids: tuple[int, ...], addr: int = _HX_PRESENT_POSITION, length: int = _HX_PRESENT_LEN) -> bytes:
    return hx_packet(_HX_BROADCAST, _HX_SYNC_READ, bytes((addr, length, *ids)))


def hx_sync_write_positions_packet(ids: tuple[int, ...], raw_positions: list[int]) -> bytes:
    params = bytearray((_HX_GOAL_POSITION, 2))
    for dev_id, raw in zip(ids, raw_positions):
        params.append(dev_id)
        params.extend(struct.pack("<H", max(0, min(4095, int(raw)))))
    return hx_packet(_HX_BROADCAST, _HX_SYNC_WRITE, bytes(params))


class HxFrameParser:
    def __init__(self):
        self.buf = bytearray()

    def feed(self, data: bytes) -> None:
        self.buf.extend(data)

    def pop(self) -> tuple[int, int, bytes] | None:
        while True:
            if len(self.buf) < 4:
                return None
            start = self.buf.find(b"\xff\xff")
            if start < 0:
                self.buf[:] = b"\xff" if self.buf[-1:] == b"\xff" else b""
                return None
            if start:
                del self.buf[:start]
            if len(self.buf) < 4:
                return None
            length = self.buf[3]
            if length < 2:
                del self.buf[0]
                continue
            total = length + 4
            if len(self.buf) < total:
                return None
            frame = bytes(self.buf[:total])
            del self.buf[:total]
            if (sum(frame[2:]) & 0xFF) != 0xFF:
                continue
            return frame[2], frame[4], frame[5:-1]


@dataclass
class ServoFeedback15:
    positions_15: np.ndarray   # rad, 15 joints
    velocities_15: np.ndarray  # rad/s, 15 joints
    volts_15: np.ndarray       # V
    temps_c_15: np.ndarray     # degC
    ok_mask: np.ndarray        # bool[15]

    @property
    def positions_14(self) -> np.ndarray:
        return self.positions_15[list(POLICY_JOINT_INDICES)]

    @property
    def velocities_14(self) -> np.ndarray:
        return self.velocities_15[list(POLICY_JOINT_INDICES)]


class HxServoBus:
    """1 Mbps half-duplex HX servo bus driver matching Hiwonder/wonderduck."""

    def __init__(self, port: str = DEFAULT_SERVO_PORT, read_timeout_s: float = 0.014):
        import termios

        self.port = port
        self.read_timeout_s = read_timeout_s
        self._fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attrs = termios.tcgetattr(self._fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CLOCAL | termios.CREAD
        attrs[3] = 0
        baud = getattr(termios, "B1000000", 1000000)
        attrs[4] = baud
        attrs[5] = baud
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self._fd, termios.TCSANOW, attrs)
        self._id_to_idx = {dev_id: idx for idx, dev_id in enumerate(JOINT_IDS_15)}
        self._last_pos = HOME_POSE_15.copy()
        self._last_vel = np.zeros(NUM_JOINTS_15, dtype=np.float64)
        self.last_head_vbat_v: float | None = None

    def _write_all(self, data: bytes) -> None:
        offset = 0
        deadline = time.monotonic() + 0.010
        while offset < len(data):
            rem = max(0.0, deadline - time.monotonic())
            _, writable, _ = select.select([], [self._fd], [], rem)
            if not writable:
                raise TimeoutError(f"HX serial write timeout on {self.port}")
            offset += os.write(self._fd, data[offset:])

    def configure_motion_registers(self) -> None:
        """Disable servo internal motion shaping (matching duck-control/src/hx.rs)."""
        for addr, width in ((_HX_ACCELERATION, 1), (_HX_RUNNING_TIME, 2), (_HX_GOAL_SPEED, 2)):
            params = bytearray((addr, width))
            for dev_id in JOINT_IDS_15:
                params.append(dev_id)
                params.extend(b"\x00" * width)
            self._write_all(hx_packet(_HX_BROADCAST, _HX_SYNC_WRITE, bytes(params)))
            time.sleep(0.002)

    def set_position_p_gain(self, kp: int = 15) -> None:
        """Set temporary RAM position P gain (matching duck-control/src/hx/position_gain.rs & robotd.toml kp=15)."""
        kp_u8 = max(1, min(254, int(kp)))
        # Lock NVS write protection (Reg 55 = 1) first so Reg 21 updates RAM only (never wears flash).
        for addr, val in ((_HX_NVS_LOCK, 1), (_HX_POSITION_P_GAIN, kp_u8)):
            params = bytearray((addr, 1))
            for dev_id in JOINT_IDS_15:
                params.append(dev_id)
                params.append(val)
            self._write_all(hx_packet(_HX_BROADCAST, _HX_SYNC_WRITE, bytes(params)))
            time.sleep(0.002)

    def set_torque(self, enable: bool) -> None:
        val = 1 if enable else 0
        params = bytearray((_HX_TORQUE_ENABLE, 1))
        for dev_id in JOINT_IDS_15:
            params.append(dev_id)
            params.append(val)
        self._write_all(hx_packet(_HX_BROADCAST, _HX_SYNC_WRITE, bytes(params)))

    def read_feedback(self) -> ServoFeedback15:
        import termios

        termios.tcflush(self._fd, termios.TCIFLUSH)
        req = hx_sync_read_packet(JOINT_IDS_15)
        self._write_all(req)

        parser = HxFrameParser()
        pos = self._last_pos.copy()
        vel = np.zeros(NUM_JOINTS_15, dtype=np.float64)
        volts = np.zeros(NUM_JOINTS_15, dtype=np.float64)
        temps = np.zeros(NUM_JOINTS_15, dtype=np.float64)
        ok = np.zeros(NUM_JOINTS_15, dtype=bool)
        rad_per_spd = 2.0 * math.pi / HX_COUNTS_PER_REV

        deadline = time.monotonic() + self.read_timeout_s
        while time.monotonic() < deadline:
            rem = max(0.0, deadline - time.monotonic())
            ready, _, _ = select.select([self._fd], [], [], rem)
            if not ready:
                break
            try:
                chunk = os.read(self._fd, 4096)
            except BlockingIOError:
                continue
            if not chunk:
                break
            parser.feed(chunk)
            while True:
                frame = parser.pop()
                if frame is None:
                    break
                dev_id, err, payload = frame
                idx = self._id_to_idx.get(dev_id)
                if idx is None or len(payload) != _HX_PRESENT_LEN:
                    continue
                raw_pos, raw_spd, _raw_load, raw_v, raw_t = struct.unpack_from("<HHHBB", payload, 0)
                if raw_pos <= 4095 and err == 0:
                    pos[idx] = hx_decode_position(idx, raw_pos)
                    vel[idx] = hx_signed_magnitude(raw_spd, 15) * HX_JOINT_DIRECTIONS_15[idx] * rad_per_spd
                    volts[idx] = raw_v * 0.1
                    temps[idx] = float(raw_t)
                    ok[idx] = True
            if bool(np.all(ok)):
                break

        self._last_pos = pos.copy()
        self._last_vel = vel.copy()
        return ServoFeedback15(pos, vel, volts, temps, ok)

    def write_targets_14(self, targets_14: np.ndarray, mouth_rad: float = 0.0) -> None:
        targets_15 = HOME_POSE_15.copy()
        for p_idx, full_idx in enumerate(POLICY_JOINT_INDICES):
            targets_15[full_idx] = float(targets_14[p_idx])
        targets_15[9] = float(mouth_rad)
        targets_15 = clamp_t7_v3_head_envelope_15(targets_15)
        raw = [hx_encode_position(i, float(targets_15[i])) for i in range(NUM_JOINTS_15)]
        self._write_all(hx_sync_write_positions_packet(JOINT_IDS_15, raw))

    # --- Head-only helpers (IDs 30..34 ONLY; leg servos IDs 10..14 & 20..24 are NEVER touched) ---
    HEAD_INDICES: tuple[int, ...] = (5, 6, 7, 8, 9)
    HEAD_IDS: tuple[int, ...] = (30, 31, 32, 33, 34)

    def configure_head_motion(self, kp: int = 12) -> None:
        """Configure motion registers and soft RAM P-gain ONLY for neck/head/mouth (IDs 30..34)."""
        for addr, width in ((_HX_ACCELERATION, 1), (_HX_RUNNING_TIME, 2), (_HX_GOAL_SPEED, 2)):
            params = bytearray((addr, width))
            for dev_id in self.HEAD_IDS:
                params.append(dev_id)
                params.extend(b"\x00" * width)
            self._write_all(hx_packet(_HX_BROADCAST, _HX_SYNC_WRITE, bytes(params)))
            time.sleep(0.002)
        kp_u8 = max(1, min(254, int(kp)))
        for addr, val in ((_HX_NVS_LOCK, 1), (_HX_POSITION_P_GAIN, kp_u8)):
            params = bytearray((addr, 1))
            for dev_id in self.HEAD_IDS:
                params.append(dev_id)
                params.append(val)
            self._write_all(hx_packet(_HX_BROADCAST, _HX_SYNC_WRITE, bytes(params)))
            time.sleep(0.002)

    def set_head_torque(self, enable: bool) -> None:
        """Enable or disable torque ONLY on neck/head/mouth (IDs 30..34)."""
        val = 1 if enable else 0
        params = bytearray((_HX_TORQUE_ENABLE, 1))
        for dev_id in self.HEAD_IDS:
            params.append(dev_id)
            params.append(val)
        self._write_all(hx_packet(_HX_BROADCAST, _HX_SYNC_WRITE, bytes(params)))

    def read_head_feedback(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read current angles (rad), temps (C), and ok_mask ONLY for IDs 30..34."""
        import termios

        termios.tcflush(self._fd, termios.TCIFLUSH)
        req = hx_sync_read_packet(self.HEAD_IDS)
        self._write_all(req)

        parser = HxFrameParser()
        pos = HOME_POSE_15[5:10].copy()
        volts = np.zeros(5, dtype=np.float64)
        temps = np.zeros(5, dtype=np.float64)
        ok = np.zeros(5, dtype=bool)
        id_to_hidx = {dev_id: h_i for h_i, dev_id in enumerate(self.HEAD_IDS)}

        deadline = time.monotonic() + min(self.read_timeout_s, 0.010)
        while time.monotonic() < deadline:
            rem = max(0.0, deadline - time.monotonic())
            ready, _, _ = select.select([self._fd], [], [], rem)
            if not ready:
                break
            try:
                chunk = os.read(self._fd, 1024)
            except BlockingIOError:
                continue
            if not chunk:
                break
            parser.feed(chunk)
            while True:
                frame = parser.pop()
                if frame is None:
                    break
                dev_id, err, payload = frame
                h_i = id_to_hidx.get(dev_id)
                if h_i is None or len(payload) != _HX_PRESENT_LEN:
                    continue
                raw_pos, _raw_spd, _raw_load, raw_v, raw_t = struct.unpack_from("<HHHBB", payload, 0)
                full_idx = self.HEAD_INDICES[h_i]
                if raw_pos <= 4095 and err == 0:
                    pos[h_i] = hx_decode_position(full_idx, raw_pos)
                    volts[h_i] = raw_v * 0.1
                    temps[h_i] = float(raw_t)
                    ok[h_i] = True
            if bool(np.all(ok)):
                break
        if bool(np.any(ok)):
            valid_v = volts[ok]
            valid_v = valid_v[valid_v > 3.0]
            if valid_v.size > 0:
                self.last_head_vbat_v = float(np.median(valid_v))
        return pos, temps, ok

    def write_head_targets_5(self, targets_5: np.ndarray) -> None:
        """Write clamped neck/head/mouth targets ONLY to IDs 30..34 (legs untouched)."""
        targets_15 = HOME_POSE_15.copy()
        targets_15[5:10] = np.asarray(targets_5, dtype=np.float64)
        targets_15 = clamp_t7_v3_head_envelope_15(targets_15)
        raw = [hx_encode_position(idx, float(targets_15[idx])) for idx in self.HEAD_INDICES]
        self._write_all(hx_sync_write_positions_packet(self.HEAD_IDS, raw))

    def close(self, release_all_torque: bool = True) -> None:
        if self._fd >= 0:
            try:
                if release_all_torque:
                    self.set_torque(False)
                else:
                    self.set_head_torque(False)
            except Exception:
                pass
            os.close(self._fd)
            self._fd = -1


# --- Trunk I2C IMU (/dev/i2c-5, 0x50) matching duck-control/src/i2c_imu.rs ---
_IMU_MOUNT = np.array([0.5, 0.5, -0.5, -0.5], dtype=np.float64)
_IMU_GYRO_SCALE = (2000.0 / 32768.0) * (math.pi / 180.0)
_IMU_ACC_SCALE = 16.0 / 32768.0


@dataclass(frozen=True)
class TrunkImuSample:
    quat: np.ndarray       # [w, x, y, z] body -> world
    gyro: np.ndarray       # [wx, wy, wz] rad/s in trunk frame (median3)
    gravity: np.ndarray    # unit projected gravity in trunk frame
    accel_mps2: np.ndarray # linear accel in trunk frame m/s^2
    timestamp_s: float


class TrunkI2cImu:
    """WitMotion-compatible trunk IMU reader on /dev/i2c-5 (0x50)."""

    def __init__(self, bus_num: int = DEFAULT_IMU_I2C_BUS, addr: int = DEFAULT_IMU_I2C_ADDR):
        self.bus_num = int(bus_num)
        self.addr = int(addr)
        self._fd = os.open(f"/dev/i2c-{self.bus_num}", os.O_RDWR)
        self._gyro_hist: list[np.ndarray] | None = None
        self._grav_hist: list[np.ndarray] | None = None

    def _read_reg(self, reg: int, length: int) -> bytes:
        import ctypes
        import fcntl

        wbuf = (ctypes.c_uint8 * 1)(reg)
        rbuf = (ctypes.c_uint8 * length)()
        msgs = (_I2CMsg * 2)(
            _I2CMsg(addr=self.addr, flags=0, len=1, buf=wbuf),
            _I2CMsg(addr=self.addr, flags=_I2C_M_RD, len=length, buf=rbuf),
        )
        data = _I2CRdwrData(msgs=msgs, nmsgs=2)
        fcntl.ioctl(self._fd, _I2C_RDWR, data)
        return bytes(rbuf)

    def _read_consistent(self, reg: int, length: int, attempts: int = 4) -> bytes | None:
        prev = self._read_reg(reg, length)
        for _ in range(1, attempts):
            cur = self._read_reg(reg, length)
            if cur == prev:
                return cur
            prev = cur
        return None

    def read(self) -> TrunkImuSample | None:
        acc_gyro = self._read_consistent(0x34, 12)
        quat_raw = self._read_consistent(0x51, 8)
        if acc_gyro is None or quat_raw is None:
            return None
        qw, qx, qy, qz = struct.unpack("<hhhh", quat_raw)
        sq = np.array([qw, qx, qy, qz], dtype=np.float64) / 32768.0
        norm = float(np.linalg.norm(sq))
        if not (0.95 <= norm <= 1.05):
            return None
        sq /= norm
        quat = quat_mul(sq, quat_conj(_IMU_MOUNT))
        gravity = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float64))

        ax, ay, az, gx, gy, gz = struct.unpack("<hhhhhh", acc_gyro)
        gyro_raw = quat_rotate(_IMU_MOUNT, np.array([gx, gy, gz], dtype=np.float64) * _IMU_GYRO_SCALE)
        accel_g = quat_rotate(_IMU_MOUNT, np.array([ax, ay, az], dtype=np.float64) * _IMU_ACC_SCALE)

        if self._gyro_hist is None:
            self._gyro_hist = [gyro_raw.copy(), gyro_raw.copy()]
            self._grav_hist = [gravity.copy(), gravity.copy()]
        gyro_med = np.median(np.vstack([self._gyro_hist[0], self._gyro_hist[1], gyro_raw]), axis=0)
        grav_med = np.median(np.vstack([self._grav_hist[0], self._grav_hist[1], gravity]), axis=0)
        self._gyro_hist = [self._gyro_hist[1], gyro_raw.copy()]
        self._grav_hist = [self._grav_hist[1], gravity.copy()]
        return TrunkImuSample(
            quat=quat,
            gyro=gyro_med,
            gravity=grav_med,
            accel_mps2=accel_g * 9.80665,
            timestamp_s=time.monotonic(),
        )

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


# --- Gamepad / Command Input (/dev/input/js0) ---
@dataclass
class FlightCommandInput:
    """Normalized pilot command input (matches simulator keyboard + gamepad)."""

    vx_twist: float = 0.0     # [-0.30, +0.30] ground m/s (normalized /0.3 in flight)
    vy_twist: float = 0.0     # [-0.30, +0.30]
    wz_twist: float = 0.0     # [-1.0, +1.0] rad/s
    strafe: float = 0.0       # [-1.0, +1.0] left positive (Q=+1, E=-1)
    up: float = 0.0           # [0, 1] Space / RT
    down: float = 0.0         # [0, 1] Ctrl / LT
    boost: bool = False       # Shift / LB (10 km/h sprint)
    berserk: bool = False     # Hold V / L3 (80% physical limit ~54 km/h)
    req_autoland: bool = False  # Edge-triggered KeyF / B
    req_fault_autoland: bool = False  # Un-cancellable forced landing (peripheral / link / gamepad fault)
    req_flip: bool = False      # Edge-triggered KeyT / Y
    getup_held: bool = False
    req_toggle_spacewalk: bool = False  # Edge-triggered KeyG / X
    req_arm_toggle: bool = False        # Edge-triggered Start+Back
    req_start_stand: bool = False       # Short press Start alone -> soft home & enable ground standing/walking
    req_rest_legs: bool = False         # Hold Start alone >= 2.5s -> relax leg servos (limp)
    req_battery_swap: bool = False      # Back + south face button, disarmed
    req_idle_spin: bool = False         # South face button (Cross/A), toggle idle spin on ground when armed
    emergency_kill: bool = False        # Immediate software + hardware disarm
    head: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))


@dataclass(frozen=True)
class _GamepadLayout:
    """joydev indexes in Xbox order, resolved again on each hot-plug."""

    name: str = "generic"
    ps3: bool = False
    right_x: int = 3
    right_y: int = 4  # -1 when the pad does not report it
    triggers: tuple[int, int] = (2, 5)
    digital: bool = False
    faces: tuple[int, int, int, int] = (0, 1, 2, 3)  # south, east, spacewalk(west), flip(north)
    shoulders: tuple[int, int] = (4, 5)
    back_start: tuple[int, int] = (6, 7)
    l3: int = 9
    dpad_buttons: tuple[int, int, int, int] | None = None  # up, down, left, right button indices
    dpad_hat: tuple[int, int] | None = None  # (hat_x_axis, hat_y_axis)

    @staticmethod
    def _find_axis(axes: bytes, code: int, default: int | None = None) -> int | None:
        try:
            return axes.index(code)
        except ValueError:
            return default

    @staticmethod
    def _find_key(keys: array, code: int, default: int = -1) -> int:
        try:
            return keys.index(code)
        except ValueError:
            return default

    @classmethod
    def from_codes(cls, name: str, axes: bytes, keys: array) -> "_GamepadLayout":
        ps3 = "playstation(r)3" in name.lower() or "ps3" in name.lower() or "sixaxis" in name.lower()
        # Generic Bluetooth Sixaxis HID puts the right stick on Z/RZ. The two
        # pressure axes are absent, but L2/R2 are present as digital buttons.
        if ps3 and 3 not in axes:
            rx_idx = cls._find_axis(axes, 2, 2)
            assert rx_idx is not None
            return cls(
                name=name,
                ps3=True,
                right_x=rx_idx,
                right_y=axes.index(5) if 5 in axes else -1,
                triggers=(8, 9),
                digital=True,
                faces=(14, 13, 15, 12),
                shoulders=(10, 11),
                back_start=(0, 3),
                l3=1,
                dpad_buttons=(4, 6, 7, 5),
                dpad_hat=None,
            )

        # Linux ABS_RX, ABS_Z/RZ and BTN_TL2/TR2. hid-nintendo uses digital triggers.
        digital = 2 not in axes or 5 not in axes
        if digital:
            triggers = (cls._find_key(keys, 0x138, 8), cls._find_key(keys, 0x139, 9))
        else:
            t_l = cls._find_axis(axes, 2, 2)
            t_r = cls._find_axis(axes, 5, 5)
            triggers = (2 if t_l is None else t_l, 5 if t_r is None else t_r)
        west, north = (0x134, 0x133) if ps3 or digital else (0x133, 0x134)
        rx_idx = cls._find_axis(axes, 3, 2)
        assert rx_idx is not None
        d_up = cls._find_key(keys, 0x220, -1)
        d_dn = cls._find_key(keys, 0x221, -1)
        d_lt = cls._find_key(keys, 0x222, -1)
        d_rt = cls._find_key(keys, 0x223, -1)
        dpad_buttons = (d_up, d_dn, d_lt, d_rt) if min(d_up, d_dn, d_lt, d_rt) >= 0 else None
        hx = cls._find_axis(axes, 16, None)
        hy = cls._find_axis(axes, 17, None)
        dpad_hat = (hx, hy) if (hx is not None and hy is not None) else None
        return cls(
            name=name,
            ps3=ps3,
            right_x=rx_idx,
            right_y=axes.index(4) if 4 in axes else -1,
            triggers=triggers,
            digital=digital,
            faces=(
                cls._find_key(keys, 0x130, 0),
                cls._find_key(keys, 0x131, 1),
                cls._find_key(keys, west, 2),
                cls._find_key(keys, north, 3),
            ),
            shoulders=(cls._find_key(keys, 0x136, 4), cls._find_key(keys, 0x137, 5)),
            back_start=(cls._find_key(keys, 0x13A, 6), cls._find_key(keys, 0x13B, 7)),
            l3=cls._find_key(keys, 0x13D, -1),
            dpad_buttons=dpad_buttons,
            dpad_hat=dpad_hat,
        )

    @classmethod
    def read(cls, fd: int) -> "_GamepadLayout":
        import fcntl

        name = fcntl.ioctl(fd, 0x80806A13, bytes(128)).split(b"\0", 1)[0].decode(errors="replace")
        axes = fcntl.ioctl(fd, 0x80406A32, bytes(64))  # JSIOCGAXMAP
        keys = array("H", [0]) * 512
        fcntl.ioctl(fd, 0x84006A34, keys)  # JSIOCGBTNMAP
        return cls.from_codes(name, axes, keys)


class _Ps3HidrawTriggers:
    """Optional non-blocking analog L2/R2 pressure reader for generic Bluetooth Sixaxis HID."""

    _REPORT_LEN = 49
    _L2_BYTE = 18
    _R2_BYTE = 19
    _TIMEOUT_S = 0.30

    def __init__(self, fd: int):
        self._fd = fd
        self._sample: tuple[float, float, float] | None = None

    @classmethod
    def try_open(cls, js_device: str) -> "_Ps3HidrawTriggers | None":
        js_name = os.path.basename(js_device)
        hidraw_dir = f"/sys/class/input/{js_name}/device/device/hidraw"
        try:
            entries = sorted(e for e in os.listdir(hidraw_dir) if e.startswith("hidraw"))
            if not entries:
                return None
            fd = os.open(f"/dev/{entries[0]}", os.O_RDONLY | os.O_NONBLOCK)
            return cls(fd)
        except OSError:
            return None

    def read_triggers(self) -> tuple[float, float] | None:
        now = time.monotonic()
        for _ in range(32):
            try:
                raw = os.read(self._fd, 64)
            except BlockingIOError:
                break
            except OSError:
                self._sample = None
                return None
            if not raw:
                self._sample = None
                break
            if len(raw) == self._REPORT_LEN and raw[0] == 1:
                self._sample = (raw[self._L2_BYTE] / 255.0, raw[self._R2_BYTE] / 255.0, now)
        if self._sample is None or (now - self._sample[2]) > self._TIMEOUT_S:
            return None
        return self._sample[0], self._sample[1]

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


class GamepadInput:
    """Non-blocking Linux joystick (`/dev/input/js0`) mapper for Xbox / PS3 / Switch pads.

    Mapping when `stock_ground_drone_air=True` (default for hover tests):
      - On ground (`airborne=False`, matches stock WonderDuck `padd`):
          Left stick U/D -> forward/back (`vx_twist`)
          Left stick L/R -> lateral strafe (`vy_twist`)
          Right stick L/R -> turn left/right (`wz_twist`)
          D-pad -> fixed 0.15 m/s walk/strafe; West/East -> 0.50 rad/s turn
          R2 -> takeoff (when armed)
      - In air (`airborne=True`):
          R2 -> ascend (`up`), L2 -> descend (`down`)
          Left stick L/R -> yaw (`wz_twist`), Left stick U/D -> not used
          Right stick U/D -> forward/back (`vx_twist`), Right stick L/R -> lateral strafe (`strafe`)
          East (Circle/B) -> AutoLand
      - Always active:
          Select+Start (Back+Start) -> Arm/Disarm on ground
          L1+R1 (LB+RB) -> Immediate Emergency Stop
          Select+South (Back+Cross/A) -> Battery swap reset while disarmed
    """

    _JS_EVENT_FMT = "<IhBB"
    _JS_EVENT_SIZE = 8
    _JS_EVENT_BUTTON = 0x01
    _JS_EVENT_AXIS = 0x02
    _JS_EVENT_INIT = 0x80

    def __init__(
        self,
        device: str = DEFAULT_JOYSTICK_DEV,
        deadzone: float = 0.08,
        hover_only: bool = False,
        stock_ground_drone_air: bool = True,
    ):
        self.device = device
        self.deadzone = deadzone
        self.hover_only = bool(hover_only)
        self.stock_ground_drone_air = bool(stock_ground_drone_air)
        self._fd: int | None = None
        self._ps3_hidraw: _Ps3HidrawTriggers | None = None
        self.axes: dict[int, float] = {}
        self.buttons: dict[int, int] = {}
        self._prev_buttons: dict[int, int] = {}
        self.ever_connected = False
        self.disconnected = False
        self._wait_neutral_after_connect = False
        self._start_down_at: float | None = None
        self._start_chord_used = False
        self._start_rest_fired = False
        self._layout = _GamepadLayout()
        self._try_open()

    @property
    def connected(self) -> bool:
        return self._fd is not None

    @property
    def device_name(self) -> str:
        return self._layout.name if self._fd is not None else ""

    def _try_open(self) -> None:
        if self._fd is None and os.path.exists(self.device):
            try:
                self._fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
                self._layout = _GamepadLayout.read(self._fd)
                if self._layout.ps3 and self._layout.digital:
                    self._ps3_hidraw = _Ps3HidrawTriggers.try_open(self.device)
                self.ever_connected = True
                self.disconnected = False
                self._wait_neutral_after_connect = True
                self.axes.clear()
                self.buttons.clear()
                self._prev_buttons.clear()
                print(
                    f"[gamepad] Connected {self.device}: {self._layout.name!r} "
                    f"(ps3={self._layout.ps3}, digital_triggers={self._layout.digital}, "
                    f"hidraw_analog={self._ps3_hidraw is not None}, hover_only={self.hover_only})",
                    flush=True,
                )
            except (OSError, ValueError):
                self.close()

    def _axis(self, idx: int, default: float = 0.0) -> float:
        v = self.axes.get(idx, default)
        return 0.0 if abs(v) < self.deadzone else v

    def _btn(self, idx: int) -> bool:
        return idx >= 0 and bool(self.buttons.get(idx, 0))

    def _edge(self, btn: int) -> bool:
        return btn >= 0 and bool(self.buttons.get(btn, 0) and not self._prev_buttons.get(btn, 0))

    def _dpad(self) -> tuple[float, float]:
        """Return (forward, strafe_left) in {-1, 0, +1} from D-pad buttons or HAT axes."""
        layout = self._layout
        fwd = 0.0
        left = 0.0
        if layout.dpad_buttons is not None:
            du, dd, dl, dr = layout.dpad_buttons
            fwd = float(self._btn(du)) - float(self._btn(dd))
            left = float(self._btn(dl)) - float(self._btn(dr))
        elif layout.dpad_hat is not None:
            hx_i, hy_i = layout.dpad_hat
            hx = self.axes.get(hx_i, 0.0)
            hy = self.axes.get(hy_i, 0.0)
            fwd = 1.0 if hy < -0.5 else (-1.0 if hy > 0.5 else 0.0)
            left = 1.0 if hx < -0.5 else (-1.0 if hx > 0.5 else 0.0)
        return fwd, left

    def _drop_device(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._ps3_hidraw is not None:
            self._ps3_hidraw.close()
            self._ps3_hidraw = None
        self.axes.clear()
        self.buttons.clear()
        self._prev_buttons.clear()
        if self.ever_connected:
            self.disconnected = True

    def poll(self, airborne: bool = False) -> FlightCommandInput:
        if self._fd is None:
            self._try_open()
        self._prev_buttons = dict(self.buttons)
        if self._fd is not None:
            while True:
                try:
                    raw = os.read(self._fd, self._JS_EVENT_SIZE)
                except BlockingIOError:
                    break
                except OSError:
                    self._drop_device()
                    break
                if not raw:
                    self._drop_device()
                    break
                if len(raw) < self._JS_EVENT_SIZE:
                    break
                _ts, value, ev_type, number = struct.unpack(self._JS_EVENT_FMT, raw)
                is_init = bool(ev_type & self._JS_EVENT_INIT)
                ev_kind = ev_type & ~self._JS_EVENT_INIT
                if ev_kind == self._JS_EVENT_AXIS:
                    self.axes[number] = max(-1.0, min(1.0, value / 32767.0))
                elif ev_kind == self._JS_EVENT_BUTTON:
                    v = 1 if value else 0
                    self.buttons[number] = v
                    if is_init:
                        # Sync Linux JS_EVENT_INIT state without triggering a synthetic rising edge!
                        self._prev_buttons[number] = v

        layout = self._layout
        lx = self._axis(0)                  # Left=-1, Right=+1
        ly = -self._axis(1)                 # Up=+1, Down=-1
        rx = -self._axis(layout.right_x)    # Left=+1, Right=-1
        ry = -self._axis(layout.right_y)    # Up=+1, Down=-1
        if layout.digital:
            analog_tr = self._ps3_hidraw.read_triggers() if self._ps3_hidraw is not None else None
            if analog_tr is not None:
                lt, rt = analog_tr
            else:
                lt, rt = (float(self._btn(k)) for k in layout.triggers)
        else:
            lt, rt = (0.5 * (self.axes.get(i, -1.0) + 1.0) for i in layout.triggers)
        lb, rb = (self._btn(k) for k in layout.shoulders)
        back, start = (self._btn(k) for k in layout.back_start)
        south, east, west, north = layout.faces

        # After hot-plug/reconnect, hold neutral until pilot releases sticks/triggers/buttons (E-STOP still works!)
        if self._wait_neutral_after_connect:
            any_active = (
                abs(lx) > 0.05 or abs(ly) > 0.05 or abs(rx) > 0.05 or abs(ry) > 0.05
                or lt > 0.05 or rt > 0.05 or any(self.buttons.values())
            )
            if not any_active:
                self._wait_neutral_after_connect = False
            else:
                return FlightCommandInput(emergency_kill=(lb and rb))

        up_cmd = rt if rt > 0.05 else 0.0
        down_cmd = lt if lt > 0.05 else 0.0
        req_arm_toggle = start and back and any(self._edge(k) for k in layout.back_start)
        req_battery_swap = back and not start and self._edge(south)
        req_idle_spin = (not back) and (not start) and self._edge(south)
        emergency_kill = lb and rb

        # Stock padd Start-button gesture: short tap Start alone -> soft home & stand; hold 2.5s -> rest/limp.
        now_s = time.monotonic()
        req_start_stand = False
        req_rest_legs = False
        if start and back:
            self._start_chord_used = True
        if start and not back:
            if self._start_down_at is None:
                self._start_down_at = now_s
                self._start_rest_fired = False
            elif not self._start_chord_used and not self._start_rest_fired and (now_s - self._start_down_at) >= 2.5:
                req_rest_legs = True
                self._start_rest_fired = True
        else:
            if self._start_down_at is not None:
                held = now_s - self._start_down_at
                if not self._start_chord_used and not self._start_rest_fired and held < 1.5:
                    req_start_stand = True
                self._start_down_at = None
                self._start_rest_fired = False
            if not start and not back:
                self._start_chord_used = False

        if self.stock_ground_drone_air:
            if airborne:
                # Airborne mapping, American hand (Mode 2) with the throttle on the triggers:
                #   R2 = ascend, L2 = descend
                #   Left stick L/R = yaw left/right, Left stick U/D = not used
                #   Right stick U/D = forward/back, Right stick L/R = lateral strafe left/right
                vx_twist = 0.30 * ry
                vy_twist = 0.0
                wz_twist = -1.00 * lx
                strafe = rx
                req_autoland = self._edge(east)
            else:
                # Ground mapping (matches stock WonderDuck `padd`):
                #   Left stick U/D = forward/back, Left stick L/R = lateral strafe
                #   Right stick L/R = turn left/right
                #   D-pad = fixed 0.15 m/s walk/strafe; West/East = 0.50 rad/s turn
                vx_twist = 0.30 * ly
                vy_twist = -0.30 * lx
                wz_twist = 1.00 * rx
                dp_fwd, dp_left = self._dpad()
                if dp_fwd != 0.0:
                    vx_twist = 0.15 * dp_fwd
                if dp_left != 0.0:
                    vy_twist = 0.15 * dp_left
                if not back and not start:
                    turn_btn = float(self._btn(west)) - float(self._btn(east))
                    if turn_btn != 0.0:
                        wz_twist = 0.50 * turn_btn
                strafe = 0.0
                req_autoland = False
        else:
            vx_twist = 0.30 * ly
            vy_twist = 0.0
            wz_twist = 1.00 * rx
            strafe = -lx
            req_autoland = self._edge(east)

        if self.hover_only:
            boost = False
            berserk = False
            getup_held = False
            req_toggle_spacewalk = False
            req_flip = False
        else:
            boost = lb and not rb
            berserk = self._btn(layout.l3)
            getup_held = back and not start and self._btn(west)
            req_toggle_spacewalk = not back and self._edge(west)
            req_flip = self._edge(north)

        return FlightCommandInput(
            vx_twist=vx_twist,
            vy_twist=vy_twist,
            wz_twist=wz_twist,
            strafe=strafe,
            up=up_cmd,
            down=down_cmd,
            boost=boost,
            berserk=berserk,
            req_autoland=req_autoland,
            getup_held=getup_held,
            req_toggle_spacewalk=req_toggle_spacewalk,
            req_flip=req_flip,
            req_arm_toggle=req_arm_toggle,
            req_start_stand=req_start_stand,
            req_rest_legs=req_rest_legs,
            req_battery_swap=req_battery_swap,
            req_idle_spin=req_idle_spin,
            emergency_kill=emergency_kill,
        )

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._ps3_hidraw is not None:
            self._ps3_hidraw.close()
            self._ps3_hidraw = None
