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

_HX_TORQUE_ENABLE = 40
_HX_ACCELERATION = 41
_HX_GOAL_POSITION = 42
_HX_RUNNING_TIME = 44
_HX_GOAL_SPEED = 46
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

    def close(self) -> None:
        if self._fd >= 0:
            try:
                self.set_torque(False)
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
    req_battery_swap: bool = False      # Back + south face button, disarmed
    emergency_kill: bool = False        # Immediate software + hardware disarm
    head: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))


@dataclass(frozen=True)
class _GamepadLayout:
    """joydev indexes in Xbox order, resolved again on each hot-plug."""

    right_x: int = 3
    triggers: tuple[int, int] = (2, 5)
    digital: bool = False
    faces: tuple[int, int, int, int] = (0, 1, 2, 3)  # south, east, spacewalk, flip
    shoulders: tuple[int, int] = (4, 5)
    back_start: tuple[int, int] = (6, 7)
    l3: int = 9

    @classmethod
    def from_codes(cls, name: str, axes: bytes, keys: array) -> "_GamepadLayout":
        ps3 = "playstation(r)3" in name.lower() or "ps3" in name.lower()
        # Generic Bluetooth Sixaxis HID puts the right stick on Z/RZ. The two
        # pressure axes are absent, but L2/R2 are present as digital buttons.
        if ps3 and 3 not in axes:
            return cls(axes.index(2), (8, 9), True, (14, 13, 15, 12), (10, 11), (0, 3), 1)

        # Linux ABS_RX, ABS_Z/RZ and BTN_TL2/TR2. hid-nintendo uses digital triggers.
        digital = 2 not in axes or 5 not in axes
        triggers = (keys.index(0x138), keys.index(0x139)) if digital else (axes.index(2), axes.index(5))
        west, north = (0x134, 0x133) if ps3 or digital else (0x133, 0x134)
        return cls(
            axes.index(3), triggers, digital,
            (keys.index(0x130), keys.index(0x131), keys.index(west), keys.index(north)),
            (keys.index(0x136), keys.index(0x137)),
            (keys.index(0x13A), keys.index(0x13B)),
            keys.index(0x13D),
        )

    @classmethod
    def read(cls, fd: int) -> "_GamepadLayout":
        import fcntl

        name = fcntl.ioctl(fd, 0x80806A13, bytes(128)).split(b"\0", 1)[0].decode(errors="replace")
        axes = fcntl.ioctl(fd, 0x80406A32, bytes(64))  # JSIOCGAXMAP
        keys = array("H", [0]) * 512
        fcntl.ioctl(fd, 0x84006A34, keys)  # JSIOCGBTNMAP
        return cls.from_codes(name, axes, keys)


class GamepadInput:
    """Non-blocking Linux joystick (`/dev/input/js0`) mapper for Xbox / PS3 / Switch pads."""

    _JS_EVENT_FMT = "<IhBB"
    _JS_EVENT_SIZE = 8
    _JS_EVENT_BUTTON = 0x01
    _JS_EVENT_AXIS = 0x02
    _JS_EVENT_INIT = 0x80

    def __init__(self, device: str = DEFAULT_JOYSTICK_DEV, deadzone: float = 0.08):
        self.device = device
        self.deadzone = deadzone
        self._fd: int | None = None
        self.axes: dict[int, float] = {}
        self.buttons: dict[int, int] = {}
        self._prev_buttons: dict[int, int] = {}
        self.ever_connected = False
        self.disconnected = False
        self._wait_neutral_after_connect = False
        self._layout = _GamepadLayout()
        self._try_open()

    @property
    def connected(self) -> bool:
        return self._fd is not None

    def _try_open(self) -> None:
        if self._fd is None and os.path.exists(self.device):
            try:
                self._fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
                self._layout = _GamepadLayout.read(self._fd)
                self.ever_connected = True
                self.disconnected = False
                self._wait_neutral_after_connect = True
                self.axes.clear()
                self.buttons.clear()
                self._prev_buttons.clear()
            except (OSError, ValueError):
                self.close()

    def _axis(self, idx: int, default: float = 0.0) -> float:
        v = self.axes.get(idx, default)
        return 0.0 if abs(v) < self.deadzone else v

    def _edge(self, btn: int) -> bool:
        return bool(self.buttons.get(btn, 0) and not self._prev_buttons.get(btn, 0))

    def poll(self) -> FlightCommandInput:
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
                    os.close(self._fd)
                    self._fd = None
                    self.axes.clear()
                    self.buttons.clear()
                    self._prev_buttons.clear()
                    if self.ever_connected:
                        self.disconnected = True
                    break
                if not raw:
                    os.close(self._fd)
                    self._fd = None
                    self.axes.clear()
                    self.buttons.clear()
                    self._prev_buttons.clear()
                    if self.ever_connected:
                        self.disconnected = True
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
        lx = self._axis(0)
        ly = -self._axis(1)
        rx = -self._axis(layout.right_x)
        if layout.digital:
            lt, rt = (float(self.buttons.get(k, 0)) for k in layout.triggers)
        else:
            lt, rt = (0.5 * (self.axes.get(i, -1.0) + 1.0) for i in layout.triggers)
        lb, rb = (bool(self.buttons.get(k, 0)) for k in layout.shoulders)
        back, start = (bool(self.buttons.get(k, 0)) for k in layout.back_start)
        south, east, walk, flip = layout.faces

        # After hot-plug/reconnect, hold neutral until pilot releases sticks/triggers/buttons (E-STOP still works!)
        if self._wait_neutral_after_connect:
            any_active = (
                abs(lx) > 0.05 or abs(ly) > 0.05 or abs(rx) > 0.05
                or lt > 0.05 or rt > 0.05 or any(self.buttons.values())
            )
            if not any_active:
                self._wait_neutral_after_connect = False
            else:
                return FlightCommandInput(emergency_kill=(lb and rb))

        return FlightCommandInput(
            vx_twist=0.30 * ly,
            vy_twist=0.0,
            wz_twist=1.00 * rx,
            strafe=-lx,
            up=rt if rt > 0.05 else 0.0,
            down=lt if lt > 0.05 else 0.0,
            boost=lb and not rb,
            berserk=bool(self.buttons.get(layout.l3, 0)),
            req_autoland=self._edge(east),
            getup_held=back and not start and bool(self.buttons.get(walk, 0)),
            req_toggle_spacewalk=not back and self._edge(walk),
            req_flip=self._edge(flip),
            req_arm_toggle=start and back and any(self._edge(k) for k in layout.back_start),
            req_battery_swap=back and not start and self._edge(south),
            emergency_kill=(lb and rb),
        )

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
