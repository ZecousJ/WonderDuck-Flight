"""Bidirectional Protocol v3 driver for WonderDuck MicoAir405v2 Flight Node (USB-C CDC primary + I2C fallback).

Wire protocol matches `firmware/micoair405v2_flight_node/protocol_v3.h` bit-for-bit:
  - Command frame (host -> F405): 12 bytes, magic 0x33, CRC8 poly 0x07
  - Telemetry frame (F405 -> host): 32 bytes, magic 0xD3, version 0x03, CRC8 poly 0x07
  - USB-C CDC framing:
      Command: [0xAA, 0x55] + 12-byte v3 command
      Poll:    [0xAA, 0x55, 0xD3, 0x5A] -> reply [0xAA, 0x55] + 32-byte v3 telemetry

Uses only Python stdlib (`termios`/`select` for USB-C CDC, `I2C_RDWR` ioctl for legacy I2C)
so it runs on RK3566/RK3588 with zero third-party dependencies, and provides
`MockPicoTransport` for offline HIL & unit testing.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from enum import IntEnum
import errno
import glob
import json
import math
import os
from pathlib import Path
import select
import struct
import termios
import time
from typing import Protocol

from .constants import CRIT_VBAT_V, LOW_VBAT_V


I2C_ADDR_DEFAULT = 0x32
CMD_MAGIC_V3 = 0x33
TLM_MAGIC = 0xD3
TLM_MAGIC_V4 = 0xD4
PROTO_VERSION_V3 = 3
PROTO_VERSION_V4 = 4
CMD_LEN_V3 = 12
TLM_LEN_V3 = 32
TLM_LEN_V4 = 36
SERVO_ANGLE_UNKNOWN = -32768
MAX_TILT_NEUTRAL_OFFSET_DEG = 15.0

USB_SYNC = b"\xAA\x55"
USB_POLL_FRAME = b"\xAA\x55\xD3\x5A"
USB_POLL_FRAME_V4 = b"\xAA\x55\xD4\x5A"
STM32_USB_VID = "0483"


def clamp_tilt_neutral_deg(deg: float) -> float:
    return max(-MAX_TILT_NEUTRAL_OFFSET_DEG, min(MAX_TILT_NEUTRAL_OFFSET_DEG, float(deg)))


def load_servo_neutral_deg(path: str | Path | None) -> tuple[float, float]:
    if not path:
        return 0.0, 0.0
    p = Path(path)
    if not p.is_file():
        return 0.0, 0.0
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return 0.0, 0.0
    return (
        clamp_tilt_neutral_deg(float(data.get("tilt_l_offset_deg", 0.0))),
        clamp_tilt_neutral_deg(float(data.get("tilt_r_offset_deg", 0.0))),
    )


def save_servo_neutral_deg(path: str | Path, left_deg: float, right_deg: float) -> None:
    p = Path(path)
    payload = {
        "tilt_l_offset_deg": round(clamp_tilt_neutral_deg(left_deg), 2),
        "tilt_r_offset_deg": round(clamp_tilt_neutral_deg(right_deg), 2),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)

_I2C_RDWR = 0x0707
_I2C_M_RD = 0x0001


class PicoMode(IntEnum):
    BENCH_SAFE = 0
    BENCH_CALIB = 1
    FLIGHT = 2


class PicoPhase(IntEnum):
    LOCKED = 0
    IDLE = 1
    ARMING = 2
    ACTIVE = 3
    FAILSAFE = 4


class PicoFault(IntEnum):
    OK = 0
    PHYSICAL = 1
    TIMEOUT = 2
    PACKET = 3
    SEQUENCE = 4
    RANGE = 5
    SENSOR = 6


def crc8(data: bytes | bytearray) -> int:
    c = 0
    for v in data:
        c ^= v
        for _ in range(8):
            c = ((c << 1) ^ (0x07 if (c & 0x80) else 0)) & 0xFF
    return c


@dataclass(frozen=True)
class PicoTelemetry:
    version: int
    seq: int
    mode: PicoMode
    phase: PicoPhase
    fault: PicoFault
    imu_ok: bool
    tof_valid: bool
    flow_valid: bool
    servo_l_ok: bool
    servo_r_ok: bool
    interlock_closed: bool
    vbat_low: bool
    vbat_crit: bool
    vbat_v: float
    tof_m: float
    flow_vx_cms_at_1m: float
    flow_vy_cms_at_1m: float
    flow_quality: int
    gyro_rad_s: tuple[float, float, float]
    accel_mps2: tuple[float, float, float]
    tilt_l_rad: float | None
    tilt_r_rad: float | None
    rx_time_s: float
    bench_only: bool = False
    baro_ok: bool = False
    baro_alt_m: float = 0.0

    @property
    def flight_in_progress(self) -> bool:
        return self.mode == PicoMode.FLIGHT and self.phase in (PicoPhase.ACTIVE, PicoPhase.FAILSAFE)


def encode_throttle_cap_code(max_throttle_frac: float) -> int:
    """Encode dynamic host throttle ceiling into Protocol v3 flags[7:4] (0=default, 1..15=250..950 pm).

    Rounds DOWN to the nearest 50 permille step so the F405 inner loop NEVER exceeds the host cap.
    """
    pm = int(math.floor(max(0.0, min(1.0, float(max_throttle_frac))) * 1000.0 + 1e-9))
    if pm >= 1000:
        return 0
    if pm < 250:
        return 1
    code = (pm - 200) // 50
    return max(1, min(15, int(code)))


def decode_throttle_cap_pm(flags: int, mode_max_pm: int) -> int:
    code = (int(flags) >> 4) & 0x0F
    if code == 0:
        return mode_max_pm
    return min(mode_max_pm, 200 + code * 50)


def quantize_flight_throttle_cap(max_throttle_frac: float) -> float:
    """Return the exact flight throttle ceiling (0.25..0.95) that F405 firmware will enforce.

    Matches Protocol v3 flags[7:4] 50-permille downward quantization so host thrust budgets,
    SpoolObserver, and UI display NEVER disagree with the real STM32 inner-loop ceiling.
    """
    code = encode_throttle_cap_code(max(0.25, min(0.95, float(max_throttle_frac))))
    return decode_throttle_cap_pm(code << 4, 950) / 1000.0


def pack_cmd_v3(
    seq: int,
    enable: bool,
    mode: PicoMode,
    thr_l_pm: int,
    thr_r_pm: int,
    tilt_l_ddeg: int,
    tilt_r_ddeg: int,
    idle_servo_torque: bool = False,
    throttle_cap_code: int = 0,
) -> bytes:
    flags = (
        (1 if enable else 0)
        | ((int(mode) & 0x03) << 1)
        | (0x08 if idle_servo_torque else 0)
        | ((int(throttle_cap_code) & 0x0F) << 4)
    )
    tl = max(0, min(1000, int(thr_l_pm)))
    tr = max(0, min(1000, int(thr_r_pm)))
    al = max(-900, min(900, int(tilt_l_ddeg)))
    ar = max(-900, min(900, int(tilt_r_ddeg)))
    body = struct.pack("<BBBHHhh", CMD_MAGIC_V3, seq & 0xFF, flags, tl, tr, al, ar)
    return body + bytes((crc8(body),))


def unpack_tlm_v3(buf: bytes, rx_time_s: float = 0.0) -> PicoTelemetry:
    is_v4 = len(buf) == TLM_LEN_V4 and buf[0] == TLM_MAGIC_V4 and buf[1] == PROTO_VERSION_V4
    is_v3 = len(buf) == TLM_LEN_V3 and buf[0] == TLM_MAGIC and buf[1] == PROTO_VERSION_V3
    if not (is_v3 or is_v4):
        raise ValueError(
            f"Unexpected telemetry frame: len={len(buf)} magic=0x{buf[0]:02x} ver={buf[1]}"
            if len(buf) >= 2
            else f"Expected {TLM_LEN_V3} or {TLM_LEN_V4} telemetry bytes, got {len(buf)}"
        )
    if crc8(buf[:-1]) != buf[-1]:
        raise ValueError("Telemetry CRC8 mismatch")

    (
        _magic,
        ver,
        seq,
        state,
        sflags,
        fault,
        vbat_mv,
        tof_mm,
        flow_vx,
        flow_vy,
        flow_q,
        gx_dd,
        gy_dd,
        gz_dd,
        ax_mg,
        ay_mg,
        az_mg,
        sl_dd,
        sr_dd,
    ) = struct.unpack_from("<BBBBBBHHhhBhhhhhhhh", buf, 0)

    baro_ok = False
    baro_alt_m = 0.0
    if is_v4:
        baro_mm, ext_flags, _res = struct.unpack_from("<hBB", buf, 31)
        baro_ok = bool(ext_flags & 0x01)
        baro_alt_m = baro_mm * 1e-3

    ddeg_to_rad = math.pi / 1800.0
    mg_to_mps2 = 9.80665e-3
    return PicoTelemetry(
        version=ver,
        seq=seq,
        mode=PicoMode((state >> 4) & 0x07),
        bench_only=bool(state & 0x80),
        phase=PicoPhase(state & 0x0F),
        fault=PicoFault(fault),
        imu_ok=bool(sflags & 0x01),
        tof_valid=bool(sflags & 0x02),
        flow_valid=bool(sflags & 0x04),
        servo_l_ok=bool(sflags & 0x08),
        servo_r_ok=bool(sflags & 0x10),
        interlock_closed=bool(sflags & 0x20),
        vbat_low=bool(sflags & 0x40),
        vbat_crit=bool(sflags & 0x80),
        vbat_v=vbat_mv * 1e-3,
        tof_m=tof_mm * 1e-3,
        flow_vx_cms_at_1m=float(flow_vx),
        flow_vy_cms_at_1m=float(flow_vy),
        flow_quality=flow_q,
        gyro_rad_s=(gx_dd * ddeg_to_rad, gy_dd * ddeg_to_rad, gz_dd * ddeg_to_rad),
        accel_mps2=(ax_mg * mg_to_mps2, ay_mg * mg_to_mps2, az_mg * mg_to_mps2),
        tilt_l_rad=None if sl_dd == SERVO_ANGLE_UNKNOWN else sl_dd * ddeg_to_rad,
        tilt_r_rad=None if sr_dd == SERVO_ANGLE_UNKNOWN else sr_dd * ddeg_to_rad,
        rx_time_s=rx_time_s,
        baro_ok=baro_ok,
        baro_alt_m=baro_alt_m,
    )


class I2CTransport(Protocol):
    def write(self, addr: int, data: bytes) -> None: ...
    def read(self, addr: int, length: int) -> bytes: ...
    def close(self) -> None: ...


class _I2CMsg(ctypes.Structure):
    _fields_ = [
        ("addr", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("len", ctypes.c_uint16),
        ("buf", ctypes.POINTER(ctypes.c_uint8)),
    ]


class _I2CRdwrData(ctypes.Structure):
    _fields_ = [
        ("msgs", ctypes.POINTER(_I2CMsg)),
        ("nmsgs", ctypes.c_uint32),
    ]


class I2CBusLock:
    """Process-level exclusive advisory lock (fcntl.flock) for one /dev/i2c-N bus.

    Prevents CLI `wonderduck_flight run` and `wonderduck_flight web` (or duplicate instances)
    from writing conflicting commands / IDLE frames to the same MicoAir405v2 flight controller.
    """

    def __init__(self, bus_num: int, lock_dir: str = "/tmp") -> None:
        self.bus_num = int(bus_num)
        self.lock_path = os.path.join(lock_dir, f"wonderduck_fc_i2c_{self.bus_num}.lock")
        self._fd = -1

    def acquire(self) -> None:
        import fcntl

        if self._fd >= 0:
            return
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise RuntimeError(
                f"Another WonderDuck flight process already holds /dev/i2c-{self.bus_num} "
                f"(lock: {self.lock_path}). Stop wonderduck-flight / wonderduck-flight-web first."
            ) from exc
        try:
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        except OSError:
            pass
        self._fd = fd

    def release(self) -> None:
        if self._fd >= 0:
            try:
                import fcntl

                fcntl.flock(self._fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


class LinuxI2CTransport:
    """Zero-dependency Linux /dev/i2c-N transport using I2C_RDWR ioctl with exclusive flock mutex."""

    def __init__(self, bus_num: int, lock_dir: str = "/tmp", exclusive: bool = True):
        self.bus_num = int(bus_num)
        self.path = f"/dev/i2c-{self.bus_num}"
        self._lock: I2CBusLock | None = I2CBusLock(self.bus_num, lock_dir=lock_dir) if exclusive else None
        if self._lock is not None:
            self._lock.acquire()
        try:
            self._fd = os.open(self.path, os.O_RDWR)
        except Exception:
            if self._lock is not None:
                self._lock.release()
            raise

    def write(self, addr: int, data: bytes) -> None:
        import fcntl

        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        msg = _I2CMsg(addr=addr, flags=0, len=len(data), buf=buf)
        ioctl_data = _I2CRdwrData(msgs=ctypes.pointer(msg), nmsgs=1)
        fcntl.ioctl(self._fd, _I2C_RDWR, ioctl_data)

    def read(self, addr: int, length: int) -> bytes:
        import fcntl

        buf = (ctypes.c_uint8 * length)()
        msg = _I2CMsg(addr=addr, flags=_I2C_M_RD, len=length, buf=buf)
        ioctl_data = _I2CRdwrData(msgs=ctypes.pointer(msg), nmsgs=1)
        fcntl.ioctl(self._fd, _I2C_RDWR, ioctl_data)
        return bytes(buf)

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        if self._lock is not None:
            self._lock.release()


class DeviceLock:
    """Process-level exclusive advisory lock (fcntl.flock) for a USB-C CDC or serial port."""

    def __init__(self, key: str, desc: str = "", lock_dir: str = "/tmp") -> None:
        safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in key)
        self.desc = desc or key
        self.lock_path = os.path.join(lock_dir, f"wonderduck_fc_{safe}.lock")
        self._fd = -1

    def acquire(self) -> None:
        import fcntl

        if self._fd >= 0:
            return
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise RuntimeError(
                f"Another WonderDuck flight process already holds {self.desc} "
                f"(lock: {self.lock_path}). Stop wonderduck-flight / wonderduck-flight-web first."
            ) from exc
        try:
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        except OSError:
            pass
        self._fd = fd

    def release(self) -> None:
        if self._fd >= 0:
            try:
                import fcntl

                fcntl.flock(self._fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


def resolve_fc_usb_port(port: str = "auto") -> str:
    """Resolve MicoAir405v2 USB-C CDC device path on Linux (RK3566) or macOS."""
    if port and port != "auto":
        return port

    # 1. Prefer deterministic /dev/serial/by-id/* entries for STM32F405 / MicoAir
    by_id = sorted(glob.glob("/dev/serial/by-id/*"))
    for cand in by_id:
        low = cand.lower()
        if any(tok in low for tok in ("stm", "stmicro", "0483", "micoair", "f405", "wonderduck")):
            return os.path.realpath(cand)

    # 2. Match Linux sysfs USB Vendor ID 0x0483 (STMicroelectronics) on /dev/ttyACM*
    for tty_sys in sorted(glob.glob("/sys/class/tty/ttyACM*")):
        vid_path = Path(tty_sys) / "device" / ".." / "idVendor"
        try:
            if vid_path.read_text(encoding="ascii", errors="ignore").strip().lower() == STM32_USB_VID:
                dev = f"/dev/{Path(tty_sys).name}"
                if os.path.exists(dev):
                    return dev
        except OSError:
            continue

    # 3. Fallback to first available /dev/ttyACM* (Linux) or /dev/cu.usbmodem* (macOS)
    for pattern in ("/dev/ttyACM*", "/dev/cu.usbmodem*"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        "No MicoAir405v2 USB-C CDC device found (/dev/ttyACM* or /dev/cu.usbmodem*). "
        "Check RK3566 USB 3.0 Host Type-C -> VBUS-isolated C-to-C cable -> MicoAir405v2 rear USB-C."
    )


class LinuxUsbCdcTransport:
    """Zero-dependency USB-C CDC transport for MicoAir405v2 Protocol v3 (RK3566 & macOS)."""

    def __init__(
        self,
        port: str = "auto",
        baud: int = 115200,
        timeout_s: float = 0.05,
        lock_dir: str = "/tmp",
        exclusive: bool = True,
    ) -> None:
        self.path = resolve_fc_usb_port(port)
        self.baud = int(baud)
        self.timeout_s = max(0.01, float(timeout_s))
        real_key = f"usb_{os.path.basename(os.path.realpath(self.path))}"
        self._lock: DeviceLock | None = DeviceLock(real_key, desc=self.path, lock_dir=lock_dir) if exclusive else None
        if self._lock is not None:
            self._lock.acquire()
        self._fd = -1
        try:
            self._fd = os.open(self.path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            self._configure_raw()
            self._flush_input()
        except Exception:
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1
            if self._lock is not None:
                self._lock.release()
            raise

    def _configure_raw(self) -> None:
        try:
            attrs = termios.tcgetattr(self._fd)
        except termios.error:
            return
        # Raw 8N1, no echo, no flow control, no canonical line buffering, no HUPCL reset
        attrs[0] &= ~(
            termios.IGNBRK | termios.BRKINT | termios.PARMRK | termios.ISTRIP
            | termios.INLCR | termios.IGNCR | termios.ICRNL | termios.IXON
            | termios.IXOFF | termios.IXANY
        )
        attrs[1] &= ~termios.OPOST
        attrs[2] &= ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.HUPCL)
        attrs[2] |= termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] &= ~(termios.ECHO | termios.ECHONL | termios.ICANON | termios.ISIG | termios.IEXTEN)
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        speed = getattr(termios, f"B{self.baud}", termios.B115200)
        attrs[4] = speed
        attrs[5] = speed
        try:
            termios.tcsetattr(self._fd, termios.TCSANOW, attrs)
        except termios.error:
            pass

    def _flush_input(self) -> None:
        try:
            termios.tcflush(self._fd, termios.TCIFLUSH)
        except termios.error:
            pass
        # Also drain any unread bytes in non-TTY/PTY buffers
        while True:
            try:
                chunk = os.read(self._fd, 512)
                if not chunk:
                    break
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                raise

    def _write_all(self, payload: bytes) -> None:
        view = memoryview(payload)
        sent = 0
        deadline = time.monotonic() + self.timeout_s
        while sent < len(view):
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise OSError(f"USB CDC write timeout on {self.path}")
            _, wfds, _ = select.select([], [self._fd], [], remaining)
            if not wfds:
                raise OSError(f"USB CDC write timeout on {self.path}")
            try:
                n = os.write(self._fd, view[sent:])
            except BlockingIOError:
                continue
            if n <= 0:
                raise OSError(f"USB CDC short write on {self.path}")
            sent += n

    def write(self, addr: int, data: bytes) -> None:
        del addr
        self._write_all(USB_SYNC + data)

    def read(self, addr: int, length: int) -> bytes:
        del addr
        poll = USB_POLL_FRAME_V4 if length == TLM_LEN_V4 else USB_POLL_FRAME
        self._flush_input()
        self._write_all(poll)
        buf = bytearray()
        deadline = time.monotonic() + self.timeout_s
        need_total = len(USB_SYNC) + length
        while True:
            # Scan buffer for valid synced telemetry frame
            search_from = 0
            while True:
                idx = buf.find(USB_SYNC, search_from)
                if idx < 0:
                    if len(buf) > 1:
                        del buf[:-1]
                    break
                if len(buf) - idx < need_total:
                    if idx > 0:
                        del buf[:idx]
                    break
                cand = bytes(buf[idx + 2 : idx + need_total])
                if length == TLM_LEN_V4:
                    if cand[0] == TLM_MAGIC_V4 and cand[1] == PROTO_VERSION_V4 and crc8(cand[:-1]) == cand[-1]:
                        return cand
                    search_from = idx + 1
                elif length == TLM_LEN_V3:
                    if cand[0] == TLM_MAGIC and cand[1] == PROTO_VERSION_V3 and crc8(cand[:-1]) == cand[-1]:
                        return cand
                    search_from = idx + 1
                else:
                    return cand

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise OSError(f"USB CDC telemetry timeout on {self.path} (rx={len(buf)}B)")
            rfds, _, _ = select.select([self._fd], [], [], remaining)
            if not rfds:
                raise OSError(f"USB CDC telemetry timeout on {self.path} (rx={len(buf)}B)")
            try:
                chunk = os.read(self._fd, 256)
            except BlockingIOError:
                continue
            if not chunk:
                raise OSError(f"USB CDC disconnected on {self.path}")
            buf.extend(chunk)

    def send_ascii_command(self, line: str) -> None:
        self._write_all(f"{line.strip()}\n".encode("ascii"))

    def send_ascii_and_wait(self, line: str, prefix: str, timeout_s: float = 0.5) -> str:
        self._flush_input()
        self._write_all(f"{line.strip()}\n".encode("ascii"))
        buf = bytearray()
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        prefix_b = prefix.encode("ascii")
        while True:
            idx = buf.find(prefix_b)
            if idx >= 0:
                nl = buf.find(b"\n", idx)
                if nl >= 0:
                    return bytes(buf[idx:nl]).decode("ascii", errors="ignore").strip()
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise OSError(f"ASCII reply timeout for {line!r} (rx={bytes(buf).decode('ascii', errors='ignore')!r})")
            rfds, _, _ = select.select([self._fd], [], [], remaining)
            if not rfds:
                raise OSError(f"ASCII reply timeout for {line!r} (rx={bytes(buf).decode('ascii', errors='ignore')!r})")
            try:
                chunk = os.read(self._fd, 256)
            except BlockingIOError:
                continue
            if not chunk:
                raise OSError(f"USB CDC disconnected on {self.path}")
            buf.extend(chunk)

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1
        if self._lock is not None:
            self._lock.release()


FlightTransport = I2CTransport


class MockPicoTransport:
    """In-memory simulation of the F405 v3 protocol for offline tests."""

    def __init__(self):
        self.phase = PicoPhase.LOCKED
        self.mode = PicoMode.BENCH_SAFE
        self.fault = PicoFault.OK
        self.seq = 0
        self.arming_since = 0.0
        self.last_rx = 0.0
        self.interlock_closed = True
        self.imu_ok = True
        self.baro_ok = False
        self.baro_alt_mm = 0
        self.vbat_mv = 22200
        self.tof_mm = 112
        self.flow_vx = 0
        self.flow_vy = 0
        self.flow_q = 180
        self.gyro_ddeg = [0, 0, 0]
        self.accel_mg = [0, 0, 1000]
        self.thr_l_pm = 0
        self.thr_r_pm = 0
        self.tilt_l_ddeg = 0
        self.tilt_r_ddeg = 0
        self.host_throttle_cap_pm = 200
        self.now_fn = time.monotonic
        self.idle_timeout_s = 0.25
        self.failsafe_timeout_s = 0.15

    def _lock(self, fault: PicoFault) -> None:
        self.phase = PicoPhase.LOCKED
        self.fault = fault
        self.mode = PicoMode.BENCH_SAFE
        self.thr_l_pm = self.thr_r_pm = 0
        self.tilt_l_ddeg = self.tilt_r_ddeg = 0

    def _check_timeout(self, now: float) -> None:
        if self.phase == PicoPhase.LOCKED or self.last_rx <= 0.0:
            return
        elapsed = now - self.last_rx
        if self.mode == PicoMode.FLIGHT and self.phase in (PicoPhase.ACTIVE, PicoPhase.FAILSAFE):
            if elapsed >= self.failsafe_timeout_s:
                if (self.thr_l_pm == 0 and self.thr_r_pm == 0) or elapsed >= self.failsafe_timeout_s + 5.0:
                    self._lock(PicoFault.TIMEOUT)
                else:
                    self.phase = PicoPhase.FAILSAFE
                    self.fault = PicoFault.TIMEOUT
        elif elapsed >= self.idle_timeout_s:
            self._lock(PicoFault.TIMEOUT)

    def write(self, addr: int, data: bytes) -> None:
        assert addr == I2C_ADDR_DEFAULT
        now = self.now_fn()
        self._check_timeout(now)
        if not self.interlock_closed:
            self._lock(PicoFault.PHYSICAL)
            return
        if not self.imu_ok:
            self._lock(PicoFault.SENSOR)
            return
        if len(data) != CMD_LEN_V3 or data[0] != CMD_MAGIC_V3 or crc8(data[:11]) != data[11]:
            return  # Drop corrupt frame silently, hold last valid command (#16)
        _, pkt_seq, flags, tl, tr, al, ar = struct.unpack_from("<BBBHHhh", data, 0)
        enable = bool(flags & 0x01)
        req_mode_raw = (flags >> 1) & 0x03
        if req_mode_raw > int(PicoMode.FLIGHT):
            return
        req_mode = PicoMode(req_mode_raw)
        neutral = tl == 0 and tr == 0 and al == 0 and ar == 0
        if req_mode == PicoMode.BENCH_SAFE and (tl or tr):
            self._lock(PicoFault.RANGE)
            return
        mode_max = 0 if req_mode == PicoMode.BENCH_SAFE else (1000 if req_mode == PicoMode.BENCH_CALIB else 950)
        cap_pm = decode_throttle_cap_pm(flags, mode_max)
        if not enable and neutral:
            self._lock(PicoFault.OK)
            self.phase = PicoPhase.IDLE
            self.mode = req_mode
            self.host_throttle_cap_pm = cap_pm
            self.seq = pkt_seq
            self.last_rx = now
            return
        if self.phase == PicoPhase.LOCKED:
            return
        seq_delta = (pkt_seq - self.seq) & 0xFF
        if seq_delta == 0:
            return
        if seq_delta > 16:
            return  # Out-of-window stale sequence: drop without locking (#17)
        if not enable or req_mode != self.mode:
            return
        max_thr = cap_pm
        max_tilt = 750
        if tl > max_thr or tr > max_thr or abs(al) > max_tilt or abs(ar) > max_tilt:
            if self.phase in (PicoPhase.ACTIVE, PicoPhase.FAILSAFE):
                tl = min(tl, max_thr)
                tr = min(tr, max_thr)
                al = max(-max_tilt, min(max_tilt, al))
                ar = max(-max_tilt, min(max_tilt, ar))
            else:
                self._lock(PicoFault.RANGE)
                return
        if self.phase in (PicoPhase.IDLE, PicoPhase.ARMING) and not neutral:
            self._lock(PicoFault.RANGE)
            return
        self.last_rx = now
        self.seq = pkt_seq
        self.host_throttle_cap_pm = cap_pm
        if self.phase == PicoPhase.IDLE:
            self.phase = PicoPhase.ARMING
            self.arming_since = now
        elif self.phase == PicoPhase.ARMING and (now - self.arming_since) >= 2.0:
            self.phase = PicoPhase.ACTIVE
        elif self.phase == PicoPhase.FAILSAFE:
            self.phase = PicoPhase.ACTIVE
            self.fault = PicoFault.OK
        self.thr_l_pm, self.thr_r_pm = tl, tr
        self.tilt_l_ddeg, self.tilt_r_ddeg = al, ar

    def read(self, addr: int, length: int) -> bytes:
        assert addr == I2C_ADDR_DEFAULT and length in (TLM_LEN_V3, TLM_LEN_V4)
        self._check_timeout(self.now_fn())
        state = (int(self.mode) << 4) | int(self.phase)
        vbat_low = 6000 <= self.vbat_mv < LOW_VBAT_V * 1000
        vbat_crit = 6000 <= self.vbat_mv < CRIT_VBAT_V * 1000
        sflags = (
            (0x01 if self.imu_ok else 0)
            | (0x02 if self.tof_mm >= 10 else 0)
            | (0x04 if self.flow_q >= 30 else 0)
            | 0x08
            | 0x10
            | (0x20 if self.interlock_closed else 0)
            | (0x40 if vbat_low else 0)
            | (0x80 if vbat_crit else 0)
        )
        magic = TLM_MAGIC_V4 if length == TLM_LEN_V4 else TLM_MAGIC
        ver = PROTO_VERSION_V4 if length == TLM_LEN_V4 else PROTO_VERSION_V3
        body = struct.pack(
            "<BBBBBBHHhhBhhhhhhhh",
            magic,
            ver,
            self.seq,
            state,
            sflags,
            int(self.fault),
            self.vbat_mv,
            self.tof_mm,
            self.flow_vx,
            self.flow_vy,
            self.flow_q,
            self.gyro_ddeg[0],
            self.gyro_ddeg[1],
            self.gyro_ddeg[2],
            self.accel_mg[0],
            self.accel_mg[1],
            self.accel_mg[2],
            self.tilt_l_ddeg,
            self.tilt_r_ddeg,
        )
        if length == TLM_LEN_V4:
            baro_mm = max(-32000, min(32000, int(self.baro_alt_mm)))
            body += struct.pack("<hBB", baro_mm, 0x01 if self.baro_ok else 0x00, 0)
        return body + bytes((crc8(body),))

    def send_ascii_and_wait(self, line: str, prefix: str, timeout_s: float = 0.5) -> str:
        del prefix, timeout_s
        parts = line.strip().split()
        if len(parts) == 2 and parts[0] == "HXZERO":
            sid = int(parts[1])
            if sid == 21:
                self.tilt_l_ddeg = 0
            elif sid == 22:
                self.tilt_r_ddeg = 0
            return f"[HXZERO] id={sid} present=2048 (ok=1)"
        if len(parts) == 2 and parts[0] == "HXUNZERO":
            sid = int(parts[1])
            return f"[HXUNZERO] id={sid} present=2048 (ok=1)"
        if len(parts) == 4 and parts[0] == "MOTORBUMP":
            side, pct, dur = parts[1].upper(), int(parts[2]), int(parts[3])
            if side not in ("L", "R") or not (1 <= pct <= 15) or not (100 <= dur <= 2000):
                return "[MOTORBUMP] out of range (ok=0)"
            self.last_motor_bump = (side, pct, dur)
            return f"[MOTORBUMP] side={side} pct={pct} ms={dur} (ok=1)"
        if len(parts) == 1 and parts[0] == "MOTORSTOP":
            self.last_motor_bump = None
            return "[MOTORSTOP] ok=1"
        raise OSError(f"Unsupported mock ASCII command: {line}")

    def close(self) -> None:
        pass


class PicoFlightLink:
    """High-level 50 Hz host client for the F405 v3 protocol."""

    def __init__(
        self,
        transport: I2CTransport,
        addr: int = I2C_ADDR_DEFAULT,
        max_throttle_cap: float = 1.0,
        tilt_offset_l_deg: float = 0.0,
        tilt_offset_r_deg: float = 0.0,
    ):
        self.transport = transport
        self.addr = addr
        self.max_throttle_cap = max(0.0, min(1.0, float(max_throttle_cap)))
        self.seq = 0
        self.last_telemetry: PicoTelemetry | None = None
        self.last_raw_tilt_deg: tuple[float | None, float | None] = (None, None)
        self.inherited_flight = False
        self._sent_command = False
        self._use_v4_tlm = isinstance(transport, LinuxUsbCdcTransport)
        self.tilt_offset_l_rad = 0.0
        self.tilt_offset_r_rad = 0.0
        self.set_tilt_neutral_offset_deg(tilt_offset_l_deg, tilt_offset_r_deg)

    @property
    def tilt_neutral_offset_deg(self) -> tuple[float, float]:
        return (math.degrees(self.tilt_offset_l_rad), math.degrees(self.tilt_offset_r_rad))

    def set_tilt_neutral_offset_deg(self, left_deg: float, right_deg: float) -> None:
        self.tilt_offset_l_rad = math.radians(clamp_tilt_neutral_deg(left_deg))
        self.tilt_offset_r_rad = math.radians(clamp_tilt_neutral_deg(right_deg))
        if self.last_telemetry is not None:
            raw_l, raw_r = self.last_raw_tilt_deg
            self.last_telemetry = replace(
                self.last_telemetry,
                tilt_l_rad=None if raw_l is None else (math.radians(raw_l) - self.tilt_offset_l_rad),
                tilt_r_rad=None if raw_r is None else (math.radians(raw_r) - self.tilt_offset_r_rad),
            )

    def _apply_telemetry_offset(self, raw_tlm: PicoTelemetry) -> PicoTelemetry:
        raw_l_deg = None if raw_tlm.tilt_l_rad is None else math.degrees(raw_tlm.tilt_l_rad)
        raw_r_deg = None if raw_tlm.tilt_r_rad is None else math.degrees(raw_tlm.tilt_r_rad)
        self.last_raw_tilt_deg = (raw_l_deg, raw_r_deg)
        if self.tilt_offset_l_rad == 0.0 and self.tilt_offset_r_rad == 0.0:
            return raw_tlm
        return replace(
            raw_tlm,
            tilt_l_rad=None if raw_tlm.tilt_l_rad is None else (raw_tlm.tilt_l_rad - self.tilt_offset_l_rad),
            tilt_r_rad=None if raw_tlm.tilt_r_rad is None else (raw_tlm.tilt_r_rad - self.tilt_offset_r_rad),
        )

    def _write_with_retry(self, pkt: bytes, retries: int = 2) -> None:
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                self.transport.write(self.addr, pkt)
                self._sent_command = True
                return
            except OSError as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(0.001)
        assert last_exc is not None
        raise last_exc

    def read_telemetry(self, retries: int = 2) -> PicoTelemetry:
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            req_len = TLM_LEN_V4 if self._use_v4_tlm else TLM_LEN_V3
            try:
                raw = self.transport.read(self.addr, req_len)
                tlm = self._apply_telemetry_offset(unpack_tlm_v3(raw, rx_time_s=time.monotonic()))
                if self.last_telemetry is None:
                    self.inherited_flight = tlm.flight_in_progress and not self._sent_command
                elif tlm.phase in (PicoPhase.IDLE, PicoPhase.LOCKED):
                    self.inherited_flight = False
                self.last_telemetry = tlm
                if tlm.phase == PicoPhase.FAILSAFE and tlm.mode == PicoMode.FLIGHT:
                    # An acknowledged bus write may still have failed the node's CRC check.
                    self.seq = tlm.seq
                return tlm
            except (OSError, ValueError) as exc:
                last_exc = exc
                if self._use_v4_tlm and attempt == 0 and self.last_telemetry is None:
                    # Graceful fallback to v3 32-byte telemetry if connected to older firmware
                    self._use_v4_tlm = False
                    continue
                if attempt < retries:
                    time.sleep(0.001)
        assert last_exc is not None
        raise last_exc

    def send_idle(
        self,
        mode: PicoMode = PicoMode.BENCH_SAFE,
        idle_servo_torque: bool = False,
        read_back: bool = True,
    ) -> PicoTelemetry | None:
        next_seq = (self.seq + 1) & 0xFF
        pkt = pack_cmd_v3(next_seq, False, mode, 0, 0, 0, 0, idle_servo_torque)
        self._write_with_retry(pkt)
        self.seq = next_seq  # Commit sequence ONLY after write succeeds (#18)
        return self.read_telemetry() if read_back else self.last_telemetry

    def send_command(
        self,
        mode: PicoMode,
        thr_l_frac: float,
        thr_r_frac: float,
        tilt_l_rad: float,
        tilt_r_rad: float,
        enable: bool = True,
        read_back: bool = True,
    ) -> PicoTelemetry | None:
        next_seq = (self.seq + 1) & 0xFF
        if enable and self.inherited_flight:
            raise ValueError("Waiting for the F405 to finish the preceding flight")
        if enable and mode == PicoMode.BENCH_SAFE and (thr_l_frac or thr_r_frac):
            raise ValueError("BenchSafe accepts zero throttle only")
        cap = self.max_throttle_cap
        tl_pm = int(round(max(0.0, min(cap, thr_l_frac)) * 1000.0))
        tr_pm = int(round(max(0.0, min(cap, thr_r_frac)) * 1000.0))
        al_deg = math.degrees(tilt_l_rad)
        ar_deg = math.degrees(tilt_r_rad)
        is_neutral_arm_cmd = (
            tl_pm == 0
            and tr_pm == 0
            and abs(al_deg) < 1e-6
            and abs(ar_deg) < 1e-6
            and (
                self.last_telemetry is None
                or self.last_telemetry.phase in (PicoPhase.LOCKED, PicoPhase.IDLE, PicoPhase.ARMING)
            )
        )
        if enable and not is_neutral_arm_cmd:
            raw_lim = 90.0
            al_deg = max(-raw_lim, min(raw_lim, al_deg + math.degrees(self.tilt_offset_l_rad)))
            ar_deg = max(-raw_lim, min(raw_lim, ar_deg + math.degrees(self.tilt_offset_r_rad)))
        al_dd = int(round(al_deg * 10.0))
        ar_dd = int(round(ar_deg * 10.0))
        if not enable:
            tl_pm = tr_pm = al_dd = ar_dd = 0
        cap_code = encode_throttle_cap_code(cap) if mode == PicoMode.FLIGHT else 0
        pkt = pack_cmd_v3(next_seq, enable, mode, tl_pm, tr_pm, al_dd, ar_dd, throttle_cap_code=cap_code)
        self._write_with_retry(pkt)
        self.seq = next_seq  # Commit sequence ONLY after write succeeds (#18)
        # The flight loop reads telemetry at the START of each tick (fresh state for the estimator)
        # and passes read_back=False here to avoid a second, older read per cycle (#N8).
        return self.read_telemetry() if read_back else self.last_telemetry

    def disarm(self, mode: PicoMode = PicoMode.BENCH_SAFE) -> PicoTelemetry:
        return self.send_idle(mode=mode, idle_servo_torque=False)

    def calibrate_servo_midpoint(self, servo_id: int, timeout_s: float = 0.5) -> tuple[bool, int, str]:
        """Trigger HX-08LCM hardware midpoint calibration (Reg 40 = 128 -> 2048 in NVS) via F405 HXZERO."""
        fn = getattr(self.transport, "send_ascii_and_wait", None)
        if fn is None:
            return False, -1, "当前通信链路不支持 USB 硬件中位指令 (HXZERO)"
        try:
            reply = str(fn(f"HXZERO {int(servo_id)}", "[HXZERO]", timeout_s=timeout_s))
        except OSError as exc:
            return False, -1, f"飞控未响应 HXZERO（请确认已刷入支持硬件中位校准的固件）: {exc}"
        ok = "(ok=1)" in reply
        present = -1
        for tok in reply.split():
            if tok.startswith("present="):
                try:
                    present = int(tok.split("=", 1)[1])
                except ValueError:
                    pass
        return ok, present, reply

    def reset_servo_midpoint(self, servo_id: int, timeout_s: float = 0.6) -> tuple[bool, int, str]:
        """Reset HX-08LCM hardware NVS offset (Reg 31 = 0) via F405 HXUNZERO (disarmed only)."""
        fn = getattr(self.transport, "send_ascii_and_wait", None)
        if fn is None:
            return False, -1, "当前通信链路不支持 USB 硬件中位指令 (HXUNZERO)"
        try:
            reply = str(fn(f"HXUNZERO {int(servo_id)}", "[HXUNZERO]", timeout_s=timeout_s))
        except OSError as exc:
            return False, -1, f"飞控未响应 HXUNZERO（请确认已刷入支持硬件中位校准的固件）: {exc}"
        ok = "(ok=1)" in reply
        present = -1
        for tok in reply.split():
            if tok.startswith("present="):
                try:
                    present = int(tok.split("=", 1)[1])
                except ValueError:
                    pass
        return ok, present, reply

    def motor_bump(self, side: str, pct: int, duration_ms: int = 1000, timeout_s: float = 0.4) -> tuple[bool, str]:
        """Trigger a disarmed props-off low-throttle single-motor direction bump (<=15%, <=2000 ms)."""
        fn = getattr(self.transport, "send_ascii_and_wait", None)
        if fn is None:
            return False, "当前通信链路不支持 USB 电机点动指令 (MOTORBUMP)"
        side_u = str(side).upper()
        try:
            reply = str(fn(f"MOTORBUMP {side_u} {int(pct)} {int(duration_ms)}", "[MOTORBUMP]", timeout_s=timeout_s))
        except OSError as exc:
            return False, f"飞控未响应 MOTORBUMP（请确认已刷入新版固件）: {exc}"
        return ("(ok=1)" in reply), reply

    def motor_stop(self, timeout_s: float = 0.3) -> tuple[bool, str]:
        """Immediately stop any active disarmed motor direction bump."""
        fn = getattr(self.transport, "send_ascii_and_wait", None)
        if fn is None:
            return False, "unsupported"
        try:
            reply = str(fn("MOTORSTOP", "[MOTORSTOP]", timeout_s=timeout_s))
        except OSError as exc:
            return False, str(exc)
        return ("ok=1" in reply), reply

    def close(self) -> None:
        # Closing an airborne host must leave the node's local descent in charge.
        try:
            if self.last_telemetry is not None and not self.last_telemetry.flight_in_progress:
                self.disarm()
        except (ValueError, OSError):
            pass
        finally:
            self.transport.close()
