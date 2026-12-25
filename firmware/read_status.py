"""Read one status/telemetry frame (v1, v2, or v3 32-byte) from MicoAir405v2 over USB-C CDC (default) or I2C without arming."""

from __future__ import annotations

import argparse
import ctypes
import glob
import math
import os
from pathlib import Path
import select
import struct
import termios
import time


_I2C_RDWR = 0x0707
_I2C_M_RD = 0x0001
_USB_SYNC = b"\xAA\x55"
_USB_POLL = b"\xAA\x55\xD3\x5A"


def crc8(data: bytes) -> int:
    c = 0
    for v in data:
        c ^= v
        for _ in range(8):
            c = ((c << 1) ^ (7 if c & 128 else 0)) & 255
    return c


class _I2CMsg(ctypes.Structure):
    _fields_ = [
        ("addr", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("len", ctypes.c_uint16),
        ("buf", ctypes.POINTER(ctypes.c_uint8)),
    ]


class _I2CRdwrData(ctypes.Structure):
    _fields_ = [("msgs", ctypes.POINTER(_I2CMsg)), ("nmsgs", ctypes.c_uint32)]


def i2c_read(bus: int, address: int, length: int) -> bytes:
    import fcntl

    fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
    try:
        buf = (ctypes.c_uint8 * length)()
        msg = _I2CMsg(addr=address, flags=_I2C_M_RD, len=length, buf=buf)
        data = _I2CRdwrData(msgs=ctypes.pointer(msg), nmsgs=1)
        fcntl.ioctl(fd, _I2C_RDWR, data)
        return bytes(buf)
    finally:
        os.close(fd)


def decode_frame(b: bytes) -> dict:
    if len(b) >= 32 and b[0] == 0xD3 and b[1] == 3 and crc8(b[:31]) == b[31]:
        (
            _m, ver, seq, state, sf, fault, vbat_mv, tof_mm, fvx, fvy, fq,
            gx, gy, gz, ax, ay, az, sl, sr,
        ) = struct.unpack_from("<BBBBBBHHhhBhhhhhhhh", b, 0)
        modes = ["bench_safe", "bench_calib", "flight"]
        phases = ["locked", "idle", "arming", "active", "failsafe"]
        mode_i, phase_i = (state >> 4) & 0x07, state & 0x0F
        return dict(
            version=ver,
            sequence=seq,
            mode=modes[mode_i] if mode_i < len(modes) else mode_i,
            phase=phases[phase_i] if phase_i < len(phases) else phase_i,
            fault=fault,
            imu_ok=bool(sf & 0x01),
            tof_valid=bool(sf & 0x02),
            flow_valid=bool(sf & 0x04),
            servo_l_ok=bool(sf & 0x08),
            servo_r_ok=bool(sf & 0x10),
            bench_only=bool(state & 0x80),
            interlock_closed=bool(sf & 0x20) and not bool(state & 0x80),
            vbat_low=bool(sf & 0x40),
            vbat_crit=bool(sf & 0x80),
            vbat_v=round(vbat_mv * 1e-3, 3),
            tof_mm=tof_mm,
            flow_vx=fvx,
            flow_vy=fvy,
            flow_quality=fq,
            gyro_dps=(round(gx * 0.1, 1), round(gy * 0.1, 1), round(gz * 0.1, 1)),
            accel_g=(round(ax * 1e-3, 3), round(ay * 1e-3, 3), round(az * 1e-3, 3)),
            tilt_l_deg=None if sl == -32768 else round(sl * 0.1, 1),
            tilt_r_deg=None if sr == -32768 else round(sr * 0.1, 1),
        )
    if len(b) >= 8 and b[0] == 0xD3 and b[1] in (1, 2) and crc8(b[:7]) == b[7]:
        if b[1] == 2:
            mode_id, phase_id = (b[3] >> 4) & 0x0F, b[3] & 0x0F
            return dict(
                version=2, sequence=b[2],
                mode=["bench_safe", "bench_calib"][mode_id],
                phase=["locked", "idle", "arming", "active"][phase_id],
                imu_ok=bool(b[4]), fault=b[5], interlock_closed=bool(b[6]),
            )
        return dict(
            version=1, sequence=b[2],
            phase=["locked", "idle", "arming", "active"][b[3]],
            imu_ok=bool(b[4]), fault=b[5], contactor_closed=bool(b[6]),
        )
    raise ValueError(f"Unexpected device or invalid frame: {list(b)}")


def usb_read(port: str, length: int = 32, timeout_s: float = 0.25) -> bytes:
    if port == "auto":
        cands = sorted(glob.glob("/dev/serial/by-id/*"))
        chosen = next((os.path.realpath(c) for c in cands if any(k in c.lower() for k in ("stm", "0483", "micoair", "f405"))), None)
        if not chosen:
            for pat in ("/dev/ttyACM*", "/dev/cu.usbmodem*"):
                ms = sorted(glob.glob(pat))
                if ms:
                    chosen = ms[0]
                    break
        if not chosen:
            raise FileNotFoundError("No USB-C CDC flight controller found (/dev/ttyACM* or /dev/cu.usbmodem*)")
        port = chosen
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        try:
            a = termios.tcgetattr(fd)
            a[0] = 0
            a[1] = 0
            a[2] = (a[2] & ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.HUPCL)) | termios.CS8 | termios.CREAD | termios.CLOCAL
            a[3] = 0
            a[4] = termios.B115200
            a[5] = termios.B115200
            a[6][termios.VMIN] = 0
            a[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSANOW, a)
            termios.tcflush(fd, termios.TCIFLUSH)
        except termios.error:
            pass
        os.write(fd, _USB_POLL)
        buf = bytearray()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            r, _, _ = select.select([fd], [], [], max(0.0, deadline - time.monotonic()))
            if not r:
                break
            chunk = os.read(fd, 256)
            if not chunk:
                break
            buf.extend(chunk)
            idx = buf.find(_USB_SYNC)
            if idx >= 0 and len(buf) - idx >= 2 + length:
                cand = bytes(buf[idx + 2 : idx + 2 + length])
                if length != 32 or (cand[0] == 0xD3 and cand[1] == 3 and crc8(cand[:31]) == cand[31]):
                    return cand
        raise TimeoutError(f"No valid USB-C telemetry reply from {port}")
    finally:
        os.close(fd)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bus", nargs="?", type=int, default=None, help="Optional legacy Linux I2C bus number (omit to use USB-C CDC)")
    p.add_argument("--usb-port", default="auto", help="MicoAir405v2 USB-C CDC port (default auto)")
    p.add_argument("--address", type=lambda x: int(x, 0), default=0x32)
    p.add_argument("--legacy-len", type=int, default=32, help="Read length (32 for v3, 8 for v1/v2)")
    args = p.parse_args()
    raw = i2c_read(args.bus, args.address, args.legacy_len) if args.bus is not None else usb_read(args.usb_port, args.legacy_len)
    print(decode_frame(raw))
