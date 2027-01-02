"""Offline tests for the 50 Hz host and command-line bench checks."""

from array import array
from dataclasses import replace
from pathlib import Path
import os
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from wonderduck_flight import cli
from wonderduck_flight.constants import CTRL_DT, HOME_POSE_14
from wonderduck_flight.hw_wonderduck import FlightCommandInput, GamepadInput, _GamepadLayout
from wonderduck_flight.pico_i2c import MockPicoTransport, PicoFlightLink, PicoMode, PicoPhase


ASSETS = Path(__file__).resolve().parents[3] / "host/policies"


def test_bench_run_uses_the_bench_limit_without_raising_a_lower_request(monkeypatch):
    monkeypatch.setattr(cli.signal, "signal", lambda *a: None)
    for requested, effective in [(0.95, 0.0), (0.12, 0.0)]:
        args = cli.build_parser().parse_args([
            "run", "--assets", str(ASSETS), "--sim", "--bench-safe", "--max-throttle", str(requested),
            "--no-ground-onnx", "--no-auto-trim", "--max-ticks", "1",
        ])
        assert cli.cmd_run(args) == 0
        assert args.max_throttle == effective


def test_voltage_warnings_and_no_pack_status():
    tr = MockPicoTransport()
    link = PicoFlightLink(tr)
    tr.vbat_mv = 0
    assert "[NO VBAT]" in cli._fmt_tlm(link.read_telemetry())
    tr.vbat_mv = 20100
    tlm = link.read_telemetry()
    assert tlm.vbat_low and not tlm.vbat_crit
    tr.vbat_mv = 19400
    assert link.read_telemetry().vbat_crit


def test_bench_mode_change_waits_for_fresh_idle_ack():
    tr = MockPicoTransport()
    tr.mode, tr.phase = PicoMode.FLIGHT, PicoPhase.IDLE
    t = 10.0
    tr.now_fn = lambda: t
    stale = tr.read(0x32, 32)
    read = tr.read
    received_at = []

    def delayed_read(addr, length):
        received_at.append(t)
        return stale if len(received_at) == 2 else read(addr, length)

    def sleep(dt):
        nonlocal t
        t += dt

    tr.read = delayed_read
    assert cli._arm_loop(PicoFlightLink(tr), PicoMode.BENCH_SAFE, sleep_fn=sleep, clock_fn=tr.now_fn)
    assert received_at[2] > received_at[1]
    assert tr.mode == PicoMode.BENCH_SAFE and tr.phase == PicoPhase.ACTIVE


def test_failsafe_resumes_after_a_full_window_of_corrupted_writes():
    class Bus(MockPicoTransport):
        corrupt = True

        def write(self, addr, data):
            if self.corrupt:
                data = data[:-1] + bytes([data[-1] ^ 1])
            super().write(addr, data)

    tr = Bus()
    link = PicoFlightLink(tr)
    tr.mode = PicoMode.FLIGHT
    tr.phase = PicoPhase.ACTIVE
    tr.thr_l_pm = tr.thr_r_pm = 800
    tr.seq = link.seq = 113
    t = tr.last_rx = 10.0
    tr.now_fn = lambda: t
    for _ in range(16):
        t += CTRL_DT
        link.send_command(PicoMode.FLIGHT, 0.8, 0.8, 0, 0, read_back=False)
    assert link.seq == 129 and tr.seq == 113
    tr.corrupt = False
    assert link.read_telemetry().phase == PicoPhase.FAILSAFE
    resumed = link.send_command(PicoMode.FLIGHT, 0.82, 0.81, 0, 0)
    assert resumed.phase == PicoPhase.ACTIVE and resumed.seq == 114
    assert (tr.thr_l_pm, tr.thr_r_pm) == (820, 810)


def test_flow_check_rejects_reversed_motion_and_ignores_one_positive_spike():
    base = PicoFlightLink(MockPicoTransport()).read_telemetry()
    forward = replace(base, tof_m=0.3, flow_vx_cms_at_1m=50)
    reverse = replace(forward, flow_vx_cms_at_1m=-25)
    left = replace(base, tof_m=0.3, flow_vy_cms_at_1m=30)
    assert not cli.tof_flow_check([base], [reverse, reverse, forward], [left])[0]
    assert not cli.tof_flow_check([base], [forward], [replace(left, flow_vy_cms_at_1m=-30)])[0]
    assert cli.tof_flow_check([base], [forward], [left])[0]


@pytest.mark.parametrize("fault", ["locked", "stuck", "angle_lost", "none"])
def test_bench_sweep_requires_actual_feedback(monkeypatch, fault):
    tr = MockPicoTransport()
    tr.phase = PicoPhase.ACTIVE
    t = 10.0
    tr.now_fn = lambda: t

    def sleep(dt):
        nonlocal t
        t += dt

    link = PicoFlightLink(tr)
    real_command = link.send_command
    pulses = []

    def issue(mode, tl, tr_, al, ar, **kwargs):
        if tl:
            pulses.append(tl)
        if fault == "locked" and al:
            tr.interlock_closed = False
        reply = real_command(mode, tl, tr_, al, ar, **kwargs)
        if fault == "stuck":
            return replace(reply, tilt_r_rad=0)
        if fault == "angle_lost":
            return replace(reply, tilt_l_rad=None)
        return reply

    monkeypatch.setattr(link, "send_command", issue)
    monkeypatch.setattr(cli, "_open_pico", lambda *a, **kw: link)
    monkeypatch.setattr(cli, "_arm_loop", lambda *a, **kw: True)
    monkeypatch.setattr(cli.time, "sleep", sleep)
    result = cli.main(["bench-check", "--non-interactive", "--spin-pct", "0"])
    assert result == (0 if fault == "none" else 1)
    assert not pulses
    assert tr.thr_l_pm == tr.thr_r_pm == 0


@pytest.mark.parametrize("name,axes,keys,lt,rt,right_x,l3,back,south", [
    ("Xbox", bytes(range(6)), [0x130, 0x131, 0x133, 0x134, 0x136, 0x137, *range(0x13a, 0x13e)], 2, 5, 3, 9, 6, 0),
    ("PLAYSTATION(R)3 Controller", bytes(range(6)), [0x130, 0x131, 0x133, 0x134, *range(0x136, 0x13f)], 2, 5, 3, 11, 8, 0),
    ("PLAYSTATION(R)3 Controller", bytes([0, 1, 2, 5]), [], 8, 9, 2, 1, 0, 14),
    ("Pro Controller", bytes([0, 1, 3, 4]), [0x130, 0x131, 0x133, 0x134, *range(0x136, 0x13f)], 6, 7, 2, 11, 8, 0),
])
def test_gamepad_layout_neutral_yaw_triggers_and_swap(name, axes, keys, lt, rt, right_x, l3, back, south):
    pad = GamepadInput("/no-device")
    pad._layout = _GamepadLayout.from_codes(name, axes, array("H", keys))
    pad._fd, wfd = os.pipe()
    os.set_blocking(pad._fd, False)
    pad._wait_neutral_after_connect = True

    def event(kind, key, val):
        os.write(wfd, struct.pack("<IhBB", 0, val, kind, key))

    try:
        digital = len(axes) == 4
        for i in range(len(axes)):
            event(0x82, i, -32767 if not digital and i in (lt, rt) else 0)
        neutral = pad.poll()
        assert not pad._wait_neutral_after_connect
        assert neutral.up == neutral.down == 0
        event(2, right_x, 32767)
        event(1, l3, 1)
        yaw = pad.poll()
        assert yaw.wz_twist == -1 and yaw.berserk and yaw.up == yaw.down == 0
        event(1 if digital else 2, rt, 1 if digital else 32767)
        assert pad.poll().up == 1
        event(1 if digital else 2, rt, 0 if digital else -32767)
        event(1 if digital else 2, lt, 1 if digital else 32767)
        assert pad.poll().down == 1
        event(1, back, 1)
        event(1, south, 1)
        confirm = pad.poll()
        assert confirm.req_battery_swap and not confirm.req_arm_toggle
        assert not pad.poll().req_battery_swap
    finally:
        pad.close()
        os.close(wfd)


@pytest.mark.parametrize("name,axes,right_x,right_y", [
    ("Sony PLAYSTATION(R)3 Controller", bytes(range(6)), 3, 4),
    ("PLAYSTATION(R)3 Controller", bytes([0, 1, 2, 5]), 2, 3),
    ("Pro Controller", bytes([0, 1, 3, 4]), 2, 3),
])
def test_gamepad_american_hand_in_the_air(name, axes, right_x, right_y):
    pad = GamepadInput("/no-device")
    pad._layout = _GamepadLayout.from_codes(name, axes, array("H", []))
    rest = {2: -1.0, 5: -1.0} if len(axes) == 6 else {}

    def fly(**sticks):
        pad.axes = {**rest, **{{"lx": 0, "ly": 1, "rx": right_x, "ry": right_y}[k]: v for k, v in sticks.items()}}
        c = pad.poll(airborne=True)
        return c.vx_twist, c.strafe, c.wz_twist, c.up, c.down

    # joydev: up and left are negative. Commands: forward, left and counterclockwise are positive.
    assert fly() == (0, 0, 0, 0, 0)
    assert fly(ly=-1.0) == fly(ly=1.0) == (0, 0, 0, 0, 0)  # the throttle stays on R2/L2
    assert fly(lx=-1.0) == (0, 0, 1, 0, 0)
    assert fly(ry=-1.0) == (pytest.approx(0.30), 0, 0, 0, 0)
    assert fly(ry=1.0) == (pytest.approx(-0.30), 0, 0, 0, 0)
    assert fly(rx=-1.0) == (0, 1, 0, 0, 0)

    pad._wait_neutral_after_connect = True  # a held right stick must not act right after a reconnect
    assert fly(ry=-1.0) == (0, 0, 0, 0, 0)


def _run(monkeypatch, script, ticks=150, cap=0.95):
    tr = MockPicoTransport()
    tr.tof_mm = 68
    tr.vbat_mv = 24500
    link = PicoFlightLink(tr, max_throttle_cap=cap)
    pad, legs = Mock(disconnected=False), Mock()
    mask = np.ones(15, dtype=bool)
    legs.read_feedback.return_value = SimpleNamespace(
        positions_14=HOME_POSE_14.copy(), velocities_14=np.zeros(14), ok_mask=mask,
    )
    frames = []
    t = 10.0

    def poll(*args, **kwargs):
        nonlocal t
        idx = len(frames)
        frames.append((tr.phase, tr.thr_l_pm, tr.thr_r_pm))
        t += CTRL_DT
        return script(idx, tr, mask, legs) or FlightCommandInput(req_arm_toggle=idx == 3)

    pad.poll.side_effect = poll
    tr.now_fn = lambda: t
    monkeypatch.setattr(cli, "_open_pico", lambda *a, **kw: link)
    monkeypatch.setattr(cli, "GamepadInput", lambda *a, **kw: pad)
    monkeypatch.setattr(cli, "HxServoBus", lambda *a: legs)
    monkeypatch.setattr(cli.time, "monotonic", tr.now_fn)
    monkeypatch.setattr(cli.time, "sleep", lambda dt: None)
    monkeypatch.setattr(cli.signal, "signal", lambda *a: None)
    assert cli.main([
        "run", "--assets", str(ASSETS), "--no-auto-trim", "--no-ground-onnx", "--no-trunk-imu",
        "--outdoor-unrestricted", "--max-ticks", str(ticks), "--max-throttle", str(cap),
    ]) == 0
    return frames


@pytest.mark.parametrize("fault", ["left_leg", "right_leg", "bus_write", "tilt", "flip_tof", "stale", "none"])
def test_first_thrust_requires_live_legs_centre_and_range(monkeypatch, fault):
    def script(i, tr, mask, legs):
        if fault == "left_leg":
            mask[:5] = False
        if i >= 120:
            if fault == "right_leg":
                mask[10:] = False
            if fault == "bus_write":
                legs.write_targets_14.side_effect = OSError("leg bus")
            if fault == "tilt":
                tr.tilt_l_ddeg = 300
            if fault == "stale" and i == 120:
                tr.read = Mock(side_effect=OSError("I2C"))
            if fault == "stale" and i == 121:
                del tr.read
            if fault == "flip_tof":
                tr.tof_mm = 0
                return FlightCommandInput(req_flip=i == 120)
            return FlightCommandInput(up=1.0)

    frames = _run(monkeypatch, script)
    assert any(l or r for _, l, r in frames) == (fault == "none")
    if fault == "left_leg":
        assert all(phase != PicoPhase.ACTIVE for phase, _, _ in frames)


def test_insufficient_capped_thrust_blocks_arming(monkeypatch):
    frames = _run(monkeypatch, lambda *args: None, cap=0.6)
    assert all(ph not in (PicoPhase.ARMING, PicoPhase.ACTIVE) for ph, _, _ in frames)


@pytest.mark.parametrize("fault", ["left_leg", "right_leg", "bus_write", "offline"])
def test_leg_failure_forces_landing_through_held_up_and_disarms(monkeypatch, fault):
    def script(i, tr, mask, legs):
        tr.tof_mm = 410 if 125 <= i < 215 else 68
        if i >= 170:
            if fault == "bus_write":
                legs.write_targets_14.side_effect = OSError("leg bus")
            if fault == "offline":
                mask[:] = False
            if fault == "left_leg":
                mask[:5] = False
            if fault == "right_leg":
                mask[10:] = False
        if i >= 120:
            return FlightCommandInput(up=1.0)

    frames = _run(monkeypatch, script, ticks=315)
    assert frames[160][1] > 0
    assert max(frames[205][1:]) < min(frames[160][1:])
    assert all(ph == PicoPhase.ACTIVE and max(l, r) > 0 for ph, l, r in frames[170:215])
    assert all(ph == PicoPhase.IDLE and l == r == 0 for ph, l, r in frames[270:])


def test_persistent_airborne_range_loss_hands_off_even_after_range_recovers(monkeypatch):
    def script(i, tr, mask, legs):
        if i >= 120:
            if i >= 124:
                tr.tof_mm = 0 if 180 <= i < 225 else 410
            return FlightCommandInput(up=1.0)

    frames = _run(monkeypatch, script, 255)
    assert frames[175][0] == PicoPhase.ACTIVE and frames[175][1] > 0
    assert all(ph == PicoPhase.FAILSAFE for ph, _, _ in frames[220:])


def test_loaded_voltage_rebound_does_not_clear_battery_lock(monkeypatch):
    def script(i, tr, mask, legs):
        if i >= 120:
            tr.tof_mm = 420 if 125 <= i < 190 else 68
            tr.vbat_mv = 19200 if 155 <= i < 240 else 24500
            return FlightCommandInput(
                up=float(120 <= i < 150),
                req_arm_toggle=i in (255, 290), req_battery_swap=i == 280,
            )

    frames = _run(monkeypatch, script, 405)
    assert frames[145][1] > 0
    assert all(ph == PicoPhase.IDLE for ph, _, _ in frames[250:290])
    assert frames[-1][0] == PicoPhase.ACTIVE


def test_bench_rejects_flight_in_progress_and_nonzero_throttle():
    tr = MockPicoTransport()
    tr.mode, tr.phase = PicoMode.FLIGHT, PicoPhase.ACTIVE
    tr.thr_l_pm = tr.thr_r_pm = 800
    link = PicoFlightLink(tr)
    assert not cli._arm_loop(link, PicoMode.BENCH_SAFE)
    link.close()
    assert tr.phase == PicoPhase.ACTIVE and tr.thr_l_pm == 800
    with pytest.raises(ValueError):
        PicoFlightLink(MockPicoTransport()).send_command(PicoMode.BENCH_SAFE, .01, 0, 0, 0)
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["bench-check", "--spin-pct", "12"])
