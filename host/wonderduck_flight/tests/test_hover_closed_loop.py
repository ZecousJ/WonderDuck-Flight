"""Takeoff and hover through the real estimator, controller and F405 inner loop.

Plant parameters come from the flight logs, not from the controller: the pitch lever arm is the 50 mm between the
tilt axis and the CG, and the optical flow under-reports translation. flight_20240618_054651 swung up to +-30 deg
because earlier simulations assumed a 130 mm lever arm and fed the controller a perfect velocity.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
import pytest

from test_landing_delay import ARM_M, DT, INERTIA, LOADED_V, MASS, MOTOR_S, ROOT, USB_S, node_lib  # noqa: F401
from wonderduck_flight.constants import (
    CTRL_DT, GRAVITY, HOME_POSE_14, MTF02P_MOUNT_OFFSET_X_M, MTF02P_MOUNT_OFFSET_Z_M,
)
from wonderduck_flight.controller import WonderDuckFlightController
from wonderduck_flight.estimator import FlightStateEstimator
from wonderduck_flight.flight_feedback import quat_to_rotmat
from wonderduck_flight.hw_wonderduck import FlightCommandInput
from wonderduck_flight.pico_i2c import PicoFault, PicoMode, PicoPhase, PicoTelemetry
from wonderduck_flight.thrust_cal import ThrustCalibration
from wonderduck_flight.web_console import WebConsoleConfig


@dataclass
class Plant:
    pitch_gain: float = 54.0        # m*g*lever/Iyy, rad/s^2 per rad
    balance_deg: float = 4.5
    servo_delay_s: float = 0.035
    servo_gain: float = 0.87         # measured / commanded tilt under load
    flow_scale: float = 4.0         # real translation / reported flow; 2.6-5 in the logs
    flow_rot_scale: float = 1.9
    flow_quality: int = 45
    imu_err_deg: tuple = (0.5, 0.5)  # roll, pitch misalignment of the IMU
    rest_deg: tuple = (7.0, 0.5)     # nose-up, roll while seated
    thrust_diff: float = 0.02        # left/right thrust mismatch
    push_mps: float = 0.0            # sideways and backward push at t = 5 s
    leg_sway: float = 0.0            # limp legs move the balance tilt by this much per rad of body pitch
    flow_gaps: tuple = ()            # (start, length) s without valid flow


def hover(lib, plant, seconds=11.0, stick=None, seed=1):
    """Return an array with t, x, y, z, nose-up, roll, yaw (deg), vx, vy, and the controller."""
    cfg = WebConsoleConfig(assets_dir=ROOT / "host/policies")
    extra = {k: getattr(cfg, k) for k in ("flow_rot_scale", "flow_accel_bias_gain") if hasattr(cfg, k)}
    est = FlightStateEstimator(
        flow_axis_sign=cfg.flow_axis_sign, flow_swap_xy=cfg.flow_swap_xy, flow_max_weight=cfg.flow_max_weight,
        flow_gyro_gate_rad_s=cfg.flow_gyro_gate_rad_s, use_baro=False, **extra,
    )
    cal = ThrustCalibration.twin7_21700()
    peak = cal.max_available_force(0.95, LOADED_V)
    grid = np.linspace(0.0, 1.0, 401)
    force = np.array([cal.throttle_to_force(x, "L", LOADED_V) for x in grid])
    control = WonderDuckFlightController(
        ROOT / "host/policies", load_ground_onnx=False, robot_mass_kg=MASS, hover_only=True, tethered_max_z_m=0.30,
        indoor_safe_mode=True, indoor_tilt_cutoff_deg=35.0, enable_auto_trim=True,
    )
    control.update_live_peak_thrust(peak)
    rng = np.random.default_rng(seed)
    steps = lambda s: max(1, round(s / DT))  # noqa: E731
    lever = 0.050
    inertia = np.array([INERTIA[0], MASS * GRAVITY * lever / plant.pitch_gain, INERTIA[2]])
    com_aft = lever * math.tan(math.radians(plant.balance_deg))
    a, b = -math.radians(plant.rest_deg[0]) / 2, math.radians(plant.rest_deg[1]) / 2
    q = np.array([math.cos(b) * math.cos(a), math.sin(b) * math.cos(a), math.cos(b) * math.sin(a), -math.sin(b) * math.sin(a)])
    er, ep = np.radians(plant.imu_err_deg)
    mount = np.array([[1.0, 0.0, ep], [0.0, 1.0, -er], [-ep, er, 1.0]])
    p, v, w = np.array([0.0, 0.0, 0.062]), np.zeros(3), np.zeros(3)
    thrust, tilt, spool, sf = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(3)
    motor_q = deque([np.zeros(2)] * steps(MOTOR_S))
    servo_q = deque([np.zeros(2)] * steps(plant.servo_delay_s))
    seen, flow_q = deque(maxlen=steps(USB_S / 2) + 1), deque([(0.0, 0.0)] * steps(0.02))
    wire, cmd, tilt_cmd = deque(), np.zeros(4), (0.0, 0.0)
    node, out, rows, idle_s, up = lib.node_new(), np.zeros(4), [], 1.0, 0.0
    for k in range(steps(seconds)):
        t = k * DT
        rot = quat_to_rotmat(q).reshape(3, 3)
        grounded = p[2] <= 0.0621
        body_sf = rot.T @ np.array([0.0, 0.0, GRAVITY]) if grounded else sf
        tof = max(0.02, (p[2] + rot[2, 0] * MTF02P_MOUNT_OFFSET_X_M + rot[2, 2] * MTF02P_MOUNT_OFFSET_Z_M) / max(0.3, rot[2, 2]))
        vb = rot.T @ v
        flow_q.append((
            -(vb[0] + w[1] * MTF02P_MOUNT_OFFSET_Z_M) / (tof * plant.flow_scale) + w[1] / plant.flow_rot_scale,
            -(vb[1] + w[2] * MTF02P_MOUNT_OFFSET_X_M - w[0] * MTF02P_MOUNT_OFFSET_Z_M) / (tof * plant.flow_scale)
            - w[0] / plant.flow_rot_scale,
        ))
        flow = flow_q.popleft()
        seen.append((mount @ body_sf, mount @ w, tof, tilt.copy(), flow))
        if k % 8 == 0:
            acc, gyro, s_tof, s_tilt, s_flow = seen[0]
            noisy = np.round((100.0 * np.array(s_flow) + rng.normal(0, 4.0, 2)) / 8.0) * 8.0
            airborne = s_tof > 0.08 and not any(g <= t < g + n for g, n in plant.flow_gaps)
            frame = PicoTelemetry(
                version=4, seq=(k // 8) & 255, mode=PicoMode.FLIGHT, phase=PicoPhase.ACTIVE, fault=PicoFault.OK,
                imu_ok=True, tof_valid=True, flow_valid=airborne, baro_ok=False, servo_l_ok=True, servo_r_ok=True,
                interlock_closed=True, vbat_low=False, vbat_crit=False, vbat_v=LOADED_V, tof_m=round(s_tof, 3),
                flow_vx_cms_at_1m=float(noisy[1]) * airborne, flow_vy_cms_at_1m=float(noisy[0]) * airborne,
                flow_quality=plant.flow_quality if airborne else 8, baro_alt_m=0.0,
                accel_mps2=tuple(acc + rng.normal(0, 0.4, 3) * (spool.sum() > 4)),
                gyro_rad_s=tuple(gyro + rng.normal(0, 0.03, 3) * (spool.sum() > 4)),
                tilt_l_rad=round(s_tilt[0], 3), tilt_r_rad=round(s_tilt[1], 3), rx_time_s=t,
            )
            state = est.update(frame, None, tilt_cmd, spool, dt=CTRL_DT)
            up = float(idle_s < t < idle_s + 0.2)
            o = control.step(
                state, HOME_POSE_14.copy(), np.zeros(14),
                stick(t) if stick is not None and t > idle_s + 0.3 else FlightCommandInput(up=up),
                vbat_v=LOADED_V, accel_norm_mps2=float(np.linalg.norm(acc)), edf_armed=t > 0.5,
            )
            f_cmd = np.asarray(o.edf_forces_n, dtype=float) * o.edf_active
            if o.phase == "takeoff":  # the web console ramps the liftoff throttle
                f_cmd = np.minimum(f_cmd, peak * (0.05 + max(0.0, t - idle_s) / 0.65))
            spool += (1.0 - math.exp(-CTRL_DT / 0.042)) * (f_cmd - spool)
            tilt_cmd = tuple(float(x) for x in o.tilt_rad)
            wire.append((t + USB_S / 2, np.r_[f_cmd, o.tilt_rad]))
            if control.kill_reason or (t > idle_s + 1.0 and o.phase == "ground"):
                break
        while wire and wire[0][0] <= t:
            cmd = wire.popleft()[1]
        if plant.push_mps and k == steps(5.0):
            v[:2] += (-plant.push_mps, plant.push_mps)
        pm = [1000.0 * cal.force_to_throttle(float(f), "L", LOADED_V) if f > 0 else 0.0 for f in cmd[:2]]
        x = np.r_[q, mount @ w, thrust.sum() / (MASS * GRAVITY), 1000.0 * tof]
        lib.node_step(node, x, int(k % 8 == 0), np.r_[pm, np.degrees(cmd[2:]) * 10.0], -1, 1000 + int(1000 * t), out)
        motor_q.append(np.interp(out[:2] / 1000.0, grid, force) * (1.0 + plant.thrust_diff, 1.0 - plant.thrust_diff))
        servo_q.append(plant.servo_gain * np.radians(out[2:] / 10.0))
        thrust += (motor_q.popleft() - thrust) * DT / 0.030
        tilt += np.clip((servo_q.popleft() - tilt) / 0.030, -6.8, 6.8) * DT
        real = thrust * (1.035 + 0.22 * np.clip((0.24 - p[2]) / 0.12, 0.0, 1.0))  # ground effect
        lift, side = real * np.cos(tilt), real * np.sin(tilt)
        body = np.array([side.sum(), 0.0, lift.sum()])
        torque = np.array([ARM_M * (lift[0] - lift[1]), lever * body[0] - (com_aft + lever * plant.leg_sway * rot[2, 0]) * body[2], -ARM_M * (side[0] - side[1])])
        sf = body / MASS
        acc_w = rot @ sf - np.array([0.0, 0.0, GRAVITY])
        if p[2] <= 0.062 and acc_w[2] <= 0.0:  # seated
            p[2], v[:], w[:] = 0.062, 0.0, 0.0
        else:
            w += (torque - np.cross(w, inertia * w)) / inertia * DT
            v += acc_w * DT
            p += v * DT
        rate = np.array([
            [0.0, -w[0], -w[1], -w[2]], [w[0], 0.0, w[2], -w[1]], [w[1], -w[2], 0.0, w[0]], [w[2], w[1], -w[0], 0.0],
        ])
        q = q + 0.5 * DT * rate @ q
        q /= np.linalg.norm(q)
        rows.append((
            t, *p, math.degrees(math.asin(np.clip(rot[2, 0], -1, 1))), math.degrees(math.atan2(rot[2, 1], rot[2, 2])),
            math.degrees(math.atan2(rot[1, 0], rot[0, 0])), v[0], v[1],
        ))
    lib.node_free(node)
    return np.array(rows), control


def summary(rows, seconds=11.0):
    t, x, y, z = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    off = int(np.argmax(z > 0.11))
    late = t > seconds - 4.0
    done = t[-1] > seconds - 0.1 and off > 0
    return {
        "done": done, "travel": float(np.hypot(x - x[off], y - y[off])[off:].max()),
        "end": float(math.hypot(x[-1] - x[off], y[-1] - y[off])),
        "wander": float(np.hypot(x[late] - x[late].mean(), y[late] - y[late].mean()).max()) if done else 9.0,
        "pitch": float(np.ptp(rows[late, 4]) / 2) if done else 90.0, "roll": float(np.ptp(rows[late, 5]) / 2) if done else 90.0,
        "peak_pitch": float(np.ptp(rows[off:, 4])), "z": float(z[-1]),
    }


@pytest.mark.parametrize("plant", [
    Plant(),
    Plant(pitch_gain=42.0, servo_delay_s=0.055),
    Plant(pitch_gain=72.0),
    Plant(pitch_gain=110.0, servo_delay_s=0.055),
    Plant(balance_deg=2.5),
    Plant(balance_deg=6.0),
    Plant(imu_err_deg=(1.0, 1.0)),
    Plant(imu_err_deg=(-1.0, -1.0)),
    Plant(flow_scale=2.6, flow_quality=80),
    Plant(flow_scale=5.0, flow_quality=40),
    Plant(rest_deg=(12.0, 4.0)),
    Plant(leg_sway=0.1),
    Plant(push_mps=0.25, flow_gaps=((3.5, 0.4), (8.0, 0.4))),
], ids=str)
def test_hover_neither_swings_nor_drifts(node_lib, plant):
    """The code that flew 054651 swings past the 35 deg cutoff or drifts 0.6-2.5 m in most of these."""
    rows, control = hover(node_lib, plant)
    s = summary(rows)
    assert s["done"] and not control.kill_reason
    assert s["pitch"] < 3.0 and s["roll"] < 4.0, s     # half of peak-to-peak over the last 4 s
    assert s["wander"] < 0.30 and s["travel"] < 0.50, s
    assert abs(s["z"] - 0.30) < 0.04



@pytest.mark.parametrize("direction", ["forward", "back", "left"])
def test_stick_moves_and_release_stops(node_lib, direction):
    push = {"forward": dict(vx_twist=0.3), "back": dict(vx_twist=-0.3), "left": dict(strafe=1.0)}[direction]
    rows, control = hover(
        node_lib, Plant(), seconds=14.0,
        stick=lambda t: FlightCommandInput(**push) if 4.0 < t < 5.5 else FlightCommandInput(),
    )
    axis, sign = (2, 1) if direction == "left" else (1, 1 if direction == "forward" else -1)
    along = sign * (rows[:, axis] - rows[np.argmax(rows[:, 0] > 4.0), axis])
    t = rows[:, 0]
    assert not control.kill_reason and np.ptp(rows[t > 3.0, 4]) < 16.0
    assert 0.4 < along.max() < 1.6
    assert np.ptp(along[t > 12.0]) < 0.25  # stopped; it first coasts about 0.5 m and comes back part of the way
