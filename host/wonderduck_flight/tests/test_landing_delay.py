"""Landing and sensor-loss behavior with the measured servo/USB delays, flown through the real F405 inner loop.

The plant is a rigid body with the 2027-01-01 SysID inertia. It is a regression guard for delay margin, not
a substitute for a tethered test.
"""

from collections import deque
import ctypes
import math
from pathlib import Path
import subprocess

import numpy as np
import pytest

from wonderduck_flight.constants import (
    CRIT_VBAT_V, CTRL_DT, GRAVITY, HOME_POSE_14, MIN_FLIGHT_VBAT_V, TRUNK_TO_FOOT_Z_M,
)
from wonderduck_flight.controller import HOVER_FLOW_LOSS_LAND_S, WonderDuckFlightController
from wonderduck_flight.flight_feedback import FlightState, quat_to_rotmat
from wonderduck_flight.hw_wonderduck import FlightCommandInput
from wonderduck_flight.thrust_cal import ThrustCalibration

ROOT = Path(__file__).resolve().parents[3]
MASS, INERTIA = 2.15, np.array([0.0334, 0.0195, 0.0207])
# The thrust acts at the tilt axis, 50 mm above the CG, not at the props: m*g*0.050/Iyy = 54 rad/s^2 per rad.
ARM_M, PIVOT_M, COM_AFT_M = 0.19, 0.050, 0.0037
DT, USB_S, MOTOR_S, LOADED_V = 0.0025, 0.030, 0.015, 21.5

BRIDGE = r"""
#include <cmath>
#include <cstdint>
#include "protocol_v3.h"
#include "f405_inner_loop.h"
struct Node { wd::Controller c; wd::F405InnerLoop loop; wd::TelemetrySnapshot s; };
extern "C" void *node_new() {
  Node *n = new Node;
  n->c.phase = wd::Active; n->c.mode = wd::Flight;
  n->s.imu_ok = n->s.tof_valid = true; n->s.vbat_mv = 21500;
  return n;
}
extern "C" void node_free(void *p) { delete static_cast<Node *>(p); }
// x: quat[4] gyro[3] az_g tof_mm | cmd: pm_l pm_r ddeg_l ddeg_r | returns 1 after touchdown
extern "C" int node_step(void *p, const double *x, int fresh_tof, const double *cmd, int fs_since_ms,
                         int now_ms, double *out) {
  Node &n = *static_cast<Node *>(p);
  wd::F405InnerLoop &l = n.loop;
  l.qw = x[0]; l.qx = x[1]; l.qy = x[2]; l.qz = x[3];
  l.gx_rad_s = x[4]; l.gy_rad_s = x[5]; l.gz_rad_s = x[6]; l.az_g = x[7];
  n.s.tof_mm = static_cast<uint16_t>(x[8]);
  n.s.tof_seq += fresh_tof;
  if (fs_since_ms < 0) {
    n.c.phase = wd::Active;
    n.c.thr_l_pm = cmd[0]; n.c.thr_r_pm = cmd[1];
    n.c.tilt_l_ddeg = std::lround(cmd[2]); n.c.tilt_r_ddeg = std::lround(cmd[3]);
  } else {
    n.c.phase = wd::Failsafe; n.c.failsafe_since_ms = fs_since_ms;
  }
  const wd::InnerLoopOutput o = l.stepControl400Hz(n.c, n.s, now_ms, 0.0025f);
  out[0] = o.thr_l_pm; out[1] = o.thr_r_pm; out[2] = o.tilt_l_ddeg; out[3] = o.tilt_r_ddeg;
  return o.failsafe_landed;
}
"""


@pytest.fixture(scope="module")
def node_lib(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("f405")
    (tmp / "bridge.cpp").write_text(BRIDGE, encoding="utf-8")
    subprocess.run(
        ["c++", "-std=c++17", "-O2", "-shared", "-fPIC", "-I", str(ROOT / "firmware/micoair405v2_flight_node"),
         str(tmp / "bridge.cpp"), "-o", str(tmp / "bridge.so")], check=True,
    )
    lib = ctypes.CDLL(str(tmp / "bridge.so"))
    lib.node_new.restype = ctypes.c_void_p
    lib.node_free.argtypes = [ctypes.c_void_p]
    vec = np.ctypeslib.ndpointer(np.float64, flags="C")
    lib.node_step.argtypes = [ctypes.c_void_p, vec, ctypes.c_int, vec, ctypes.c_int, ctypes.c_int, vec]
    return lib


def hover_controller(peak=None):
    control = WonderDuckFlightController(
        ROOT / "host/policies", load_ground_onnx=False, robot_mass_kg=MASS, hover_only=True,
        tethered_max_z_m=0.30, indoor_safe_mode=True, indoor_tilt_cutoff_deg=35.0, enable_auto_trim=True,
    )
    control.phase, control.lift_seen = "air", True
    control.z = 0.30
    if peak is not None:
        control.update_live_peak_thrust(peak)
    return control


def fly(lib, fault, servo_delay_s, kick=0.35, fault_s=1.0, end_s=5.0, com_aft=COM_AFT_M, stick=0.0, track=None,
        rest=None):
    """Hover at 0.30 m, apply `fault` and a rate kick, return (max tilt deg, landed, vz min, controller, submodes).

    `rest` = (nose-up, roll) deg starts seated at that tilt and takes off instead.
    """
    cal = ThrustCalibration.twin7_21700()
    peak = cal.max_available_force(0.95, LOADED_V)
    grid = np.linspace(0.0, 1.0, 401)
    force = np.array([cal.throttle_to_force(x, "L", LOADED_V) for x in grid])
    control = hover_controller(peak)
    rng = np.random.default_rng(1)
    steps = lambda seconds: max(1, round(seconds / DT))  # noqa: E731
    hover = np.full(2, 0.5 * MASS * GRAVITY)
    p, v, w = np.array([0.0, 0.0, 0.30]), np.zeros(3), np.zeros(3)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    thrust, tilt, spool = hover.copy(), np.zeros(2), hover.copy()
    if rest is not None:
        pitch, roll = -math.radians(rest[0]) / 2, math.radians(rest[1]) / 2
        q = np.array([math.cos(roll) * math.cos(pitch), math.sin(roll) * math.cos(pitch),
                      math.cos(roll) * math.sin(pitch), -math.sin(roll) * math.sin(pitch)])
        p[2], hover = 0.062, np.zeros(2)
        thrust, spool = hover.copy(), hover.copy()
        control.phase, control.lift_seen = "ground", False
    motor_q = deque([hover.copy()] * steps(MOTOR_S))
    servo_q = deque([np.zeros(2)] * steps(servo_delay_s))
    seen = deque(maxlen=steps(USB_S / 2) + 1)
    wire, cmd = deque(), np.r_[hover, 0.0, 0.0]
    node, out, silent_s = lib.node_new(), np.zeros(4), None
    worst, vz_min, modes, landed = 0.0, 0.0, [], False
    for k in range(steps(end_s)):
        t = k * DT
        rot = quat_to_rotmat(q).reshape(3, 3)
        seen.append((p.copy(), v.copy(), q.copy(), w.copy(), tilt.copy()))
        if fault == "host_silent" and t >= fault_s and silent_s is None:
            silent_s = t
        if k % 8 == 0 and silent_s is None:
            sp, sv, sq, sw, stilt = seen[0]
            flow_age = max(0.0, t - fault_s) if fault == "flow" else 0.0
            if fault == "flow_blink" and fault_s <= t < fault_s + 0.3:
                flow_age = t - fault_s
            state = FlightState(
                sp, sq, sv + rng.normal(0, 0.02, 3) + np.array([0.2, 0.2, 0.0]) * flow_age,
                sw + rng.normal(0, 0.06, 3), stilt, np.zeros(2), spool.copy(),
                max(0.0, sp[2] - TRUNK_TO_FOOT_Z_M), flow_age_s=flow_age,
            )
            o = control.step(
                state, HOME_POSE_14.copy(), np.zeros(14),
                FlightCommandInput(
                    up=float(rest is not None and 0.1 < t < 1.0),
                    down=float(fault == "pilot_down" and t >= fault_s), vx_twist=0.30 * stick * (t >= fault_s),
                ),
                vbat_v=CRIT_VBAT_V - 0.2 if fault == "low_battery" and t >= fault_s else LOADED_V,
                accel_norm_mps2=GRAVITY,
            )
            modes.append(o.submode)
            if control.fc_handoff:
                silent_s = t + 0.15
            elif o.phase == "ground" and (rest is None or t > 1.0):
                landed = True
                break
            else:
                f_cmd = np.asarray(o.edf_forces_n, dtype=float) * o.edf_active
                if o.phase == "takeoff":  # the web console ramps the liftoff throttle
                    f_cmd = np.minimum(f_cmd, peak * (0.05 + max(0.0, t - 0.1) / 0.65))
                spool += (1.0 - math.exp(-CTRL_DT / 0.042)) * (f_cmd - spool)
                wire.append((t + USB_S / 2, np.r_[f_cmd, o.tilt_rad]))
        while wire and wire[0][0] <= t:
            cmd = wire.popleft()[1]
        if k == steps(fault_s):
            w += (kick, kick, 0.0)
        pm = [1000.0 * cal.force_to_throttle(float(f), "L", LOADED_V) for f in cmd[:2]]
        tof_mm = 1000.0 * max(0.02, (p[2] - 0.0435 - 0.0856 * rot[2, 0]) / max(0.3, rot[2, 2]))
        x = np.r_[q, w, thrust.sum() / (MASS * GRAVITY), tof_mm]
        silent = silent_s is not None and t >= silent_s
        if lib.node_step(node, x, int(k % 8 == 0), np.r_[pm, np.degrees(cmd[2:]) * 10.0],
                         1000 + round(1000 * silent_s) if silent else -1, 1000 + int(1000 * t), out) and silent:
            landed = True
            break
        motor_q.append(np.interp(out[:2] / 1000.0, grid, force))
        servo_q.append(np.radians(out[2:] / 10.0))
        thrust += (motor_q.popleft() - thrust) * DT / 0.030
        tilt += np.clip((servo_q.popleft() - tilt) / 0.030, -6.8, 6.8) * DT
        body = np.array([thrust @ np.sin(tilt), 0.0, thrust @ np.cos(tilt)])
        lift, side = thrust * np.cos(tilt), thrust * np.sin(tilt)
        torque = np.array([
            ARM_M * (lift[0] - lift[1]), PIVOT_M * body[0] - com_aft * body[2], -ARM_M * (side[0] - side[1]),
        ])
        w += (torque - np.cross(w, INERTIA * w)) / INERTIA * DT
        v += (rot @ body / MASS - np.array([0.0, 0.0, GRAVITY])) * DT
        p += v * DT
        if p[2] < 0.062:  # feet on the floor: no further tipping, the touchdown logic finishes the landing
            p[2], v[:], w[:] = 0.062, 0.0, 0.0
        rate = np.array([
            [0.0, -w[0], -w[1], -w[2]], [w[0], 0.0, w[2], -w[1]], [w[1], -w[2], 0.0, w[0]], [w[2], w[1], -w[0], 0.0],
        ])
        q = q + 0.5 * DT * rate @ q
        q /= np.linalg.norm(q)
        if track is not None:
            track.append((t, *p, *rot[2]))
        if t >= fault_s:
            worst = max(worst, math.degrees(math.acos(np.clip(quat_to_rotmat(q).reshape(3, 3)[2, 2], -1.0, 1.0))))
            vz_min = min(vz_min, float(v[2]))
        if worst > 45.0:
            break
    lib.node_free(node)
    return worst, landed, vz_min, control, modes


@pytest.mark.parametrize("servo_delay_s", [0.020, 0.050])
@pytest.mark.parametrize("fault", ["pilot_down", "low_battery", "flow", "host_silent"])
def test_descent_stays_upright_with_real_actuator_delay(node_lib, fault, servo_delay_s):
    worst, landed, vz_min, control, modes = fly(node_lib, fault, servo_delay_s)
    assert not control.kill_reason
    assert worst < 12.0, f"{fault}: tilted {worst:.1f} deg"
    # The F405 takeover descends on an open-loop collective and this plant has no ground effect.
    assert landed and vz_min > (-1.0 if fault == "host_silent" else -0.5)
    if fault != "host_silent":
        assert "fc_handoff" not in modes


@pytest.mark.parametrize("balance_deg", [2.4, 4.5])  # measured on 2027-01-01 and 2027-01-02
def test_flow_loss_does_not_run_backward_with_an_aft_cg(node_lib, balance_deg):
    track = []
    worst, landed, _, control, _ = fly(
        node_lib, "flow", 0.035, kick=0.0, com_aft=PIVOT_M * math.tan(math.radians(balance_deg)), track=track,
    )
    t, x = np.array(track)[:, 0], np.array(track)[:, 1]
    lost = x[t >= 1.0] - x[t >= 1.0][0]
    assert landed and worst < 12.0
    # The 7542449 code ran back 0.4-0.9 m here.
    assert np.abs(lost[: round(2.0 / DT)]).max() < 0.20, f"moved {lost.min():+.2f}/{lost.max():+.2f} m"
    assert abs(math.degrees(control.auto_trim.balance_tilt_rad) - balance_deg) < 1.0  # from 4.5 in 1 s


@pytest.mark.parametrize("fault", ["pilot_down", "flow"])
def test_pilot_can_steer_during_the_landing(node_lib, fault):
    def forward(stick):
        track = []
        worst, landed, *_ = fly(node_lib, fault, 0.035, kick=0.0, stick=stick, track=track)
        assert landed and worst < 15.0
        t, x = np.array(track)[:, 0], np.array(track)[:, 1]
        return x[-1] - x[t >= 1.0][0]

    assert forward(1.0) - forward(0.0) > 0.15
    assert forward(-1.0) - forward(0.0) < -0.15


@pytest.mark.parametrize("rest", [(7.0, 0.5), (15.0, 0.0), (-12.0, 0.0), (7.0, 4.0), (0.0, -10.0)])
@pytest.mark.parametrize("balance_deg", [2.4, 4.5])
def test_takeoff_from_a_tilted_rest_levels_itself(node_lib, rest, balance_deg):
    """flight_20240618_045334 sat 8.7 deg nose-up, left the ground at 15 deg and ran backward."""
    track = []
    *_, control, _ = fly(
        node_lib, "none", 0.035, kick=0.0, track=track, rest=rest,
        com_aft=PIVOT_M * math.tan(math.radians(balance_deg)),
    )
    t, x, y, z, r20, r21, r22 = np.array(track).T
    nose_up, roll = np.degrees(np.arcsin(r20)), np.degrees(np.arctan2(r21, r22))
    off = np.argmax(z > 0.11)
    assert off and not control.kill_reason and z[-1] > 0.20, "did not stay airborne"
    # Nose-down rest overshoots most: the 50 mm lever arm is slow to stop the nose coming up.
    assert np.degrees(np.arccos(r22[off:])).max() < max(map(abs, rest)) + 6.0
    settled = t > t[-1] - 1.0  # before that it may still lean to fly back to the launch point
    assert np.abs(roll[settled]).max() < 2.0 and np.abs(nose_up[settled] - balance_deg).max() < 3.0
    assert math.hypot(x[-1] - x[off], y[-1] - y[off]) < 0.15
    assert np.abs(x - x[off])[off:].max() < 0.30 and np.abs(y - y[off])[off:].max() < 0.06 + 0.04 * abs(rest[1])


def test_short_flow_dropout_keeps_hovering(node_lib):
    worst, landed, _, control, modes = fly(node_lib, "flow_blink", 0.050, end_s=2.5)
    assert worst < 12.0 and not landed
    assert set(modes) == {"flight"} and not control.fault_forced_land


def test_flow_loss_lands_under_host_control_but_range_loss_still_hands_over():
    def step(control, flow=0.0, rng=0.0):
        state = FlightState(
            np.array([0.0, 0.0, 0.30]), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.zeros(3),
            np.zeros(2), np.zeros(2), np.full(2, 10.5), 0.30 - TRUNK_TO_FOOT_Z_M, range_age_s=rng, flow_age_s=flow,
        )
        return control.step(state, HOME_POSE_14, np.zeros(14), FlightCommandInput(), vbat_v=23.0)

    control = hover_controller()
    assert step(control, flow=HOVER_FLOW_LOSS_LAND_S - CTRL_DT).submode == "flight"
    out = step(control, flow=HOVER_FLOW_LOSS_LAND_S)
    assert out.submode == "autoland" and out.edf_active and control.fault_forced_land
    assert step(control).submode == "autoland"  # latched once flow returns

    assert step(hover_controller(), rng=3 * CTRL_DT).submode == "fc_handoff"
    control = hover_controller()
    control.hover_only = False  # other flight modes keep the immediate handover
    assert step(control, flow=3 * CTRL_DT).submode == "fc_handoff"


def test_arming_voltage_leaves_room_for_the_measured_hover_sag():
    # 2027-01-01/02 logs: hover sag 1.7-2.1 V, liftoff peaks 2.4-2.6 V sustained.
    assert MIN_FLIGHT_VBAT_V - 2.6 >= CRIT_VBAT_V
