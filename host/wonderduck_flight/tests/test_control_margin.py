"""Flight envelope and sensor-loss behavior with the deployed policy."""

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest

from wonderduck_flight.constants import CRIT_VBAT_V, CTRL_DT, GRAVITY, HOME_POSE_14, TRUNK_TO_FOOT_Z_M
from wonderduck_flight.controller import WonderDuckFlightController
from wonderduck_flight.estimator import FlightStateEstimator
from wonderduck_flight.flight_feedback import FlightState, autoland_controls
from wonderduck_flight.hw_wonderduck import FlightCommandInput
from wonderduck_flight.pico_i2c import MockPicoTransport, PicoFlightLink
from wonderduck_flight.thrust_cal import ThrustCalibration


@pytest.fixture
def control():
    assets = Path(__file__).resolve().parents[3] / "host" / "policies"
    return WonderDuckFlightController(assets, load_ground_onnx=False)


def state(clearance, vz=0.0):
    return FlightState(
        np.array([0.0, 0.0, clearance + TRUNK_TO_FOOT_Z_M]), np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, vz]), np.zeros(3), np.zeros(2), np.zeros(2), np.zeros(2), clearance,
    )


def step(control, st, cmd, **kwargs):
    return control.step(st, HOME_POSE_14, np.zeros(14), cmd, **kwargs)


@pytest.mark.parametrize("cap, voltage", [(0.75, 22.2), (0.95, 19.4)])
def test_lift_loss_forces_landing_even_with_stick_up(control, cap, voltage):
    cal = ThrustCalibration()
    up = FlightCommandInput(up=1.0)
    control.update_live_peak_thrust(cal.max_available_force(cap, 24.6))
    assert step(control, state(0.0), up).phase == "takeoff"
    assert step(control, state(0.35), up).phase == "air"
    control.update_live_peak_thrust(cal.max_available_force(cap, voltage))
    assert step(control, state(0.35), up, vbat_v=voltage).submode == "flight"
    for _ in range(10):
        out = step(control, state(0.35), up, vbat_v=voltage)
    assert out.submode == "autoland"
    assert not control.confirm_battery_swap()
    for _ in range(15):
        out = step(control, state(0.0), up, vbat_v=voltage, grounded_hint=True)
    assert not out.edf_active and out.phase == "ground"
    if voltage < CRIT_VBAT_V:
        control.reset()
        control.update_live_peak_thrust(cal.max_available_force(cap, 24.6))
        assert control.vbat_landed_lock
        assert not step(control, state(0.0), up, vbat_v=24.6).edf_active
        assert control.confirm_battery_swap()
        assert step(control, state(0.0), up, vbat_v=24.6).phase == "takeoff"
    else:
        assert control.fault_landed_lock


def test_established_ground_contact_ends_climb_with_recovered_voltage(control):
    control.phase = "air"
    up = FlightCommandInput(up=1.0)
    assert step(control, state(0.0), up, grounded_hint=True).edf_active
    assert step(control, state(0.30), up, grounded_hint=False).edf_active
    for _ in range(80):
        out = step(control, state(0.0), up, grounded_hint=True)
    assert out.phase == "ground" and not out.edf_active


def test_ground_flip_and_spacewalk_share_launch_gate(control):
    flip = FlightCommandInput(req_flip=True)
    walk = FlightCommandInput(req_toggle_spacewalk=True, vx_twist=0.20)
    assert control.ground_thrust_requested(flip)
    assert control.ground_thrust_requested(walk)
    control.update_live_peak_thrust(ThrustCalibration().max_available_force(0.60, 25.2))
    assert not step(control, state(0.0), flip).edf_active
    control.sessions["spacewalk"] = object()  # A blocked launch must not invoke the actor.
    assert not step(control, state(0.0), walk).edf_active
    assert not control.sw_active
    control.update_live_peak_thrust(ThrustCalibration().max_available_force(0.95, 25.2))
    control.post_land_cooldown_until = 1.0
    assert not step(control, state(0.0), flip).edf_active
    control.post_land_cooldown_until = 0.0
    assert step(control, state(0.0), flip).submode == "spin360"


def test_spacewalk_loses_lift_reserve_and_stops(control):
    class Walk:
        def run(self, obs):
            return np.r_[np.zeros(14), 0.75, 0.75, 0.0, 0.0]

    control.sessions["spacewalk"] = Walk()
    control.spacewalk = True
    forward = FlightCommandInput(vx_twist=0.2)
    assert step(control, state(0.0), forward).edf_active
    control.update_live_peak_thrust(ThrustCalibration().max_available_force(0.75, 22.2))
    for _ in range(10):
        out = step(control, state(0.0), forward, vbat_v=22.2)
    assert not out.edf_active and control.fault_landed_lock
    assert not control.sw_active


def test_toss_requires_room_for_freefall_and_braking(control):
    control.toss_to_hover = True
    control.update_live_peak_thrust(ThrustCalibration().max_available_force(0.95, 22.2))
    height = control.toss_required_clearance_m()
    assert height > 1.20
    assert height > control.toss_required_clearance_m(delay_ms=140)
    assert math.isinf(control.toss_required_clearance_m(peak_thrust_n=10.0))
    for start, catches in ((1.13, False), (height + 0.10, True)):
        control.reset()
        for tick in range(1, 13):
            t = tick * CTRL_DT
            st = state(start - 0.5 * GRAVITY * t**2, -GRAVITY * t)
            out = step(control, st, FlightCommandInput(), accel_norm_mps2=0.0)
            if tick < 12:
                assert not out.edf_active
        assert out.edf_active == catches


def test_toss_brakes_above_the_ceiling_and_settles_without_touching(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "sim/flight"))
    from verify_flight_stack import TOSS_CASES, compile_node, fly, summarize

    node = compile_node()
    for name, config in TOSS_CASES.items():
        mass, trace = fly(node, **config)
        result = summarize(mass, trace)
        first = next(row for row in trace if row["max_pm"] > 0)
        assert first["mode"] == "toss_brake" and first["vz"] < -2.0, (name, first)
        assert first["time_s"] >= 0.8 + 0.24
        assert not any(row["feet"] for row in trace), (name, result)
        assert result["peak_pm"] <= 950
        assert trace[-1]["mode"] == "flight"
        assert .23 <= result["end_z_m"] <= .27, (name, result)
        assert abs(trace[-1]["vz"]) < .15, (name, result)


def test_height_loss_does_not_infer_touchdown_and_handover_latches(control):
    est = FlightStateEstimator()
    frame = PicoFlightLink(MockPicoTransport()).read_telemetry()
    frame = replace(frame, tof_m=0.25)
    ctrl_input = FlightCommandInput(up=1.0)
    control.phase = "air"
    for _ in range(10):
        st = est.update(frame, None, (0.0, 0.0), np.array([12.0, 12.0]))
    missing = replace(frame, tof_valid=False)
    for i in range(30):
        st = est.update(missing, None, (0.0, 0.0), np.array([12.0, 12.0]))
        out = step(control, st, ctrl_input, grounded_hint=est.grounded_est)
        assert not est.grounded_est
        if i < 2:
            assert out.submode == "flight"
        else:
            assert out.submode == "fc_handoff"
    assert out.submode == "fc_handoff" and control.fc_handoff
    assert step(control, state(0.0), ctrl_input).submode == "fc_handoff"
    assert step(control, state(0.0), FlightCommandInput(emergency_kill=True)).submode == "killed"


def test_stationary_arming_below_flow_range_does_not_accumulate_velocity():
    est = FlightStateEstimator()
    frame = PicoFlightLink(MockPicoTransport()).read_telemetry()
    frame = replace(frame, tof_m=0.068, gyro_rad_s=tuple(np.radians([1.5, -1.2, 0.8])))
    for _ in range(115):
        st = est.update(frame, None, (0.0, 0.0), np.zeros(2))
    assert est.grounded_est and np.linalg.norm(st.pos[:2]) < 0.001
    assert np.linalg.norm(st.vel_world[:2]) < 0.001
    moving = replace(frame, tof_m=0.2, flow_valid=True, flow_vx_cms_at_1m=100)
    st = est.update(moving, None, (0.0, 0.0), np.ones(2))
    assert st.vel_world[0] > 0.05


@pytest.mark.parametrize("online", [False, True])
def test_tilt_feedback_loss_or_stall_forces_landing(control, online):
    est = FlightStateEstimator()
    frame = PicoFlightLink(MockPicoTransport()).read_telemetry()
    frame = replace(frame, tof_m=0.5, tilt_l_rad=0.04)
    est.update(frame, None, (0.0, 0.0), np.zeros(2))
    if not online:
        frame = replace(frame, servo_l_ok=False, tilt_l_rad=None)
    control.phase = "air"
    for _ in range(15):
        st = est.update(frame, None, (0.60, 0.0), np.array([12.0, 12.0]))
        out = step(control, st, FlightCommandInput(up=1.0), grounded_hint=False)
    assert st.tilt_pos[0] == pytest.approx(0.04)
    assert st.tilt_fault and out.submode == "autoland"
    assert step(control, state(0.3), FlightCommandInput(up=1.0)).submode == "autoland"


def test_autoland_brakes_at_actual_acceleration_limit(control):
    peak = ThrustCalibration().max_available_force(0.95, 21.0)
    commands = autoland_controls(control.cfg, state(0.4, -0.8), 0.0, peak, 1.22, 0.4, control.weight)
    assert max(commands[:2]) == pytest.approx(peak)
