"""Optical-flow scale checked against the filmed backward drift of flight_20240618_065055."""

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from wonderduck_flight.estimator import FlightStateEstimator
from wonderduck_flight.pico_i2c import PicoFault, PicoMode, PicoPhase, PicoTelemetry
from wonderduck_flight.web_console import WebConsoleConfig

LOG = Path(__file__).resolve().parents[3] / "flight_logs/2027-01-01/flight_20240618_065055.csv"


@pytest.mark.skipif(not LOG.exists(), reason="flight logs not present")
def test_estimator_reports_the_filmed_backward_drift():
    cfg = WebConsoleConfig(assets_dir=LOG.parent)
    est = FlightStateEstimator(
        flow_axis_sign=cfg.flow_axis_sign, flow_swap_xy=cfg.flow_swap_xy, flow_max_weight=cfg.flow_max_weight,
        flow_gyro_gate_rad_s=cfg.flow_gyro_gate_rad_s, flow_rot_scale=cfg.flow_rot_scale,
        flow_accel_bias_gain=cfg.flow_accel_bias_gain, use_baro=False,
    )
    with LOG.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    lift = next(i for i, r in enumerate(rows) if float(r["cmd_fL_n"]) > 4.0 and float(r["tof_mm"]) > 95.0)
    act, forward = np.zeros(2), 0.0
    for i in range(lift - 100, len(rows)):
        value = {k: float(v) for k, v in rows[i].items() if k not in (
            "fc_mode", "fc_phase", "fc_fault", "ctrl_phase", "ctrl_submode", "kill_reason") and v not in ("", "None")}
        if value["t_s"] - float(rows[lift]["t_s"]) > 2.13:  # furthest back in the video
            break
        dt = value["dt_ms"] / 1000.0
        act += (1.0 - math.exp(-dt / 0.042)) * (np.array([value["cmd_fL_n"], value["cmd_fR_n"]]) - act)
        tilt = math.radians(value["meas_tiltL_deg"]), math.radians(value["meas_tiltR_deg"])
        frame = PicoTelemetry(
            version=4, seq=i & 255, mode=PicoMode.FLIGHT, phase=PicoPhase.ACTIVE, fault=PicoFault.OK,
            imu_ok=True, tof_valid=bool(value["tof_ok"]), flow_valid=bool(value["flow_ok"]), baro_ok=False,
            servo_l_ok=True, servo_r_ok=True, interlock_closed=True, vbat_low=False, vbat_crit=False,
            vbat_v=value["vbat_v"], tof_m=value["tof_mm"] / 1000.0, flow_vx_cms_at_1m=value["flow_vx"],
            flow_vy_cms_at_1m=value["flow_vy"], flow_quality=int(value["flow_q"]), baro_alt_m=0.0,
            accel_mps2=(value["ax"], value["ay"], value["az"]), gyro_rad_s=(value["gx"], value["gy"], value["gz"]),
            tilt_l_rad=tilt[0], tilt_r_rad=tilt[1], rx_time_s=value["t_s"],
        )
        state = est.update(frame, None, tilt, act, dt=dt)
        if i >= lift:
            rot = state.rotmat
            yaw = math.atan2(rot[3], rot[0])
            forward += (math.cos(yaw) * state.vel_world[0] + math.sin(yaw) * state.vel_world[1]) * dt
    # Video: 0.41 m back (+-10 %). The old 1.65 coefficient reported about 0.26 m.
    assert -0.47 < forward < -0.33, f"estimated {forward:.2f} m"
