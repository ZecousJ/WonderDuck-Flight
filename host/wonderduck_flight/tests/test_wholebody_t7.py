"""SCI-rigorous unit & numerical parity tests for Twin-7 18-DoF Whole-Body Aerial RL stack.

Verifies:
  1. Theorem 1 (Exact Hover-Equilibrium Preservation & Sagittal Mirror Equivariance)
     across PETG (2.519 kg), Solid (2.802 kg), and sagged battery supply caps.
  2. Bit-for-bit numerical parity (< 1e-13) between Python `wb_flight_eval` /
     `wb_air_recover_controls` and JS `flight-feedback.js` (`wbFlightEval` /
     `wbAirRecoverControls`).
  3. Zero double-counting between `wb_rotor_delta` and legacy 4-DoF `residual` in `lqr_core`.
  4. Physical Twin-7 release parameter integrity (`policy.json`, `eso-wave.json`, `thrust_cal.json`).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wonderduck_flight.constants import HOME_POSE_14
from wonderduck_flight.flight_feedback import (
    FlightState,
    ParsedFlightPolicy,
    lqr_core,
    quat_to_rotmat,
    wb_air_recover_controls,
    wb_flight_eval,
)
from wonderduck_flight.flight_observer import FlightObserver, ParsedEsoWave

REPO_ROOT = Path(__file__).resolve().parents[3]
RELEASE_DIR = REPO_ROOT / "host/policies"
JS_FEEDBACK = REPO_ROOT.parent / "microduck-simulator/app/src/game/flight-feedback.js"


def _make_random_wb_actor(obs_dim: int, mode: str, equilibrium_zero: bool = True, seed: int = 123) -> dict:
    rng = np.random.default_rng(seed)
    d = {
        "version": 2 if equilibrium_zero else 1,
        "mode": mode,
        "obsDim": obs_dim,
        "actDim": 18,
        "freezeLimbs": False,
        "equilibriumZero": equilibrium_zero,
        "eqTiltObs": 0.002140126526,
        "rotorResScale": [2.2, 2.2, 0.16, 0.16],
        "limbScale": [0.25, 0.38, 0.48, 0.45, 0.30, 0.55, 0.45, 0.35, 0.35, 0.25, 0.38, 0.48, 0.45, 0.30],
        "0.weight": rng.normal(0.0, 0.15, size=(128, obs_dim)).tolist(),
        "0.bias": rng.normal(0.0, 0.20, size=(128,)).tolist(),
        "2.weight": rng.normal(0.0, 0.15, size=(96, 128)).tolist(),
        "2.bias": rng.normal(0.0, 0.20, size=(96,)).tolist(),
        "4.weight": rng.normal(0.0, 0.25, size=(18, 96)).tolist(),
        "4.bias": rng.normal(0.0, 0.35, size=(18,)).tolist(),
    }
    return d


def _load_release_policy() -> dict:
    p = RELEASE_DIR / "policy.json"
    if not p.exists():
        pytest.skip("Twin-7 release policy.json not found")
    return json.loads(p.read_text(encoding="utf-8"))


def test_theorem1_exact_equilibrium_zero_and_mirror_equivariance() -> None:
    raw = _load_release_policy()
    pdict = _make_random_wb_actor(69, "wb_flight_18dof", equilibrium_zero=True, seed=77)
    raw["wholeBodyAirActor"] = pdict
    cfg = ParsedFlightPolicy(raw)

    peak = 19.496394
    eq_tilt = pdict["eqTiltObs"] / 1.5
    # Test across PETG (24.71 N), Solid (27.49 N), and sagged 22.2 V battery (avail=30.84 N)
    for weight, avail in ((24.707544, 2.0 * peak), (27.488052, 2.0 * peak), (24.707544, 30.8418)):
        yaw = 0.42
        st_eq = FlightState(
            pos=np.array([0.1, -0.2, 0.65]),
            quat=np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]),
            vel_world=np.zeros(3),
            omega_body=np.zeros(3),
            tilt_pos=np.array([eq_tilt, eq_tilt]),
            tilt_vel=np.zeros(2),
            act=np.array([0.5 * weight, 0.5 * weight]),
            foot_clearance=0.5,
        )
        res = wb_flight_eval(
            cfg, st_eq, HOME_POSE_14, np.zeros(14), HOME_POSE_14,
            x=0.1, y=-0.2, z=0.65, yaw=yaw, peak=peak,
            vx=0.0, vy=0.0, speed=0.0, weight=weight, available=avail,
            prev_act_18=np.zeros(18),
        )
        assert res is not None
        act18, r_d, l_d = res
        assert float(np.max(np.abs(act18))) < 1e-14
        assert float(np.max(np.abs(r_d))) < 1e-14
        assert float(np.max(np.abs(l_d))) < 1e-14

    # Sagittal mirror equivariance under arbitrary perturbed 3D attitude + velocity + limb deflection
    rng = np.random.default_rng(99)
    roll, pitch, yaw = 0.18, -0.14, 0.0
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    q = np.array([cr * cp, sr * cp, cr * sp, -sr * sp])
    qm = np.array([cr * cp, -sr * cp, cr * sp, sr * sp])  # mirror roll -> -roll

    leg_perm = np.array([9, 10, 11, 12, 13, 5, 6, 7, 8, 0, 1, 2, 3, 4])
    leg_sign = np.array([-1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, -1, -1, -1], dtype=np.float64)
    act_perm = np.array([1, 0, 3, 2] + [4 + int(i) for i in leg_perm])
    act_sign = np.array([1, 1, 1, 1] + leg_sign.tolist(), dtype=np.float64)

    j_rel = rng.uniform(-0.2, 0.2, size=14)
    dj = rng.uniform(-1.0, 1.0, size=14)
    prev = rng.uniform(-0.4, 0.4, size=18)

    st = FlightState(
        pos=np.array([0.2, 0.15, 0.6]), quat=q,
        vel_world=np.array([0.4, 0.3, -0.1]), omega_body=np.array([0.7, -0.5, 0.4]),
        tilt_pos=np.array([0.09, -0.04]), tilt_vel=np.array([0.3, -0.2]),
        act=np.array([14.1, 10.9]), foot_clearance=0.45,
    )
    st_m = FlightState(
        pos=np.array([0.2, -0.15, 0.6]), quat=qm,
        vel_world=np.array([0.4, -0.3, -0.1]), omega_body=np.array([-0.7, -0.5, -0.4]),
        tilt_pos=np.array([-0.04, 0.09]), tilt_vel=np.array([-0.2, 0.3]),
        act=np.array([10.9, 14.1]), foot_clearance=0.45,
    )
    a1, _, _ = wb_flight_eval(cfg, st, HOME_POSE_14 + j_rel, dj, HOME_POSE_14, 0.0, 0.0, 0.55, 0.0, peak, 0.1, 0.08, 0.0, 24.71, 2 * peak, prev)
    a2, _, _ = wb_flight_eval(cfg, st_m, HOME_POSE_14 + j_rel[leg_perm] * leg_sign, dj[leg_perm] * leg_sign, HOME_POSE_14, 0.0, 0.0, 0.55, 0.0, peak, 0.1, -0.08, 0.0, 24.71, 2 * peak, prev[act_perm] * act_sign)
    assert float(np.max(np.abs(a2 - a1[act_perm] * act_sign))) < 1e-13


def test_wb_rotor_replaces_legacy_residual_without_double_counting() -> None:
    raw = _load_release_policy()
    cfg = ParsedFlightPolicy(raw)
    st = FlightState(
        pos=np.array([0.08, -0.05, 0.52]),
        quat=np.array([0.99, 0.08, -0.06, 0.05]),
        vel_world=np.array([0.2, -0.15, 0.05]),
        omega_body=np.array([0.3, -0.2, 0.1]),
        tilt_pos=np.array([0.02, -0.01]),
        tilt_vel=np.array([0.1, -0.1]),
        act=np.array([12.5, 12.2]),
        foot_clearance=0.40,
    )
    st.quat /= np.linalg.norm(st.quat)
    delta = np.array([0.6, -0.5, 0.04, -0.03])
    u_base = lqr_core(cfg, st, 0.0, 0.0, 0.55, 0.0, 19.496394, use_flight_actor=True, wb_rotor_delta=np.zeros(4))
    u_wb = lqr_core(cfg, st, 0.0, 0.0, 0.55, 0.0, 19.496394, use_flight_actor=True, wb_rotor_delta=delta)
    # Exact additive delta without any legacy actor contribution!
    np.testing.assert_allclose(u_wb - u_base, delta, atol=1e-12)


@pytest.mark.skipif(not JS_FEEDBACK.exists() or shutil.which("node") is None, reason="JS simulator or node missing")
def test_js_python_bit_for_bit_parity_flight_and_recover() -> None:
    raw = _load_release_policy()
    p_flight = _make_random_wb_actor(69, "wb_flight_18dof", equilibrium_zero=True, seed=11)
    p_rec = _make_random_wb_actor(65, "wb_air_recover_18dof", equilibrium_zero=False, seed=22)
    raw["wholeBodyAirActor"] = p_flight
    raw["wbAirRecoverActor"] = p_rec
    cfg = ParsedFlightPolicy(raw)

    rng = np.random.default_rng(5)
    q = np.array([0.85, 0.32, -0.28, 0.30])
    q /= np.linalg.norm(q)
    st = FlightState(
        pos=np.array([0.18, -0.22, 0.72]), quat=q,
        vel_world=np.array([0.6, -0.4, -0.35]), omega_body=np.array([1.2, -0.9, 0.5]),
        tilt_pos=np.array([0.12, -0.07]), tilt_vel=np.array([0.5, -0.4]),
        act=np.array([15.0, 10.5]), foot_clearance=0.55,
    )
    j14 = HOME_POSE_14 + rng.uniform(-0.2, 0.2, size=14)
    dj14 = rng.uniform(-1.5, 1.5, size=14)
    prev18 = rng.uniform(-0.6, 0.6, size=18)
    peak, weight, avail = 19.496394, 24.707544, 38.992788

    fa, fr, fl = wb_flight_eval(cfg, st, j14, dj14, HOME_POSE_14, 0.05, -0.03, 0.6, 0.25, peak, 0.2, -0.1, 0.0, weight, avail, prev18)
    ra, rc, rl = wb_air_recover_controls(cfg, st, j14, dj14, HOME_POSE_14, peak, 1.48, 0.55, weight, peak, prev18)

    payload = {
        "policy": {"wholeBodyAirActor": p_flight, "wbAirRecoverActor": p_rec, "trim": raw["trim"]},
        "pos": st.pos.tolist(), "quat": st.quat.tolist(), "rotmat": st.rotmat.tolist(),
        "vel_world": st.vel_world.tolist(), "omega_body": st.omega_body.tolist(),
        "tilt_pos": st.tilt_pos.tolist(), "tilt_vel": st.tilt_vel.tolist(), "act": st.act.tolist(),
        "j14": j14.tolist(), "dj14": dj14.tolist(), "home": HOME_POSE_14.tolist(), "prev18": prev18.tolist(),
        "ref": {"x": 0.05, "y": -0.03, "z": 0.6, "yaw": 0.25, "vx": 0.2, "vy": -0.1, "speed": 0.0},
        "peak": peak, "weight": weight, "available": avail,
    }
    js_code = f"""
    import fs from 'node:fs';
    import {{ wbFlightEval, wbAirRecoverControls }} from {json.dumps(str(JS_FEEDBACK))};
    const p = JSON.parse(fs.readFileSync(0, 'utf8'));
    const qpos = new Float64Array(40), qvel = new Float64Array(40);
    qpos.set(p.pos, 0); qpos.set(p.quat, 3);
    qpos[7] = p.tilt_pos[0]; qpos[8] = p.tilt_pos[1];
    qvel.set(p.vel_world, 0); qvel.set(p.omega_body, 3);
    qvel[6] = p.tilt_vel[0]; qvel[7] = p.tilt_vel[1];
    const sq = [], sd = [];
    for (let i = 0; i < 14; i++) {{ qpos[10+i] = p.j14[i]; qvel[10+i] = p.dj14[i]; sq.push(10+i); sd.push(10+i); }}
    const data = {{ qpos, qvel, xmat: new Float64Array(p.rotmat), act: p.act }};
    const tilt = [{{qposadr:7, dofadr:6}}, {{qposadr:8, dofadr:7}}];
    const f = wbFlightEval(p.policy, data, tilt, 0, sq, sd, p.home, p.ref, p.peak, p.weight, p.available, p.prev18);
    const r = wbAirRecoverControls(p.policy, data, tilt, 0, sq, sd, p.home, p.peak, 1.48, 0.55, p.weight, p.peak, p.prev18);
    console.log(JSON.stringify({{
      fa: Array.from(f.act18), fr: Array.from(f.rotorDelta), fl: Array.from(f.limbDelta),
      ra: Array.from(r.act18), rc: Array.from(r.cmds), rl: Array.from(r.limbDelta),
    }}));
    """
    res = subprocess.run(["node", "--input-type=module", "-e", js_code], input=json.dumps(payload), capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    np.testing.assert_allclose(fa, out["fa"], atol=1e-13)
    np.testing.assert_allclose(fr, out["fr"], atol=1e-13)
    np.testing.assert_allclose(fl, out["fl"], atol=1e-13)
    np.testing.assert_allclose(ra, out["ra"], atol=1e-13)
    np.testing.assert_allclose(rc, out["rc"], atol=1e-13)
    np.testing.assert_allclose(rl, out["rl"], atol=1e-13)


def test_t7_v3_head_envelope_limits_and_hardware_clamp() -> None:
    """Enforce Twin-7 PETG v3 head/neck clearance envelope from checks/head.json."""
    from wonderduck_flight.constants import (
        HOME_POSE_15,
        JOINT_LIMITS_15,
        T7_V3_NECK_HOME_DEG,
        T7_V3_NECK_PITCH_MAX_DEG,
        T7_V3_YAW_AT_LIMIT_ROLL17_DEG,
        clamp_t7_v3_head_envelope_14,
        clamp_t7_v3_head_envelope_15,
    )
    from wonderduck_flight.hw_wonderduck import HxServoBus, hx_decode_position

    d2r = math.pi / 180.0
    # 1. Hard neck_pitch upper limit is 27.5 deg in JOINT_LIMITS_15
    assert abs(math.degrees(float(JOINT_LIMITS_15[5, 1])) - T7_V3_NECK_PITCH_MAX_DEG) < 1e-9

    # 2. At HOME neck_pitch (23.55 deg), full +/-120 deg yaw & +/-17 deg roll remain allowed
    at_home = HOME_POSE_14.copy()
    at_home[7] = 120.0 * d2r
    at_home[8] = 17.0 * d2r
    c_home = clamp_t7_v3_head_envelope_14(at_home)
    assert abs(math.degrees(c_home[5]) - T7_V3_NECK_HOME_DEG) < 1e-6
    assert abs(math.degrees(c_home[7]) - 120.0) < 1e-6
    assert abs(math.degrees(c_home[8]) - 17.0) < 1e-6

    # 3. Excessive neck_pitch (45 deg) clamps to 27.5 deg; at roll=0 full +/-120 deg yaw stays allowed
    p_roll0 = HOME_POSE_14.copy()
    p_roll0[5] = 45.0 * d2r
    p_roll0[6] = 20.0 * d2r
    p_roll0[7] = -120.0 * d2r
    p_roll0[8] = 0.0
    c_roll0 = clamp_t7_v3_head_envelope_14(p_roll0)
    assert abs(math.degrees(c_roll0[5]) - 27.5) < 1e-6
    assert abs(math.degrees(c_roll0[6]) - 20.0) < 1e-6
    assert abs(math.degrees(c_roll0[7]) - (-120.0)) < 1e-6

    # 4. At neck_pitch=27.5 deg & |head_roll|=17 deg, |head_yaw| clamps to <= 51.3 deg
    for sign in (-1.0, 1.0):
        p_roll17 = HOME_POSE_14.copy()
        p_roll17[5] = 45.0 * d2r
        p_roll17[6] = 20.0 * d2r
        p_roll17[7] = sign * 120.0 * d2r
        p_roll17[8] = sign * 17.0 * d2r
        c_roll17 = clamp_t7_v3_head_envelope_14(p_roll17)
        assert abs(math.degrees(c_roll17[5]) - 27.5) < 1e-6
        assert abs(math.degrees(c_roll17[7]) - sign * T7_V3_YAW_AT_LIMIT_ROLL17_DEG) < 1e-6

    # 5. Backward head_pitch guard: at neck_pitch=27.5 deg, head_pitch cannot drop below 20.0 deg
    p_back = HOME_POSE_14.copy()
    p_back[5] = 27.5 * d2r
    p_back[6] = -30.0 * d2r
    c_back = clamp_t7_v3_head_envelope_14(p_back)
    assert abs(math.degrees(c_back[6]) - 20.0) < 1e-6

    # 6. Hardware write_targets_14 enforces coupled envelope before encoding HX raw counts
    sent_packets: list[bytes] = []
    bus = object.__new__(HxServoBus)
    bus._write_all = lambda data: sent_packets.append(data)
    bad_targets = HOME_POSE_14.copy()
    bad_targets[5] = 50.0 * d2r
    bad_targets[6] = -45.0 * d2r
    bad_targets[7] = 110.0 * d2r
    bad_targets[8] = 17.0 * d2r
    bus.write_targets_14(bad_targets)
    assert len(sent_packets) == 1
    pkt = sent_packets[0]
    # Decode raw positions from SYNC_WRITE payload: [ff, ff, fe, len, 0x83, addr, width, (id, lo, hi)*15, chk]
    payload = pkt[7:-1]
    raw_by_idx = [int.from_bytes(payload[3 * i + 1 : 3 * i + 3], "little") for i in range(15)]
    assert math.degrees(hx_decode_position(5, raw_by_idx[5])) <= 27.5 + 0.15
    assert math.degrees(hx_decode_position(6, raw_by_idx[6])) >= 20.0 - 0.15
    assert abs(math.degrees(hx_decode_position(7, raw_by_idx[7]))) <= T7_V3_YAW_AT_LIMIT_ROLL17_DEG + 0.15

    # 15-joint helper agrees with HOME_POSE_15 unchanged
    np.testing.assert_allclose(clamp_t7_v3_head_envelope_15(HOME_POSE_15), HOME_POSE_15, atol=1e-12)


def test_t7_v3_defaults_loaded_from_airframe_and_thrust_cal() -> None:
    """Host runtime defaults to Twin-7 PETG v3 (2.439 kg, 0.055 s tau, XING2 2809 LUT)."""
    from wonderduck_flight.cli import build_parser
    from wonderduck_flight.constants import TWIN7_FLIGHT_CAP_N, TWIN7_ROBOT_MASS_KG, TWIN7_THRUST_TAU_S, load_airframe_defaults
    from wonderduck_flight.controller import WonderDuckFlightController
    from wonderduck_flight.web_console import FlightWebRuntime, WebConsoleConfig

    airframe = json.loads((RELEASE_DIR / "airframe.json").read_text(encoding="utf-8"))
    assert airframe["variant"] == "T7-PETG-v3-21700"
    assert abs(airframe["petg_mass_kg"] - TWIN7_ROBOT_MASS_KG) < 1e-6

    m, p, tau = load_airframe_defaults(RELEASE_DIR)
    assert abs(m - TWIN7_ROBOT_MASS_KG) < 1e-6
    assert abs(p - TWIN7_FLIGHT_CAP_N) < 1e-6
    assert abs(tau - TWIN7_THRUST_TAU_S) < 1e-9

    ctrl = WonderDuckFlightController(RELEASE_DIR, load_ground_onnx=False)
    assert abs(ctrl.mass - TWIN7_ROBOT_MASS_KG) < 1e-6
    assert abs(ctrl.nominal_peak_thrust - TWIN7_FLIGHT_CAP_N) < 1e-6

    parser = build_parser()
    run_args = parser.parse_args(["run", "--assets", str(RELEASE_DIR), "--sim"])
    assert run_args.mass_kg is None
    web_args = parser.parse_args(["web", "--assets", str(RELEASE_DIR), "--sim"])
    assert web_args.mass_kg is None

    rt = FlightWebRuntime(WebConsoleConfig(assets_dir=RELEASE_DIR, sim=True))
    assert abs(rt.controller.mass - TWIN7_ROBOT_MASS_KG) < 1e-6
    assert abs(rt.spool.tau_s - TWIN7_THRUST_TAU_S) < 1e-9
    assert abs(rt.cal.nominal_vbat_v - 23.56) < 1e-6
    rt.pico.close()


def test_twin7_release_physics_and_eso_consistency() -> None:
    raw = _load_release_policy()
    eso = json.loads((RELEASE_DIR / "eso-wave.json").read_text(encoding="utf-8"))
    cal = json.loads((RELEASE_DIR / "thrust_cal.json").read_text(encoding="utf-8"))
    # PETG mass = 2.518608 kg -> weight = 24.70754 N
    assert abs(sum(raw["trim"][:2]) - 24.7075489) < 1e-3
    assert abs(cal["thrust_l_n"][-1] - 20.52252) < 1e-3
    assert abs(cal["thrust_r_n"][-1] - 20.52252) < 1e-3
    assert abs(eso["comX"] - (-0.0506029569)) < 1e-5
    assert abs(eso["comZ"] - 0.0447255062) < 1e-5
    parsed_eso = ParsedEsoWave(eso)
    parsed_eso.check()
    obs = FlightObserver(
        0.02, com_x=parsed_eso.com_x, com_z=parsed_eso.com_z,
        roll_torque_gain=parsed_eso.roll_torque_gain, diff_per_alpha=parsed_eso.diff_per_alpha,
    )
    rm = quat_to_rotmat(np.array([1.0, 0.0, 0.0, 0.0]))
    for tick in range(5):
        obs.update(tick * 0.02, rm, np.zeros(3), np.zeros(3), np.zeros(2), np.array([12.354, 12.354]), 24.7075, True)
    res = obs.compute(parsed_eso, 0.0, 1.0, 24.7075, 38.9928, use_flight_actor=True)
    assert res is not None and abs(res["tiltFf"]) < 1e-6 and abs(res["diffBias"]) < 1e-6


@pytest.mark.skipif(not JS_FEEDBACK.exists() or shutil.which("node") is None, reason="JS simulator or node missing")
def test_deployed_release_policy_js_python_parity() -> None:
    """Verify real deployed release/policy.json (wholeBodyAirActor + wbAirRecoverActor) parity < 1e-13."""
    raw = _load_release_policy()
    assert "wholeBodyAirActor" in raw and raw["wholeBodyAirActor"].get("equilibriumZero") is True
    assert "wbAirRecoverActor" in raw and raw["wbAirRecoverActor"].get("obsDim") == 65
    cfg = ParsedFlightPolicy(raw)

    peak, weight, avail = 19.496394, 24.707544, 38.992788
    # Exact Theorem-1 equilibrium zero check on deployed WB18-360
    eq_tilt = float(raw["wholeBodyAirActor"]["eqTiltObs"]) / 1.5
    st_eq = FlightState(
        pos=np.array([0.0, 0.0, 0.55]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
        vel_world=np.zeros(3), omega_body=np.zeros(3),
        tilt_pos=np.array([eq_tilt, eq_tilt]), tilt_vel=np.zeros(2),
        act=np.array([weight / 2.0, weight / 2.0]), foot_clearance=0.45,
    )
    a_eq, r_eq, l_eq = wb_flight_eval(cfg, st_eq, HOME_POSE_14, np.zeros(14), HOME_POSE_14, 0.0, 0.0, 0.55, 0.0, peak, 0.0, 0.0, 0.0, weight, avail, np.zeros(18))
    assert float(np.max(np.abs(a_eq))) < 1e-14
    assert float(np.max(np.abs(r_eq))) < 1e-14
    assert float(np.max(np.abs(l_eq))) < 1e-14

    rng = np.random.default_rng(20261220)
    q = np.array([0.88, 0.25, -0.22, 0.34]); q /= np.linalg.norm(q)
    st = FlightState(
        pos=np.array([0.14, -0.19, 0.68]), quat=q,
        vel_world=np.array([0.5, -0.35, -0.25]), omega_body=np.array([0.9, -0.7, 0.4]),
        tilt_pos=np.array([0.10, -0.05]), tilt_vel=np.array([0.4, -0.3]),
        act=np.array([14.2, 11.1]), foot_clearance=0.50,
    )
    j14 = HOME_POSE_14 + rng.uniform(-0.18, 0.18, size=14)
    dj14 = rng.uniform(-1.2, 1.2, size=14)
    prev18 = rng.uniform(-0.5, 0.5, size=18)

    fa, fr, fl = wb_flight_eval(cfg, st, j14, dj14, HOME_POSE_14, 0.04, -0.02, 0.60, 0.20, peak, 0.15, -0.1, 0.0, weight, avail, prev18)
    ra, rc, rl = wb_air_recover_controls(cfg, st, j14, dj14, HOME_POSE_14, peak, 1.48, 0.50, weight, peak, prev18)

    payload = {
        "policy": {"wholeBodyAirActor": raw["wholeBodyAirActor"], "wbAirRecoverActor": raw["wbAirRecoverActor"], "trim": raw["trim"]},
        "pos": st.pos.tolist(), "quat": st.quat.tolist(), "rotmat": st.rotmat.tolist(),
        "vel_world": st.vel_world.tolist(), "omega_body": st.omega_body.tolist(),
        "tilt_pos": st.tilt_pos.tolist(), "tilt_vel": st.tilt_vel.tolist(), "act": st.act.tolist(),
        "j14": j14.tolist(), "dj14": dj14.tolist(), "home": HOME_POSE_14.tolist(), "prev18": prev18.tolist(),
        "ref": {"x": 0.04, "y": -0.02, "z": 0.60, "yaw": 0.20, "vx": 0.15, "vy": -0.1, "speed": 0.0},
        "peak": peak, "weight": weight, "available": avail,
    }
    js_code = f"""
    import fs from 'node:fs';
    import {{ wbFlightEval, wbAirRecoverControls }} from {json.dumps(str(JS_FEEDBACK))};
    const p = JSON.parse(fs.readFileSync(0, 'utf8'));
    const qpos = new Float64Array(40), qvel = new Float64Array(40);
    qpos.set(p.pos, 0); qpos.set(p.quat, 3);
    qpos[7] = p.tilt_pos[0]; qpos[8] = p.tilt_pos[1];
    qvel.set(p.vel_world, 0); qvel.set(p.omega_body, 3);
    qvel[6] = p.tilt_vel[0]; qvel[7] = p.tilt_vel[1];
    const sq = [], sd = [];
    for (let i = 0; i < 14; i++) {{ qpos[10+i] = p.j14[i]; qvel[10+i] = p.dj14[i]; sq.push(10+i); sd.push(10+i); }}
    const data = {{ qpos, qvel, xmat: new Float64Array(p.rotmat), act: p.act }};
    const tilt = [{{qposadr:7, dofadr:6}}, {{qposadr:8, dofadr:7}}];
    const f = wbFlightEval(p.policy, data, tilt, 0, sq, sd, p.home, p.ref, p.peak, p.weight, p.available, p.prev18);
    const r = wbAirRecoverControls(p.policy, data, tilt, 0, sq, sd, p.home, p.peak, 1.48, 0.50, p.weight, p.peak, p.prev18);
    console.log(JSON.stringify({{
      fa: Array.from(f.act18), fr: Array.from(f.rotorDelta), fl: Array.from(f.limbDelta),
      ra: Array.from(r.act18), rc: Array.from(r.cmds), rl: Array.from(r.limbDelta),
    }}));
    """
    res = subprocess.run(["node", "--input-type=module", "-e", js_code], input=json.dumps(payload), capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    np.testing.assert_allclose(fa, out["fa"], atol=1e-13)
    np.testing.assert_allclose(fr, out["fr"], atol=1e-13)
    np.testing.assert_allclose(fl, out["fl"], atol=1e-13)
    np.testing.assert_allclose(ra, out["ra"], atol=1e-13)
    np.testing.assert_allclose(rc, out["rc"], atol=1e-13)
    np.testing.assert_allclose(rl, out["rl"], atol=1e-13)


def test_t7_v3_head_envelope_limits_and_hardware_clamp() -> None:
    """Enforce Twin-7 PETG v3 head/neck clearance envelope from checks/head.json."""
    from wonderduck_flight.constants import (
        HOME_POSE_15,
        JOINT_LIMITS_15,
        T7_V3_NECK_HOME_DEG,
        T7_V3_NECK_PITCH_MAX_DEG,
        T7_V3_YAW_AT_LIMIT_ROLL17_DEG,
        clamp_t7_v3_head_envelope_14,
        clamp_t7_v3_head_envelope_15,
    )
    from wonderduck_flight.hw_wonderduck import HxServoBus, hx_decode_position

    d2r = math.pi / 180.0
    # 1. Hard neck_pitch upper limit is 27.5 deg in JOINT_LIMITS_15
    assert abs(math.degrees(float(JOINT_LIMITS_15[5, 1])) - T7_V3_NECK_PITCH_MAX_DEG) < 1e-9

    # 2. At HOME neck_pitch (23.55 deg), full +/-120 deg yaw & +/-17 deg roll remain allowed
    at_home = HOME_POSE_14.copy()
    at_home[7] = 120.0 * d2r
    at_home[8] = 17.0 * d2r
    c_home = clamp_t7_v3_head_envelope_14(at_home)
    assert abs(math.degrees(c_home[5]) - T7_V3_NECK_HOME_DEG) < 1e-6
    assert abs(math.degrees(c_home[7]) - 120.0) < 1e-6
    assert abs(math.degrees(c_home[8]) - 17.0) < 1e-6

    # 3. Excessive neck_pitch (45 deg) clamps to 27.5 deg; at roll=0 full +/-120 deg yaw stays allowed
    p_roll0 = HOME_POSE_14.copy()
    p_roll0[5] = 45.0 * d2r
    p_roll0[6] = 20.0 * d2r
    p_roll0[7] = -120.0 * d2r
    p_roll0[8] = 0.0
    c_roll0 = clamp_t7_v3_head_envelope_14(p_roll0)
    assert abs(math.degrees(c_roll0[5]) - 27.5) < 1e-6
    assert abs(math.degrees(c_roll0[6]) - 20.0) < 1e-6
    assert abs(math.degrees(c_roll0[7]) - (-120.0)) < 1e-6

    # 4. At neck_pitch=27.5 deg & |head_roll|=17 deg, |head_yaw| clamps to <= 51.3 deg
    for sign in (-1.0, 1.0):
        p_roll17 = HOME_POSE_14.copy()
        p_roll17[5] = 45.0 * d2r
        p_roll17[6] = 20.0 * d2r
        p_roll17[7] = sign * 120.0 * d2r
        p_roll17[8] = sign * 17.0 * d2r
        c_roll17 = clamp_t7_v3_head_envelope_14(p_roll17)
        assert abs(math.degrees(c_roll17[5]) - 27.5) < 1e-6
        assert abs(math.degrees(c_roll17[7]) - sign * T7_V3_YAW_AT_LIMIT_ROLL17_DEG) < 1e-6

    # 5. Backward head_pitch guard: at neck_pitch=27.5 deg, head_pitch cannot drop below 20.0 deg
    p_back = HOME_POSE_14.copy()
    p_back[5] = 27.5 * d2r
    p_back[6] = -30.0 * d2r
    c_back = clamp_t7_v3_head_envelope_14(p_back)
    assert abs(math.degrees(c_back[6]) - 20.0) < 1e-6

    # 6. Hardware write_targets_14 enforces coupled envelope before encoding HX raw counts
    sent_packets: list[bytes] = []
    bus = object.__new__(HxServoBus)
    bus._write_all = lambda data: sent_packets.append(data)
    bad_targets = HOME_POSE_14.copy()
    bad_targets[5] = 50.0 * d2r
    bad_targets[6] = -45.0 * d2r
    bad_targets[7] = 110.0 * d2r
    bad_targets[8] = 17.0 * d2r
    bus.write_targets_14(bad_targets)
    assert len(sent_packets) == 1
    pkt = sent_packets[0]
    # Decode raw positions from SYNC_WRITE payload: [ff, ff, fe, len, 0x83, addr, width, (id, lo, hi)*15, chk]
    payload = pkt[7:-1]
    raw_by_idx = [int.from_bytes(payload[3 * i + 1 : 3 * i + 3], "little") for i in range(15)]
    assert math.degrees(hx_decode_position(5, raw_by_idx[5])) <= 27.5 + 0.15
    assert math.degrees(hx_decode_position(6, raw_by_idx[6])) >= 20.0 - 0.15
    assert abs(math.degrees(hx_decode_position(7, raw_by_idx[7]))) <= T7_V3_YAW_AT_LIMIT_ROLL17_DEG + 0.15

    # 15-joint helper agrees with HOME_POSE_15 unchanged
    np.testing.assert_allclose(clamp_t7_v3_head_envelope_15(HOME_POSE_15), HOME_POSE_15, atol=1e-12)


def test_t7_v3_defaults_loaded_from_airframe_and_thrust_cal() -> None:
    """Host runtime defaults to Twin-7 PETG v3 (2.439 kg, 0.055 s tau, XING2 2809 LUT)."""
    from wonderduck_flight.cli import build_parser
    from wonderduck_flight.constants import TWIN7_FLIGHT_CAP_N, TWIN7_ROBOT_MASS_KG, TWIN7_THRUST_TAU_S, load_airframe_defaults
    from wonderduck_flight.controller import WonderDuckFlightController
    from wonderduck_flight.web_console import FlightWebRuntime, WebConsoleConfig

    airframe = json.loads((RELEASE_DIR / "airframe.json").read_text(encoding="utf-8"))
    assert airframe["variant"] == "T7-PETG-v3-21700"
    assert abs(airframe["petg_mass_kg"] - TWIN7_ROBOT_MASS_KG) < 1e-6

    m, p, tau = load_airframe_defaults(RELEASE_DIR)
    assert abs(m - TWIN7_ROBOT_MASS_KG) < 1e-6
    assert abs(p - TWIN7_FLIGHT_CAP_N) < 1e-6
    assert abs(tau - TWIN7_THRUST_TAU_S) < 1e-9

    ctrl = WonderDuckFlightController(RELEASE_DIR, load_ground_onnx=False)
    assert abs(ctrl.mass - TWIN7_ROBOT_MASS_KG) < 1e-6
    assert abs(ctrl.nominal_peak_thrust - TWIN7_FLIGHT_CAP_N) < 1e-6

    parser = build_parser()
    run_args = parser.parse_args(["run", "--assets", str(RELEASE_DIR), "--sim"])
    assert run_args.mass_kg is None
    web_args = parser.parse_args(["web", "--assets", str(RELEASE_DIR), "--sim"])
    assert web_args.mass_kg is None

    rt = FlightWebRuntime(WebConsoleConfig(assets_dir=RELEASE_DIR, sim=True))
    assert abs(rt.controller.mass - TWIN7_ROBOT_MASS_KG) < 1e-6
    assert abs(rt.spool.tau_s - TWIN7_THRUST_TAU_S) < 1e-9
    assert abs(rt.cal.nominal_vbat_v - 23.56) < 1e-6
    rt.pico.close()
