"""Comprehensive verification suite for Pico v3 firmware <-> RK3588 host flight runtime.

Verifies:
  1. True C++ <-> Python binary wire compatibility of Protocol v3 (12B cmd + 32B telemetry)
  2. HX Servo Bus codec & HOME_POSE_14 exact parity with Hiwonder/wonderduck & robot-definition.json
  3. Bit-for-bit numerical parity (< 1e-11) between Python `flight_feedback.py` and JS `flight-feedback.js`
     on the live deployed `host/policies/policy.json` (including 5060 v2 `airRecoverActor`)
  4. `FlightStateEstimator` 2-state altitude KF + optical flow + inverted flip ToF-dropout resilience
  5. Closed-loop `WonderDuckFlightController` + `ThrustCalibration` + `MockPicoTransport` safety & recovery
  6. CLI dry-run smoke checks (`status --sim`, `run --sim`)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from wonderduck_flight.constants import (  # noqa: E402
    CTRL_DT,
    HOME_POSE_14,
    HOME_POSE_15,
    MTF02P_MOUNT_OFFSET_X_M,
    MTF02P_MOUNT_OFFSET_Z_M,
    JOINT_IDS_15,
    PEAK_THRUST_N,
    PHYSICAL_HOME_ENCODER_TARGETS_15,
    ROBOT_WEIGHT_N,
)
from wonderduck_flight.controller import WonderDuckFlightController  # noqa: E402
from wonderduck_flight.estimator import FlightStateEstimator  # noqa: E402
from wonderduck_flight.flight_feedback import (  # noqa: E402
    FlightState,
    FlipState,
    ParsedFlightPolicy,
    air_recover_controls,
    autoland_controls,
    berserk_controls,
    flight_controls,
    flip_controls,
)
from wonderduck_flight.hw_wonderduck import (  # noqa: E402
    FlightCommandInput,
    GamepadInput,
    HxFrameParser,
    hx_decode_position,
    hx_encode_position,
    hx_packet,
    hx_sync_read_packet,
    hx_sync_write_positions_packet,
)
from wonderduck_flight.pico_i2c import (  # noqa: E402
    MockPicoTransport,
    PicoFault,
    PicoFlightLink,
    PicoMode,
    PicoPhase,
    pack_cmd_v3,
    unpack_tlm_v3,
)
from wonderduck_flight.thrust_cal import SpoolObserver, ThrustCalibration, normalize_thrust  # noqa: E402


ASSETS_DIR = REPO_ROOT / "host" / "policies"
POLICY_JSON = ASSETS_DIR / "policy.json"
GAME = Path(os.environ.get("WONDERDUCK_SIM_APP", REPO_ROOT.parent / "microduck-simulator/app")) / "src/game"
JS_FEEDBACK = GAME / "flight-feedback.js"
ROBOT_DEF_JSON = GAME / "robot-definition.json"
FC_FW_DIR = REPO_ROOT / "firmware" / "micoair405v2_flight_node"


def test_cpp_python_protocol_v3_binary_parity() -> None:
    """Compile a small C++ harness using protocol_v3.h and verify byte-exact interoperability."""
    cpp_src = r"""
    #include <cstdio>
    #include <cstdint>
    #include "protocol_v3.h"
    int main() {
      wd::Controller c;
      uint8_t cmd[wd::kCmdLenV3];
      // Read Idle + 101 Arming frames (20 ms each -> 2020 ms) + 1 Active command
      if (std::fread(cmd, 1, sizeof(cmd), stdin) != sizeof(cmd)) return 1;
      c.receive(cmd, sizeof(cmd), 0, true, true);
      if (c.phase != wd::Idle || c.mode != wd::Flight) return 2;
      for (uint32_t t = 20; t <= 2020; t += 20) {
        if (std::fread(cmd, 1, sizeof(cmd), stdin) != sizeof(cmd)) return 3;
        c.receive(cmd, sizeof(cmd), t, true, true);
      }
      if (c.phase != wd::Active) return 6;
      // Active fine-resolution command
      if (std::fread(cmd, 1, sizeof(cmd), stdin) != sizeof(cmd)) return 7;
      c.receive(cmd, sizeof(cmd), 2040, true, true);
      if (c.phase != wd::Active || c.thr_l_pm != 637 || c.thr_r_pm != 642 ||
          c.tilt_l_ddeg != -745 || c.tilt_r_ddeg != 750) return 8;

      wd::TelemetrySnapshot s;
      s.imu_ok = true; s.tof_valid = true; s.flow_valid = true;
      s.servo_l_ok = true; s.servo_r_ok = true; s.interlock_closed = true;
      s.vbat_mv = 21950; s.tof_mm = 1480; s.flow_vx = -123; s.flow_vy = 88;
      s.flow_quality = 210;
      s.gx_ddeg_s = -450; s.gy_ddeg_s = 1230; s.gz_ddeg_s = 95;
      s.ax_mg = -120; s.ay_mg = 65; s.az_mg = 995;
      s.servo_l_ddeg = -845; s.servo_r_ddeg = 850;
      uint8_t out[wd::kTlmLenV3];
      c.packTelemetry(out, s);
      std::fwrite(out, 1, sizeof(out), stdout);
      return 0;
    }
    """
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "bridge.cpp"
        bin_p = Path(td) / "bridge"
        src_p.write_text(cpp_src, encoding="utf-8")
        subprocess.run(
            ["c++", "-std=c++17", "-I", str(FC_FW_DIR), str(src_p), "-o", str(bin_p)],
            check=True,
        )
        frames = [pack_cmd_v3(10, False, PicoMode.FLIGHT, 0, 0, 0, 0)]
        seq = 11
        for _t in range(20, 2021, 20):
            frames.append(pack_cmd_v3(seq, True, PicoMode.FLIGHT, 0, 0, 0, 0))
            seq = (seq + 1) & 0xFF
        frames.append(pack_cmd_v3(seq, True, PicoMode.FLIGHT, 637, 642, -745, 750))  # Flight tilt limit is 75.0 deg
        expected_seq = seq
        stream = b"".join(frames)
        res = subprocess.run([str(bin_p)], input=stream, capture_output=True, check=True)
        tlm = unpack_tlm_v3(res.stdout)
        assert tlm.version == 3
        assert tlm.seq == expected_seq
        assert tlm.mode == PicoMode.FLIGHT
        assert tlm.phase == PicoPhase.ACTIVE
        assert tlm.fault == PicoFault.OK
        assert tlm.imu_ok and tlm.tof_valid and tlm.flow_valid and tlm.interlock_closed
        assert abs(tlm.vbat_v - 21.950) < 1e-6
        assert abs(tlm.tof_m - 1.480) < 1e-6
        assert tlm.flow_vx_cms_at_1m == -123.0 and tlm.flow_vy_cms_at_1m == 88.0
        assert tlm.flow_quality == 210
        assert abs(math.degrees(tlm.tilt_l_rad) - (-84.5)) < 1e-4
        assert abs(math.degrees(tlm.tilt_r_rad) - 85.0) < 1e-4
        # Verify firmware/read_status.py also decodes this exact C++ frame!
        sys.path.insert(0, str(REPO_ROOT / "firmware"))
        import read_status
        rs = read_status.decode_frame(res.stdout)
        assert rs["version"] == 3 and rs["mode"] == "flight" and rs["vbat_v"] == 21.95


def test_hx_encoder_and_home_pose_parity() -> None:
    """Verify HOME_POSE_14 matches robot-definition.json and HX encoder round-trips cleanly."""
    rdef = json.loads(ROBOT_DEF_JSON.read_text(encoding="utf-8"))
    ref_home = np.array([j["home"] for j in rdef["joints"]], dtype=np.float64)
    max_diff = float(np.max(np.abs(HOME_POSE_14 - ref_home)))
    assert max_diff < 1e-7, f"HOME_POSE_14 mismatch vs robot-definition.json: {max_diff}"

    for i, raw in enumerate(PHYSICAL_HOME_ENCODER_TARGETS_15):
        rad = hx_decode_position(i, raw)
        assert abs(rad - HOME_POSE_15[i]) < 1e-12
        assert hx_encode_position(i, rad) == raw

    # Packet checksum & parser round-trip
    p = hx_packet(20, 0x00, b"\x00\x08\x00\x00\x00\x00\x4a\x20\x00\x00\x00\x00")
    parser = HxFrameParser()
    parser.feed(b"\x12\x34" + p)
    parsed = parser.pop()
    assert parsed is not None and parsed[0] == 20 and parsed[1] == 0 and len(parsed[2]) == 12
    assert len(hx_sync_read_packet(JOINT_IDS_15)) > 15
    assert len(hx_sync_write_positions_packet(JOINT_IDS_15, list(PHYSICAL_HOME_ENCODER_TARGETS_15))) > 45


def test_js_python_flight_feedback_parity() -> None:
    """Compare Python and browser feedback on random and near-level states."""
    raw_cfg = json.loads(POLICY_JSON.read_text(encoding="utf-8"))
    check_feedback(raw_cfg)


def test_motion_flight_feedback_parity() -> None:
    raw_cfg = json.loads(POLICY_JSON.read_text(encoding="utf-8"))
    rng = np.random.default_rng(72173)
    for row in raw_cfg["actor"]["0.weight"]:
        row.extend(rng.normal(0, .1, 5).tolist())
    check_feedback(raw_cfg)


def check_feedback(raw_cfg) -> None:
    cfg = ParsedFlightPolicy(raw_cfg)
    assert cfg.air_recover_actor is not None, "airRecoverActor missing from policy.json"

    rng = np.random.default_rng(42)
    cases = []
    py_outputs = []
    for i in range(30):
        q = rng.normal(size=4)
        if i >= 20:
            q[:3] = [1., .03, -.02]
        q /= np.linalg.norm(q)
        pos = np.array([rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(0.15, 3.0)])
        vel = rng.uniform(-4.0, 4.0, size=3)
        omega = rng.uniform(-10.0, 10.0, size=3)
        tpos = rng.uniform(-1.2, 1.2, size=2)
        tvel = rng.uniform(-4.0, 4.0, size=2)
        act = rng.uniform(0.0, PEAK_THRUST_N, size=2)
        clr = max(0.0, float(pos[2]) - 0.11)
        st = FlightState(pos, q, vel, omega, tpos, tvel, act, clr)

        ref_x, ref_y, ref_z = float(pos[0] + rng.uniform(-0.3, 0.3)), float(pos[1] + rng.uniform(-0.3, 0.3)), float(pos[2] + rng.uniform(-0.3, 0.3))
        yaw = float(rng.uniform(-math.pi, math.pi))
        vx, vy, spd, yr = [float(rng.uniform(-1.5, 1.5)) for _ in range(4)]
        wint = rng.uniform(-0.3, 0.3, size=3)
        stage = i % 3
        flip = FlipState(
            stage=stage, kicked=bool(i % 2), yaw_spun=float(rng.uniform(0, 6.2)),
            yaw_done=bool(i % 2), land_after=bool((i // 2) % 2),
            anchor_x=ref_x, anchor_y=ref_y, z0=0.45, start_yaw=yaw,
            elapsed=float(rng.uniform(0.1, 2.5)), spun=float(rng.uniform(0, 5.8)),
        )

        u_flt = flight_controls(cfg, st, ref_x, ref_y, ref_z, yaw, PEAK_THRUST_N, 1.22, vx, vy, spd, yr, wint)
        u_al = autoland_controls(cfg, st, yaw, PEAK_THRUST_N, 1.22, clr, ROBOT_WEIGHT_N, (ref_x, ref_y))
        flip_copy = FlipState(**flip.__dict__)
        u_flp = flip_controls(cfg, st, flip_copy, PEAK_THRUST_N, 1.48, clr)
        u_rec = air_recover_controls(cfg, st, PEAK_THRUST_N, 1.48, clr)
        u_bsk = berserk_controls(cfg, st, ref_z, yaw, vx, vy, spd, yr, PEAK_THRUST_N, 1.22, ROBOT_WEIGHT_N)

        cases.append({
            "pos": pos.tolist(), "quat": q.tolist(), "vel": vel.tolist(), "omega": omega.tolist(),
            "tpos": tpos.tolist(), "tvel": tvel.tolist(), "act": act.tolist(), "clr": clr,
            "ref": {"x": ref_x, "y": ref_y, "z": ref_z, "yaw": yaw, "vx": vx, "vy": vy, "speed": spd, "yawRate": yr, "windInt": wint.tolist()},
            "flip": {
                "stage": flip.stage, "kicked": flip.kicked, "yawSpun": flip.yaw_spun,
                "yawDone": flip.yaw_done, "landAfter": flip.land_after,
                "anchorX": flip.anchor_x, "anchorY": flip.anchor_y, "z0": flip.z0,
                "startYaw": flip.start_yaw, "elapsed": flip.elapsed, "spun": flip.spun,
            },
        })
        py_outputs.append({
            "flight": u_flt.tolist(), "autoland": u_al.tolist(),
            "flip": u_flp.tolist(), "flip_stage": flip_copy.stage,
            "air_recover": u_rec.tolist(),
            "berserk": u_bsk.tolist(),
        })

    js_script = f"""
    import fs from 'fs';
    import {{ flightControls, autolandControls, flipControls, airRecoverControls, berserkControls }} from 'file://{JS_FEEDBACK}';
    const {{cfg,cases}} = JSON.parse(fs.readFileSync(0, 'utf8'));
    const tilt = [{{ qposadr: 7, dofadr: 6 }}, {{ qposadr: 8, dofadr: 7 }}];
    const peak = {PEAK_THRUST_N};
    const weight = {ROBOT_WEIGHT_N};
    const q2r = q => {{
      const [w,x,y,z]=q, xx=x*x, yy=y*y, zz=z*z, xy=x*y, xz=x*z, yz=y*z, wx=w*x, wy=w*y, wz=w*z;
      return new Float64Array([1-2*(yy+zz),2*(xy-wz),2*(xz+wy), 2*(xy+wz),1-2*(xx+zz),2*(yz-wx), 2*(xz-wy),2*(yz+wx),1-2*(xx+yy)]);
    }};
    const out = cases.map(c => {{
      const data = {{
        qpos: [...c.pos, ...c.quat, ...c.tpos],
        qvel: [...c.vel, ...c.omega, ...c.tvel],
        act: c.act,
        xmat: q2r(c.quat),
      }};
      const f = {{ ...c.flip }};
      return {{
        flight: flightControls(cfg, data, tilt, c.ref, peak, 1.22),
        autoland: autolandControls(cfg, data, tilt, c.ref.yaw, peak, 1.22, c.clr, weight, {{ x: c.ref.x, y: c.ref.y }}),
        flip: flipControls(cfg, data, tilt, f, 0, peak, 1.48, c.clr),
        flip_stage: f.stage,
        air_recover: airRecoverControls(cfg, data, tilt, 0, peak, 1.48, c.clr),
        berserk: berserkControls(cfg, data, tilt, 0, c.ref, peak, 1.22, weight),
      }};
    }});
    process.stdout.write(JSON.stringify(out));
    """
    res = subprocess.run(
        ["node", "--input-type=module", "-e", js_script],
        input=json.dumps(dict(cfg=raw_cfg, cases=cases)),
        text=True,
        capture_output=True,
        check=True,
    )
    js_outputs = json.loads(res.stdout)
    max_err = {}
    for key in ("flight", "autoland", "flip", "air_recover", "berserk"):
        diffs = [np.max(np.abs(np.array(p[key]) - np.array(j[key]))) for p, j in zip(py_outputs, js_outputs)]
        max_err[key] = float(max(diffs))
        assert max_err[key] < 1e-11, f"JS<->Python mismatch in {key}: {max_err[key]}"
    for p, j in zip(py_outputs, js_outputs):
        assert p["flip_stage"] == j["flip_stage"]
    print(f"  [PASS] JS<->Python max abs diffs: {max_err}")


def test_estimator_and_controller_safety() -> None:
    """Verify estimator altitude KF + flow + inverted ToF dropout & controller safety invariants."""
    est = FlightStateEstimator()
    mock = MockPicoTransport()
    t = [0.0]
    mock.now_fn = lambda: t[0]
    link = PicoFlightLink(mock)

    # 1. Arming handshake through MockPicoTransport
    tlm = link.send_idle(PicoMode.FLIGHT)
    assert tlm.phase == PicoPhase.IDLE
    for _ in range(105):
        t[0] += CTRL_DT
        tlm = link.send_command(PicoMode.FLIGHT, 0.0, 0.0, 0.0, 0.0, enable=True)
    assert tlm.phase == PicoPhase.ACTIVE

    # 2. Estimator tracks climbing altitude cleanly then survives 0.5 s inverted ToF dropout
    for step in range(50):
        z_true = 0.112 + 0.02 * step  # 1 m/s climb -> 1.112 m
        mock.tof_mm = int((z_true + MTF02P_MOUNT_OFFSET_Z_M) * 1000)
        mock.accel_mg = [0, 0, 1000]
        mock.flow_vx = 50  # 0.5 m/s @ 1m
        tlm = link.read_telemetry()
        st = est.update(tlm, None, (0.0, 0.0), np.array([9.8, 9.8]), dt=CTRL_DT)
    assert abs(st.pos[2] - 1.09) < 0.08, f"Altitude estimate drifted: {st.pos[2]}"
    # Simulate ToF dropout while inverted
    mock.tof_mm = 0
    for _ in range(20):
        tlm = link.read_telemetry()
        st = est.update(tlm, None, (0.0, 0.0), np.array([0.0, 0.0]), dt=CTRL_DT)
        assert np.all(np.isfinite(st.pos)) and np.all(np.isfinite(st.vel_world))

    # 3. Voltage-compensated thrust calibration
    cal = ThrustCalibration()
    thr_nom = cal.force_to_throttle(9.83, "L", vbat_v=22.2)
    thr_full = cal.force_to_throttle(9.83, "L", vbat_v=25.0)
    thr_low = cal.force_to_throttle(9.83, "L", vbat_v=20.4)
    assert thr_full < thr_nom < thr_low, f"Voltage compensation wrong: {thr_full}, {thr_nom}, {thr_low}"
    assert abs(cal.throttle_to_force(thr_nom, "L", 22.2) - 9.83) < 0.05

    # 4. Controller emergency recovery + critical low-voltage forced AutoLand + kill switch
    ctrl = WonderDuckFlightController(ASSETS_DIR, load_ground_onnx=False)
    st_inv = FlightState(
        pos=np.array([0.0, 0.0, 1.5]),
        quat=np.array([0.13, 0.0, 0.9915, 0.0]),  # ~165 deg inverted!
        vel_world=np.array([2.0, 0.0, -1.5]),
        omega_body=np.array([1.0, -4.0, 0.5]),
        tilt_pos=np.zeros(2),
        tilt_vel=np.zeros(2),
        act=np.array([4.0, 4.0]),
        foot_clearance=1.38,
    )
    ctrl._enter_air(st_inv, launch=False)
    out = ctrl.step(st_inv, HOME_POSE_14, np.zeros(14), FlightCommandInput(), vbat_v=22.2, grounded_hint=False)
    assert out.submode == "air_recover" and out.edf_active
    assert np.all(np.isfinite(out.edf_forces_n)) and np.all(np.isfinite(out.tilt_rad))

    # Transient voltage drops should not trigger the sustained-low-voltage landing.
    st_up = FlightState(
        pos=np.array([0.0, 0.0, 1.0]),
        quat=np.array([1.0, 0.0, 0.0, 0.0]),
        vel_world=np.zeros(3),
        omega_body=np.zeros(3),
        tilt_pos=np.zeros(2),
        tilt_vel=np.zeros(2),
        act=np.array([9.8, 9.8]),
        foot_clearance=0.88,
    )
    ctrl.reset()
    ctrl._enter_air(st_up, launch=False)
    out_spike = ctrl.step(st_up, HOME_POSE_14, np.zeros(14), FlightCommandInput(), vbat_v=19.0, grounded_hint=False)
    assert out_spike.submode == "flight"  # 1-tick sag debounced!
    out_crit = out_spike
    for _ in range(25):
        out_crit = ctrl.step(st_up, HOME_POSE_14, np.zeros(14), FlightCommandInput(), vbat_v=19.0, grounded_hint=False)
    assert out_crit.submode == "autoland"

    # Kill switch instantly zeroes forces & locks out
    out_kill = ctrl.step(st_up, HOME_POSE_14, np.zeros(14), FlightCommandInput(emergency_kill=True), vbat_v=22.2)
    assert out_kill.submode == "killed" and not out_kill.edf_active and np.all(out_kill.edf_forces_n == 0.0)


def test_cli_sim_smoke() -> None:
    """Verify CLI `status --sim --once` and `run --sim --max-ticks 10` execute cleanly."""
    env = {"PYTHONPATH": str(PKG_ROOT)}
    r1 = subprocess.run(
        [sys.executable, "-m", "wonderduck_flight", "status", "--sim", "--once"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert "v3" in r1.stdout and "interlock=1" in r1.stdout
    r2 = subprocess.run(
        [
            sys.executable, "-m", "wonderduck_flight", "run",
            "--sim", "--assets", str(ASSETS_DIR), "--no-ground-onnx", "--max-ticks", "10",
        ],
        env=env, capture_output=True, text=True, check=True,
    )
    assert "WonderDuck Flight Runtime ready" in r2.stdout


def test_spacewalk_r5_phase_lock_and_thrust_cap() -> None:
    """Verify Spacewalk R5 fixed-thrust cap (0.88 / 0.976g) and contact-gated half-cycle phase lock."""
    class _FakeSpacewalkSession:
        def __init__(self):
            self.last_obs = None

        def run(self, obs: np.ndarray) -> np.ndarray:
            self.last_obs = obs.copy()
            out = np.zeros(18, dtype=np.float64)
            # Command high thrust to exercise 0.88 per-duct clamp & 0.976*weight total cap
            out[14] = 0.85
            out[15] = 0.85
            out[16] = 0.12
            out[17] = -0.10
            return out

    ctrl = WonderDuckFlightController(ASSETS_DIR, load_ground_onnx=False)
    fake_sess = _FakeSpacewalkSession()
    ctrl.sessions["spacewalk"] = fake_sess
    ctrl.spacewalk = True
    ctrl.sim_time = 2.0

    def _mk_st(clr: float) -> FlightState:
        return FlightState(
            pos=np.array([0.0, 0.0, 0.112 + clr]),
            quat=np.array([1.0, 0.0, 0.0, 0.0]),
            vel_world=np.array([0.2, 0.0, 0.0]),
            omega_body=np.zeros(3),
            tilt_pos=np.zeros(2),
            tilt_vel=np.zeros(2),
            act=np.array([10.0, 10.0]),
            foot_clearance=clr,
        )

    cmd_fwd = FlightCommandInput(vx_twist=0.30)
    # 1. Start grounded with left foot touching -> advances past pi/2 & obeys 0.976g cap
    out1 = ctrl.step(_mk_st(0.0), HOME_POSE_14, np.zeros(14), cmd_fwd, feet_contact=(True, False))
    assert out1.submode == "spacewalk" and out1.edf_active
    assert abs(float(np.sum(out1.edf_forces_n)) - 0.976 * ctrl.weight) < 1e-6
    assert ctrl.sw_clock > 0.5 * math.pi

    # 2. Airborne without right foot contact -> advances until 3*pi/2 then HOLDS cleanly at 3*pi/2!
    for _ in range(80):
        ctrl.step(_mk_st(0.08), HOME_POSE_14, np.zeros(14), cmd_fwd, feet_contact=(False, False))
    assert abs(ctrl.sw_clock - 1.5 * math.pi) < 1e-6, f"Expected hold at 3*pi/2, got {ctrl.sw_clock}"

    # 3. Right foot touches down -> gate immediately releases past 3*pi/2!
    ctrl.step(_mk_st(0.0), HOME_POSE_14, np.zeros(14), cmd_fwd, feet_contact=(False, True))
    assert ctrl.sw_clock > 1.5 * math.pi

    # 4. Real-hardware ToF fallback (feet_contact=None): airborne holds at pi/2, touchdown releases!
    for _ in range(80):
        ctrl.step(_mk_st(0.08), HOME_POSE_14, np.zeros(14), cmd_fwd, feet_contact=None)
    assert abs(ctrl.sw_clock - 0.5 * math.pi) < 1e-6, f"Expected ToF fallback hold at pi/2, got {ctrl.sw_clock}"
    ctrl.step(_mk_st(0.01), HOME_POSE_14, np.zeros(14), cmd_fwd, feet_contact=None)
    assert ctrl.sw_clock > 0.5 * math.pi


def test_i2c_retry_failsafe_and_gaussian_accel_gate() -> None:
    """Verify #18 seq commit-after-write, #20 mid-air FAILSAFE resume, and #12 Gaussian accel gating."""
    class _FlakyTransport(MockPicoTransport):
        def __init__(self):
            super().__init__()
            self.fail_next_writes = 0

        def write(self, addr: int, data: bytes) -> None:
            if self.fail_next_writes > 0:
                self.fail_next_writes -= 1
                raise OSError("Simulated I2C EREMOTEIO")
            super().write(addr, data)

    tr = _FlakyTransport()
    now_t = [0.0]
    tr.now_fn = lambda: now_t[0]
    link = PicoFlightLink(tr)
    tlm = link.send_idle(PicoMode.FLIGHT)
    assert tlm.phase == PicoPhase.IDLE
    for _ in range(102):
        now_t[0] += 0.02
        tlm = link.send_command(PicoMode.FLIGHT, 0.0, 0.0, 0.0, 0.0, enable=True)
    assert tlm.phase == PicoPhase.ACTIVE

    # 1. Transient write failure (1 attempt fails, retry succeeds) -> no seq skip, stays ACTIVE!
    tr.fail_next_writes = 1
    now_t[0] += 0.02
    tlm = link.send_command(PicoMode.FLIGHT, 0.72, 0.72, 0.05, -0.05, enable=True)
    assert tlm.phase == PicoPhase.ACTIVE and tr.thr_l_pm == 720

    # 2. All 3 attempts fail -> seq MUST NOT advance (#18), next successful send stays contiguous!
    seq_before = link.seq
    tr.fail_next_writes = 3
    failed = False
    try:
        link.send_command(PicoMode.FLIGHT, 0.73, 0.73, 0.0, 0.0, enable=True)
    except OSError:
        failed = True
    assert failed and link.seq == seq_before

    # 3. Seamless mid-air recovery from FAILSAFE -> ACTIVE (#20)
    tr.phase = PicoPhase.FAILSAFE
    tr.fault = PicoFault.TIMEOUT
    now_t[0] += 0.02
    tlm = link.send_command(PicoMode.FLIGHT, 0.74, 0.74, 0.0, 0.0, enable=True)
    assert tlm.phase == PicoPhase.ACTIVE and tlm.fault == PicoFault.OK and tr.thr_l_pm == 740

    # 4. Gaussian accel gate (#12): 2.5g tilted thrust spike should barely perturb Mahony upright quat!
    est = FlightStateEstimator()
    est.reset()
    tlm_vib = unpack_tlm_v3(tr.read(0x32, 32))
    # Inject strong lateral 2.5g acceleration spike with zero gyro
    from dataclasses import replace
    tlm_vib = replace(tlm_vib, accel_mps2=(24.5, 0.0, 9.81), gyro_rad_s=(0.0, 0.0, 0.0))
    for _ in range(10):
        st = est.update(tlm_vib, None, (0.0, 0.0), np.array([10.0, 10.0]), dt=0.02)
    assert float(st.rotmat[8]) > 0.9999, f"Expected Gaussian gate to reject 2.5g spike, up_z={st.rotmat[8]}"


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def test_imu_sign_check_flu_convention() -> None:
    """#N1: bench IMU check must expect nose-up -> ax > 0 and left-up -> ay > 0 (specific force, FLU)."""
    from wonderduck_flight.cli import imu_sign_check

    g_world = np.array([0.0, 0.0, 9.81])  # specific force at rest points world-up
    nose_up = _rot_y(-math.radians(30.0))  # +Y rotation is nose-down in FLU, so nose-up is negative
    left_up = _rot_x(math.radians(30.0))   # +X rotation raises the left (+Y) side
    a_nose = tuple(nose_up.T @ g_world)
    a_left = tuple(left_up.T @ g_world)
    assert a_nose[0] > 4.0 and a_left[1] > 4.0  # physics sanity: both are POSITIVE

    assert imu_sign_check("flat", [(0.1, -0.2, 9.8)], [])[0]
    assert imu_sign_check("nose_up", [a_nose], [])[0]
    assert not imu_sign_check("nose_up", [(-a_nose[0], 0.0, a_nose[2])], [])[0]
    assert imu_sign_check("left_up", [a_left], [])[0]
    assert not imu_sign_check("left_up", [(0.0, -a_left[1], a_left[2])], [])[0]
    still = [(0.0, 0.0, 9.81)]
    assert imu_sign_check("raise_nose_motion", still, [(0.0, -0.9, 0.0), (0.0, -0.2, 0.0)])[0]
    assert not imu_sign_check("raise_nose_motion", still, [(0.0, 0.9, 0.0)])[0]
    assert imu_sign_check("raise_left_motion", still, [(0.8, 0.0, 0.0)])[0]
    assert not imu_sign_check("raise_left_motion", still, [(-0.8, 0.0, 0.0)])[0]


def test_gamepad_disconnect_clears_held_inputs() -> None:
    from unittest.mock import patch

    pad = GamepadInput("/device-that-does-not-exist")
    pad._fd = 42
    pad.axes[5] = 1.0
    pad.axes[1] = -1.0
    pad.buttons[4] = 1
    with patch("wonderduck_flight.hw_wonderduck.os.read", side_effect=OSError("device disconnected")):
        with patch("wonderduck_flight.hw_wonderduck.os.close"):
            command = pad.poll()

    assert command.up == 0.0
    assert command.vx_twist == 0.0
    assert command.boost is False
    assert command.emergency_kill is False


def test_arm_supervisor_no_auto_rearm() -> None:
    """#N9: a lock after the motors engaged revokes the arm request; boot lock does not."""
    from wonderduck_flight.cli import ArmSupervisor

    arm = ArmSupervisor()
    assert arm.toggle() is True
    assert arm.observe(PicoPhase.LOCKED) is False and arm.requested  # boot lock before engaging
    arm.observe(PicoPhase.IDLE)
    arm.observe(PicoPhase.ARMING)
    arm.observe(PicoPhase.ACTIVE)
    arm.observe(PicoPhase.FAILSAFE)
    assert arm.observe(PicoPhase.LOCKED) is True  # e.g. Failsafe touchdown or RC kill
    assert arm.requested is False
    assert arm.observe(PicoPhase.LOCKED) is False and arm.requested is False  # stays disarmed
    assert arm.toggle() is True  # explicit operator re-arm


def test_thrust_lut_continuous_above_calibrated_range() -> None:
    """#N7: requests above the last measured point continue the last segment, no jump to 100%."""
    cal = ThrustCalibration(
        throttle_points=(0.0, 0.25, 0.55, 0.70, 0.85),
        thrust_l_n=(0.0, 1.6, 6.2, 9.0, 12.0),
        thrust_r_n=(0.0, 1.6, 6.2, 9.0, 12.0),
    )
    cal.validate()
    nominal = cal.nominal_vbat_v
    just_above = cal.force_to_throttle(12.3, "L", nominal)
    assert 0.85 < just_above < 0.88, just_above  # old behaviour returned 1.0 here
    assert abs(cal.force_to_throttle(11.99, "L", nominal) - 0.85) < 0.01
    for thr in (0.6, 0.85, 0.9, 0.95):
        f = cal.throttle_to_force(thr, "L", nominal)
        assert abs(cal.force_to_throttle(f, "L", nominal) - thr) < 1e-6
    assert cal.max_calibrated_throttle == 0.85

    bad = ThrustCalibration(
        throttle_points=(0.0, 0.5, 0.85),
        thrust_l_n=(0.0, 7.0, 6.5),
        thrust_r_n=(0.0, 7.0, 9.0),
    )
    try:
        bad.validate()
        raise AssertionError("non-monotonic thrust table must be rejected")
    except ValueError:
        pass


def test_thrust_measurements_normalize_independently_to_reference_voltage() -> None:
    full_voltage = normalize_thrust(20.0, 25.2, 25.2, 1.95)
    sagged_force = 20.0 * (22.2 / 25.2) ** 1.95
    sagged_voltage = normalize_thrust(sagged_force, 22.2, 25.2, 1.95)
    assert abs(full_voltage - 20.0) < 1e-10
    assert abs(sagged_voltage - 20.0) < 1e-10


def test_link_send_without_readback() -> None:
    """#N8: flight loop sends commands without a second (older) telemetry read per tick."""
    tr = MockPicoTransport()
    link = PicoFlightLink(tr)
    reads = [0]
    orig_read = tr.read

    def counting_read(addr: int, n: int) -> bytes:
        reads[0] += 1
        return orig_read(addr, n)

    tr.read = counting_read  # type: ignore[assignment]
    link.read_telemetry()
    assert reads[0] == 1
    link.send_idle(PicoMode.FLIGHT, read_back=False)
    link.send_command(PicoMode.FLIGHT, 0.0, 0.0, 0.0, 0.0, enable=True, read_back=False)
    assert reads[0] == 1


def test_70mm_voltage_sag_and_auto_trim_closed_loop() -> None:
    """#12: Modelled 70mm Pro 12-blade 6S voltage-thrust curve + 4-axis AutoTrimState under simultaneous perturbations."""
    import mujoco as mj
    from wonderduck_flight.controller import AutoTrimState
    from wonderduck_flight.hw_wonderduck import FlightCommandInput

    cal = ThrustCalibration()
    cal.validate()
    assert abs(cal.nominal_vbat_v - 25.2) < 1e-6
    assert abs(cal.throttle_to_force(1.0, "L", 25.2) - 20.300) < 0.01
    assert abs(cal.estimate_current_a(1.0, 1.0, 25.2) - 140.0) < 0.05
    f_222 = cal.max_available_force(0.95, 22.2)
    f_212 = cal.max_available_force(0.95, 21.2)
    assert 13.5 < f_222 < 16.5, f_222
    assert 2.0 * f_212 > ROBOT_WEIGHT_N, f_212  # 21.2 V @ 95%: still hover-capable at nominal mass
    for v_test in (25.2, 23.5, 21.2):
        for thr in (0.35, 0.65, 0.88, 0.95):
            fl = cal.throttle_to_force(thr, "L", v_test)
            assert abs(cal.force_to_throttle(fl, "L", v_test) - thr) < 1e-5

    proto_xml = REPO_ROOT / "sim/prototype.xml"
    assert proto_xml.exists() and (ASSETS_DIR / "policy.json").exists()

    sys.path.insert(0, str(REPO_ROOT / "sim/flight"))
    from plant import plant as build_plant  # adds feet, floor contacts & 70mm EDF actuators
    m = build_plant()
    # Inject 5 simultaneous unknown hardware perturbations:
    #   (a) -7% non-solid PETG mass mismatch relative to the nominal assembly
    #   (b) +7.5 mm fore-aft & -4.5 mm lateral CG assembly error
    #   (c) 78 ms ESC + 70mm rotor lag (vs 60 ms nominal)
    #   (d) 21.6 V sagged 6S battery at the minimum Flight arming voltage + unmodeled -6% Left / +8% Right thrust efficiency asymmetry
    #   (e) +2.8 deg Left / -2.3 deg Right tilt servo zero offset
    m.body_mass[:] *= 0.93
    m.body_inertia[:] *= 0.93
    m.body_ipos[1, 0] += 0.0075
    m.body_ipos[1, 1] -= 0.0045
    m.actuator_dynprm[:2, 0] = 0.078
    d = mj.MjData(m)
    mj.mj_setConst(m, d)

    ctrl = WonderDuckFlightController(ASSETS_DIR, load_ground_onnx=False, enable_flips=False)
    vbat_sagged = 21.6
    ctrl.update_live_peak_thrust(cal.max_available_force(0.95, vbat_sagged))

    d.qpos[:] = ctrl.cfg.ref[: m.nq]
    d.qpos[2] = 0.85
    d.act[:] = [11.2, 11.2]
    mj.mj_forward(m, d)

    foot_ids = [m.geom(f"foot{i}").id for i in range(2)]
    floor_id = m.geom("floor").id
    tilt_bias_l = math.radians(2.8)
    tilt_bias_r = math.radians(-2.3)

    spool = SpoolObserver(act=d.act[:2].copy())
    tilt_zero = np.array([tilt_bias_l, tilt_bias_r])

    def make_fst():
        other = {
            c.geom2 if c.geom1 == floor_id else c.geom1
            for c in d.contact
            if floor_id in (c.geom1, c.geom2)
        }
        body_strike = bool(other.difference(foot_ids))
        fc = [fid in other for fid in foot_ids]
        foot_clr = float(min(d.geom_xpos[fid, 2] for fid in foot_ids) - 0.003)
        fst = FlightState(
            pos=d.qpos[:3].copy(),
            quat=d.qpos[3:7].copy(),
            vel_world=d.qvel[:3].copy(),
            omega_body=d.qvel[3:6].copy(),
            tilt_pos=d.qpos[7:9] - tilt_zero,
            tilt_vel=d.qvel[6:8].copy(),
            act=spool.act.copy(),
            foot_clearance=max(0.0, foot_clr),
        )
        return fst, body_strike, fc

    def advance(out):
        thr_l = cal.force_to_throttle(out.edf_forces_n[0], "L", vbat_sagged)
        thr_r = cal.force_to_throttle(out.edf_forces_n[1], "R", vbat_sagged)
        nominal_l = cal.throttle_to_force(min(thr_l, 0.95), "L", vbat_sagged)
        nominal_r = cal.throttle_to_force(min(thr_r, 0.95), "R", vbat_sagged)
        spool.step(nominal_l, nominal_r)
        d.ctrl[:2] = [nominal_l * 0.94, nominal_r * 1.08]
        d.ctrl[2] = np.clip(out.tilt_rad[0] + tilt_bias_l, -1.48, 1.48)
        d.ctrl[3] = np.clip(out.tilt_rad[1] + tilt_bias_r, -1.48, 1.48)
        for _ in range(4):
            mj.mj_step(m, d)

    fst0, _, _ = make_fst()
    ctrl._enter_air(fst0, launch=False)
    ctrl.x, ctrl.y, ctrl.z, ctrl.yaw = 0.0, 0.0, 0.85, 0.0

    # Match the eight-second stack runs and require a full second in the hover band.
    for tick in range(400):
        fst, body_strike, fc = make_fst()
        assert not body_strike and float(d.xmat[1, 8]) > 0.85, f"Crashed in hover: strike={body_strike}, up={d.xmat[1, 8]}"
        ctrl.update_live_peak_thrust(cal.max_available_force(0.95, vbat_sagged))
        out = ctrl.step(fst, HOME_POSE_14, np.zeros(14), FlightCommandInput(), vbat_v=vbat_sagged, grounded_hint=any(fc))
        advance(out)

        if tick >= 350:
            assert float(d.xmat[1, 8]) > 0.985, f"Hover not upright: {d.xmat[1, 8]}"
            assert abs(float(d.qpos[2]) - 0.85) < 0.08, f"Hover altitude error too large: z={d.qpos[2]}"
            assert math.hypot(float(d.qpos[0]), float(d.qpos[1])) < 0.12, f"Hover XY drift too large: {d.qpos[:2]}"
            assert np.linalg.norm(d.qvel[:3]) < .16
    assert ctrl.auto_trim.learned_ticks > 150
    assert abs(ctrl.auto_trim.diff_n) < 2.4 and abs(ctrl.auto_trim.col_n) < 3.5 and ctrl.auto_trim.pitch_rad == 0.0

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "auto_trim.json"
        ctrl.auto_trim.save(p)
        loaded = AutoTrimState.load(p)
        assert abs(loaded.diff_n - ctrl.auto_trim.diff_n) < 1e-5
        assert loaded.pitch_rad == 0.0

    landed_ok = False
    td_vz = 9.9
    td_up = 0.0
    for step_i in range(300):
        fst, body_strike, fc = make_fst()
        assert not body_strike, f"Non-foot body strike during AutoLand at tick {step_i}"
        ctrl.update_live_peak_thrust(cal.max_available_force(0.95, vbat_sagged))
        out = ctrl.step(
            fst,
            HOME_POSE_14,
            np.zeros(14),
            FlightCommandInput(req_autoland=(step_i == 0)),
            vbat_v=vbat_sagged,
            grounded_hint=any(fc),
        )
        if any(fc) and td_vz > 9.0:
            td_vz = abs(float(d.qvel[2]))
            td_up = float(d.xmat[1, 8])
        if ctrl.phase == "ground":
            landed_ok = True
            break
        advance(out)

    assert landed_ok, f"AutoLand did not transition to ground within 6.0 s (z={d.qpos[2]:.3f}, phase={ctrl.phase})"
    assert td_vz < 0.30 and td_up > 0.965, f"Rough AutoLand touchdown: td_vz={td_vz:.3f}, td_up={td_up:.4f}"


def test_bmi088_cpp_rotation_matches_cli_sign_check() -> None:
    """Verify firmware bmi088::rotateSensorToBodyFlu matches USB-C rear mount (arrow -Y) + CLI FLU check."""
    from wonderduck_flight.cli import imu_sign_check

    fw_dir = REPO_ROOT / "firmware/micoair405v2_flight_node"
    src = r"""
#include <stdio.h>
#include <stdint.h>
#include "bmi088_spi.h"
static void emit(const char* tag, int16_t sx, int16_t sy, int16_t sz) {
  int16_t bx = 0, by = 0, bz = 0;
  wd::bmi088::rotateSensorToBodyFlu(sx, sy, sz, bx, by, bz);
  printf("%s %d %d %d\n", tag, (int)bx, (int)by, (int)bz);
}
int main() {
  // MicoAir405v2 ArduPilot FRD = (-sy, -sx, -sz).
  // Mounted top-up (+Z), USB-C (+Y_frd) facing rear (-X_flu), board arrow (+X_frd) facing right (-Y_flu):
  //   FRD_board = (-y_flu, -x_flu, -z_flu) => raw (sx, sy, sz) = (x_flu, y_flu, z_flu).
  // Flat: FLU=(0, 0, +1000) -> FRD=(0, 0, -1000) => raw=(0, 0, +1000)
  emit("flat", 0, 0, 1000);
  // Robot nose (+X_flu = -Y_frd) raised 30 deg: FRD=(0, -500, -866) => raw=(+500, 0, +866)
  emit("nose_up", 500, 0, 866);
  // Robot left (+Y_flu = -X_frd) raised 30 deg: FRD=(-500, 0, -866) => raw=(0, +500, +866)
  emit("left_up", 0, 500, 866);
  // Raise nose motion (gy_FLU = -1000 ddeg/s => gx_FRD = +1000 => raw sy = -1000)
  emit("raise_nose_gyro", 0, -1000, 0);
  // Raise left motion (gx_FLU = +1000 ddeg/s => gy_FRD = -1000 => raw sx = +1000)
  emit("raise_left_gyro", 1000, 0, 0);
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / "probe_bmi.cpp"
        exe = Path(td) / "probe_bmi"
        cpp.write_text(src)
        subprocess.run(["g++", "-std=c++17", "-I", str(fw_dir), str(cpp), "-o", str(exe)], check=True)
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.strip().splitlines()
    vals = {}
    for line in out:
        tag, x, y, z = line.split()
        vals[tag] = (int(x), int(y), int(z))
    mg_to_mps2 = lambda v: tuple(c * 9.80665e-3 for c in v)
    ddeg_to_rads = lambda v: tuple(math.radians(c * 0.1) for c in v)
    assert imu_sign_check("flat", [mg_to_mps2(vals["flat"])], [])[0]
    assert imu_sign_check("nose_up", [mg_to_mps2(vals["nose_up"])], [])[0]
    assert imu_sign_check("left_up", [mg_to_mps2(vals["left_up"])], [])[0]
    assert imu_sign_check("raise_nose_motion", [mg_to_mps2(vals["flat"])], [ddeg_to_rads(vals["raise_nose_gyro"])])[0]
    assert imu_sign_check("raise_left_motion", [mg_to_mps2(vals["flat"])], [ddeg_to_rads(vals["raise_left_gyro"])])[0]


def test_mtf02p_tof_flow_check_and_flight_arm_gate() -> None:
    """Verify MTF-02P Micolink live ToF/flow check and Flight pre-arm ToF gate."""
    from wonderduck_flight.cli import flight_tof_arm_gate, tof_flow_check
    from wonderduck_flight.pico_i2c import unpack_tlm_v3

    tr = MockPicoTransport()
    base = [unpack_tlm_v3(tr.read(0x32, 32))]
    # 1. Valid lift (+0.20 m) and horizontal flow passes
    tr.tof_mm = 320
    tr.flow_vx = 18
    tr.flow_vy = -6
    tr.flow_q = 160
    forward = [unpack_tlm_v3(tr.read(0x32, 32))]
    tr.flow_vx = -6
    tr.flow_vy = 18
    left = [unpack_tlm_v3(tr.read(0x32, 32))]
    ok, detail = tof_flow_check(base, forward, left)
    assert not tof_flow_check(base, left, forward)[0]
    assert ok, f"Expected valid MTF-02P check to pass: {detail}"

    # 2. Factory AUTO mode (tof_valid=0) fails with Micolink hint
    tr_bad = MockPicoTransport()
    tr_bad.tof_mm = 0
    tr_bad.flow_q = 0
    bad_s = [unpack_tlm_v3(tr_bad.read(0x32, 32))]
    ok_bad, msg_bad = tof_flow_check(bad_s, bad_s, bad_s)
    assert not ok_bad and "Micolink" in msg_bad

    # 3. Static ToF (no lift delta) fails
    ok_flat, _ = tof_flow_check(base, base, base)
    assert not ok_flat

    # 4. Flight pre-arm ToF gate blocks hardware Flight without ToF, allows override / BenchSafe / sim
    assert not flight_tof_arm_gate(PicoMode.FLIGHT, sim=False, allow_no_tof=False, tof_valid_recent=False)[0]
    assert flight_tof_arm_gate(PicoMode.FLIGHT, sim=False, allow_no_tof=False, tof_valid_recent=True)[0]
    assert flight_tof_arm_gate(PicoMode.FLIGHT, sim=False, allow_no_tof=True, tof_valid_recent=False)[0]
    assert flight_tof_arm_gate(PicoMode.BENCH_SAFE, sim=False, allow_no_tof=False, tof_valid_recent=False)[0]
    assert flight_tof_arm_gate(PicoMode.FLIGHT, sim=True, allow_no_tof=False, tof_valid_recent=False)[0]


def test_calibrate_thrust_keepalive_and_lock_abort() -> None:
    """Verify BenchCalib keepalive prevents 250 ms timeout lock during typing, and mid-sweep lock aborts."""
    from wonderduck_flight.cli import run_calibrate_thrust

    # 1. Operator takes 600 ms (> 250 ms firmware timeout!) per point while keepalive ticks at 50 Hz -> NO lock!
    tr = MockPicoTransport()
    now_t = [1.0]
    tr.now_fn = lambda: now_t[0]
    link = PicoFlightLink(tr, max_throttle_cap=0.50)

    def fake_sleep(dt: float) -> None:
        now_t[0] += dt

    readings = iter(["220", "850", "225", "860"])
    locked_during_wait = []

    def slow_reader_with_keepalive(_prompt: str, keepalive_fn) -> str:
        for _ in range(30):  # 30 * 20 ms = 600 ms > 250 ms idle timeout!
            now_t[0] += CTRL_DT
            tlm = keepalive_fn()
            if tlm.phase != PicoPhase.ACTIVE:
                locked_during_wait.append((tlm.phase, tlm.fault))
        return next(readings)

    cal = run_calibrate_thrust(
        link, [0.0, 0.25, 0.50], hold_s=0.20,
        read_entry_fn=slow_reader_with_keepalive, sleep_fn=fake_sleep, clock_fn=lambda: now_t[0],
    )
    assert cal is not None and not locked_during_wait, f"Timed out during keepalive: {locked_during_wait}"
    cal.validate()
    assert cal.thrust_l_n[2] > cal.thrust_l_n[1] > 0.0

    # 2. Silent 500 ms wait triggers 250 ms Timeout lock -> pre-point check detects and re-arms cleanly!
    tr2 = MockPicoTransport()
    now2 = [1.0]
    tr2.now_fn = lambda: now2[0]
    link2 = PicoFlightLink(tr2, max_throttle_cap=0.50)
    r2 = iter(["220", "850", "225", "860"])

    def silent_slow_reader(_prompt: str, _keepalive_fn) -> str:
        now2[0] += 0.50  # > 250 ms without keepalive -> forces MockPicoTransport Timeout lock!
        return next(r2)

    cal2 = run_calibrate_thrust(
        link2, [0.0, 0.25, 0.50], hold_s=0.20,
        read_entry_fn=silent_slow_reader, sleep_fn=lambda dt: now2.__setitem__(0, now2[0] + dt), clock_fn=lambda: now2[0],
    )
    assert cal2 is not None, "Expected calibrate-thrust to cleanly re-arm after a paused timeout lock"
    cal2.validate()

    # 3. Interlock opens mid-sweep -> MUST abort immediately (return None), never record bogus thrust!
    tr3 = MockPicoTransport()
    now3 = [1.0]
    tr3.now_fn = lambda: now3[0]
    link3 = PicoFlightLink(tr3, max_throttle_cap=0.50)
    ticks_seen = [0]

    def fault_sleep(dt: float) -> None:
        now3[0] += dt
        ticks_seen[0] += 1
        if tr3.phase == PicoPhase.ACTIVE and tr3.thr_l_pm > 0:
            tr3.interlock_closed = False

    cal3 = run_calibrate_thrust(
        link3, [0.0, 0.25, 0.50], hold_s=0.20,
        read_entry_fn=lambda _p, _k: "999", sleep_fn=fault_sleep, clock_fn=lambda: now3[0],
    )
    assert cal3 is None, "Expected calibrate-thrust to abort when flight controller locks mid-sweep"


def test_pre_arm_takeoff_input_does_not_surge_on_active() -> None:
    """P1 repro: tapping (or holding) up before ACTIVE must produce 0% throttle upon entering ACTIVE."""
    from unittest.mock import patch
    from wonderduck_flight.cli import build_parser, cmd_run

    # Build a scripted run:
    #   ticks 0..1   : disarmed, tap up=1.0
    #   ticks 2..4   : disarmed, neutral
    #   tick  5      : press arm toggle (enters IDLE -> ARMING)
    #   ticks 6..115 : hold neutral across 2 s arming into ACTIVE
    #   ticks 116..135: stay neutral in ACTIVE -> MUST remain 0% throttle!
    #   ticks 136..140: NEW fresh up=1.0 after ACTIVE -> MUST take off!
    tr = MockPicoTransport()
    tr.tof_mm = 70  # standing on floor
    now_t = [10.0]
    tr.now_fn = lambda: now_t[0]

    sent_while_active_neutral: list[tuple[int, int, int]] = []
    sent_after_fresh_up: list[tuple[int, int]] = []
    tick_idx = [0]

    orig_write = tr.write

    def spy_write(addr: int, data: bytes) -> None:
        orig_write(addr, data)
        if tr.phase == PicoPhase.ACTIVE:
            if tick_idx[0] <= 135:
                sent_while_active_neutral.append((tick_idx[0], tr.thr_l_pm, tr.thr_r_pm))
            else:
                sent_after_fresh_up.append((tr.thr_l_pm, tr.thr_r_pm))

    tr.write = spy_write

    class _ScriptedPad:
        def __init__(self, _dev: str = "", *, hover_only: bool = False):
            pass

        def poll(self, airborne: bool = False) -> FlightCommandInput:
            i = tick_idx[0]
            tick_idx[0] += 1
            if i in (0, 1):
                return FlightCommandInput(up=1.0)
            if i == 5:
                return FlightCommandInput(req_arm_toggle=True)
            if i >= 136:
                return FlightCommandInput(up=1.0)
            return FlightCommandInput()

        def close(self) -> None:
            pass

    def fake_sleep(_dt: float) -> None:
        now_t[0] += CTRL_DT

    def fake_monotonic() -> float:
        return now_t[0]

    args = build_parser().parse_args([
        "run", "--assets", str(ASSETS_DIR), "--no-ground-onnx", "--no-servos",
        "--no-trunk-imu", "--no-auto-trim", "--auto-trim-file", "", "--max-ticks", "145",
    ])
    link = PicoFlightLink(tr, max_throttle_cap=0.95)
    with (
        patch("wonderduck_flight.cli._open_pico", return_value=link),
        patch("wonderduck_flight.cli.GamepadInput", _ScriptedPad),
        patch("wonderduck_flight.cli.time.sleep", fake_sleep),
        patch("wonderduck_flight.cli.time.monotonic", fake_monotonic),
        patch("wonderduck_flight.pico_i2c.time.monotonic", fake_monotonic),
    ):
        rc = cmd_run(args)
    assert rc == 0
    assert len(sent_while_active_neutral) >= 15, f"Did not reach ACTIVE cleanly: {len(sent_while_active_neutral)}"
    max_neutral_thr = max(max(tl, tr_) for _, tl, tr_ in sent_while_active_neutral)
    assert max_neutral_thr == 0, f"Pre-arm takeoff latched! Non-zero throttle in ACTIVE neutral: {sent_while_active_neutral[:5]}"
    assert any(tl > 400 and tr_ > 400 for tl, tr_ in sent_after_fresh_up), (
        f"Fresh post-ACTIVE takeoff did not spin motors: {sent_after_fresh_up}"
    )

    # Also verify held up across ARMING -> ACTIVE boundary waits for neutral release before taking off!
    from wonderduck_flight.cli import ArmTakeoffInterlock
    gate = ArmTakeoffInterlock()
    assert gate.filter(FlightCommandInput(up=1.0), motors_live=False).up == 0.0
    assert gate.filter(FlightCommandInput(up=1.0), motors_live=True).up == 0.0   # still held from pre-arm -> blocked!
    assert gate.filter(FlightCommandInput(up=0.0), motors_live=True).up == 0.0   # released -> clears latch
    assert gate.filter(FlightCommandInput(up=1.0), motors_live=True).up == 1.0   # fresh press -> allowed!


def test_estimator_f405_petg_strict_hover_three_voltages() -> None:
    """Verify takeoff and stable hover with the actual sliced-part mass distribution."""
    sys.path.insert(0, str(REPO_ROOT / "sim/flight"))
    from verify_flight_stack import HOVER_CASES, compile_node, fly, summarize

    node = compile_node()
    for name, config in HOVER_CASES.items():
        result = summarize(*fly(node, **config))
        assert result["airborne_s"] is not None, (name, result)
        assert result["touchdown_s"] is None and result["stop_s"] is None, (name, result)
        assert result["tail_max_xy_m"] < .14 and result["tail_max_speed_m_s"] < .16, (name, result)
        assert .23 <= result["tail_min_z_m"] <= result["tail_max_z_m"] <= .27, (name, result)
        assert result["peak_pm"] <= 950, (name, result)


def test_nogo_no_uncommanded_spin_at_35deg_tilt_and_cli_gate() -> None:
    """Audit #1: 35 deg body tilt on ground with neutral stick MUST stay 0% throttle (no hop-save spin)."""
    ctrl = WonderDuckFlightController(
        assets_dir=ASSETS_DIR,
        load_ground_onnx=False,
        tethered_max_z_m=0.25,
        enable_flips=False,
    )
    assert ctrl.enable_ground_hop_save is False
    th = math.radians(35.0)
    quat_35 = np.array([math.cos(0.5 * th), math.sin(0.5 * th), 0.0, 0.0], dtype=np.float64)
    st = FlightState(
        pos=np.array([0.0, 0.0, 0.112], dtype=np.float64),
        quat=quat_35,
        vel_world=np.zeros(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
        tilt_pos=np.zeros(2, dtype=np.float64),
        tilt_vel=np.zeros(2, dtype=np.float64),
        act=np.zeros(2, dtype=np.float64),
        foot_clearance=0.0,
    )
    for _ in range(100):  # 2.0 s
        out = ctrl.step(st, HOME_POSE_14, np.zeros(14), FlightCommandInput(), vbat_v=22.2, grounded_hint=True, accel_norm_mps2=9.81)
        assert out.phase == "ground"
        assert out.edf_active is False
        assert float(out.edf_forces_n[0]) == 0.0 and float(out.edf_forces_n[1]) == 0.0

    # Also verify CLI refuses Flight arming when robot is tilted 35 deg on ground!
    from unittest import mock as umock
    from wonderduck_flight import cli as cli_mod

    mock_t = MockPicoTransport()
    mock_t.accel_mg = [0, int(round(1000 * math.sin(th))), int(round(1000 * math.cos(th)))]

    class _ArmPressPad:
        def __init__(self, _dev: str, *, hover_only: bool = False):
            self.n = 0

        def poll(self, airborne: bool = False):
            self.n += 1
            return FlightCommandInput(req_arm_toggle=(self.n == 3))

        def close(self) -> None:
            pass

    with (
        umock.patch.object(cli_mod, "LinuxUsbCdcTransport", return_value=mock_t),
        umock.patch.object(cli_mod, "GamepadInput", _ArmPressPad),
    ):
        rc = cli_mod.main([
            "run", "--assets", str(ASSETS_DIR),
            "--no-servos", "--no-trunk-imu", "--no-ground-onnx", "--no-auto-trim",
            "--max-ticks", "8",
        ])
    assert rc == 0
    assert mock_t.phase in (PicoPhase.LOCKED, PicoPhase.IDLE)
    assert mock_t.thr_l_pm == 0 and mock_t.thr_r_pm == 0


def test_nogo_vbat_critical_autoland_uncancellable_and_locked() -> None:
    """Audit #7: Critical-battery AutoLand CANNOT be cancelled by sustained pilot stick input or re-taken off."""
    ctrl = WonderDuckFlightController(
        assets_dir=ASSETS_DIR,
        load_ground_onnx=False,
        tethered_max_z_m=0.50,
        enable_flips=True,
    )
    air_st = FlightState(
        pos=np.array([0.0, 0.0, 0.40], dtype=np.float64),
        quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        vel_world=np.zeros(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
        tilt_pos=np.zeros(2, dtype=np.float64),
        tilt_vel=np.zeros(2, dtype=np.float64),
        act=np.array([12.0, 12.0], dtype=np.float64),
        foot_clearance=0.29,
    )
    ctrl.phase = "air"
    ctrl.z = 0.40
    # 1. Trigger the sustained critical voltage protection.
    for _ in range(26):
        out = ctrl.step(air_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(), vbat_v=19.0, grounded_hint=False, accel_norm_mps2=9.81)
    assert ctrl.vbat_forced_land is True
    assert ctrl.auto_land is True
    assert out.submode == "autoland"

    # 2. Hold sustained aggressive pilot commands (up + vx + strafe + flip + berserk) for 1 s
    pilot_fight = FlightCommandInput(up=1.0, vx_twist=0.3, strafe=0.5, wz_twist=0.4, req_flip=True, berserk=True)
    for _ in range(50):
        out = ctrl.step(air_st, HOME_POSE_14, np.zeros(14), pilot_fight, vbat_v=19.0, grounded_hint=False, accel_norm_mps2=9.81)
        assert ctrl.vbat_forced_land is True
        assert ctrl.auto_land is True
        assert out.submode == "autoland"

    # 3. Touch down -> transitions to ground with vbat_landed_lock=True
    ground_st = FlightState(
        pos=np.array([0.0, 0.0, 0.112], dtype=np.float64),
        quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        vel_world=np.zeros(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
        tilt_pos=np.zeros(2, dtype=np.float64),
        tilt_vel=np.zeros(2, dtype=np.float64),
        act=np.zeros(2, dtype=np.float64),
        foot_clearance=0.0,
    )
    for _ in range(5):
        out = ctrl.step(ground_st, HOME_POSE_14, np.zeros(14), pilot_fight, vbat_v=19.6, grounded_hint=True, accel_norm_mps2=9.81)
    assert ctrl.phase == "ground"
    assert ctrl.vbat_landed_lock is True
    assert out.edf_active is False

    # 4. Release stick and press up=1.0 again -> MUST STAY LOCKED ON GROUND (0% throttle)!
    ctrl.step(ground_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(), vbat_v=22.2, grounded_hint=True, accel_norm_mps2=9.81)
    for _ in range(30):
        out = ctrl.step(ground_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(up=1.0), vbat_v=22.2, grounded_hint=True, accel_norm_mps2=9.81)
        assert ctrl.phase == "ground"
        assert out.edf_active is False
        assert float(out.edf_forces_n[0]) == 0.0 and float(out.edf_forces_n[1]) == 0.0


def test_nogo_throttle_ceiling_enforced_inside_cpp_f405_inner_loop() -> None:
    """Audit #5: C++ F405 inner-loop roll correction MUST NEVER exceed host/firmware throttle ceiling."""
    import ctypes
    from wonderduck_flight.pico_i2c import PicoFlightLink, decode_throttle_cap_pm, encode_throttle_cap_code

    fw_dir = REPO_ROOT / "firmware/micoair405v2_flight_node"
    bridge_cpp = r"""
#include <stdint.h>
#include "protocol_v3.h"
#include "f405_inner_loop.h"
extern "C" {
struct CapTest { wd::Controller ctrl; wd::F405InnerLoop inner; wd::TelemetrySnapshot snap; };
CapTest* cap_new() {
  auto* s = new CapTest();
  s->snap.imu_ok = true; s->snap.interlock_closed = true; s->snap.tof_valid = true;
  return s;
}
void cap_free(CapTest* s) { delete s; }
void cap_feed(CapTest* s, const uint8_t* pkt, uint32_t ms) {
  s->ctrl.receive(pkt, 12, ms, true, true);
}
void cap_step(CapTest* s, int16_t gx_ddeg, uint32_t ms, uint16_t* tl, uint16_t* tr, uint16_t* eff_cap) {
  s->inner.updateImu1kHz(gx_ddeg, 0, 0, 0, 0, 1000, 0.001f);
  auto o = s->inner.stepControl400Hz(s->ctrl, s->snap, ms, 0.0025f);
  *tl = o.thr_l_pm; *tr = o.thr_r_pm; *eff_cap = s->ctrl.effectiveThrottleCapPm();
}
}
"""
    assert decode_throttle_cap_pm(encode_throttle_cap_code(0.95) << 4, 950) == 950
    assert decode_throttle_cap_pm(encode_throttle_cap_code(0.75) << 4, 950) == 750
    assert decode_throttle_cap_pm(encode_throttle_cap_code(0.77) << 4, 950) == 750  # rounds DOWN

    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / "cap_bridge.cpp"
        so = Path(td) / "libcap.so"
        cpp.write_text(bridge_cpp)
        subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-I", str(fw_dir), str(cpp), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
        lib.cap_new.restype = ctypes.c_void_p
        lib.cap_free.argtypes = [ctypes.c_void_p]
        lib.cap_feed.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        lib.cap_step.argtypes = [ctypes.c_void_p, ctypes.c_int16, ctypes.c_uint32,
                                 ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16)]

        for cap_frac, expected_cap_pm in ((0.95, 950), (0.75, 750)):
            captured: list[bytes] = []

            class _CapTransport:
                def write(self, _addr: int, data: bytes) -> None:
                    captured.append(bytes(data))

                def read(self, _addr: int, _n: int) -> bytes:
                    return b""

                def close(self) -> None:
                    pass

            link = PicoFlightLink(_CapTransport(), max_throttle_cap=cap_frac)
            st = lib.cap_new()
            try:
                # 1. Idle -> Arming (2s) -> Active
                link.send_idle(mode=PicoMode.FLIGHT, read_back=False)
                lib.cap_feed(st, captured[-1], 100)
                for i in range(110):
                    link.send_command(PicoMode.FLIGHT, 0.0, 0.0, 0.0, 0.0, enable=True, read_back=False)
                    lib.cap_feed(st, captured[-1], 120 + i * 20)
                # 2. Request 100% throttle from host AND inject huge -4.5 rad/s (-2580 ddeg/s) roll rate!
                link.send_command(PicoMode.FLIGHT, 1.0, 1.0, 0.0, 0.0, enable=True, read_back=False)
                lib.cap_feed(st, captured[-1], 2400)
                tl, tr, ec = ctypes.c_uint16(0), ctypes.c_uint16(0), ctypes.c_uint16(0)
                lib.cap_step(st, -2580, 2405, ctypes.byref(tl), ctypes.byref(tr), ctypes.byref(ec))
                assert ec.value == expected_cap_pm
                assert tl.value <= expected_cap_pm and tr.value <= expected_cap_pm, (
                    f"Inner loop exceeded {expected_cap_pm} pm: L={tl.value}, R={tr.value}"
                )
                assert tl.value != tr.value  # Roll damping authority preserved via collective pullback!
            finally:
                lib.cap_free(st)


def test_cli_refuses_arm_with_disconnected_leg_bus() -> None:
    from unittest import mock
    from wonderduck_flight import cli

    bus = MockPicoTransport()
    bus.tof_mm = 68
    pad = mock.Mock(disconnected=False)
    pad.poll.side_effect = [FlightCommandInput(req_arm_toggle=t == 3) for t in range(8)]
    legs = mock.Mock()
    legs.read_feedback.side_effect = OSError("ttyS3 disconnected")
    legs.write_targets_14.side_effect = OSError("ttyS3 disconnected")
    phases = []

    def write(addr, cmd):
        MockPicoTransport.write(bus, addr, cmd)
        phases.append(bus.phase)

    bus.write = write
    with (
        mock.patch.object(cli, "LinuxUsbCdcTransport", return_value=bus),
        mock.patch.object(cli, "HxServoBus", return_value=legs),
        mock.patch.object(cli, "GamepadInput", return_value=pad),
        mock.patch.object(cli.time, "sleep", lambda _: None),
        mock.patch.object(cli.signal, "signal"),
    ):
        rc = cli.main([
            "run", "--assets", str(ASSETS_DIR), "--no-trunk-imu", "--no-ground-onnx",
            "--no-auto-trim", "--max-ticks", "8",
        ])
    assert rc == 0 and pad.poll.call_count == 8
    assert phases and all(state == PicoPhase.IDLE for state in phases)


def test_nogo_mujoco_tethered_ceiling_and_21v_touchdown_no_respin() -> None:
    """Require liftoff, forced descent, physical touchdown and three seconds of zero PWM."""
    sys.path.insert(0, str(REPO_ROOT / "sim/flight"))
    from verify_flight_stack import CEILING_CASES, LAND_CASES, compile_node, fly, summarize

    node = compile_node()
    for name, config in {**CEILING_CASES, **LAND_CASES}.items():
        mass, trace = fly(node, **config)
        result = summarize(mass, trace)
        assert result["airborne_s"] is not None and result["airborne_s"] < 2.4, (name, result)
        assert result["peak_z_m"] <= .285, (name, result)
        assert 0 < result["peak_pm"] <= round(1000 * config.get("cap", .95)), (name, result)
        if name in CEILING_CASES:
            assert .23 <= result["end_z_m"] <= .265, (name, result)
            assert result["touchdown_s"] is None and result["stop_s"] is None, (name, result)
            continue
        forced, touch, stop = (result[key] for key in ("forced_land_s", "touchdown_s", "stop_s"))
        assert None not in (forced, touch, stop), (name, result)
        assert 2.4 <= forced < touch <= stop <= touch + .25, (name, result)
        assert trace[-1]["time_s"] - stop >= 3., (name, result)
        assert result["post_stop_peak_pm"] == 0, (name, result)
        assert result["battery_locked"] or result["fault_locked"], (name, result)
        assert trace[-1]["feet"] == 2 and trace[-1]["phase"] == "ground", (name, result)


def test_hover_checkpoint_matches_published_policy() -> None:
    """The residual network and feedback matrix belong to the same checkpoint."""
    with np.load(REPO_ROOT / "results/flight/ppo.npz") as checkpoint:
        for path in (POLICY_JSON, *(REPO_ROOT / "web" / build / "robot/flight/policy.json"
                                     for build in ("arena-dist", "arena-wide"))):
            policy = json.loads(path.read_text(encoding="utf-8"))
            for key in ("0.weight", "0.bias", "2.weight", "2.bias"):
                np.testing.assert_array_equal(policy["actor"][key], checkpoint[key], err_msg=str(path))
            np.testing.assert_array_equal(policy["flightGain"], checkpoint["flightGain"], err_msg=str(path))


def test_hover_recovers_from_lateral_pulse() -> None:
    """Exercise both estimator and inner loop after a short lateral disturbance."""
    sys.path.insert(0, str(REPO_ROOT / "sim/flight"))
    from verify_flight_stack import compile_node, fly, summarize

    node = compile_node()
    force = np.zeros((400, 3))
    force[128:143] = [-1.3, 1.4, -.38]
    for petg in (False, True):
        mass, rows = fly(node, petg=petg, wind=force, ticks=len(force), voltage=22.2)
        result = summarize(mass, rows)
        assert result["airborne_s"] is not None and result["airborne_s"] < rows[128]["time_s"]
        assert result["touchdown_s"] is None and result["forced_land_s"] is None
        assert result["tail_max_speed_m_s"] < .16
        assert all(math.hypot(r["xy_m"], r["z_m"] - .25) < .14 for r in rows[-50:])


def test_assembly_dynamics_match_deployment() -> None:
    """Check that the HOME, sliced and browser plants refer to the same set of parts."""
    import xml.etree.ElementTree as ET
    import mujoco as mj
    sys.path.insert(0, str(REPO_ROOT / "sim/flight"))
    from plant import plant
    from wonderduck_flight.constants import ROBOT_MASS_KG

    cad = REPO_ROOT / "cad"
    manifest = json.loads((cad / "parts.json").read_text())
    balance = json.loads((cad / "analysis/balance.json").read_text())
    slices = json.loads((cad / "analysis/petg-slicing.json").read_text())
    policy = json.loads(POLICY_JSON.read_text())
    pack = ET.parse(ASSETS_DIR / "pack.xml")
    model = plant()
    expected = balance["assembly_kg"]
    assert abs(ROBOT_MASS_KG - expected) < 1e-5
    assert abs(mj.mj_getTotalmass(model) - expected) < 1e-6
    assert abs(sum(policy["trim"][:2]) - expected * 9.81) < 1e-4
    assert abs(sum(float(n.get("mass")) for n in pack.iter("inertial")) - balance["backpack_kg"]) < 1e-6
    assert np.allclose(policy["axis"], manifest["axis_m"], atol=1e-8, rtol=0)
    assert policy["roles"] == {p["name"]: p["role"] for p in manifest["parts"]}
    for side, sign in (("L", 1), ("R", -1)):
        axis = np.asarray(manifest["axis_m"]) * [1., sign, 1.]
        assert np.allclose(model.body("pod_" + side).pos, axis, atol=1e-8, rtol=0)
        web_axis = np.fromstring(pack.find(f".//body[@name='f_pod_{side}']").get("pos"), sep=" ")
        assert np.allclose(web_axis, axis, atol=1e-8, rtol=0)
    part_g = sum(item["part_g"] for item in slices["items"].values())
    assert len(slices["items"]) == balance["printed_parts"]
    assert abs(mj.mj_getTotalmass(plant(petg=True)) - expected -
               (part_g - balance["print_mass_kg"] * 1000) / 1000) < 1e-6


def test_reaudit_indoor_air_recover_deadlock_eliminated() -> None:
    """Re-Audit #2: Indoor mode MUST NEVER enter air_recover deadlock when pitched 25 deg and descending/landing."""
    ctrl = WonderDuckFlightController(
        assets_dir=ASSETS_DIR,
        load_ground_onnx=False,
        tethered_max_z_m=0.35,
        enable_flips=False,
        indoor_safe_mode=True,
    )
    th = math.radians(25.0)  # 25 deg pitch (> 22 deg outdoor air_recover trigger, < 55 deg cutoff)
    q_pitch25 = np.array([math.cos(0.5 * th), 0.0, math.sin(0.5 * th), 0.0], dtype=np.float64)
    air_st = FlightState(
        pos=np.array([0.0, 0.0, 0.35], dtype=np.float64),
        quat=q_pitch25,
        vel_world=np.zeros(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
        tilt_pos=np.zeros(2, dtype=np.float64),
        tilt_vel=np.zeros(2, dtype=np.float64),
        act=np.array([12.0, 12.0], dtype=np.float64),
        foot_clearance=0.24,
    )
    ctrl.phase = "air"
    ctrl.z = 0.35

    # Step 1: Request AutoLand, cancel with up=1.0, re-request AutoLand while pitched 25 deg!
    ctrl.step(air_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(req_autoland=True), vbat_v=22.2, grounded_hint=False)
    ctrl.step(air_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(up=1.0), vbat_v=22.2, grounded_hint=False)
    for _ in range(5):
        out = ctrl.step(air_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(req_autoland=True), vbat_v=22.2, grounded_hint=False)
        assert ctrl.air_recover is False, "Indoor safe mode MUST NOT enter air_recover!"
        assert ctrl.auto_land is True
        assert out.submode == "autoland"

    # Step 2: Drop battery to critical + touch down grounded -> MUST cut to ground 0% cleanly!
    gnd_st = FlightState(
        pos=np.array([0.0, 0.0, 0.112], dtype=np.float64),
        quat=q_pitch25,
        vel_world=np.zeros(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
        tilt_pos=np.zeros(2, dtype=np.float64),
        tilt_vel=np.zeros(2, dtype=np.float64),
        act=np.array([10.0, 10.0], dtype=np.float64),
        foot_clearance=0.0,
    )
    for _ in range(20):
        out = ctrl.step(gnd_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(), vbat_v=19.2, grounded_hint=True)
    assert ctrl.phase == "ground"
    assert out.edf_active is False
    assert float(out.edf_forces_n[0]) == 0.0 and float(out.edf_forces_n[1]) == 0.0


def test_reaudit_takeoff_stall_abort_and_low_twr_refusal() -> None:
    """Re-Audit #3: Blocked/stalled ground takeoff aborts cleanly (no 6.96s 95% burn), down aborts, low TWR refused."""
    gnd_st = FlightState(
        pos=np.array([0.0, 0.0, 0.112], dtype=np.float64),
        quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        vel_world=np.zeros(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
        tilt_pos=np.zeros(2, dtype=np.float64),
        tilt_vel=np.zeros(2, dtype=np.float64),
        act=np.zeros(2, dtype=np.float64),
        foot_clearance=0.0,
    )

    # A: Low TWR (< 1.05) refuses takeoff outright
    ctrl_low = WonderDuckFlightController(
        assets_dir=ASSETS_DIR, load_ground_onnx=False,
        peak_thrust_n=12.5, robot_mass_kg=2.60, tethered_max_z_m=0.25,
    )
    for _ in range(10):
        out = ctrl_low.step(gnd_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(up=1.0), vbat_v=21.0, grounded_hint=True)
        assert ctrl_low.phase == "ground"
        assert out.edf_active is False

    # B: Blocked takeoff (robot tied down at foot_clearance=0) + pilot releases up -> aborts within <=0.80s, zero auto-retry!
    ctrl_blk = WonderDuckFlightController(
        assets_dir=ASSETS_DIR, load_ground_onnx=False,
        peak_thrust_n=17.5, robot_mass_kg=2.50, tethered_max_z_m=0.25,
    )
    ctrl_blk.step(gnd_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(up=1.0), vbat_v=22.2, grounded_hint=True)
    assert ctrl_blk.phase == "takeoff"
    aborted_tick = None
    for t in range(1, 55):
        out = ctrl_blk.step(gnd_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(), vbat_v=22.2, grounded_hint=True)
        if ctrl_blk.phase == "ground" and aborted_tick is None:
            aborted_tick = t
    assert aborted_tick is not None and aborted_tick <= 40, f"Blocked takeoff hung too long: tick={aborted_tick}"
    assert ctrl_blk.phase == "ground" and out.edf_active is False

    # C: Pilot presses down=1.0 during ground takeoff -> immediate abort on same tick!
    ctrl_dn = WonderDuckFlightController(
        assets_dir=ASSETS_DIR, load_ground_onnx=False,
        peak_thrust_n=17.5, robot_mass_kg=2.50, tethered_max_z_m=0.25,
    )
    ctrl_dn.step(gnd_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(up=1.0), vbat_v=22.2, grounded_hint=True)
    assert ctrl_dn.phase == "takeoff"
    out_dn = ctrl_dn.step(gnd_st, HOME_POSE_14, np.zeros(14), FlightCommandInput(down=1.0), vbat_v=22.2, grounded_hint=True)
    assert ctrl_dn.phase == "ground" and out_dn.edf_active is False


def test_reaudit_cli_gates_flock_gamepad_cal_and_estimator_geometry() -> None:
    """Re-Audit #4/#5/#6/#7/#8: I2C flock, ArmSupervisor interlock, JS_EVENT_INIT, NaN cal, 3D ToF lever arm, trunk IMU fallback."""
    import struct
    from unittest import mock as umock
    from wonderduck_flight import cli as cli_mod
    from wonderduck_flight.cli import ArmSupervisor, evaluate_flight_arm_gate, run_calibrate_thrust
    from wonderduck_flight.constants import MTF02P_MOUNT_OFFSET_X_M, MTF02P_MOUNT_OFFSET_Z_M
    from wonderduck_flight.hw_wonderduck import GamepadInput
    from wonderduck_flight.pico_i2c import I2CBusLock, PicoTelemetry, quantize_flight_throttle_cap

    # 1. I2C flock mutex prevents second concurrent holder on same bus
    with tempfile.TemporaryDirectory() as td:
        lock1 = I2CBusLock(bus_num=99, lock_dir=td)
        lock2 = I2CBusLock(bus_num=99, lock_dir=td)
        lock1.acquire()
        try:
            try:
                lock2.acquire()
                raise AssertionError("Second concurrent I2CBusLock MUST fail!")
            except RuntimeError:
                pass
        finally:
            lock1.release()
        lock2.acquire()
        lock2.release()

    # 2. ArmSupervisor revokes requested=True if interlock is open even BEFORE engaged!
    arm = ArmSupervisor()
    arm.toggle()
    assert arm.requested is True and arm.engaged is False
    assert arm.observe(PicoPhase.LOCKED, interlock_closed=False) is True
    assert arm.requested is False

    # 3. CLI evaluate_flight_arm_gate checks servos + 22.4 V minimum + interlock
    base_tlm = PicoTelemetry(
        version=3, seq=1, mode=PicoMode.FLIGHT, phase=PicoPhase.IDLE, fault=PicoFault.OK,
        imu_ok=True, tof_valid=True, flow_valid=True, servo_l_ok=True, servo_r_ok=True,
        interlock_closed=True, vbat_low=False, vbat_crit=False, vbat_v=22.5, tof_m=0.07,
        flow_vx_cms_at_1m=0.0, flow_vy_cms_at_1m=0.0, flow_quality=150,
        gyro_rad_s=(0.0, 0.0, 0.0), accel_mps2=(0.0, 0.0, 9.81),
        tilt_l_rad=0.0, tilt_r_rad=0.0, rx_time_s=10.0,
    )
    from dataclasses import replace
    assert evaluate_flight_arm_gate(PicoMode.FLIGHT, base_tlm, tlm_fresh=True, killed=False, tof_recent=True)[0] is True
    assert evaluate_flight_arm_gate(PicoMode.FLIGHT, replace(base_tlm, servo_l_ok=False), tlm_fresh=True, killed=False, tof_recent=True)[0] is False
    assert evaluate_flight_arm_gate(PicoMode.FLIGHT, replace(base_tlm, vbat_v=22.3), tlm_fresh=True, killed=False, tof_recent=True)[0] is False
    assert evaluate_flight_arm_gate(PicoMode.FLIGHT, replace(base_tlm, interlock_closed=False), tlm_fresh=True, killed=False, tof_recent=True)[0] is False
    assert abs(quantize_flight_throttle_cap(0.94) - 0.90) < 1e-6

    # 4. Gamepad JS_EVENT_INIT (0x80) syncs state without firing synthetic arm/kill edge + disconnect sets flag
    r_fd, w_fd = os.pipe()
    os.set_blocking(r_fd, False)
    pad = GamepadInput("/dev/null")
    pad._fd = r_fd
    pad.ever_connected = True
    pad.disconnected = False
    pad._wait_neutral_after_connect = False
    # Send synthetic JS_EVENT_INIT (0x80 | 0x01) with Start(7)=1 and B(1)=1
    os.write(w_fd, struct.pack("<IhBB", 0, 1, 0x81, 7) + struct.pack("<IhBB", 0, 1, 0x81, 1))
    cmd_init = pad.poll()
    assert cmd_init.req_arm_toggle is False and cmd_init.emergency_kill is False
    os.close(w_fd)
    # EOF on pipe -> triggers disconnect cleanup!
    cmd_eof = pad.poll()
    assert pad.disconnected is True and cmd_eof.up == 0.0
    pad.close()

    # 5. ThrustCalibration rejects NaN/Inf and guards force_to_throttle
    bad_cal = ThrustCalibration(
        throttle_points=(0.0, 0.5, 1.0),
        thrust_l_n=(0.0, float("nan"), 16.0),
        thrust_r_n=(0.0, 8.0, 16.0),
    )
    try:
        bad_cal.validate()
        raise AssertionError("NaN thrust LUT MUST be rejected")
    except ValueError:
        pass
    assert ThrustCalibration().force_to_throttle(float("nan"), "L") == 0.0

    # 6. run_calibrate_thrust aborts immediately on PHYSICAL lock between points (NO silent auto-rearm!)
    tr = MockPicoTransport()
    now_t = [1.0]
    tr.now_fn = lambda: now_t[0]
    link = PicoFlightLink(tr, max_throttle_cap=0.50)

    def _trip_estop_between_points(_prompt: str, _ka) -> str:
        tr.interlock_closed = False
        tr.write(0x32, b"")  # latches PHYSICAL lock
        tr.interlock_closed = True  # operator re-closes switch without restarting calib
        return "220"

    res_cal = run_calibrate_thrust(
        link, [0.0, 0.25, 0.50], hold_s=0.10,
        read_entry_fn=_trip_estop_between_points,
        sleep_fn=lambda dt: now_t.__setitem__(0, now_t[0] + dt),
        clock_fn=lambda: now_t[0],
    )
    assert res_cal is None, "calibrate-thrust MUST abort after PHYSICAL E-STOP lock between points!"

    # 7. Estimator 3D MTF-02P lever-arm projection (15 deg nose-up) & 80 mm optical-flow minimum gate
    est = FlightStateEstimator()
    th = math.radians(-15.0)  # FLU pitch -15 deg = nose UP 15 deg
    c, s = math.cos(th), math.sin(th)
    # R_y(th) row 2 is [-sin(th), 0, cos(th)]
    z_true = 0.40
    z_mtf_true = z_true + (-s) * MTF02P_MOUNT_OFFSET_X_M + c * MTF02P_MOUNT_OFFSET_Z_M
    tof_exact = z_mtf_true / c
    est.quat[:] = [math.cos(0.5 * th), 0.0, math.sin(0.5 * th), 0.0]
    est.pos[2] = z_true
    tlm_15 = replace(
        base_tlm,
        tof_m=tof_exact,
        accel_mps2=(-s * 9.81, 0.0, c * 9.81),
        flow_vx_cms_at_1m=0.0,
        flow_vy_cms_at_1m=0.0,
    )
    for _ in range(25):
        st15 = est.update(tlm_15, None, (0.0, 0.0), np.zeros(2), dt=CTRL_DT)
    assert abs(float(st15.pos[2]) - z_true) < 0.004, f"3D ToF lever-arm Z error too large: {st15.pos[2]:.4f} vs {z_true}"

    # Optical flow ignored when tof_m = 0.070 m (< 0.080 m MIN_FLOW_TOF_M)
    est2 = FlightStateEstimator()
    tlm_low_flow = replace(base_tlm, tof_m=0.070, flow_vx_cms_at_1m=400.0, flow_vy_cms_at_1m=-400.0)
    st_low = est2.update(tlm_low_flow, None, (0.0, 0.0), np.zeros(2), dt=CTRL_DT)
    assert abs(float(st_low.vel_world[0])) < 0.02 and abs(float(st_low.vel_world[1])) < 0.02

    # 8. CLI cmd_run catches trunk_imu.read() OSError and falls back cleanly without crashing!
    class _FailingTrunkImu:
        def __init__(self, *_a, **_kw):
            self.closed = False

        def read(self):
            raise OSError("trunk IMU I2C NACK")

        def close(self):
            self.closed = True

    class _QuietPad:
        disconnected = False

        def __init__(self, _dev: str, *, hover_only: bool = False):
            pass

        def poll(self, airborne: bool = False):
            return FlightCommandInput()

        def close(self):
            pass

    mock_t2 = MockPicoTransport()
    with (
        umock.patch.object(cli_mod, "LinuxUsbCdcTransport", return_value=mock_t2),
        umock.patch.object(cli_mod, "TrunkI2cImu", _FailingTrunkImu),
        umock.patch.object(cli_mod, "GamepadInput", _QuietPad),
    ):
        rc = cli_mod.main([
            "run", "--assets", str(ASSETS_DIR),
            "--no-servos", "--no-ground-onnx", "--no-auto-trim", "--max-ticks", "8",
        ])
    assert rc == 0


def test_usb_cdc_transport_pty_loopback_and_cli_selection() -> None:
    """Verify framed Protocol v3 over USB-C CDC (PTY loopback), DeviceLock mutex, and CLI transport routing."""
    import os
    import pty
    import select
    import tempfile
    import threading
    import wonderduck_flight.cli as cli_mod
    from wonderduck_flight.pico_i2c import (
        CMD_LEN_V3,
        DeviceLock,
        LinuxUsbCdcTransport,
        MockPicoTransport,
        PicoFlightLink,
        PicoMode,
        PicoPhase,
        TLM_LEN_V3,
        TLM_LEN_V4,
        USB_POLL_FRAME,
        USB_POLL_FRAME_V4,
        USB_SYNC,
    )

    # 1. CLI defaults to USB-C CDC, switches cleanly to legacy I2C when --i2c-bus is given
    p = cli_mod.build_parser()
    a_def = p.parse_args(["status", "--once"])
    assert cli_mod._resolve_transport_args(a_def) == ("usb", "auto", 5)
    a_usb = p.parse_args(["status", "--usb-port", "/dev/ttyACM0", "--once"])
    assert cli_mod._resolve_transport_args(a_usb) == ("usb", "/dev/ttyACM0", 5)
    a_i2c = p.parse_args(["status", "--i2c-bus", "3", "--once"])
    assert cli_mod._resolve_transport_args(a_i2c) == ("i2c", "auto", 3)

    # 2. Exclusive DeviceLock rejects second concurrent owner on the same USB port
    with tempfile.TemporaryDirectory() as td:
        l1 = DeviceLock("usb_ttyACM0", lock_dir=td)
        l2 = DeviceLock("usb_ttyACM0", lock_dir=td)
        l1.acquire()
        try:
            try:
                l2.acquire()
                raise AssertionError("Second concurrent DeviceLock MUST fail!")
            except RuntimeError:
                pass
        finally:
            l1.release()
        l2.acquire()
        l2.release()

    # 3. Full binary framed Protocol v3 loopback over a real OS PTY mimicking STM32F405 USB CDC
    master_fd, slave_fd = pty.openpty()
    slave_path = os.ttyname(slave_fd)
    f405 = MockPicoTransport()
    f405.baro_ok = True
    f405.baro_alt_mm = 1234
    stop_evt = threading.Event()

    def _f405_usb_emu() -> None:
        rx = bytearray()
        # Inject stale 2 Hz ASCII diagnostic noise before host connects to verify flush/resync!
        os.write(master_fd, b"[MicoAir405v2 v3.1] ph=0 flt=0 imu=1\r\n")
        while not stop_evt.is_set():
            r, _, _ = select.select([master_fd], [], [], 0.02)
            if not r:
                continue
            try:
                chunk = os.read(master_fd, 256)
            except OSError:
                break
            if not chunk:
                break
            rx.extend(chunk)
            while True:
                idx = rx.find(USB_SYNC)
                if idx < 0:
                    rx.clear()
                    break
                if idx > 0:
                    del rx[:idx]
                if len(rx) < 4:
                    break
                if rx[:4] == USB_POLL_FRAME_V4:
                    del rx[:4]
                    tlm = f405.read(0x32, TLM_LEN_V4)
                    os.write(master_fd, USB_SYNC + tlm)
                elif rx[:4] == USB_POLL_FRAME:
                    del rx[:4]
                    tlm = f405.read(0x32, TLM_LEN_V3)
                    os.write(master_fd, USB_SYNC + tlm)
                elif len(rx) >= 2 + CMD_LEN_V3:
                    cmd = bytes(rx[2 : 2 + CMD_LEN_V3])
                    del rx[: 2 + CMD_LEN_V3]
                    f405.write(0x32, cmd)
                else:
                    break

    t = threading.Thread(target=_f405_usb_emu, daemon=True)
    t.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            tr = LinuxUsbCdcTransport(port=slave_path, timeout_s=0.25, lock_dir=td)
            link = PicoFlightLink(tr)
            try:
                tlm0 = link.read_telemetry()
                assert tlm0.phase == PicoPhase.LOCKED
                assert tlm0.version == 4 and tlm0.baro_ok and abs(tlm0.baro_alt_m - 1.234) < 1e-3
                tlm1 = link.send_idle(mode=PicoMode.BENCH_SAFE, read_back=True)
                assert tlm1 is not None and tlm1.phase == PicoPhase.IDLE and tlm1.seq == 1
                tlm2 = link.send_command(PicoMode.BENCH_SAFE, 0.0, 0.0, 0.0, 0.0, enable=True, read_back=True)
                assert tlm2 is not None and tlm2.phase == PicoPhase.ARMING and tlm2.seq == 2
            finally:
                link.close()
    finally:
        stop_evt.set()
        t.join(timeout=1.0)
        os.close(master_fd)
        os.close(slave_fd)


def test_estimator_tilted_bench_no_vz_windup_and_tracks_tof_lift() -> None:
    """Verify tilted anti-windup, table-edge/box terrain separation (z_world held), and true baro+ToF climb."""
    from wonderduck_flight.estimator import FlightStateEstimator
    from wonderduck_flight.pico_i2c import PicoFault, PicoMode, PicoPhase, PicoTelemetry

    def _tlm(tof_m: float, baro_ok: bool = True, baro_alt_m: float = 0.0, accel=(0.0, 0.0, 9.81)) -> PicoTelemetry:
        return PicoTelemetry(
            version=4, seq=1, mode=PicoMode.BENCH_SAFE, phase=PicoPhase.IDLE, fault=PicoFault.OK,
            imu_ok=True, tof_valid=True, flow_valid=True, servo_l_ok=True, servo_r_ok=True,
            interlock_closed=False, vbat_low=False, vbat_crit=False, vbat_v=23.0,
            tof_m=tof_m, flow_vx_cms_at_1m=0.0, flow_vy_cms_at_1m=0.0, flow_quality=100,
            gyro_rad_s=(0.0, 0.0, 0.0), accel_mps2=accel,
            tilt_l_rad=0.0, tilt_r_rad=0.0, rx_time_s=0.0, bench_only=True,
            baro_ok=baro_ok, baro_alt_m=baro_alt_m,
        )

    # 1. Sitting tilted at 20 mm ToF must NEVER wind up vz negative
    est = FlightStateEstimator()
    for _ in range(1000):
        st = est.update(_tlm(0.02, baro_ok=True, baro_alt_m=0.0, accel=(-6.92, -1.44, 6.88)), None, (0.0, 0.0), np.zeros(2), dt=0.02)
    assert abs(float(st.vel_world[2])) < 0.2, f"vz wound up on tilted floor: {st.vel_world[2]}"

    # 2. Hovering at 0.25 m above a 0.75 m table, then flying off the table edge over the floor:
    #    ToF jumps 0.2065 m -> 0.9565 m while baro & IMU stay steady at 0.25 m.
    #    Absolute z_world MUST stay rock-steady at ~0.25 m; terrain_z absorbs -0.75 m; agl_z = 1.00 m!
    est2 = FlightStateEstimator()
    est2.reset(z0=0.25)
    for _ in range(50):
        st2 = est2.update(_tlm(0.25 - 0.0435, baro_ok=True, baro_alt_m=0.25), None, (0.0, 0.0), np.array([12.5, 12.5]), dt=0.02)
    assert abs(float(st2.pos[2]) - 0.25) < 0.02
    for _ in range(80):
        st2 = est2.update(_tlm(1.00 - 0.0435, baro_ok=True, baro_alt_m=0.25), None, (0.0, 0.0), np.array([12.5, 12.5]), dt=0.02)
    assert abs(float(st2.pos[2]) - 0.25) < 0.025, f"table-edge drop pulled absolute z_world: {st2.pos[2]}"
    assert abs(float(st2.terrain_z) - (-0.75)) < 0.03, f"terrain_z did not absorb table drop: {st2.terrain_z}"
    assert abs(float(st2.surface_z) - 1.00) < 0.03, f"agl_z should read 1.00 m above floor: {st2.surface_z}"

    # 3. Flying over a 0.40 m box while hovering at 0.80 m: z_world stays 0.80 m, terrain_z = +0.40 m
    est3 = FlightStateEstimator()
    est3.reset(z0=0.80)
    for _ in range(50):
        est3.update(_tlm(0.80 - 0.0435, baro_ok=True, baro_alt_m=0.80), None, (0.0, 0.0), np.array([12.5, 12.5]), dt=0.02)
    for _ in range(80):
        st3 = est3.update(_tlm(0.40 - 0.0435, baro_ok=True, baro_alt_m=0.80), None, (0.0, 0.0), np.array([12.5, 12.5]), dt=0.02)
    assert abs(float(st3.pos[2]) - 0.80) < 0.025, f"box flyover pushed z_world upward: {st3.pos[2]}"
    assert abs(float(st3.terrain_z) - 0.40) < 0.03, f"terrain_z did not absorb box height: {st3.terrain_z}"
    assert abs(float(st3.surface_z) - 0.40) < 0.03

    # 4. Real climb: robot lifts smoothly from 0.11 m to 0.81 m with baro + ToF rising together
    est4 = FlightStateEstimator()
    est4.reset(z0=0.112)
    for _ in range(30):
        est4.update(_tlm(0.112 - 0.0435, baro_ok=True, baro_alt_m=0.0), None, (0.0, 0.0), np.zeros(2), dt=0.02)
    for k in range(1, 51):
        z = 0.112 + 0.70 * (k / 50.0)
        st4 = est4.update(_tlm(z - 0.0435, baro_ok=True, baro_alt_m=z - 0.112), None, (0.0, 0.0), np.array([13.0, 13.0]), dt=0.02)
    for _ in range(30):
        st4 = est4.update(_tlm(0.812 - 0.0435, baro_ok=True, baro_alt_m=0.70), None, (0.0, 0.0), np.array([12.5, 12.5]), dt=0.02)
    assert abs(float(st4.pos[2]) - 0.812) < 0.04, f"real climb failed to track z_world: {st4.pos[2]}"
    assert abs(float(st4.terrain_z)) < 0.04, f"real climb falsely shifted terrain_z: {st4.terrain_z}"


def test_twin7_21700_propulsion_and_observer() -> None:
    """Verify Twin-7 PETG v2 21700 XING2 2809 + GF 7040 thrust/current curve and airframe-parametric ESO."""
    from wonderduck_flight.constants import (
        TWIN7_PEAK_CURRENT_PER_MOTOR_A,
        TWIN7_PEAK_THRUST_N,
        TWIN7_ROBOT_MASS_KG,
        TWIN7_THRUST_TAU_S,
    )
    from wonderduck_flight.flight_observer import ParsedEsoWave

    cal = ThrustCalibration.twin7_21700()
    cal.validate()
    assert abs(cal.throttle_to_force(1.0, "L", 23.56) - TWIN7_PEAK_THRUST_N) < 1e-4
    assert abs(cal.estimate_current_a(1.0, 1.0, 23.56) - 2.0 * TWIN7_PEAK_CURRENT_PER_MOTOR_A) < 0.05
    hover_n = 0.5 * TWIN7_ROBOT_MASS_KG * 9.81
    thr_hover = cal.force_to_throttle(hover_n, "L", 21.6)
    assert 0.70 < thr_hover < 0.88, thr_hover
    assert abs(cal.throttle_to_force(thr_hover, "L", 21.6) - hover_n) < 1e-4
    i_hover = cal.estimate_current_a(thr_hover, thr_hover, 21.6)
    assert 22.0 < i_hover < 38.0, i_hover
    assert abs(TWIN7_THRUST_TAU_S - 0.055) < 1e-9

    eso_t7 = REPO_ROOT / "results/flight/t7_21700/eso/eso-wave-t7.json"
    if eso_t7.exists():
        raw = json.loads(eso_t7.read_text(encoding="utf-8"))
        obs = ParsedEsoWave(raw)
        obs.check()
        assert abs(obs.com_x - (-0.0506029569)) < 1e-4
        assert abs(obs.roll_torque_gain - 5.382) < 0.05
        assert abs(obs.diff_per_alpha - (-0.0929)) < 0.002


if __name__ == "__main__":
    suites = [fn for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for index, suite in enumerate(suites, 1):
        suite()
        print(f"[{index}/{len(suites)}] {suite.__name__}: PASS")
