"""Unit and HIL safety tests for WonderDuck 6S RK3566 Web Flight Console."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

import pytest

from wonderduck_flight.pico_i2c import MockPicoTransport, PicoMode, PicoPhase
from wonderduck_flight.web_console import (
    BENCH_MAX_TILT_DEG,
    FlightWebRuntime,
    ReusableThreadingHTTPServer,
    WebConsoleConfig,
    _make_handler,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ASSETS_DIR = REPO_ROOT / "host" / "policies"


def _make_runtime(monkeypatch, sim_clock_fn=None, tmp_path: Path | None = None) -> tuple[FlightWebRuntime, MockPicoTransport]:
    t = [100.0]

    def now_fn() -> float:
        return t[0]

    clock = sim_clock_fn or now_fn
    monkeypatch.setattr(time, "monotonic", clock)
    mock = MockPicoTransport()
    mock.now_fn = clock
    mock.interlock_closed = True
    mock.imu_ok = True
    mock.vbat_mv = 24800
    mock.tof_mm = 70
    mock.flow_q = 120
    mock.accel_mg = (0, 0, 1000)

    cfg = WebConsoleConfig(
        assets_dir=ASSETS_DIR,
        sim=False,  # exercise real safety gate checks (non-sim!) with injected MockPicoTransport
        tethered_max_z_m=0.25,
        max_throttle=0.90,
        auto_trim_file=str(tmp_path / "auto_trim.json") if tmp_path else None,
    )
    rt = FlightWebRuntime(cfg, transport=mock)
    return rt, mock


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_prearm_gates_and_mode_switch(tmp_path: Path, monkeypatch) -> None:
    rt, mock = _make_runtime(monkeypatch, tmp_path=tmp_path)
    try:
        rt.step_once()
        # Starts in BENCH_SAFE, can switch to FLIGHT while disarmed
        code, res = rt.set_mode("FLIGHT")
        assert code == 200 and res["ok"]

        # 1. Low battery blocks FLIGHT arming
        mock.vbat_mv = 18000
        rt.step_once()
        code, res = rt.arm_request("c1")
        assert code == 409 and "电压" in res["error"]

        # 2. Tilted body blocks FLIGHT arming, and nose-up (ax > 0) displays positive pitch_deg for PFD
        mock.vbat_mv = 24500
        mock.accel_mg = (500, 0, 866)  # ~30 deg nose-up tilt in FLU (+X forward)
        for _ in range(25):
            rt.step_once()
        assert rt.get_snapshot()["state"]["pitch_deg"] > 12.0
        code, res = rt.arm_request("c1")
        assert code == 409 and "倾角" in res["error"]

        # 3. Missing ToF blocks FLIGHT arming
        mock.accel_mg = (0, 0, 1000)
        mock.tof_mm = 0
        rt._last_tof_valid_s = -1e9
        rt.step_once()
        code, res = rt.arm_request("c1")
        assert code == 409 and "测距" in res["error"]

        # 4. All nominal -> arm succeeds, and mode switch is locked while armed
        mock.tof_mm = 70
        rt.step_once()
        code, res = rt.arm_request("c1")
        assert code == 200 and res["ok"]

        code, res = rt.set_mode("BENCH_SAFE")
        assert code == 409 and "上锁" in res["error"]

        rt.disarm_request("c1")
        rt.step_once()
        code, _ = rt.set_mode("BENCH_SAFE")
        assert code == 200
    finally:
        rt.stop()


def test_bench_safe_caps_deadman_and_estop(tmp_path: Path, monkeypatch) -> None:
    t_sim = [10.0]
    rt, mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)
    try:
        # Even with vbat=0 (desk USB), BENCH_SAFE arming works
        mock.vbat_mv = 20
        rt.step_once()
        code, _ = rt.arm_request("c1")
        assert code == 200

        # Advance 2.2s in simulated FC clock to enter ACTIVE
        for _ in range(115):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()
        assert mock.phase == PicoPhase.ACTIVE

        code, _ = rt.set_bench_control({"client_id":"c1","thr_l_pct":8.0})
        assert code == 409
        code, _ = rt.set_bench_control({"client_id":"c1","tilt_l_deg":120.0,"tilt_r_deg":-115.0})
        assert code == 200
        for _ in range(25):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()
        assert mock.thr_l_pm == mock.thr_r_pm == 0
        assert mock.tilt_l_ddeg == int(BENCH_MAX_TILT_DEG * 10)
        assert mock.tilt_r_ddeg == -int(BENCH_MAX_TILT_DEG * 10)

        # E-STOP kills immediately & blocks re-arm until reset
        rt.estop()
        t_sim[0] += 0.02
        rt.step_once()
        assert rt.controller.killed is True
        assert mock.phase == PicoPhase.IDLE
        code, _ = rt.arm_request("c1")
        assert code == 409

        # Reset E-STOP keeps disarmed and allows arming again
        rt.reset_estop()
        rt.step_once()
        assert rt.controller.killed is False
        assert rt.arm.requested is False
        code, _ = rt.arm_request("c1")
        assert code == 200
    finally:
        rt.stop()


def test_heartbeat_watchdog_triggers_autoland_and_disarm(tmp_path: Path, monkeypatch) -> None:
    t_sim = [20.0]
    rt, mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)
    try:
        rt.step_once()
        assert rt.set_mode("FLIGHT")[0] == 200
        assert rt.arm_request("c1")[0] == 200
        for _ in range(115):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()
        assert mock.phase == PicoPhase.ACTIVE

        # Simulate airborne phase + browser heartbeat timeout -> triggers AutoLand!
        rt.controller.phase = "air"
        rt.last_heartbeat_s = time.monotonic() - 1.5
        t_sim[0] += 0.02
        rt.step_once()
        assert rt.controller.auto_land or rt.controller.pending_auto_land

        # Once landed back to ground during heartbeat loss, auto-disarms safely!
        rt.controller.phase = "ground"
        t_sim[0] += 0.02
        rt.step_once()
        assert rt.arm.requested is False
    finally:
        rt.stop()


def test_prearm_up_button_does_not_launch_on_arm(tmp_path: Path, monkeypatch) -> None:
    t_sim = [30.0]
    rt, mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)
    try:
        rt.step_once()
        assert rt.set_mode("FLIGHT")[0] == 200
        # Hold up BEFORE arming
        assert rt.set_flight_control({"client_id": "c1", "up": 1.0})[0] == 409
        assert rt.arm_request("c1")[0] == 200
        # Keep holding up throughout arming
        for _ in range(120):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.set_flight_control({"client_id": "c1", "up": 1.0})
            rt.step_once()
        # ArmTakeoffInterlock must hold ground phase & zero throttle until up is released!
        assert mock.phase == PicoPhase.ACTIVE
        assert rt.controller.phase == "ground"
        assert mock.thr_l_pm == 0 and mock.thr_r_pm == 0
    finally:
        rt.stop()


def test_http_and_sse_endpoints(tmp_path: Path) -> None:
    cfg = WebConsoleConfig(
        assets_dir=ASSETS_DIR,
        sim=True,
        host="127.0.0.1",
        port=0,
        auto_trim_file=str(tmp_path / "auto_trim.json"),
    )
    rt = FlightWebRuntime(cfg)
    rt.start()
    server = ReusableThreadingHTTPServer(("127.0.0.1", 0), _make_handler(rt))
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    srv_thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Wait for 50 Hz loop to collect >= 8 samples
        time.sleep(0.25)

        # Static assets
        with urllib.request.urlopen(base + "/", timeout=3.0) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200 and "WonderDuck 6S" in html
        with urllib.request.urlopen(base + "/styles.css", timeout=3.0) as resp:
            css = resp.read().decode("utf-8")
            assert resp.status == 200 and "#F79A2A" in css
        with urllib.request.urlopen(base + "/app.js", timeout=3.0) as resp:
            assert resp.status == 200

        # JSON state
        code, snap = _http_json(base + "/api/state")
        assert code == 200
        assert snap["mode"] == "BENCH_SAFE"
        assert snap["fc"] is not None
        assert snap["fc"]["imu_ok"] is True

        # SSE stream delivers a valid JSON event frame
        with urllib.request.urlopen(base + "/api/stream", timeout=3.0) as resp:
            line = resp.readline().decode("utf-8").strip()
            assert line.startswith("data: ")
            frame = json.loads(line[6:])
            assert frame["mode"] == "BENCH_SAFE"

        # IMU flat check passes on flat MockPicoTransport
        code, res = _http_json(base + "/api/check/imu", method="POST", payload={"step": "flat"})
        assert code == 200 and res["ok"] and res["result"]["ok"] is True

        # Config update
        code, res = _http_json(base + "/api/config", method="POST", payload={"tethered_max_z_m": 0.35})
        assert code == 200 and abs(res["tethered_max_z_m"] - 0.35) < 1e-6

        # Simulated robotd toggle
        code, res = _http_json(base + "/api/system/robotd", method="POST", payload={"action": "start"})
        assert code == 200 and res["robotd"] == "active"
        code, res = _http_json(base + "/api/system/robotd", method="POST", payload={"action": "stop"})
        assert code == 200 and res["robotd"] == "inactive"

        pilot = {"client_id": "pilot"}
        observer = {"client_id": "observer"}
        assert _http_json(base + "/api/arm", "POST", pilot)[0] == 200
        assert _http_json(base + "/api/disarm", "POST", observer)[0] == 409
        assert not _http_json(base + "/api/heartbeat", "POST", pilot)[1]["ok"]
        sent = _http_json(base + "/api/state")[1]["fc"]["rx_time_s"]
        assert _http_json(base + "/api/heartbeat", "POST", {**pilot, "rx_time_s": sent})[1]["ok"]
        assert _http_json(base + "/api/estop", "POST", observer)[1]["fc_confirmed"]
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2.0)
        rt.stop()


def test_indoor_safe_mode_tilt_cutoff_kills_edf(tmp_path: Path, monkeypatch) -> None:
    """In Indoor Safety Mode (default ON), tilting >55 deg for 120 ms cuts EDFs and locks killed."""
    t_sim = [40.0]
    rt, mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)
    try:
        rt.step_once()
        assert rt.indoor_safe_mode is True
        assert rt.toss_to_hover is False
        assert rt.set_mode("FLIGHT")[0] == 200
        assert rt.arm_request("c1")[0] == 200
        for _ in range(115):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()
        assert mock.phase == PicoPhase.ACTIVE

        # Enter airborne hover state and force estimator quat to 62 deg roll (>55 deg limit)
        rt.controller.phase = "air"
        half = math.radians(62.0) * 0.5
        rt.estimator.quat[:] = [math.cos(half), math.sin(half), 0.0, 0.0]
        mock.accel_mg = (0, int(1000 * math.sin(math.radians(62.0))), int(1000 * math.cos(math.radians(62.0))))
        for _ in range(6):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()
        assert rt.controller.killed is True
        assert rt.controller.kill_reason == "indoor_tilt_cutoff"
        assert rt.arm.requested is False
        assert mock.thr_l_pm == 0 and mock.thr_r_pm == 0
        assert rt.controller.air_recover is False
    finally:
        rt.stop()


def test_outdoor_toss_requires_sustained_height_and_braking_margin(tmp_path: Path, monkeypatch) -> None:
    clock = [50.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    rt, mock = _make_runtime(monkeypatch, sim_clock_fn=time.monotonic, tmp_path=tmp_path)

    def tick(n=1):
        for _ in range(n):
            clock[0] += 0.02
            rt.heartbeat("pilot", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()

    try:
        rt.step_once()
        assert rt.set_mode("FLIGHT")[0] == 200
        assert rt.update_config({"toss_to_hover": True})[0] == 409
        mock.vbat_mv = 22200
        mock.tof_mm = 1200
        tick(30)
        settings = {"max_throttle": 0.95, "indoor_safe_mode": False, "toss_to_hover": True}
        assert rt.update_config(settings)[0] == 409
        assert rt.indoor_safe_mode and not rt.toss_to_hover

        mock.vbat_mv = 24800
        mock.tof_mm = 4200
        tick()
        assert rt.update_config(settings)[0] == 409
        tick(70)
        assert rt.update_config(settings)[0] == 200
        assert rt.arm_request("pilot")[0] == 200
        tick(120)
        assert mock.phase == PicoPhase.ACTIVE
        assert mock.thr_l_pm == mock.thr_r_pm == 0
        assert rt.trigger_takeoff("pilot", 1, rt.pico.last_telemetry.rx_time_s)[0] == 409
        assert rt.set_flight_control({"client_id": "pilot", "up": 1.0})[0] == 409
        assert 1.2 < rt.get_snapshot()["safety"]["toss_required_clearance_m"] < 4.1

        mock.accel_mg = (0, 0, 0)
        for i in range(1, 13):
            mock.tof_mm = round(4200 - 4905 * (0.02*i)**2)
            tick()
            if i < 12:
                assert mock.thr_l_pm == mock.thr_r_pm == 0
        assert rt.controller.phase == "air"
        assert rt.get_snapshot()["state"]["ctrl_submode"] == "toss_brake"
        thrust = rt.cal.throttle_to_force(mock.thr_l_pm / 1000, "L", 24.8)
        thrust += rt.cal.throttle_to_force(mock.thr_r_pm / 1000, "R", 24.8)
        assert thrust > rt.controller.weight
        assert not rt.toss_to_hover
    finally:
        rt.stop()


def test_estop_reports_503_unconfirmed_when_i2c_fails(tmp_path: Path, monkeypatch) -> None:
    """Audit #4: Web E-STOP MUST NOT report 200 OK when I2C communication to F405 fails."""
    t_sim = [60.0]
    rt, mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)
    try:
        rt.step_once()
        assert rt.set_mode("FLIGHT")[0] == 200
        assert rt.arm_request("c1")[0] == 200
        for _ in range(115):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()
        assert mock.phase == PicoPhase.ACTIVE

        # Inject hard I2C bus failure during E-STOP
        orig_write = mock.write

        def _failing_write(_addr: int, _data: bytes) -> None:
            raise OSError("I2C bus detached")

        mock.write = _failing_write  # type: ignore[method-assign]
        code, res = rt.estop()
        assert code == 503
        assert res["ok"] is False
        assert res["host_killed"] is True
        assert res["fc_confirmed"] is False
        assert rt.controller.killed is True
        assert rt.arm.requested is False
        snap = rt.get_snapshot()
        assert snap["estop_unconfirmed"] is True
        assert "I2C" in snap["estop_error"] or "急停" in snap["estop_error"]

        # Restore I2C and retry E-STOP -> F405 confirms IDLE/LOCKED
        mock.write = orig_write  # type: ignore[method-assign]
        code2, res2 = rt.estop()
        assert code2 == 200
        assert res2["ok"] is True
        assert res2["fc_confirmed"] is True
        assert mock.phase in (PicoPhase.IDLE, PicoPhase.LOCKED)
        assert rt.get_snapshot()["estop_unconfirmed"] is False
    finally:
        rt.stop()


def test_leg_servo_serial_fault_triggers_autoland_without_midair_cut(tmp_path: Path, monkeypatch) -> None:
    """Audit #8: Leg servo serial error mid-flight triggers smooth AutoLand instead of cutting EDFs."""
    t_sim = [70.0]
    rt, mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)

    class _BrokenServoBus:
        def read_feedback(self):
            raise OSError("ttyS3 disconnected mid-flight")

        def write_targets_14(self, _targets):
            raise OSError("ttyS3 disconnected mid-flight")

        def close(self):
            pass

    try:
        rt.step_once()
        assert rt.set_mode("FLIGHT")[0] == 200
        assert rt.arm_request("c1")[0] == 200
        for _ in range(115):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()
        assert mock.phase == PicoPhase.ACTIVE

        # Simulate airborne hover at 0.45 m and inject leg serial disconnection
        rt.controller.phase = "air"
        rt.controller.z = 0.45
        rt.estimator.pos[2] = 0.45
        rt.estimator.grounded_est = False
        mock.tof_mm = 450
        rt.servos = _BrokenServoBus()  # type: ignore[assignment]
        for _ in range(8):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()

        # Must stay alive (NOT killed / NOT mid-air motor cut) and enter smooth AutoLand!
        assert rt.controller.killed is False
        assert rt.controller.auto_land is True
        assert mock.phase == PicoPhase.ACTIVE
        assert mock.thr_l_pm > 0 and mock.thr_r_pm > 0
    finally:
        rt.servos = None
        rt.stop()


def test_reaudit_estop_stale_frame_and_auto_tilt_unconfirmed(tmp_path: Path, monkeypatch) -> None:
    """Re-Audit #5: Auto tilt cutoff checks FC stop ACK; stale pre-ESTOP IDLE never clears alert; set_mode blocked while killed."""
    t_sim = [80.0]
    rt, mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)
    try:
        rt.step_once()
        assert rt.set_mode("FLIGHT")[0] == 200
        assert rt.arm_request("c1")[0] == 200
        for _ in range(115):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()
        assert mock.phase == PicoPhase.ACTIVE

        # Enter air and inject BOTH >60 deg tilt AND hard I2C failure before cutoff fires
        rt.controller.phase = "air"
        half = math.radians(62.0) * 0.5
        rt.estimator.quat[:] = [math.cos(half), math.sin(half), 0.0, 0.0]
        mock.accel_mg = (0, int(1000 * math.sin(math.radians(62.0))), int(1000 * math.cos(math.radians(62.0))))
        for _ in range(5):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()
        assert rt.controller.killed is False  # 5 ticks < 6-tick debounce

        orig_write = mock.write

        def _failing_write(_addr: int, _data: bytes) -> None:
            raise OSError("I2C detached right on tilt cutoff")

        mock.write = _failing_write  # type: ignore[method-assign]
        t_sim[0] += 0.02
        rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
        rt.step_once()  # 6th tick triggers indoor_tilt_cutoff -> tries _confirm_fc_stop_locked -> fails!
        assert rt.controller.killed is True
        assert rt.get_snapshot()["estop_unconfirmed"] is True

        # set_mode MUST be rejected while killed (cannot silently clear E-STOP!)
        code_m, _ = rt.set_mode("BENCH_SAFE")
        assert code_m == 409
        assert rt.controller.killed is True

        # Inject a STALE IDLE telemetry frame stamped BEFORE _estop_issued_at_s -> MUST NOT clear estop_unconfirmed!
        from dataclasses import replace
        stale_idle = replace(
            rt.pico.last_telemetry,
            phase=PicoPhase.IDLE,
            rx_time_s=rt._estop_issued_at_s - 0.05,
        )
        rt.pico.last_telemetry = stale_idle
        rt._refresh_snapshot_locked(stale_idle, None, time.monotonic())
        assert rt.get_snapshot()["estop_unconfirmed"] is True

        # Restore I2C -> next step sends IDLE and reads fresh post-ESTOP IDLE -> clears estop_unconfirmed!
        mock.write = orig_write  # type: ignore[method-assign]
        rt.step_once()  # sends IDLE on step_once
        rt.step_once()  # reads back fresh IDLE with rx_time_s >= _estop_issued_at_s
        assert rt.get_snapshot()["estop_unconfirmed"] is False
    finally:
        rt.stop()


def test_reaudit_duplicate_arm_countdown_gate_and_autotrim_lock(tmp_path: Path, monkeypatch) -> None:
    """Re-Audit #4/#5/#8: Duplicate arm blocked in flight; countdown ToF loss aborts; auto-trim reset blocked while armed."""
    t_sim = [90.0]
    rt, mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)
    try:
        rt.step_once()
        assert rt.set_mode("FLIGHT")[0] == 200

        # 22.2 V (< 22.4 V MIN_FLIGHT_VBAT_V) rejected; 22.6 V accepted
        mock.vbat_mv = 22200
        rt.step_once()
        assert rt.arm_request("c1")[0] == 409
        mock.vbat_mv = 22600
        rt.step_once()

        # Max throttle quantization: 0.94 -> 0.90
        code_c, res_c = rt.update_config({"max_throttle": 0.94})
        assert code_c == 200 and abs(res_c["max_throttle"] - 0.90) < 1e-6
        assert abs(rt.max_throttle - 0.90) < 1e-6

        # 22.6 V passes the voltage check, but a 70% cap on the 2.15 kg T7 v3 (TWR < 1.05) cannot sustain the required reserve.
        assert rt.update_config({"max_throttle": 0.70})[0] == 200
        code, result = rt.arm_request("c1")
        assert code == 409 and "推重比" in result["error"]
        assert rt.update_config({"max_throttle": 0.95})[0] == 200

        # Arm -> enters ARMING; duplicate arm returns 409; auto-trim reset returns 409
        assert rt.arm_request("c1")[0] == 200
        t_sim[0] += 0.02
        rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
        rt.step_once()
        assert rt.arm_request("c1")[0] == 409
        assert rt.auto_trim_action("reset")[0] == 409

        # Drop ToF mid-countdown -> continuous pre-arm gate immediately aborts arming!
        mock.tof_mm = 0
        rt._last_tof_valid_s = -1e9
        t_sim[0] += 0.02
        rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
        rt.step_once()
        assert rt.arm.requested is False

        # Restore ToF, arm to ACTIVE, then drop VBAT below 22.4 V before takeoff -> trigger_takeoff rejected & disarms!
        mock.tof_mm = 70
        rt.step_once()
        assert rt.arm_request("c1")[0] == 200
        for _ in range(115):
            t_sim[0] += 0.02
            rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()
        assert mock.phase == PicoPhase.ACTIVE
        mock.vbat_mv = 20800
        t_sim[0] += 0.02
        rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
        rt.step_once()
        assert rt.trigger_takeoff("c1", 1, rt.pico.last_telemetry.rx_time_s)[0] == 409
        assert rt.arm.requested is False

        # On ground & disarmed -> auto-trim reset succeeds
        assert rt.auto_trim_action("reset")[0] == 200
    finally:
        rt.stop()


def test_reaudit_single_owner_lease_spectator_cannot_keep_heartbeat_alive(tmp_path: Path, monkeypatch) -> None:
    """Re-Audit #6: Spectator browser tab CANNOT renew pilot heartbeat or hijack flight controls while armed."""
    t_sim = [100.0]
    rt, mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)
    try:
        rt.step_once()
        assert rt.set_mode("FLIGHT")[0] == 200
        assert rt.arm_request("pilot1")[0] == 200
        for _ in range(115):
            t_sim[0] += 0.02
            hb = rt.heartbeat("pilot1", rt.get_snapshot()["fc"]["rx_time_s"])
            assert hb["owner"] is True
            rt.step_once()
        assert mock.phase == PicoPhase.ACTIVE

        # Enter airborne hover
        rt.controller.phase = "air"
        rt.controller.z = 0.35
        rt.estimator.pos[2] = 0.35
        rt.estimator.grounded_est = False

        # Spectator tab tries to heartbeat & climb -> rejected and MUST NOT refresh last_heartbeat_s!
        prev_hb = rt.last_heartbeat_s
        hb_spec = rt.heartbeat("spectator2", rt.get_snapshot()["fc"]["rx_time_s"])
        assert hb_spec["owner"] is False
        assert rt.last_heartbeat_s == prev_hb
        assert rt.set_flight_control({"client_id": "spectator2", "up": 1.0})[0] == 409
        assert rt.trigger_takeoff("spectator2", 1, rt.pico.last_telemetry.rx_time_s)[0] == 409

        # Pilot drops off (>0.70s) while spectator keeps heartbeating -> watchdog MUST still trigger AutoLand!
        rt.last_heartbeat_s = time.monotonic() - 1.0
        rt.heartbeat("spectator2", rt.get_snapshot()["fc"]["rx_time_s"])
        t_sim[0] += 0.02
        rt.step_once()
        assert rt.controller.auto_land is True
        assert rt.controller.fault_forced_land is True
    finally:
        rt.stop()


def test_reaudit_web_servo_write_only_and_silent_bus_fault_uncancellable(tmp_path: Path, monkeypatch) -> None:
    """Re-Audit #7: Write-only servo OSError AND silent bus (ok_mask all False) both trigger uncancellable AutoLand."""
    import numpy as np
    from wonderduck_flight.constants import HOME_POSE_15
    from wonderduck_flight.hw_wonderduck import ServoFeedback15

    for fault_kind in ("write_only", "silent_ok_mask"):
        t_sim = [110.0]
        rt, mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)

        class _PartialFaultBus:
            def read_feedback(self):
                ok_arr = np.ones(15, dtype=bool) if fault_kind == "write_only" else np.zeros(15, dtype=bool)
                return ServoFeedback15(
                    positions_15=HOME_POSE_15.copy(),
                    velocities_15=np.zeros(15, dtype=np.float64),
                    volts_15=np.full(15, 7.4, dtype=np.float64),
                    temps_c_15=np.full(15, 32.0, dtype=np.float64),
                    ok_mask=ok_arr,
                )

            def write_targets_14(self, _targets):
                if fault_kind == "write_only":
                    raise OSError("ttyS3 TX broken while RX still returns")

            def close(self):
                pass

        try:
            rt.step_once()
            assert rt.set_mode("FLIGHT")[0] == 200
            assert rt.arm_request("c1")[0] == 200
            for _ in range(115):
                t_sim[0] += 0.02
                rt.heartbeat("c1", rt.get_snapshot()["fc"]["rx_time_s"])
                rt.step_once()
            assert mock.phase == PicoPhase.ACTIVE

            rt.controller.phase = "air"
            rt.controller.z = 0.45
            rt.estimator.pos[2] = 0.45
            rt.estimator.grounded_est = False
            mock.tof_mm = 450
            rt.servos = _PartialFaultBus()  # type: ignore[assignment]
            rt._leg_mode = "policy"
            # Even while pilot holds up=1.0 continuously, fault AutoLand MUST engage and CANNOT be cancelled!
            for _ in range(10):
                t_sim[0] += 0.02
                rt.set_flight_control({"client_id": "c1", "up": 1.0})
                rt.step_once()

            assert rt.controller.killed is False
            assert rt.controller.auto_land is True
            assert rt.controller.fault_forced_land is True
            assert mock.thr_l_pm > 0 and mock.thr_r_pm > 0
        finally:
            rt.servos = None
            rt.stop()


@pytest.fixture
def console(tmp_path, monkeypatch):
    clock = [120.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    rt, mock = _make_runtime(monkeypatch, time.monotonic, tmp_path)

    def ticks(count=1, pilot=True):
        for _ in range(count):
            clock[0] += 0.02
            if pilot:
                rt.heartbeat("pilot", rt.get_snapshot()["fc"]["rx_time_s"])
            rt.step_once()

    rt.step_once()
    yield rt, mock, ticks
    rt.stop()


def _arm_flight(rt, mock, ticks):
    assert rt.set_mode("FLIGHT")[0] == 200
    ticks(2)
    assert rt.arm_request("pilot")[0] == 200
    ticks(115)
    assert mock.phase == PicoPhase.ACTIVE


def _hover(rt, mock, ticks):
    _arm_flight(rt, mock, ticks)
    assert rt.trigger_takeoff("pilot", 1, rt.pico.last_telemetry.rx_time_s)[0] == 200
    ticks(3)
    mock.tof_mm = 207
    ticks(45)
    assert rt.controller.phase == "air" and mock.thr_l_pm > 0


def test_repeated_takeoff_or_disarm_in_air_keeps_flight_active(console):
    rt, mock, ticks = console
    _hover(rt, mock, ticks)
    mock.vbat_mv = 21200
    ticks()
    assert rt.trigger_takeoff("pilot", 1, rt.pico.last_telemetry.rx_time_s)[0] == 409
    assert rt.disarm_request("pilot")[0] == 409
    assert rt.reset_estop()[0] == 409
    ticks()
    assert rt.arm.requested and mock.phase == PicoPhase.ACTIVE
    assert mock.thr_l_pm > 0 and mock.thr_r_pm > 0


def test_only_pilot_can_adjust_ceiling_land_and_disarm(console):
    rt, mock, ticks = console
    _arm_flight(rt, mock, ticks)
    assert rt.disarm_request("observer")[0] == 409
    assert rt.disarm_request(None)[0] == 409
    assert rt.update_config({"client_id": "observer", "tethered_max_z_m": 1.5})[0] == 409
    assert rt.tethered_max_z_m == 0.25
    assert rt.update_config({"client_id": "pilot", "tethered_max_z_m": 0.30})[0] == 200
    rt.controller.phase = "air"
    assert rt.trigger_autoland("observer")[0] == 409
    assert not rt._pending_autoland
    assert rt.trigger_autoland("pilot")[0] == 200
    assert rt._pending_autoland
    assert rt.estop()[0] == 200
    assert mock.phase == PicoPhase.IDLE


def test_stale_telemetry_and_hold_do_not_renew_the_pilot_lease(console):
    rt, mock, ticks = console
    _hover(rt, mock, ticks)
    stale_frame = rt.get_snapshot()["fc"]["rx_time_s"]
    assert not rt.heartbeat("pilot", None)["ok"]
    for _ in range(9):
        rt.set_flight_control({"client_id": "pilot", "up": 1.0})
        rt.heartbeat("pilot", stale_frame)
        ticks(5, pilot=False)
    assert rt.last_heartbeat_s == stale_frame
    assert rt._heartbeat_tripped and rt.controller.fault_forced_land
    ticks(2)
    assert rt._heartbeat_tripped and rt.controller.fault_forced_land


def test_disarm_ack_requires_fresh_stopped_telemetry(console, monkeypatch):
    rt, mock, ticks = console
    _arm_flight(rt, mock, ticks)

    def offline(*_):
        raise OSError("I2C detached")

    with monkeypatch.context() as patch:
        patch.setattr(mock, "write", offline)
        code, result = rt.disarm_request("pilot")
        assert code == 503 and not result["fc_confirmed"]
        assert rt.get_snapshot()["estop_unconfirmed"] and not rt.controller.killed
        assert rt.arm_request("pilot")[0] == 409
        assert rt.reset_estop()[0] == 409
    ticks(2)
    assert mock.phase == PicoPhase.IDLE
    assert not rt.get_snapshot()["estop_unconfirmed"]
    assert rt.arm_request("pilot")[0] == 200
    ticks(110)
    code, result = rt.disarm_request("pilot")
    assert code == 200 and result["fc_confirmed"] and result["phase"] == "IDLE"
    assert not rt.get_snapshot()["killed"]


def test_tilt_off_center_and_missing_leg_prevent_launch(console):
    rt, mock, ticks = console
    _arm_flight(rt, mock, ticks)
    mock.tilt_l_ddeg = 300
    ticks()
    code, result = rt.trigger_takeoff("pilot", 1, rt.pico.last_telemetry.rx_time_s)
    assert code == 409 and "回中" in result["error"]
    ticks(2)
    assert not rt.arm.requested and mock.thr_l_pm == 0

    import numpy as np
    from wonderduck_flight.constants import HOME_POSE_15
    from wonderduck_flight.hw_wonderduck import ServoFeedback15

    class MissingLeg:
        def read_feedback(self):
            ok = np.ones(15, dtype=bool)
            ok[:5] = False
            return ServoFeedback15(HOME_POSE_15.copy(), np.zeros(15), np.full(15, 7.4), np.full(15, 30), ok)

        def write_targets_14(self, _):
            pass

        def close(self):
            pass

    rt.servos = MissingLeg()
    ticks(6)
    code, result = rt.arm_request("pilot")
    assert code == 409 and "双腿" in result["error"]
    assert mock.thr_l_pm == mock.thr_r_pm == 0


def test_low_battery_lock_requires_explicit_ground_swap(console):
    rt, mock, ticks = console
    _hover(rt, mock, ticks)
    mock.vbat_mv = 19200
    ticks(12)
    assert rt.controller.vbat_forced_land
    mock.tof_mm = 68
    ticks(55)
    assert rt.controller.vbat_landed_lock and not rt.arm.requested
    assert rt.confirm_battery_swap()[0] == 409
    mock.vbat_mv = 24800
    ticks(8)
    assert rt.arm_request("pilot")[0] == 409
    assert rt.set_mode("BENCH_SAFE")[0] == 200
    ticks(2)
    assert rt.arm_request("pilot")[0] == 409
    code, result = rt.confirm_battery_swap()
    assert code == 200 and result["ok"]
    assert not rt.arm.requested
    assert rt.arm_request("pilot")[0] == 200


def test_lost_range_hands_control_to_f405_without_idle_or_resume(console):
    rt, mock, ticks = console
    _hover(rt, mock, ticks)
    mock.tof_mm = 0
    ticks(40)
    assert rt.controller.fc_handoff
    assert mock.phase == PicoPhase.FAILSAFE
    assert mock.thr_l_pm > 0 and mock.thr_r_pm > 0
    last_rx = mock.last_rx
    mock.tof_mm = 207
    ticks(4)
    assert mock.last_rx == last_rx and rt.controller.fc_handoff
    assert rt.estop()[0] == 200
    assert mock.phase == PicoPhase.IDLE


def test_stalled_bench_sweep_cannot_pass(console):
    rt, mock, ticks = console
    assert rt.arm_request("pilot")[0] == 200
    ticks(115)
    assert rt.set_bench_control({"client_id": "pilot", "start_sweep": True})[0] == 200
    for _ in range(45):
        mock.tilt_l_ddeg = 0
        ticks()
    assert not rt.arm.requested and mock.phase == PicoPhase.IDLE
    assert not rt.get_snapshot()["bench"]["sweep_active"]
    assert any("自检中止" in evt["msg"] for evt in rt.get_snapshot()["events"])


def test_toss_voltage_change_during_arming_aborts_before_release(console):
    rt, mock, ticks = console
    assert rt.set_mode("FLIGHT")[0] == 200
    mock.tof_mm = 2000  # > 1.55 m required at 24.8 V, < 2.28 m required after sagging to 22.2 V
    mock.vbat_mv = 24800
    ticks(80)
    assert rt.update_config({"indoor_safe_mode": False, "toss_to_hover": True})[0] == 200
    assert rt.arm_request("pilot")[0] == 200
    ticks(35)
    mock.vbat_mv = 22200
    ticks()
    assert not rt.arm.requested
    assert mock.phase == PicoPhase.IDLE


def test_overrides_cannot_bypass_first_thrust_gate(console):
    rt, mock, ticks = console
    assert rt.update_config({"allow_no_tof": True, "allow_no_vbat": True})[0] == 200
    mock.vbat_mv = 0
    mock.tof_mm = 0
    _arm_flight(rt, mock, ticks)
    assert rt.trigger_takeoff("pilot", 1, rt.pico.last_telemetry.rx_time_s)[0] == 409
    ticks(2)
    assert mock.phase == PicoPhase.IDLE and mock.thr_l_pm == mock.thr_r_pm == 0


def test_successful_bench_sweep_finishes_centered(console):
    rt, mock, ticks = console
    assert rt.arm_request("pilot")[0] == 200
    ticks(115)
    assert rt.set_bench_control({"client_id": "pilot", "start_sweep": True})[0] == 200
    ticks(150)
    assert not rt.get_snapshot()["bench"]["sweep_active"]
    assert mock.tilt_l_ddeg == mock.tilt_r_ddeg == 0
    assert mock.phase == PicoPhase.ACTIVE
    assert any("自检通过" in evt["msg"] for evt in rt.get_snapshot()["events"])

def test_control_order_and_late_launch(console):
    rt, mock, ticks = console
    _arm_flight(rt, mock, ticks)
    stamp = rt.pico.last_telemetry.rx_time_s
    release = dict(client_id="pilot", seq=2, rx_time_s=stamp, up=0)
    assert rt.set_flight_control(release)[0] == 200
    assert rt.set_flight_control(dict(release, seq=1, up=1))[0] == 409
    assert rt.trigger_takeoff("pilot", 1, stamp)[0] == 409
    ticks(25, pilot=False)
    assert rt.trigger_takeoff("pilot", 3, stamp)[0] == 409
    assert rt.set_flight_control(dict(release, seq=4, up=1, rx_time_s=rt.pico.last_telemetry.rx_time_s))[0] == 409
    ticks(1)
    assert mock.thr_l_pm == mock.thr_r_pm == 0


def test_failed_read_cancels_queued_takeoff(console, monkeypatch):
    rt, mock, ticks = console
    _arm_flight(rt, mock, ticks)
    assert rt.trigger_takeoff("pilot", 1, rt.pico.last_telemetry.rx_time_s)[0] == 200

    def failed(*args):
        raise OSError("telemetry unavailable")

    with monkeypatch.context() as scoped:
        scoped.setattr(mock, "read", failed)
        ticks()
    ticks(10)
    assert not rt.arm.requested and rt.controller.phase == "ground"
    assert mock.thr_l_pm == mock.thr_r_pm == 0


def test_stop_and_restart_leave_f405_in_control(console):
    rt, mock, ticks = console
    _hover(rt, mock, ticks)
    rt.stop()
    assert mock.phase == PicoPhase.ACTIVE and mock.thr_l_pm > 0
    last_rx = mock.last_rx
    mock.now_fn = lambda: last_rx + 2.0
    new = FlightWebRuntime(rt.cfg, transport=mock)
    new.step_once()
    assert mock.phase == PicoPhase.FAILSAFE and new.pico.inherited_flight
    assert new.disarm_request("pilot")[0] == 409
    assert new.set_mode("BENCH_SAFE")[0] == 409
    assert new.arm_request("pilot")[0] == 409
    assert mock.last_rx == last_rx
    assert new.estop()[0] == 200
    assert mock.thr_l_pm == mock.thr_r_pm == 0
    new.stop()


def test_bench_firmware_cannot_arm_flight(console, monkeypatch):
    from dataclasses import replace

    rt, mock, ticks = console
    frame = replace(rt.pico.last_telemetry, bench_only=True)
    monkeypatch.setattr(rt.pico, "last_telemetry", frame)
    assert rt.set_mode("FLIGHT")[0] == 409
    assert not rt._evaluate_prearm_locked(frame, time.monotonic())["can_arm_flight"]


def test_launch_requires_stable_home_height(console):
    rt, mock, ticks = console
    _arm_flight(rt, mock, ticks)
    mock.tof_mm = 170
    ticks(10)
    assert rt.trigger_takeoff("pilot", 1, rt.pico.last_telemetry.rx_time_s)[0] == 409
    assert not rt.arm.requested and mock.thr_l_pm == mock.thr_r_pm == 0


@pytest.mark.parametrize("nose_up_deg", [7.2, 15.0, -12.0])
def test_hover_only_takes_off_from_an_uneven_surface(console, nose_up_deg):
    """The robot rarely sits level: it has to level itself after liftoff instead of refusing to launch."""
    import numpy as np

    rt, mock, ticks = console
    rt.cfg.hover_only = rt.controller.hover_only = True
    _arm_flight(rt, mock, ticks)
    half = math.radians(-nose_up_deg) / 2.0
    rt.estimator.quat = np.array([math.cos(half), 0.0, math.sin(half), 0.0])
    assert rt._evaluate_prearm_locked(rt.pico.last_telemetry, time.monotonic())["launch_reasons"] == []
    rt._idle_spin_active = True
    status, body = rt.trigger_takeoff("pilot", 1, rt.pico.last_telemetry.rx_time_s)
    assert status == 200, body


def test_bench_servo_neutral_calibration_and_reset(console, tmp_path):
    rt, mock, ticks = console
    neutral_path = tmp_path / "servo_neutral.json"
    rt.cfg.servo_neutral_file = str(neutral_path)

    # 1. Relaxed (IDLE, disarmed) per-side single-hand calibration even when servos are way off center (+150.8 / -82.0)
    ticks(2)
    mock.tilt_l_ddeg = 1508
    mock.tilt_r_ddeg = -820
    rt.pico.read_telemetry()
    code, res = rt.servo_neutral_action({"client_id": "pilot", "action": "set", "side": "L"})
    assert code == 200 and res["relaxed"] is True and res["present_l"] == 2048 and res["present_r"] is None
    assert mock.tilt_l_ddeg == 0 and mock.tilt_r_ddeg == -820
    code, res = rt.servo_neutral_action({"client_id": "pilot", "action": "set", "side": "R"})
    assert code == 200 and res["relaxed"] is True and res["present_r"] == 2048 and res["present_l"] is None
    assert mock.tilt_l_ddeg == 0 and mock.tilt_r_ddeg == 0

    # 2. Arm BENCH_SAFE and drag servos to asymmetric vertical positions (-14.9, +14.4)
    assert rt.arm_request("pilot")[0] == 200
    ticks(115)
    assert rt.set_bench_control({"client_id": "pilot", "tilt_l_deg": -14.9, "tilt_r_deg": 14.4})[0] == 200
    ticks(25)
    assert mock.tilt_l_ddeg == -149 and mock.tilt_r_ddeg == 144

    # Hardware midpoint calibration (HXZERO -> Reg40=128 -> 2048): encoders zeroed, full +/-15 deg range restored!
    code, res = rt.servo_neutral_action({"client_id": "pilot", "action": "set", "side": "both"})
    assert code == 200 and res["mode"] == "hardware" and res["present_l"] == 2048 and res["present_r"] == 2048
    assert not neutral_path.exists()
    ticks(2)
    assert mock.tilt_l_ddeg == 0 and mock.tilt_r_ddeg == 0
    snap = rt.get_snapshot()
    assert snap["bench"]["tilt_l_deg"] == 0.0 and snap["bench"]["tilt_r_deg"] == 0.0
    assert abs(snap["fc"]["tilt_l_deg"]) <= 0.1 and abs(snap["fc"]["tilt_r_deg"]) <= 0.1

    # Can now move full -70 deg on left and +70 deg on right freely (matches hardware-safe +/-70 deg limit)!
    assert rt.set_bench_control({"client_id": "pilot", "tilt_l_deg": -70.0, "tilt_r_deg": 70.0})[0] == 200
    ticks(30)
    assert mock.tilt_l_ddeg == -700 and mock.tilt_r_ddeg == 700

    # Sweep passes cleanly
    assert rt.set_bench_control({"client_id": "pilot", "start_sweep": True})[0] == 200
    ticks(160)
    assert not rt.get_snapshot()["bench"]["sweep_active"]
    assert mock.phase == PicoPhase.ACTIVE and mock.tilt_l_ddeg == 0 and mock.tilt_r_ddeg == 0

    # Hardware reset (HXUNZERO -> Reg31=0) requires disarmed IDLE state
    assert rt.servo_neutral_action({"client_id": "pilot", "action": "reset", "side": "both"})[0] == 409
    assert rt.disarm_request("pilot")[0] == 200
    ticks(2)
    code, res = rt.servo_neutral_action({"client_id": "pilot", "action": "reset", "side": "both"})
    assert code == 200 and res["mode"] == "hardware"


def test_bench_props_off_motor_direction_bump_safety(console):
    rt, mock, ticks = console
    ticks(2)
    # Must explicitly confirm props_removed=True
    assert rt.motor_test_action({"action": "bump", "side": "L", "pct": 8, "duration_ms": 1000})[0] == 400
    # Hard 15% cap enforced
    assert rt.motor_test_action({"action": "bump", "side": "L", "pct": 25, "duration_ms": 1000, "props_removed": True})[0] == 400
    # Valid disarmed props-off bump L and R
    code, res = rt.motor_test_action({"action": "bump", "side": "L", "pct": 8, "duration_ms": 1000, "props_removed": True})
    assert code == 200 and mock.last_motor_bump == ("L", 8, 1000)
    code, res = rt.motor_test_action({"action": "bump", "side": "R", "pct": 12, "duration_ms": 1000, "props_removed": True})
    assert code == 200 and mock.last_motor_bump == ("R", 12, 1000)
    # Immediate stop clears bump
    assert rt.motor_test_action({"action": "stop"})[0] == 200 and mock.last_motor_bump is None
    # Also allowed in BENCH_SAFE ACTIVE for pilot (servos hold upright!) and blocked for non-owner or FLIGHT
    assert rt.arm_request("pilot")[0] == 200
    ticks(115)
    assert rt.motor_test_action({"client_id": "other", "action": "bump", "side": "L", "pct": 8, "duration_ms": 1000, "props_removed": True})[0] == 409
    assert rt.motor_test_action({"client_id": "pilot", "action": "bump", "side": "L", "pct": 10, "duration_ms": 1000, "props_removed": True})[0] == 200
    assert mock.last_motor_bump == ("L", 10, 1000)
    assert rt.estop()[0] == 200
    assert rt.motor_test_action({"client_id": "pilot", "action": "bump", "side": "L", "pct": 8, "duration_ms": 1000, "props_removed": True})[0] == 409


def test_hover_only_smooth_air_transition_and_flow_calibration(tmp_path: Path) -> None:
    """Verify hover_only eliminates takeoff->air RL jump and estimator handles T7 MTF-02P swap/gate."""
    import numpy as np
    from wonderduck_flight.constants import HOME_POSE_14
    from wonderduck_flight.controller import WonderDuckFlightController
    from wonderduck_flight.estimator import FlightStateEstimator
    from wonderduck_flight.flight_feedback import FlightState
    from wonderduck_flight.hw_wonderduck import FlightCommandInput
    from wonderduck_flight.pico_i2c import PicoFault, PicoTelemetry

    # 1. Pure rotation on FRD-90CW MTF-02P (raw_fx=-wx/1.55, raw_fy=+wy/1.55) cancels cleanly to ~0 m/s
    est = FlightStateEstimator(
        flow_axis_sign=(-1.55, -1.55),
        flow_swap_xy=True,
        flow_max_weight=0.22,
        flow_gyro_gate_rad_s=1.8,
        use_baro=False,
    )
    est.reset(z0=0.30)
    for k in range(10):
        wx, wy = 0.8, -0.5
        tlm = PicoTelemetry(
            version=3, seq=k, mode=PicoMode.FLIGHT, phase=PicoPhase.ACTIVE, fault=PicoFault.OK,
            imu_ok=True, tof_valid=True, flow_valid=True, baro_ok=False,
            servo_l_ok=True, servo_r_ok=True, interlock_closed=True,
            vbat_low=False, vbat_crit=False, vbat_v=23.8, tof_m=0.30,
            flow_vx_cms_at_1m=(-wx / 1.55) * 100.0, flow_vy_cms_at_1m=(wy / 1.55) * 100.0,
            flow_quality=90, baro_alt_m=0.0,
            accel_mps2=(0.0, 0.0, 9.81), gyro_rad_s=(wx, wy, 0.0),
            tilt_l_rad=0.0, tilt_r_rad=0.0, rx_time_s=1.0 + 0.02 * k,
        )
        st = est.update(tlm, None, (0.0, 0.0), np.array([10.5, 10.5]), dt=0.02)
    assert math.hypot(float(st.vel_world[0]), float(st.vel_world[1])) < 0.20

    # 2. hover_only transition from takeoff -> air has zero wholeBodyAirActor step jump
    ctrl = WonderDuckFlightController(
        assets_dir=ASSETS_DIR,
        load_ground_onnx=False,
        hover_only=True,
        tethered_max_z_m=0.30,
        indoor_safe_mode=True,
        indoor_tilt_cutoff_deg=35.0,
    )
    st_to = FlightState(
        pos=np.array([0.0, 0.0, 0.26]),
        quat=np.array([1.0, 0.0, 0.0, 0.0]),
        vel_world=np.array([0.0, 0.0, 0.10]),
        omega_body=np.array([0.0, 0.0, 0.0]),
        tilt_pos=np.array([0.10, -0.05]),
        tilt_vel=np.zeros(2),
        act=np.array([10.5, 10.5]),
        foot_clearance=0.15,
    )
    ctrl.phase = "takeoff"
    ctrl.takeoff_started_at = ctrl.sim_time
    ctrl.lift_seen = True
    ctrl.takeoff_z = 0.30
    ctrl.z = 0.30
    out_to = ctrl.step(st_to, HOME_POSE_14.copy(), np.zeros(14), FlightCommandInput(up=1.0), vbat_v=23.8, grounded_hint=False)
    st_air = FlightState(
        pos=np.array([0.0, 0.0, 0.29]),
        quat=np.array([1.0, 0.0, 0.0, 0.0]),
        vel_world=np.array([0.0, 0.0, 0.10]),
        omega_body=np.array([0.0, 0.0, 0.0]),
        tilt_pos=np.array([0.10, -0.05]),
        tilt_vel=np.zeros(2),
        act=np.array([10.5, 10.5]),
        foot_clearance=0.18,
    )
    out_air = ctrl.step(st_air, HOME_POSE_14.copy(), np.zeros(14), FlightCommandInput(up=1.0), vbat_v=23.8, grounded_hint=False)
    assert out_to.phase == "takeoff" and out_air.phase == "air"
    assert abs(float(out_air.tilt_rad[0]) - float(out_to.tilt_rad[0])) < math.radians(2.0)
    assert abs(float(out_air.tilt_rad[1]) - float(out_to.tilt_rad[1])) < math.radians(2.0)
    assert abs(float(out_air.edf_forces_n[0] - out_air.edf_forces_n[1])) < 0.5

    # 3. hover_only preserves strong DC X-position restoring tilt against sustained backward drift
    #    (regression against 065055 backward drift caused by DC attenuation) and persists balance_tilt_rad.
    from wonderduck_flight.controller import AutoTrimState

    ctrl_x = WonderDuckFlightController(
        assets_dir=ASSETS_DIR,
        load_ground_onnx=False,
        hover_only=True,
        tethered_max_z_m=0.30,
        indoor_safe_mode=True,
        indoor_tilt_cutoff_deg=35.0,
    )
    ctrl_x.phase = "air"
    ctrl_x.x = 0.0
    ctrl_x.y = 0.0
    ctrl_x.z = 0.30
    ctrl_x.yaw = 0.0

    def mean_tilt(x, vx):
        ctrl_x.x = ctrl_x.y = ctrl_x.pt_lp = 0.0
        out = None
        for _ in range(5):
            ctrl_x.balance_tilt = math.radians(3.5)
            out = ctrl_x.step(
                FlightState(
                    pos=np.array([x, 0.0, 0.30]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    vel_world=np.array([vx, 0.0, 0.0]), omega_body=np.zeros(3),
                    tilt_pos=np.zeros(2), tilt_vel=np.zeros(2), act=np.array([10.5, 10.5]), foot_clearance=0.20,
                ),
                HOME_POSE_14.copy(), np.zeros(14), FlightCommandInput(), vbat_v=23.8, grounded_hint=False,
            )
        return math.degrees(0.5 * float(out.tilt_rad[0] + out.tilt_rad[1]))

    push = mean_tilt(-0.15, -0.18) - mean_tilt(0.0, 0.0)
    assert push >= 1.5, f"expected a forward restoring tilt, got {push:.2f} deg"

    trim_file = tmp_path / "auto_trim_hover.json"
    trm = AutoTrimState(col_n=0.5, diff_n=-0.2, pitch_rad=0.05, yaw_rad=0.02, balance_tilt_rad=0.03)
    trm.save(trim_file)
    loaded = AutoTrimState.load(trim_file)
    assert loaded.pitch_rad == 0.0
    assert abs(loaded.balance_tilt_rad - 0.03) < 1e-5
    # Older files hold no balance angle (`hover_pitch_rad` meant something else): they start from the seed.
    trim_file.write_text('{"col_n": -0.24, "hover_pitch_rad": 0.01, "learned_ticks": 225}', encoding="utf-8")
    assert AutoTrimState.load(trim_file).balance_tilt_rad == AutoTrimState().balance_tilt_rad > 0.0
    trim_file.write_text('{"balance_tilt_rad": 0.0}', encoding="utf-8")
    assert AutoTrimState.load(trim_file).balance_tilt_rad == 0.0


def test_ground_only_trunk_imu_sit_to_stand_and_limp(tmp_path: Path, monkeypatch) -> None:
    """Pure-ground standup & walking works without 6S FC USB via body TrunkI2cImu, with limp_fall & thermal guard."""
    import numpy as np
    from wonderduck_flight.constants import HOME_POSE_14, HOME_POSE_15, POLICY_JOINT_INDICES
    from wonderduck_flight.hw_wonderduck import ServoFeedback15, TrunkImuSample

    t_sim = [200.0]
    rt, _mock = _make_runtime(monkeypatch, sim_clock_fn=lambda: t_sim[0], tmp_path=tmp_path)
    try:
        # Simulate 6S flight kit unplugged (_usb_waiting=True, no FC telemetry)
        rt._usb_waiting = True
        rt.pico.last_telemetry = None

        class FakeTrunkImu:
            def __init__(self) -> None:
                self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            def read(self) -> TrunkImuSample:
                return TrunkImuSample(
                    quat=self.quat.copy(),
                    gyro=np.zeros(3, dtype=np.float64),
                    gravity=np.array([0.0, 0.0, -1.0], dtype=np.float64),
                    accel_mps2=np.array([0.0, 0.0, 9.81], dtype=np.float64),
                    timestamp_s=t_sim[0],
                )
            def close(self) -> None:
                pass

        class FakeServos:
            def __init__(self) -> None:
                self.torque = False
                self.kp = 0
                self.writes: list[np.ndarray] = []
                self.temp_c = 32.0
                self.q15 = HOME_POSE_15.copy()
                # Start in standSpawn-like bent knees (ready to prove steady stand completion)
                for pi, fi in enumerate(POLICY_JOINT_INDICES):
                    self.q15[fi] = float(rt.controller.stand_spawn_joints_14[pi])
            def configure_motion_registers(self) -> None:
                pass
            def set_position_p_gain(self, kp: int = 15) -> None:
                self.kp = kp
            def set_torque(self, enable: bool) -> None:
                self.torque = bool(enable)
            def read_feedback(self) -> ServoFeedback15:
                return ServoFeedback15(
                    self.q15.copy(),
                    np.zeros(15, dtype=np.float64),
                    np.full(15, 8.1, dtype=np.float64),
                    np.full(15, self.temp_c, dtype=np.float64),
                    np.ones(15, dtype=bool),
                )
            def write_targets_14(self, q14: np.ndarray) -> None:
                self.writes.append(np.asarray(q14, dtype=np.float64).copy())
            def close(self) -> None:
                pass

        class DummySitPolicy:
            in_dim = 192
            def run(self, obs: np.ndarray) -> np.ndarray:
                assert obs.shape == (192,)
                return (rt.controller.stand_spawn_joints_14 - HOME_POSE_14).astype(np.float64)

        imu = FakeTrunkImu()
        srv = FakeServos()
        rt._trunk_imu = imu
        rt.servos = srv
        rt.leg_servo_status = "attached (limp - press Start to stand)"
        rt.controller.sessions["sit_to_stand"] = DummySitPolicy()

        # Idle poll populates trunk_imu & body_vbat even without FC USB
        rt._poll_idle_ground_only(t_sim[0])
        assert rt.get_snapshot()["trunk_imu_ok"] is True

        # Trigger sit-to-stand without 6S FC USB -> enters sit_to_stand -> completes -> policy!
        code, res = rt.legs_action("stand")
        assert code == 200 and res["leg_mode"] == "sit_to_stand" and srv.torque and srv.kp == 15
        for _ in range(35):
            t_sim[0] += 0.02
            rt.step_once()
        assert rt._leg_mode == "policy"
        assert len(srv.writes) >= 30

        # Thermal guard: >= 62 C while disarmed on ground -> automatic limp!
        srv.temp_c = 64.0
        t_sim[0] += 0.02
        rt.step_once()
        assert rt._leg_mode == "limp" and not srv.torque

        # While still hot (>= 60 C), re-standup is refused; once cooled, fallback homing uses standSpawn!
        assert rt.legs_action("homing")[0] == 409
        srv.temp_c = 34.0
        t_sim[0] += 0.02
        rt.step_once()
        code, res = rt.legs_action("homing")
        assert code == 200 and res["leg_mode"] == "homing"
        homing_end_q = None
        for _ in range(85):
            t_sim[0] += 0.02
            was_homing = rt._leg_mode == "homing"
            rt.step_once()
            if was_homing and rt._leg_mode == "policy":
                homing_end_q = srv.writes[-1].copy()
        assert rt._leg_mode == "policy" and homing_end_q is not None
        assert np.allclose(homing_end_q, rt.controller.stand_spawn_joints_14, atol=1e-4)

        # Explicit limp API relaxes legs
        code, res = rt.legs_action("limp")
        assert code == 200 and rt._leg_mode == "limp" and not srv.torque

        # Sensor-loss protection in pure-ground mode: continuous IMU None, leg feedback read OSError,
        # OR continuous leg write OSError (with reads still healthy) -> automatic limp!
        orig_write = srv.write_targets_14
        for failure in ("imu_none", "joint_read", "joint_write"):
            imu.read = lambda: TrunkImuSample(
                quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                gyro=np.zeros(3, dtype=np.float64),
                gravity=np.array([0.0, 0.0, -1.0], dtype=np.float64),
                accel_mps2=np.array([0.0, 0.0, 9.81], dtype=np.float64),
                timestamp_s=t_sim[0],
            )
            srv.read_feedback = lambda: ServoFeedback15(
                srv.q15.copy(),
                np.zeros(15, dtype=np.float64),
                np.full(15, 8.1, dtype=np.float64),
                np.full(15, 32.0, dtype=np.float64),
                np.ones(15, dtype=bool),
            )
            srv.write_targets_14 = orig_write
            t_sim[0] += 0.02
            rt.step_once()
            assert rt.legs_action("homing")[0] == 200 and srv.torque
            if failure == "imu_none":
                imu.read = lambda: None
            elif failure == "joint_write":
                def _fail_write(_q):
                    raise OSError("injected write failure")
                srv.write_targets_14 = _fail_write
            else:
                def _fail_read():
                    raise OSError("injected feedback loss")
                srv.read_feedback = _fail_read
            srv.writes.clear()
            for _ in range(25):
                t_sim[0] += 0.02
                rt.step_once()
            assert rt._leg_mode == "limp" and not srv.torque, f"pure-ground {failure} failed to limp"
            assert len(srv.writes) < 6, f"pure-ground {failure} kept writing {len(srv.writes)} times"
        srv.write_targets_14 = orig_write
    finally:
        rt.stop()


def test_hover_only_pitch_delay_stability_ceiling_continuity_and_low_q_flow() -> None:
    """Regression against 2027-01-02 flight_20240618_043614: 5.5 Hz pitch limit cycle, z=0.34m jump, and q_lo floor."""
    import numpy as np
    from wonderduck_flight.constants import HOME_POSE_14
    from wonderduck_flight.controller import WonderDuckFlightController
    from wonderduck_flight.estimator import FlightStateEstimator
    from wonderduck_flight.flight_feedback import FlightState
    from wonderduck_flight.hw_wonderduck import FlightCommandInput
    from wonderduck_flight.pico_i2c import PicoFault, PicoTelemetry

    # 1. Low-quality white-surface optical flow (flow_q=40) must NOT stay stuck at 0.15 floor,
    #    and flow_gyro_gate_rad_s=0.85 must strongly suppress high pitch-rate flow updates.
    est = FlightStateEstimator(
        flow_axis_sign=(-1.65, -1.65),
        flow_swap_xy=True,
        flow_max_weight=0.28,
        flow_gyro_gate_rad_s=0.85,
        use_baro=False,
    )
    est.reset(z0=0.30)
    tlm_lowq = PicoTelemetry(
        version=4, seq=1, mode=PicoMode.FLIGHT, phase=PicoPhase.ACTIVE, fault=PicoFault.OK,
        imu_ok=True, tof_valid=True, flow_valid=True, baro_ok=False,
        servo_l_ok=True, servo_r_ok=True, interlock_closed=True,
        vbat_low=False, vbat_crit=False, vbat_v=23.2, tof_m=0.30,
        flow_vx_cms_at_1m=0.0, flow_vy_cms_at_1m=-200.0,  # +1.0 m/s raw observation
        flow_quality=40, baro_alt_m=0.0,
        accel_mps2=(0.0, 0.0, 9.81), gyro_rad_s=(0.0, 0.0, 0.0),
        tilt_l_rad=0.0, tilt_r_rad=0.0, rx_time_s=1.0,
    )
    st_lowq = est.update(tlm_lowq, None, (0.0, 0.0), np.array([10.5, 10.5]), dt=0.02)
    # (40-30)/140 = 0.0714 -> pulling ~+0.99 m/s by ~0.071 m/s (well below old 0.15 floor!)
    assert 0.04 < float(st_lowq.vel_world[0]) < 0.10

    est_gate = FlightStateEstimator(
        flow_axis_sign=(-1.65, -1.65),
        flow_swap_xy=True,
        flow_max_weight=0.28,
        flow_gyro_gate_rad_s=0.85,
        use_baro=False,
    )
    est_gate.reset(z0=0.30)
    tlm_gy = PicoTelemetry(
        version=4, seq=1, mode=PicoMode.FLIGHT, phase=PicoPhase.ACTIVE, fault=PicoFault.OK,
        imu_ok=True, tof_valid=True, flow_valid=True, baro_ok=False,
        servo_l_ok=True, servo_r_ok=True, interlock_closed=True,
        vbat_low=False, vbat_crit=False, vbat_v=23.2, tof_m=0.30,
        flow_vx_cms_at_1m=0.0, flow_vy_cms_at_1m=0.0,
        flow_quality=50, baro_alt_m=0.0,
        accel_mps2=(0.0, 0.0, 9.81), gyro_rad_s=(0.0, 1.8, 0.0),
        tilt_l_rad=0.0, tilt_r_rad=0.0, rx_time_s=1.0,
    )
    st_gy = est_gate.update(tlm_gy, None, (0.0, 0.0), np.array([10.5, 10.5]), dt=0.02)
    assert abs(float(st_gy.vel_world[0])) < 0.02

    # 2. Continuous tethered ceiling backstop: crossing 30.0 cm, 31.5 cm, and 34.0 cm has ZERO step jump!
    from wonderduck_flight.constants import TRUNK_TO_FOOT_Z_M

    for threshold, vz_probe in ((0.34, -0.35), (0.315, -0.35), (0.30, -0.15)):
        def _col_at(z_val: float) -> float:
            ctrl_z = WonderDuckFlightController(
                assets_dir=ASSETS_DIR,
                load_ground_onnx=False,
                hover_only=True,
                tethered_max_z_m=0.30,
                indoor_safe_mode=True,
                indoor_tilt_cutoff_deg=35.0,
            )
            ctrl_z.phase = "air"
            ctrl_z.z = 0.30
            st_z = FlightState(
                pos=np.array([0.0, 0.0, z_val]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                vel_world=np.array([0.0, 0.0, vz_probe]),
                omega_body=np.zeros(3),
                tilt_pos=np.zeros(2),
                tilt_vel=np.zeros(2),
                act=np.array([10.5, 10.5]),
                foot_clearance=max(0.0, z_val - TRUNK_TO_FOOT_Z_M),
            )
            out_z = ctrl_z.step(st_z, HOME_POSE_14.copy(), np.zeros(14), FlightCommandInput(), vbat_v=22.0, grounded_hint=False)
            return 0.5 * float(out_z.edf_forces_n[0] + out_z.edf_forces_n[1])

        jump = abs(_col_at(threshold + 1e-6) - _col_at(threshold - 1e-6))
        assert jump < 0.05, f"discontinuous ceiling step at z={threshold}m, vz={vz_probe}: {jump:.3f} N"

    # 2b. Sitting (z=0.060m), standing (TRUNK_TO_FOOT_Z_M), and high-seat (z=0.145m, aligned with Web
    #     0.025..0.165 m window) takeoff must set lift_seen and lock XY anchor!
    for start_z in (TRUNK_TO_FOOT_Z_M, 0.060, 0.145):
        ctrl_l = WonderDuckFlightController(
            assets_dir=ASSETS_DIR,
            load_ground_onnx=False,
            hover_only=True,
            tethered_max_z_m=0.30,
            indoor_safe_mode=True,
            indoor_tilt_cutoff_deg=35.0,
        )
        st0 = FlightState(
            pos=np.array([0.0, 0.0, start_z]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
            vel_world=np.zeros(3), omega_body=np.zeros(3), tilt_pos=np.zeros(2),
            tilt_vel=np.zeros(2), act=np.array([10.5, 10.5]),
            foot_clearance=max(0.0, start_z - TRUNK_TO_FOOT_Z_M),
        )
        ctrl_l._enter_air(st0, launch=True)
        for z_step in np.linspace(start_z, 0.19, 15):
            st_c = FlightState(
                pos=np.array([0.0, 0.0, float(z_step)]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                vel_world=np.array([0.0, 0.0, (0.19 - start_z) / 0.3]), omega_body=np.zeros(3),
                tilt_pos=np.zeros(2), tilt_vel=np.zeros(2), act=np.array([10.5, 10.5]),
                foot_clearance=max(0.0, float(z_step) - TRUNK_TO_FOOT_Z_M),
            )
            ctrl_l.step(st_c, HOME_POSE_14.copy(), np.zeros(14), FlightCommandInput(), vbat_v=22.5, grounded_hint=False)
        anchor_x = ctrl_l.x
        for i in range(1, 21):
            st_d = FlightState(
                pos=np.array([-0.004 * i, 0.0, 0.19 + 0.004 * i]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                vel_world=np.array([-0.20, 0.0, 0.20]), omega_body=np.zeros(3),
                tilt_pos=np.zeros(2), tilt_vel=np.zeros(2), act=np.array([10.5, 10.5]),
                foot_clearance=max(0.0, 0.19 + 0.004 * i - TRUNK_TO_FOOT_Z_M),
            )
            ctrl_l.step(st_d, HOME_POSE_14.copy(), np.zeros(14), FlightCommandInput(), vbat_v=22.5, grounded_hint=False)
        assert ctrl_l.phase == "takeoff" and ctrl_l.lift_seen is True
        assert abs(ctrl_l.x - anchor_x) < 0.005, f"start_z={start_z} lost anchor: {anchor_x} -> {ctrl_l.x}"

    # 2c. Slow seated liftoff with real FlightStateEstimator.grounded_est passed as grounded_hint must NOT
    #     falsely trigger released_on_ground motor cutoff in midair after TAKEOFF_PULSE_S once risen > 2 cm.
    from wonderduck_flight.constants import MTF02P_MOUNT_OFFSET_Z_M
    from wonderduck_flight.web_console import TAKEOFF_PULSE_S

    for use_est_hint in (False, True):
        ctrl_s = WonderDuckFlightController(
            assets_dir=ASSETS_DIR,
            load_ground_onnx=False,
            hover_only=True,
            tethered_max_z_m=0.30,
            indoor_safe_mode=True,
            indoor_tilt_cutoff_deg=35.0,
        )
        est_s = FlightStateEstimator(use_baro=False)
        est_s.reset(z0=0.020 - MTF02P_MOUNT_OFFSET_Z_M)
        for tick in range(41):
            t_s = tick * 0.02
            elapsed_s = max(0.0, t_s - 0.32)
            ramp_s = min(0.10, elapsed_s)
            dh = 0.6 * ramp_s * ramp_s + 0.12 * (elapsed_s - ramp_s)
            az_s = 1.2 if 0.32 < t_s <= 0.42 else 0.0
            tlm_s = PicoTelemetry(
                version=4, seq=tick, mode=PicoMode.FLIGHT, phase=PicoPhase.ACTIVE, fault=PicoFault.OK,
                imu_ok=True, tof_valid=True, flow_valid=False, baro_ok=False,
                servo_l_ok=True, servo_r_ok=True, interlock_closed=True,
                vbat_low=False, vbat_crit=False, vbat_v=22.5, tof_m=0.020 + dh,
                flow_vx_cms_at_1m=0.0, flow_vy_cms_at_1m=0.0, flow_quality=10, baro_alt_m=0.0,
                accel_mps2=(0.0, 0.0, 9.81 + az_s), gyro_rad_s=(0.0, 0.0, 0.0),
                tilt_l_rad=0.0, tilt_r_rad=0.0, rx_time_s=1.0 + t_s,
            )
            st_s = est_s.update(tlm_s, None, (0.0, 0.0), np.array([10.5, 10.5]), dt=0.02)
            out_s = ctrl_s.step(
                st_s, HOME_POSE_14.copy(), np.zeros(14),
                FlightCommandInput(up=float(t_s < TAKEOFF_PULSE_S)),
                vbat_v=22.5,
                grounded_hint=(est_s.grounded_est if use_est_hint else None),
            )
            assert out_s.edf_active, f"slow sitting liftoff cut motors at tick={tick}, hint={use_est_hint}"

    # 3. Closed-loop pitch stability under F405 -0.073*wy + IMU lever arm across wide (Gp, servo dead-time),
    #    with 12 s sustained-oscillation checks. Gp is 54 from the 50 mm lever arm and 52-71 in the 054651 log:
    #    u_buf len=5 -> 5*5ms = 25ms USB delay; s_buf len=delay_steps -> delay_steps*5ms servo dead-time.
    dt = 0.005
    for G_p, s_delay_steps, n_ticks in (
        (42.0, 11, 140),
        (54.0, 7, 140),
        (54.0, 12, 140),
        (66.0, 12, 140),
        (75.0, 12, 140),
        (110.0, 8, 140),
        (110.0, 12, 140),
        (42.0, 11, 600),
        (54.0, 12, 600),
        (66.0, 12, 600),
        (110.0, 12, 600),
    ):
        ctrl_p = WonderDuckFlightController(
            assets_dir=ASSETS_DIR,
            load_ground_onnx=False,
            hover_only=True,
            tethered_max_z_m=0.30,
            indoor_safe_mode=True,
            indoor_tilt_cutoff_deg=35.0,
        )
        ctrl_p.phase = "air"
        ctrl_p.x = ctrl_p.y = 0.0
        ctrl_p.z = 0.30
        ctrl_p.yaw = 0.0
        u_buf = [0.0] * 5              # 25 ms USB delay
        s_buf = [0.0] * s_delay_steps  # 40..60 ms HX-08LCM servo dead time
        x = vx = wy = t_real = vx_est = x_est = 0.0
        eyr = math.radians(2.0)
        t_eq = math.radians(3.5)
        wy_hist, cT_hist, p_hist = [], [], []
        for _ in range(n_ticks):
            q = np.array([math.cos(0.5 * eyr), 0.0, math.sin(0.5 * eyr), 0.0])
            st_p = FlightState(
                pos=np.array([x_est, 0.0, 0.30]),
                quat=q,
                vel_world=np.array([vx_est, 0.0, 0.0]),
                omega_body=np.array([0.0, wy, 0.0]),
                tilt_pos=np.array([t_real, t_real]),
                tilt_vel=np.zeros(2),
                act=np.array([10.5, 10.5]),
                foot_clearance=0.22,
            )
            out_p = ctrl_p.step(st_p, HOME_POSE_14.copy(), np.zeros(14), FlightCommandInput(), vbat_v=22.5, grounded_hint=False)
            assert out_p.edf_active, f"killed at Gp={G_p}, delay={s_delay_steps*5}ms ({ctrl_p.kill_reason})"
            u_host = 0.5 * float(out_p.tilt_rad[0] + out_p.tilt_rad[1])
            for _sub in range(4):
                u_buf.append(u_host)
                u_del = u_buf.pop(0)
                pt_damp = max(-math.radians(8.0), min(math.radians(8.0), -0.073 * wy))
                s_buf.append(max(-0.6, min(0.6, u_del + pt_damp)))
                s_del = s_buf.pop(0)
                t_real += (dt / 0.035) * (s_del - t_real)
                ax_com = 9.81 * math.sin(eyr + t_real)
                dwy = G_p * (t_real - t_eq) - 1.5 * wy
                vx += ax_com * dt
                x += vx * dt
                wy += dwy * dt
                eyr += wy * dt
                vx_est += (ax_com + 0.075 * dwy) * dt
            qw = 0.10 * math.exp(-((wy / 0.85) ** 2))
            vx_est += qw * (vx - vx_est)
            x_est += vx_est * 0.02
            wy_hist.append(wy)
            cT_hist.append(math.degrees(u_host))
            p_hist.append(math.degrees(eyr))
        w0 = n_ticks - 100
        assert max(abs(v) for v in p_hist) < 15.0, f"Gp={G_p},d={s_delay_steps*5}ms,T={n_ticks} pitch peaked at {max(abs(v) for v in p_hist):.1f} deg"
        assert float(np.std(wy_hist[w0:])) < 0.35, f"Gp={G_p},d={s_delay_steps*5}ms,T={n_ticks} wy std={np.std(wy_hist[w0:]):.2f}"
        assert float(np.std(cT_hist[w0:])) < 1.5, f"Gp={G_p},d={s_delay_steps*5}ms,T={n_ticks} cT std={np.std(cT_hist[w0:]):.2f} deg"

    # 3b. End-to-end sitting ground spool-up -> liftoff -> 30 cm ceiling arrest -> hover (verifies <= 3 cm overshoot
    #     AND anchor retention throughout sit-launch!).
    ctrl_tk = WonderDuckFlightController(
        assets_dir=ASSETS_DIR,
        load_ground_onnx=False,
        hover_only=True,
        tethered_max_z_m=0.30,
        indoor_safe_mode=True,
        indoor_tilt_cutoff_deg=35.0,
    )
    z_tk = 0.060
    vz_tk = 0.0
    x_tk = vx_tk = wy_tk = eyr_tk = t_tk = 0.0
    f_tk = 0.0
    mass_tk = 2.15
    u_tk_buf = [0.0] * 5
    s_tk_buf = [0.0] * 8
    f_tk_buf = [0.0] * 5
    zs_tk, xs_tk = [], []
    for tick in range(180):
        q = np.array([math.cos(0.5 * eyr_tk), 0.0, math.sin(0.5 * eyr_tk), 0.0])
        st_tk = FlightState(
            pos=np.array([x_tk, 0.0, z_tk]),
            quat=q,
            vel_world=np.array([vx_tk, 0.0, vz_tk]),
            omega_body=np.array([0.0, wy_tk, 0.0]),
            tilt_pos=np.array([t_tk, t_tk]),
            tilt_vel=np.zeros(2),
            act=np.array([f_tk, f_tk]),
            foot_clearance=max(0.0, z_tk - TRUNK_TO_FOOT_Z_M),
        )
        cmd_tk = FlightCommandInput(up=1.0) if tick < 55 else FlightCommandInput()
        out_tk = ctrl_tk.step(st_tk, HOME_POSE_14.copy(), np.zeros(14), cmd_tk, vbat_v=23.2, grounded_hint=(z_tk <= 0.063))
        assert out_tk.edf_active, f"sit takeoff killed at tick {tick} ({ctrl_tk.kill_reason})"
        f_cmd_s = 0.5 * float(out_tk.edf_forces_n[0] + out_tk.edf_forces_n[1])
        u_cmd_s = 0.5 * float(out_tk.tilt_rad[0] + out_tk.tilt_rad[1])
        for _sub in range(4):
            f_tk_buf.append(f_cmd_s); f_del = f_tk_buf.pop(0)
            f_tk += (dt / 0.035) * (f_del - f_tk)
            u_tk_buf.append(u_cmd_s); u_del = u_tk_buf.pop(0)
            pd = max(-math.radians(8.0), min(math.radians(8.0), -0.073 * wy_tk))
            s_tk_buf.append(max(-0.6, min(0.6, u_del + pd))); s_del = s_tk_buf.pop(0)
            t_tk += (dt / 0.035) * (s_del - t_tk)
            fz_tot = 2.0 * f_tk * math.cos(t_tk) * math.cos(eyr_tk)
            if z_tk <= 0.060 and fz_tot <= mass_tk * 9.81:
                vz_tk = vx_tk = wy_tk = 0.0
            else:
                az = fz_tot / mass_tk - 9.81
                vz_tk += az * dt
                z_tk += vz_tk * dt
                if z_tk < 0.060:
                    z_tk = 0.060; vz_tk = max(0.0, vz_tk)
                ax_t = (2.0 * f_tk / mass_tk) * math.sin(eyr_tk + t_tk - math.radians(1.0))
                dwy_t = 54.0 * (t_tk - math.radians(2.5)) - 1.5 * wy_tk
                vx_tk += ax_t * dt; x_tk += vx_tk * dt
                wy_tk += dwy_t * dt; eyr_tk += wy_tk * dt
        zs_tk.append(z_tk)
        xs_tk.append(x_tk)
    assert ctrl_tk.phase == "air" and ctrl_tk.lift_seen is True
    assert max(zs_tk) <= 0.330, f"sit takeoff ceiling overshoot > 3cm: maxZ={max(zs_tk):.3f} m"
    assert abs(zs_tk[-1] - 0.30) < 0.025, f"sit takeoff failed to settle near 0.30m: z_end={zs_tk[-1]:.3f} m"
    assert abs(ctrl_tk.x) < 0.015, f"sit takeoff anchor drifted during climb: ctrl.x={ctrl_tk.x:.3f} m"
    assert min(xs_tk) > -0.25 and abs(xs_tk[-1]) < 0.08, f"sit takeoff X drift: min={min(xs_tk):.3f} end={xs_tk[-1]:.3f}"

    # 4. Pre-liftoff bed/ground spool-up (tof=20mm, high thrust while still grounded) must NOT integrate
    #    mattress rocking into phantom forward launch velocity.
    est_g = FlightStateEstimator(flow_axis_sign=(-1.65, -1.65), flow_swap_xy=True, use_baro=False)
    est_g.reset(z0=0.06)
    for k in range(25):
        tlm_g = PicoTelemetry(
            version=4, seq=k, mode=PicoMode.FLIGHT, phase=PicoPhase.ACTIVE, fault=PicoFault.OK,
            imu_ok=True, tof_valid=True, flow_valid=False, baro_ok=False,
            servo_l_ok=True, servo_r_ok=True, interlock_closed=True,
            vbat_low=False, vbat_crit=False, vbat_v=22.5, tof_m=0.020,
            flow_vx_cms_at_1m=0.0, flow_vy_cms_at_1m=0.0, flow_quality=10, baro_alt_m=0.0,
            accel_mps2=(1.2, 0.0, 9.81), gyro_rad_s=(0.0, 0.0, 0.0),
            tilt_l_rad=0.0, tilt_r_rad=0.0, rx_time_s=1.0 + 0.02 * k,
        )
        st_g = est_g.update(tlm_g, None, (0.0, 0.0), np.array([8.0, 8.0]), dt=0.02)
    assert abs(float(st_g.vel_world[0])) < 1e-6 and abs(float(st_g.pos[0])) < 1e-6

    # 5. Backward-drift acceptance test (separate from oscillation): 065055 measured asymmetries
    #    (t_eq=+2.5 deg, thrust-vs-servo bias=-1.2 deg, flow_scale=0.80) from cold zero trim must arrest drift,
    #    learn the balance tilt, and hold within 20 cm on Flight #2 with learned trim!
    from wonderduck_flight.controller import AutoTrimState

    def _run_drift_flight(init_hp_rad: float):
        ctrl_d = WonderDuckFlightController(
            assets_dir=ASSETS_DIR,
            load_ground_onnx=False,
            hover_only=True,
            tethered_max_z_m=0.30,
            indoor_safe_mode=True,
            indoor_tilt_cutoff_deg=35.0,
            initial_auto_trim=AutoTrimState(balance_tilt_rad=init_hp_rad),
        )
        ctrl_d.phase = "air"
        ctrl_d.x = ctrl_d.y = 0.0
        ctrl_d.z = 0.30
        ctrl_d.yaw = 0.0
        u_b = [0.0] * 5
        s_b = [0.0] * 8
        xx = vxx = wyy = tr = vxe = xe = 0.0
        ey = math.radians(1.8)
        teq = math.radians(2.5)
        thrb = math.radians(-1.2)
        xs_out = []
        for _ in range(300):
            q = np.array([math.cos(0.5 * ey), 0.0, math.sin(0.5 * ey), 0.0])
            st_d = FlightState(
                pos=np.array([xe, 0.0, 0.30]),
                quat=q,
                vel_world=np.array([vxe, 0.0, 0.0]),
                omega_body=np.array([0.0, wyy, 0.0]),
                tilt_pos=np.array([tr, tr]),
                tilt_vel=np.zeros(2),
                act=np.array([10.5, 10.5]),
                foot_clearance=0.22,
            )
            out_d = ctrl_d.step(st_d, HOME_POSE_14.copy(), np.zeros(14), FlightCommandInput(), vbat_v=22.5, grounded_hint=False)
            uh = 0.5 * float(out_d.tilt_rad[0] + out_d.tilt_rad[1])
            for _sub in range(4):
                u_b.append(uh)
                ud = u_b.pop(0)
                pd = max(-math.radians(8.0), min(math.radians(8.0), -0.073 * wyy))
                s_b.append(max(-0.6, min(0.6, ud + pd)))
                sd = s_b.pop(0)
                tr += (dt / 0.035) * (sd - tr)
                axc = 9.81 * math.sin(ey + tr + thrb)
                dw = 54.0 * (tr - teq) - 1.5 * wyy
                vxx += axc * dt
                xx += vxx * dt
                wyy += dw * dt
                ey += wyy * dt
                vxe += (axc + 0.075 * dw) * dt
            qw = 0.25 * math.exp(-((wyy / 0.85) ** 2))
            vxe += qw * (0.80 * vxx - vxe)
            xe += vxe * 0.02
            xs_out.append(xx)
        return xs_out, float(ctrl_d.auto_trim.balance_tilt_rad)

    xs_f1, learned_hp = _run_drift_flight(0.0)
    # Zero trim is worse than any real start (the seed is 4.5 deg); the real lever arm recovers 3x slower.
    assert min(xs_f1) > -0.35, f"excessive cold-start backward drift: min_x={min(xs_f1):.3f} m"
    assert abs(xs_f1[-1]) < 0.08, f"failed to return near anchor: end_x={xs_f1[-1]:.3f} m"
    assert math.degrees(learned_hp) > 0.8, f"failed to learn the balance tilt: {math.degrees(learned_hp):.2f} deg"

    # The default seed must cut the first-flight drift without overshooting forward.
    xs_seed, _ = _run_drift_flight(AutoTrimState().balance_tilt_rad)
    assert min(xs_seed) > min(xs_f1) + 0.03 and max(xs_seed) < 0.10

    xs_f2, _ = _run_drift_flight(learned_hp)
    # 1.2 deg thrust bias without the accelerometer-bias estimate of the real estimator.
    assert min(xs_f2) > -0.20, f"Flight #2 warm-trim drift exceeded 20 cm: min_x={min(xs_f2):.3f} m"
