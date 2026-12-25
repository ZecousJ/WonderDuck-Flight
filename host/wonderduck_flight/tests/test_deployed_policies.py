"""Exercise the shipped flight package through the same dispatcher used on the board."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from wonderduck_flight import controller as runtime
from wonderduck_flight.constants import HOME_POSE_14, GRAVITY
from wonderduck_flight.estimator import foot_heights
from wonderduck_flight.flight_feedback import FlightState
from wonderduck_flight.hw_wonderduck import FlightCommandInput as Cmd

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "host/policies"
ZERO = np.zeros(14)


def state(z=.112):
    return FlightState(
        np.array([0., 0., z]), np.array([1., 0., 0., 0.]),
        np.zeros(3), np.zeros(3), np.zeros(2), np.zeros(2), np.zeros(2),
        max(0., z-.112), foot_z=(z-.112, z-.112),
        accel_body=np.array([.2, -.5, 1.])*GRAVITY,
    )


@pytest.fixture
def board(monkeypatch):
    pytest.importorskip("onnxruntime")
    c = runtime.WonderDuckFlightController(ASSETS)
    calls = []
    original = runtime._OnnxRunner.run

    def record(net, obs):
        calls.append((next(key for key, value in c.sessions.items() if value is net), len(obs)))
        return original(net, obs)

    monkeypatch.setattr(runtime._OnnxRunner, "run", record)
    return c, calls


def test_v5_real_handoffs(board):
    c, calls = board
    assert len(c.sessions) == 8
    c.sim_time = 2.
    c.phase = "air"
    c.auto_land = True
    for _ in range(10):
        result = c.step(state(), HOME_POSE_14, ZERO, Cmd(), grounded_hint=True)
    assert not result.edf_active and calls[-1] == ("touchdown_stand", 70)
    c.reset()
    forward = Cmd(vx_twist=.30)
    c.step(state(), HOME_POSE_14, ZERO, Cmd(vx_twist=.30, req_toggle_spacewalk=True))
    assert calls[-1] == ("spacewalk", 68)
    for tick in range(36):
        result = c.step(state(), HOME_POSE_14, ZERO, Cmd(vx_twist=.3, req_toggle_spacewalk=tick==0))
        if not c.spacewalk:
            break
    assert not result.edf_active and calls[-1] == ("glide_stand", 70)
    for _ in range(55):
        c.step(state(), HOME_POSE_14, ZERO, forward)
    assert calls[-1] == ("walk", 1037)


def test_getup_limited_to_disarmed_legs(board):
    c, calls = board
    fallen = state()
    fallen.quat = np.array([.5**.5, .5**.5, 0., 0.])
    for st in (fallen, fallen, state()):
        out = c.step(st, HOME_POSE_14, ZERO, Cmd(getup_held=True), edf_armed=False)
        assert not out.edf_active and not out.edf_forces_n.any() and not out.tilt_rad.any()
        assert np.isfinite(out.joint_targets_14).all()
    assert calls == [("recover", 1241), ("recover", 1241), ("getup_stand", 70)]
    c.reset()
    c.step(fallen, HOME_POSE_14, ZERO, Cmd(getup_held=True), edf_armed=True)
    assert calls[-1][0] != "recover"


def test_motion_imu_and_braking(board, monkeypatch):
    c, _ = board
    st = state(.65)
    c.phase = "air"
    c.z = .65
    log = []
    original = runtime.flight_controls

    def record(*args, **kw):
        log.append(kw)
        return original(*args, **kw)

    monkeypatch.setattr(runtime, "flight_controls", record)
    c.step(st, HOME_POSE_14, ZERO, Cmd())
    assert log[-1]["actor_override"] is c.cfg.motion_actor
    frames = log[-1]["motion_history"].reshape(12,8)
    np.testing.assert_allclose(frames[:,5:], np.tile([1.,-.5,-.2], (12,1)))
    st.vel_world[0] = 1.
    for cmd in (Cmd(boost=True, vx_twist=.3), Cmd()):
        c.step(st, HOME_POSE_14, ZERO, cmd)
        assert log[-1]["actor_override"] is c.cfg.boost_actor
    st.vel_world[0] = 0.
    c.step(st, HOME_POSE_14, ZERO, Cmd(), elapsed_s=.06)
    assert len(c._motion_frames) == 1
    assert log[-1]["actor_override"] is c.cfg.motion_actor
    c.step(st, HOME_POSE_14, ZERO, Cmd(berserk=True, vx_twist=.3))
    assert c.sprint_plan is not None


def test_partial_package_does_not_start(tmp_path):
    pytest.importorskip("onnxruntime")
    for src in ASSETS.iterdir():
        if src.suffix in (".onnx", ".json") and src.name != "post-rise.onnx":
            shutil.copyfile(src, tmp_path/src.name)
    with pytest.raises(RuntimeError, match="post-rise"):
        runtime.WonderDuckFlightController(tmp_path)
    policy = json.loads((tmp_path/"policy.json").read_text())
    del policy["glideExit"]
    (tmp_path/"policy.json").write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="glide_exit"):
        runtime.WonderDuckFlightController(tmp_path)


def test_foot_sites_match_mjcf():
    import xml.etree.ElementTree as ET
    mj = pytest.importorskip("mujoco")
    xml = ET.parse(ROOT/"results/flight/robust-95/actions/ppo/envelope/full/landing-scene.xml")
    for parent in xml.iter():
        for child in list(parent):
            if child.tag in ("asset","geom","sensor","actuator","contact","keyframe","equality"):
                parent.remove(child)
    model = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
    data = mj.MjData(model)
    rng = np.random.default_rng(971)
    from wonderduck_flight.constants import POLICY_JOINT_NAMES
    for _ in range(12):
        data.qpos[2] = .18
        q = rng.normal(size=4)
        data.qpos[3:7] = q/np.linalg.norm(q)
        joints = HOME_POSE_14 + rng.normal(0, .2, 14)
        for name, value in zip(POLICY_JOINT_NAMES, joints):
            data.joint(name).qpos[0] = value
        mj.mj_forward(model,data)
        expected = [data.site(s+"_foot").xpos[2] for s in ("left","right")]
        np.testing.assert_allclose(foot_heights(.18, data.body("trunk_base").xmat[6:], joints), expected, atol=1e-7)


def test_glide_intent_tracks_last_command(board):
    c, _ = board

    class Recorder:
        in_name = "glide_intent"
        in_dim = 71

        def run(self, obs):
            self.inputs.append(obs.copy())
            return np.zeros(18)

    session = Recorder()
    session.inputs = []
    c.sessions["spacewalk"] = session
    c.cfg.glide_exit = [(np.zeros((1, 46)), np.array([-1.]))]
    c.spacewalk = True
    for cmd in (Cmd(vx_twist=.30), Cmd(), Cmd(), Cmd(vx_twist=-.25),
                Cmd(vx_twist=.30, req_toggle_spacewalk=True)):
        c.step(state(), HOME_POSE_14, ZERO, cmd)
    first, stop, hold, backward, toggle = session.inputs
    assert first.shape == (71,)
    np.testing.assert_array_equal(stop[55:58], np.zeros(3))
    np.testing.assert_array_equal(hold[68:], first[55:58])
    np.testing.assert_array_equal(toggle[68:], backward[55:58])
    assert toggle[68] < 0
