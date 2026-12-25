"""Offline input-contract checks for the single-frame and temporal gait actors."""
from pathlib import Path

import numpy as np
import pytest

from wonderduck_flight.constants import HOME_POSE_14
from wonderduck_flight.controller import WonderDuckFlightController, _OnnxRunner
from wonderduck_flight.flight_feedback import FlightState
from wonderduck_flight.hw_wonderduck import FlightCommandInput

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "host/policies"


class Recorder:
    def __init__(self, width, outputs=14):
        self.in_dim = width
        self.outputs = outputs
        self.frames = []

    def run(self, features):
        self.frames.append(features.copy())
        return np.zeros(self.outputs)


@pytest.fixture
def controller():
    obj = WonderDuckFlightController(ASSETS, load_ground_onnx=False)
    obj.sessions.update(walk=Recorder(1037), heading_stand=Recorder(63))
    return obj


def state():
    return FlightState(
        np.array([0., 0., .112]), np.array([1., 0., 0., 0.]),
        np.zeros(3), np.zeros(3), np.zeros(2), np.zeros(2), np.zeros(2), 0.,
    )


def step(controller, sample, command=.24):
    output = controller.step(state(), HOME_POSE_14, np.full(14, sample, dtype=float),
                             FlightCommandInput(vy_twist=command), edf_armed=False)
    assert not output.edf_active and not output.edf_forces_n.any()
    return output.joint_targets_14


def test_history_order_padding_stand_and_reset(controller):
    walk = controller.sessions['walk']
    for tick in range(1, 22):
        step(controller, tick)
        np.testing.assert_array_equal(walk.frames[-1].reshape(17, 61)[:, 20],
                                      np.maximum(tick - np.arange(17), 1))
    for _ in range(11):
        step(controller, 0, 0)
    assert controller.sessions['heading_stand'].frames[-1].shape == (63,)
    step(controller, 30)
    assert np.all(walk.frames[-1].reshape(17, 61)[:, 20] == 30)
    controller.reset()
    step(controller, 40)
    assert np.all(walk.frames[-1].reshape(17, 61)[:, 20] == 40)


def test_history_does_not_cross_flight_or_glide(controller):
    walk = controller.sessions['walk']
    step(controller, 1)
    controller._enter_air(state(), launch=False)
    step(controller, 2)
    assert np.all(walk.frames[-1].reshape(17, 61)[:, 20] == 2)
    controller.spacewalk = True
    controller.sessions['spacewalk'] = Recorder(68, 18)
    assert controller._step_spacewalk(state(), HOME_POSE_14, np.zeros(14),
                                      FlightCommandInput(vx_twist=.2)) is not None
    step(controller, 3)
    assert np.all(walk.frames[-1].reshape(17, 61)[:, 20] == 3)


def test_single_frame_input_unchanged(controller):
    controller.sessions['walk'] = walk = Recorder(61)
    step(controller, 1)
    step(controller, 2)
    assert walk.frames[-1].shape == (61,)
    assert walk.frames[-1][20] == 2


def test_exported_temporal_onnx(controller):
    pytest.importorskip('onnxruntime')
    model = ROOT / "results/flight/robust-95/actions/ppo/walking/temporal.onnx"
    controller.sessions['walk'] = actor = _OnnxRunner(model)
    assert actor.in_dim == 1037
    frames = []
    for t in range(25):
        targets = step(controller, .1 * np.sin(t))
        frames.insert(0, controller._ground_frames[0].copy())
        expected = np.stack((frames + [frames[-1]] * 16)[:17])
        np.testing.assert_allclose(controller.last_action_14, actor.run(expected), atol=1.e-6)
        assert np.isfinite(targets).all()
