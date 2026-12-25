"""Skip the cases that need the simulation project, which is not part of this repository."""
from pathlib import Path

import pytest

SIM = Path(__file__).resolve().parents[3] / "sim/flight"
NEEDS_SIM = {
    "test_toss_brakes_above_the_ceiling_and_settles_without_touching",
    "test_70mm_voltage_sag_and_auto_trim_closed_loop",
    "test_estimator_f405_petg_strict_hover_three_voltages",
    "test_nogo_mujoco_tethered_ceiling_and_21v_touchdown_no_respin",
    "test_hover_checkpoint_matches_published_policy",
    "test_hover_recovers_from_lateral_pulse",
    "test_assembly_dynamics_match_deployment",
    "test_exported_temporal_onnx",
}


def pytest_collection_modifyitems(items):
    if SIM.exists():
        return
    for item in items:
        if item.originalname in NEEDS_SIM:
            item.add_marker(pytest.mark.skip(reason="needs the simulation project"))
