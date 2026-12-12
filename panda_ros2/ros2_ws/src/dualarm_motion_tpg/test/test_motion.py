from pathlib import Path
import sys

import numpy as np
import panda_geometry
import pytest
from ament_index_python.packages import get_package_share_directory

from dualarm_motion_tpg.motion import DT, Motion, copy_state
from dualarm_motion_tpg.concurrency import can_overlap
from dualarm_motion_tpg.fci_validator import validate_trajectory


@pytest.fixture(scope="module")
def geometry():
    models = Path(get_package_share_directory("dualarm_geometry_cpp")) / "models"
    return panda_geometry.Geometry(str(models / "single.urdf"), str(models / "single.srdf"))


def assert_fci(trajectory):
    result = validate_trajectory(trajectory)
    assert result["passed"], result["violations"]


def test_rrt_detours_around_real_midpath_collision(geometry):
    state = panda_geometry.State()
    goal = np.array(state.left)
    goal[0] += 1.4
    midpoint = copy_state(state)
    midpoint.left = (np.asarray(state.left) + goal) / 2
    obstacle = panda_geometry.SceneObject()
    obstacle.id = "midpath_block"
    obstacle.pose = geometry.fk("left", midpoint)
    obstacle.size = np.full(3, 0.09)
    blocked = geometry.inspect(midpoint, [obstacle])
    assert blocked.distance < 0
    assert obstacle.id in (blocked.first, blocked.second)

    trajectory = Motion(geometry, False).plan("left", state, [goal], [obstacle])
    sample = copy_state(state)
    distances = []
    for point in trajectory["points"]:
        sample.left = point["positions"]
        distances.append(geometry.inspect(sample, [obstacle]).distance)
    assert min(distances) > 0
    assert min(distances) == pytest.approx(trajectory["min_distance_m"])
    np.testing.assert_allclose(trajectory["points"][-1]["positions"], goal)
    assert_fci(trajectory)


@pytest.mark.parametrize("first_bringup", [False, True])
def test_ik_and_nonstop_passage_through_interior_waypoint(geometry, first_bringup):
    state = panda_geometry.State()
    motion = Motion(geometry, first_bringup)
    target = geometry.fk("left", state)
    target[2, 3] -= 0.07
    goal = motion.solve("left", state, target)
    waypoint = (np.asarray(state.left) + goal) / 2
    trajectory = motion.plan("left", state, [waypoint, goal])
    points = trajectory["points"]
    passage = next(p for p in points if np.allclose(p["positions"], waypoint, atol=1e-9, rtol=0))
    assert np.linalg.norm(passage["velocities"]) > 1e-3
    np.testing.assert_allclose(points[0]["velocities"], 0, atol=1e-9)
    np.testing.assert_allclose(points[-1]["velocities"], 0, atol=1e-9)
    np.testing.assert_allclose(trajectory["tcp_positions"][-1], target[:3, 3], atol=2e-4)
    assert_fci(trajectory)


@pytest.mark.parametrize("first_bringup", [False, True])
def test_stationary_segment_has_duration_and_verified_clearance(geometry, first_bringup):
    state = panda_geometry.State()
    trajectory = Motion(geometry, first_bringup).plan("left", state, [state.left])
    assert len(trajectory["points"]) == 2
    assert trajectory["points"][-1]["time_from_start"] == pytest.approx(DT)
    assert trajectory["min_distance_m"] == pytest.approx(geometry.inspect(state).distance)
    for point in trajectory["points"]:
        np.testing.assert_allclose(point["positions"], state.left)
        np.testing.assert_allclose(point["velocities"], 0)
        np.testing.assert_allclose(point["accelerations"], 0)
    assert_fci(trajectory)


def test_phase_independent_cross_arm_certificate():
    models = Path(get_package_share_directory("dualarm_geometry_cpp")) / "models"
    dual = panda_geometry.Geometry(str(models / "dual.urdf"), str(models / "dual.srdf"))
    state = panda_geometry.State()
    left, right = np.array(state.left), np.array(state.right)
    localized = [0.2, 0., 0., 0., 0., 0., 0.]
    left_samples = np.linspace(left, left + localized, 100)
    right_samples = np.linspace(right, right - localized, 100)
    assert can_overlap(dual, state, "left", left_samples, "right", right_samples, [])

    crossing = [1.7359, 0.7766, -1.5444, -1.7055, -0.2066, 3.0197, 1.0212]
    left_samples = np.linspace(left, crossing, 500)
    final_left = copy_state(state)
    final_left.left = crossing
    assert not dual.inspect(final_left).collision_free
    assert not can_overlap(dual, state, "left", left_samples, "right", right_samples, [])
