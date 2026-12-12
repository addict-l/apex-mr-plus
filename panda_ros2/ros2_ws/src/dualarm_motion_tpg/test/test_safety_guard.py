import math

import numpy as np
import panda_geometry as pg
import pytest
from builtin_interfaces.msg import Duration
from dualarm_interfaces.msg import TpgNode
from trajectory_msgs.msg import JointTrajectoryPoint

from dualarm_motion_tpg.motion import Motion, copy_state
from dualarm_motion_tpg.safety_guard import GuardError, SafetyGuard


@pytest.fixture(scope="module")
def guard():
    return SafetyGuard("dual", False)


def hold(side="left", *, state=None, count=5, step_ns=10_000_000):
    state = state or pg.State()
    node = TpgNode(node_id=side, arm_id=side, action_type="move", gripper_target_width=-1.)
    node.trajectory.joint_names = [f"{side}_panda_joint{i}" for i in range(1,8)]
    for i in range(count):
        node.trajectory.points.append(JointTrajectoryPoint(
            positions=getattr(state, side), velocities=[0.]*7, accelerations=[0.]*7,
            time_from_start=Duration(nanosec=i*step_ns)))
    return node


def context(node, objects=()):
    return {"arm": node.arm_id, "gripper_target_width": node.gripper_target_width,
            "objects": list(objects), "allowed": [], "before_gripper_rules": [], "after_gripper_rules": [],
            "end_finger_position": .04, "finger_positions": {"left":.04, "right":.04}}


def certify(guard, node, state=None, objects=()):
    return guard.prepare([node], {node.node_id: context(node, objects)}, state or pg.State())


@pytest.mark.parametrize("first,scale", [(False,1.),(True,.375)])
def test_measured_home_and_global_slowdown(first,scale):
    guard = SafetyGuard("single",first,scale)
    node = hold()
    command = certify(guard,node)["left"]
    assert command is not node.trajectory
    assert command.points[-1].time_from_start.nanosec == round(40_000_000 / scale)
    stamp = [p.time_from_start.nanosec for p in command.points]
    assert max(np.diff(stamp)) <= 10_000_000
    assert all(np.array_equal(p.positions,pg.State().left) for p in command.points)


def test_rejects_joint_layout_nonfinite_and_time(guard):
    node = hold()
    node.trajectory.joint_names.reverse()
    with pytest.raises(GuardError, match="JOINT_NAMES"):
        certify(guard,node)
    node = hold()
    node.trajectory.points[1].velocities = [0.]*6
    with pytest.raises(GuardError, match="BAD_VELOCITIES"):
        certify(guard,node)
    node = hold()
    node.trajectory.points[1].positions[0] = math.nan
    with pytest.raises(GuardError, match="NONFINITE_POSITIONS"):
        certify(guard,node)
    node = hold()
    node.trajectory.points[1].time_from_start.nanosec = 0
    with pytest.raises(GuardError, match="TIMESTAMP"):
        certify(guard,node)


def test_measured_continuity_and_active_profile(guard):
    node = hold()
    state = pg.State()
    q = list(state.left)
    q[0] += .016
    state.left = q
    certify(guard,node,state)
    with pytest.raises(GuardError, match="START_DISCONTINUITY"):
        certify(SafetyGuard("dual",True),node,state)
    q[0] += .005
    state.left = q
    with pytest.raises(GuardError, match="START_DISCONTINUITY"):
        certify(guard,node,state)


def test_forged_derivatives_cannot_hide_jerk(guard):
    node = hold(step_ns=1_000_000)
    for p,delta in zip(node.trajectory.points,[0.,0.,0.,3e-6,6e-6]):
        p.positions[0] += delta
    with pytest.raises(GuardError, match="^JERK_LIMIT$"):
        certify(guard,node)
    node = hold(step_ns=1_000_000)
    node.trajectory.points[2].accelerations[0] = 3.
    with pytest.raises(GuardError, match="^DECLARED_JERK_LIMIT$"):
        certify(guard,node)


def test_quintic_overshoot_cannot_hide_between_good_samples(guard):
    node = hold()
    node.trajectory.points[2].velocities[0] = .02
    with pytest.raises(GuardError, match="^SPLINE_(ACCELERATION|JERK)_LIMIT"):
        certify(guard,node)


def test_world_tcp_below_table_plus_20mm(guard):
    state = pg.State()
    pose = guard.geometry.fk("left",state)
    pose[:3,3] = [-.40,-.10,.41999]
    result = guard.geometry.ik("left",pose,state,[state.left[6],0.])
    assert result.success
    state.left = result.solution
    assert guard.geometry.inspect(state).collision_free
    assert .41998 < guard.geometry.fk("left",state)[2,3] < .42
    with pytest.raises(GuardError, match="GEOFENCE_BREACH left"):
        certify(guard,hold(state=state),state)


def test_full_scene_includes_idle_arm_and_attached_payload(guard):
    state = pg.State()
    payload = dict(id="carried",size=[.06,.045,.04],attached_arm="right",pose=np.eye(4).tolist())
    obstacle = dict(id="intruder",size=[.02,.02,.02],attached_arm="",
                    pose=guard.geometry.fk("right",state).tolist())
    with pytest.raises(GuardError, match=r"COLLISION (intruder:carried|carried:intruder)"):
        certify(guard,hold(),state,[payload,obstacle])


def test_carried_object_requires_measured_finger_contact(guard):
    state = pg.State()
    node = hold()
    payload = dict(id="carried",size=[.06,.045,.04],attached_arm="left",pose=np.eye(4).tolist())
    ctx = context(node,[payload])
    ctx["finger_positions"]["left"] = guard.geometry.finger_opening(.045)/2
    with pytest.raises(GuardError, match="GRIPPER_TRACKING left"):
        guard.prepare([node],{"left":ctx},state)
    # Even matching telemetry and expected finger width cannot make an
    # unsupported, misaligned attachment physically held.
    state.left_finger = ctx["finger_positions"]["left"]
    pose = np.eye(4)
    pose[0,3] = .15
    payload["pose"] = pose.tolist()
    with pytest.raises(GuardError, match="COLLISION .*carried"):
        guard.prepare([node],{"left":ctx},state)


def test_gripper_sweep_rejects_intermediate_collision(guard):
    state = pg.State()
    node = hold()
    node.gripper_target_width = 0.
    target = guard.geometry.finger_opening(0.)/2
    pose = guard.geometry.fk("left",state)
    pose[:3,3] += pose[:3,1]*.032
    pin = dict(id="pin",size=[.002]*3,attached_arm="",pose=pose.tolist())
    ctx = context(node,[pin])
    ctx["end_finger_position"] = target
    probe = pg.SceneObject()
    probe.id, probe.size, probe.pose = pin["id"],pin["size"],pose
    for opening in (state.left_finger,target):
        trial = copy_state(state)
        trial.left_finger = opening
        assert guard.geometry.inspect(trial,[probe]).collision_free
    with pytest.raises(GuardError, match="COLLISION .*pin"):
        guard.gripper(node,ctx,state)


def test_pair_certificate_and_mismatched_world(guard):
    nodes = [hold("left"), hold("right")]
    ctx = {n.node_id: context(n) for n in nodes}
    assert set(guard.prepare(nodes,ctx,pg.State())) == {"left","right"}
    ctx["right"]["objects"] = [dict(id="moved", size=[.03]*3,pose=np.eye(4).tolist(),attached_arm="")]
    with pytest.raises(GuardError, match="UNSAFE_CONCURRENCY"):
        guard.prepare(nodes,ctx,pg.State())


def test_global_scale_preserves_path_and_scales_nonzero_derivatives(guard):
    state = pg.State()
    goal = np.asarray(state.left)
    goal[0] += .12
    path = Motion(guard.geometry,False).plan("left",state,[goal])
    node = hold(count=0)
    for i,p in enumerate(path["points"]):
        ns = i*10_000_000
        sec,rem = divmod(ns,10**9)
        node.trajectory.points.append(JointTrajectoryPoint(
            positions=p["positions"], velocities=p["velocities"], accelerations=p["accelerations"],
            time_from_start=Duration(sec=sec,nanosec=rem)))
    slow = SafetyGuard("dual",False,.5)
    result = certify(slow,node)["left"]
    assert len(result.points) == 2*len(node.trajectory.points)-1
    for p,scaled in zip(node.trajectory.points,result.points[::2]):
        np.testing.assert_array_equal(scaled.positions,p.positions)
        np.testing.assert_array_equal(scaled.velocities,np.asarray(p.velocities)*.5)
        np.testing.assert_array_equal(scaled.accelerations,np.asarray(p.accelerations)*.25)


def test_unsafe_input_is_rejected_before_slowdown():
    guard = SafetyGuard("single",True,.25)
    node = hold()
    node.trajectory.points[2].velocities[0] = .36
    with pytest.raises(GuardError,match="^DECLARED_VELOCITY_LIMIT$"):
        certify(guard,node)


@pytest.mark.parametrize("scale", [0.,1.1,float("nan")])
def test_invalid_speed_scale_fails_closed(scale):
    with pytest.raises(GuardError, match="INVALID_SPEED_SCALE"):
        SafetyGuard("dual",True,scale)
