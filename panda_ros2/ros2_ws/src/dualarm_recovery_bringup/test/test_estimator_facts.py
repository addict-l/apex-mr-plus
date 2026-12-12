import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Time
from dualarm_interfaces.msg import WorldFactState
import numpy as np
import panda_geometry as pg
import pytest
import rclpy
from scipy.spatial.transform import Rotation
import tomli

from dualarm_motion_tpg.compiler import translation
from dualarm_motion_tpg.motion import Motion
from dualarm_recovery_bringup.mock_scene_observer import MockObjects, MockSceneObserver
from dualarm_recovery_bringup.scene import Workcell, pose_message, scene_object
from dualarm_recovery_bringup.state_estimator import Facts, StateEstimator


def fixture(case):
    path=Path(get_package_share_directory("dualarm_skillnet_planner"))/"assets/panda_workcell"/f"{case}.toml"
    with path.open("rb") as stream:
        task=tomli.load(stream)
    return Workcell(dict(plan_id="measured",revision=0,task_data=task,task_toml_path=str(path),
                         arm_mode="single" if case=="single_pick_place" else "dual",schedule=[]))


def observed(scene,state):
    return [pose_message(obj,scene.cell.world(obj,state),Time(sec=1)) for obj in scene.objects.values()]


def sparse(obj,t=1):
    stamp=Time(sec=t)
    msg=WorldFactState(objects=[pose_message(obj,obj.pose,stamp)])
    msg.header.frame_id,msg.header.stamp="world",stamp
    return msg


def test_recovery_observes_empty_grasp_and_retains_external_obstacle():
    cell=fixture("single_pick_place")
    scene=MockObjects(cell)
    estimator=Facts(cell)
    state=pg.State()
    facts,_,stable=estimator.summarize(observed(scene,state),state)
    assert stable and set(facts)=={"free(A)","arm_at(A, home_A)","at(red, stock_c)","empty(board_c)"}
    target=scene.objects["red"].pose @ translation([-.06*.29,0,.009])
    target[:3,:3]=Rotation.from_euler("y",-18,degrees=True).as_matrix() @ np.diag([1.,-1.,-1.])
    state.left=Motion(cell.geo,False).solve("left",state,target,[scene.objects["red"]],[
        "support:worktable:red","left_panda_leftfinger:red","left_panda_rightfinger:red"])
    state.left_finger=cell.geo.finger_opening(.045)/2
    cell.events["left"]=dict(action_type="pick",block_id="red",slot_id="stock_c",skill_step_id="step_0")
    drop=scene_object("red",[.06,.045,.04],translation([-.44,-.05,.42]))
    scene.observe(sparse(drop),1.)
    scene.measure(state)
    facts,dynamic,stable=estimator.summarize(observed(scene,state),state)
    assert stable and "at(red, dyn_red)" in facts and "free(A)" in facts and "empty(stock_c)" in facts
    assert np.allclose(json.loads(dynamic[0])["pos"],[-.44,-.05,0.])
    obstacle=scene_object("obstacle_R6",[.04,.04,.06],translation([-.15,-.14,.43]))
    scene.observe(sparse(obstacle),1.)
    cell.revise(dict(revision=1,schedule=[]))
    assert "obstacle_R6" in scene.objects
    with pytest.raises(ValueError,match="Stale"):
        scene.observe(sparse(drop),2.)


def test_recovery_carries_measured_attachment_and_releases_at_measured_endpoint():
    cell=fixture("single_pick_place")
    scene=MockObjects(cell)
    state=pg.State()
    obj=scene.objects["red"]
    target=obj.pose @ translation([-.06*.29,0,.009])
    target[:3,:3]=Rotation.from_euler("y",-18,degrees=True).as_matrix() @ np.diag([1.,-1.,-1.])
    motion=Motion(cell.geo,False)
    state.left=motion.solve("left",state,target,[obj],["support:worktable:red",
        "left_panda_leftfinger:red","left_panda_rightfinger:red"])
    cell.events["left"]=dict(action_type="pick",block_id="red",slot_id="stock_c",skill_step_id="step_0")
    scene.measure(state)
    assert not obj.attached_arm
    state.left_finger=cell.geo.finger_opening(.045)/2
    scene.measure(state)
    assert obj.attached_arm=="left"
    state.left=pg.State().left
    world=cell.geo.fk("left",state) @ obj.pose
    facts,_,stable=Facts(cell).summarize(observed(scene,state),state)
    assert stable and "held(A, red)" in facts and "free(A)" not in facts
    cell.events["left"]["action_type"]="place"
    state.left_finger=.036
    scene.measure(state)
    assert not obj.attached_arm and np.allclose(obj.pose,world)
    _,_,stable=Facts(cell).summarize(observed(scene,state),state)
    assert not stable  # Opening above the table cannot certify a completed placement.


def test_recovery_cantilever_requires_support_until_counterweight_is_seated():
    cell=fixture("cantilever")
    scene=MockObjects(cell)
    state=pg.State()
    for name,site in [("pillar","p1"),("beam_block","beam")]:
        obj=scene.objects[name]
        obj.pose=translation(cell.sites[site]+[0.,0.,obj.size[2]/2])
    facts,_,stable=Facts(cell).summarize(observed(scene,state),state)
    assert "installed(beam_block, beam)" in facts and not stable
    # Move the arm model to the actual clipped finger/beam bearing surface.
    state.left_finger=cell.geo.finger_opening(.006)/2
    probe=translation([-.106,.119,.429])
    probe[:3,:3]=(Rotation.from_euler("z",-90,degrees=True).as_matrix()
                  @ Rotation.from_euler("y",-70,degrees=True).as_matrix() @ np.diag([1.,-1.,-1.]))
    approach=probe.copy()
    approach[:3,3]-=.08*probe[:3,2]
    motion=Motion(cell.geo,False)
    for target in (approach,probe):
        state.left=motion.solve("left",state,target)
    beam=scene.objects["beam_block"]
    probe[2,3]+=min(cell.geo.bearing_gap(state,f"left_panda_{s}finger",beam) for s in ("left","right"))
    state.left=motion.solve("left",state,probe)
    cell.support["left"]="beam"
    facts,_,stable=Facts(cell).summarize(observed(scene,state),state)
    assert stable and "supporting(A, beam)" in facts and "free(A)" not in facts
    cell.support.clear()
    state=pg.State()
    obj=scene.objects["counterweight"]
    obj.pose=translation(cell.sites["cw"]+[0.,0.,obj.size[2]/2])
    facts,_,stable=Facts(cell).summarize(observed(scene,state),state)
    assert stable and {"filled(cw)","installed(counterweight, cw)","free(A)","free(B)"} <= set(facts)
    obj.pose=translation(cell.sites["cw"]+[0.,0.,obj.size[2]/2+.0001])
    assert not Facts(cell).summarize(observed(scene,state),state)[2]


def test_recovery_handover_keeps_the_receiver_as_owner_while_the_donor_opens():
    cell=fixture("handover")
    cell.steps={"s":{"args":["B","A","red","hand_mid"]}}
    state=pg.State()
    motion=Motion(cell.geo,False)
    center=translation(cell.sites["hand_mid"])
    scene=MockObjects(cell)
    obj=scene.objects["red"]
    donor=center @ translation([.0174,0.,.009])
    donor[:3,:3]=Rotation.from_euler("y",18,degrees=True).as_matrix() @ np.diag([1.,-1.,-1.])
    state.right=motion.solve("right",state,donor)
    state.right_finger=cell.geo.finger_opening(.045)/2
    obj.pose=np.linalg.inv(cell.geo.fk("right",state)) @ center
    obj.attached_arm="right"
    receiver=center @ translation([-.0174,0.,.009])
    receiver[:3,:3]=Rotation.from_euler("y",-60,degrees=True).as_matrix() @ np.diag([1.,-1.,-1.])
    approach=receiver.copy()
    approach[:3,3]-=.105*receiver[:3,2]
    state.left_finger=cell.geo.finger_opening(.072)/2
    for pose in (approach,receiver):
        state.left=motion.solve("left",state,pose,[obj],["handover:right:left:red"])
    event=dict(action_type="handover",skill_step_id="s",slot_id="hand_mid",block_id="red")
    cell.events={"left":event}
    scene.measure(state)
    assert obj.attached_arm=="right"
    state.left_finger=cell.geo.finger_opening(.045)/2
    scene.measure(state)
    assert obj.attached_arm=="left"
    cell.events={"right":event}
    scene.measure(state)
    assert obj.attached_arm=="left"
    state.right_finger=cell.geo.finger_opening(.072)/2
    facts,_,stable=Facts(cell).summarize(observed(scene,state),state)
    assert stable and "held(A, red)" in facts and "free(B)" in facts


def test_recovery_observation_nodes_construct_with_rclpy_context():
    rclpy.init()
    nodes=[]
    try:
        nodes.append(MockSceneObserver())
        nodes.append(StateEstimator())
        assert all(node.context.ok() for node in nodes)
    finally:
        for node in nodes:
            node.destroy_node()
        rclpy.try_shutdown()
