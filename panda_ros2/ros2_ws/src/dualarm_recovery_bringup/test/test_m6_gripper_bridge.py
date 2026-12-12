"""Offline Hand conversion and lifecycle isolation; no hardware client is constructed."""
from copy import deepcopy
import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import GripperCommand
from dualarm_interfaces.action import ExecuteTpg
from dualarm_interfaces.msg import TpgNode
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState, GetState
import panda_geometry as pg
import pytest
import rclpy
from rclpy.action import ActionClient, GoalResponse
from rclpy.context import Context
from rclpy.executors import MultiThreadedExecutor
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.parameter import Parameter
from std_msgs.msg import String

from dualarm_motion_tpg.executor import ExecutorNode
from dualarm_motion_tpg.context import CONTEXT_QOS, CONTEXT_TOPIC
from dualarm_motion_tpg.hand import DRY_HAND_TOPIC, translate_hand
from dualarm_recovery_bringup.gripper_bridge import GripperBridge, OfflineHand, vendor_goal


@pytest.fixture(scope="module")
def geometry():
    models = Path(get_package_share_directory("dualarm_geometry_cpp"))/"models"
    return pg.Geometry(str(models/"single.urdf"),str(models/"single.srdf"))


def sample(geometry,arm="left",kind="pick",width=.045,grasp=True,force=30.):
    node = TpgNode(node_id=f"r0/{kind}/{arm}",arm_id=arm,action_type=kind,block_id="piece",
                   gripper_target_width=width,gripper_force=force)
    ctx = dict(arm=arm,action_type=kind,block_id="piece",gripper_force=force,gripper_target_width=width,
               finger_positions={arm:geometry.finger_opening(.072)/2},
               end_finger_position=geometry.finger_opening(width)/2,
               after_gripper_rules=[f"grasp:{arm}:piece"] if grasp else [])
    return node,ctx


def command(position,force):
    request=GripperCommand.Goal()
    request.command.position,request.command.max_effort=position,force
    return request


def approval(geometry,now=1_000_000_000):
    node,ctx=sample(geometry)
    preview = translate_hand(geometry,node,ctx,ctx["end_finger_position"],True,1.)
    preview.update(plan_id="fixture",revision=0,goal_id="ab"*16,graph_sha256="cd"*32,stamp_ns=now)
    compiled=dict(sha256=preview["graph_sha256"],first_bringup=True,nodes={node.node_id:ctx})
    return preview,compiled


@pytest.mark.parametrize("arm",["left","right"])
def test_calibrated_physical_width_and_force(geometry,arm):
    node,ctx=sample(geometry,arm)
    q=ctx["end_finger_position"]
    assert q==pytest.approx(.02263264273,abs=1e-10)
    preview=translate_hand(geometry,node,ctx,q,True,.5)
    assert preview["action_name"] == f"/{arm}_panda/franka_gripper/grasp"
    assert preview["goal"] == dict(width=.045,speed=.0075,force=30.,epsilon={"inner":.005,"outer":.005})
    assert not preview["physical_feedback"] and not preview["physical_command_sent"]
    native=vendor_goal(preview)
    if native is not None:
        assert native.width == .045 and native.epsilon.inner == .005 and native.force == 30.


@pytest.mark.parametrize("kind,width", [("move",.072),("place",.080),("move",.006),("handover",.072)])
def test_release_preparation_and_empty_support_close_use_move(geometry,kind,width):
    node,ctx=sample(geometry,kind=kind,width=width,grasp=False,force=10.)
    preview=translate_hand(geometry,node,ctx,ctx["end_finger_position"],True,1.)
    assert preview["action_type_ros"] == "franka_msgs/action/Move"
    assert preview["goal"] == dict(width=width,speed=.015)


@pytest.mark.parametrize("force",[-1.,0.,10.,70.01,float("nan")])
def test_no_silent_force_promotion(geometry,force):
    node,ctx=sample(geometry,force=force)
    with pytest.raises(ValueError,match="[Ff]orce|30–70 N"):
        translate_hand(geometry,node,ctx,ctx["end_finger_position"],True,1.)


def test_reject_physical_half_width_as_uncalibrated_joint_and_wrong_speed_profile(geometry):
    node,ctx=sample(geometry)
    with pytest.raises(ValueError,match="calibrated"):
        translate_hand(geometry,node,ctx,.045/2,True,1.)
    with pytest.raises(ValueError,match="profile"):
        translate_hand(geometry,node,ctx,ctx["end_finger_position"],False,1.)


def test_permits_bound_to_compiled_scene_and_not_reusable_or_revoked(geometry):
    ledger=OfflineHand("left")
    preview,compiled=approval(geometry)
    now=preview["stamp_ns"]
    forged=deepcopy(preview)
    forged["goal"]["force"]=65.
    with pytest.raises(ValueError,match="differs"):
        ledger.register(forged,compiled,geometry,now)
    with pytest.raises(ValueError,match="stale"):
        ledger.register(preview,compiled,geometry,now+2_000_000_001)
    ledger.register(preview,compiled,geometry,now)
    assert ledger.claim(command(.045/2,30.).command,now) is None
    assert ledger.claim(command(preview["model_position_m"],30.).command,now)==preview
    assert ledger.claim(command(preview["model_position_m"],30.).command,now) is None
    with pytest.raises(ValueError,match="Duplicate"):
        ledger.register(preview,compiled,geometry,now)
    ledger.revoke("fixture",0)
    with pytest.raises(ValueError,match="Unbound"):
        ledger.register(preview|{"goal_id":"aa"*16},compiled,geometry,now)


@pytest.fixture
def ros(monkeypatch):
    monkeypatch.setenv("ROS_LOCALHOST_ONLY","1")
    rclpy.init(args=["--ros-args","-r","__ns:=/offline_hand_test"])
    yield
    rclpy.try_shutdown()


def test_manual_lifecycle_only_and_action_never_claims_physical_completion(ros):
    bridge=GripperBridge()
    try:
        req=command(.02263264273002278,30.)
        assert bridge.accept(req) == GoalResponse.REJECT
        assert bridge.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert bridge.accept(req) == GoalResponse.REJECT
        assert bridge.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert bridge.accept(req) == GoalResponse.REJECT
        now=bridge.get_clock().now().nanoseconds
        preview,compiled=approval(bridge.geometry,now)
        req=command(preview["model_position_m"],preview["max_effort_n"])
        bridge.compiled_context(String(data=json.dumps(compiled)))
        bridge.approve(String(data=json.dumps(preview)))
        assert bridge.accept(req) == GoalResponse.ACCEPT
        events=[]
        goal=SimpleNamespace(is_cancel_requested=True,canceled=lambda:events.append("cancelled"))
        result=bridge.execute(goal)
        assert events==["cancelled"] and not result.reached_goal and math.isnan(result.position)
        assert bridge.accept(req) == GoalResponse.REJECT
        preview["goal_id"]="ff"*16
        bridge.approve(String(data=json.dumps(preview)))
        assert bridge.accept(req) == GoalResponse.ACCEPT
        goal=SimpleNamespace(is_cancel_requested=False,abort=lambda:events.append("aborted"))
        result=bridge.execute(goal)
        assert events[-1]=="aborted" and not result.reached_goal and math.isnan(result.effort)
        assert bridge.trigger_deactivate() == TransitionCallbackReturn.SUCCESS
        assert bridge.accept(req) == GoalResponse.REJECT
    finally:
        bridge.destroy_node()


def test_real_executor_rejects_runtime_mode_and_profile_changes(monkeypatch):
    monkeypatch.setenv("ROS_LOCALHOST_ONLY","1")
    rclpy.init(args=["--ros-args","-r","__ns:=/offline_executor_test","-p","hardware_mode:=franka_real"])
    executor=ExecutorNode()
    try:
        assert not executor.set_parameters_atomically([Parameter("hardware_mode",value="mock")]).successful
        assert not executor.set_parameters_atomically([Parameter("first_bringup",value=False)]).successful
        assert executor.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert not executor.controllers and not executor.grippers
        assert executor.trigger_activate() == TransitionCallbackReturn.SUCCESS
        for dry,first in [(True,False),(False,True),(False,False)]:
            assert executor.accept(ExecuteTpg.Goal(dry_run_only=dry,first_bringup=first)) == GoalResponse.REJECT
    finally:
        executor.destroy_node()
        rclpy.try_shutdown()


def test_lifecycle_services_and_gripper_actions_over_ros(geometry,monkeypatch):
    monkeypatch.setenv("ROS_LOCALHOST_ONLY","1")
    monkeypatch.setenv("ROS_DOMAIN_ID","199")
    rclpy.init(args=["--ros-args","-r","__ns:=/offline_hand_dds_test"])
    bridge = GripperBridge()
    client = rclpy.create_node("offline_preview_client")
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(bridge)
    executor.add_node(client)
    thread = threading.Thread(target=executor.spin)
    thread.start()

    def await_predicate(predicate):
        end = time.monotonic()+5.
        while not predicate() and time.monotonic() < end:
            time.sleep(.01)
        assert predicate(), "ROS bridge did not respond before timeout"

    def response(future):
        await_predicate(future.done)
        return future.result()

    try:
        assert isinstance(bridge.context,Context)
        fqn = bridge.get_fully_qualified_name()
        states = client.create_client(GetState,fqn+"/get_state")
        change = client.create_client(ChangeState,fqn+"/change_state")
        action = ActionClient(client,GripperCommand,"/left_gripper/gripper_cmd")
        compiled_pub = client.create_publisher(String,CONTEXT_TOPIC,CONTEXT_QOS)
        approval_pub = client.create_publisher(String,DRY_HAND_TOPIC,64)
        received = []
        client.create_subscription(String,fqn+"/preview",lambda msg:received.append(json.loads(msg.data)),CONTEXT_QOS)
        await_predicate(lambda: states.service_is_ready() and change.service_is_ready() and
                        action.server_is_ready() and compiled_pub.get_subscription_count() and
                        approval_pub.get_subscription_count())
        def transition(code,label):
            result = response(change.call_async(ChangeState.Request(transition=Transition(id=code))))
            assert result.success
            assert response(states.call_async(GetState.Request())).current_state.label == label

        assert response(states.call_async(GetState.Request())).current_state.label == "unconfigured"
        preview,compiled = approval(geometry,client.get_clock().now().nanoseconds)
        req = command(preview["model_position_m"],preview["max_effort_n"])
        assert not response(action.send_goal_async(req)).accepted
        transition(Transition.TRANSITION_CONFIGURE,"inactive")
        assert not response(action.send_goal_async(req)).accepted
        transition(Transition.TRANSITION_ACTIVATE,"active")
        # A correctly shaped ingress command still lacks a verified context and permit.
        approval_pub.publish(String(data=json.dumps(preview | {"graph_sha256":"00"*32})))
        assert not response(action.send_goal_async(req)).accepted
        assert not received
        compiled_pub.publish(String(data=json.dumps(compiled)))
        await_predicate(lambda: bool(bridge.contexts))
        preview["stamp_ns"] = client.get_clock().now().nanoseconds
        approval_pub.publish(String(data=json.dumps(preview)))
        await_predicate(lambda: bool(received))
        assert received[-1]["source"] == "verified_dry_run"
        assert received[-1]["action_name"] == "/left_panda/franka_gripper/grasp"
        assert received[-1]["goal"]["width"] == .045
        assert received[-1]["goal"]["force"] == 30.
        handle = response(action.send_goal_async(req))
        assert handle.accepted
        terminal = response(handle.get_result_async())
        assert terminal.status == GoalStatus.STATUS_ABORTED
        assert not terminal.result.reached_goal and math.isnan(terminal.result.position)
        await_predicate(lambda: len(received) == 2)
        assert received[-1]["source"] == "gripper_command_preview" and not received[-1]["physical_command_sent"]
        assert not response(action.send_goal_async(req)).accepted
        # Deactivation also revokes an already-approved, unused command.
        preview.update(goal_id="dd"*16,stamp_ns=client.get_clock().now().nanoseconds)
        approval_pub.publish(String(data=json.dumps(preview)))
        await_predicate(lambda: len(received) == 3)
        transition(Transition.TRANSITION_DEACTIVATE,"inactive")
        assert not response(action.send_goal_async(req)).accepted
        transition(Transition.TRANSITION_ACTIVATE,"active")
        assert not response(action.send_goal_async(req)).accepted
    finally:
        executor.shutdown()
        thread.join(timeout=5.)
        client.destroy_node()
        bridge.destroy_node()
        rclpy.try_shutdown()
