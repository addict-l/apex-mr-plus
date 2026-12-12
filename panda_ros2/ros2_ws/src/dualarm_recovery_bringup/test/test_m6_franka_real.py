"""Check the deployment graph without a driver, a robot connection or an actuator."""
import json
from pathlib import Path
import time
import unittest

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_testing.actions import ReadyToTest
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState, GetState
import numpy as np
import panda_geometry as pg
import pytest
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action.graph import get_action_client_names_and_types_by_node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

from dualarm_interfaces.action import ExecuteTpg
from dualarm_motion_tpg.audit import write_json
from workcell_client import WorkcellClient


@pytest.mark.launch_test
def generate_test_description():
    share = Path(get_package_share_directory("dualarm_recovery_bringup"))
    return LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(share/"launch/franka_real.launch.py")),
                                 launch_arguments={"arm_mode":"dual","left_robot_ip":"192.0.2.10",
                                                   "right_robot_ip":"192.0.2.11"}.items()),
        ReadyToTest(),
    ])


class TestOfflineBringup(unittest.TestCase):
    def test_dual_dry_run_never_dispatches_controller_goals(self):
        client = WorkcellClient(self, "dual", wait_for_mock=False)
        node = client.node
        services = ["/geometry","/tpg_executor","/left_panda/gripper_bridge","/right_panda/gripper_bridge"]
        for endpoint in services:
            current = client.call(GetState,endpoint+"/get_state",GetState.Request(),15.)
            self.assertEqual(current.current_state.label, "unconfigured",endpoint)
        req = ExecuteTpg.Goal(dry_run_only=True,first_bringup=True)
        self.assertFalse(client.result(client.execute.send_goal_async(req),5.).accepted)
        for name,value in (("first_bringup",ParameterValue(type=ParameterType.PARAMETER_BOOL,bool_value=False)),
                           ("hardware_mode",ParameterValue(type=ParameterType.PARAMETER_STRING,string_value="mock"))):
            outcome = client.call(SetParameters,"/tpg_executor/set_parameters",SetParameters.Request(
                parameters=[Parameter(name=name,value=value)]),10.)
            self.assertFalse(outcome.results[0].successful,name)

        # Only the test supplies input. Documentation-only TEST-NET IP arguments
        # above are never opened by a hardware node.
        sources = []
        for side in client.arms:
            for topic,names,positions in (
                ("franka/joint_states",[f"{side}_fer_joint{j}" for j in range(1,8)],pg.State().left),
                ("franka_gripper/joint_states",["fer_finger_joint1","fer_finger_joint2"],[.04,.04])):
                pub = node.create_publisher(JointState,f"/{side}_panda/{topic}",qos_profile_sensor_data)
                sources.append((pub,JointState(name=names,position=positions,velocity=[0.]*len(names))))
        def sample():
            stamp = node.get_clock().now().to_msg()
            for pub,msg in sources:
                msg.header.stamp = stamp
                pub.publish(msg)
        node.create_timer(.02,sample)
        deadline = time.monotonic()+10.
        while len(client.positions) != 18 and time.monotonic() < deadline:
            client.spin_once(.04)
        self.assertEqual(len(client.positions),18,client.positions)
        for side in client.arms:
            np.testing.assert_allclose(client.q(side),pg.State().left)
            self.assertEqual(client.positions[side+"_panda_finger_joint1"], .04)
        for transition in (Transition.TRANSITION_CONFIGURE,Transition.TRANSITION_ACTIVATE):
            result = client.call(ChangeState,"/tpg_executor/change_state",
                                 ChangeState.Request(transition=Transition(id=transition)),10.)
            self.assertTrue(result.success)
        self.assertFalse(client.result(client.execute.send_goal_async(
            ExecuteTpg.Goal(dry_run_only=False,first_bringup=True)),5.).accepted)
        self.assertFalse(get_action_client_names_and_types_by_node(node,"tpg_executor","/"))
        self.assertFalse(any(name=="controller_manager" for name,_ in node.get_node_names_and_namespaces()))
        graph = client.compile(client.plan("handover"),first_bringup=True)
        handle = client.result(client.execute.send_goal_async(ExecuteTpg.Goal(
            graph=graph,dry_run_only=True,first_bringup=True)),10.)
        self.assertTrue(handle.accepted)
        result = client.result(handle.get_result_async(),115.).result
        self.assertTrue(result.success,result.summary_json)
        self.assertEqual(set(result.completed_nodes),{n.node_id for n in graph.nodes})
        summary = json.loads(result.summary_json)
        self.assertEqual(summary["arm_goals_sent"],0)
        self.assertEqual(summary["gripper_goals_sent"],0)
        previews = summary["hand_previews"]
        grasps = [p for p in previews if p["action_type_ros"] == "franka_msgs/action/Grasp"]
        self.assertEqual({p["arm"] for p in grasps}, {"left", "right"})
        for preview in previews:
            self.assertFalse(preview["physical_command_sent"])
            self.assertFalse(preview["physical_feedback"])
        for grasp in grasps:
            self.assertAlmostEqual(grasp["goal"]["width"], .045)
            self.assertEqual(grasp["goal"]["force"], 30.)
        write_json("/workspace/out/m6_franka_real_dry_run.json",
                   {"passed":True,"mode":"dual","task":"handover","first_bringup":True,
                    "measured_axes":len(client.positions),"initially_unconfigured":services,
                    "nodes":len(graph.nodes),"wall_s":result.wall_duration_s,"executor":summary})
