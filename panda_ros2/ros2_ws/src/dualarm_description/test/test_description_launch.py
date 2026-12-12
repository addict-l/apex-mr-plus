"""Exercise the installed visualization launch with a live ROS graph."""

import math
import time
import unittest
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
import launch_testing
from launch_testing.actions import ReadyToTest
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener


@launch_testing.parametrize("arm_mode", ["single", "dual"])
def generate_test_description(arm_mode):
    share = Path(get_package_share_directory("dualarm_description"))
    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(share / "launch" / "description.launch.py")),
        launch_arguments={
            "arm_mode": arm_mode,
            "hardware_mode": "mock",
            "first_bringup": "true",
            "use_rviz": "false",
        }.items(),
    )
    return LaunchDescription([bringup, ReadyToTest()])


class TestDescriptionGraph(unittest.TestCase):
    def test_joint_states_and_tcp_transforms(self, arm_mode):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        node = rclpy.create_node("test_description_graph")
        self.addCleanup(node.destroy_node)
        tf = Buffer()
        listener = TransformListener(tf, node)
        self.addCleanup(listener.unregister)
        states = []
        node.create_subscription(JointState, "/joint_states", states.append, qos_profile_sensor_data)

        arms = ("left", "right") if arm_mode == "dual" else ("left",)
        tcps = [f"{arm}_panda_hand_tcp" for arm in arms]
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if states and all(tf.can_transform("world", tcp, Time()) for tcp in tcps):
                break

        self.assertTrue(states, "Timed out waiting for /joint_states")
        expected = {
            f"{arm}_panda_{joint}"
            for arm in arms
            for joint in [*(f"joint{i}" for i in range(1, 8)), "finger_joint1", "finger_joint2"]
        }
        state = states[-1]
        self.assertCountEqual(expected, state.name)
        self.assertEqual(len(expected), len(state.position))
        self.assertTrue(all(math.isfinite(q) for q in state.position))
        for tcp in tcps:
            self.assertTrue(tf.can_transform("world", tcp, Time()), f"Missing world -> {tcp}")
            stamped = tf.lookup_transform("world", tcp, Time())
            self.assertEqual(stamped.child_frame_id, tcp)
            self.assertEqual(stamped.header.frame_id, "world")
            t = stamped.transform.translation
            q = stamped.transform.rotation
            self.assertTrue(all(math.isfinite(v) for v in (t.x, t.y, t.z)))
            self.assertAlmostEqual(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w, 1.0, places=5)
        if arm_mode == "single":
            self.assertFalse(tf.can_transform("world", "right_panda_hand_tcp", Time()))
