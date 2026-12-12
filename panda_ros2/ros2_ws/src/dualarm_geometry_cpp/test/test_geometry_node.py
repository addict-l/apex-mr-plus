"""Run the public geometry services against a live dual-arm lifecycle node."""

import math
from pathlib import Path
import time
import unittest

from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from dualarm_interfaces.msg import ObjectPoseState
from dualarm_interfaces.srv import CheckCollisionBatch, SolveIk7Dof
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_testing.actions import ReadyToTest
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray


HOME = [0., -math.pi/4, 0., -3*math.pi/4, 0., math.pi/2, math.pi/4]
ARM_NAMES = [f"{side}_panda_joint{i}" for side in ("left", "right") for i in range(1, 8)]


def generate_test_description():
    share = Path(get_package_share_directory("dualarm_geometry_cpp"))
    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(share / "launch" / "geometry.launch.py")),
        launch_arguments={"arm_mode": "dual", "hardware_mode": "mock"}.items(),
    )
    return LaunchDescription([bringup, ReadyToTest()])


def batch_request(start, end=None, duration_ns=1_000_000_000):
    req = CheckCollisionBatch.Request()
    req.arm_id = "left"
    req.check_dt = 0.01
    req.trajectory.joint_names = ARM_NAMES[:7]
    req.trajectory.points.append(JointTrajectoryPoint(positions=start))
    if end is not None:
        sec, nanosec = divmod(duration_ns, 1_000_000_000)
        req.trajectory.points.append(JointTrajectoryPoint(
            positions=end, time_from_start=Duration(sec=sec, nanosec=nanosec)))
    return req


class TestGeometryNode(unittest.TestCase):
    def setUp(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        self.node = rclpy.create_node("geometry_integration_test")
        self.addCleanup(self.node.destroy_node)
        self.batch = self.node.create_client(CheckCollisionBatch, "/check_collision_batch")
        self.ik = self.node.create_client(SolveIk7Dof, "/solve_ik_7dof")
        self.state = self.node.create_client(GetState, "/geometry/get_state")
        self.change = self.node.create_client(ChangeState, "/geometry/change_state")
        self.markers = []
        self.node.create_subscription(MarkerArray, "/planning_scene/markers", self.markers.append, 1)
        pub = self.node.create_publisher(JointState, "/joint_states", qos_profile_sensor_data)
        msg = JointState(
            name=ARM_NAMES + ["left_panda_finger_joint1", "right_panda_finger_joint1"],
            position=HOME + HOME + [0.04, 0.04],
        )
        self.node.create_timer(0.05, lambda: pub.publish(msg))
        self.assertTrue(self.state.wait_for_service(timeout_sec=20))
        self.assertTrue(self.batch.wait_for_service(timeout_sec=10))
        self.assertTrue(self.ik.wait_for_service(timeout_sec=10))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if (pub.get_subscription_count() and
                    self.call(self.state, GetState.Request()).current_state.id == State.PRIMARY_STATE_ACTIVE):
                pub.publish(msg)
                rclpy.spin_once(self.node, timeout_sec=0.1)
                break
        else:
            self.fail("Lifecycle never became active with a joint state subscriber")

    def call(self, client, req):
        response = client.call_async(req)
        rclpy.spin_until_future_complete(self.node, response, timeout_sec=12)
        self.assertTrue(response.done(), client.srv_name)
        return response.result()

    def test_sampled_trajectory_and_scene_markers(self):
        end = HOME.copy()
        end[0] += 0.12
        req = batch_request(HOME, end)
        block = ObjectPoseState()
        block.object_id = "stock_block"
        block.size_xyz = [0.03, 0.03, 0.03]
        block.pose.header.frame_id = "world"
        block.pose.pose.position.y = -0.3
        block.pose.pose.position.z = 0.42
        block.pose.pose.orientation.w = 1.
        req.scene_objects = [block]
        result = self.call(self.batch, req)
        self.assertTrue(result.collision_free, result.first_collision_pair)
        self.assertEqual(result.first_collision_sample, -1)
        self.assertGreater(result.min_distance_m, 0)
        print(f"100 Hz / 101 samples: {result.compute_time_ms:.3f} ms, "
              f"min distance {result.min_distance_m:.8f} m", flush=True)
        self.assertGreater(result.compute_time_ms, 0.)
        self.assertLess(result.compute_time_ms, 1000.)
        deadline = time.monotonic() + 3
        while not self.markers and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.assertTrue(self.markers)
        scene = [m for m in self.markers[-1].markers if m.action == Marker.ADD]
        self.assertTrue(all(m.header.frame_id == "world" for m in scene))
        self.assertTrue(any(m.type == Marker.CUBE and abs(m.scale.x - 0.03) < 1e-6 for m in scene))
        self.assertTrue(any(m.type == Marker.LINE_STRIP and len(m.points) >= 2 for m in scene))
        by_namespace = {m.ns: m for m in scene}
        link = by_namespace["collision/left_panda_link1"]
        self.assertEqual(link.type, Marker.MESH_RESOURCE)
        self.assertTrue(link.mesh_resource.endswith("/collision/link1.stl"), link.mesh_resource)
        table = by_namespace["collision/worktable"]
        self.assertEqual(table.type, Marker.CUBE)
        self.assertAlmostEqual(table.scale.x, 1.50)
        self.assertAlmostEqual(table.scale.y, 1.15)
        fence = by_namespace["workspace_geofence"]
        self.assertEqual(fence.type, Marker.LINE_LIST)
        self.assertEqual(len(fence.points), 24)
        self.assertAlmostEqual(min(p.z for p in fence.points), 0.42)
        self.assertAlmostEqual(max(p.z for p in fence.points), 1.35)

    def test_interpolated_collision_between_free_waypoints(self):
        start = [-0.6128, 0.9908, -0.6687, -0.9733, 0.6295, 3.4419, 2.7507]
        end = [1.2514, 1.0271, -1.9421, -0.9743, 1.9448, 1.5149, 0.2979]
        for q in (start, end):
            result = self.call(self.batch, batch_request(q))
            self.assertTrue(result.collision_free, result.first_collision_pair)
        result = self.call(self.batch, batch_request(start, end, 200_000_000))
        self.assertFalse(result.collision_free)
        # An independent Coal sweep over every non-SRDF-exempt pair first hit at 180 ms.
        self.assertEqual(result.first_collision_sample, 18, result.first_collision_pair)
        self.assertIn("left_panda_", result.first_collision_pair)
        self.assertIn("right_panda_", result.first_collision_pair)
        self.assertLessEqual(result.min_distance_m, 0.)

    def test_ik_and_lifecycle_transitions(self):
        req = SolveIk7Dof.Request()
        req.arm_id = "left"
        req.seed_q = HOME.copy()
        req.seed_q[0] += 0.1
        req.target_pose.header.frame_id = "world"
        pose = req.target_pose.pose
        pose.position.x, pose.position.y, pose.position.z = -0.2829956, 0.1429956, 0.88688205
        pose.orientation.x, pose.orientation.y = math.cos(math.pi/8), -math.sin(math.pi/8)
        pose.orientation.w = 1.0
        self.assertFalse(self.call(self.ik, req).success)  # Non-unit quaternion.
        pose.orientation.w = 0.0  # The downward-facing home tool has a pi rotation.
        result = self.call(self.ik, req)
        self.assertTrue(result.success, result.message)
        self.assertGreater(result.min_distance_m, 0)
        self.assertTrue(all(math.isfinite(v) for v in result.solution_q))
        self.assertTrue(self.change.wait_for_service(timeout_sec=5))
        stop = ChangeState.Request(transition=Transition(id=Transition.TRANSITION_DEACTIVATE))
        self.assertTrue(self.call(self.change, stop).success)
        try:
            self.assertEqual(self.call(self.state, GetState.Request()).current_state.id,
                             State.PRIMARY_STATE_INACTIVE)
            self.assertFalse(self.call(self.ik, req).success)
            self.assertFalse(self.call(self.batch, batch_request(HOME)).collision_free)
        finally:
            resume = ChangeState.Request(transition=Transition(id=Transition.TRANSITION_ACTIVATE))
            self.assertTrue(self.call(self.change, resume).success)
