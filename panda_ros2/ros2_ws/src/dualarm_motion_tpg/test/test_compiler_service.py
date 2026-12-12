import json
import math
import time
import unittest

import launch
import launch_ros.actions
import launch_testing.actions
import panda_geometry
import rclpy
from std_msgs.msg import String

from dualarm_interfaces.srv import CompileTpg, PlanTask
from dualarm_interfaces.msg import ObjectPoseState
from dualarm_motion_tpg.audit import export_graph, fixture_assets
from dualarm_motion_tpg.context import CONTEXT_QOS, CONTEXT_TOPIC, graph_digest


def generate_test_description():
    return launch.LaunchDescription([
        launch_ros.actions.Node(package="dualarm_skillnet_planner", executable="planner_node"),
        launch_ros.actions.Node(package="dualarm_motion_tpg", executable="tpg_compiler_node"),
        launch_testing.actions.ReadyToTest(),
    ])


class TestCompilerService(unittest.TestCase):
    def test_plan_and_compile_single_arm(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        node = rclpy.create_node("test_compiler_client")
        self.addCleanup(node.destroy_node)

        def call(kind, name, request):
            client = node.create_client(kind, name)
            self.assertTrue(client.wait_for_service(timeout_sec=15), name)
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=75)
            self.assertTrue(future.done(), name)
            return future.result()

        snapshots = []
        node.create_subscription(String, CONTEXT_TOPIC,
                                 lambda msg: snapshots.append(json.loads(msg.data)), CONTEXT_QOS)
        assets = fixture_assets()
        plan = PlanTask.Request()
        plan.task_toml_path = str(assets / "panda_workcell/single_pick_place.toml")
        plan.skills_toml_path = str(assets / "skills/blocks_v1.toml")
        plan.arm_mode = "single"
        plan.time_budget_s = 8.0
        plan.enable_hmax = plan.enable_pdb = True
        solved = call(PlanTask, "/plan_task", plan)
        self.assertTrue(solved.solved, solved.message)

        req = CompileTpg.Request()
        req.arm_mode = "single"
        req.first_bringup = True
        req.plan_json = solved.plan_json
        req.current_left_q = panda_geometry.State().left
        # Simulate a measured stock position 2 mm from its nominal station.
        block = ObjectPoseState(object_id="red", size_xyz=[0.060, 0.045, 0.040])
        block.pose.header.frame_id = "world"
        block.pose.pose.position.x = -0.318
        block.pose.pose.position.y = -0.150
        block.pose.pose.position.z = 0.420
        block.pose.pose.orientation.w = 1.0
        req.scene_objects = [block]
        result = call(CompileTpg, "/compile_tpg", req)
        self.assertTrue(result.success, result.failure_reason)
        graph = result.graph
        deadline = time.monotonic() + 5.
        digest = graph_digest(graph)
        while not any(c["sha256"] == digest for c in snapshots) and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        context = next(c for c in snapshots if c["sha256"] == digest)
        self.assertEqual(context["nodes"].keys(), {n.node_id for n in graph.nodes})
        first_object = context["nodes"][graph.nodes[0].node_id]["objects"][0]
        self.assertEqual(first_object["world_pose"][0][3], block.pose.pose.position.x)
        audit = export_graph(graph, "single", True, {"left": req.current_left_q})
        self.assertGreaterEqual(len(audit["trajectories"]), 3)
        actions = {n.action_type for n in graph.nodes}
        self.assertTrue({"pick", "place", "home"}.issubset(actions), actions)
        self.assertEqual(len({n.node_id for n in graph.nodes}), len(graph.nodes))
        self.assertTrue(all(e.edge_type == e.EDGE_TYPE_1_SAME_ARM for e in graph.edges))
        for trajectory in audit["trajectories"]:
            points = trajectory["points"]
            self.assertTrue(all(math.isclose(a, b, abs_tol=1e-6)
                                for a, b in zip(points[0]["positions"], trajectory["start_q"])))
            self.assertTrue(all(p["time_from_start"] < q["time_from_start"]
                                for p, q in zip(points, points[1:])))
            self.assertTrue(all(len(p["velocities"]) == len(p["accelerations"]) == 7 for p in points))
        req.current_left_q = [0.0] * 6
        self.assertFalse(call(CompileTpg, "/compile_tpg", req).success)
