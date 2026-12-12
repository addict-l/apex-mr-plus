"""Exercise the installed Panda task services, controller feedback and actions."""
import json
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from controller_manager_msgs.srv import ListControllers
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_testing.actions import ReadyToTest
import numpy as np
import panda_geometry as pg
import rclpy
from rclpy.action import ActionClient
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from dualarm_interfaces.action import ExecuteTpg
from dualarm_interfaces.srv import CompileTpg, PlanTask
from dualarm_motion_tpg.audit import export_graph, fixture_assets, write_json
from dualarm_motion_tpg.context import CONTEXT_QOS, CONTEXT_TOPIC


def mock_system(mode, filename="mock.launch.py"):
    share = Path(get_package_share_directory("dualarm_recovery_bringup"))
    description = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(share / "launch" / filename)),
        launch_arguments={"arm_mode": mode, "hardware_mode": "mock", "first_bringup": "false"}.items())
    return LaunchDescription([description, ReadyToTest()])


class WorkcellClient:
    def __init__(self, case, mode, *, wait_for_mock=True):
        self.case = case
        self.arms = ["left", "right"] if mode == "dual" else ["left"]
        self.mode = mode
        context = Context()
        rclpy.init(args=[], context=context)
        case.addCleanup(context.try_shutdown)
        self.spinner = SingleThreadedExecutor(context=context)
        case.addCleanup(self.spinner.shutdown)
        self.node = rclpy.create_node("workcell_test_client", context=context)
        case.addCleanup(self.node.destroy_node)
        self.spinner.add_node(self.node)
        self.clients = {}
        self.positions = {}
        self.ranges = {}
        self.messages = 0
        self.trace = None
        self.node.create_subscription(JointState, "/joint_states", self.observe, qos_profile_sensor_data)
        self.contexts = {}
        self.node.create_subscription(String, CONTEXT_TOPIC, self.context, CONTEXT_QOS)
        self.execute = ActionClient(self.node, ExecuteTpg, "/execute_tpg")
        if wait_for_mock:
            self.wait_for_controllers()
        case.assertTrue(self.execute.wait_for_server(timeout_sec=20.), "/execute_tpg")

    def wait_for_controllers(self):
        controllers = {"joint_state_broadcaster"}
        for arm in self.arms:
            controllers.update({arm + "_arm_controller", arm + "_gripper"})
        deadline = time.monotonic() + 45.
        while time.monotonic() < deadline:
            response = self.call(ListControllers, "/controller_manager/list_controllers",
                                 ListControllers.Request(), timeout=15.)
            self.active = sorted(c.name for c in response.controller if c.state == "active")
            if controllers <= set(self.active) and self.messages:
                break
            time.sleep(.15)
            self.spin_once(.05)
        self.case.assertTrue(controllers <= set(self.active), self.active)
        self.case.assertTrue(self.messages)

    def observe(self, message):
        self.messages += 1
        for name, position in zip(message.name, message.position):
            self.positions[name] = position
            low, high = self.ranges.get(name, (position, position))
            self.ranges[name] = (min(low, position), max(high, position))
        if self.trace is not None:
            self.trace.append(dict(self.positions))

    def context(self, message):
        data = json.loads(message.data)
        self.contexts[data["sha256"]] = data

    def q(self, arm):
        return [self.positions[f"{arm}_panda_joint{i}"] for i in range(1, 8)]

    def spin_once(self, timeout):
        self.spinner.spin_once(timeout_sec=timeout)

    def result(self, future, timeout):
        self.spinner.spin_until_future_complete(future, timeout_sec=timeout)
        self.case.assertTrue(future.done(), f"response timeout after {timeout} s")
        return future.result()

    def call(self, kind, name, request, timeout):
        if name not in self.clients:
            self.clients[name] = self.node.create_client(kind, name)
        client = self.clients[name]
        self.case.assertTrue(client.wait_for_service(timeout_sec=timeout), name)
        return self.result(client.call_async(request), timeout)

    def plan(self, label):
        assets = fixture_assets()
        request = PlanTask.Request(
            task_toml_path=str(assets / "panda_workcell" / (label + ".toml")),
            skills_toml_path=str(assets / "skills/blocks_v1.toml"), arm_mode=self.mode,
            time_budget_s=30., enable_hmax=True, enable_pdb=True)
        result = self.call(PlanTask, "/plan_task", request, 45.)
        self.case.assertTrue(result.solved, result.message)
        return result.plan_json

    def compile(self, plan, offset=0., *, first_bringup=False):
        request = CompileTpg.Request(plan_json=plan, arm_mode=self.mode, first_bringup=first_bringup)
        for arm in self.arms:
            q = self.q(arm)
            if arm == "left":
                q[0] += offset
            setattr(request, "current_" + arm + "_q", q)
        result = self.call(CompileTpg, "/compile_tpg", request, 145.)
        self.case.assertTrue(result.success, result.failure_reason)
        return result.graph

    def start(self, graph):
        goal = ExecuteTpg.Goal(graph=graph, dry_run_only=False, first_bringup=False)
        handle = self.result(self.execute.send_goal_async(goal), 20.)
        self.case.assertTrue(handle.accepted)
        return handle

    def complete(self, label, graph, *, require_parallel=True):
        start_count = self.messages
        start_q = {arm:self.q(arm) for arm in self.arms}
        self.trace = []
        handle = self.start(graph)
        reply = self.result(handle.get_result_async(), 160.).result
        self.case.assertTrue(reply.success, reply.summary_json)
        self.case.assertEqual(reply.final_state, "SUCCEEDED")
        ids = {node.node_id for node in graph.nodes}
        self.case.assertEqual(set(reply.completed_nodes), ids)
        summary = json.loads(reply.summary_json)
        events = [(e["event"], e["node_id"]) for e in summary["events"] if e["event"] in ("start", "finish")]
        for action in ("start", "finish"):
            self.case.assertCountEqual([n for event, n in events if event == action], ids)
        for edge in graph.edges:
            self.case.assertLess(events.index(("finish", edge.from_node_id)), events.index(("start", edge.to_node_id)))
        active, peak = set(), 0
        for event, node_id in events:
            if event == "start":
                active.add(node_id)
                peak = max(peak, len(active))
            else:
                active.remove(node_id)
        if require_parallel:
            self.case.assertEqual(peak, len(self.arms))
        else:
            self.case.assertTrue(1 <= peak <= len(self.arms))
        self.case.assertGreater(self.messages - start_count, 40)
        models = Path(get_package_share_directory("dualarm_geometry_cpp")) / "models"
        geometry = pg.Geometry(str(models/f"{self.mode}.urdf"), str(models/f"{self.mode}.srdf"))
        state = pg.State()
        min_z, min_interarm = float("inf"), float("inf")
        for observation in self.trace:
            for arm in self.arms:
                setattr(state, arm, [observation[f"{arm}_panda_joint{j}"] for j in range(1,8)])
                setattr(state, arm + "_finger", observation[arm + "_panda_finger_joint1"])
                min_z = min(min_z, geometry.fk(arm, state)[2,3])
            if len(self.arms) == 2:
                min_interarm = min(min_interarm, geometry.interarm_distance(state))
        self.case.assertGreaterEqual(min_z, .42)
        self.case.assertGreater(min_interarm, 0.)
        self.trace = None
        for arm in self.arms:
            final = next(n for n in reversed(graph.nodes) if n.arm_id == arm)
            np.testing.assert_allclose(self.q(arm), final.trajectory.points[-1].positions, atol=.005, rtol=0)
            lo, hi = self.ranges[f"{arm}_panda_finger_joint1"]
            self.case.assertLess(lo, .023, arm)
            self.case.assertGreater(hi, .036, arm)
        report = {"task": label, "controllers": self.active, "wall_s": reply.wall_duration_s,
                  "completed": len(ids), "edges_checked": len(graph.edges),
                  "max_simultaneous": peak, "joint_state_messages": self.messages - start_count,
                  "finger_ranges": {a: self.ranges[a + "_panda_finger_joint1"] for a in self.arms},
                  "min_feedback_tcp_z_m": min_z,
                  "min_feedback_interarm_m": min_interarm if len(self.arms) == 2 else None,
                  "executor": summary}
        # This mock launch uses unit global scaling. Archive the executed graph
        # for the independent FCI verifier alongside its controller feedback.
        write_json(Path("/workspace/out/m4_trajectories") / f"{label}.json",
                   export_graph(graph, self.mode, False, start_q))
        write_json(Path("/workspace/out") / f"m4_{label}.json", report)
        return report
