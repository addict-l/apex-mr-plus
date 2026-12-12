"""Inject observations at running action nodes and check closed-loop recovery."""
import json
from pathlib import Path
import time
import unittest

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from ament_index_python.packages import get_package_share_directory
import numpy as np
import panda_geometry as pg
import pytest
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String

from dualarm_interfaces.action import RunAssemblyTask
from dualarm_interfaces.msg import FaultReport, ObjectPoseState, TpgExecutionStatus, TpgGraph, WorldFactState
from dualarm_motion_tpg.audit import fixture_assets, write_json
from dualarm_motion_tpg.motion import A_MAX, V_MAX
from workcell_client import WorkcellClient, mock_system


@pytest.mark.launch_test
def generate_test_description():
    return mock_system("single", "assembly.launch.py")


def observation(name, xyz, size, stamp):
    obj = ObjectPoseState(object_id=name, size_xyz=size)
    obj.pose.header.frame_id = "world"
    obj.pose.header.stamp = stamp
    obj.pose.pose.position.x, obj.pose.pose.position.y, obj.pose.pose.position.z = xyz
    obj.pose.pose.orientation.w = 1.
    return obj


def obstacle_hits(graph):
    models = Path(get_package_share_directory("dualarm_geometry_cpp"))/"models"
    geometry = pg.Geometry(str(models/"single.urdf"), str(models/"single.srdf"))
    post = pg.SceneObject()
    post.id, post.size = "obstacle_R6", [.035,.040,.290]
    placement = np.eye(4)
    placement[:3,3] = [-.20,-.04,.545]
    post.pose = placement
    s = pg.State()
    count = 0
    for node in graph.nodes:
        for p in node.trajectory.points:
            s.left = p.positions
            collision = geometry.inspect(s, [post], ["seat:worktable:obstacle_R6"])
            if not collision.collision_free:
                count += 1
        if node.gripper_target_width >= 0.:
            s.left_finger = geometry.finger_opening(node.gripper_target_width)/2
    return count


class TestRecovery(unittest.TestCase):
    def test_interrupted_tasks_finish_from_observations(self):
        client = WorkcellClient(self, "single")
        node = client.node
        action = ActionClient(node, RunAssemblyTask, "/run_assembly_task")
        self.assertTrue(action.wait_for_server(timeout_sec=20))
        sensor = node.create_publisher(DiagnosticArray, "/left_panda/franka_robot_state_broadcaster/robot_state",
                                       qos_profile_sensor_data)
        observations = node.create_publisher(WorldFactState, "/mock/scene_observations", 10)
        events, statuses, faults, worlds = [], [], [], []
        graphs = {}
        def remember(msg):
            graphs[(msg.plan_id,msg.revision)] = msg
        node.create_subscription(String, "/tpg/events", lambda m: events.append(json.loads(m.data)), 100)
        latched = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(TpgExecutionStatus, "/tpg/status", statuses.append, latched)
        node.create_subscription(FaultReport, "/fault_events", faults.append, latched)
        node.create_subscription(WorldFactState, "/world_fact_state", worlds.append, latched)
        node.create_subscription(TpgGraph, "/tpg/compiled_graph", remember, latched)

        def diagnostic(**values):
            msg = DiagnosticArray()
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.status = [DiagnosticStatus(name="panda_state", hardware_id="left_panda", values=[
                KeyValue(key=key,value=str(value)) for key,value in values.items()])]
            sensor.publish(msg)

        def scene(obj_id, pos, size):
            msg = WorldFactState()
            msg.header.frame_id = "world"
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.objects = [observation(obj_id, pos, size, msg.header.stamp)]
            observations.publish(msg)

        seen_plans, summary = set(), []
        for kind in (1,6,7,2):
            with self.subTest(kind=kind):
                events.clear()
                statuses.clear()
                faults.clear()
                worlds.clear()
                feedback = []
                goal = RunAssemblyTask.Goal(
                    task_toml_path=str(fixture_assets()/"panda_workcell/single_pick_place.toml"),
                    arm_mode="single", first_bringup=False, enable_recovery=True)
                handle = client.result(action.send_goal_async(goal,
                    feedback_callback=lambda m: feedback.append(m.feedback.stage)), 15.)
                self.assertTrue(handle.accepted)
                result = handle.get_result_async()
                deadline = time.monotonic()+115.
                target = None
                while not target and not result.done() and time.monotonic() < deadline:
                    client.spin_once(.05)
                    for event in events:
                        if event["event"] != "start" or event["revision"] or event["plan_id"] in seen_plans:
                            continue
                        ctx = next((v["nodes"][event["node_id"]] for v in reversed(client.contexts.values())
                                    if event["node_id"] in v["nodes"]), None)
                        if kind == 1 and event["action_type"] == "pick":
                            target = event
                        if kind != 1 and event["action_type"] == "move" and ctx and ctx["gripper_target_width"] < 0:
                            target = event
                        if target:
                            break
                self.assertIsNotNone(target, result.result().result.report_path if result.done() else "no motion")
                seen_plans.add(target["plan_id"])
                inject_at = time.monotonic()+.12
                while time.monotonic() < inject_at:
                    client.spin_once(.025)
                if kind == 1:
                    scene("red", [-.44,-.05,.42], [.060,.045,.040])
                    diagnostic(grip_width_m=.005, grasp_contact="false")
                elif kind == 6:
                    # A post from the table to z=0.690 m intersects the original
                    # approach and transfer, leaving the grasp and place poses free.
                    scene("obstacle_R6", [-.20,-.04,.545], [.035,.040,.290])
                    diagnostic(O_F_ext_hat_K="[26,0,0,0,0,0]")
                elif kind == 7:
                    diagnostic(speed_scaling=.45)
                else:
                    diagnostic(robot_mode="reflex")
                injected = time.monotonic()
                cleared = False
                while not result.done() and time.monotonic() < deadline:
                    client.spin_once(.03)
                    if not cleared and kind in (2,6) and time.monotonic()-injected > .35:
                        diagnostic(robot_mode="move", O_F_ext_hat_K="[0,0,0,0,0,0]")
                        cleared = True
                self.assertTrue(result.done(), f"R{kind} timed out")
                reply = result.result().result
                details = json.loads(Path(reply.report_path).read_text())
                self.assertTrue(reply.success, details.get("failure_reason",details))
                self.assertEqual(reply.replan_count, 1, reply.report_path)
                self.assertIn("RECOVERING", feedback)
                confirmed = [f for f in faults if f.kind == kind and f.active_node_id == target["node_id"]]
                self.assertEqual(len(confirmed), 1, [f.kind for f in faults])
                own = [s for s in statuses if s.plan_id == target["plan_id"]]
                self.assertIn("SAFE_STOPPING", {s.state for s in own})
                paused = next(s for s in own if s.state == "PAUSED" and s.revision == 0)
                final = next(s for s in reversed(own) if s.state == "SUCCEEDED" and s.revision == 1)
                self.assertTrue(set(paused.completed_nodes) <= set(final.completed_nodes))
                self.assertTrue(any(n.startswith("r1/") for n in final.completed_nodes))
                settled = time.monotonic()+2.
                while (not worlds or "at(red, board_c)" not in worlds[-1].facts) and time.monotonic() < settled:
                    client.spin_once(.05)
                self.assertTrue(worlds and worlds[-1].structural_stable)
                self.assertIn("at(red, board_c)", worlds[-1].facts)
                self.assertIn("free(A)", worlds[-1].facts)
                recovery, = details["recoveries"]
                self.assertEqual(recovery["fault_kind"], kind)
                self.assertGreater(recovery["resume_s"], 0.)
                self.assertLessEqual(recovery["resume_s"], recovery["budget_s"])
                self.assertEqual(set(recovery["frozen"]), set(paused.completed_nodes))
                self.assertEqual(set(recovery["cut"]["state"]), set(recovery["facts"]))
                self.assertTrue(recovery["cut"]["action"])
                if paused.completed_nodes:
                    self.assertTrue(recovery["splice_edges"])
                artifact = json.loads(Path(recovery["trajectory_path"]).read_text())
                self.assertEqual(artifact["revision"], 1)
                first = artifact["trajectories"][0]["points"][0]["positions"]
                np.testing.assert_allclose(first,recovery["measured_q"]["left"], rtol=0., atol=1e-12)
                if kind == 1:
                    self.assertTrue(any(any(f.startswith("at(red, dyn") for f in w.facts) for w in worlds))
                if kind == 6:
                    self.assertIn("obstacle_R6", {o.object_id for o in worlds[-1].objects})
                    collisions = [obstacle_hits(graphs[(target["plan_id"],r)]) for r in (0,1)]
                    self.assertGreater(collisions[0], 0)
                    self.assertEqual(collisions[1], 0)
                if kind == 7:
                    points = [p for t in artifact["trajectories"] for p in t["points"]]
                    v = abs(np.asarray([p["velocities"] for p in points])).max(axis=0)
                    a = abs(np.asarray([p["accelerations"] for p in points])).max(axis=0)
                    self.assertTrue(np.all(v <= .45*.40*V_MAX + 1e-8), v)
                    self.assertTrue(np.all(a <= .45**2*.30*A_MAX + 1e-8), a)
                summary.append({"kind":kind,"run_id":target["plan_id"],"report_path":reply.report_path,
                                "total_s":reply.total_wall_s,"frozen":list(paused.completed_nodes),
                                "terminal_facts":list(worlds[-1].facts)})
                if kind == 6:
                    summary[-1]["old_and_new_obstacle_hit_samples"] = collisions
                write_json("/workspace/out/m5_injections.json", summary)
