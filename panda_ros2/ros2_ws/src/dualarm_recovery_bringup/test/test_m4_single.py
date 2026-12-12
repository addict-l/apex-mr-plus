import json
from copy import deepcopy
from pathlib import Path
import time
import unittest

from ament_index_python.packages import get_package_share_directory
import numpy as np
import panda_geometry as pg
import pytest
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint
from workcell_client import WorkcellClient, mock_system
from dualarm_motion_tpg.audit import write_json
from dualarm_motion_tpg.compiler import ros_duration
from dualarm_motion_tpg.context import CONTEXT_QOS, CONTEXT_TOPIC, graph_digest
from dualarm_motion_tpg.motion import Motion


@pytest.mark.launch_test
def generate_test_description():
    return mock_system("single")


class TestSingleArm(unittest.TestCase):
    def faulty_compiler_outputs(self, client, graph):
        # Give the executor a coherent graph and scene from a faulty compiler.
        # A matching digest alone must never authorize a controller command.
        digest = graph_digest(graph)
        deadline = time.monotonic() + 5.
        while digest not in client.contexts:
            self.assertLess(time.monotonic(), deadline)
            client.spin_once(.05)
        original = client.contexts[digest]
        publisher = client.node.create_publisher(String, CONTEXT_TOPIC, CONTEXT_QOS)
        root = Path(get_package_share_directory("dualarm_geometry_cpp")) / "models"
        geometry = pg.Geometry(str(root/"single.urdf"), str(root/"single.srdf"))
        state = pg.State()
        state.left = client.q("left")
        motion = Motion(geometry, False)
        below = geometry.fk("left", state)
        below[:3,3] = [-.27, -.03, .412]  # 12 mm above the worktable, 8 mm below the fence
        ik = geometry.ik("left", below, state, [-1.5, 0., 1.5], [], [])
        self.assertTrue(ik.success)
        rejections = {}
        for code in ("JERK", "GEOFENCE"):
            bad = deepcopy(graph)
            node = bad.nodes[0]
            bad.nodes, bad.edges = [node], []
            if code == "GEOFENCE":
                path = [np.array(state.left), np.array(ik.solution)]
                node.trajectory.points = [
                    JointTrajectoryPoint(positions=q.tolist(), velocities=v.tolist(), accelerations=a.tolist(),
                                         time_from_start=ros_duration(.01*i))
                    for i,(q,v,a) in enumerate(motion._samples(path, False))]
            else:
                # 3 rad/s² is within the acceleration cap. Over 1 ms the
                # transition from 0 reaches 3000 rad/s³ on joint 1.
                node.trajectory.points = [JointTrajectoryPoint(
                    positions=state.left, velocities=[0.]*7, accelerations=[acc]+[0.]*6,
                    time_from_start=ros_duration(.001*i)) for i,acc in enumerate((0.,3.,0.))]
            snapshot = dict(original, sha256=graph_digest(bad), nodes={node.node_id:original["nodes"][node.node_id]},
                            parallel_nodes=[])
            publisher.publish(String(data=json.dumps(snapshot)))
            reply = client.result(client.start(bad).get_result_async(), 30.).result
            reason = json.loads(reply.summary_json)
            self.assertFalse(reply.success)
            self.assertIn(code, reason["failure_reason"].upper())
            self.assertEqual(reason["arm_goals_sent"], 0)
            self.assertEqual(reason["gripper_goals_sent"], 0)
            rejections[code] = reason
        return rejections

    def test_pick_place_guard_and_controller_cancel(self):
        client = WorkcellClient(self, "single")
        plan = client.plan("single_pick_place")
        # A genuine compiler result for a different measured start must be refused.
        jumped = client.compile(plan, offset=.075)
        refused = client.result(client.start(jumped).get_result_async(), 30.).result
        self.assertFalse(refused.success, refused.summary_json)
        self.assertEqual(list(refused.completed_nodes), [])
        self.assertIn("start", refused.summary_json.lower())
        self.assertLess(abs(client.q("left")[0]), .002)
        graph = client.compile(plan)
        negatives = self.faulty_compiler_outputs(client, graph)
        report = client.complete("single_pick_place", graph)
        fresh = client.compile(plan)
        start = client.q("left")
        handle = client.start(fresh)
        result = handle.get_result_async()
        deadline = time.monotonic() + 25.
        while max(abs(a-b) for a, b in zip(start, client.q("left"))) < .035:
            self.assertFalse(result.done(), "task ended before cancellation")
            self.assertLess(time.monotonic(), deadline, "no observed joint motion")
            client.spin_once(.03)
        cancel = client.result(handle.cancel_goal_async(), 10.)
        self.assertTrue(cancel.goals_canceling)
        paused = client.result(result, 18.).result
        self.assertFalse(paused.success)
        self.assertEqual(paused.final_state, "PAUSED", paused.summary_json)
        self.assertLess(len(paused.completed_nodes), len(fresh.nodes))
        stopped = client.q("left")
        deadline = time.monotonic() + .3
        while time.monotonic() < deadline:
            client.spin_once(.03)
        self.assertLess(max(abs(a-b) for a, b in zip(stopped, client.q("left"))), .002)
        report.update(rejected_start=json.loads(refused.summary_json), rejected=negatives,
                      cancel=json.loads(paused.summary_json))
        write_json("/workspace/out/m4_single_pick_place.json", report)
