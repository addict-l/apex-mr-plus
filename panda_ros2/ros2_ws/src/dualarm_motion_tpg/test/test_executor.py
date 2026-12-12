import pytest
from graphlib import CycleError
from types import SimpleNamespace
import threading
import panda_geometry as pg

from dualarm_interfaces.msg import TpgEdge, TpgGraph, TpgNode
from sensor_msgs.msg import JointState
from dualarm_motion_tpg.executor import dependencies, ExecutionError, ExecutorNode, JointFeedback
from dualarm_motion_tpg.safety_guard import GuardError


def test_graph_forks_and_joins_after_frozen_cut():
    g = TpgGraph(completed_node_ids=["frozen"])
    for name, arm in [("approach", "left"), ("lift", "left"), ("move", "right"), ("place", "right")]:
        g.nodes.append(TpgNode(node_id=name, arm_id=arm))
    for a, b, typ in [("frozen", "approach", 1), ("approach", "lift", 1), ("approach", "move", 2),
                      ("lift", "place", 2), ("move", "place", 1)]:
        g.edges.append(TpgEdge(from_node_id=a, to_node_id=b, edge_type=typ))
    _, order = dependencies(g, ["left", "right"])
    assert order.get_ready() == ("approach",)
    order.done("approach")
    assert set(order.get_ready()) == {"lift", "move"}
    order.done("move")
    assert not order.get_ready()
    order.done("lift")
    assert order.get_ready() == ("place",)
    g.edges.append(TpgEdge(from_node_id="place", to_node_id="approach", edge_type=2))
    with pytest.raises(CycleError):
        dependencies(g, ["left", "right"])


def test_joint_state_freshness_and_observed_finger_symmetry():
    feedback = JointFeedback()
    names = [f"left_panda_joint{i}" for i in range(1,8)] + ["left_panda_finger_joint1","left_panda_finger_joint2"]
    msg = JointState(name=names, position=[0.]*7+[.04,.04])
    msg.header.stamp.sec = 100
    feedback.update(msg)
    assert feedback.read(["left"],100.2,1.)[0].left_finger == .04
    with pytest.raises(ExecutionError, match="Stale"):
        feedback.read(["left"],102.,1.)
    msg.position[-1] = .03
    msg.header.stamp.sec = 101
    feedback.update(msg)
    with pytest.raises(ExecutionError, match="Inconsistent finger"):
        feedback.read(["left"],101.,1.)


def test_contact_completion_uses_post_result_source_stamps_and_three_strict_frames():
    state = pg.State()
    q = state.left
    late = pg.State()
    late.left = [q[0]+2.e-10, *q[1:]]
    samples = iter([(state, 99.99), (late, 100.01), (state, 100.02),
                    (state, 100.02), (state, 100.03), (state, 100.04)])
    checked = []
    def measured():
        observation, stamp = next(samples)
        return observation, stamp, [], []
    def seated(observation):
        checked.append(observation)
        if observation is late:
            raise GuardError("COLLISION b3:b2 (0 m)")
        return .036
    clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=100_000_000_000))
    node = TpgNode(arm_id="left", node_id="place")
    executor = SimpleNamespace(get_clock=lambda: clock, measured=measured, live=lambda run: None)
    observed, target = ExecutorNode.endpoint(executor, SimpleNamespace(stop=threading.Event()),
                                              node, q, validate=seated)
    assert observed is state and target == .036 and checked == [late, state, state, state]
