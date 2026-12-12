"""Compare compiled transfers and exercise the obstructed table fixture on mock controllers."""
import json
from pathlib import Path

import numpy as np
import panda_geometry as pg
import pytest

from dualarm_interfaces.msg import ObjectPoseState
from dualarm_interfaces.srv import CompileTpg, PlanTask
from dualarm_motion_tpg.audit import export_graph, fixture_assets, write_json
from dualarm_motion_tpg.compiler import compile_tpg
from dualarm_motion_tpg.fci_validator import load_limits, validate_trajectory
from dualarm_skillnet_planner.planner import plan_task


def center_obstacle():
    block = ObjectPoseState(object_id="obstacle_relay", size_xyz=[.12, .11, .11])
    block.pose.header.frame_id = "world"
    block.pose.pose.orientation.w = 1.
    block.pose.pose.position.y = -.07
    block.pose.pose.position.z = .455
    return block


def relay_case(plan, mode, slow, obstacle, joints):
    data = json.loads(plan)
    data["task_data"]["relay_zone"]["mode"] = mode
    return CompileTpg.Request(plan_json=json.dumps(data), arm_mode="dual", first_bringup=slow,
                              current_left_q=joints["left"], current_right_q=joints["right"],
                              scene_objects=[center_obstacle()] if obstacle else [])


def transfer_order(graph):
    assert not any(n.action_type == "handover" for n in graph.nodes)
    place, = [n for n in graph.nodes if n.action_type == "place" and n.slot_id == "buffer_zone"]
    pick, = [n for n in graph.nodes if n.action_type == "pick" and n.slot_id == "buffer_zone"]
    assert place.arm_id != pick.arm_id
    parents = {n.node_id: set() for n in graph.nodes}
    for e in graph.edges:
        parents[e.to_node_id].add(e.from_node_id)

    def precedes(a, b):
        todo = list(parents[b])
        visited = set()
        while todo:
            node = todo.pop()
            if node == a:
                return True
            if node not in visited:
                visited.add(node)
                todo.extend(parents[node])
        return False

    assert any(n.arm_id == place.arm_id and n.action_type in ("move", "home")
               and precedes(place.node_id, n.node_id) and precedes(n.node_id, pick.node_id)
               for n in graph.nodes)


def audit(graph, start, slow, metrics):
    transfer_order(graph)
    exported = export_graph(graph, "dual", slow, start, metrics["node_contexts"])
    limits = load_limits()
    travel = 0.
    for trajectory in exported["trajectories"]:
        verdict = validate_trajectory(trajectory, limits)
        assert verdict["passed"], verdict["violations"]
        q = np.asarray([p["positions"] for p in trajectory["points"]])
        travel += float(np.abs(np.diff(q, axis=0)).sum())
    return dict(pose=metrics["relay_pose"], travel_rad=travel,
                duration_s=graph.estimated_makespan_s, clearance_m=metrics["min_distance_m"],
                interarm_m=exported["nominal_min_interarm_distance_m"], samples=metrics["sample_count"])


@pytest.mark.parametrize("slow", [False, True], ids=["normal", "first_bringup"])
def test_compiled_relay_comparisons(slow):
    assets = fixture_assets()
    plan = plan_task(PlanTask.Request(task_toml_path=str(assets/"panda_workcell/relay_zone.toml"),
                                      skills_toml_path=str(assets/"skills/blocks_v1.toml"),
                                      arm_mode="dual", time_budget_s=30., enable_hmax=True, enable_pdb=True))
    assert plan.solved, plan.message
    start = {a: getattr(pg.State(), a) for a in ("left", "right")}
    results = {}
    for label, mode, blocked in [("fixed", "fixed", False), ("optimized", "optimized", False),
                                 ("blocked", "optimized", True)]:
        metrics = {}
        result = compile_tpg(relay_case(plan.plan_json, mode, slow, blocked, start), metrics=metrics)
        assert result.success, result.failure_reason
        results[label] = audit(result.graph, start, slow, metrics)
    profile = "first_bringup" if slow else "normal"
    write_json(Path("/workspace/out")/f"relay_{profile}.json", results)
    fixed, free, blocked = (results[k] for k in ("fixed", "optimized", "blocked"))
    np.testing.assert_allclose(fixed["pose"]["world_xyz"][:2], [0., -.30], atol=1e-8)
    assert free["pose"]["cost"] < fixed["pose"]["cost"]
    assert free["travel_rad"] < fixed["travel_rad"]
    assert np.linalg.norm(np.subtract(free["pose"]["world_xyz"][:2], blocked["pose"]["world_xyz"][:2])) > .001
    assert all(r["clearance_m"] >= 0. and r["interarm_m"] > 0. for r in results.values())
    # Freeze the previously chosen pose and verify the new obstacle actually rules it out.
    invalid = json.loads(plan.plan_json)
    invalid["task_data"]["relay_zone"].update(
        fixed_xy_m=free["pose"]["world_xyz"][:2], fixed_yaw_rad=free["pose"]["yaw_rad"])
    rejected = compile_tpg(relay_case(json.dumps(invalid), "fixed", slow, True, start))
    assert not rejected.success and "No feasible tabletop relay pose" in rejected.failure_reason
