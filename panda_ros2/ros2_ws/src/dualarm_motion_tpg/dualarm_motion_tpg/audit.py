"""Export complete compiler output for the independent FCI gate."""
import argparse
import json
import os
import tempfile
import time
from collections import defaultdict
from graphlib import TopologicalSorter
from pathlib import Path

import panda_geometry
from ament_index_python.packages import get_package_share_directory

from dualarm_interfaces.srv import CompileTpg, PlanTask


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False, separators=(",", ":"))
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def export_graph(graph, mode, first_bringup, start, contexts=None):
    model_dir = Path(get_package_share_directory("dualarm_geometry_cpp")) / "models"
    geometry = panda_geometry.Geometry(str(model_dir / f"{mode}.urdf"), str(model_dir / f"{mode}.srdf"))
    state = panda_geometry.State()
    for side, joints in start.items():
        setattr(state, side, list(joints))
    nodes = {node.node_id: node for node in graph.nodes}
    if not nodes or len(nodes) != len(graph.nodes):
        raise ValueError("Missing or duplicate nodes in compiled graph")
    frozen = set(graph.completed_node_ids)
    order = TopologicalSorter()
    parents = defaultdict(list)
    for name in nodes:
        order.add(name)
    for edge in graph.edges:
        if edge.to_node_id not in nodes or edge.from_node_id not in (nodes.keys() | frozen):
            raise ValueError(f"Dangling edge {edge.from_node_id} -> {edge.to_node_id}")
        if edge.from_node_id not in frozen:
            order.add(edge.to_node_id, edge.from_node_id)
            parents[edge.to_node_id].append(edge.from_node_id)
    output = []
    finish = {}
    samples = defaultdict(dict)
    jaw_updates = defaultdict(dict)
    ordered_names = [name for name in order.static_order() if name not in frozen]
    for name in ordered_names:
        node = nodes[name]
        arm = node.arm_id
        points = node.trajectory.points
        expected = [f"{arm}_panda_joint{i}" for i in range(1, 8)]
        if arm not in start or list(node.trajectory.joint_names) != expected or len(points) < 2:
            raise ValueError(f"Invalid trajectory for {name}")
        record = {
            "trajectory_id": name, "arm_id": arm,
            "profile": "first_bringup" if first_bringup else "normal",
            "start_q": list(getattr(state, arm)), "points": [], "tcp_positions": [],
        }
        first_tick = max((finish[p] for p in parents[name]), default=0)
        for sample in points:
            stamp = sample.time_from_start
            q = list(sample.positions)
            record["points"].append({
                "time_from_start": stamp.sec + stamp.nanosec * 1e-9, "positions": q,
                "velocities": list(sample.velocities), "accelerations": list(sample.accelerations),
            })
            setattr(state, arm, q)
            record["tcp_positions"].append(geometry.fk(arm, state)[:3, 3].tolist())
            if mode == "dual" and contexts is not None:
                tick, remainder = divmod(stamp.sec * 10**9 + stamp.nanosec, 10**7)
                if remainder:
                    raise ValueError(f"{name}: expected compiler's 100 Hz sampling grid")
                samples[first_tick + tick][arm] = q
        last_stamp = points[-1].time_from_start
        finish[name] = first_tick + (last_stamp.sec * 10**9 + last_stamp.nanosec) // 10**7
        if contexts is not None and node.gripper_target_width >= 0:
            jaw_updates[finish[name]][arm] = contexts[name]["end_finger_position"]
        output.append(record)
    result = {"plan_id": graph.plan_id, "revision": graph.revision, "trajectories": output}
    if samples:
        for arm, joints in start.items():
            setattr(state, arm, list(joints))
        for arm, opening in contexts[ordered_names[0]]["finger_positions"].items():
            setattr(state, arm + "_finger", opening)
        minimum = float("inf")
        for tick in sorted(samples):
            for arm, joints in samples[tick].items():
                setattr(state, arm, joints)
            minimum = min(minimum, geometry.interarm_distance(state))
            if tick in jaw_updates:
                for arm, opening in jaw_updates[tick].items():
                    setattr(state, arm + "_finger", opening)
                minimum = min(minimum, geometry.interarm_distance(state))
        if minimum <= 0:
            raise ValueError("Nominal dual-arm schedule contains an inter-arm collision")
        result["nominal_min_interarm_distance_m"] = minimum
    return result


CASES = {"single_pick_place": "single", "handover": "dual", "tower": "dual", "cantilever": "dual"}


def fixture_assets():
    return Path(get_package_share_directory("dualarm_skillnet_planner")) / "assets"


def main():
    from dualarm_skillnet_planner.planner import plan_task
    from .compiler import compile_tpg

    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, default=fixture_assets())
    parser.add_argument("--output", type=Path, default=Path("out/m3_trajectories"))
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--profile", choices=("normal", "first_bringup"), action="append")
    args = parser.parse_args()
    for label in args.case or CASES:
        mode = CASES[label]
        req = PlanTask.Request()
        req.task_toml_path = str((args.assets / "panda_workcell" / f"{label}.toml").resolve())
        req.skills_toml_path = str((args.assets / "skills/blocks_v1.toml").resolve())
        req.arm_mode = mode
        req.time_budget_s = 30.0
        req.enable_hmax = True
        req.enable_pdb = True
        t0 = time.monotonic()
        plan = plan_task(req)
        if not plan.solved:
            raise RuntimeError(f"{label} plan: {plan.status} {plan.message}")
        planning_wall_s = time.monotonic() - t0
        print(f"{label} planning_wall_s={planning_wall_s:.3f}", flush=True)
        for profile in args.profile or ("normal", "first_bringup"):
            request = CompileTpg.Request()
            request.arm_mode = mode
            request.plan_json = plan.plan_json
            request.first_bringup = profile == "first_bringup"
            start = {"left": panda_geometry.State().left}
            request.current_left_q = start["left"]
            if mode == "dual":
                start["right"] = panda_geometry.State().right
                request.current_right_q = start["right"]
            metrics = {}
            response = compile_tpg(request, metrics=metrics)
            if not response.success:
                raise RuntimeError(f"{label} {profile} {response.failure_step_id}: {response.failure_reason}")
            result = export_graph(response.graph, mode, request.first_bringup, start, metrics["node_contexts"])
            result["task"] = label
            result["planning_wall_s"] = planning_wall_s
            result["compile_time_ms"] = response.compile_time_ms
            result["geometry_audit"] = metrics
            write_json(args.output / f"{label}_{profile}.json", result)
            print(f"{label} {profile} nodes={len(result['trajectories'])} compile_ms={response.compile_time_ms:.1f}", flush=True)
