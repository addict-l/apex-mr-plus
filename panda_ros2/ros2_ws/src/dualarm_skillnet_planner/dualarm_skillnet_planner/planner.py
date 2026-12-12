"""ROS service adapters for initial and recovery planning."""

import json
import math
from pathlib import Path
from time import monotonic

import rclpy
from rclpy.node import Node
from dualarm_interfaces.srv import PlanTask, ReplanFromState
from skillnet.core.library import load_library
from skillnet.domains.blocks import DERIVED_BASIS, problem_from_data, tomllib
from skillnet.pipeline import run
from skillnet.report import plan_to_dict

from .recovery import install_state, recovery_inputs


def _plan(request, response, recovery):
    try:
        budget = request.time_budget_s
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("time budget must be finite and nonnegative")
        if budget == 0:
            response.status = "budget"
            response.message = "time budget exhausted"
            return response
        deadline = monotonic() + budget
        task_path = Path(request.task_toml_path).resolve(strict=True)
        skill_path = Path(request.skills_toml_path).resolve(strict=True)
        with task_path.open("rb") as f:
            task = tomllib.load(f)
        if "blocks_catalog" in task:
            catalog = (task_path.parent / task["blocks_catalog"]).resolve(strict=True)
            if not catalog.is_file():
                raise ValueError(f"invalid workpiece catalog: {catalog}")
        else:
            catalog = skill_path.with_name("blocks_catalog.toml")
        if recovery:
            facts, mode, details = recovery_inputs(request, task)
        else:
            mode = request.arm_mode
        if mode not in {"single", "dual"} or "A" not in task["arms"] or set(task["arms"]) - {"A", "B"}:
            raise ValueError("invalid arm_mode or Panda arm identifiers")
        if mode == "single":
            task["arms"] = ["A"]
            task["arm"] = [arm for arm in task["arm"] if arm["id"] == "A"]
        library = load_library(skill_path, derived_basis=DERIVED_BASIS)
        problem = problem_from_data(task, library)
        cuts, version = install_state(request, problem, facts, details) if recovery else (set(), "v1")
        enable_hmax = recovery or request.enable_hmax
        enable_pdb = recovery or request.enable_pdb
        result = run(problem, deadline=deadline, initial_cuts=cuts,
                     enable_hmax=enable_hmax, enable_pdb=enable_pdb)
        plan = plan_to_dict(result)
        plan.update(task_data=task, task_toml_path=str(task_path), skills_toml_path=str(skill_path),
                    initial_facts=sorted(map(str, problem.initial)), arm_mode=mode,
                    goal_conditions=[dict(fact=str(c.fact),negated=c.negated) for c in problem.goal],
                    path_version=version, enable_hmax=enable_hmax, enable_pdb=enable_pdb,
                    task_graph=result.graph.to_json() if result.graph else None)
        if catalog.is_file():
            plan["blocks_catalog_path"] = str(catalog)
        if recovery:
            plan["cuts"] = [json.loads(t) for t in request.cuts_json]
            plan["capability_overrides"] = [json.loads(t) for t in request.capability_overrides_json]
        steps = sorted(result.schedule.steps, key=lambda s: s.start)
        for i, (entry, step) in enumerate(zip(plan["schedule"], steps)):
            entry.update(step_id=f"step_{i}", args=list(step.action.args))
        response.plan_json = json.dumps(plan, ensure_ascii=False, allow_nan=False)
        response.status = result.status
        response.solved = result.status == "solved"
        response.estimated_cost_s = result.schedule.makespan
        if not recovery:
            response.expanded_states = result.schedule.expanded
        response.message = result.status
    except (ValueError, KeyError, OSError, TypeError, IndexError) as error:
        response.status = "unknown"
        response.message = str(error)
    return response


def plan_task(request, response=None):
    return _plan(request, PlanTask.Response() if response is None else response, False)


def replan_from_state(request, response=None):
    return _plan(request, ReplanFromState.Response() if response is None else response, True)


class PlannerNode(Node):
    def __init__(self):
        super().__init__("skillnet_planner")
        self.create_service(PlanTask, "/plan_task", plan_task)
        self.create_service(ReplanFromState, "/replan_from_state", replan_from_state)


def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
