"""Exercise the ROS request adapters with the repository's canonical task/skill TOMLs."""

import json
from pathlib import Path

import pytest
from dualarm_interfaces.srv import PlanTask, ReplanFromState
from dualarm_skillnet_planner.planner import plan_task, replan_from_state
from skillnet.planning import heuristic


ASSETS = Path(__file__).resolve().parents[4] / "assets"


def request(mode="dual", task="s1_nearest_arm"):
    return PlanTask.Request(
        task_toml_path=str(ASSETS / "tasks" / (task + ".toml")),
        skills_toml_path=str(ASSETS / "skills/blocks_v1.toml"),
        arm_mode=mode, time_budget_s=10., enable_hmax=True, enable_pdb=True)


def measured():
    base = request()
    result = plan_task(base)
    assert result.solved, result.message
    plan = json.loads(result.plan_json)
    req = ReplanFromState.Request(task_toml_path=base.task_toml_path,
                                  skills_toml_path=base.skills_toml_path, time_budget_s=10.)
    req.current_state.facts = plan["initial_facts"]
    req.current_state.structural_stable = True
    return req, plan


@pytest.mark.parametrize("hmax,pdb", [(False, False), (True, False), (False, True), (True, True)])
def test_selectable_bounds_and_single_arm_schedule(hmax, pdb, monkeypatch):
    def disabled(*args, **kwargs):
        pytest.fail("a disabled bound was constructed")
    if not hmax:
        monkeypatch.setattr(heuristic, "HMaxBound", disabled)
    if not pdb:
        monkeypatch.setattr(heuristic, "PatternDatabase", disabled)
    req = request("single")
    req.enable_hmax, req.enable_pdb = hmax, pdb
    res = plan_task(req)
    assert res.solved and res.expanded_states > 0, res.message
    plan = json.loads(res.plan_json)
    assert Path(plan["blocks_catalog_path"]) == ASSETS / "skills/blocks_catalog.toml"
    assert plan["status"] == "solved" and plan["task_data"]["arms"] == ["A"]
    assert [(e["skill"], e["arms"]) for e in plan["schedule"]] == [("pick", ["A"]), ("place", ["A"])]
    assert plan["schedule"][0]["args"] == ["A", "red", "stock_c"]
    assert plan["task_graph"]["edges"]


def test_handover_requires_second_arm():
    assert plan_task(request("single", "s1_reach_handover")).status == "no_plan"
    res = plan_task(request("dual", "s1_reach_handover"))
    assert res.solved, res.message
    assert {a for row in json.loads(res.plan_json)["schedule"] for a in row["arms"]} == {"A", "B"}


def test_exact_cut_state_and_version():
    req, plan = measured()
    original = plan["schedule"][0]
    row = {"state": original["state_before"], "action": original["action"], "path_version": "v1"}
    req.cuts_json = [json.dumps(row)]
    def first():
        res = replan_from_state(req)
        assert res.solved, res.message
        return json.loads(res.plan_json)["schedule"][0]["action"]
    assert first() != original["action"]
    req.fault.detail_json = '{"path_version":"v2"}'
    assert first() == original["action"]
    req.fault.detail_json = '{}'
    row["state"] = [s for s in row["state"] if s != "free(B)"]
    req.cuts_json = [json.dumps(row)]
    assert first() == original["action"]


def test_measured_dynamic_location_capability_and_speed():
    req, _ = measured()
    req.current_state.dynamic_locations = ["dyn_bin:-0.12,-0.04,0.00,0.4"]
    req.current_state.facts = [f for f in req.current_state.facts if f != "at(red, stock_c)"]
    req.current_state.facts.extend(["at(red, dyn_bin)", "empty(stock_c)"])
    evidence = {"fact": "reach(B, dyn_bin)", "status": "VALID"}
    req.capability_overrides_json = [json.dumps(evidence)]
    req.fault.kind = req.fault.KIND_SPEED_DEGRADED
    req.fault.arm_id = "right"
    req.fault.detail_json = '{"speed_scale":0.5}'
    res = replan_from_state(req)
    assert res.solved, res.message
    plan = json.loads(res.plan_json)
    assert plan["schedule"][0]["action"] == "pick(B, red, dyn_bin)"
    assert plan["task_data"]["location"][-1]["yaw"] == 0.4
    assert next(r for r in plan["task_data"]["arm"] if r["id"] == "B")["speed"] == 0.125
    req.capability_overrides_json = [json.dumps(dict(evidence, status="UNKNOWN"))]
    assert replan_from_state(req).status == "unknown"


def test_budget_and_inconsistent_measurement():
    req = request()
    req.time_budget_s = 0.
    assert plan_task(req).status == "budget"
    rec, _ = measured()
    rec.current_state.facts.append("held(A, red)")
    res = replan_from_state(rec)
    assert not res.solved and "occupancy" in res.message
