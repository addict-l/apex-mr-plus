"""Compile the original metre-scale assets and require explicit fixture diagnostics."""

from pathlib import Path

from dualarm_interfaces.srv import CompileTpg, PlanTask
from dualarm_skillnet_planner.planner import plan_task
from dualarm_motion_tpg.compiler import compile_tpg
import panda_geometry
import pytest


@pytest.mark.parametrize("name,mode,diagnostics", [
    ("s1_nearest_arm", "single", ["red", "140.0 mm", "80 mm"]),
    ("s2_tower", "dual", ["b2", "76.0 mm", "t1->t2 layer spacing 30.0 mm"]),
])
def test_original_catalog_requires_compatible_fixture(name, mode, diagnostics):
    assets = Path(__file__).resolve().parents[4] / "assets"
    plan = plan_task(PlanTask.Request(
        task_toml_path=str(assets / "tasks" / f"{name}.toml"),
        skills_toml_path=str(assets / "skills" / "blocks_v1.toml"),
        arm_mode=mode, time_budget_s=45., enable_hmax=True, enable_pdb=True))
    assert plan.solved, plan.message
    measured = panda_geometry.State()
    response = compile_tpg(CompileTpg.Request(
        plan_json=plan.plan_json, arm_mode=mode, current_left_q=measured.left,
        current_right_q=measured.right if mode == "dual" else []))
    assert not response.success
    assert response.failure_step_id
    for diagnostic in diagnostics:
        assert diagnostic in response.failure_reason
    assert len(response.graph.nodes) == len(response.graph.edges) == 0
