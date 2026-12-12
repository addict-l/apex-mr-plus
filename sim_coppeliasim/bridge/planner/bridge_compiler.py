"""Compile selected bridge cases to collision-checked reference motion and temporal plan graphs."""
from __future__ import annotations
import json
import time
from copy import deepcopy
from pathlib import Path
import numpy as np
import bridge_inputs as P
import layouts as C
import reference_motion as E
import assembly_trace as frozen
from assembly_trace import RRT_SECONDS, SIDES, RealConflict, demand, matrix, parent_tpg
from bridge_motion import MAX_JOINT_SAMPLE_RAD
import trajectory_slicing
import branch_seeds
import selective_parking as select_runner
import parking_policy as PRED2
from dual_ur5e import make_pinocchio_coal_world
CASES = {
    "A1": {"layout": "L0_nominal", "mode": "mode_a", "m1": False, "m3": True,
           "m4": False, "target": P.TARGET_A1, "group": "A"},
    "A2": {"layout": "L0_nominal", "mode": "mode_b", "m1": True, "m3": False,
           "m4": False, "target": P.TARGET_A2, "group": "A"},
    "A3": {"layout": "H3_asym_stagger", "mode": "mode_a", "m1": False,
           "m3": False, "m4": False, "target": P.TARGET_A3, "group": "A"},
    "B1": {"layout": "L0_nominal", "mode": "mode_a", "m1": False, "m3": True,
           "m4": True, "target": None, "group": "B", "base_case": "A1"},
    "B2": {"layout": "L0_nominal", "mode": "mode_b", "m1": True, "m3": False,
           "m4": True, "target": None, "group": "B", "base_case": "A2"},
    "B3": {"layout": "H3_asym_stagger", "mode": "mode_a", "m1": False,
           "m3": False, "m4": True, "target": None, "group": "B",
           "base_case": "A3"},
}


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(data), ensure_ascii=False, indent=1,
                              allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
frozen.atomic_json = _atomic_json


def _install_oracle_writer():
    """Serialise frozen oracle evidence with numpy->JSON conversion only."""

    def finish(self, a, b, key, answer):
        payload = _jsonable({"left": a["id"], "right": b["id"], **answer})
        with self.journal.open("a", encoding="utf-8") as output:
            output.write(json.dumps(payload, ensure_ascii=False,
                                    allow_nan=False) + "\n")
        if key is not None:
            self.cache[key] = answer
        return answer

    frozen.RealConflict.finish = finish


def stats_snapshot(world):
    return {key: int(value) for key, value in world.stats.items()}


class BridgeTrace(E.ReferenceTrace):
    def __init__(self, world, mode, directory, actions, plan_hash, *,
                 policy="P0", w=1.0, ledger=None, m1=False, m3=False, m4=False,
                 baseline_tasks=None, **kwargs):
        super().__init__(world, mode, directory, actions, plan_hash,
                         policy=policy, w=w, ledger=ledger, **kwargs)
        self.journey = {"m1_enabled": bool(m1), "m3_enabled": bool(m3),
                        "m4_enabled": bool(m4)}
        self.m4_enabled = bool(m4)
        self.m1_enabled = bool(m1)
        self.actions_index = {row["id"]: index
                              for index, row in enumerate(actions)}
        self.m4_decisions = []
        self.m4_skips = []
        self.m1 = {"policy": select_runner.PARKING_POLICY, "skip_decisions": [],
                   "skips": [], "seed_ledger": [], "free_attempts": []}
        self.seed_map = (branch_seeds.baseline_seed_map(baseline_tasks)
                         if self.m1_enabled else {})

    # -- M4: integrate only at the frozen ReferenceTrace.compile_full() driver ---- #
    def compile_full(self, resume=False):
        return super().compile_full(resume=resume)

    def _corridor_veto(self, action):
        index = self.actions_index[action["id"]]
        nxt = self.actions[index + 1] if index + 1 < len(self.actions) else None
        if not nxt or nxt.get("kind") != "pick" or nxt.get("arm") != action.get("arm"):
            return False
        part = nxt.get("part")
        if part not in self.world.parts:
            return False
        try:
            pose = matrix(self.world.state()["parts"][part]["pose"])
            detail = self.passage.classify(action["arm"], pose)
        except Exception:  # pragma: no cover - conservative
            return True
        if detail is None:
            return False
        other = "B" if action["arm"] == "A" else "A"
        active = any((row or {}).get("owner") == other
                     for row in self.state["parts"].values())
        return bool(active)

    def free(self, side, part, goals, label, *, corridor=None):
        if not self.m1_enabled:
            return super().free(side, part, goals, label, corridor=corridor)
        seed, matched, baseline_seed = branch_seeds.paired_seed(
            self.seed_map, self.action_id, label, side)
        from bridge_motion import connect_free
        plan = connect_free(self.world, side, self.state, goals,
                            timeout_s=RRT_SECONDS, seed=seed,
                            heartbeat=lambda *a, **k: self.ping(phase=label),
                            via_qs=(self.park_q(side, "home"),
                                    self.park_q(side, "outboard")))
        method = branch_seeds.classify_free_plan(plan, side, {
            "home": self.park_q(side, "home"),
            "outboard": self.park_q(side, "outboard")})
        entry = {"action_id": self.action_id, "arm": side, "primitive": label,
                 "seed": seed, "baseline_seed": baseline_seed,
                 "matched": matched, "planner_method": method,
                 "ok": bool(plan.get("ok")), "iterations": plan.get("iterations"),
                 "wall_seconds": plan.get("wall_seconds")}
        self.m1["seed_ledger"].append(entry)
        if not plan["ok"]:
            self.m1["free_attempts"].append(entry)
            self.probes.append({"action": self.action_id, "primitive": label,
                                "result": plan})
        demand(plan["ok"], "bounded native-mesh free-space RRT failed", arm=side,
               part=part, primitive=label, native=plan, last_safe_state=self.state)
        qs = [list(q) for q in plan["q_path"]]
        if qs[0] != self.state["q"][side]:
            demand(np.max(np.abs(np.asarray(qs[0]) - self.state["q"][side])) < 1e-7,
                   "free-space certificate begins at another state", q0=qs[0])
            qs[0] = self.state["q"][side]
        demand(all(max(abs(a - b) for a, b in zip(l, r))
                   <= MAX_JOINT_SAMPLE_RAD + 1e-7 for l, r in zip(qs, qs[1:])),
               "free-space certificate exceeds 0.02 rad sampling")
        self.add(side, part, label, self.rows_for(side, qs, near=False),
                 near=False)
        if corridor is not None:
            task = self.tasks[-1]
            task["metadata"]["corridor"] = corridor
            anchor = corridor.get("yield_primitive_id")
            if anchor is not None and anchor not in task["dependencies"]:
                task["dependencies"].append(anchor)

    def place(self, action):
        part, side = action["part"], action["arm"]
        demand(frozen.part_owner(self.state, part) == side,
               "symbolic placing arm does not own the piece",
               part=part, arm=side, owner=frozen.part_owner(self.state, part))
        self.require_deck_binding(part)
        target_bottom = matrix(self.world.manifest["parts"][part]["target_bottom_m"])
        target_pose = (target_bottom @ self.world.offsets[part]
                       @ np.linalg.inv(matrix(self.state["parts"][part]["binding"])))
        column = self.enter_contact(side, part, target_pose, "approach_place")
        pos, rot = frozen.CalibratedChain.pose_error(self.world.bottom(part),
                                                     target_bottom)
        demand(pos <= 1e-5 and rot <= frozen.TCP_ORIENTATION_RAD,
               "native seating misses completed geometry", part=part,
               position_error_m=pos, orientation_error_rad=rot)
        self.switch_owner(side, part, None, "detach_at_place",
                          extra_faces=self.faces(side, part, self.axis(part, side)))
        self.jaw_path(side, part, frozen.jaw_q(self.open_width(part)),
                      "open_placed", contact_at_start=True)
        self.retreat_column(side, part, column, "retreat_open")

        index = self.actions_index[action["id"]]
        m1_decision = None
        if self.m1_enabled:
            m1_decision = select_runner.m1_skip_decision(
                self.actions, index, self.state,
                corridor_veto=self._corridor_veto(action))
            self.m1["skip_decisions"].append(m1_decision)
        held = [name for name, row in self.state["parts"].items()
                if (row or {}).get("owner") in SIDES]
        m4_decision = PRED2.m4_skip_decision(
            self.actions, index, self.state, released=True,
            retreat_open_completed=True, pending_handover=bool(held),
            support_obligations=0)
        self.m4_decisions.append(m4_decision)
        m1_skip = bool(m1_decision and m1_decision["skip"])
        m4_skip = bool(self.m4_enabled and m4_decision["skip"])
        if m1_skip or m4_skip:
            reason = "m1_selective_park" if m1_skip else "m4_final_direct_return"
            record = {"after_action": action["id"], "arm": side, "part": part,
                      "reason": reason,
                      "skipped_primitive": "post_place_park",
                      "kept_pose_q": list(self.state["q"][side]),
                      "outboard_park_q": list(self.park_q(side, "outboard")),
                      "retreat_primitive": self.tasks[-1]["id"],
                      "m4_decision": m4_decision if m4_skip else None}
            self.m4_skips.append(record)
            self.tasks[-1]["metadata"]["park_skip"] = record
            if m1_skip:
                self.m1["skips"].append(record)
        else:
            self.park(side, "outboard", "post_place_park")

    # -- reports ----------------------------------------------------------- #
    def m1_summary(self):
        matched = sum(1 for row in self.m1["seed_ledger"] if row.get("matched"))
        methods = {}
        for row in self.m1["seed_ledger"]:
            key = row.get("planner_method") or "unknown"
            methods[key] = methods.get(key, 0) + 1
        return {"policy": select_runner.PARKING_POLICY,
                "skips": self.m1["skips"],
                "skip_count": len(self.m1["skips"]),
                "skip_decisions": self.m1["skip_decisions"],
                "seed_ledger": self.m1["seed_ledger"],
                "seed_matched": matched,
                "seed_fallback": len(self.m1["seed_ledger"]) - matched,
                "free_methods": methods}

    def m4_summary(self):
        return {"enabled": self.m4_enabled, "decisions": self.m4_decisions,
                "skips": self.m4_skips, "skip_count": len(self.m4_skips)}


def build_reference_m3(reference, tasks, meta, case_dir, compiled_sha):
    out = deepcopy(reference)
    out["tasks"] = tasks
    out["m3"] = {"policy": "v3-mode-a-m0048-m0050-local", **meta,
                 "parent_reference": str(case_dir / "reference_compiled.json"),
                 "parent_reference_sha256": compiled_sha}
    committed = []
    for action in reference.get("actions_committed", []):
        row = deepcopy(action)
        row["trajectory_ids"] = [meta["mapping"].get(tid, [tid])[-1]
                                 for tid in row["trajectory_ids"]]
        committed.append(row)
    out["actions_committed"] = committed
    return out


def build_tpg(spec, reference, oracle_dir, label):
    """One frozen TPG build with a fresh Pinocchio/Coal world."""
    oracle_dir = Path(oracle_dir)
    oracle_dir.mkdir(parents=True, exist_ok=True)
    ledger = E.Ledger(label)
    world, _initial = E.make_world(None, None, spec, ledger,
                                   world_factory=make_pinocchio_coal_world)
    began = time.monotonic()
    oracle = RealConflict(world, oracle_dir, tasks=reference["tasks"])
    tpg = parent_tpg.build_tpg(reference["tasks"], oracle, max_joint_span=100.,
                               skip_ordered_pairs=True)
    wall = time.monotonic() - began
    tpg["kinematic_tpg_wall_s"] = wall
    tpg["plan_sha256"] = reference["plan_sha256"]
    tpg["counts"]["native_state_samples"] = oracle.samples
    tpg["counts"]["conservative_oracle_timeouts"] = oracle.expired
    tpg["counts"]["oracle_cache_hits"] = 0
    tpg["certificate"]["physical_rollout_required"] = True
    stats = stats_snapshot(world)
    return tpg, wall, stats, oracle


def task_schedule(tpg):
    return {row["task_id"]: row for row in tpg["nominal_task_schedule"]}


def type2_edges(tpg):
    nodes = {node["id"]: node for node in tpg["nodes"]}
    rows = []
    for edge in tpg["edges"]:
        if edge.get("type") != "type2":
            continue
        rows.append({"source_task": nodes[edge["source"]]["task_id"],
                     "target_task": nodes[edge["target"]]["task_id"],
                     "reason": edge.get("reason")})
    return rows


def connect_diagnostics(trace):
    """Recover the connect_free method of every recorded free() call."""
    home = {side: trace.park_q(side, "home") for side in SIDES}
    outboard = {side: trace.park_q(side, "outboard") for side in SIDES}
    rows = []
    for row in trace._connect_calls:
        answer = row["answer"]
        method = answer.get("method")
        side = row["side"]
        if method == "via":
            label = "via"
            for q in answer.get("q_path") or []:
                if np.max(np.abs(np.asarray(q, float) - np.asarray(home[side]))) <= 1e-7:
                    label = "via_home"
                    break
                if np.max(np.abs(np.asarray(q, float) - np.asarray(outboard[side]))) <= 1e-7:
                    label = "via_outboard"
                    break
        elif method == "direct":
            label = "direct"
        elif method == "RRTConnect":
            label = "RRTConnect"
        else:
            label = str(method)
        goal = row["goals"][0] if row.get("goals") else None
        park_target = None
        for name, table in (("home", home), ("outboard", outboard)):
            if goal is not None and np.max(np.abs(np.asarray(goal, float)
                                                  - np.asarray(table[side]))) <= 1e-7:
                park_target = name
        rows.append({"arm": side, "method": label, "park_target": park_target,
                     "ok": bool(answer.get("ok")),
                     "iterations": answer.get("iterations"),
                     "wall_seconds": answer.get("wall_seconds"),
                     "q_path_points": len(answer.get("q_path") or [])})
    return rows


def return_timings(tpg, reference):
    rows = task_schedule(tpg)
    per_arm = {}
    for task in reference["tasks"]:
        if (task.get("metadata") or {}).get("primitive") != "return_to_park":
            continue
        slot = rows.get(task["id"])
        per_arm[task["arm"]] = {"task_id": task["id"],
                                "start": slot["start"] if slot else None,
                                "end": slot["end"] if slot else None,
                                "duration": slot["duration"] if slot else None}
    return per_arm


def run_case(case_name):
    cfg = CASES[case_name]
    began = time.monotonic()
    info = P.check_inputs()
    case_dir = P.CASES / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("reference.json", "reference_compiled.json", "tpg.json",
                  "tpg_geometric.json", "case_receipt.json"):
        if (case_dir / stale).exists():
            raise RuntimeError(f"stale artefact, refuse to resume: {case_dir / stale}")
    spec = P.load_layout(cfg["layout"])
    plan, plan_hash, plan_dir = P.load_plan(cfg["layout"], cfg["mode"])
    actions = C.actions_of(plan)
    handover_sha = plan["input_sha256"] if cfg["mode"] == "mode_b" else None
    planning_inputs = frozen.locked_parking_inputs(actions)

    result = {"case": case_name, "config": cfg, "ok": False, "stage": "setup",
              "guard": info, "plan_sha256": plan_hash,
              "layout_sha256": spec["layout_sha256"],
              "action_count": len(actions),
              "has_handover": any(row["kind"] == "handover" for row in actions)}

    # ---------------------------------------------------------- compile
    ledger = E.Ledger(f"p4_{case_name}_compile")
    setup_began = time.monotonic()
    world, initial = E.make_world(None, None, spec, ledger,
                                  world_factory=make_pinocchio_coal_world)
    setup_wall = time.monotonic() - setup_began
    baseline_tasks = None
    if cfg["m1"]:
        baseline_tasks = frozen.read(P.INPUTS / "calibration" / "seed_tasks.json")
    trace = BridgeTrace(world, cfg["mode"], case_dir, actions, plan_hash,
                    policy="P0", w=1.0, ledger=ledger,
                    handover_task_sha=handover_sha, m1=cfg["m1"],
                    m3=cfg["m3"], m4=cfg["m4"],
                    baseline_tasks=baseline_tasks, **planning_inputs)
    compile_began = time.monotonic()
    with ledger.use("compile"):
        reference_compiled = trace.compile_full()
    compile_wall = time.monotonic() - compile_began
    compile_stats = stats_snapshot(world)
    m4_block = trace.m4_summary()
    m1_block = trace.m1_summary() if cfg["m1"] else None
    connect_rows = connect_diagnostics(trace)
    compiled_path = case_dir / "reference_compiled.json"
    (case_dir / "reference.json").replace(compiled_path)
    compiled_sha = P.sha256_file(compiled_path)
    del world, trace
    result.update({"compile_wall_s": compile_wall, "setup_wall_s": setup_wall,
                   "compile_stats": compile_stats,
                   "compiled_reference_sha256": compiled_sha,
                   "m4": m4_block, "m1": m1_block,
                   "connect_calls": connect_rows,
                   "stage": "compile_done"})

    # ---------------------------------------------------------- TPG
    reference_out = reference_compiled
    tpg_geometric = None
    if cfg["m3"]:
        # geometric (unsliced) TPG first: prove the key conflict edge exists
        tpg_geometric, geo_wall, geo_stats, _oracle = build_tpg(
            spec, reference_compiled, case_dir / "oracle_geometric",
            f"p4_{case_name}_geo")
        P.write_json(case_dir / "tpg_geometric.json", tpg_geometric)
        tasks, meta = trajectory_slicing.split_tasks(reference_compiled, 1, 13, local=True)
        reference_out = build_reference_m3(reference_compiled, tasks, meta,
                                           case_dir, compiled_sha)
        result["m3"] = {"k_exit": 1, "k_enter": 13, "local": True,
                        "task_count": len(tasks),
                        "mapping": meta["mapping"],
                        "task_order": meta["task_order"]}
        result["tpg_geometric"] = {"wall_s": geo_wall, "stats": geo_stats,
                                   "makespan": tpg_geometric["nominal_makespan"],
                                   "counts": tpg_geometric["counts"]}
        ref_path = case_dir / "reference.json"
        P.write_json(ref_path, reference_out)
        result["reference_sha256"] = P.sha256_file(ref_path)
        result["reference_m3_meta"] = reference_out.get("m3")
        tpg, tpg_wall, tpg_stats, _ = build_tpg(
            spec, reference_out, case_dir / "oracle_m3", f"p4_{case_name}_m3")
        key_edges = [row for row in type2_edges(tpg_geometric)
                     if row["source_task"] == "m0048_s1"
                     and row["target_task"] == "m0050_s1"]
        key_edges_all = []
        nodes = {node["id"]: node for node in tpg_geometric["nodes"]}
        for edge in tpg_geometric["edges"]:
            if (nodes[edge["source"]]["task_id"] == "m0048_s1"
                    and nodes[edge["target"]]["task_id"] == "m0050_s1"):
                key_edges_all.append({"type": edge.get("type"),
                                      "reason": edge.get("reason")})
        result["m3"]["key_edge_m0048_s1_m0050_s1"] = {
            "present": bool(key_edges_all), "edges": key_edges_all}
        result["m3"]["split_metrics"] = trajectory_slicing.split_metrics(tpg)
    else:
        ref_path = case_dir / "reference.json"
        P.write_json(ref_path, reference_out)
        result["reference_sha256"] = P.sha256_file(ref_path)
        tpg, tpg_wall, tpg_stats, _ = build_tpg(
            spec, reference_out, case_dir / "oracle", f"p4_{case_name}")

    P.write_json(case_dir / "tpg.json", tpg)
    result["tpg_sha256"] = P.sha256_file(case_dir / "tpg.json")
    result["tpg_wall_s"] = tpg_wall
    result["tpg_stats"] = tpg_stats
    result["makespan"] = float(tpg["nominal_makespan"])
    result["reference_makespan"] = tpg.get("reference_makespan")
    result["compile_plus_tpg_wall_s"] = compile_wall + tpg_wall
    result["counts"] = tpg["counts"]
    result["type2_edges"] = type2_edges(tpg)
    result["return_timings"] = return_timings(tpg, reference_out)
    primitive_counts = {}
    for task in reference_out["tasks"]:
        key = (task.get("metadata") or {}).get("primitive") or "task"
        primitive_counts[key] = primitive_counts.get(key, 0) + 1
    result["primitive_counts"] = primitive_counts
    if cfg["target"] is not None:
        delta = result["makespan"] - cfg["target"]
        result["time_gate"] = {"target": cfg["target"], "delta": delta,
                               "abs_delta": abs(delta),
                               "tolerance": P.REPRO_TOL_S,
                               "passed": abs(delta) <= P.REPRO_TOL_S}
    if cfg["m3"]:
        corridor = trajectory_slicing.corridor_dag_evidence_m3(reference_out, tpg)
    else:
        corridor = frozen.corridor_dag_evidence(reference_out, tpg, cfg["mode"])
    result["corridor_dag"] = corridor

    # candidate payload consumed by the independent native judge
    candidate_dir = P.CANDIDATES / case_name
    candidate_dir.mkdir(parents=True, exist_ok=True)
    P.write_json(candidate_dir / "reference.json", reference_out)
    P.write_json(candidate_dir / "tpg.json", tpg)
    result["candidate"] = {
        "dir": str(candidate_dir),
        "reference": str(candidate_dir / "reference.json"),
        "reference_sha256": P.sha256_file(candidate_dir / "reference.json"),
        "tpg": str(candidate_dir / "tpg.json"),
        "tpg_sha256": P.sha256_file(candidate_dir / "tpg.json"),
        "scene_sha256": _compiled_scene_sha(reference_compiled),
        "plan_sha256": plan_hash}
    result["ok"] = True
    result["stage"] = "tpg_done"
    result["wall_s"] = time.monotonic() - began
    P.write_json(case_dir / "case_receipt.json", result)
    return result


def _compiled_scene_sha(reference):
    value = reference.get("scene_sha256")
    if value:
        return value
    manifest = P.read_json(P.SCENE_MANIFEST)
    return manifest["scene_sha256"]


# All trajectory writers use the same NumPy-safe encoder.
frozen.atomic_json = _atomic_json
_install_oracle_writer()
