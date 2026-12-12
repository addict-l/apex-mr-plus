"""Split selected motion primitives at certified samples and preserve temporal dependencies."""
from __future__ import annotations
import json
from copy import deepcopy
SLICE_A = "m0048"
SLICE_B = "m0050"
BASELINE_MAKESPAN = 38.40866022333396


def demand(condition, message, **detail):
    if not condition:
        raise RuntimeError(json.dumps({"message": message, **detail},
                                      ensure_ascii=False, default=float))


def _cut_state(state, sample):
    out = deepcopy(state)
    out.pop("expected_tcp", None)
    out.pop("tcp_targets", None)
    q = out.get("q")
    if q is not None:
        out["q"] = {side: list(value) for side, value in q.items()}
        out["jaw"] = dict(out["jaw"])
    return out


def _substate(base_state, side, sample):
    out = _cut_state(base_state, sample)
    out["q"][side] = list(sample["q"])
    out["jaw"][side] = float(sample["jaw"])
    out["faces"] = deepcopy(sample.get("faces") or [])
    out["allow"] = []
    out["measure_distance"] = bool(sample.get("measure_distance"))
    return out


def slice_task(task, k, name):
    """Slice one transit task at sample ``k`` (shared cut sample, time rebased)."""
    meta = task["metadata"]
    times = meta["times"]
    samples = meta["samples"]
    demand(1 <= k <= len(times) - 2, "cut sample is not interior",
           task=task["id"], k=k, n=len(times))
    q_path = task["q_path"]
    demand(len(q_path) == len(samples), "q_path and samples differ", task=task["id"])
    side = task["arm"]
    offset = times[0]
    rows = []
    for start, end, suffix in ((0, k, "s0"), (k, len(times) - 1, "s1")):
        piece = deepcopy(task)
        piece["id"] = name + "_" + suffix
        piece["q_path"] = [list(q) for q in q_path[start:end + 1]]
        pmeta = deepcopy(meta)
        # Task-level semantics belong to the piece that owns the boundary:
        # an inbound corridor yield describes the first piece, an outboard
        # parking target is only reached by the last piece.
        if suffix == "s0":
            pmeta.pop("parking", None)
        else:
            pmeta.pop("corridor", None)
        pmeta["times"] = [float(value) - float(times[start])
                         for value in times[start:end + 1]]
        pmeta["samples"] = deepcopy(samples[start:end + 1])
        pmeta["duration"] = pmeta["times"][-1]
        pmeta["parent_task_id"] = task["id"]
        pmeta["parent_sample_start"] = int(start)
        pmeta["parent_sample_end"] = int(end)
        pmeta["parent_time_offset_s"] = float(times[start] - offset)
        pmeta["slice"] = suffix
        pmeta["state_before"] = _substate(meta["state_before"], side,
                                          samples[start])
        pmeta["state_after"] = _substate(meta["state_after"], side,
                                         samples[end])
        pmeta["jaw_width_start_m"] = (0.006 + 2 * samples[start]["jaw"])
        pmeta["jaw_width_end_m"] = (0.006 + 2 * samples[end]["jaw"])
        piece["metadata"] = pmeta
        piece["duration"] = float(pmeta["duration"])
        rows.append(piece)
    demand(abs(rows[0]["duration"] + rows[1]["duration"] - float(task["duration"])) < 1e-12,
           "slice durations do not add up", task=task["id"])
    demand(rows[0]["q_path"][-1] == rows[1]["q_path"][0],
           "shared cut sample was duplicated or altered", task=task["id"])
    return rows


def _remap_dependency(dependency, out_kind):
    if dependency == SLICE_A:
        return SLICE_A + "_s1"
    if dependency == SLICE_B:
        return SLICE_B + "_s1"
    return dependency


def split_tasks(reference, k_exit, k_enter, *, local):
    """Return (tasks, metadata) with 112 tasks; ``local`` selects the M3 edge."""
    tasks = []
    mapping = {}
    order = []
    sources = reference["tasks"]
    for task in sources:
        if task["id"] == SLICE_A:
            pieces = slice_task(task, k_exit, "m0048")
            tasks.extend(pieces)
            mapping[task["id"]] = [piece["id"] for piece in pieces]
        elif task["id"] == SLICE_B:
            pieces = slice_task(task, k_enter, "m0050")
            tasks.extend(pieces)
            mapping[task["id"]] = [piece["id"] for piece in pieces]
        else:
            tasks.append(deepcopy(task))
            mapping[task["id"]] = [task["id"]]
    # dependencies: incoming edges to a slice map to its first piece, outgoing
    # edges from it map to its last piece; the original blocking edge
    # m0048 -> m0050 becomes the local credential edge m0048_s0 -> m0050_s1.
    for task in tasks:
        if task["id"] in ("m0048_s0", "m0048_s1", "m0050_s0", "m0050_s1"):
            continue
        task["dependencies"] = [_remap_dependency(dep, "out")
                                for dep in task.get("dependencies", [])]
    keep_edge = {"m0048_s0": ["m0047"], "m0048_s1": ["m0048_s0"],
                 "m0050_s0": ["m0049", "m0048_s1"], "m0050_s1": ["m0050_s0"]}
    local_edge = {"m0048_s0": ["m0047"], "m0048_s1": ["m0048_s0"],
                  "m0050_s0": ["m0049"], "m0050_s1": ["m0050_s0", "m0048_s0"]}
    table = local_edge if local else keep_edge
    for task in tasks:
        if task["id"] in table:
            task["dependencies"] = list(table[task["id"]])
    # sequential reference_order in the sliced order
    for index, task in enumerate(tasks):
        task["reference_order"] = float(index)
        task["input_index"] = index
    meta = {
        "k_exit": k_exit, "k_enter": k_enter, "local": bool(local),
        "task_count": len(tasks),
        "task_order": [task["id"] for task in tasks],
        "mapping": mapping,
        "m0048_s1_end_q": list(tasks[[t["id"] for t in tasks].index("m0048_s1")]["q_path"][-1]),
        "m0050_s1_end_q": list(tasks[[t["id"] for t in tasks].index("m0050_s1")]["q_path"][-1]),
    }
    return tasks, meta


def task_rows(tpg):
    return {row["task_id"]: row for row in tpg["nominal_task_schedule"]}


def split_metrics(tpg):
    rows = task_rows(tpg)
    a2 = rows["m0048_s0"]
    a1 = rows["m0048_s1"]
    b0 = rows["m0050_s0"]
    b1 = rows["m0050_s1"]
    b_prep = rows["m0049"]
    return {"makespan": tpg["nominal_makespan"],
            "delta_makespan": tpg["nominal_makespan"] - BASELINE_MAKESPAN,
            "m0048_s0": a2, "m0048_s1": a1, "m0050_s0": b0, "m0050_s1": b1,
            "m0050_start_wait": b0["start"] - b_prep["end"],
            "cut_wait": b1["start"] - b0["end"],
            "m0050_finish": b1["end"],
            "m0048_finish": a1["end"],
            "overlap_m0048_s1_b0050_s0": (max(0.0, min(a1["end"], b0["end"])
                                              - max(a1["start"], b0["start"]))),
            "b_start": b0["start"], "b_end": b1["end"], "a_start": a2["start"],
            "a_end": a1["end"]}


def corridor_dag_evidence_m3(reference, tpg):
    tasks = {task["id"]: task for task in reference["tasks"]}
    nodes = {node["id"]: node["task_id"] for node in tpg["nodes"]}
    actual = {(nodes[edge["source"]], nodes[edge["target"]])
              for edge in tpg["edges"]
              if edge["reason"] == "task_dependency"}
    verified = []
    local_credential = None
    for target in tasks.values():
        detail = (target["metadata"] or {}).get("corridor")
        if not detail:
            continue
        anchor = detail.get("yield_primitive_id")
        if anchor is None:
            continue
        target_id = target["id"]
        if target_id.startswith("m0050_"):
            # M3 local credential: A's prefix releases B's suffix.
            source_id = "m0048_s0"
            sink_id = "m0050_s1"
            source = tasks[source_id]
            sink = tasks[sink_id]
            demand(target_id == "m0050_s0", "unexpected sliced corridor target",
                   target=target_id)
            source_samples = source["q_path"]
            sink_before = sink["metadata"]["state_before"]["q"]["B"]
            demand((source_id, sink_id) in actual,
                   "local M3 credential edge is missing",
                   source=source_id, target=sink_id)
            demand(source["metadata"]["parent_task_id"] == "m0048"
                   and sink["metadata"]["parent_task_id"] == "m0050",
                   "local credential does not connect the sliced primitives")
            local_credential = {
                "source_primitive": source_id, "target_primitive": sink_id,
                "source_arm": source["arm"], "target_arm": sink["arm"],
                "kind": "m3_local_credential",
                "source_end_q": list(source_samples[-1]),
                "target_state_before_source_q": list(
                    sink["metadata"]["state_before"]["q"]["B"]),
                "source_end_is_standard_outboard": False,
                "replaced_original_edge": ["m0048_s1", "m0050_s0"],
                "release_precedes_full_outboard": True,
            }
            verified.append({**local_credential,
                             "target_primitive": target_id})
            continue
        # unchanged corridor dependencies: frozen semantics, sliced ids allowed
        source = tasks.get(anchor)
        demand(source is not None and source["arm"] != target["arm"],
               "corridor anchor missing or same arm", target=target_id, anchor=anchor)
        demand(anchor in target["dependencies"] and (anchor, target_id) in actual,
               "corridor Type-2 edge missing", target=target_id, anchor=anchor)
        parking = (source["metadata"] or {}).get("parking") or {}
        if parking.get("target") == "outboard":
            calibrated = reference["park_policy"]["outboard_park_q"][source["arm"]]
            demand(max(abs(a - b) for a, b in zip(source["q_path"][-1],
                                                 calibrated)) <= 1e-6,
                   "corridor anchor does not end at the calibrated outboard pose",
                   target=target_id, anchor=anchor)
        verified.append({"source_primitive": anchor, "target_primitive": target_id,
                         "source_arm": source["arm"], "target_arm": target["arm"],
                         "kind": detail["kind"],
                         "release_precedes_full_outboard": False})
    demand(local_credential is not None,
           "M3 local corridor credential was not produced")
    for required in (("m0048_s1", "m0061"), ("m0060", "m0062"),
                     ("m0048_s1", "m0091")):
        demand(required in actual,
               "required downstream release edge is missing", edge=list(required))
    demand(tpg.get("graph_acyclic") is True, "sliced TPG is cyclic")
    return {"acyclic": True, "verified_type2": verified,
            "local_credential": local_credential,
            "required_release_edges": [list(pair) for pair in
                                       (("m0048_s1", "m0061"),
                                        ("m0060", "m0062"),
                                        ("m0048_s1", "m0091"))],
            "directions": [["A", "B"], ["B", "A"]],
            "m0061_audit": m0061_audit(reference),
            "waiting_pose_collision_check": "independent synchronous replay required"}


def m0061_audit(reference):
    task = next(task for task in reference["tasks"] if task["id"] == "m0061")
    meta = task["metadata"]
    samples = meta["samples"]
    same_q = all(max(abs(a - b) for a, b in zip(samples[0]["q"], row["q"])) < 1e-12
                 for row in samples[1:])
    jaw = [row["jaw"] for row in samples]
    return {"task": "m0061", "arm": task["arm"],
            "primitive": meta["primitive"],
            "sample_count": len(samples),
            "duration": float(task["duration"]),
            "q_constant": bool(same_q),
            "jaw_constant_m": bool(max(jaw) - min(jaw) < 1e-12),
            "jaw_coordinate": float(jaw[0]),
            "no_extra_serial_edge_added": True,
            "reason": "2-sample A-arm jaw prepare with identical joints; no new serial edge"}
