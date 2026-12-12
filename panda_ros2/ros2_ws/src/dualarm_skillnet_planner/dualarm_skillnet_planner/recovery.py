"""Translate a complete estimator snapshot into a SkillNet problem and scoped cuts."""

from collections import Counter
import json
import math

from skillnet.core.engine import Engine
from skillnet.core.logic import Fact, parse_fact


def json_record(text):
    row = json.loads(text)
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    return row


def location_row(text):
    if text.lstrip().startswith("{"):
        row = json_record(text)
        identifier, xyz, yaw = row["id"], row["pos"], row.get("yaw", 0)
    else:
        identifier, coordinates = text.split(":", 1)
        x, y, z, yaw = map(float, coordinates.split(","))
        xyz = [x, y, z]
    if not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
        raise ValueError("invalid dynamic location yaw")
    return {"id": identifier, "kind": "buffer", "pos": xyz, "yaw": yaw}


def recovery_inputs(request, data):
    state = request.current_state
    if not state.structural_stable:
        raise ValueError("measured structure is unstable")
    facts = frozenset(parse_fact(text) for text in state.facts)
    arm_set = {f.args[0] for f in facts if f.predicate == "arm_at" and len(f.args) == 2}
    mode = {frozenset({"A"}): "single", frozenset({"A", "B"}): "dual"}.get(frozenset(arm_set))
    if not mode:
        raise ValueError("state requires arm_at for each active arm")
    data.setdefault("location", []).extend(location_row(t) for t in state.dynamic_locations)
    detail = json_record(request.fault.detail_json or "{}")
    if "speed_scales" in detail:
        scales = detail["speed_scales"]
        if not isinstance(scales, dict):
            raise ValueError("invalid observed speed limits")
        for side, scale in scales.items():
            arm = {"left": "A", "right": "B"}[side]
            if arm not in arm_set or not isinstance(scale,(int,float)) or not 0 < scale <= 1:
                raise ValueError("invalid observed speed limit")
            for row in data["arm"]:
                if row["id"] == arm:
                    row["speed"] *= scale
    elif request.fault.kind == request.fault.KIND_SPEED_DEGRADED:
        scale = detail["speed_scale"]
        arm = {"left": "A", "right": "B"}[request.fault.arm_id]
        if arm not in arm_set or not isinstance(scale, (int, float)) or not 0 < scale <= 1:
            raise ValueError("invalid speed degradation")
        for row in data["arm"]:
            if row["id"] == arm:
                row["speed"] *= scale
    return facts, mode, detail


def install_state(request, problem, facts, detail):
    engine = Engine(problem)
    dynamic = engine.dynamic_predicates
    vocabulary = set(problem.initial)
    for action in engine.actions.values():
        vocabulary.update(action.add)
        vocabulary.update(action.delete)
        vocabulary.update(c.fact for c in action.pre if c.fact.predicate in dynamic)
    vocabulary.update(Fact("arm_at", (a, p)) for a in problem.objects["arm"] for p in problem.hooks.positions)
    if not facts <= vocabulary:
        raise ValueError(f"unrecognized dynamic state facts: {sorted(map(str, facts - vocabulary))}")
    arm_locations = Counter(f.args[0] for f in facts if f.predicate == "arm_at")
    if any(arm_locations[a] != 1 for a in problem.objects["arm"]):
        raise ValueError("state requires exactly one location per arm")
    owners = Counter()
    blocks = Counter()
    occupied = set()
    for f in facts:
        if f.predicate in {"free", "supporting", "held"}:
            owners[f.args[0]] += 1
        if f.predicate == "coheld":
            owners.update(f.args[:2])
        if f.predicate in {"held", "coheld"}:
            blocks[f.args[-1]] += 1
        if f.predicate in {"at", "installed"}:
            blocks[f.args[0]] += 1
            if f.args[1] in occupied or Fact("empty", (f.args[1],)) in facts:
                raise ValueError("conflicting placements")
            occupied.add(f.args[1])
    if any(owners[a] != 1 for a in problem.objects["arm"]):
        raise ValueError("inconsistent arm occupancy")
    if any(blocks[b] != 1 for b in problem.objects["block"]):
        raise ValueError("missing or conflicting block placement")
    installed = {f.args[1] for f in facts if f.predicate == "installed"}
    if installed != {f.args[0] for f in facts if f.predicate == "filled"}:
        raise ValueError("filled slots disagree with installed blocks")
    violation = problem.hooks.invariant(facts)
    if violation:
        raise ValueError(violation)
    problem.initial = facts
    known = {f for a in engine.actions.values() for f in a.capability}
    for text in request.capability_overrides_json:
        row = json_record(text)
        # Wildcards are expanded only within the grounded capability domain.
        pattern = parse_fact(row["fact"].replace("*", "_any"))
        matches = [f for f in known if f.predicate == pattern.predicate and len(f.args) == len(pattern.args)
                   and all(p == "_any" or p == arg for p, arg in zip(pattern.args, f.args))]
        if not matches:
            raise ValueError(f"capability override matches no action: {row['fact']}")
        for f in matches:
            problem.oracle.update(f, row["status"], row.get("source", "fault monitor"))

    rows = [json_record(t) for t in request.cuts_json]
    versions = {row["path_version"] for row in rows}
    if "path_version" in detail:
        version = detail["path_version"]
    elif len(versions) <= 1:
        version = next(iter(versions), "v1")
    else:
        raise ValueError("multiple cut versions require fault.detail_json.path_version")
    cuts = set()
    for row in rows:
        if not isinstance(row["path_version"], (str, int)) or row["path_version"] == "":
            raise ValueError("invalid cut version")
        action = engine.parse_action(row["action"])
        scoped_state = frozenset(parse_fact(t) for t in row["state"])
        if not scoped_state <= vocabulary:
            raise ValueError("cut contains unrecognized facts")
        if row["path_version"] == version:
            cuts.add((scoped_state, action.key))
    return cuts, version
