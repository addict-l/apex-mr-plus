"""Compile feasible joint-space motions for each grounded symbolic action."""
from __future__ import annotations
import json
import math
import time
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from copy import deepcopy
import numpy as np
import layouts as C
from bridge_motion import CONNECT_EXTENSION_RAD, MAX_JOINT_SAMPLE_RAD, Tree, edge_samples
from lego_grasp_model import matrix, translate
from assembly_trace import DECK, HOVER_FAR_M, HOVER_NEAR_M, NativeBlocker, RRT_SECONDS, SIDES, apply, demand, upward_elbow
import assembly_trace as frozen_runner


class Ledger:
    def __init__(self, label=""):
        self.label = label
        self.stage = None
        self.parts = defaultdict(lambda: defaultdict(float))
        self.counts = defaultdict(lambda: defaultdict(int))
        self.wall = defaultdict(float)
        self.order = []

    @contextmanager
    def use(self, name):
        previous = self.stage
        if name not in self.wall:
            self.order.append(name)
        self.stage = name
        began = time.monotonic()
        try:
            yield
        finally:
            self.wall[name] += time.monotonic() - began
            self.stage = previous

    def add(self, key, value):
        if self.stage is None:
            self.parts["_untracked"][key] += float(value)
            return
        self.parts[self.stage][key] += float(value)

    def count(self, key, value=1):
        if self.stage is None:
            self.counts["_untracked"][key] += int(value)
            return
        self.counts[self.stage][key] += int(value)

    def get(self, key):
        if self.stage is None:
            return self.parts["_untracked"].get(key, 0.0)
        return self.parts[self.stage].get(key, 0.0)

    def as_json(self, stage=None):
        rows = {}
        for name in (self.order if stage is None else [stage]):
            wall = self.wall.get(name, 0.0)
            raw = dict(self.parts.get(name, {}))
            lua_state_fk = raw.get("state_fk_seconds", 0.0)
            lua_face = raw.get("face_seconds", 0.0)
            lua_geometry = raw.get("geometry_seconds", 0.0)
            lua_collision = raw.get("collision_seconds", 0.0)
            lua_distance = raw.get("distance_seconds", 0.0)
            lua_aabb = raw.get("aabb_seconds", 0.0)
            lua_restore = raw.get("restore_seconds", 0.0)
            lua_native = raw.get("native_seconds", 0.0)
            rpc = raw.get("rpc_seconds", 0.0)
            serialization = raw.get("serialization_seconds", 0.0)
            log_s = raw.get("log_seconds", 0.0)
            ik = (raw.get("ik_solve_s", 0.0) + raw.get("precise_q_s", 0.0)
                  + raw.get("near_qs_python_s", 0.0))
            scalar = raw.get("scalar_rpc_s", 0.0)
            geometry_other = lua_geometry - lua_aabb - lua_collision - lua_distance
            native_other = (lua_native - lua_state_fk - lua_face - lua_geometry
                            - lua_restore)
            rpc_residual = rpc - lua_native
            components = {
                "ik_solve_s": ik,
                "python_other_s": 0.0,
                "serialization_s": serialization,
                "log_s": log_s,
                "rpc_residual_s": rpc_residual,
                "lua_state_fk_s": lua_state_fk,
                "lua_face_s": lua_face,
                "lua_aabb_s": lua_aabb,
                "lua_collision_s": lua_collision,
                "lua_distance_s": lua_distance,
                "lua_geometry_other_s": geometry_other,
                "lua_restore_s": lua_restore,
                "lua_native_other_s": native_other,
                "scalar_rpc_s": scalar,
            }
            accounted = sum(components.values())
            residual = wall - accounted
            components["python_other_s"] = residual
            total = sum(components.values())
            rows[name] = {
                "stage_wall_s": wall,
                "components": components,
                "sum_components_s": total,
                "closure_error_s": total - wall,
                "closure_ratio": (abs(total - wall) / wall) if wall > 0 else 0.0,
                "counts": dict(self.counts.get(name, {})),
                "batch_wall_s": raw.get("batch_wall_s", 0.0),
                "batch_calls": self.counts.get(name, {}).get("batch_calls", 0),
                "batch_states": self.counts.get(name, {}).get("batch_states", 0),
                "raw_native": {
                    "rpc_seconds": rpc,
                    "native_seconds": lua_native,
                    "serialization_seconds": serialization,
                    "log_seconds": log_s,
                },
            }
        return {"label": self.label, "stages": rows}


class TimedSim:
    """Proxy that times every scalar remote call, leaving return values intact."""

    def __init__(self, sim, ledger):
        object.__setattr__(self, "_sim", sim)
        object.__setattr__(self, "_ledger", ledger)

    def __getattr__(self, name):
        value = getattr(self._sim, name)
        if not callable(value):
            return value
        ledger = self._ledger
        if name == "callScriptFunction":
            def call(function_name, script_handle, *args, **kwargs):
                began = time.monotonic()
                out = value(function_name, script_handle, *args, **kwargs)
                elapsed = time.monotonic() - began
                if function_name != "bridgeBatchSamples":
                    ledger.add("scalar_rpc_s", elapsed)
                    ledger.count("scalar_rpc_calls")
                return out
            return call

        def wrapper(*args, **kwargs):
            began = time.monotonic()
            out = value(*args, **kwargs)
            ledger.add("scalar_rpc_s", time.monotonic() - began)
            ledger.count("scalar_rpc_calls")
            return out
        return wrapper

    def __setattr__(self, name, value):
        setattr(self._sim, name, value)


def instrument_world(world, ledger):
    world.sim = TimedSim(world.sim, ledger)
    original_batch = world.batch_check

    def batch_check(states, **kwargs):
        began = time.monotonic()
        out = original_batch(states, **kwargs)
        ledger.add("batch_wall_s", time.monotonic() - began)
        ledger.count("batch_calls")
        ledger.count("batch_states", len(states))
        timing = out.get("timing") or {}
        for key in ("rpc_seconds", "native_seconds", "serialization_seconds",
                    "log_seconds", "state_fk_seconds", "face_seconds",
                    "geometry_seconds", "collision_seconds", "distance_seconds",
                    "aabb_seconds", "restore_seconds"):
            if key in timing:
                ledger.add(key, float(timing[key]))
        ledger.count("batch_failures", 0 if out.get("ok") else 1)
        return out

    world.batch_check = batch_check
    original_ik = world.ik

    def ik(*args, **kwargs):
        began = time.monotonic()
        out = original_ik(*args, **kwargs)
        ledger.add("ik_solve_s", time.monotonic() - began)
        ledger.count("ik_calls")
        return out

    world.ik = ik
    return world


def make_world(sim, client, spec, ledger=None, *, world_factory=None):
    """Build the world (BridgeWorld, or an injected no-simulator factory) and
    assert the live layout hash."""
    if world_factory is not None:
        world = world_factory(spec)
    else:
        raise ValueError("A geometry backend factory is required")
    if spec["layout_id"] != "L0_nominal":
        initial = C.apply_layout_and_initial(world, spec)
    else:
        world.manifest["_p3_layout_id"] = spec["layout_id"]
        initial = world.state()
    live = C.manifest_layout_sha(world)
    demand(live == spec["layout_sha256"], "live world layout hash differs from the suite",
           layout=spec["layout_id"], live=live, expected=spec["layout_sha256"])
    if ledger is not None:
        instrument_world(world, ledger)
    if getattr(world, "_failed_bridge_edges", None) is None:
        world._failed_bridge_edges = OrderedDict()
    return world, initial


def connect_free_ordered(world, side, state, goals, *, timeout_s=10., seed=721,
                         heartbeat=None, start_q=None, max_iterations=1500,
                         via_qs=()):
    """Bounded free-space connector that preserves the caller's goal order."""
    started = time.monotonic()
    deadline = started + float(timeout_s)
    initial = np.asarray(state["q"][side] if start_q is None else start_q, dtype=float)
    candidates = [np.asarray(goal, dtype=float) for goal in goals]
    if not candidates:
        return {"ok": False, "reason": "empty_goal_pool", "q_path": [],
                "wall_seconds": 0.0, "goal_count": 0}
    spatial = world.chains[side]
    base = {**state, "measure_distance": False}
    base.pop("tcp_targets", None)
    base.pop("expected_tcp", None)
    context = deepcopy(base)
    del context["q"][side]
    from hashlib import sha256 as _sha256

    def _plain(value):
        return value.tolist() if isinstance(value, np.ndarray) else value
    digest = _sha256(json.dumps(context, default=_plain, sort_keys=True,
                                separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    memo = getattr(world, "_failed_bridge_edges", None)
    if memo is None:
        memo = world._failed_bridge_edges = OrderedDict()
    stats = {"samples_checked": 0, "rpc_seconds": 0., "native_seconds": 0.,
             "deduplicated_collisions": 0, "batches": 0}
    first = None
    last = None

    def cert(samples):
        nonlocal first, last
        if time.monotonic() >= deadline:
            return False, None
        result = world.batch_check([{**base, "q": {**base["q"], side: list(q)}} for q in samples],
                                   stop_at_failure=True, deadline=deadline)
        stats["batches"] += 1
        stats["samples_checked"] += len(result["rows"])
        for key in ("rpc_seconds", "native_seconds", "collision_seconds",
                    "distance_seconds", "state_fk_seconds", "serialization_seconds",
                    "log_seconds"):
            stats[key] = stats.get(key, 0.) + result.get("timing", {}).get(key, 0.)
        if not result["ok"]:
            slot = result.get("first_failure")
            if slot is None:
                last = {"kind": result.get("error", "incomplete_native_query")}
            else:
                last = {**result["rows"][slot], "q": np.asarray(samples[slot]).tolist()}
                if first is None:
                    first = last
            return False, last
        return True, None

    def edge(a, b):
        nonlocal first, last
        key = (digest, tuple(np.asarray(a).tolist()), tuple(np.asarray(b).tolist()))
        recheck = memo.get(key)
        if recheck is not None:
            stats["deduplicated_collisions"] += 1
            last = recheck
            if first is None:
                first = last
            return False
        ok, rejected = cert(edge_samples(a, b))
        if not ok and rejected and rejected.get("kind") == "native_collision":
            memo[key] = rejected
            if len(memo) > 1024:
                memo.popitem(last=False)
        return ok

    def answer(path, method, iterations, status="solved", order_index=None):
        return {"ok": bool(path), "reason": status, "method": method,
                "q_path": [np.asarray(q).tolist() for q in path],
                "iterations": iterations, "wall_seconds": time.monotonic() - started,
                "timeout_s": timeout_s, "first_failure": first, "last_failure": last,
                "timing": stats, "context_sha256": digest,
                "max_joint_sample_rad": MAX_JOINT_SAMPLE_RAD,
                "minimum_distance_m": "not_measured", "goal_count": len(candidates),
                "order_index": order_index, "respect_order": True}

    if not cert([initial])[0]:
        return answer([], "endpoint", 0, "invalid_start")
    valid = []
    for order_index, goal in enumerate(candidates):
        if not cert([goal])[0]:
            continue
        if edge(initial, goal):
            return answer([initial, *edge_samples(initial, goal)], "direct", 0,
                          order_index=order_index)
        valid.append((order_index, goal))
    if not valid:
        return answer([], "endpoint", 0,
                      "budget" if time.monotonic() >= deadline else "no_valid_goal")

    for via in via_qs:
        via = np.asarray(via, dtype=float)
        if float(np.linalg.norm(via - initial)) <= 1e-6:
            continue
        if not cert([via])[0] or not edge(initial, via):
            continue
        for order_index, goal in valid:
            if not edge(via, goal):
                continue
            samples = [initial, *edge_samples(initial, via), *edge_samples(via, goal)]
            if cert(samples)[0]:
                return answer(samples, "via", 0, order_index=order_index)

    goals_only = [goal for _, goal in valid]
    left = Tree([initial], [-1], True)
    right = Tree(goals_only, [-1] * len(goals_only), False)
    rng = np.random.default_rng(seed)

    def extend(tree, target):
        distances = np.max(np.abs(np.asarray(tree.q) - target), axis=1)
        index = int(np.argmin(distances))
        distance = float(distances[index])
        if distance <= 1e-10:
            return index, True
        next_q = target if distance <= CONNECT_EXTENSION_RAD else tree.q[index] + (
            (target - tree.q[index]) * CONNECT_EXTENSION_RAD / distance)
        if not edge(tree.q[index], next_q):
            return None, False
        tree.q.append(np.asarray(next_q))
        tree.parents.append(index)
        return len(tree.q) - 1, distance <= CONNECT_EXTENSION_RAD

    iterations = 0
    while iterations < max_iterations and time.monotonic() < deadline:
        iterations += 1
        if heartbeat and iterations % 16 == 0:
            heartbeat({"algorithm": "RRTConnect", "iteration": iterations, **stats})
        if rng.random() < .28:
            target = right.q[int(rng.integers(0, len(right.q)))]
        elif rng.random() < .65:
            lower = np.maximum(spatial.lower, np.minimum(initial, goals_only[0]) - .75)
            upper = np.minimum(spatial.upper, np.maximum(initial, goals_only[0]) + .75)
            target = rng.uniform(lower, upper)
        else:
            target = rng.uniform(spatial.lower, spatial.upper)
        index, _ = extend(left, target)
        if index is not None:
            for _ in range(25):
                if time.monotonic() >= deadline:
                    break
                other, reached = extend(right, left.q[index])
                if other is None:
                    break
                if reached:
                    a, b = left.branch(index), right.branch(other)
                    if not left.start_side:
                        a, b = b, a
                    vertices = list(reversed(a)) + b[1:]
                    samples = [vertices[0]]
                    for previous, next_q in zip(vertices, vertices[1:]):
                        samples.extend(edge_samples(previous, next_q))
                    if cert(samples)[0]:
                        goal_q = np.asarray(samples[-1])
                        order_index = next((i for i, (_, goal) in enumerate(valid)
                                            if np.max(np.abs(goal - goal_q)) < 1e-6), None)
                        return answer(samples, "RRTConnect", iterations,
                                      order_index=order_index)
                    break
        left, right = right, left
    reason = "budget" if time.monotonic() >= deadline else "iteration_limit"
    return answer([], "RRTConnect", iterations, reason)


class ForcedStop(NativeBlocker):
    def __init__(self, message, stage, branch=None, **detail):
        super().__init__(message, **detail)
        self.stage = stage
        self.branch = branch


def _branch_summary(branch):
    return {
        "branch_id": branch["branch_id"],
        "ik_rank": branch["ik_rank"],
        "height_m": branch["height_m"],
        "q_contact": [float(v) for v in branch["q_contact"]],
        "q_hover": [float(v) for v in branch["q_hover"]],
        "l2_from_here": branch["l2_from_here"],
        "linf_from_here": branch["linf_from_here"],
        "upward_elbow": branch["upward_elbow"],
        "joint_margin_min_rad": branch["joint_margin_min_rad"],
        "manipulability_min_svd": branch["manipulability_min_svd"],
        "corridor_intrusion_x_m": branch["corridor_intrusion_x_m"],
        "next_step_l2_proxy": branch.get("next_step_l2_proxy"),
        "next_step_fallback": branch.get("next_step_fallback"),
        "local_kinematic_s": branch.get("local_kinematic_s"),
        "two_step_kinematic_s": branch.get("two_step_kinematic_s"),
        "column_ok": True,
        "native_cleared": branch["native_cleared"],
    }


def _column_payload(branch):
    return {
        "branch_id": branch["branch_id"], "ik_rank": branch["ik_rank"],
        "height_m": branch["height_m"], "q_contact": [float(v) for v in branch["q_contact"]],
        "q_hover": [float(v) for v in branch["q_hover"]],
        "qs": [[float(v) for v in row] for row in branch["qs"]],
        "poses": [np.asarray(pose, dtype=float).tolist() for pose in branch["poses"]],
        "native_cleared": branch["native_cleared"],
    }


def _serialize_edges(memo):
    rows = []
    for key, value in (memo or {}).items():
        digest, left, right = key
        rows.append([digest, list(map(float, left)), list(map(float, right)), value])
    return rows


def _deserialize_edges(rows):
    memo = OrderedDict()
    for digest, left, right, value in rows or ():
        memo[(digest, tuple(map(float, left)), tuple(map(float, right)))] = value
    return memo


class ReferenceTrace(frozen_runner.MotionTrace):
    """Frozen MotionTrace with policy branch selection and Route-C logging."""

    def __init__(self, world, mode, directory, actions, plan_hash, *, policy="P0",
                 w=1.0, ledger=None, **kwargs):
        super().__init__(world, mode, directory, actions, plan_hash, **kwargs)
        self.policy = policy
        self.w = float(w)
        self.ledger = ledger or Ledger(policy)
        self.decisions = []
        self.action_snapshots = []
        self.decision_snapshots = []
        self.current_direction = None
        self._forced = None
        self._forced_fired = False
        self._last_columns = None
        self._last_corridor = None
        self._last_free = None
        self._connect_calls = []
        self._decision_index = 0
        self._current_snapshot = None
        self._current_heights = [HOVER_NEAR_M, HOVER_FAR_M]
        self._current_extra_seed = None
        self._wrap_ik_helpers()
        self._patch_connect_free()

    # -- instrumentation wrappers ------------------------------------------- #
    def _wrap_ik_helpers(self):
        original_precise = self.precise_q

        def precise_q(*args, **kwargs):
            began = time.monotonic()
            out = original_precise(*args, **kwargs)
            self.ledger.add("precise_q_s", time.monotonic() - began)
            self.ledger.count("precise_q_calls")
            return out
        self.precise_q = precise_q

        original_near = self.near_qs

        def near_qs(*args, **kwargs):
            before = self.ledger.get("ik_solve_s")
            began = time.monotonic()
            out = original_near(*args, **kwargs)
            wall = time.monotonic() - began
            inner = self.ledger.get("ik_solve_s") - before
            self.ledger.add("near_qs_python_s", max(0.0, wall - inner))
            self.ledger.count("near_qs_calls")
            return out
        self.near_qs = near_qs

    def _patch_connect_free(self):
        import bridge_motion
        if not hasattr(bridge_motion, "_p3_original_connect_free"):
            bridge_motion._p3_original_connect_free = bridge_motion.connect_free
            bridge_motion._p3_listener = None

            def wrapped(world, side, state, goals, **kwargs):
                began = time.monotonic()
                answer = bridge_motion._p3_original_connect_free(
                    world, side, state, goals, **kwargs)
                elapsed = time.monotonic() - began
                listener = bridge_motion._p3_listener
                if listener is not None:
                    listener.record_connect(side, goals, answer, elapsed)
                return answer
            bridge_motion.connect_free = wrapped
        bridge_motion._p3_listener = self

    def record_connect(self, side, goals, answer, wall_seconds):
        self._connect_calls.append({
            "side": side, "goals": [np.asarray(g, dtype=float).tolist() for g in goals],
            "wall_seconds": wall_seconds, "answer": answer})
        self.ledger.add("connect_free_wall_s", wall_seconds)
        self.ledger.count("connect_free_calls")

    # -- capture hooks used by P0 (frozen code path) ------------------------ #
    def choose_contact_column(self, *args, **kwargs):
        columns = super().choose_contact_column(*args, **kwargs)
        self._last_columns = columns
        return columns

    def prepare_shared_entry(self, *args, **kwargs):
        corridor = super().prepare_shared_entry(*args, **kwargs)
        self._last_corridor = corridor
        return corridor

    # -- branch construction ------------------------------------------------ #
    def _branch_features(self, side, q_contact, q_hover, height, rank, q_here, target):
        chain = self.world.chains[side]
        q = np.asarray(q_contact, dtype=float)
        pitch, jacobian = chain.fk(q)
        singular = np.linalg.svd(np.asarray(jacobian, dtype=float), compute_uv=False)
        margin = float(np.min(np.minimum(q - chain.lower, chain.upper - q)))
        local_x = float(self.passage.local(matrix(target)[:3, 3])[0])
        low, high = self.passage.open_interval
        intrusion = max(0.0, min(local_x, high) - max(local_x, low))
        return {
            "branch_id": None, "ik_rank": int(rank), "height_m": float(height),
            "q_contact": q.tolist(), "q_hover": [float(v) for v in q_hover],
            "l2_from_here": float(np.linalg.norm(np.asarray(q_hover) - q_here)),
            "linf_from_here": float(np.max(np.abs(np.asarray(q_hover) - q_here))),
            "upward_elbow": bool(upward_elbow(chain, q)),
            "joint_margin_min_rad": margin,
            "manipulability_min_svd": float(singular[-1]),
            "corridor_intrusion_x_m": float(intrusion),
            "next_step_l2_proxy": None, "next_step_fallback": None,
        }

    def choose_contact_column_full(self, side, part, target, label, *,
                                   heights=(HOVER_NEAR_M, HOVER_FAR_M), extra_seed=None):
        """Frozen column checks without the ``len(ascending) >= 3`` early stop."""
        q_here = np.asarray(self.state["q"][side], dtype=float)
        options = self.world.ik(side, target, seed=q_here, max_solutions=8, seed_count=30)
        if extra_seed is not None:
            exact = self.world.ik(side, target, seed=np.asarray(extra_seed, dtype=float),
                                  max_solutions=1, seed_count=1)
            if exact and not any(float(np.max(np.abs(exact[0] - q))) < .001 for q in options):
                options = [exact[0], *options]
        branches = []
        endpoint_candidates = []
        rejected = []
        seen = []
        for rank, q in enumerate(options):
            q = self.precise_q(side, q, target)
            if any(float(np.max(np.abs(q - other))) < .001 for other in seen):
                continue
            seen.append(q)
            endpoint_candidates.append({"q": q.tolist(),
                                        "upward_elbow": upward_elbow(self.world.chains[side], q)})
            for height in heights:
                began = time.monotonic()
                try:
                    qs, poses = self.near_qs(side, q, target, translate(target, [0., 0., height]))
                    checks = self.rows_for(side, qs, poses=poses)
                    native = self.query(checks, label + "_probe")
                except NativeBlocker as error:
                    rejected.append({"ik_rank": rank, "height_m": float(height),
                                     "q_contact": q.tolist(), "failure": str(error),
                                     "detail": error.detail})
                    continue
                branch = self._branch_features(side, q, qs[-1], height, rank, q_here, target)
                branch.update({"qs": qs, "poses": poses, "native_cleared": len(native.get("rows", [])),
                               "local_kinematic_s": time.monotonic() - began})
                branches.append(branch)
                break
        if not branches:
            demand(False, "all exact contact columns fail native geometry/IK",
                   action=self.action_id, primitive=label, part=part, arm=side,
                   ik_candidates=len(options), endpoint_candidates=endpoint_candidates,
                   probes=self.probes[-10:], rejected=rejected)
        for index, branch in enumerate(branches):
            branch["branch_id"] = index
        return branches, {"pool_size": len(options), "endpoint_candidates": endpoint_candidates,
                          "rejected": rejected, "branch_count": len(branches)}

    # -- P2 two-step lookahead ---------------------------------------------- #
    def next_step_target(self, side, part, label):
        if label == "approach_place":
            return {"kind": "park", "target": "outboard",
                    "q": [float(v) for v in self.park_q(side, "outboard")]}
        if label == "approach_pick":
            current = self.action_id
            order = [row["id"] for row in self.actions]
            if current not in order:
                return None
            later = [row for row in self.actions[order.index(current) + 1:]
                     if row["kind"] == "place" and row["part"] == part and row["arm"] == side]
            if not later:
                return None
            direction = self.current_direction if self.current_direction in (1, -1) else 1
            bottom = self.world.bottom(part)
            grasp = self.tcp_target(side, part, bottom, direction)
            part_mesh = bottom @ self.world.offsets[part]
            binding = np.linalg.inv(grasp) @ part_mesh
            target_bottom = matrix(self.world.manifest["parts"][part]["target_bottom_m"])
            next_tcp = target_bottom @ self.world.offsets[part] @ np.linalg.inv(binding)
            return {"kind": "contact", "place_action": later[0]["id"],
                    "direction": direction, "binding": binding.tolist(),
                    "tcp": next_tcp.tolist()}
        return None

    def order_branches(self, branches, side, part, target, label):
        """P1 = (l2, ik_rank); P2 = (l2 + w*d_next, l2, ik_rank)."""
        if self.policy == "P1" or (self.policy == "P2" and self.w == 0.0):
            ordered = sorted(branches, key=lambda row: (row["l2_from_here"], row["ik_rank"]))
            return ordered, {
                "proposed_order": [row["branch_id"] for row in ordered],
                "order_rule": "P1_l2" if self.policy == "P1" else "P2_w0_alignment",
                "next_target": None, "fallback": None}
        if self.policy != "P2":
            raise C.Blocker("unknown policy", policy=self.policy)
        next_target = self.next_step_target(side, part, label)
        if next_target is None:
            ordered = sorted(branches, key=lambda row: (row["l2_from_here"], row["ik_rank"]))
            for row in branches:
                row["next_step_fallback"] = "missing_or_no_ik"
            return ordered, {"proposed_order": [row["branch_id"] for row in ordered],
                             "order_rule": "P1_fallback", "next_target": None,
                             "fallback": "missing_or_no_ik"}
        fallback = None
        if next_target["kind"] == "park":
            next_q = np.asarray(next_target["q"], dtype=float)
            for row in branches:
                row["next_step_l2_proxy"] = float(np.linalg.norm(
                    np.asarray(row["q_hover"]) - next_q))
        else:
            next_tcp = matrix(next_target["tcp"])
            for row in branches:
                began = time.monotonic()
                solutions = self.world.ik(side, next_tcp, seed=np.asarray(row["q_hover"]),
                                          max_solutions=8, seed_count=30)
                row["two_step_kinematic_s"] = time.monotonic() - began
                if not solutions:
                    row["next_step_fallback"] = "branch_no_ik"
                    fallback = "branch_no_ik"
                    continue
                row["next_step_l2_proxy"] = float(min(
                    np.linalg.norm(np.asarray(sol) - np.asarray(row["q_hover"]))
                    for sol in solutions))
        for row in branches:
            if row["next_step_l2_proxy"] is None:
                row["_key"] = (math.inf, row["l2_from_here"], row["ik_rank"])
            else:
                row["_key"] = (row["l2_from_here"] + self.w * row["next_step_l2_proxy"],
                               row["l2_from_here"], row["ik_rank"])
        ordered = sorted(branches, key=lambda row: row["_key"])
        for row in branches:
            row.pop("_key", None)
        return ordered, {"proposed_order": [row["branch_id"] for row in ordered],
                         "order_rule": "P2_l2_plus_w_next" if self.w else "P2_w0",
                         "next_target": next_target, "fallback": fallback}

    # -- enter_contact dispatch --------------------------------------------- #
    def _decision_snapshot(self):
        return {"action_id": self.action_id,
                "decision_index": self._decision_index + 1,
                "state": deepcopy(self.state), "tasks_len": len(self.tasks),
                "committed_len": len(self.committed), "probes": deepcopy(self.probes),
                "variants": deepcopy(self.variants),
                "parking_attempts": sorted(self.parking_attempts),
                "failed_edges": _serialize_edges(
                    getattr(self.world, "_failed_bridge_edges", None))}

    def enter_contact(self, side, part, target, label, *, heights=(HOVER_NEAR_M, HOVER_FAR_M),
                      extra_seed=None):
        snapshot = self._decision_snapshot()
        self.decision_snapshots.append(snapshot)
        self._current_snapshot = len(self.decision_snapshots) - 1
        self._current_heights = [float(value) for value in heights]
        self._current_extra_seed = (np.asarray(extra_seed, dtype=float).tolist()
                                    if extra_seed is not None else None)
        if (self._forced is not None and not self._forced_fired
                and self._forced.get("action_id") == self.action_id
                and self._forced.get("part") == part
                and self._forced.get("label") == label):
            self._forced_fired = True
            return self._enter_contact_forced(side, part, target, label, heights, extra_seed)
        if self.policy == "P0":
            return self._enter_contact_p0(side, part, target, label, heights, extra_seed)
        return self._enter_contact_policy(side, part, target, label, heights, extra_seed)

    def _record_decision(self, side, part, target, label, q_here, columns, corridor,
                         ordering, free_answer, selected, method=None, **extra):
        self._decision_index += 1
        target_matrix = np.asarray(target, dtype=float)
        record = {
            "decision_index": self._decision_index,
            "action_id": self.action_id,
            "action_index": len(self.committed),
            "side": side, "part": part, "label": label,
            "policy": self.policy, "w": self.w,
            "q_here": [float(v) for v in q_here],
            "target_tcp": target_matrix.tolist(),
            "direction": self.current_direction,
            "heights_m": list(self._current_heights),
            "extra_seed": self._current_extra_seed,
            "stratum": self.stratum(side, target),
            "corridor": corridor,
            "pool": [_branch_summary(row) for row in columns],
            "pool_size": len(columns),
            "validate": ordering.get("validate") or {},
            "proposed_order": ordering.get("proposed_order"),
            "order_rule": ordering.get("order_rule"),
            "next_target": ordering.get("next_target"),
            "order_fallback": ordering.get("fallback"),
            "selected_branch": {
                "branch_id": selected["branch_id"],
                "q_contact": [float(v) for v in selected["q_contact"]],
                "q_hover": [float(v) for v in selected["q_hover"]],
                "height_m": selected["height_m"],
            },
            "free_join": free_answer,
            "columns": [_column_payload(row) for row in columns],
            "action_snapshot": {"action_id": self.action_id,
                                "tasks_len": len(self.tasks),
                                "committed_len": len(self.committed)},
            "snapshot_index": self._current_snapshot,
            "recorded_at": C.now_iso(),
        }
        if method:
            record["forced_method"] = method
        record.update(extra)
        self.decisions.append(record)
        return record

    def _selected_index(self, columns, answer):
        if not answer or not answer.get("q_path"):
            return None
        end = np.asarray(answer["q_path"][-1], dtype=float)
        for index, row in enumerate(columns):
            hover = row.get("q_hover")
            if hover is None:
                hover = row["qs"][-1]
            if float(np.max(np.abs(np.asarray(hover) - end))) < 1e-6:
                return index
        return None

    def _enter_contact_p0(self, side, part, target, label, heights, extra_seed):
        q_here = np.asarray(self.state["q"][side], dtype=float)
        self._last_columns = None
        self._last_corridor = None
        calls_before = len(self._connect_calls)
        result = super().enter_contact(side, part, target, label, heights=heights,
                                       extra_seed=extra_seed)
        columns = self._last_columns or []
        calls = self._connect_calls[calls_before:]
        answer = None
        for call in calls:
            if columns and len(call["goals"]) == len(columns) and all(
                    float(np.max(np.abs(np.asarray(call["goals"][index])
                                        - np.asarray(columns[index]["qs"][-1])))) < 1e-6
                    for index in range(len(columns))):
                answer = call["answer"]
        selected_index = self._selected_index(columns, answer)
        demand(selected_index is not None,
               "P0 free connector did not end at a checked contact column", phase=label)
        branch_columns = []
        for index, column in enumerate(columns):
            features = self._branch_features(side, np.asarray(column["qs"][0], dtype=float),
                                             column["qs"][-1], column["height_m"],
                                             column["rank"], q_here, target)
            features.update({"qs": column["qs"], "poses": column["poses"],
                             "native_cleared": column.get("native_cleared", 0)})
            features["branch_id"] = index
            branch_columns.append(features)
        ordering = {"proposed_order": [row["branch_id"] for row in branch_columns],
                    "order_rule": "P0_frozen_three_column_early_stop",
                    "validate": {"pool_size": len(branch_columns)}}
        free_answer = None
        if answer is not None:
            free_answer = {"method": answer.get("method"), "iterations": answer.get("iterations"),
                           "wall_seconds": answer.get("wall_seconds"),
                           "samples_checked": (answer.get("timing") or {}).get("samples_checked"),
                           "goal_count": answer.get("goal_count"),
                           "order_index": answer.get("order_index"),
                           "reason": answer.get("reason")}
        self._record_decision(side, part, target, label, q_here, branch_columns,
                              self._last_corridor, ordering, free_answer,
                              branch_columns[selected_index])
        return result

    def _ordered_free(self, side, part, goals, label, corridor, forced=False):
        q_here = np.asarray(self.state["q"][side], dtype=float)
        answer = connect_free_ordered(
            self.world, side, self.state, goals, timeout_s=RRT_SECONDS,
            seed=len(self.tasks) + 721, heartbeat=lambda *a, **k: self.ping(phase=label),
            via_qs=(self.park_q(side, "home"), self.park_q(side, "outboard")))
        self._last_free = {"goals": [np.asarray(g, dtype=float).tolist() for g in goals],
                           "answer": answer}
        if not answer["ok"]:
            self.probes.append({"action": self.action_id, "primitive": label,
                                "result": answer})
            if forced:
                raise ForcedStop("forced branch free-space connection failed", "connect",
                                 branch=None, answer=answer)
            demand(False, "bounded native-mesh free-space RRT failed", arm=side,
                   part=part, primitive=label, native=answer, last_safe_state=self.state)
        qs = [list(q) for q in answer["q_path"]]
        if qs[0] != self.state["q"][side]:
            demand(np.max(np.abs(np.asarray(qs[0]) - self.state["q"][side])) < 1e-7,
                   "free-space certificate begins at another state", q0=qs[0])
            qs[0] = self.state["q"][side]
        demand(all(max(abs(a - b) for a, b in zip(l, r)) <= MAX_JOINT_SAMPLE_RAD + 1e-7
                   for l, r in zip(qs, qs[1:])),
               "free-space certificate exceeds the frozen sampling bound")
        self.add(side, part, label, self.rows_for(side, qs, near=False), near=False)
        if corridor is not None:
            task = self.tasks[-1]
            task["metadata"]["corridor"] = corridor
            anchor = corridor.get("yield_primitive_id")
            if anchor is not None and anchor not in task["dependencies"]:
                task["dependencies"].append(anchor)
        if qs[0] != self.state["q"][side]:
            pass
        return answer

    def _enter_contact_policy(self, side, part, target, label, heights, extra_seed):
        q_here = np.asarray(self.state["q"][side], dtype=float)
        columns = self.choose_contact_column_full(side, part, target, label,
                                                  heights=heights, extra_seed=extra_seed)
        branches, validate = columns
        corridor = self.prepare_shared_entry(side, target)
        ordered, ordering = self.order_branches(branches, side, part, target, label)
        ordering["validate"] = validate
        goals = [row["q_hover"] for row in ordered]
        answer = self._ordered_free(side, part, goals, label + "_free_join", corridor)
        selected_index = self._selected_index(ordered, answer)
        demand(selected_index is not None,
               "ordered free connector did not end at a checked contact column",
               phase=label)
        selected = ordered[selected_index]
        qs = [self.state["q"][side], *reversed(selected["qs"][:-1])]
        poses = list(reversed(selected["poses"]))
        self.add(side, part, label + "_vertical", self.rows_for(side, qs, poses=poses))
        observed = self.world.tcp(side)
        ep, er = frozen_runner.CalibratedChain.pose_error(observed, target)
        demand(ep <= frozen_runner.TCP_POSITION_M
               and er <= frozen_runner.TCP_ORIENTATION_RAD,
               "native endpoint misses exact contact target", arm=side, primitive=label,
               position_error_m=ep, orientation_error_rad=er)
        free_answer = {"method": answer.get("method"), "iterations": answer.get("iterations"),
                       "wall_seconds": answer.get("wall_seconds"),
                       "samples_checked": (answer.get("timing") or {}).get("samples_checked"),
                       "goal_count": answer.get("goal_count"),
                       "order_index": answer.get("order_index"),
                       "reason": answer.get("reason")}
        self._record_decision(side, part, target, label, q_here, ordered, corridor,
                              ordering, free_answer, selected)
        return selected

    def _build_forced_column(self, side, part, target, label):
        spec = self._forced
        q = self.precise_q(side, np.asarray(spec["q_contact"], dtype=float), target)
        heights = (float(spec["height_m"]),)
        began = time.monotonic()
        try:
            qs, poses = self.near_qs(side, q, target, translate(target, [0., 0., spec["height_m"]]))
            checks = self.rows_for(side, qs, poses=poses)
            native = self.query(checks, label + "_probe")
        except NativeBlocker as error:
            raise ForcedStop("forced column endpoint check failed", "endpoint",
                             detail=error.detail, message=str(error)) from error
        q_here = np.asarray(self.state["q"][side], dtype=float)
        branch = self._branch_features(side, q, qs[-1], spec["height_m"],
                                       int(spec.get("ik_rank", -1)), q_here, target)
        branch.update({"qs": qs, "poses": poses,
                       "native_cleared": len(native.get("rows", [])),
                       "local_kinematic_s": time.monotonic() - began})
        branch["branch_id"] = 0
        return branch

    def _enter_contact_forced(self, side, part, target, label, heights, extra_seed):
        q_here = np.asarray(self.state["q"][side], dtype=float)
        spec = self._forced
        column = self._build_forced_column(side, part, target, label)
        corridor = self.prepare_shared_entry(side, target)
        ordering = {"proposed_order": [0], "order_rule": "forced_single_branch",
                    "validate": {"forced": True}}
        try:
            answer = self._ordered_free(side, part, [column["q_hover"]],
                                        label + "_free_join", corridor, forced=True)
        except ForcedStop:
            raise
        selected_index = self._selected_index([column], answer)
        if selected_index is None:
            raise ForcedStop("forced connector did not end at the forced column", "connect")
        try:
            qs = [self.state["q"][side], *reversed(column["qs"][:-1])]
            poses = list(reversed(column["poses"]))
            self.add(side, part, label + "_vertical", self.rows_for(side, qs, poses=poses))
            observed = self.world.tcp(side)
            ep, er = frozen_runner.CalibratedChain.pose_error(observed, target)
            demand(ep <= frozen_runner.TCP_POSITION_M
                   and er <= frozen_runner.TCP_ORIENTATION_RAD,
                   "native endpoint misses exact contact target", arm=side)
        except NativeBlocker as error:
            raise ForcedStop("forced suffix primitive failed", "suffix",
                             detail=getattr(error, "detail", None),
                             message=str(error)) from error
        free_answer = {"method": answer.get("method"), "iterations": answer.get("iterations"),
                       "wall_seconds": answer.get("wall_seconds"),
                       "samples_checked": (answer.get("timing") or {}).get("samples_checked"),
                       "goal_count": answer.get("goal_count"),
                       "order_index": answer.get("order_index"),
                       "reason": answer.get("reason")}
        self._record_decision(side, part, target, label, q_here, [column], corridor,
                              ordering, free_answer, column,
                              method="forced_branch")
        return column

    # -- stratum ------------------------------------------------------------ #
    def stratum(self, side, target):
        local_x = float(self.passage.local(np.asarray(target, dtype=float)[:3, 3])[0])
        cross = local_x * self.passage.arm_sign[side] < 0
        if not self.passage.arm_sign:
            cross = False
        return "cross_table" if cross else "same_side"

    # -- compile loop with action snapshots --------------------------------- #
    def pick(self, action):
        directions = (self.deck_direction,) if action["part"] == DECK else (1, -1)
        part, side = action["part"], action["arm"]
        demand(frozen_runner.part_owner(self.state, part) is None,
               "picked an already-held part", part=part)
        self.jaw_path(side, part, frozen_runner.jaw_q(self.open_width(part)), "prepare_open")
        original = self.world.bottom(part)
        start_tasks, start_state = len(self.tasks), deepcopy(self.state)
        if self._forced is not None and self._forced.get("action_id") == action["id"]:
            forced_direction = self._forced.get("direction")
            if forced_direction in (-1, 1):
                directions = (forced_direction,)
        demand(part != DECK or self.deck_direction in {-1, 1},
               "deck action requires the signed booth-side binding", arm=side)
        for direction in directions:
            self.current_direction = direction
            try:
                grasp = self.tcp_target(side, part, original, direction)
                column = self.enter_contact(side, part, grasp, "approach_pick")
                axis = self.axis(part, side)
                self.jaw_path(side, part, frozen_runner.jaw_q(self.width(part, axis)),
                              "close_pick", contact_at_end=True)
                self.switch_owner(side, part, side, "attach_at_pick",
                                  extra_faces=self.faces(side, part, axis))
                self.require_deck_binding(part)
                self.retreat_column(side, part, column, "lift_held")
                self.variants[part] = direction
                self.current_direction = None
                return
            except NativeBlocker as error:
                self.probes.append({"action": self.action_id, "primitive": "pick_variant",
                                    "direction": direction, "failure": str(error),
                                    "detail": error.detail,
                                    "checked_prefix": self.tasks[start_tasks:]})
                del self.tasks[start_tasks:]
                self.state = deepcopy(start_state)
                apply(self.world, self.state)
                self.current_direction = None
                if direction == directions[-1] or isinstance(error, ForcedStop):
                    raise
        self.current_direction = None

    def compile_full(self, resume=False):
        if not resume:
            self.receipt("planning")
        for action in self.actions[len(self.committed):]:
            self.action_id = action["id"]
            demand(action["part"] in self.world.parts,
                   "symbolic part does not occur in scene", action=action)
            print(f'{self.mode}[{self.policy}]: {len(self.committed)+1}/{len(self.actions)} '
                  f'{action["kind"]} {action["arm"]} {action["part"]}', flush=True)
            if len(self.action_snapshots) == len(self.committed):
                self.action_snapshots.append({
                    "action_id": action["id"], "action_index": len(self.committed),
                    "state": deepcopy(self.state), "tasks_len": len(self.tasks),
                    "committed_len": len(self.committed), "probes": deepcopy(self.probes),
                    "variants": deepcopy(self.variants),
                    "parking_attempts": sorted(self.parking_attempts),
                    "failed_edges": _serialize_edges(
                        getattr(self.world, "_failed_bridge_edges", None)),
                })
            before = deepcopy(self.state)
            start = len(self.tasks)
            try:
                getattr(self, action["kind"])(action)
            except NativeBlocker as error:
                prefix = self.tasks[start:]
                del self.tasks[start:]
                self.state = before
                failure = {"message": str(error), "detail": error.detail, "action": action,
                           "replayable_prefix": prefix}
                if isinstance(error, ForcedStop):
                    failure["stop_stage"] = error.stage
                try:
                    apply(self.world, before)
                except Exception as rollback_error:  # noqa: BLE001
                    failure["rollback_error"] = str(rollback_error)
                    self.receipt("blocked", failure=failure)
                    raise rollback_error from error
                failure["rollback_restored"] = True
                self.receipt("blocked", failure=failure)
                raise
            self.committed.append({"action": action,
                                   "trajectory_ids": [t["id"] for t in self.tasks[start:]],
                                   "native_state": self.world.state()})
            self.receipt("planning")
        self.action_id = None
        for side in SIDES:
            if self.at_park(side, "home"):
                continue
            try:
                self.park(side, "home", "return_to_park")
            except NativeBlocker as error:
                self.receipt("blocked", failure={"message": str(error),
                                                 "detail": error.detail,
                                                 "stage": "return_to_park"})
                raise
        self.receipt("complete")
        return C.read(self.trace)

    # -- restore ------------------------------------------------------------ #
    def restore_snapshot(self, snapshot, prefix_tasks, prefix_committed):
        apply(self.world, snapshot["state"])
        self.tasks = deepcopy(prefix_tasks)
        self.committed = deepcopy(prefix_committed)
        self.probes = deepcopy(snapshot["probes"])
        self.variants = deepcopy(snapshot["variants"])
        self.parking_attempts = set(snapshot["parking_attempts"])
        self.world._failed_bridge_edges = _deserialize_edges(snapshot["failed_edges"])
        self.state = deepcopy(snapshot["state"])
        live = self.world.state()
        q_error = max(float(np.max(np.abs(np.asarray(live["q"][side])
                                         - np.asarray(self.state["q"][side]))))
                      for side in SIDES)
        part_error = 0.0
        worst_part = None
        tcp_cache = {}
        for name in self.world.parts:
            wanted = self.state["parts"][name]
            actual = live["parts"][name]
            if wanted.get("owner") != actual.get("owner"):
                part_error = math.inf
                worst_part = name
                break
            owner = wanted.get("owner")
            if owner is None:
                error = float(np.max(np.abs(
                    np.asarray(actual["pose"], dtype=float)
                    - np.asarray(wanted["pose"], dtype=float))))
            else:
                if owner not in tcp_cache:
                    tcp_cache[owner] = self.world.chains[owner].fk(
                        np.asarray(self.state["q"][owner], dtype=float))[0]
                expected = tcp_cache[owner] @ np.asarray(wanted["binding"], dtype=float)
                error = float(np.max(np.abs(
                    np.asarray(actual["pose"], dtype=float) - expected)))
                error = max(error, float(np.max(np.abs(
                    np.asarray(actual.get("binding"), dtype=float)
                    - np.asarray(wanted["binding"], dtype=float)))))
            if error > part_error:
                part_error, worst_part = error, name
        demand(q_error <= 1e-9 and part_error <= 1e-9,
               "snapshot restore readback mismatch", q_error=q_error,
               part_error=part_error, worst_part=worst_part,
               q_live=live["q"], q_wanted=self.state["q"])
        self.ledger.count("snapshot_restores")
        return {"q_error": q_error, "part_error": part_error}
