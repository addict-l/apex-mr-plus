"""Expose the calibrated dual-UR5e workcell to the reference motion planner."""
from __future__ import annotations
import math
import time
from collections import OrderedDict
import numpy as np
import bridge_inputs as inputs
import collision_kernel as K
from collision_kernel import CoalGeometry, Kinematics, PadFaces, NativeQuery, equal_seat, load_json, mat12_to44, mat44_to12, pose_error, _quat_matrix
from bridge_inputs import INPUTS as SHOW
MANIFEST = SHOW / "scene_manifest.json"
DISTANCE_LIMIT = K.DISTANCE_LIMIT


def _matrix(value):
    array = np.asarray(value, dtype=float)
    if array.shape == (4, 4):
        return array.copy()
    if array.size == 7:
        m = np.eye(4)
        m[:3, :3] = _quat_matrix(array[3:])
        m[:3, 3] = array[:3]
        return m
    if array.size == 12:
        return mat12_to44(array)
    if array.size == 3:
        m = np.eye(4)
        m[:3, 3] = array
        return m
    raise ValueError("Expected a rigid pose")


def matrix_check(actual, expected, location, position_tolerance=1e-5):
    dp, dr = pose_error(actual, expected)
    if dp > position_tolerance or dr > 2e-4:
        return {"ok": False, "kind": location,
                "position_error_m": dp, "angular_error_rad": dr}
    return None


def _jsonable(value):
    """Recursively convert numpy scalars/arrays to plain JSON types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class CoalChain:
    """Verbatim port of ``CalibratedChain`` (fk/solve) on the exported kinematics."""

    def __init__(self, kinematics, side):
        arm = kinematics.data["arms"][side]
        self.side = side
        self.lower = np.asarray([row["lower"] for row in arm["joints"]], dtype=float)
        self.upper = np.asarray([row["upper"] for row in arm["joints"]], dtype=float)
        self.points = np.asarray([row["origin_m"] for row in arm["joints"]], dtype=float)
        axes = np.asarray([row["axis_z"] for row in arm["joints"]], dtype=float)
        self.axes = axes / np.linalg.norm(axes, axis=1)[:, None]
        self.tip_zero = mat12_to44(arm["tip_zero_local_12"])
        self.error = (0.0, 0.0)

    @staticmethod
    def pose_error(actual, desired):
        return pose_error(actual, desired)

    def fk(self, q):
        matrix = np.eye(4)
        origins, directions = [], []
        for point, axis, angle in zip(self.points, self.axes, q):
            c, s = math.cos(angle), math.sin(angle)
            cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]],
                              [-axis[1], axis[0], 0.0]])
            rotation = np.eye(3) * c + s * cross + (1.0 - c) * np.outer(axis, axis)
            current = matrix[:3, :3]
            origins.append(current @ point + matrix[:3, 3])
            directions.append(current @ axis)
            relative = np.eye(4)
            relative[:3, :3] = rotation
            relative[:3, 3] = point - rotation @ point
            matrix = matrix @ relative
        pose = matrix @ self.tip_zero
        jacobian = np.vstack((np.cross(directions, pose[:3, 3] - np.asarray(origins)).T,
                              np.asarray(directions).T))
        return pose, jacobian

    def solve(self, target, seed, max_solutions, seed_count):
        rng = np.random.default_rng(721 if self.side == "A" else 722)
        seeds = [seed]
        seeds.extend(seed + np.array([0.0, d2, d3, d4, d5, 0.0])
                     for d2, d3, d4, d5 in ((0.6, -1.4, 0.8, 0.0), (-0.6, 1.4, -0.8, 0.0),
                                            (0.0, 0.0, math.pi, -1.5)))
        seeds.extend(rng.uniform(-math.pi, math.pi, (seed_count, 6)))
        results = []
        for start in seeds[:seed_count]:
            q = np.clip(start, self.lower, self.upper)
            damping = 1e-5
            for _ in range(100 if seed_count > 1 else 45):
                actual, jacobian = self.fk(q)
                dx = target[:3, 3] - actual[:3, 3]
                dw = _rotvec(target[:3, :3] @ actual[:3, :3].T)
                if np.linalg.norm(dx) < 5e-7 and np.linalg.norm(dw) < 2e-6:
                    winding = np.rint((seed - q) / (2 * math.pi))
                    winding = np.clip(winding, np.ceil((self.lower - q) / (2 * math.pi)),
                                      np.floor((self.upper - q) / (2 * math.pi)))
                    candidate = q + 2 * math.pi * winding
                    if not any(np.max(np.abs(candidate - old)) < 0.001 for old in results):
                        results.append(candidate)
                    break
                error = np.r_[dx, dw]
                delta = jacobian.T @ np.linalg.solve(
                    jacobian @ jacobian.T + damping * np.eye(6), error)
                if np.linalg.norm(delta, np.inf) > 0.35:
                    delta *= 0.35 / np.linalg.norm(delta, np.inf)
                improved = False
                for scale in (1.0, 0.5, 0.25):
                    nxt = np.clip(q + scale * delta, self.lower, self.upper)
                    test = self.fk(nxt)[0]
                    dp, dr = pose_error(test, target)
                    if dp * dp + dr * dr < float(error @ error):
                        q = nxt
                        improved = True
                        break
                if improved:
                    damping = max(1e-8, damping * 0.6)
                else:
                    damping *= 10.0
                    if damping > 0.1:
                        break
            if len(results) >= max_solutions:
                break
        return sorted(results, key=lambda q: float(np.linalg.norm(q - seed)))


def _rotvec(matrix3):
    """Rotation vector from a 3x3 rotation matrix (Rodrigues)."""
    trace = float(np.trace(matrix3))
    angle = math.acos(max(-1.0, min(1.0, (trace - 1.0) * 0.5)))
    if angle < 1e-12:
        return np.zeros(3)
    axis = np.array([matrix3[2, 1] - matrix3[1, 2],
                     matrix3[0, 2] - matrix3[2, 0],
                     matrix3[1, 0] - matrix3[0, 1]])
    return axis * (angle / (2.0 * math.sin(angle)))


class SimShim:
    """Narrow ``world.sim`` shim: the six methods the frozen planner really uses
    plus collection/check APIs required by ``handover_geometry.interarm``."""

    handle_world = -1
    simulation_stopped = 0
    objectspecialproperty_collidable = 1
    handle_single = -2

    def __init__(self, world):
        self.world = world
        self._collections = {}
        self._next_collection = 1

    # -- shape data -----------------------------------------------------------
    def getShapeBB(self, handle):
        row = self.world.corpus_by_handle[int(handle)]
        dims = [float(v) for v in row["bbox_dimensions_m"]]
        m = _matrix(row["bbox_local_pose"])
        return dims, [float(v) for v in mat44_to12(m)]

    def getShapeMesh(self, handle):
        return self.world.corpus_mesh(int(handle))

    def getObjectMatrix(self, handle, relative=-1):
        world = self.world._world_of(int(handle))
        if relative in (-1, None):
            return [float(v) for v in mat44_to12(world)]
        parent = self.world._world_of(int(relative))
        return [float(v) for v in mat44_to12(np.linalg.inv(parent) @ world)]

    def getObjectAlias(self, handle, options=0):
        return self.world.aliases.get(int(handle), str(handle))

    def getObjectParent(self, handle):
        return self.world._parent_of(int(handle))

    def setObjectParent(self, handle, parent, keep=True):
        self.world._set_parent(int(handle), parent)

    def setObjectMatrix(self, handle, flat, relative=-1):
        matrix = _matrix(flat)
        self.world._set_matrix(int(handle), matrix, relative)

    # -- joints ---------------------------------------------------------------
    def getJointPosition(self, handle):
        return self.world._get_joint(int(handle))

    def setJointPosition(self, handle, value):
        self.world._set_joint(int(handle), float(value))

    def getJointInterval(self, handle):
        side, key = self.world.joint_lookup[int(handle)]
        if key in ("jaw_opening", "jaw_follower"):
            return False, [0.0, 0.017]
        index = int(key)
        row = self.world.kin.data["arms"][side]["joints"][index - 1]
        return False, [float(row["interval"][0]), float(row["interval"][1])]

    # -- scene ----------------------------------------------------------------
    def getObject(self, path):
        return int(self.world.path_to_handle[path])

    def getObjectSpecialProperty(self, handle):
        return 1 if int(handle) in self.world.collidable_handles else 0

    def getSimulationState(self):
        return 0

    def getBoolParam(self, which):
        return False

    # -- raw pair queries -----------------------------------------------------
    def _collide_handles(self, a, b):
        hit, pair = self.world._check_pair_collision(a, b)
        return (1 if hit else 0), pair

    def _distance_handles(self, a, b, limit):
        found, value, pair = self.world._check_pair_distance(a, b, float(limit))
        data = [0.0] * 6 + [float(value)]
        return (1 if found else 0), data, pair

    def checkCollision(self, a, b):
        if a in self._collections or b in self._collections:
            return self._collide_collections(a, b)
        return self._collide_handles(a, b)

    def checkDistance(self, a, b, limit):
        if a in self._collections or b in self._collections:
            return self._distance_collections(a, b, limit)
        return self._distance_handles(a, b, limit)

    # -- collections ----------------------------------------------------------
    def createCollection(self, collection_type=1):
        cid = self._next_collection
        self._next_collection += 1
        self._collections[cid] = set()
        return cid

    def addItemToCollection(self, collection, item_type, handle, options=0):
        self._collections[collection].add(int(handle))

    def destroyCollection(self, collection):
        self._collections.pop(collection, None)

    def _expand(self, item):
        if item in self._collections:
            return sorted(self._collections[item])
        return [int(item)]

    def _collide_collections(self, a, b):
        for first in self._expand(a):
            for second in self._expand(b):
                if first == second:
                    continue
                hit, pair = self.world._check_pair_collision(first, second)
                if hit:
                    return 1, pair
        return 0, []

    def _distance_collections(self, a, b, limit):
        best, best_pair = float(limit), None
        for first in self._expand(a):
            for second in self._expand(b):
                if first == second:
                    continue
                found, value, pair = self.world._check_pair_distance(first, second, best)
                if found:
                    best, best_pair = value, pair
        if best_pair is None:
            return 0, [0.0] * 6 + [float(limit)], []
        return 1, [0.0] * 6 + [float(best)], best_pair


class PinocchioCoalWorld:
    """BridgeWorld-compatible world built only from frozen read-only assets."""

    def __init__(self, manifest_path=MANIFEST, kinematics=None, geometry=None):
        self.kin = kinematics or Kinematics()
        self.geo = geometry or CoalGeometry()
        self.pad = PadFaces(self.kin)
        self.query = NativeQuery(self.geo, self.pad)
        self.manifest = load_json(manifest_path)
        self.arms = self.manifest["arms"]
        self.parts = self.manifest["parts"]
        self.corpus = load_json(inputs.CORPUS / "scene" / "shapes.json")
        self.corpus_by_handle = {int(row["handle"]): row for row in self.corpus}
        self.corpus_rules = load_json(inputs.CORPUS / "scene" / "rules.json")
        self.handles = sorted(self.corpus_by_handle)
        self.aliases = {}
        for row in self.corpus:
            alias = row.get("alias") or ""
            self.aliases[int(row["handle"])] = alias.split("/")[-1] if alias else str(row["handle"])
        self.collidable_handles = {int(row["handle"]) for row in self.corpus
                                   if row.get("collidable", True)}
        self.offsets = {}
        for name, row in self.parts.items():
            base = np.eye(4)
            base[:3, 3] = [float(v) for v in row["initial_bottom_m"]]
            mesh = _matrix(row["initial_mesh_pose"])
            self.offsets[name] = np.linalg.inv(base) @ mesh
        self.home_parents = {name: int(self.manifest["board"]["handle"])
                             for name in self.parts}
        # --- state
        self._q = {side: np.asarray(self.arms[side]["initial_q"], dtype=float)
                   for side in ("A", "B")}
        self._jaw = {side: float(self.arms[side]["initial_jaw_q_m"]) for side in ("A", "B")}
        self._parts = {}
        for name, row in self.parts.items():
            self._parts[name] = {"owner": None, "binding": None,
                                 "pose": self._mesh_pose(name, np.asarray(
                                     row["initial_bottom_m"], dtype=float))}
        self._cache = None
        self._tcp_cache = None
        self._dirty = True
        # --- chains / sim
        self.chains = {side: CoalChain(self.kin, side) for side in ("A", "B")}
        self.sim = SimShim(self)
        self._failed_bridge_edges = OrderedDict()
        self._collection_next = 1
        # --- r3a_perf hot-path switches / counters (Step-1 and Step-3 evidence)
        # ``pair_scan``: "vectorized" (default, planning path) or "legacy" (frozen
        # R3a pair loop, kept for the single-variable incremental ablation).
        self.pair_scan = "vectorized"
        self._pair_keys = [(a, b) if a < b else (b, a)
                           for a, b in self.geo.tested_pairs]
        self.stats = {
            "samples": 0,
            "coll_queries": 0,
            "coll_queries_candidates": 0,
            "coll_queries_skipped_allowed": 0,
            "collision_rejections": 0,
            "dist_queries": 0,
        }
        # --- handle tables
        self.joint_lookup = {}
        self.path_to_handle = {}
        for side, arm in self.arms.items():
            for index, row in enumerate(arm["joints"], start=1):
                self.joint_lookup[int(row["handle"])] = (side, index)
                self.path_to_handle[row["path"]] = int(row["handle"])
            self.joint_lookup[int(arm["jaw_opening"]["handle"])] = (side, "jaw_opening")
            self.joint_lookup[int(arm["jaw_follower"]["handle"])] = (side, "jaw_follower")
            for key in ("root", "tool", "tcp", "flange", "mount"):
                row = arm.get(key)
                if isinstance(row, dict) and "handle" in row:
                    self.path_to_handle[row["path"]] = int(row["handle"])
        for name, row in self.parts.items():
            self.path_to_handle[row["path"]] = int(row["handle"])
        for row in self.manifest["environment_shapes"]:
            self.path_to_handle[row["path"]] = int(row["handle"])
        self.board_handle = int(self.manifest["board"]["handle"])
        self._configure_query()
        self._ik_impl = self._ik
        self._batch_impl = self._batch_check
        self.ik = self._ik_impl
        self.batch_check = self._batch_impl

    # ------------------------------------------------------------ state cache
    def _invalidate(self):
        self._cache = None
        self._tcp_cache = None
        self._dirty = True

    def _state_dict(self):
        parts = {}
        for name, row in self._parts.items():
            entry = {"owner": row["owner"],
                     "pose": row["pose"].tolist()}
            if row["owner"]:
                entry["binding"] = row["binding"].tolist()
            parts[name] = entry
        return {"q": {side: self._q[side].tolist() for side in ("A", "B")},
                "jaw": dict(self._jaw), "parts": parts}

    def _worlds(self):
        if self._cache is not None:
            return self._cache, self._tcp_cache
        worlds, tcp, _q = self.kin.evaluate(self._state_dict())
        self._cache, self._tcp_cache = worlds, tcp
        self._dirty = False
        return worlds, tcp

    def _world_of(self, handle):
        worlds, tcp = self._worlds()
        if handle in worlds:
            return worlds[handle]
        if handle in self.joint_lookup:
            side, key = self.joint_lookup[handle]
            data = self.kin.forward(self.kin.pack_q(self._q, self._jaw))
            if key in ("jaw_opening", "jaw_follower"):
                return data.oMi[self.kin.joint_ids[(side, key)]].homogeneous
            return data.oMi[self.kin.joint_ids[(side, int(key))]].homogeneous
        for side in ("A", "B"):
            if handle == int(self.arms[side]["tcp"]["handle"]):
                return tcp[side]
        row = self.manifest["board"]
        if handle == int(row["handle"]):
            return self.env_matrix(int(row["handle"]))
        raise KeyError(f"unknown object handle {handle}")

    def env_matrix(self, handle):
        worlds = self.kin.shape_worlds(self.kin.pack_q(self._q, self._jaw))
        return worlds[int(handle)]

    def _get_joint(self, handle):
        side, key = self.joint_lookup[int(handle)]
        if key in ("jaw_opening", "jaw_follower"):
            return float(self._jaw[side])
        return float(self._q[side][int(key) - 1])

    def _set_joint(self, handle, value):
        side, key = self.joint_lookup[int(handle)]
        if key in ("jaw_opening", "jaw_follower"):
            self._jaw[side] = float(value)
        else:
            q = self._q[side].copy()
            q[int(key) - 1] = float(value)
            self._q[side] = q
        self._invalidate()

    def _parent_of(self, handle):
        for name, row in self.parts.items():
            if int(row["handle"]) == handle:
                owner = self._parts[name]["owner"]
                if owner:
                    return int(self.arms[owner]["tcp"]["handle"])
                return self.home_parents[name]
        return self.board_handle

    def _set_parent(self, handle, parent):
        for name, row in self.parts.items():
            if int(row["handle"]) == handle:
                current = self._world_of(handle)
                owner = None
                for side in ("A", "B"):
                    if parent == int(self.arms[side]["tcp"]["handle"]):
                        owner = side
                self._parts[name]["owner"] = owner
                if owner:
                    self._parts[name]["binding"] = np.linalg.inv(
                        self._world_of(int(self.arms[owner]["tcp"]["handle"]))) @ current
                else:
                    self._parts[name]["pose"] = current
                self._invalidate()
                return
        raise KeyError(f"setObjectParent on non-part handle {handle}")

    def _set_matrix(self, handle, matrix, relative=-1):
        for name, row in self.parts.items():
            if int(row["handle"]) == handle:
                if relative in (-1, None):
                    if self._parts[name]["owner"]:
                        owner = self._parts[name]["owner"]
                        tcp = self._world_of(int(self.arms[owner]["tcp"]["handle"]))
                        self._parts[name]["binding"] = np.linalg.inv(tcp) @ matrix
                    else:
                        self._parts[name]["pose"] = matrix
                else:
                    self._parts[name]["binding"] = matrix
                self._invalidate()
                return
        raise KeyError(f"setObjectMatrix on non-part handle {handle}")

    # ------------------------------------------------------------ kinematics
    def q(self, side):
        return np.asarray(self._q[side], dtype=float).copy()

    def setq(self, side, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite joint positions")
        chain = self.chains[side]
        if np.any(q < chain.lower - 1e-8) or np.any(q > chain.upper + 1e-8):
            raise ValueError(f"{side} joint configuration exceeds native joint limits")
        self._q[side] = q
        self._invalidate()

    def tcp(self, side):
        worlds, tcp = self._worlds()
        return tcp[side].copy()

    def jaw(self, side, value):
        value = float(value)
        if not 0.0 <= value <= 0.017 + 1e-10:
            raise ValueError("Jaw position exceeds declared native interval")
        self._jaw[side] = value
        self._invalidate()

    def _mesh_world(self, name):
        row = self._parts[name]
        if row["owner"]:
            tcp = self._world_of(int(self.arms[row["owner"]]["tcp"]["handle"]))
            return tcp @ row["binding"]
        return row["pose"].copy()

    def bottom(self, name):
        return self._mesh_world(name) @ np.linalg.inv(self.offsets[name])

    def set_bottom(self, name, world_bottom):
        pose = _matrix(world_bottom)
        self._parts[name]["pose"] = pose @ self.offsets[name]
        self._parts[name]["owner"] = None
        self._invalidate()

    def attach(self, name, side):
        initial = self.bottom(name)
        self._parts[name]["owner"] = side
        self._parts[name]["binding"] = np.linalg.inv(self.tcp(side)) @ self._parts[name]["pose"]
        self._invalidate()
        drift, angle = pose_error(self.bottom(name), initial)
        if drift > 1e-5 or angle > 2e-4:
            raise RuntimeError(f"Invalid {name} attachment transform {drift} m, {angle} rad")
        return drift

    def _mesh_pose(self, name, world_bottom):
        return _matrix(world_bottom) @ self.offsets[name]

    def corpus_mesh(self, handle):
        """Triangle soup of a frozen corpus mesh (same OBJ the native engine uses)."""
        handle = int(handle)
        if not hasattr(self, "_mesh_cache"):
            self._mesh_cache = {}
        if handle in self._mesh_cache:
            return self._mesh_cache[handle]
        row = self.corpus_by_handle[handle]
        vertices, triangles = [], []
        with open(inputs.CORPUS / row["mesh"]["file"], "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("v "):
                    parts = line.split()
                    vertices.extend([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith("f "):
                    parts = line.split()
                    if len(parts) < 4:
                        continue
                    triangles.extend(int(p.split("/")[0]) - 1 for p in parts[1:4])
        payload = (vertices, triangles, [])
        self._mesh_cache[handle] = payload
        return payload

    # ------------------------------------------------------------ queries
    def _seat_target(self, name, field):
        pose = np.eye(4)
        pose[:3, 3] = [float(v) for v in self.parts[name][field]]
        return mat44_to12(pose @ self.offsets[name])

    def _configure_query(self):
        board = self.board_handle
        board_matrix = self._world_of(board)
        seats = []
        for name, row in self.parts.items():
            handle = int(row["handle"])
            seats.append([handle, board, self._seat_target(name, "initial_bottom_m"),
                          mat44_to12(board_matrix)])
            if abs(float(row["target_bottom_m"][2]) - 0.002) < 1e-5:
                seats.append([handle, board, self._seat_target(name, "target_bottom_m"),
                              mat44_to12(board_matrix)])
        deck = "Bridge_deck_12x4"
        for upper, lower in (("Orange", "Blue"), ("Green", "Red")):
            for index in (1, 2):
                first, second = f"{upper}_{index:02}", f"{lower}_{index:02}"
                seats.append([int(self.parts[first]["handle"]), int(self.parts[second]["handle"]),
                              self._seat_target(first, "target_bottom_m"),
                              self._seat_target(second, "target_bottom_m")])
                seats.append([int(self.parts[deck]["handle"]), int(self.parts[first]["handle"]),
                              self._seat_target(deck, "target_bottom_m"),
                              self._seat_target(first, "target_bottom_m")])
        self._seats = seats
        self.geometry_scope = {
            "active": len(self.handles),
            "tested_pairs": len(self.geo.tested_pairs),
            "inactive_original_flags": sorted(set(self.handles) - self.collidable_handles),
            "structural": [list(row) for row in self.corpus_rules["structural_exclusions"]],
            "clearance_only_excluded_pairs": [list(row) for row in
                                              self.corpus_rules["distance_excluded_pairs"]],
        }
        self.handle_roles = {int(row["handle"]): {"role": row.get("role"),
                                                  "side": row.get("side"),
                                                  "joint_group": row.get("joint_group")}
                             for row in self.corpus}
        self.inactive_collision_handles = self.geometry_scope["inactive_original_flags"]
        self._names = {handle: f"{self.aliases[handle]} [#{handle}]"
                       for handle in self.handles}
        self.query_registration = {
            "shape_count": len(self.handles),
            "pair_count": len(self.geo.tested_pairs),
            "seat_count": len(self._seats),
            "distance_excluded_pair_count": len(self.geo.distance_excluded),
        }

    def _allowed(self, worlds, contacts):
        allowed = {}
        for a, b in contacts:
            allowed[(int(a), int(b)) if int(a) < int(b) else (int(b), int(a))] = "declared_contact"
        for a, b, a_target, b_target in self._seats:
            if equal_seat(mat44_to12(worlds[a]), a_target) and \
                    equal_seat(mat44_to12(worlds[b]), b_target):
                key = (a, b) if a < b else (b, a)
                allowed[key] = "nominal_seat"
        return allowed

    def _sample_current(self, contacts=(), limit=DISTANCE_LIMIT, measure=True,
                        filtered_clearance=False, all_collisions=False,
                        record_allowed_collisions=False):
        """Real 2C per-sample predicate (see ``_evaluate_state`` / ``_batch_check``).

        Two r3a_perf switches, both invisible to the planner semantics:

        ``record_allowed_collisions``
          * ``False`` (planning default): a pair that the *current* state already
            permits (``declared_contact`` / ``pad_face`` / ``nominal_seat``) is not
            sent to the exact ``coal.collide(a, b)`` kernel.  A permitted pair can
            never reject the sample, so this only removes diagnostics work.  The
            result states that explicitly: ``allowed_collisions_recorded=False``
            and ``allowed_collisions="not_collected"`` (never a fake empty list).
          * ``True`` (diagnostic): the exact kinematic collision query is executed
            for every AABB-gated pair and the permitted hit list is returned,
            exactly like the frozen R3a backend.

        ``pair_scan``
          * ``"legacy"``: the frozen R3a ``for every tested pair`` loop (kept
            verbatim for the Step-1 incremental ablation).
          * ``"vectorized"`` (default): two *independent* ``np.flatnonzero``
            masks -- the collision candidate mask ``lower_pairs <= GATE_EPS`` and
            the distance candidate mask ``lower_pairs < limit`` are never the same
            mask, so objects outside the collision gate are still considered for
            the nearest-distance query (no missed positive clearance).  The
            collision pass only visits the AABB-gated pairs; the distance pass
            keeps the exact frozen order and the sequential ``best``/``raw_best``
            updates.

        ``checkFaces`` (pad faces), the unpermitted-collision rejection, the
        distance branch, ``stop_at_failure`` / ``first_failure`` ordering and the
        AABB gate are untouched.
        """
        if self.pair_scan == "legacy":
            return self._sample_current_legacy(
                contacts, limit, measure, filtered_clearance, all_collisions,
                record_allowed_collisions)
        return self._sample_current_vectorized(
            contacts, limit, measure, filtered_clearance, all_collisions,
            record_allowed_collisions)

    def _sample_current_legacy(self, contacts=(), limit=DISTANCE_LIMIT, measure=True,
                               filtered_clearance=False, all_collisions=False,
                               record_allowed_collisions=False):
        """Frozen R3a pair loop (only ``record_allowed_collisions`` added)."""
        worlds, _tcp = self._worlds()
        self.geo.apply(worlds)
        lower_pairs = self.geo.lower_pairs(worlds)
        allowed = self._allowed(worlds, contacts)
        best = float(limit)
        nearest = None
        raw_best = float(limit)
        raw_nearest = None
        scope = ("not_measured" if not measure else
                 ("external_filtered" if filtered_clearance else "all_active_pairs"))
        collisions = 0
        collisions_candidates = 0
        collisions_skipped = 0
        distances = 0
        aabb_passed = 0
        allowed_collisions = []
        rejected = []
        for index, (a, b) in enumerate(self.geo.tested_pairs):
            lower = float(lower_pairs[index])
            permit = allowed.get((a, b) if a < b else (b, a))
            if lower <= K.GATE_EPS:
                collisions_candidates += 1
                if permit and not record_allowed_collisions:
                    collisions_skipped += 1
                else:
                    collisions += 1
                    if self.geo.collide(a, b):
                        if permit:
                            allowed_collisions.append({"a": a, "b": b, "permit": permit})
                        else:
                            rejected.append({"a": a, "b": b})
                            if not all_collisions:
                                break
            else:
                aabb_passed += 1
            if measure and not permit:
                internal = filtered_clearance and ((a, b) if a < b else (b, a)) in \
                    self.geo.distance_excluded
                search_limit = raw_best if internal else best
                if lower < search_limit:
                    distances += 1
                    value = self.geo.distance(a, b)
                    if value <= search_limit:
                        if not internal:
                            best = value
                            nearest = (a, b)
                        if filtered_clearance and value < raw_best:
                            raw_best = value
                            raw_nearest = (a, b)
        self._record_stats(collisions, collisions_candidates, collisions_skipped,
                           distances, len(rejected))
        return self._sample_result(measure, filtered_clearance, scope, best, nearest,
                                   raw_best, raw_nearest, collisions,
                                   collisions_candidates, collisions_skipped,
                                   distances, aabb_passed, allowed_collisions, rejected,
                                   record_allowed_collisions, all_collisions)

    def _sample_current_vectorized(self, contacts=(), limit=DISTANCE_LIMIT, measure=True,
                                   filtered_clearance=False, all_collisions=False,
                                   record_allowed_collisions=False):
        """Vectorised AABB candidate separation; frozen numeric semantics."""
        worlds, _tcp = self._worlds()
        self.geo.apply(worlds)
        lower_pairs = self.geo.lower_pairs(worlds)
        allowed = self._allowed(worlds, contacts)
        pairs = self.geo.tested_pairs
        keys = self._pair_keys
        distances_excluded = self.geo.distance_excluded
        collide = self.geo.collide
        distance = self.geo.distance
        # iron rule: the collision candidate mask and the distance candidate mask
        # are computed independently; the distance mask never reuses the AABB gate
        gated = np.flatnonzero(lower_pairs <= K.GATE_EPS)
        best = float(limit)
        nearest = None
        raw_best = float(limit)
        raw_nearest = None
        scope = ("not_measured" if not measure else
                 ("external_filtered" if filtered_clearance else "all_active_pairs"))
        collisions = 0
        collisions_skipped = 0
        distances = 0
        allowed_collisions = []
        rejected = []
        break_index = None
        for position in gated:
            index = int(position)
            a, b = pairs[index]
            permit = allowed.get(keys[index])
            if permit and not record_allowed_collisions:
                collisions_skipped += 1
                continue
            collisions += 1
            if collide(a, b):
                if permit:
                    allowed_collisions.append({"a": a, "b": b, "permit": permit})
                else:
                    rejected.append({"a": a, "b": b})
                    if not all_collisions:
                        break_index = index
                        break
        stop = len(pairs) if break_index is None else break_index + 1
        gated_upto = int(np.searchsorted(gated, stop))
        collisions_candidates = gated_upto
        aabb_passed = stop - gated_upto
        if measure:
            # second, independent candidate mask: no reuse of the collision gate
            upper = len(pairs) if break_index is None else break_index
            candidates = np.flatnonzero(lower_pairs < float(limit))
            for position in candidates:
                index = int(position)
                if index >= upper:
                    break
                a, b = pairs[index]
                permit = allowed.get(keys[index])
                if permit:
                    continue
                internal = filtered_clearance and keys[index] in distances_excluded
                search_limit = raw_best if internal else best
                if float(lower_pairs[index]) < search_limit:
                    distances += 1
                    value = distance(a, b)
                    if value <= search_limit:
                        if not internal:
                            best = value
                            nearest = (a, b)
                        if filtered_clearance and value < raw_best:
                            raw_best = value
                            raw_nearest = (a, b)
        self._record_stats(collisions, collisions_candidates, collisions_skipped,
                           distances, len(rejected))
        return self._sample_result(measure, filtered_clearance, scope, best, nearest,
                                   raw_best, raw_nearest, collisions,
                                   collisions_candidates, collisions_skipped,
                                   distances, aabb_passed, allowed_collisions, rejected,
                                   record_allowed_collisions, all_collisions)

    def _record_stats(self, collisions, candidates, skipped, distances, rejections):
        stats = self.stats
        stats["samples"] += 1
        stats["coll_queries"] += collisions
        stats["coll_queries_candidates"] += candidates
        stats["coll_queries_skipped_allowed"] += skipped
        stats["collision_rejections"] += rejections
        stats["dist_queries"] += distances

    @staticmethod
    def _sample_result(measure, filtered_clearance, scope, best, nearest, raw_best,
                       raw_nearest, collisions, collisions_candidates, collisions_skipped,
                       distances, aabb_passed, allowed_collisions, rejected,
                       record_allowed_collisions, all_collisions):
        result = {
            "ok": not rejected,
            "minimum_distance_m": best if measure else "not_measured",
            "pair_handles": list(nearest) if nearest else None,
            "distance_is_lower_bound": bool(measure and nearest is None),
            "clearance_scope": scope,
            "coll_queries": collisions,
            "coll_queries_candidates": collisions_candidates,
            "coll_queries_skipped_allowed": collisions_skipped,
            "dist_queries": distances,
            "aabb_separated": aabb_passed,
            "allowed_collisions_recorded": bool(record_allowed_collisions),
            "allowed_collisions": (allowed_collisions if record_allowed_collisions
                                   else "not_collected"),
        }
        if rejected:
            result["kind"] = "native_collision"
            result["pair_handles"] = [rejected[0]["a"], rejected[0]["b"]]
            if all_collisions:
                result["collisions"] = rejected
            if measure and filtered_clearance:
                result["unfiltered_minimum_distance_m"] = 0.0
                result["unfiltered_pair_handles"] = result["pair_handles"]
                result["unfiltered_distance_is_lower_bound"] = False
        elif measure and filtered_clearance:
            result["unfiltered_minimum_distance_m"] = raw_best
            result["unfiltered_pair_handles"] = list(raw_nearest) if raw_nearest else None
            result["unfiltered_distance_is_lower_bound"] = raw_nearest is None
        return result

    def _label(self, row):
        raw = row.get("pair_handles")
        row["pair"] = [self._names.get(int(h), str(h)) for h in raw] if raw else None
        raws = row.get("unfiltered_pair_handles")
        if "unfiltered_minimum_distance_m" in row:
            row["unfiltered_pair"] = ([self._names.get(int(h), str(h)) for h in raws]
                                      if raws else None)
        return row

    # ------------------------------------------------------------ raw pairs
    def _pair_worlds(self, a, b):
        return self._world_of(int(a)), self._world_of(int(b))

    def _check_pair_collision(self, a, b):
        wa, wb = self._pair_worlds(a, b)
        objects = self.geo.objects
        objects[int(a)].setTransform(self.geo.coal.Transform3s(
            np.ascontiguousarray(wa[:3, :3]), np.ascontiguousarray(wa[:3, 3])))
        objects[int(b)].setTransform(self.geo.coal.Transform3s(
            np.ascontiguousarray(wb[:3, :3]), np.ascontiguousarray(wb[:3, 3])))
        hit = self.geo.collide(int(a), int(b))
        return hit, [int(a), int(b)]

    def _check_pair_distance(self, a, b, limit):
        wa, wb = self._pair_worlds(a, b)
        objects = self.geo.objects
        objects[int(a)].setTransform(self.geo.coal.Transform3s(
            np.ascontiguousarray(wa[:3, :3]), np.ascontiguousarray(wa[:3, 3])))
        objects[int(b)].setTransform(self.geo.coal.Transform3s(
            np.ascontiguousarray(wb[:3, :3]), np.ascontiguousarray(wb[:3, 3])))
        value = self.geo.distance(int(a), int(b))
        return (value <= float(limit), value, [int(a), int(b)])

    # ------------------------------------------------------------ state API
    def state(self):
        worlds, tcp = self._worlds()
        parts = {}
        for name, row in self._parts.items():
            entry = {"pose": self._mesh_world(name).tolist()}
            if row["owner"]:
                entry["owner"] = row["owner"]
                entry["binding"] = row["binding"].tolist()
                entry["parent"] = int(self.arms[row["owner"]]["tcp"]["handle"])
            else:
                entry["owner"] = None
                entry["parent"] = self.home_parents[name]
            parts[name] = entry
        return {"q": {side: self._q[side].tolist() for side in ("A", "B")},
                "jaw": dict(self._jaw),
                "follower": dict(self._jaw),
                "parts": parts, "allow": [], "measure_distance": True}

    def _validate_flat(self, pose, name=""):
        m = _matrix(pose)
        if not np.isfinite(m).all():
            raise ValueError(f"non-finite pose {name}")
        if np.max(np.abs(m[:3, :3].T @ m[:3, :3] - np.eye(3))) > 1e-5:
            raise ValueError(f"non-orthonormal pose {name}")
        if abs(np.linalg.det(m[:3, :3]) - 1.0) > 1e-5:
            raise ValueError(f"non-rigid pose {name}")
        return m

    def _prepare(self, state):
        if set(state.get("q", {})) != {"A", "B"} or set(state.get("jaw", {})) != {"A", "B"} \
                or set(state.get("parts", {})) != set(self.parts):
            raise ValueError("Full sampled state requires both arms, both jaws and every part")
        out = {"q": {}, "jaw": {}, "parts": {}, "allow": [],
               "measure_distance": bool(state.get("measure_distance", True))}
        for side in ("A", "B"):
            joints = np.asarray(state["q"][side], dtype=float)
            if joints.shape != (6,) or not np.isfinite(joints).all():
                raise ValueError(f"{side} joint sample is not six finite values")
            chain = self.chains[side]
            if np.any(joints < chain.lower - 1e-8) or np.any(joints > chain.upper + 1e-8):
                raise ValueError(f"{side} sample exceeds joint limits")
            value = float(state["jaw"][side])
            if not 0.0 <= value <= 0.017 + 1e-10:
                raise ValueError(f"{side} sample exceeds jaw limits")
            out["q"][side] = joints
            out["jaw"][side] = value
        for name, row in state["parts"].items():
            owner = row.get("owner")
            if owner is None:
                out["parts"][name] = {"pose": self._validate_flat(row["pose"], name)}
            elif owner in ("A", "B"):
                binding = self._validate_flat(row["binding"], name)
                out["parts"][name] = {"owner": owner, "binding": binding}
            else:
                raise ValueError(f"Unknown owner {owner} for {name}")
        if state.get("allow"):
            contacts = []
            for a, b in state["allow"]:
                a, b = int(a), int(b)
                if a == b or a not in self._names or b not in self._names:
                    raise ValueError("Invalid collision-contact pair")
                contacts.append([a, b])
            out["allow"] = contacts
        if state.get("faces"):
            out["faces"] = [{"side": row["side"], "part": row["part"],
                             "axis": int(row["axis"])} for row in state["faces"]]
        targets = state.get("tcp_targets") or state.get("expected_tcp")
        if targets:
            out["tcp_targets"] = {side: self._validate_flat(pose) for side, pose in targets.items()}
        if state.get("follower"):
            out["follower"] = {side: float(value) for side, value in state["follower"].items()}
        return out

    def _apply_prepared(self, prepared, enforce=False):
        saved = self._snapshot()
        try:
            for side in ("A", "B"):
                q = prepared["q"][side]
                self._q[side] = q.copy()
                self._jaw[side] = prepared["jaw"][side]
            self._invalidate()
            shifts = []
            for name, row in prepared["parts"].items():
                owner = row.get("owner")
                parent = owner if owner else None
                previous_owner = self._parts[name]["owner"]
                if enforce:
                    before = self._mesh_world(name)
                    destination = (self.tcp(owner) @ row["binding"]) if owner else row["pose"]
                    problem = matrix_check(before, destination, "binding_mismatch",
                                           position_tolerance=1e-5)
                    if problem:
                        problem["part"] = name
                        self._restore_snapshot(saved)
                        return problem
                    if previous_owner != owner:
                        if owner:
                            self._parts[name]["binding"] = row["binding"]
                        else:
                            self._parts[name]["pose"] = row["pose"]
                        self._parts[name]["owner"] = owner
                        self._invalidate()
                        after = self._mesh_world(name)
                        error = pose_error(before, after)
                        if error[0] > 1e-5 or error[1] > 2e-4:
                            self._restore_snapshot(saved)
                            return {"ok": False, "kind": "transfer_world_pose_jump",
                                    "part": name, "position_error_m": error[0],
                                    "angular_error_rad": error[1]}
                        shifts.append({"part": name, "old_parent": previous_owner,
                                       "new_parent": owner,
                                       "position_error_m": error[0],
                                       "angular_error_rad": error[1]})
                else:
                    if owner:
                        self._parts[name]["owner"] = owner
                        self._parts[name]["binding"] = row["binding"]
                    else:
                        self._parts[name]["owner"] = None
                        self._parts[name]["binding"] = None
                        self._parts[name]["pose"] = row["pose"]
            self._invalidate()
            tcp = {side: mat44_to12(self.tcp(side)) for side in ("A", "B")}
            targets = prepared.get("tcp_targets") or {}
            for side, expected in targets.items():
                problem = matrix_check(self.tcp(side), expected, "native_fk_mismatch",
                                       position_tolerance=5e-5)
                if problem:
                    problem["arm"] = side
                    self._restore_snapshot(saved)
                    return problem
            return {"ok": True, "tcp": tcp, "transfers": shifts}
        except Exception:
            self._restore_snapshot(saved)
            raise

    def _snapshot(self):
        return {"q": {s: self._q[s].copy() for s in ("A", "B")},
                "jaw": dict(self._jaw),
                "parts": {name: {"owner": row["owner"],
                                 "binding": None if row["binding"] is None else row["binding"].copy(),
                                 "pose": row["pose"].copy()}
                          for name, row in self._parts.items()}}

    def _restore_snapshot(self, saved):
        self._q = {s: saved["q"][s].copy() for s in ("A", "B")}
        self._jaw = dict(saved["jaw"])
        self._parts = {name: {"owner": row["owner"],
                              "binding": None if row["binding"] is None else row["binding"].copy(),
                              "pose": row["pose"].copy()}
                       for name, row in saved["parts"].items()}
        self._invalidate()

    def apply_state(self, state, enforce_transfer=False):
        prepared = self._prepare(state)
        return self._apply_prepared(prepared, enforce=enforce_transfer)

    # ------------------------------------------------------------ IK
    def _ik(self, side, target, seed=None, max_solutions=1, seed_count=1):
        target = _matrix(target)
        seed = self.q(side) if seed is None else np.asarray(seed, dtype=float)
        return self.chains[side].solve(target, seed, max_solutions, seed_count)

    # ------------------------------------------------------------ single/batch
    def check(self, allow=(), requested_distance_m=DISTANCE_LIMIT, *, measure=True,
              filtered_clearance=False, all_collisions=False,
              record_allowed_collisions=False):
        result = self._sample_current(contacts=list(allow),
                                      limit=requested_distance_m, measure=measure,
                                      filtered_clearance=filtered_clearance,
                                      all_collisions=all_collisions,
                                      record_allowed_collisions=record_allowed_collisions)
        self._label(result)
        return _jsonable(result)

    def _evaluate_state(self, state, requested_distance_m, measure_override,
                        filtered_override, all_override, record_allowed_collisions=False):
        prepared = self._prepare(state)
        apply_result = self._apply_prepared(prepared, enforce=False)
        tcp = apply_result["tcp"]
        faces_records, face_allowed = self.pad.check(self._worlds()[0],
                                                    prepared.get("faces", []))
        if face_allowed is None:
            row = {"ok": False, "kind": "pad_face_mismatch", "faces": faces_records,
                   "minimum_distance_m": "not_measured", "clearance_scope": "not_measured",
                   "pair_handles": None, "distance_is_lower_bound": False,
                   "coll_queries": 0, "dist_queries": 0, "aabb_separated": 0,
                   "coll_queries_candidates": 0, "coll_queries_skipped_allowed": 0,
                   "allowed_collisions_recorded": bool(record_allowed_collisions),
                   "allowed_collisions": ([] if record_allowed_collisions
                                          else "not_collected")}
        else:
            contacts = list(prepared.get("allow", [])) + list(face_allowed)
            measure = prepared["measure_distance"] if measure_override is None else measure_override
            row = self._sample_current(contacts=contacts, limit=requested_distance_m,
                                       measure=bool(measure),
                                       filtered_clearance=filtered_override,
                                       all_collisions=all_override,
                                       record_allowed_collisions=record_allowed_collisions)
            row["faces"] = faces_records
        row["tcp"] = tcp
        row["ok"] = bool(row["ok"])
        if not row["ok"]:
            row.setdefault("kind", "native_collision")
        self._label(row)
        return _jsonable(row)

    def _batch_check(self, states, *, requested_distance_m=DISTANCE_LIMIT,
                     stop_at_failure=True, heartbeat=None, batch_size=48,
                     deadline=None, measure=None, filtered_clearance=False,
                     all_collisions=False, record_allowed_collisions=False):
        clock = time.monotonic
        saved = self._snapshot()
        rows = []
        first_failure = None
        timing = {"rpc_seconds": 0.0, "serialization_seconds": 0.0, "log_seconds": 0.0,
                  "state_fk_seconds": 0.0, "face_seconds": 0.0, "geometry_seconds": 0.0,
                  "collision_seconds": 0.0, "distance_seconds": 0.0, "aabb_seconds": 0.0,
                  "restore_seconds": 0.0, "native_seconds": 0.0}
        total_begin = clock()
        try:
            position = 0
            while position < len(states):
                stop = min(position + max(1, int(batch_size)), len(states))
                for index in range(position, stop):
                    if deadline is not None and clock() >= deadline:
                        return {"ok": False, "rows": rows, "first_failure": first_failure,
                                "error": "native_batch_deadline", "timing": timing,
                                "restored": True}
                    began = clock()
                    row = self._evaluate_state(states[index], requested_distance_m, measure,
                                               filtered_clearance, all_collisions,
                                               record_allowed_collisions)
                    timing["native_seconds"] += clock() - began
                    rows.append(row)
                    if not row["ok"]:
                        if first_failure is None:
                            first_failure = index
                        if stop_at_failure:
                            break
                if heartbeat:
                    log_begin = clock()
                    heartbeat({"sampled": len(rows), "total": len(states),
                               "first_failure": first_failure})
                    timing["log_seconds"] += clock() - log_begin
                if first_failure is not None and stop_at_failure:
                    break
                position = stop
        finally:
            restore_begin = clock()
            self._restore_snapshot(saved)
            timing["restore_seconds"] = clock() - restore_begin
            timing["native_seconds"] = clock() - total_begin
        return {"ok": first_failure is None and len(rows) == len(states),
                "rows": rows, "first_failure": first_failure,
                "timing": timing, "restored": True}


def make_pinocchio_coal_world(spec=None, **kwargs):
    """World factory for ``p3_engine.make_world(world_factory=...)``."""
    return PinocchioCoalWorld(**kwargs)
