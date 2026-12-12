"""Evaluate dual-arm FK, mesh distances, support seats and finger contacts with Pinocchio and Coal."""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import numpy as np
import pinocchio as pin
import bridge_inputs as inputs
DISTANCE_LIMIT = 0.05
GATE_EPS = 1e-10
SEAT_TOL_TRANSLATION = 1e-10
SEAT_TOL_ANGLE = 2e-4
PAD_FACE_TOL = 1e-4
PAD_FACE_BAND = 1e-8


def mat12_to44(flat):
    m = np.eye(4)
    m[:3, :] = np.asarray(flat, dtype=float).reshape(3, 4)
    return m


def mat44_to12(m):
    return np.asarray(m, dtype=float)[:3].reshape(-1)


def pose_error(a, b):
    dp = float(np.linalg.norm(np.asarray(a)[:3, 3] - np.asarray(b)[:3, 3]))
    ra, rb = np.asarray(a)[:3, :3], np.asarray(b)[:3, :3]
    trace = float(np.trace(ra @ rb.T))
    dr = float(math.acos(max(-1.0, min(1.0, (trace - 1.0) * 0.5))))
    return dp, dr


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _quat_matrix(quat):
    x, y, z, w = [float(v) for v in quat]
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _matrix3x4(value):
    array = np.asarray(value, dtype=np.float64)
    if array.size == 16:
        return array.reshape(4, 4)[:3].reshape(-1)
    return array.reshape(3, 4).reshape(-1)


def equal_seat(first_flat, second_flat):
    """Exact port of ``equalSeat`` from the frozen Lua predicate."""
    a = np.asarray(first_flat, dtype=np.float64).reshape(3, 4)
    b = np.asarray(second_flat, dtype=np.float64).reshape(3, 4)
    square = 0.0
    trace = 0.0
    for row in range(3):
        for col in range(4):
            if col == 3:
                square += (a[row, col] - b[row, col]) ** 2
            else:
                trace += a[row, col] * b[row, col]
    return (square <= SEAT_TOL_TRANSLATION
            and (trace - 1.0) * 0.5 >= math.cos(SEAT_TOL_ANGLE))


class Kinematics:
    """Pinocchio model of both arms (16 DoF) with per-shape body offsets."""

    def __init__(self, kinematics_path=None, corpus=None):
        path = Path(kinematics_path or (inputs.EXCHANGE / "ur5e_dual_kinematics.json"))
        self.source = path
        data = load_json(path)
        self.data = data
        self.scene_sha256 = data["scene_sha256"]
        self.model = pin.Model()
        self.joint_ids = {}
        self.joint_names = []
        self.lower = {}
        self.upper = {}
        shapes = {int(row["handle"]): row for row in data["shape_table"]}
        self.shape_rows = shapes
        self.part_names = list(data["parts"].keys())
        self.parts = data["parts"]
        self.env = {int(k): mat12_to44(v) for k, v in data["environment_world_12"].items()}
        self.body = {}
        self.shape_handles = sorted(shapes)
        # ---- build branches
        for side in ("A", "B"):
            arm = data["arms"][side]
            g = [mat12_to44(row["matrix_at_zero_12"]) for row in arm["joints"]]
            parent = 0
            for index in range(6):
                placement = g[index] if index == 0 else np.linalg.inv(g[index - 1]) @ g[index]
                jid = self.model.addJoint(parent, pin.JointModelRZ(), pin.SE3(placement),
                                          f"{side}_joint{index + 1}")
                self.joint_ids[(side, index + 1)] = jid
                self.joint_names.append(f"{side}_joint{index + 1}")
                self.lower[(side, index + 1)] = float(arm["joint_limits"][index][0])
                self.upper[(side, index + 1)] = float(arm["joint_limits"][index][1])
                parent = jid
            g6 = g[5]
            jaw_open = np.linalg.inv(g6) @ mat12_to44(arm["jaw_opening_matrix_12"])
            jaw_follow = np.linalg.inv(g6) @ mat12_to44(arm["jaw_follower_matrix_12"])
            jid_open = self.model.addJoint(parent, pin.JointModelPZ(), pin.SE3(jaw_open),
                                           f"{side}_jaw_opening")
            jid_follow = self.model.addJoint(parent, pin.JointModelPZ(), pin.SE3(jaw_follow),
                                             f"{side}_jaw_follower")
            self.joint_ids[(side, "jaw_opening")] = jid_open
            self.joint_ids[(side, "jaw_follower")] = jid_follow
            self.joint_names += [f"{side}_jaw_opening", f"{side}_jaw_follower"]
            self.lower[(side, "jaw_opening")] = -0.01
            self.upper[(side, "jaw_opening")] = 0.03
            self.lower[(side, "jaw_follower")] = -0.01
            self.upper[(side, "jaw_follower")] = 0.03
        self.nq = self.model.nq
        self.data_pin = self.model.createData()
        self._q_slice = {}
        cursor = 0
        for side in ("A", "B"):
            for key in (1, 2, 3, 4, 5, 6, "jaw_opening", "jaw_follower"):
                self._q_slice[(side, key)] = (cursor, 1)
                cursor += 1
        # ---- body offsets
        self.fixed = {}
        for handle, row in shapes.items():
            kind = row["owner_kind"]
            side = row["side"]
            if kind in ("environment", "part"):
                continue
            if kind == "fixed":
                self.fixed[handle] = mat12_to44(row["local_offset_12"])
                continue
            if kind == "joint":
                index = int(row["owner_index"])
                arm = data["arms"][side]
                g = mat12_to44(arm["joints"][index - 1]["matrix_at_zero_12"])
                jid = self.joint_ids[(side, index)]
            elif kind == "jaw_opening":
                g = mat12_to44(data["arms"][side]["jaw_opening_matrix_12"])
                jid = self.joint_ids[(side, "jaw_opening")]
            elif kind == "jaw_follower":
                g = mat12_to44(data["arms"][side]["jaw_follower_matrix_12"])
                jid = self.joint_ids[(side, "jaw_follower")]
            else:
                raise RuntimeError(f"unknown owner kind {kind}")
            local = np.linalg.inv(g) @ mat12_to44(row["zero_world_12"])
            # local_offset_12 already equals inv(G) @ zero_world; verify
            recorded = mat12_to44(row["local_offset_12"])
            if float(np.max(np.abs(recorded - local))) > 1e-9:
                raise RuntimeError(f"local offset disagreement for handle {handle}")
            self.body[handle] = (jid, local)
        # ---- TCP frames
        self.tcp = {}
        for side in ("A", "B"):
            arm = data["arms"][side]
            g6 = mat12_to44(arm["joints"][5]["matrix_at_zero_12"])
            self.tcp[side] = (self.joint_ids[(side, 6)],
                              np.linalg.inv(g6) @ mat12_to44(arm["tip_zero_local_12"]))
        # ---- joint motion checks
        self.jaw_max = float(data["jaw"]["A"]["interval"][1])
        self.jaw_limits = (0.0, self.jaw_max)

    # -- q packing -------------------------------------------------------------
    def pack_q(self, q_by_side, jaw_by_side, follower=None):
        q = np.zeros(self.nq)
        for side in ("A", "B"):
            for index in range(1, 7):
                q[self._q_slice[(side, index)][0]] = float(q_by_side[side][index - 1])
            q[self._q_slice[(side, "jaw_opening")][0]] = float(jaw_by_side[side])
            value = float(jaw_by_side[side] if follower is None else follower[side])
            q[self._q_slice[(side, "jaw_follower")][0]] = value
        return q

    def forward(self, q):
        pin.forwardKinematics(self.model, self.data_pin, q)
        return self.data_pin

    def shape_worlds(self, q):
        data = self.forward(q)
        out = {}
        for handle in self.shape_handles:
            row = self.shape_rows[handle]
            if handle in self.body:
                jid, local = self.body[handle]
                out[handle] = data.oMi[jid].homogeneous @ local
            elif handle in self.fixed:
                out[handle] = self.fixed[handle].copy()
            elif row["role"] == "environment":
                out[handle] = self.env[handle].copy()
            else:
                out[handle] = None  # part: supplied by the state
        return out

    def worlds_for_state(self, state):
        """Full 68-shape world matrices for ``{q, jaw, parts}`` (native semantics)."""
        q = self.pack_q(state["q"], state["jaw"])
        worlds = self.shape_worlds(q)
        for name, row in state["parts"].items():
            handle = int(self.parts[name]["handle"])
            owner = row.get("owner")
            if owner:
                tcp = self.tcp_pose(q, owner)
                binding = np.asarray(row["binding"], dtype=float).reshape(4, 4)
                worlds[handle] = tcp @ binding
            else:
                worlds[handle] = np.asarray(row["pose"], dtype=float).reshape(4, 4)
        return worlds

    def evaluate(self, state):
        """One FK pass -> (68 world matrices, {side: tcp 4x4}, q vector)."""
        q = self.pack_q(state["q"], state["jaw"])
        data = self.forward(q)
        worlds = {}
        for handle in self.shape_handles:
            row = self.shape_rows[handle]
            if handle in self.body:
                jid, local = self.body[handle]
                worlds[handle] = data.oMi[jid].homogeneous @ local
            elif handle in self.fixed:
                worlds[handle] = self.fixed[handle].copy()
            elif row["role"] == "environment":
                worlds[handle] = self.env[handle].copy()
            else:
                worlds[handle] = None
        for name, row in state["parts"].items():
            handle = int(self.parts[name]["handle"])
            owner = row.get("owner")
            if owner:
                jid, local = self.tcp[owner]
                binding = np.asarray(row["binding"], dtype=float).reshape(4, 4)
                worlds[handle] = data.oMi[jid].homogeneous @ local @ binding
            else:
                worlds[handle] = np.asarray(row["pose"], dtype=float).reshape(4, 4)
        tcp = {}
        for side in ("A", "B"):
            jid, local = self.tcp[side]
            tcp[side] = data.oMi[jid].homogeneous @ local
        return worlds, tcp, q

    def tcp_pose(self, q, side):
        data = self.forward(q)
        jid, local = self.tcp[side]
        return data.oMi[jid].homogeneous @ local

    def fk_chain(self, side, q_side):
        """Pure FK used by the IK solver: (pose, jacobian) exactly as CalibratedChain.fk."""
        arm = self.data["arms"][side]
        points = np.asarray([[float(v) for v in row["origin_m"]] for row in arm["joints"]])
        axes = np.asarray([[float(v) for v in row["axis_z"]] for row in arm["joints"]])
        tip = mat12_to44(arm["tip_zero_local_12"])
        matrix = np.eye(4)
        origins, directions = [], []
        for point, axis, angle in zip(points, axes, q_side):
            c, s = math.cos(angle), math.sin(angle)
            cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]],
                              [-axis[1], axis[0], 0.0]])
            rot = np.eye(3) * c + s * cross + (1.0 - c) * np.outer(axis, axis)
            rel = np.eye(4)
            rel[:3, :3] = rot
            rel[:3, 3] = point - rot @ point
            current = matrix[:3, :3]
            origins.append(current @ point + matrix[:3, 3])
            directions.append(current @ axis)
            matrix = matrix @ rel
        pose = matrix @ tip
        jacobian = np.vstack((np.cross(directions, pose[:3, 3] - np.asarray(origins)).T,
                              np.asarray(directions).T))
        return pose, jacobian


class CoalGeometry:
    """68-shape Coal collision/distance kernel with the native AABB gate."""

    def __init__(self, corpus=None, verbose=False):
        import coal
        self.coal = coal
        self.corpus = Path(corpus or inputs.CORPUS)
        self.shapes = load_json(self.corpus / "scene" / "shapes.json")
        self.rules = load_json(self.corpus / "scene" / "rules.json")
        self.seats = load_json(self.corpus / "scene" / "seats.json")["seats"]
        self.by_handle = {int(s["handle"]): s for s in self.shapes}
        self.handles = sorted(self.by_handle)
        self.structural = {tuple(sorted((int(a), int(b))))
                           for a, b, _r in self.rules["structural_exclusions"]}
        from itertools import combinations
        self.tested_pairs = [tuple(sorted(pair)) for pair in combinations(self.handles, 2)
                             if tuple(sorted(pair)) not in self.structural]
        self.distance_excluded = {tuple(sorted((int(a), int(b))))
                                  for a, b in self.rules["distance_excluded_pairs"]}
        self.pair_index = np.asarray([(self.handles.index(a), self.handles.index(b))
                                      for a, b in self.tested_pairs], dtype=np.int32)
        self.loader = coal.MeshLoader()
        self.geometry = {}
        self.objects = {}
        for shape in self.shapes:
            handle = int(shape["handle"])
            geometry = self.loader.load(str(self.corpus / shape["mesh"]["file"]))
            assert geometry.num_tris == shape["mesh"]["triangles"], handle
            self.geometry[handle] = geometry
            self.objects[handle] = coal.CollisionObject(geometry, coal.Transform3s())
        self._req = coal.CollisionRequest()
        self._res = coal.CollisionResult()
        self._dreq = coal.DistanceRequest()
        self._dres = coal.DistanceResult()
        self.center = np.zeros((68, 3))
        self.extent = np.zeros((68, 3))
        for idx, handle in enumerate(self.handles):
            shape = self.by_handle[handle]
            dims = np.asarray(shape["bbox_dimensions_m"], dtype=np.float64)
            pose = np.asarray(shape["bbox_local_pose"], dtype=np.float64)
            self.center[idx] = pose[:3]
            self.extent[idx] = np.abs(_quat_matrix(pose[3:])) @ (dims * 0.5)
        self.seat_flat = []
        for seat in self.seats:
            first = _matrix3x4(seat["a_target"])
            second = seat.get("b_target", seat.get("b_matrix"))
            self.seat_flat.append({"kind": seat["kind"], "a": int(seat["a"]),
                                   "b": int(seat["b"]),
                                   "a_target": first, "b_target": _matrix3x4(second),
                                   "part": seat.get("part"), "parts": seat.get("parts")})
        if verbose:
            print(f"coal loaded {len(self.handles)} meshes, "
                  f"{sum(int(s['mesh']['triangles']) for s in self.shapes)} triangles")

    # -- transforms -----------------------------------------------------------
    def apply(self, worlds):
        for handle, matrix in worlds.items():
            if matrix is None:
                continue
            self.objects[handle].setTransform(self.coal.Transform3s(
                np.ascontiguousarray(matrix[:3, :3]),
                np.ascontiguousarray(matrix[:3, 3])))

    def collide(self, a, b):
        self._res.clear()
        return self.coal.collide(self.objects[a], self.objects[b],
                                 self._req, self._res) > 0

    def distance(self, a, b):
        self._dres.clear()
        self.coal.distance(self.objects[a], self.objects[b], self._dreq, self._dres)
        return float(self._dres.min_distance)

    # -- AABB -----------------------------------------------------------------
    def bounds(self, worlds):
        centers = np.empty((68, 3))
        radii = np.empty((68, 3))
        for idx, handle in enumerate(self.handles):
            m = worlds[handle]
            rot, trans = m[:3, :3], m[:3, 3]
            centers[idx] = rot @ self.center[idx] + trans
            radii[idx] = np.abs(rot) @ self.extent[idx]
        return centers, radii + 2e-8

    @staticmethod
    def lower_matrix(centers, radii):
        diff = np.abs(centers[:, None, :] - centers[None, :, :])
        gap = (diff - radii[:, None, :]) - radii[None, :, :]
        gap = np.maximum(gap, 0.0)
        return np.sqrt(np.sum(gap * gap, axis=2))

    def lower_pairs(self, worlds):
        centers, radii = self.bounds(worlds)
        lower = self.lower_matrix(centers, radii)
        pi, pj = self.pair_index[:, 0], self.pair_index[:, 1]
        return lower[pi, pj]

    # -- seats ----------------------------------------------------------------
    def seat_pairs(self, worlds):
        seats = []
        for seat in self.seat_flat:
            if equal_seat(mat44_to12(worlds[seat["a"]]), seat["a_target"]) and \
                    equal_seat(mat44_to12(worlds[seat["b"]]), seat["b_target"]):
                seats.append({"kind": seat["kind"], "a": seat["a"], "b": seat["b"],
                              "part": seat.get("part"), "parts": seat.get("parts")})
        return seats


class PadFaces:
    """Exact numpy port of the frozen Lua ``checkFaces`` / ``wallSide`` predicate."""

    def __init__(self, kinematics):
        self.kin = kinematics
        self.pad_meshes = {}
        for key, row in kinematics.data["pad_meshes"].items():
            self.pad_meshes[int(key)] = {
                "side": row["side"],
                "vertices": np.asarray(row["vertices"], dtype=float).reshape(-1, 3),
                "triangles": np.asarray(row["triangles"], dtype=np.int64).reshape(-1, 3),
            }
        self.parts = kinematics.parts
        self.pad_handles = {}
        for side in ("A", "B"):
            self.pad_handles[side] = list(kinematics.data["arms"][side]["shape_roles"]["Grip_pad"])
        self.pad_handles["A"] = [int(h) for h in self.pad_handles["A"]]
        self.pad_handles["B"] = [int(h) for h in self.pad_handles["B"]]

    @staticmethod
    def _point(matrix, vertices):
        return vertices @ matrix[:3, :3].T + matrix[:3, 3]

    @staticmethod
    def _clip(polygon, axis, bound, greater):
        """Lua ``clip(polygon, axis, bound, greater)`` with 0-based axis."""
        if len(polygon) == 0:
            return polygon
        result = []
        prev = polygon[-1]
        inside = (prev[axis] >= bound) if greater else (prev[axis] <= bound)
        for curr in polygon:
            now = (curr[axis] >= bound) if greater else (curr[axis] <= bound)
            if now != inside:
                t = (bound - prev[axis]) / (curr[axis] - prev[axis])
                result.append(prev + t * (curr - prev))
            if now:
                result.append(curr)
            prev, inside = curr, now
        return result

    def wall_side(self, handle, frame, worlds, dimensions, axis_lua):
        """Exact port of the frozen ``wallSide`` (axis_lua is 1 or 2, 1-based)."""
        across_lua = 3 - axis_lua
        axis = axis_lua - 1
        across = across_lua - 1
        pad = self.pad_meshes[handle]
        tr = frame @ worlds[handle]
        vertices = self._point(tr, pad["vertices"])
        sign = 1.0 if float(np.sum(vertices[:, axis])) > 0 else -1.0
        width = dimensions[axis] / 2.0
        half_across = dimensions[across] / 2.0
        clearance = float(np.min(sign * vertices[:, axis] - width))
        area = 0.0
        zlo, zhi = math.inf, -math.inf
        if clearance >= -PAD_FACE_BAND and clearance <= PAD_FACE_TOL:
            for tri in pad["triangles"]:
                polygon = [vertices[int(i)].copy() for i in tri]
                polygon = self._clip(polygon, axis, sign * (width - 1e-8), sign > 0)
                polygon = self._clip(polygon, axis, sign * (width + PAD_FACE_TOL), sign < 0)
                polygon = self._clip(polygon, across, -half_across, True)
                polygon = self._clip(polygon, across, half_across, False)
                polygon = self._clip(polygon, 2, 0.0, True)
                polygon = self._clip(polygon, 2, dimensions[2], False)
                if len(polygon) >= 3:
                    signed = 0.0
                    for j in range(len(polygon)):
                        nxt = polygon[(j + 1) % len(polygon)]
                        signed += polygon[j][across] * nxt[2] - polygon[j][2] * nxt[across]
                    a = abs(signed) * 0.5
                    if a > 1e-13:
                        area += a
                        for v in polygon:
                            zlo = min(zlo, v[2])
                            zhi = max(zhi, v[2])
        height = (zhi - zlo) if area > 0 else 0.0
        return {
            "sign": sign,
            "valid": (clearance >= -PAD_FACE_BAND and clearance <= PAD_FACE_TOL
                      and area > 1e-10),
            "pad": handle,
            "wall_clearance_m": clearance,
            "overlap_area_m2": area,
            "pad_tip_height_from_bottom_m": float(np.min(vertices[:, 2])),
            "contact_height_m": height,
        }

    def check(self, worlds, faces):
        """Return (records, allowed_pairs or None) exactly as the frozen predicate."""
        result = []
        allowed = []
        for request in faces:
            part = request["part"]
            side = request["side"]
            axis_lua = int(request["axis"]) + 1
            if axis_lua not in (1, 2):
                raise ValueError(f"invalid contact axis {request['axis']}")
            row = self.parts[part]
            bottom = worlds[int(row["handle"])] @ mat12_to44(row["mesh_to_bottom_12"])
            frame = np.linalg.inv(bottom)
            pads = self.pad_handles[side]
            dims = [float(v) for v in row["dimensions"]]
            left = self.wall_side(pads[0], frame, worlds, dims, axis_lua)
            right = self.wall_side(pads[1], frame, worlds, dims, axis_lua)
            result.append({"part": part, "side": side, "axis": axis_lua - 1,
                           "pads": [left, right]})
            if (not left["valid"]) or (not right["valid"]) or left["sign"] == right["sign"]:
                return result, None
            allowed.append((left["pad"], int(row["handle"])))
            allowed.append((right["pad"], int(row["handle"])))
        return result, allowed


def _key(a, b):
    return (a, b) if a < b else (b, a)


class NativeQuery:
    """Port of ``bridgeSample`` (frozen GEOMETRY Lua) over the Coal kernel."""

    def __init__(self, geometry, pad_faces):
        self.geo = geometry
        self.pad_faces = pad_faces

    def sample(self, worlds, contacts=(), limit=DISTANCE_LIMIT, measure=True,
               filtered_clearance=False, all_collisions=False, timed=False):
        t0 = time.perf_counter()
        self.geo.apply(worlds)
        lower_pairs = self.geo.lower_pairs(worlds)
        allowed = {}
        for a, b in contacts:
            allowed[_key(int(a), int(b))] = "declared_contact"
        seats = self.geo.seat_pairs(worlds)
        for seat in seats:
            allowed[_key(int(seat["a"]), int(seat["b"]))] = "nominal_seat"
        t_aabb = time.perf_counter()
        best = float(limit)
        nearest = None
        raw_best = float(limit)
        raw_nearest = None
        scope = ("not_measured" if not measure else
                 ("external_filtered" if filtered_clearance else "all_active_pairs"))
        collisions = 0
        distances = 0
        aabb_passed = 0
        allowed_collisions = []
        rejected = []
        for k, (a, b) in enumerate(self.geo.tested_pairs):
            lower = float(lower_pairs[k])
            permit = allowed.get(_key(a, b))
            if lower <= GATE_EPS:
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
                internal = filtered_clearance and (_key(a, b) in self.geo.distance_excluded)
                search_limit = raw_best if internal else best
                if lower < search_limit:
                    distances += 1
                    value = self.geo.distance(a, b)
                    # native ``sim.checkDistance`` reports found>0 at equality and the
                    # caller then replaces best/nearest unconditionally (last tie wins)
                    if value <= search_limit:
                        if not internal:
                            best = value
                            nearest = (a, b)
                        if filtered_clearance and value < raw_best:
                            raw_best = value
                            raw_nearest = (a, b)
        t_query = time.perf_counter()
        result = {
            "ok": not rejected,
            "minimum_distance_m": best if measure else "not_measured",
            "pair_handles": list(nearest) if nearest else None,
            "distance_is_lower_bound": bool(measure and nearest is None),
            "clearance_scope": scope,
            "coll_queries": collisions,
            "dist_queries": distances,
            "aabb_separated": aabb_passed,
            "allowed_collisions": allowed_collisions,
            "seats": seats,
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
        if timed:
            result["timing"] = {"aabb_rules_s": t_aabb - t0,
                                "query_s": t_query - t_aabb,
                                "total_s": t_query - t0}
        return result

    def check(self, worlds, faces=(), allow=(), requested_distance_m=DISTANCE_LIMIT,
              measure=True, filtered_clearance=False, all_collisions=False):
        """Full per-sample predicate: apply state -> checkFaces -> bridgeSample."""
        faces_records, face_allowed = self.pad_faces.check(worlds, faces)
        if face_allowed is None:
            return {"ok": False, "kind": "pad_face_mismatch", "faces": faces_records,
                    "minimum_distance_m": "not_measured",
                    "clearance_scope": "not_measured", "pair_handles": None,
                    "distance_is_lower_bound": False, "coll_queries": 0,
                    "dist_queries": 0, "aabb_separated": 0,
                    "allowed_collisions": [], "seats": []}
        contacts = list(allow) + list(face_allowed)
        result = self.sample(worlds, contacts, limit=requested_distance_m,
                             measure=measure, filtered_clearance=filtered_clearance,
                             all_collisions=all_collisions)
        result["faces"] = faces_records
        return result
