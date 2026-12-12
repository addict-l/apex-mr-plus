"""Compile the SkillNet schedule on the measured Panda workcell."""

import hashlib
import json
import math
from graphlib import TopologicalSorter
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from dualarm_interfaces.msg import TpgEdge, TpgNode
from dualarm_interfaces.srv import CompileTpg
import numpy as np
import panda_geometry as pg
from scipy.spatial.transform import Rotation
from skillnet.core.logic import parse_fact
from trajectory_msgs.msg import JointTrajectoryPoint
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from .concurrency import can_overlap
from .fci_validator import load_limits, validate_trajectory
from .motion import Motion, copy_state


SIDES = {"A": "left", "B": "right"}
TABLE_Z = 0.40
# Preserve the datum for historical tasks that specified slot top elevations.
PAD_HEIGHT = 0.001
MAX_GRIP = 0.080
APPROACH = 0.095


def translation(xyz):
    transform = np.eye(4)
    transform[:3, 3] = xyz
    return transform


def raised(pose, dz=APPROACH):
    result = pose.copy()
    result[2, 3] += dz
    return result


def ros_duration(seconds):
    sec, nanosec = divmod(round(seconds*1e9), 10**9)
    return Duration(sec=sec, nanosec=nanosec)


def measured_pose(stamped):
    p, q = stamped.pose.position, stamped.pose.orientation
    result = translation([p.x, p.y, p.z])
    quat = [q.x, q.y, q.z, q.w]
    if not np.isclose(np.linalg.norm(quat), 1., atol=1e-5):
        raise ValueError("Invalid scene quaternion")
    result[:3, :3] = Rotation.from_quat(quat).as_matrix()
    return result


class FixtureError(ValueError):
    def __init__(self, step, details):
        self.step = step
        super().__init__(details)


def predecessors(schedule, task_graph):
    if not task_graph:
        return None
    ids = {i: s["step_id"] for i, s in enumerate(schedule, 1)}
    parents = {name: set() for name in ids.values()}
    for edge in task_graph["edges"]:
        parents[ids[edge["target"]]].add(ids[edge["source"]])
    ancestors = {}
    for name in TopologicalSorter(parents).static_order():
        ancestors[name] = parents[name].union(*(ancestors[p] for p in parents[name]))
    return ancestors


class Compiler:
    def __init__(self, request, plan, graph, metrics, measured_fingers=None):
        self.request = request
        self.fci_limits = load_limits()
        self.graph = graph
        self.metrics = metrics
        self.step = ""
        self.arms = ["left", "right"] if request.arm_mode == "dual" else ["left"]
        self.disabled_arms = set(plan.get("disabled_arms", []))
        if not self.disabled_arms <= set(self.arms):
            raise ValueError("Invalid disabled arm")
        if request.arm_mode not in ("single", "dual"):
            raise ValueError("Invalid arm_mode")
        if plan.get("status") != "solved":
            raise ValueError("Compiler requires a solved schedule")
        models = Path(get_package_share_directory("dualarm_geometry_cpp")) / "models"
        self.geo = pg.Geometry(str(models/f"{request.arm_mode}.urdf"), str(models/f"{request.arm_mode}.srdf"))
        self.motion = Motion(self.geo, request.first_bringup)
        self.arm_motion = {}
        for arm, scale in plan.get("speed_scales", {}).items():
            if arm not in self.arms or not math.isfinite(scale) or not 0 < scale <= 1:
                raise ValueError("Invalid measured arm speed scale")
            if scale != 1:
                slower = Motion(self.geo, request.first_bringup)
                slower.velocity *= scale
                slower.acceleration *= scale**2
                slower.jerk *= scale**3
                self.arm_motion[arm] = slower
        self.state = pg.State()
        measured_fingers = measured_fingers or {}
        for arm in self.arms:
            q = getattr(request, f"current_{arm}_q")
            if len(q) != 7 or not np.isfinite(q).all():
                raise ValueError(f"Invalid measured {arm} joint positions")
            setattr(self.state, arm, list(q))
            if arm in measured_fingers:
                opening = measured_fingers[arm]
                if not math.isfinite(opening) or not 0. <= opening <= MAX_GRIP/2:
                    raise ValueError(f"Invalid measured {arm} finger position")
                setattr(self.state, arm + "_finger", opening)
        if request.arm_mode == "single" and len(request.current_right_q):
            raise ValueError("Single mode received right joint positions")
        self.objects = {}
        self.sites = {}
        self.support = {}
        self.held = {}
        self.resting = {}
        self.takeoff = {}
        self.occupants = {}
        self.ends = {}
        self.last = {}
        self.epoch = []
        self.preceding = []
        self.steps = {s["step_id"]: s for s in plan["schedule"]}
        self.ancestors = predecessors(plan["schedule"], plan.get("task_graph"))
        self.revision = request.revision
        graph.plan_id = str(plan.get("plan_id") or hashlib.sha256(request.plan_json.encode()).hexdigest()[:16])
        graph.revision = self.revision
        graph.header.frame_id = "world"
        graph.completed_node_ids = list(request.frozen_completed_nodes)
        self.metrics.update(min_distance_m=math.inf, min_interarm_distance_m=None,
                            parallel_pairs=0, parallel_nodes=[], sample_count=0,
                            pregrasp_count=0, bilateral_grasp_count=0, seating_checks=[],
                            max_abs_seat_gap_m=0., node_contexts={})
        data = plan["task_data"]
        self.relay = data.get("relay_zone", {})
        self.bottom_slots = data.get("slot_z_reference") == "bottom"
        self.pregrasp = float(data.get("pregrasp_width_m", MAX_GRIP))
        self.slot_config = {row["id"]: row for row in data.get("slot", [])}
        if not 0 < self.pregrasp <= MAX_GRIP:
            raise ValueError("Invalid pregrasp opening")
        catalog = {}
        self.hand_grasp_force = None
        if plan.get("blocks_catalog_path"):
            catalog_path = Path(plan["blocks_catalog_path"])
        else:
            catalog_path = Path(plan["skills_toml_path"]).with_name("blocks_catalog.toml")
        if catalog_path.is_file():
            with catalog_path.open("rb") as f:
                specification = tomllib.load(f)
            catalog = specification.get("type", {})
            if "panda_hand" in specification:
                force = specification["panda_hand"]["grasp_force_n"]
                if type(force) not in (float,int) or not 30. <= force <= 70.:
                    raise ValueError("Franka Hand grasp force must be within 30–70 N")
                self.hand_grasp_force = float(force)
        initial_sites = {}
        initial_holds = {}
        initial_supports = {}
        for text in plan.get("initial_facts", []):
            fact = parse_fact(text)
            if fact.predicate in ("at", "installed"):
                block, site = fact.args
                initial_sites[block] = (site, fact.predicate == "installed")
            elif fact.predicate == "held":
                side, block = fact.args
                initial_holds[block] = SIDES[side]
            elif fact.predicate == "supporting":
                side, site = fact.args
                initial_supports[SIDES[side]] = site
        for row in data.get("location", []) + data.get("slot", []):
            self.sites[row["id"]] = np.asarray(row["pos"], dtype=float) + [0., 0., TABLE_Z]
        for msg in request.scene_objects:
            if msg.object_id in self.objects:
                raise ValueError(f"Duplicate scene object {msg.object_id}")
            obj = pg.SceneObject()
            obj.id, obj.size = msg.object_id, np.asarray(msg.size_xyz)
            pose = measured_pose(msg.pose)
            if msg.attached:
                arm = msg.attached_arm
                if arm not in self.arms or arm in self.held:
                    raise ValueError("Invalid measured attachment")
                if msg.pose.header.frame_id == "world":
                    pose = np.linalg.inv(self.geo.fk(arm, self.state)) @ pose
                elif msg.pose.header.frame_id != f"{arm}_panda_hand_tcp":
                    raise ValueError("Unknown attachment frame")
                obj.attached_arm, self.held[arm] = arm, obj.id
            elif msg.pose.header.frame_id != "world":
                raise ValueError("Free object requires world pose")
            obj.pose = pose
            self.objects[obj.id] = obj
        for block, side in initial_holds.items():
            if self.held.get(side) != block:
                raise ValueError(f"Recovery requires measured attachment of {block} to {side}")
        for row in data.get("block", []):
            if row["id"] in self.objects:
                continue
            obj = pg.SceneObject()
            raw_size = row.get("size_xyz", row.get("size", catalog.get(row["type"], {}).get("size")))
            if raw_size is None:
                raise ValueError(f"No measured, task, or catalog size for block {row['id']}")
            obj.id, obj.size = row["id"], np.asarray(raw_size, dtype=float)
            site, installed = initial_sites.get(
                obj.id, (row.get("at", row.get("installed")), "installed" in row))
            base = self.sites[site]
            center_z = obj.size[2]/2 if self.bottom_slots else PAD_HEIGHT + (-1 if installed else 1)*obj.size[2]/2
            obj.pose = translation(base + [0, 0, center_z])
            self.objects[obj.id] = obj
        for obj in self.scene:
            if obj.size.shape != (3,) or not np.isfinite(obj.size).all() or min(obj.size) <= 0:
                raise ValueError(f"Invalid size for {obj.id}: {obj.size.tolist()}")
        self.validate_fixture(plan)
        if self.bottom_slots:
            for row in data.get("block", []):
                block = row["id"]
                site, _ = initial_sites.get(block, (row.get("at", row.get("installed")), False))
                if not self.objects[block].attached_arm and site is not None:
                    self.occupants[site] = block
            for site, block in self.occupants.items():
                self.resting[block] = self.bases(site)
            if request.scene_objects:
                self.recover_contacts(initial_supports, measured_fingers)
            for arm, block in self.held.items():
                obj = self.objects[block]
                if arm not in measured_fingers:
                    setattr(self.state, arm + "_finger", self.geo.finger_opening(obj.size[1])/2)
            for arm, block in self.held.items():
                self.motion.check(arm, self.state, self.scene,
                                  self.contact_rules([f"grasp:{arm}:{block}"]))
        self.motion.check("left", self.state, self.scene, self.contact_rules())

    def recover_contacts(self, observed_support, fingers):
        # A stopped controller can still be holding a part on its original
        # support. Allow lift-off only from the actual faces measured in contact.
        for obj in self.scene:
            world = self.world(obj)
            if obj.id in self.resting or np.linalg.norm(world[:2,2]) > 2.e-13:
                continue
            bottom = world[2,3]-obj.size[2]/2
            bases = []
            if abs(bottom-TABLE_Z) <= 2.e-13:
                bases.append("worktable")
            for lower in self.scene:
                if lower.id == obj.id or lower.attached_arm:
                    continue
                pose = self.world(lower)
                if abs(bottom-pose[2,3]-lower.size[2]/2) > 2.e-13:
                    continue
                # For a shared plane, an actual strictly positive projected
                # overlap is necessary; the native oriented-face check follows.
                delta = world[:2,3]-pose[:2,3]
                axes = [*world[:2,:2].T, *pose[:2,:2].T]
                if all(abs(delta@axis) < (abs(world[:2,:2].T@axis)@obj.size[:2]
                        +abs(pose[:2,:2].T@axis)@lower.size[:2])/2 for axis in axes):
                    bases.append(lower.id)
            if bases:
                (self.takeoff if obj.attached_arm else self.resting)[obj.id] = bases
        for arm, site in observed_support.items():
            if arm not in fingers:
                raise ValueError("Missing measured finger opening for active support")
            row = self.slot_config[site]
            block = self.occupants.get(site)
            if not block:
                block = next((s["args"][1] for s in self.steps.values()
                              if s["skill"] == "insert" and s["args"][2] == site), None)
            if block is None:
                raise ValueError(f"Cannot identify supported workpiece at {site}")
            obj = self.objects[block]
            destination = pg.SceneObject()
            destination.id, destination.size = block, obj.size
            destination.pose = translation(self.sites[site] + [0.,0.,obj.size[2]/2])
            tip_gap = [(self.geo.bearing_gap(self.state, name, destination), name)
                       for name in [f"{arm}_panda_leftfinger", f"{arm}_panda_rightfinger"]]
            gap, tip = min(tip_gap, key=lambda item: abs(item[0]))
            if abs(gap) > 2.e-13:
                raise ValueError(f"Cannot confirm measured underside support at {row['id']}")
            self.support[arm] = (site, block, tip)

    def validate_fixture(self, plan):
        inserts = {s["args"][-1]: self.objects[s["args"][-2]] for s in plan["schedule"]
                   if s["skill"] in ("insert", "co_insert")}
        errors = []
        for s in plan["schedule"]:
            if s["skill"] not in ("pick", "detach", "handover", "co_pick"):
                continue
            obj = self.objects[s["args"][-2]]
            if obj.size[1] > min(MAX_GRIP, self.pregrasp):
                errors.append(f"{obj.id} size {obj.size.tolist()} m requires {obj.size[1]*1000:.1f} mm "
                              "for the planned Y-axis grasp, Panda opening is 80 mm")
        for slot in plan["task_data"].get("slot", []):
            obj = inserts.get(slot["id"])
            if obj is None:
                continue
            for lower in slot.get("below", []):
                delta = self.sites[slot["id"]] - self.sites[lower]
                if lower not in inserts:
                    continue
                # Slot Z locates the top face. Coincident XY footprints must fit
                # the vertical separation even before accounting for insertion clearance.
                lower_obj = inserts[lower]
                height = lower_obj.size[2] if self.bottom_slots else obj.size[2]
                if np.all(abs(delta[:2]) < (obj.size[:2] + lower_obj.size[:2]) / 2) and delta[2] + 1e-7 < height:
                    errors.append(f"{obj.id} height {height*1000:.1f} mm exceeds "
                                  f"{lower}->{slot['id']} layer spacing {delta[2]*1000:.1f} mm")
        if errors:
            first = next((s["step_id"] for s in plan["schedule"]
                          if any(a in self.objects and a == errors[0].split()[0] for a in s["args"])), "")
            raise FixtureError(first, "; ".join(dict.fromkeys(errors)))

    @property
    def scene(self):
        return list(self.objects.values())

    def world(self, obj):
        return self.geo.fk(obj.attached_arm, self.state) @ obj.pose if obj.attached_arm else obj.pose.copy()

    def attach(self, obj, arm):
        world = self.world(obj)
        if obj.attached_arm:
            self.held.pop(obj.attached_arm)
        obj.pose = np.linalg.inv(self.geo.fk(arm, self.state)) @ world if arm else world
        obj.attached_arm = arm
        if arm:
            self.held[arm] = obj.id

    @staticmethod
    def tips(arm, obj):
        return [f"{arm}_panda_{side}finger:{obj.id}" for side in ("left", "right")]

    def bases(self, site):
        if not self.bottom_slots:
            return []
        expected = self.slot_config.get(site, {}).get("support_surfaces", ["worktable"])
        bases = ["worktable" if s == "worktable" else self.occupants[s] for s in expected
                 if s == "worktable" or s in self.occupants]
        if not bases:
            raise ValueError(f"No installed supporting object at {site}")
        return bases

    def contact_rules(self, extra=()):
        seating = [f"seat:{base}:{block}" for block, bases in self.resting.items() for base in bases]
        lifting = [f"support:{base}:{block}" for block,bases in self.takeoff.items() for base in bases]
        return list(dict.fromkeys(seating + lifting + self.support_rules() + list(extra)))

    def record_grasp(self, arm, obj, rules=()):
        required = self.contact_rules([*rules, f"grasp:{arm}:{obj.id}"])
        self.motion.check(arm, self.state, self.scene, required)
        self.metrics["bilateral_grasp_count"] += 1
        node = self.last[arm]
        if self.hand_grasp_force is not None:
            node.gripper_force = self.hand_grasp_force
        context = self.metrics["node_contexts"][node.node_id]
        context["gripper_force"] = node.gripper_force
        context["after_gripper_rules"] = required

    def measured_context(self, allowed, arm, width):
        return {
            "joint_positions": {side: list(getattr(self.state, side)) for side in self.arms},
            "finger_positions": {side: getattr(self.state, side + "_finger") for side in self.arms},
            "objects": [{"id": obj.id, "attached_arm": obj.attached_arm,
                         "size": obj.size.tolist(), "pose": obj.pose.tolist(),
                         "world_pose": self.world(obj).tolist()} for obj in self.scene],
            "allowed": list(allowed), "arm": arm, "gripper_target_width": width,
            "before_gripper_rules": list(allowed), "after_gripper_rules": list(allowed),
        }

    def record_seating(self, obj, bases):
        world = self.world(obj)
        half = obj.size/2
        face = [world[2, 3] + world[2, :3] @ [x, y, -half[2]]
                for x in (-half[0], half[0]) for y in (-half[1], half[1])]
        for base in bases:
            top = TABLE_Z
            if base != "worktable":
                lower = self.objects[base]
                lower_pose = self.world(lower)
                top = lower_pose[2, 3] + np.abs(lower_pose[2, :3]) @ (lower.size/2)
            error = max(abs(z-top) for z in face)
            self.metrics["seating_checks"].append({
                "step_id": self.step, "block": obj.id, "support": base,
                "min_gap_m": min(face)-top, "max_gap_m": max(face)-top})
            self.metrics["max_abs_seat_gap_m"] = max(self.metrics["max_abs_seat_gap_m"], error)

    def add_node(self, arm, kind, goals, block="", slot="", *, width=-1., allowed=()):
        if arm in self.disabled_arms:
            raise ValueError(f"Cannot command disabled arm {arm}")
        allowed = self.contact_rules(allowed)
        context = self.measured_context(allowed, arm, width)
        path = self.arm_motion.get(arm,self.motion).plan(arm, self.state, goals, self.scene, allowed)
        verdict = validate_trajectory(path, self.fci_limits)
        if not verdict["passed"]:
            raise ValueError(f"FCI rejected {self.step} {arm}: {verdict['violations'][0]}")
        node = TpgNode()
        node.node_id = f"r{self.revision}/{self.step}/{len(self.graph.nodes)}"
        if node.node_id in self.graph.completed_node_ids:
            raise ValueError("New trajectory reuses a frozen node ID")
        node.skill_step_id, node.arm_id, node.action_type = self.step, arm, kind
        node.block_id, node.slot_id = block, slot
        node.gripper_target_width = float(width)
        node.gripper_force = 10. if width >= 0. else 0.
        context["gripper_force"] = node.gripper_force
        context["action_type"] = node.action_type
        context["block_id"] = node.block_id
        node.is_critical_contact = kind in ("pick", "place", "handover", "support_on", "support_off")
        node.trajectory.header.frame_id = "world"
        node.trajectory.joint_names = [f"{arm}_panda_joint{i}" for i in range(1, 8)]
        points = path["points"]
        node.trajectory.points = [JointTrajectoryPoint(
            positions=p["positions"], velocities=p["velocities"], accelerations=p["accelerations"],
            time_from_start=ros_duration(p["time_from_start"])) for p in points]
        setattr(self.state, arm, points[-1]["positions"])
        if width >= 0.:
            if kind == "place" and self.bottom_slots:
                seats = [f"seat:{base}:{block}" for base in self.bases(slot)]
                strict = self.contact_rules([*allowed, *seats, *self.support_rules(strict_site=slot)])
                self.motion.check(arm, self.state, self.scene, strict)
                context["before_gripper_rules"] = strict
            initial = getattr(self.state, arm+"_finger")
            # At the mechanical stop the nominal 80 mm command means fully open.
            # For intermediate physical widths compensate the actual inner STL pad.
            opening_target = MAX_GRIP/2 if width == MAX_GRIP else self.geo.finger_opening(width)/2
            count = max(1, math.ceil(abs(opening_target-initial)/.002))
            for opening in np.linspace(initial, opening_target, count+1):
                setattr(self.state, arm+"_finger", opening)
                self.motion.check(arm, self.state, self.scene, allowed)
                if len(self.arms) == 2:
                    path["min_interarm_distance_m"] = min(
                        path["min_interarm_distance_m"], self.geo.interarm_distance(self.state))
        context["end_finger_position"] = getattr(self.state, arm + "_finger")
        self.metrics["node_contexts"][node.node_id] = context
        pair = self.parallel_candidate(node)
        if pair:
            other = self.epoch[0]
            combined = copy_state(self.state)
            other_points = other.trajectory.points
            current_points = node.trajectory.points
            # For the nominal simultaneous start, replay both joint streams at
            # the exported cadence and hold the shorter stream at its endpoint.
            gap = math.inf
            for i in range(max(len(other_points), len(current_points))):
                setattr(combined, other.arm_id, other_points[min(i, len(other_points)-1)].positions)
                setattr(combined, arm, current_points[min(i, len(current_points)-1)].positions)
                gap = min(gap, self.geo.interarm_distance(combined))
            path["min_interarm_distance_m"] = min(path["min_interarm_distance_m"], gap)
            self.metrics["parallel_nodes"].append({"node_ids": [other.node_id, node.node_id],
                                                   "synchronized_min_interarm_m": gap})
            previous = self.preceding.copy()
            self.epoch.append(node)
            self.metrics["parallel_pairs"] += 1
        else:
            previous = self.epoch.copy()
            self.preceding, self.epoch = previous.copy(), [node]
        if arm in self.last:
            previous.append(self.last[arm])
        start = 0.
        for p in {parent.node_id: parent for parent in previous}.values():
            edge = TpgEdge(from_node_id=p.node_id, to_node_id=node.node_id,
                           edge_type=1 if p.arm_id == arm else 2)
            self.graph.edges.append(edge)
            start = max(start, self.ends[p.node_id])
        self.ends[node.node_id] = start + points[-1]["time_from_start"]
        self.graph.nodes.append(node)
        self.last[arm] = node
        self.metrics["sample_count"] += len(points)
        self.metrics["min_distance_m"] = min(self.metrics["min_distance_m"], path["min_distance_m"])
        if path["min_interarm_distance_m"] is not None:
            previous_gap = self.metrics["min_interarm_distance_m"]
            gap = path["min_interarm_distance_m"]
            self.metrics["min_interarm_distance_m"] = gap if previous_gap is None else min(gap, previous_gap)

    def parallel_candidate(self, current):
        if len(self.epoch) != 1 or current.action_type not in ("move", "home"):
            return False
        other = self.epoch[0]
        if (other.action_type not in ("move", "home") or other.arm_id == current.arm_id
                or other.gripper_target_width >= 0 or current.gripper_target_width >= 0
                or other.block_id and other.block_id == current.block_id):
            return False
        first, second = self.steps.get(other.skill_step_id), self.steps.get(current.skill_step_id)
        if first is None or second is None or not (first["start"] < second["end"] and second["start"] < first["end"]):
            return False
        if (self.ancestors is None or not set(first["arms"]).isdisjoint(second["arms"])
                or first["step_id"] in self.ancestors[second["step_id"]]
                or second["step_id"] in self.ancestors[first["step_id"]]):
            return False
        contexts = self.metrics["node_contexts"]
        allowed = list(dict.fromkeys(contexts[other.node_id]["allowed"] + contexts[current.node_id]["allowed"]))
        return can_overlap(self.geo, self.state, other.arm_id, [p.positions for p in other.trajectory.points],
                           current.arm_id, [p.positions for p in current.trajectory.points],
                           self.scene, allowed)

    def travel(self, arm, poses, kind="move", block="", slot="", *, width=-1., allowed=()):
        allowed = self.contact_rules(allowed)
        trial = copy_state(self.state)
        goals = []
        for pose in poses:
            q = self.motion.solve(arm, trial, pose, self.scene, allowed)
            setattr(trial, arm, q)
            goals.append(q)
        self.add_node(arm, kind, goals, block, slot, width=width, allowed=allowed)

    def grip(self, arm, obj, *, handoff=False):
        pose = self.world(obj)
        sign = -1 if arm == "left" else 1
        # Opposite ends of the brick remain available to the two grippers.
        height = min(.009, obj.size[2]*.32)
        if self.bottom_slots:
            # Keep TCP above the table fence when grasping a 20 mm temporary
            # support. Its opposing finger pads lie below the TCP.
            height = max(height, .021 - obj.size[2]/2)
        rel = translation([sign*obj.size[0]*.29, 0., height])
        tilt = math.radians(60 if handoff else 18)*sign
        rel[:3, :3] = Rotation.from_euler("y", tilt).as_matrix() @ np.diag([1., -1., -1.])
        return pose @ rel

    def pick(self, arm, obj, site):
        if arm in self.held or obj.attached_arm:
            raise ValueError("Pick requires an open hand and free block")
        target = self.grip(arm, obj)
        allowed = self.tips(arm, obj)
        opening = self.geo.finger_opening(self.pregrasp)/2
        if abs(getattr(self.state, arm + "_finger") - opening) > 1.e-12:
            self.add_node(arm, "move", [], obj.id, site, width=self.pregrasp)
        self.metrics["pregrasp_count"] += 1
        self.travel(arm, [raised(target)], block=obj.id, slot=site)
        self.travel(arm, [target], "pick", obj.id, site, width=obj.size[1], allowed=allowed)
        if self.bottom_slots:
            self.record_grasp(arm, obj)
        self.attach(obj, arm)
        self.occupants.pop(site, None)
        rules = [f"support:{base}:{obj.id}" for base in self.resting.pop(obj.id, [])]
        self.travel(arm, [raised(target, .004), raised(target, .018), raised(target)], block=obj.id, slot=site, allowed=rules)

    def relay_yaw(self, giver, obj, site):
        receiver_pick = next((s for s in self.pending if s["skill"] == "pick" and
                              s["args"][1:] == [obj.id, site]), None)
        if receiver_pick is None:
            raise ValueError(f"Missing receiving pickup for tabletop relay at {site}")
        receiver = SIDES[receiver_pick["args"][0]]
        delivery = next((s for s in self.pending if s["skill"] in ("place","insert")
                         and s["args"][:2] == receiver_pick["args"][:2]), None)
        if receiver == giver or delivery is None:
            raise ValueError("A tabletop relay requires a second arm and its destination")
        config = self.relay
        mode = config["mode"]
        if mode == "fixed":
            x, y = config["fixed_xy_m"]
            angle = config["fixed_yaw_rad"]
            bounds = ([x,x], [y,y], [angle,angle])
        elif mode == "optimized":
            bounds = (config["x_range_m"], config["y_range_m"], config["yaw_range_rad"])
        else:
            raise ValueError(f"Unknown tabletop relay mode {mode}")
        destination = translation(self.sites[delivery["args"][2]] + [0.,0.,obj.size[2]/2])
        receiver_grip = np.linalg.inv(self.world(obj)) @ self.grip(receiver,obj)
        result = pg.optimize_relay_pose(
            self.geo,self.state,giver,obj.id,self.scene,self.contact_rules(),receiver_grip,
            destination,*bounds,self.sites[site][2],self.pregrasp,self.request.first_bringup)
        self.sites[site] = np.asarray(result["world_xyz"])
        self.metrics["relay_pose"] = dict(result,mode=mode,site=site,
                                         plan_id=self.graph.plan_id,revision=self.graph.revision)
        return result["yaw_rad"]

    def place(self, arm, obj, site, insert):
        if self.held.get(arm) != obj.id:
            raise ValueError("Place requires ownership of the workpiece")
        relay_yaw = self.relay_yaw(arm,obj,site) if site == self.relay.get("site") else None
        location = self.sites[site].copy()
        location[2] += obj.size[2]/2 if self.bottom_slots else PAD_HEIGHT + (-1 if insert else 1)*obj.size[2]/2
        placement = translation(location)
        bases = self.bases(site)
        rules = [f"support:{base}:{obj.id}" for base in bases]
        # A board location constrains position only. For a rectangular workpiece,
        # rotating the part by 180 degrees preserves its complete target footprint.
        yaws = [relay_yaw] if relay_yaw is not None else ([0., math.pi] if not insert else [0.])
        for yaw in yaws:
            placement[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
            target = placement @ np.linalg.inv(obj.pose)
            try:
                seed = copy_state(self.state)
                q = self.motion.solve(arm, seed, raised(target), self.scene, self.contact_rules(rules))
                setattr(seed, arm, q)
                self.motion.solve(arm, seed, target, self.scene, self.contact_rules(rules))
                break
            except ValueError:
                if yaw == yaws[-1]:
                    raise
        self.travel(arm, [raised(target)], block=obj.id, slot=site, allowed=rules)
        # In the last centimetres, constrain the descent in Cartesian space.
        # A single joint-space chord can swing a corner of the payload into the table.
        descent = [raised(target, dz) for dz in (.050, .025, .010, .004, 0.)]
        self.travel(arm, descent, "place", obj.id, site, width=self.pregrasp, allowed=rules)
        if self.bottom_slots:
            self.resting[obj.id] = bases
            self.occupants[site] = obj.id
            self.motion.check(arm, self.state, self.scene, self.contact_rules())
            self.record_seating(obj, bases)
        self.attach(obj, "")
        allowed = self.tips(arm, obj)
        if self.is_last(arm):
            retreat = self.motion.solve(arm, self.state, raised(target), self.scene, self.contact_rules(allowed))
            self.add_node(arm, "home", [retreat, pg.State().left], obj.id, site, allowed=allowed)
        else:
            self.travel(arm, [raised(target)], block=obj.id, slot=site, allowed=allowed)

    def handover(self, giver, taker, obj, site):
        if self.held.get(giver) != obj.id or taker in self.held:
            raise ValueError("Handover has inconsistent ownership")
        exchange = translation(self.sites[site])
        donor_target = exchange @ np.linalg.inv(obj.pose)
        self.travel(giver, [donor_target], block=obj.id, slot=site)
        # At the stationary transfer pose the donor fixes the block in world.
        # Both hands may touch this block only during the explicit grasp exchange.
        self.add_node(taker, "move", [], obj.id, site, width=self.pregrasp)
        self.metrics["pregrasp_count"] += 1
        if self.bottom_slots:
            both = [f"handover:{giver}:{taker}:{obj.id}", f"grasp:{giver}:{obj.id}"]
        else:
            self.attach(obj, "")
            both = self.tips(giver, obj) + self.tips(taker, obj)
        target = self.grip(taker, obj, handoff=True)
        approach = target.copy()
        approach[:3, 3] -= target[:3, 2]*.105
        self.travel(taker, [approach, target], "handover", obj.id, site,
                    width=obj.size[1], allowed=both)
        if self.bottom_slots:
            self.record_grasp(taker, obj, both)
            self.attach(obj, taker)
            both = [f"handover:{taker}:{giver}:{obj.id}", f"grasp:{taker}:{obj.id}"]
        self.add_node(giver, "handover", [], obj.id, site, width=self.pregrasp, allowed=both)
        if not self.bottom_slots:
            self.attach(obj, taker)
        if self.is_last(giver):
            self.add_node(giver, "home", [pg.State().left], obj.id, site)
        else:
            self.travel(giver, [raised(donor_target)], block=obj.id, slot=site)

    def support_rules(self, strict_site=None):
        rules = []
        for arm, (site, block, supporting_tip) in self.support.items():
            for side in ("left", "right"):
                link = f"{arm}_panda_{side}finger"
                loaded = strict_site == site or self.occupants.get(site) == block
                rule = "seated_tip" if loaded and link == supporting_tip else "bearing"
                rules.append(f"{rule}:{link}:{block}")
        return rules

    def support_task(self, arm, site, enabled):
        if not enabled:
            support = self.support.get(arm)
            if not support or support[0] != site:
                raise ValueError("Missing corresponding support_on")
            self.motion.check(arm, self.state, self.scene, self.contact_rules())
            block = support[1]
            self.metrics.setdefault("loaded_support_contacts", []).append({
                "step_id": self.step, "block": block, "finger": support[2],
                "gap_m": self.geo.bearing_gap(self.state, support[2], self.objects[block])})
            below = [f"bearing:{arm}_panda_{side}finger:{block}" for side in ("left", "right")]
            del self.support[arm]
            # Unload vertically, then withdraw from the footprint at constant height.
            lowered = raised(self.geo.fk(arm, self.state), -.003)
            withdrawn = lowered.copy()
            withdrawn[1, 3] += .090
            self.travel(arm, [lowered, withdrawn], "support_off", block, site, allowed=below)
            self.add_node(arm, "home", [pg.State().left], slot=site, width=self.pregrasp)
            return
        if arm in self.held or arm in self.support:
            raise ValueError(f"Supporting arm {arm} is busy")
        insert = next((s for s in self.pending if s["skill"] == "insert" and s["args"][2] == site), None)
        if insert is None:
            raise ValueError(f"Missing supported insertion at {site}")
        obj = self.objects[insert["args"][1]]
        bottom = self.sites[site]
        # Use an unloaded copy at the specified destination to locate the bearing
        # point before the donor carries the real beam onto the stationary support.
        destination = pg.SceneObject()
        destination.id, destination.size = obj.id, obj.size
        destination.pose = translation(bottom + [0., 0., obj.size[2]/2])
        offset = np.array(self.slot_config[site]["support_contact_offset"])
        pose = translation(bottom + offset + [0., obj.size[1]/2 - .0035, -.012])
        pose[:3, :3] = (Rotation.from_euler("z", -90, degrees=True).as_matrix()
                        @ Rotation.from_euler("y", -70, degrees=True).as_matrix()
                        @ np.diag([1., -1., -1.]))
        self.add_node(arm, "move", [], obj.id, site, width=.006)
        approach = pose.copy()
        approach[:3, 3] -= pose[:3, 2]*.08
        trial = copy_state(self.state)
        setattr(trial, arm, self.motion.solve(arm, trial, approach, self.scene, self.contact_rules()))
        q = self.motion.solve(arm, trial, pose, self.scene, self.contact_rules())
        setattr(trial, arm, q)
        fingers = [f"{arm}_panda_{side}finger" for side in ("left", "right")]
        gap, tip = min((self.geo.bearing_gap(trial, link, destination), link) for link in fingers)
        if not math.isfinite(gap):
            raise ValueError(f"No finger footprint below {site}")
        pose[2, 3] += gap
        self.travel(arm, [approach, pose], "support_on", obj.id, site)
        self.support[arm] = (site, obj.id, tip)
        self.metrics.setdefault("bearing_gap_m", []).append(
            self.geo.bearing_gap(self.state, tip, destination))

    def is_last(self, arm):
        return not any(arm in [SIDES[a] for a in s["arms"]] for s in self.pending)

    def run(self, plan):
        # A supporting arm must be positioned before a simultaneous insert starts.
        steps = sorted(plan["schedule"], key=lambda s: (s["start"], s["skill"] != "support_on"))
        for block in list(self.takeoff):
            arm = self.objects[block].attached_arm
            self.step = arm+"_lift_off"
            tcp = self.geo.fk(arm, self.state)
            self.travel(arm, [raised(tcp,dz) for dz in (.004,.018,APPROACH)], block=block)
            del self.takeoff[block]
        if self.bottom_slots and len(self.arms) == 2:
            first = {arm: next((step for step in steps if arm in step["arms"]), None) for arm in SIDES}
            if all(step and step["skill"] == "pick" for step in first.values()):
                # Prepare both free hands at rest so independent stock pickups
                # can overlap with a fixed finger width throughout their moves.
                for symbol, step in first.items():
                    arm = SIDES[symbol]
                    self.step = arm + "_prepare"
                    self.add_node(arm, "move", [], *step["args"][1:], width=self.pregrasp)
        for i, s in enumerate(steps):
            self.pending = steps[i+1:]
            self.step = s["step_id"]
            skill, args = s["skill"], s["args"]
            arm = SIDES[args[0]]
            if arm not in self.arms:
                raise ValueError(f"Inactive arm {arm}")
            if skill in ("pick", "detach"):
                self.pick(arm, self.objects[args[1]], args[2])
            elif skill in ("place", "insert"):
                self.place(arm, self.objects[args[1]], args[2], skill == "insert")
            elif skill == "handover":
                self.handover(arm, SIDES[args[1]], self.objects[args[2]], args[3])
            elif skill in ("support_on", "support_off"):
                self.support_task(arm, args[1], skill == "support_on")
            else:
                raise ValueError(f"No motion primitive for {skill}")
        for arm in self.arms:
            if arm in self.held or arm in self.support or arm in self.disabled_arms:
                continue
            if not np.allclose(getattr(self.state, arm), pg.State().left):
                self.step = arm+"_home"
                self.add_node(arm, "home", [pg.State().left])
        self.graph.estimated_makespan_s = max(self.ends.values(), default=0.)
        frontier = plan.get("splice_frontier", {})
        if frontier:
            has_parent = {edge.to_node_id for edge in self.graph.edges}
            for side, old_node in frontier.items():
                if side not in self.arms or old_node not in self.graph.completed_node_ids:
                    raise ValueError("Invalid frozen splice frontier")
                for node in self.graph.nodes:
                    if node.node_id not in has_parent:
                        self.graph.edges.append(TpgEdge(from_node_id=old_node, to_node_id=node.node_id,
                                               edge_type=1 if node.arm_id == side else 2))


def compile_tpg(request, metrics=None, measured_fingers=None):
    begin = time.monotonic()
    response = CompileTpg.Response()
    compiler = None
    try:
        plan = json.loads(request.plan_json)
        compiler = Compiler(request, plan, response.graph, metrics if metrics is not None else {},
                            measured_fingers=measured_fingers)
        compiler.run(plan)
        response.success = True
    except (KeyError, IndexError, TypeError, ValueError, RuntimeError, OSError) as error:
        response.failure_step_id = error.step if isinstance(error, FixtureError) else (compiler.step if compiler else "")
        response.failure_reason = str(error)
        response.graph = type(response.graph)()
    response.compile_time_ms = (time.monotonic()-begin)*1e3
    return response
