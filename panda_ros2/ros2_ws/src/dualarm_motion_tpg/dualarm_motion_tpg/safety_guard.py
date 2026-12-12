"""Validate the command that a Panda trajectory controller will actually interpolate."""
from copy import deepcopy
from math import ceil, comb, isfinite
from pathlib import Path

import numpy as np
import panda_geometry as pg
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from scipy.interpolate import BPoly, PPoly
from trajectory_msgs.msg import JointTrajectoryPoint

from .concurrency import can_overlap
from .motion import A_MAX, J_MAX, Q_MAX, Q_MIN, V_MAX, WORKSPACE_MAX, WORKSPACE_MIN, copy_state


class GuardError(ValueError):
    """A command failed validation before controller dispatch."""


def _within(values, low, high, code):
    if not np.isfinite(values).all() or np.any(values < low) or np.any(values > high):
        raise GuardError(code)


def _polynomial_bounds(controls, low, high, code):
    """The Bernstein hull bounds each scalar curve. Resolve loose hulls at actual extrema."""
    suspect = (controls.min(axis=1) < low) | (controls.max(axis=1) > high)
    for segment, joint in np.argwhere(suspect):
        curve = BPoly(controls[segment, :, joint, None], [0., 1.])
        roots = PPoly.from_bernstein_basis(curve).derivative().roots(extrapolate=False)
        extrema = curve(np.r_[0., roots[np.isfinite(roots)], 1.])
        _within(extrema, low[joint], high[joint], f"{code} at interval {segment}, joint {joint+1}")


def _spline(q, v, a, dt):
    # JTC uses quintic Hermite interpolation when q, v and a are present.
    # Construct local displacement controls to avoid cancellation near a static q.
    d = np.diff(q, axis=0)
    controls = np.stack([np.zeros_like(d), dt*v[:-1]/5, 2*dt*v[:-1]/5 + dt**2*a[:-1]/20,
                         d-2*dt*v[1:]/5 + dt**2*a[1:]/20, d-dt*v[1:]/5, d], axis=1)
    derivatives = []
    for n in (5, 4, 3):
        previous = derivatives[-1] if derivatives else controls
        derivatives.append(n*np.diff(previous, axis=1)/dt[:, :, None])
    return [controls+q[:-1, None, :], *derivatives]


def _basis(coefficients, u):
    n = len(coefficients)-1
    weights = [comb(n, i)*u**i*(1.-u)**(n-i) for i in range(n+1)]
    return coefficients[0] + np.asarray(weights) @ (coefficients-coefficients[0])


def _scene(context):
    objects = []
    for raw in context["objects"]:
        obj = pg.SceneObject()
        obj.id, obj.size, obj.pose, obj.attached_arm = raw["id"], raw["size"], raw["pose"], raw["attached_arm"]
        objects.append(obj)
    return objects


class SafetyGuard:
    def __init__(self, mode, first_bringup, speed_scale=1.0):
        if mode not in ("single", "dual") or type(first_bringup) is not bool:
            raise GuardError("INVALID_PROFILE")
        if not isfinite(speed_scale) or not 0 < speed_scale <= 1:
            raise GuardError("INVALID_SPEED_SCALE")
        models = Path(get_package_share_directory("dualarm_geometry_cpp")) / "models"
        self.geometry = pg.Geometry(str(models/f"{mode}.urdf"), str(models/f"{mode}.srdf"))
        self.arms = ("left",) if mode == "single" else ("left", "right")
        self.first_bringup = first_bringup
        self.speed_scale = float(speed_scale)
        margin = .08 if first_bringup else .05
        self.lower, self.upper = Q_MIN + margin, Q_MAX - margin
        self.limits = (V_MAX*(.15 if first_bringup else .40), A_MAX*(.15 if first_bringup else .30),
                       J_MAX*(.10 if first_bringup else .25))

    def _validate_samples(self, ns, q, v, a, measured):
        if ns[0] != 0 or (np.diff(ns) < 500_000).any() or (np.diff(ns) > 50_000_000).any():
            raise GuardError("TIMESTAMP")
        tolerance = .015 if self.first_bringup else .02
        _within(q[0]-np.asarray(measured), -tolerance, tolerance, "START_DISCONTINUITY")
        _within(q, self.lower, self.upper, "POSITION_LIMIT")
        dt = np.diff(ns)[:, None]*1e-9
        vel, acc, jerk = self.limits
        _within(v, -vel, vel, "DECLARED_VELOCITY_LIMIT")
        _within(a, -acc, acc, "DECLARED_ACCELERATION_LIMIT")
        _within(np.diff(a, axis=0)/dt, -jerk, jerk, "DECLARED_JERK_LIMIT")
        fdv = np.diff(q, axis=0)/dt
        _within(fdv, -vel, vel, "VELOCITY_LIMIT")
        mid = (dt[:-1]+dt[1:])/2
        fda = np.diff(fdv, axis=0)/mid
        _within(fda, -acc, acc, "ACCELERATION_LIMIT")
        _within(np.diff(fda, axis=0)/((mid[:-1]+mid[1:])/2), -jerk, jerk, "JERK_LIMIT")
        consistency = .15 if self.first_bringup else .25
        _within(fdv-(v[:-1]+v[1:])/2, -consistency, consistency, "VELOCITY_INCONSISTENT")
        v_rest, a_rest = (.02, .25) if self.first_bringup else (.05, .50)
        _within(fdv[[0,-1]], -v_rest, v_rest, "ENDPOINT_VELOCITY")
        _within(v[[0,-1]], -v_rest, v_rest, "ENDPOINT_VELOCITY")
        _within(a[[0,-1]], -a_rest, a_rest, "ENDPOINT_ACCELERATION")
        spline = _spline(q, v, a, dt)
        _polynomial_bounds(spline[0], self.lower, self.upper, "SPLINE_POSITION_LIMIT")
        for controls, limit, code in zip(spline[1:], self.limits, ("VELOCITY", "ACCELERATION", "JERK")):
            _polynomial_bounds(controls, -limit, limit, "SPLINE_"+code+"_LIMIT")
        return spline

    def _command(self, node, state):
        arm, traj = node.arm_id, node.trajectory
        if arm not in self.arms or list(traj.joint_names) != [f"{arm}_panda_joint{i}" for i in range(1,8)]:
            raise GuardError("JOINT_NAMES")
        if traj.header.stamp.sec or traj.header.stamp.nanosec or traj.header.frame_id not in ("", "world"):
            raise GuardError("TRAJECTORY_HEADER")
        points = traj.points
        if len(points) < 2 or any(p.effort for p in points):
            raise GuardError("TRAJECTORY_POINTS")
        arrays = []
        for key in ("positions","velocities","accelerations"):
            if any(len(getattr(p, key)) != 7 for p in points):
                raise GuardError("BAD_"+key.upper())
            value = np.asarray([getattr(p, key) for p in points])
            if not np.isfinite(value).all():
                raise GuardError("NONFINITE_"+key.upper())
            arrays.append(value)
        if any(not 0 <= p.time_from_start.nanosec < 10**9 for p in points):
            raise GuardError("TIMESTAMP")
        ns = np.array([p.time_from_start.sec*10**9+p.time_from_start.nanosec for p in points], dtype=np.int64)
        q, v, a = arrays
        measured = getattr(state, arm)
        spline = self._validate_samples(ns, q, v, a, measured)
        scale = self.speed_scale
        scaled_ns = ns if scale == 1 else np.rint(ns/scale)
        if scaled_ns[-1] >= (2**31)*10**9:
            raise GuardError("SCALED_DURATION_OUT_OF_RANGE")
        scaled_ns = scaled_ns.astype(np.int64)
        # Preserve endpoint samples exactly (contact poses can lie on a support face).
        # Subdivide the *controller polynomial* when slowing, keeping at least 100 Hz.
        if scale == 1 and np.all(np.diff(ns) <= 10_000_000):
            return deepcopy(traj), q
        result = deepcopy(traj)
        result.points = []
        for i, stamp in enumerate(scaled_ns):
            if i:
                duration = int(stamp-scaled_ns[i-1])
                subdivisions = (duration+9_999_999)//10_000_000
                for tick in range(1, subdivisions):
                    offset = (duration*tick)//subdivisions
                    u = offset/duration
                    sample = [_basis(curve[i-1],u) for curve in spline[:3]]
                    result.points.append(self._point(int(scaled_ns[i-1])+offset, *sample))
            result.points.append(self._point(int(stamp), q[i], v[i], a[i]))
        times = np.asarray([p.time_from_start.sec*10**9+p.time_from_start.nanosec for p in result.points])
        q, v, a = [np.asarray([getattr(p,k) for p in result.points])
                   for k in ("positions", "velocities", "accelerations")]
        self._validate_samples(times, q, v, a, measured)
        return result, q

    def _point(self, stamp, q, v, a):
        sec, nanosec = divmod(stamp, 10**9)
        return JointTrajectoryPoint(time_from_start=Duration(sec=sec,nanosec=nanosec),
                                    positions=q.tolist(), velocities=(v*self.speed_scale).tolist(),
                                    accelerations=(a*self.speed_scale**2).tolist())

    def _position(self, state, objects, allowed):
        for side in self.arms:
            q = getattr(state, side)
            _within(np.asarray(q), self.lower, self.upper, "MEASURED_POSITION_LIMIT")
            finger = getattr(state, side+"_finger")
            _within(np.asarray(finger), 0., .04, "MEASURED_FINGER_POSITION")
            xyz = self.geometry.fk(side, state)[:3,3]
            _within(xyz, WORKSPACE_MIN, WORKSPACE_MAX, "GEOFENCE_BREACH "+side)
        result = self.geometry.inspect(state, objects, allowed)
        if not result.collision_free:
            raise GuardError(f"COLLISION {result.first}:{result.second} ({result.distance:g} m)")

    def _target(self, node, context):
        width = node.gripper_target_width
        if (not isfinite(width) or not (width == -1 or 0 <= width <= .08)
                or not isfinite(node.gripper_force) or node.gripper_force < 0):
            raise GuardError("GRIPPER_COMMAND")
        if context["arm"] != node.arm_id or context["gripper_target_width"] != width:
            raise GuardError("CONTEXT_MISMATCH")
        if width < 0:
            return None
        target = self.geometry.finger_opening(width)/2
        if context["end_finger_position"] != target:
            raise GuardError("GRIPPER_TARGET_MISMATCH")
        return target

    def _check_fingers(self, context, state, except_arm=None):
        for arm in self.arms:
            if arm != except_arm:
                expected = context["finger_positions"][arm]
                actual = getattr(state, arm+"_finger")
                _within(np.asarray(actual-expected), -1e-6, 1e-6, "GRIPPER_TRACKING "+arm)

    @staticmethod
    def _grasps(objects, releasing=None):
        return [f"grasp:{o.attached_arm}:{o.id}" for o in objects
                if o.attached_arm and o.attached_arm != releasing]

    def gripper(self, node, context, state, phase="before"):
        """Audit measured joints and fingers immediately before/after a gripper command."""
        target = self._target(node,context)
        if target is None or phase not in ("before","after"):
            raise GuardError("GRIPPER_PHASE")
        actual = getattr(state, node.arm_id+"_finger")
        objects = _scene(context)
        release = node.arm_id if node.action_type == "place" else None
        retained = self._grasps(objects, releasing=release)
        self._check_fingers(context, state, node.arm_id if phase == "after" else None)
        if phase == "after":
            if abs(actual-target) > 1e-6:
                raise GuardError("GRIPPER_TRACKING")
            self._position(state,objects,context["after_gripper_rules"] + retained)
            return target
        self._position(state,objects,context["before_gripper_rules"] + self._grasps(objects))
        trial = copy_state(state)
        count = max(1,ceil(abs(target-actual)/.002))
        for opening in np.linspace(actual, target, count+1):
            setattr(trial,node.arm_id+"_finger",float(opening))
            self._position(trial,objects,context["allowed"] + retained)
        self._position(trial,objects,context["after_gripper_rules"] + retained)
        return target

    def prepare(self, nodes, contexts, state):
        """Certify a ready batch against fresh feedback before any arm goal is sent."""
        if not 1 <= len(nodes) <= len(self.arms) or len({n.arm_id for n in nodes}) != len(nodes):
            raise GuardError("INVALID_BATCH")
        ids = [node.node_id for node in nodes]
        if len(set(ids)) != len(ids) or any(i not in contexts for i in ids):
            raise GuardError("MISSING_CONTEXT")
        combined = list(dict.fromkeys(rule for i in ids for rule in contexts[i]["allowed"]))
        if len(nodes) == 2:
            def intrinsic(ctx):
                # A carried piece has a phase-dependent world_pose. Its TCP-
                # relative transform, dimensions and ownership remain fixed.
                return {o["id"]: (o["size"],o["pose"],o["attached_arm"]) for o in ctx["objects"]}
            if (any(n.gripper_target_width >= 0 or n.action_type not in ("move","home") for n in nodes)
                    or intrinsic(contexts[ids[0]]) != intrinsic(contexts[ids[1]])):
                raise GuardError("UNSAFE_CONCURRENCY")
        commands, paths, scenes = {}, [], []
        for node in nodes:
            context = contexts[node.node_id]
            target = self._target(node, context)
            cmd, path = self._command(node, state)
            commands[node.node_id] = cmd
            objects = _scene(context)
            trial = copy_state(state)
            self._check_fingers(context, state)
            carrying = combined + self._grasps(objects)
            self._position(trial,objects,carrying)
            for q in path:
                setattr(trial,node.arm_id,q)
                self._position(trial,objects,carrying)
            if target is not None:
                self.gripper(node,context,trial)
            paths.append(path)
            scenes.append(objects)
        if len(nodes) == 2:
            first, second = nodes
            if not can_overlap(self.geometry,state,first.arm_id,paths[0],second.arm_id,paths[1],
                               scenes[0],combined):
                raise GuardError("UNSAFE_CONCURRENCY")
        return commands
