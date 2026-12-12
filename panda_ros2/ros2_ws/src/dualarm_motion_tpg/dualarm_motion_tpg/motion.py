"""In-process Panda motion generation in the workcell world frame."""

import numpy as np
import panda_geometry
import ruckig


DT = 0.01
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
V_MAX = np.array([2.175] * 4 + [2.61] * 3)
A_MAX = np.array([15., 7.5, 10., 12.5, 15., 20., 20.])
J_MAX = np.array([7500., 3750., 5000., 6250., 7500., 10000., 10000.])
WORKSPACE_MIN = np.array([-0.95, -0.95, 0.42])  # worktable top + 20 mm
WORKSPACE_MAX = np.array([0.95, 0.95, 1.35])


class MotionError(ValueError):
    """An infeasible pose, path or profile."""


def copy_state(state):
    result = panda_geometry.State()
    result.left, result.right = state.left, state.right
    result.left_finger, result.right_finger = state.left_finger, state.right_finger
    return result


def _configuration(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (7,) or not np.all(np.isfinite(q)):
        raise ValueError("Expected seven finite joint positions")
    return q


class Motion:
    def __init__(self, geometry, first_bringup):
        self.geometry = geometry
        self.first_bringup = first_bringup
        self.profile = "first_bringup" if first_bringup else "normal"
        margin = 0.08 if first_bringup else 0.05
        self.lower, self.upper = Q_MIN + margin, Q_MAX - margin
        self.velocity = V_MAX * (0.15 if first_bringup else 0.40)
        self.acceleration = A_MAX * (0.15 if first_bringup else 0.30)
        self.jerk = J_MAX * (0.10 if first_bringup else 0.25)
        self.arms = ["left"]
        try:
            geometry.fk("right", panda_geometry.State())
        except ValueError:
            pass  # A single-arm URDF has no right hand TCP.
        else:
            self.arms.append("right")

    def check(self, arm, state, objects=(), allowed=()):
        """Check both arms at one instant and return the requested TCP xyz and clearance."""
        if arm not in self.arms:
            raise ValueError(f"Inactive arm {arm}")
        checked = self.geometry.check_trajectory_batch(
            arm, state, [getattr(state, arm)], self.first_bringup, objects, allowed, False)
        if not checked.success:
            raise MotionError(checked.error)
        return checked.tcp_positions[0].tolist(), checked.min_distance

    def solve(self, arm, state, target, objects=(), allowed=()):
        target = np.asarray(target, dtype=float)
        if target.shape != (4, 4) or not np.isfinite(target).all():
            raise ValueError("Invalid TCP transform")
        if np.any(target[:3, 3] < WORKSPACE_MIN) or np.any(target[:3, 3] > WORKSPACE_MAX):
            raise MotionError(f"IK target outside workcell fence: {target[:3, 3].tolist()}")
        result = self.geometry.solve_ik_multi_seed(arm, target, state, self.first_bringup, objects, allowed)
        if not result.success:
            raise MotionError(f"No valid {arm} IK branch at {target[:3, 3].tolist()}")
        return list(result.solution)

    def _route(self, arm, state, goal, objects, allowed, resolution, force_rrt=False):
        route = self.geometry.plan_route(arm, state, goal, self.first_bringup, objects, allowed, resolution, force_rrt)
        if not route:
            raise MotionError("No collision-free joint path within RRT search budget")
        return [np.asarray(q) for q in route]

    def _samples(self, path, blend):
        zero = np.zeros(7)
        boundary_v = [zero.copy() for _ in path]
        if blend:
            for i in range(1, len(path)-1):
                incoming, outgoing = path[i]-path[i-1], path[i+1]-path[i]
                if incoming @ outgoing > 0:
                    # Carry velocity only through coordinates continuing in the
                    # same direction; all node and reversal endpoints stay at rest.
                    cap = np.minimum(self.velocity*0.24,
                                     np.sqrt(self.acceleration*np.minimum(abs(incoming), abs(outgoing)))*0.4)
                    boundary_v[i] = np.where(incoming*outgoing > 0, np.sign(incoming)*cap, 0.)
        yield path[0], zero, zero
        for i, (a, b) in enumerate(zip(path, path[1:])):
            inp = ruckig.InputParameter(7)
            inp.current_position, inp.target_position = a.tolist(), b.tolist()
            inp.current_velocity, inp.target_velocity = boundary_v[i].tolist(), boundary_v[i+1].tolist()
            inp.current_acceleration, inp.target_acceleration = [0.]*7, [0.]*7
            inp.max_velocity = (0.98*self.velocity).tolist()
            inp.max_acceleration = (0.98*self.acceleration).tolist()
            inp.max_jerk = np.minimum(0.98*self.jerk, self.acceleration/0.04).tolist()
            inp.duration_discretization = ruckig.Discrete
            inp.synchronization = ruckig.Phase
            trajectory = ruckig.Trajectory(7)
            try:
                result = ruckig.Ruckig(7, DT).calculate(inp, trajectory)
            except RuntimeError as exc:
                raise MotionError(f"Ruckig rejected segment {i}") from exc
            if result not in (ruckig.Working, ruckig.Finished):
                raise MotionError(f"Ruckig calculation failed: {result}")
            count = round(trajectory.duration/DT)
            for tick in range(1, count):
                yield tuple(np.asarray(x) for x in trajectory.at_time(tick*DT))
            yield b, boundary_v[i+1], zero

    def plan(self, arm, state, goals, objects=(), allowed=()):
        """Route through each requested goal and audit all emitted 100 Hz samples."""
        trial = copy_state(state)
        self.check(arm, trial, objects, allowed)
        start = _configuration(getattr(trial, arm))
        destinations = []
        for goal in goals:
            q = _configuration(goal)
            setattr(trial, arm, q)
            self.check(arm, trial, objects, allowed)
            if not np.array_equal(q, destinations[-1] if destinations else start):
                destinations.append(q)

        def emit(path, blend):
            positions, velocities, accelerations = (np.asarray(component) for component in
                                                     zip(*self._samples(path, blend)))
            checked = self.geometry.check_trajectory_batch(arm, state, positions, self.first_bringup, objects, allowed)
            if not checked.success:
                raise MotionError(f"{checked.error} (sample {checked.first_invalid})")
            if (np.any(abs(velocities) > self.velocity+1e-8)
                    or np.any(abs(accelerations) > self.acceleration+1e-8)
                    or np.any(abs(np.diff(accelerations,axis=0)) > self.jerk*DT+1e-8)):
                raise MotionError("Sample exceeds active FCI derivative limits")
            points = [dict(time_from_start=i*DT, positions=q, velocities=v, accelerations=a)
                      for i,(q,v,a) in enumerate(zip(positions.tolist(),velocities.tolist(),accelerations.tolist()))]
            interarm = checked.min_interarm_distance if len(self.arms) == 2 else None
            return dict(arm_id=arm, profile=self.profile, start_q=start.tolist(), points=points,
                        tcp_positions=np.asarray(checked.tcp_positions).tolist(), min_distance_m=checked.min_distance,
                        min_interarm_distance_m=interarm)

        path = [start]
        if not destinations:
            return emit([start, start], False)
        for goal in destinations:
            setattr(trial, arm, path[-1])
            path += self._route(arm, trial, goal, objects, allowed, 0.045)
        if len(path) > 2:
            try:
                return emit(path, True)
            except MotionError:
                pass  # A rounded corner can leave a narrow free corridor.
        try:
            return emit(path, False)
        except MotionError:
            # A small obstacle may lie between the coarse search samples. Check
            # each replacement edge at finer resolution before retiming it.
            path = [start]
            for goal in destinations:
                setattr(trial, arm, path[-1])
                path += self._route(arm, trial, goal, objects, allowed, 0.008)
            return emit(path, False)
