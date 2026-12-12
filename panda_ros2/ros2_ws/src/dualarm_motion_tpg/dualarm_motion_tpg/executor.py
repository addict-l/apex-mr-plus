"""Feedback-driven execution of guarded Panda temporal plan graphs."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from graphlib import TopologicalSorter
import json
import math
import threading
import time

import numpy as np
import panda_geometry as pg
import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory, GripperCommand
from dualarm_interfaces.action import ExecuteTpg
from dualarm_interfaces.msg import TpgExecutionStatus
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from .context import CONTEXT_QOS, CONTEXT_TOPIC, graph_digest
from .hand import DRY_HAND_TOPIC, translate_hand
from .motion import copy_state
from .safety_guard import GuardError, SafetyGuard


class ExecutionError(ValueError):
    pass


def dependencies(graph, arms):
    nodes = {n.node_id: n for n in graph.nodes}
    frozen = set(graph.completed_node_ids)
    if (not nodes or "" in nodes or len(nodes) != len(graph.nodes) or frozen & nodes.keys()
            or len(frozen) != len(graph.completed_node_ids)):
        raise ExecutionError("Invalid TPG node IDs")
    parents = {node_id: set() for node_id in nodes}
    for node in nodes.values():
        if node.arm_id not in arms:
            raise ExecutionError(f"Invalid arm for {node.node_id}")
    for edge in graph.edges:
        a, b = edge.from_node_id, edge.to_node_id
        if b not in nodes or a not in (nodes.keys() | frozen) or edge.edge_type not in (1, 2):
            raise ExecutionError("Invalid TPG edge")
        if a in nodes and (nodes[a].arm_id == nodes[b].arm_id) != (edge.edge_type == 1):
            raise ExecutionError(f"TPG edge type disagrees with arms for {a} -> {b}")
        if a in nodes:
            parents[b].add(a)
    order = TopologicalSorter(parents)
    order.prepare()  # Reject a cycle before the first controller goal.
    return nodes, order


class JointFeedback:
    def __init__(self):
        self.lock = threading.Lock()
        self.data = {}

    def update(self, msg):
        if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            return
        received = time.monotonic()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1.e-9
        velocities = len(msg.velocity) == len(msg.name)
        with self.lock:
            for i, name in enumerate(msg.name):
                if name in self.data and stamp < self.data[name][0]:
                    continue
                velocity = msg.velocity[i] if velocities else math.nan
                self.data[name] = (stamp, received, msg.position[i], velocity)

    def read(self, arms, now, max_age):
        state, positions, speeds, stamps = pg.State(), [], [], []
        with self.lock:
            for arm in arms:
                names = ([f"{arm}_panda_joint{i}" for i in range(1, 8)]
                         + [f"{arm}_panda_finger_joint{i}" for i in (1, 2)])
                q = []
                for name in names:
                    item = self.data.get(name)
                    if item is None:
                        raise ExecutionError(f"Missing measured {name}")
                    stamp, receipt, value, speed = item
                    if (not math.isfinite(value) or stamp <= 0. or not -0.05 <= now-stamp <= max_age
                            or time.monotonic()-receipt > max_age):
                        raise ExecutionError(f"Stale or invalid measured {name}")
                    q.append(value)
                    stamps.append(stamp)
                    speeds.append(speed)
                if abs(q[7]-q[8]) > 1.e-5 or not all(0. <= v <= 0.04 for v in q[7:]):
                    raise ExecutionError(f"Inconsistent finger measurements on {arm}")
                setattr(state, arm, q[:7])
                setattr(state, arm+"_finger", q[7])
                positions.extend(q)
        return state, min(stamps), np.asarray(positions), np.asarray(speeds)


class Run:
    def __init__(self, goal):
        self.goal = goal
        self.graph = goal.request.graph
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.children = {}
        self.pending_sends = set()
        self.active = set()
        self.completed = list(self.graph.completed_node_ids)
        self.events = []
        self.started = time.monotonic()
        self.peak = 0
        self.arm_sends = 0
        self.gripper_sends = 0
        self.dry = goal.request.dry_run_only
        self.guard = None
        self.feedback_samples = 0
        self.min_interarm_m = None
        self.hand_previews = []


class ExecutorNode(LifecycleNode):
    def __init__(self):
        super().__init__("tpg_executor")
        self.group = ReentrantCallbackGroup()
        self.declare_parameter("arm_mode", "dual")
        hardware = self.declare_parameter("hardware_mode", "mock", ParameterDescriptor(read_only=True)).value
        self.declare_parameter("activate_mock_on_start", False, ParameterDescriptor(read_only=True))
        self.declare_parameter("first_bringup", True, ParameterDescriptor(read_only=hardware == "franka_real"))
        self.declare_parameter("speed_scale", 1.)
        self.declare_parameter("state_max_age_s", 1.)
        self.declare_parameter("stop_timeout_s", 4.)
        self._mutex = threading.RLock()
        self._enabled = False
        self._reserved = False
        self._unconfirmed_stop = None
        self.run = None
        self.feedback_state = JointFeedback()
        self.contexts = OrderedDict()
        self.arms = []
        self.controllers = {}
        self.grippers = {}
        self.add_on_set_parameters_callback(self.parameters_changed)
        self.create_subscription(JointState, "/joint_states", self.observe_feedback,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
                                 callback_group=self.group)
        self.create_subscription(String, CONTEXT_TOPIC, self.context_message, CONTEXT_QOS,
                                 callback_group=self.group)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(TpgExecutionStatus, "/tpg/status", latched)
        self.alert_pub = self.create_publisher(String, "/tpg/alerts", CONTEXT_QOS)
        self.event_pub = self.create_publisher(String, "/tpg/events", QoSProfile(
            depth=64, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.hand_pub = self.create_publisher(String, DRY_HAND_TOPIC, 64)
        self.server = ActionServer(self, ExecuteTpg, "/execute_tpg", execute_callback=self.execute,
                                   goal_callback=self.accept, cancel_callback=self.cancel,
                                   callback_group=self.group)

    def param(self, name):
        return self.get_parameter(name).value

    def parameters_changed(self, params):
        for p in params:
            if p.name == "speed_scale" and not 0 < p.value <= 1:
                return SetParametersResult(successful=False, reason="speed_scale must be in (0, 1]")
            if p.name in ("state_max_age_s", "stop_timeout_s") and not 0 < p.value <= 30:
                return SetParametersResult(successful=False, reason="Invalid feedback timeout")
            if p.name in ("arm_mode", "hardware_mode") and self.arms:
                return SetParametersResult(successful=False, reason="Clean up before changing the workcell")
            if p.name in ("first_bringup", "speed_scale", "state_max_age_s", "stop_timeout_s") and self._reserved:
                return SetParametersResult(successful=False, reason="An execution is active")
        return SetParametersResult(successful=True)

    def on_configure(self, state):
        mode = self.param("arm_mode")
        if (mode not in ("single", "dual") or self.param("hardware_mode") not in ("mock", "franka_real")
                or self.param("hardware_mode") == "franka_real" and not self.param("first_bringup")
                or not 0 < self.param("speed_scale") <= 1 or self.param("state_max_age_s") <= 0):
            return TransitionCallbackReturn.FAILURE
        self.arms = ["left"] if mode == "single" else ["left", "right"]
        if self.param("hardware_mode") == "mock":
            for side in self.arms:
                self.controllers[side] = ActionClient(self, FollowJointTrajectory,
                    f"/{side}_arm_controller/follow_joint_trajectory", callback_group=self.group)
                self.grippers[side] = ActionClient(self, GripperCommand,
                    f"/{side}_gripper/gripper_cmd", callback_group=self.group)
        return super().on_configure(state)

    def on_activate(self, state):
        if self._unconfirmed_stop:
            if not self.stop_and_confirm(self._unconfirmed_stop):
                return TransitionCallbackReturn.FAILURE
            self._unconfirmed_stop = None
        result = super().on_activate(state)
        self._enabled = result == TransitionCallbackReturn.SUCCESS
        if self._enabled:
            idle = TpgExecutionStatus(state="IDLE")
            idle.header.stamp = self.get_clock().now().to_msg()
            self.status_pub.publish(idle)
        return result

    def disable(self):
        with self._mutex:
            self._enabled = False
            if self.run:
                self.run.stop.set()

    def on_deactivate(self, state):
        self.disable()
        return super().on_deactivate(state)

    def on_cleanup(self, state):
        self.disable()
        if self._reserved or self._unconfirmed_stop:
            return TransitionCallbackReturn.FAILURE
        for client in [*self.controllers.values(), *self.grippers.values()]:
            client.destroy()
        self.controllers.clear()
        self.grippers.clear()
        self.arms.clear()
        return super().on_cleanup(state)

    def on_shutdown(self, state):
        self.disable()
        return super().on_shutdown(state)

    def context_message(self, msg):
        try:
            data = json.loads(msg.data)
            digest = data["sha256"]
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("Invalid digest")
            with self._mutex:
                self.contexts[digest] = data
                self.contexts.move_to_end(digest)
                if len(self.contexts) > 8:
                    self.contexts.popitem(last=False)
        except (KeyError, TypeError, ValueError) as error:
            self.get_logger().warning(f"Invalid TPG context: {error}")

    def accept(self, request):
        with self._mutex:
            if (not self._enabled or self._reserved or self._unconfirmed_stop or
                    self.param("hardware_mode") == "franka_real" and
                    (not request.dry_run_only or not request.first_bringup)):
                return GoalResponse.REJECT
            self._reserved = True
            return GoalResponse.ACCEPT

    def cancel(self, goal):
        with self._mutex:
            if self.run and self.run.goal.goal_id == goal.goal_id:
                self.run.stop.set()
        return CancelResponse.ACCEPT

    def measured(self):
        return self.feedback_state.read(self.arms, self.get_clock().now().nanoseconds*1.e-9,
                                        self.param("state_max_age_s"))

    def observe_feedback(self, message):
        self.feedback_state.update(message)
        run = self.run
        if run is None or run.guard is None or run.dry:
            return
        try:
            measured = self.measured()[0]
        except ExecutionError:
            return  # Dispatch and active-goal monitors reject invalid readings.
        distance = run.guard.geometry.interarm_distance(measured) if len(self.arms) == 2 else None
        with run.lock:
            run.feedback_samples += 1
            if distance is not None:
                run.min_interarm_m = distance if run.min_interarm_m is None else min(distance, run.min_interarm_m)

    def live(self, run):
        if run.stop.is_set() or run.goal.is_cancel_requested or not self._enabled:
            raise ExecutionError("Execution stopped")

    def status(self, run, state):
        with run.lock:
            msg = TpgExecutionStatus(plan_id=run.graph.plan_id, revision=run.graph.revision,
                                     state=state, completed_nodes=list(run.completed),
                                     active_nodes=sorted(run.active))
            total = len(run.graph.nodes) + len(run.graph.completed_node_ids)
            msg.progress_ratio = len(run.completed) / max(1, total)
            msg.header.stamp = self.get_clock().now().to_msg()
            self.status_pub.publish(msg)
            if self.run is run and run.goal.is_active:
                run.goal.publish_feedback(ExecuteTpg.Feedback(status=msg))

    def event(self, run, node, kind):
        with run.lock:
            if kind == "start":
                run.active.add(node.node_id)
                run.peak = max(run.peak, len(run.active))
            else:
                run.active.remove(node.node_id)
                run.completed.append(node.node_id)
            record = dict(event=kind, node_id=node.node_id, arm_id=node.arm_id,
                          action_type=node.action_type, block_id=node.block_id,
                          slot_id=node.slot_id, skill_step_id=node.skill_step_id,
                          elapsed_s=time.monotonic()-run.started)
            run.events.append(record)
            self.event_pub.publish(String(data=json.dumps(dict(plan_id=run.graph.plan_id,
                revision=run.graph.revision, **record))))
            self.status(run, "RUNNING")

    def send(self, run, client, goal, timeout, category):
        # Register the pending send before letting a concurrent cancel take
        # effect. A late acceptance is cancelled even if the waiter timed out.
        with self._mutex, run.lock:
            self.live(run)
            self.measured()
            if self.param("hardware_mode") != "mock" or run.dry or not client.server_is_ready():
                raise ExecutionError(f"{category} controller unavailable or dispatch disabled")
            future = client.send_goal_async(goal)
            run.pending_sends.add(future)
            if category == "arm":
                run.arm_sends += 1
            else:
                run.gripper_sends += 1
        def accepted(f):
            with run.lock:
                try:
                    child = f.result()
                    if child and child.accepted:
                        result = child.get_result_async()
                        run.children[f] = (child, result)
                        if run.stop.is_set():
                            child.cancel_goal_async()
                finally:
                    run.pending_sends.discard(f)
        future.add_done_callback(accepted)
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            self.live(run)
            self.measured()
            with run.lock:
                if future not in run.pending_sends:
                    if future not in run.children:
                        raise ExecutionError(f"{category} controller rejected goal")
                    _, result = run.children[future]
                    if result.done():
                        reply = result.result()
                        del run.children[future]
                        if reply.status != GoalStatus.STATUS_SUCCEEDED:
                            raise ExecutionError(f"{category} controller status {reply.status}")
                        return reply.result
            run.stop.wait(.01)
        raise ExecutionError(f"{category} controller timed out")

    def endpoint(self, run, node, target, finger=False, validate=None):
        # The action result and joint feedback are independent DDS streams.
        # A cached, almost-seated sample can still have a positive support gap.
        # Only source samples produced after we received SUCCESS can confirm it.
        arm = node.arm_id
        cutoff = self.get_clock().now().nanoseconds*1.e-9
        stamp = cutoff
        previous = None
        stable = 0
        detail = "no post-result observation"
        deadline = time.monotonic()+2.5
        while time.monotonic() < deadline:
            self.live(run)
            state, observed, _, _ = self.measured()
            if observed > stamp:
                stamp = observed
                actual = np.asarray(getattr(state, arm+"_finger" if finger else arm))
                result = None
                detail = "joint endpoint has not settled"
                if np.max(abs(actual-target)) <= 1.e-9:
                    try:
                        result = validate(state) if validate else None
                    except GuardError as exc:
                        detail = str(exc)
                        stable = 0
                    else:
                        still = previous is not None and np.max(abs(actual-previous)) <= 1.e-12
                        stable = stable+1 if still else 1
                        if stable >= 3:
                            return state, result
                else:
                    stable = 0
                previous = actual.copy()
            run.stop.wait(.008)
        arm_q = {side: list(getattr(state, side)) for side in self.arms}
        fingers = {side: getattr(state, side+"_finger") for side in self.arms}
        raise ExecutionError(f"{node.node_id} endpoint unconfirmed: {detail}, "
                             f"post_result_dt={stamp-cutoff:.9f}, q={arm_q}, fingers={fingers}, "
                             f"target={np.asarray(target).tolist()}")

    def run_node(self, run, node, trajectory, context, guard, start):
        arm = node.arm_id
        self.live(run)
        self.event(run, node, "start")
        end_q = np.asarray(trajectory.points[-1].positions)
        finger = node.gripper_target_width >= 0.
        if run.dry:
            finished = copy_state(start)
            setattr(finished, arm, end_q)
            if finger:
                target = guard.gripper(node, context, finished, "before")
                setattr(finished, arm+"_finger", target)
                guard.gripper(node, context, finished, "after")
                if self.param("hardware_mode") == "franka_real":
                    preview = translate_hand(guard.geometry,node,context,target,
                                             run.goal.request.first_bringup,guard.speed_scale)
                    preview.update(plan_id=run.graph.plan_id, revision=run.graph.revision,
                                   graph_sha256=run.digest, goal_id=bytes(run.goal.goal_id.uuid).hex(),
                                   stamp_ns=self.get_clock().now().nanoseconds)
                    with run.lock:
                        self.live(run)
                        run.hand_previews.append(preview)
                        self.hand_pub.publish(String(data=json.dumps(preview,allow_nan=False)))
        else:
            duration = trajectory.points[-1].time_from_start
            timeout = duration.sec+duration.nanosec*1.e-9+5.
            reply = self.send(run, self.controllers[arm], FollowJointTrajectory.Goal(
                trajectory=trajectory), timeout, "arm")
            if reply.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
                raise ExecutionError(f"{arm} trajectory failed: {reply.error_string}")
            before = (lambda s: guard.gripper(node, context, s, "before")) if finger else None
            finished, target = self.endpoint(run, node, end_q, validate=before)
            if finger:
                self.live(run)
                goal = GripperCommand.Goal()
                goal.command.position, goal.command.max_effort = target, node.gripper_force
                reply = self.send(run, self.grippers[arm], goal, 5., "gripper")
                if not reply.reached_goal or not math.isfinite(reply.position):
                    raise ExecutionError(f"{arm} gripper failed to reach target")
                finished, _ = self.endpoint(run, node, target, finger=True,
                                            validate=lambda s: guard.gripper(node, context, s, "after"))
        self.live(run)
        self.event(run, node, "finish")
        return finished

    def stop_and_confirm(self, run):
        run.stop.set()
        self.status(run, "SAFE_STOPPING")
        if run.dry:
            return True
        deadline = time.monotonic()+self.param("stop_timeout_s")
        cancelled = set()
        previous = None
        quiet_frames = 0
        while time.monotonic() < deadline:
            with run.lock:
                for token, (child, result) in list(run.children.items()):
                    if result.done():
                        del run.children[token]
                    elif token not in cancelled:
                        child.cancel_goal_async()
                        cancelled.add(token)
                outstanding = bool(run.children or run.pending_sends)
            if not outstanding:
                try:
                    _, stamp, q, v = self.measured()
                except ExecutionError:
                    quiet_frames = 0
                else:
                    if previous is None or stamp > previous[0]:
                        moving = np.any(abs(v[np.isfinite(v)]) > .002)
                        if previous is not None:
                            moving |= np.max(abs(q-previous[1])) > .002*(stamp-previous[0])+1.e-8
                        quiet_frames = 0 if moving else quiet_frames+1
                        previous = stamp, q
                        if quiet_frames >= 3:
                            return True
            time.sleep(.012)
        return False

    def execute(self, goal):
        run = Run(goal)
        with self._mutex:
            self.run = run
        success = False
        reason = ""
        final = "ABORTED"
        try:
            nodes, order = dependencies(run.graph, self.arms)
            digest = graph_digest(run.graph)
            run.digest = digest
            deadline = time.monotonic()+2.
            while digest not in self.contexts and time.monotonic() < deadline:
                self.live(run)
                run.stop.wait(.02)
            with self._mutex:
                context = self.contexts.get(digest)
            if (not context or context.get("arm_mode") != self.param("arm_mode")
                    or context.get("first_bringup") != goal.request.first_bringup
                    or set(context["nodes"]) != nodes.keys()):
                raise ExecutionError("Missing or mismatched compiled graph context")
            if self.param("first_bringup") and not goal.request.first_bringup:
                raise ExecutionError("first_bringup profile required")
            guard = SafetyGuard(self.param("arm_mode"), goal.request.first_bringup, self.param("speed_scale"))
            run.guard = guard
            state = self.measured()[0]
            self.status(run, "RUNNING")
            with ThreadPoolExecutor(max_workers=len(self.arms)) as pool:
                while order.is_active():
                    self.live(run)
                    ready = [nodes[key] for key in order.get_ready()]
                    if not ready or len({n.arm_id for n in ready}) != len(ready):
                        raise ExecutionError("Ambiguous same-arm or deadlocked TPG frontier")
                    if not run.dry:
                        state = self.measured()[0]
                    trajectories = guard.prepare(ready, context["nodes"], state)
                    if not run.dry:
                        fresh = self.measured()[0]
                        for arm in self.arms:
                            if (np.max(abs(np.asarray(getattr(fresh,arm))-getattr(state,arm))) > 1.e-8 or
                                    abs(getattr(fresh,arm+"_finger")-getattr(state,arm+"_finger")) > 1.e-8):
                                raise ExecutionError("Joint state changed during pre-dispatch audit")
                    futures = {pool.submit(self.run_node, run, n, trajectories[n.node_id],
                               context["nodes"][n.node_id], guard, copy_state(state)): n for n in ready}
                    try:
                        while futures:
                            self.live(run)
                            done, _ = wait(futures, timeout=.025, return_when=FIRST_COMPLETED)
                            for future in done:
                                n = futures.pop(future)
                                finished = future.result()
                                if run.dry:
                                    # Each member changes its own arm; combine the endpoints.
                                    setattr(state, n.arm_id, getattr(finished, n.arm_id))
                                    setattr(state, n.arm_id+"_finger", getattr(finished, n.arm_id+"_finger"))
                                order.done(n.node_id)
                    except Exception:
                        run.stop.set()
                        raise
            final, success = "SUCCEEDED", True
            goal.succeed()
        except Exception as exc:
            reason = str(exc)
            confirmed = self.stop_and_confirm(run)
            if not confirmed:
                reason += "; stop could not be confirmed from fresh joint feedback"
                if run.arm_sends or run.gripper_sends:
                    self._unconfirmed_stop = run
            if goal.is_cancel_requested and confirmed:
                final = "PAUSED"
                goal.canceled()
            else:
                goal.abort()
            self.alert_pub.publish(String(data=reason))
            self.get_logger().warning(reason)
        finally:
            if success or final == "PAUSED":
                run.active.clear()
            self.status(run, final)
            with self._mutex:
                self.run = None
                self._reserved = False
        return ExecuteTpg.Result(success=success, final_state=final, completed_nodes=run.completed,
            wall_duration_s=time.monotonic()-run.started, summary_json=json.dumps(dict(
                events=run.events, peak_concurrent=run.peak, arm_goals_sent=run.arm_sends,
                hand_previews=run.hand_previews, dry_run_only=run.dry,
                gripper_goals_sent=run.gripper_sends, measured_feedback_samples=run.feedback_samples,
                min_measured_interarm_m=run.min_interarm_m, failure_reason=reason)))


def main():
    rclpy.init()
    node = ExecutorNode()
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    try:
        if node.param("activate_mock_on_start"):
            if node.param("hardware_mode") != "mock":
                raise RuntimeError("Automatic startup requires mock controllers")
            for transition in (node.trigger_configure, node.trigger_activate):
                if transition() != TransitionCallbackReturn.SUCCESS:
                    raise RuntimeError(f"Mock executor startup failed at {transition.__name__}")
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.disable()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
