"""Replan and splice Panda assembly graphs from confirmed, stopped measurements."""
from collections import deque
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import uuid

import numpy as np
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from dualarm_interfaces.action import ExecuteTpg, RunAssemblyTask
from dualarm_interfaces.msg import FaultReport, WorldFactState
from dualarm_interfaces.srv import CompileTpg, PlanTask, ReplanFromState
from dualarm_motion_tpg.audit import export_graph, fixture_assets, write_json
from dualarm_motion_tpg.compiler import Compiler, raised
from dualarm_motion_tpg.context import graph_digest
from dualarm_motion_tpg.executor import JointFeedback
from dualarm_motion_tpg.motion import V_MAX, copy_state
from dualarm_skillnet_planner.recovery import location_row
from skillnet.core.logic import parse_fact


class RecoveryError(ValueError):
    pass


class TaskCanceled(RecoveryError):
    pass


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1.e-9


def pose_record(obj):
    p, q = obj.pose.pose.position, obj.pose.pose.orientation
    return [obj.object_id, obj.attached, obj.attached_arm, obj.pose.header.frame_id,
            list(obj.size_xyz), [p.x,p.y,p.z,q.x,q.y,q.z,q.w]]


def path_signature(q, world, fingers, scales):
    # The same observed start, geometry and controller limits select the same
    # deterministic path. Source timestamps and retry counters are not geometry.
    evidence = [q, sorted(map(pose_record, world.objects)), fingers, scales]
    return hashlib.sha256(json.dumps(evidence,sort_keys=True,allow_nan=False).encode()).hexdigest()


def dynamic_reach(request, plan, world, fingers):
    """Only grant reachability for an occupied dynamic site after a native IK check."""
    locations = [location_row(t) for t in world.dynamic_locations]
    ids = {row["id"] for row in locations}
    at = [f.args for f in map(parse_fact,world.facts) if f.predicate == "at" and f.args[1] in ids]
    if not at:
        return []
    probe = deepcopy(plan)
    existing = {l["id"] for l in probe["task_data"]["location"]}
    probe["task_data"]["location"] += [l for l in locations if l["id"] not in existing]
    probe.update(initial_facts=list(world.facts), schedule=[], task_graph=None)
    compiler = Compiler(request,probe,CompileTpg.Response().graph,{},fingers)
    rules = []
    for block, site in at:
        obj = compiler.objects[block]
        for symbol, arm in (("A","left"), ("B","right")):
            if arm not in compiler.arms or arm in compiler.held or arm in compiler.support:
                continue
            state = copy_state(compiler.state)
            setattr(state,arm+"_finger",compiler.geo.finger_opening(compiler.pregrasp)/2)
            target = compiler.grip(arm,obj)
            try:
                q = compiler.motion.solve(arm,state,raised(target),compiler.scene,compiler.contact_rules())
                setattr(state,arm,q)
                compiler.motion.solve(arm,state,target,compiler.scene,compiler.contact_rules(compiler.tips(arm,obj)))
            except ValueError:
                continue
            rules.append(dict(fact=f"reach({symbol}, {site})",status="VALID",source="observed pickup IK"))
    return rules


class Orchestrator(Node):
    def __init__(self):
        super().__init__("task_orchestrator")
        self.group = ReentrantCallbackGroup()
        self.declare_parameter("hardware_mode","mock")
        self.declare_parameter("output_dir","/workspace/out")
        self.declare_parameter("planning_budget_s",30.)
        self.declare_parameter("recovery_budget_s",60.)
        self.declare_parameter("max_replans",3)
        self.lock = threading.RLock()
        self.busy = False
        self.world = None
        self.joints = JointFeedback()
        self.faults = deque(maxlen=64)
        self.conditions = {}
        self.rate_audit = None
        latched = QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        evidence = QoSProfile(depth=10,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.context_pub = self.create_publisher(String,"/assembly/context",latched)
        self.create_subscription(JointState,"/joint_states",self.joint_feedback,qos_profile_sensor_data,
                                 callback_group=self.group)
        self.create_subscription(WorldFactState,"/world_fact_state",self.observe,latched,callback_group=self.group)
        self.create_subscription(FaultReport,"/fault_events",self.faults.append,evidence,callback_group=self.group)
        self.create_subscription(String,"/fault_monitor/condition",self.condition,evidence,callback_group=self.group)
        self.planner = self.create_client(PlanTask,"/plan_task",callback_group=self.group)
        self.replanner = self.create_client(ReplanFromState,"/replan_from_state",callback_group=self.group)
        self.compiler = self.create_client(CompileTpg,"/compile_tpg",callback_group=self.group)
        self.tpg_client = ActionClient(self,ExecuteTpg,"/execute_tpg",callback_group=self.group)
        self.action = ActionServer(self,RunAssemblyTask,"/run_assembly_task",execute_callback=self.execute,
                                   goal_callback=self.accept,cancel_callback=lambda _: CancelResponse.ACCEPT,
                                   callback_group=self.group)

    def observe(self, msg):
        with self.lock:
            self.world = msg

    def joint_feedback(self, msg):
        self.joints.update(msg)
        with self.lock:
            audit = self.rate_audit
            if audit is None:
                return
            positions = dict(zip(msg.name,msg.position))
            t = stamp(msg)
            for side, arm in audit.items():
                names = [f"{side}_panda_joint{i}" for i in range(1,8)]
                if not all(n in positions and math.isfinite(positions[n]) for n in names):
                    continue
                q = np.array([positions[n] for n in names])
                window = arm["window"]
                if window and t <= window[-1][0]:
                    continue
                window.append((t,q))
                # A 100 ms encoder secant uses actual source timestamps and
                # avoids treating a jittering single DDS period as a velocity.
                while len(window) > 1 and t-window[1][0] >= .10:
                    window.popleft()
                dt = t-window[0][0]
                if .10 <= dt <= .25:
                    estimate = abs(q-window[0][1])/dt
                    arm["peak"] = np.maximum(arm["peak"],estimate)
                    arm["samples"] += 1

    def condition(self, msg):
        try:
            item = json.loads(msg.data)
            key = (item["plan_id"],item["revision"],item["arm_id"],item["kind"])
            with self.lock:
                self.conditions[key] = item
        except (ValueError,KeyError,TypeError):
            return

    def accept(self, goal):
        with self.lock:
            if self.busy or goal.arm_mode not in ("single","dual") or self.get_parameter("hardware_mode").value != "mock":
                return GoalResponse.REJECT
            self.busy = True
            return GoalResponse.ACCEPT

    def ros_now(self):
        return self.get_clock().now().nanoseconds*1.e-9

    @staticmethod
    def feedback(goal, stage, message, progress=0.):
        goal.publish_feedback(RunAssemblyTask.Feedback(stage=stage,message=message,progress_ratio=progress))

    @staticmethod
    def wait(predicate, deadline, goal=None, label="operation"):
        while time.monotonic() < deadline and rclpy.ok():
            if goal and goal.is_cancel_requested:
                raise TaskCanceled("Assembly canceled")
            value = predicate()
            if value:
                return value
            time.sleep(.012)
        raise RecoveryError(f"Timeout waiting for {label}")

    def service(self, client, request, deadline, goal):
        self.wait(client.service_is_ready,deadline,goal,client.srv_name)
        future = client.call_async(request)
        self.wait(future.done,deadline,goal,client.srv_name)
        return future.result()

    def publish_plan(self, plan, session, graph=None):
        data = {k:plan[k] for k in ("task_toml_path","skills_toml_path","arm_mode","task_data","schedule","path_version")}
        data.update(plan_id=session["run_id"],run_id=session["run_id"],revision=session["revision"],
                    first_bringup=session["first_bringup"],speed_scales=plan["speed_scales"])
        if graph is not None:
            data["graph_sha256"] = graph_digest(graph)
            data["nodes"] = [{k:getattr(node,k) for k in ("node_id","arm_id","action_type","block_id",
                "slot_id","skill_step_id","gripper_target_width")} for node in graph.nodes]
        self.context_pub.publish(String(data=json.dumps(data, allow_nan=False)))

    def snapshot(self, goal, arms, data, after, deadline, expected=()):
        required = {b["id"] for b in data["block"]}
        def ready():
            with self.lock:
                world = self.world
            if not world or stamp(world) <= after or not 0 <= self.ros_now()-stamp(world) <= 1.:
                return None
            ids = [o.object_id for o in world.objects]
            if not required <= set(ids) or len(ids) != len(set(ids)) or not set(expected) <= set(world.facts):
                return None
            try:
                state, joint_stamp, _, _ = self.joints.read(arms,self.ros_now(),1.)
            except ValueError:
                return None
            if joint_stamp <= after:
                return None
            q = {arm:list(getattr(state,arm)) for arm in arms}
            fingers = {arm:getattr(state,arm+"_finger") for arm in arms}
            return world,q,fingers
        return self.wait(ready,deadline,goal,"post-stop object and joint measurements")

    @staticmethod
    def compile_request(goal, plan, q, world, session):
        return CompileTpg.Request(plan_json=json.dumps(plan,allow_nan=False),
            arm_mode=goal.request.arm_mode,first_bringup=goal.request.first_bringup,
            current_left_q=q["left"],current_right_q=q.get("right",[]),scene_objects=list(world.objects),
            frozen_completed_nodes=session["frozen"],revision=session["revision"])

    def fault_for(self, graph, started):
        ids = {n.node_id for n in graph.nodes}
        with self.lock:
            items = self.faults.copy()
        for fault in items:
            if stamp(fault) < started or fault.active_node_id not in ids:
                continue
            detail = json.loads(fault.detail_json or "{}")
            if detail.get("plan_id", graph.plan_id) == graph.plan_id and detail.get("revision",graph.revision) == graph.revision:
                return fault
        return None

    def stop_execution(self, handle, result):
        deadline = time.monotonic()+12.
        if not result.done():
            cancel = handle.cancel_goal_async()
            self.wait(cancel.done,deadline,label="executor cancel acknowledgement")
        self.wait(result.done,deadline,label="executor standstill")
        stopped = result.result().result
        if stopped.final_state != "PAUSED":
            raise RecoveryError(f"Executor did not confirm safe pause: {stopped.summary_json}")
        return stopped

    def run_graph(self, goal, graph, session, recovery):
        self.wait(self.tpg_client.server_is_ready,time.monotonic()+10,goal,"executor")
        started = self.ros_now()
        future = self.tpg_client.send_goal_async(ExecuteTpg.Goal(graph=graph,first_bringup=session["first_bringup"]))
        # Once sent, acquire the child handle even if parent cancellation arrives.
        self.wait(future.done,time.monotonic()+15,label="executor acceptance")
        child = future.result()
        if not child.accepted:
            raise RecoveryError("Executor rejected graph")
        result = child.get_result_async()
        with self.lock:
            self.rate_audit = {side:dict(window=deque(maxlen=50),peak=np.zeros(7),samples=0)
                               for side in session["speed_scales"]}
        if recovery:
            recovery["resume_s"] = time.monotonic()-recovery["detected_monotonic"]
            if recovery["resume_s"] > recovery["budget_s"]:
                self.stop_execution(child,result)
                raise RecoveryError("Recovery resume exceeded budget")
        nodes = {n.node_id:n for n in graph.nodes}
        bound = sum(n.trajectory.points[-1].time_from_start.sec+1. for n in graph.nodes)
        deadline = time.monotonic()+max(60., 3*bound+10*len(nodes))
        fault = None
        while not result.done():
            if goal.is_cancel_requested:
                stopped = self.stop_execution(child,result)
                session["frozen"] = list(stopped.completed_nodes)
                raise TaskCanceled("Assembly canceled after confirmed controller stop")
            fault = self.fault_for(graph,started)
            if fault:
                stopped = self.stop_execution(child,result)
                break
            if time.monotonic() >= deadline:
                self.stop_execution(child,result)
                raise RecoveryError("Execution deadline exceeded")
            time.sleep(.012)
        if not fault:
            stopped = result.result().result
            if not stopped.success:
                raise RecoveryError(f"Executor {stopped.final_state}: {stopped.summary_json}")
        session["frozen"] = list(stopped.completed_nodes)
        feedback = json.loads(stopped.summary_json)
        profile_velocity = (.15 if session["first_bringup"] else .40)*V_MAX
        with self.lock:
            feedback["encoder_rates"] = {side:dict(
                windows=arm["samples"],peak_100ms_rad_s=arm["peak"].tolist(),
                max_ratio_of_profile=float(np.max(arm["peak"]/profile_velocity)),
                within_arm_speed_scale=bool(np.all(arm["peak"] <= profile_velocity*session["speed_scales"][side])))
                for side,arm in self.rate_audit.items()}
            self.rate_audit = None
        session["executions"].append(dict(revision=graph.revision,final_state=stopped.final_state,
                                          wall_s=stopped.wall_duration_s,**feedback))
        for name in stopped.completed_nodes:
            if name in nodes:
                session["frontier"][nodes[name].arm_id] = name
        return fault

    def replan(self, goal, plan, graph, fault, session, deadline, record, snapshot):
        world,q,fingers = snapshot
        if not world.structural_stable:
            raise RecoveryError("Observed assembly is structurally unstable")
        node = next(n for n in graph.nodes if n.node_id == fault.active_node_id)
        action = next((s for s in plan["schedule"] if s["step_id"] == node.skill_step_id), None)
        if action is None:
            action = next((s for s in plan["schedule"] if node.block_id in s["args"] and
                           ("A" if node.arm_id == "left" else "B") in s["arms"]), None)
        if not action:
            raise RecoveryError(f"No grounded action for fault on {node.node_id}")
        detail = json.loads(fault.detail_json or "{}")
        key = (graph.plan_id,graph.revision,fault.arm_id,fault.kind)
        if fault.kind in (FaultReport.KIND_PATH_BLOCKED,FaultReport.KIND_ARM_FAILURE) and not fault.persistent:
            def cleared():
                with self.lock:
                    condition = self.conditions.get(key,{})
                return condition and condition.get("active") is False and condition.get("measured_stamp_ns",0)*1e-9 >= stamp(fault)
            self.wait(cleared,deadline,goal,"observed force/reflex recovery")
        cut = dict(state=sorted(world.facts),action=action["action"],path_version=plan["path_version"])
        if cut not in session["cuts"]:
            session["cuts"].append(cut)
        if fault.kind == FaultReport.KIND_SPEED_DEGRADED:
            scale = detail.get("speed_scale")
            if not isinstance(scale,(float,int)) or not 0 < scale < 1 or fault.arm_id not in session["speed_scales"]:
                raise RecoveryError("Missing measured speed degradation")
            session["speed_scales"][fault.arm_id] = min(scale,session["speed_scales"][fault.arm_id])
        signature = path_signature(q,world,fingers,session["speed_scales"])
        previous = session["signatures"].get(signature)
        version = previous or ("path-"+signature[:16])
        session["signatures"][signature] = version
        fault = deepcopy(fault)
        detail.update(path_version=version,speed_scales=session["speed_scales"])
        fault.detail_json = json.dumps(detail)
        base_request = self.compile_request(goal,plan,q,world,session)
        overrides = dynamic_reach(base_request,plan,world,fingers)
        if fault.persistent:
            side = {"left":"A","right":"B"}[fault.arm_id]
            unavailable = None
            if fault.kind == FaultReport.KIND_ARM_FAILURE:
                unavailable = f"reach({side}, *)"
                if fault.arm_id not in session["disabled_arms"]:
                    session["disabled_arms"].append(fault.arm_id)
            elif fault.kind == FaultReport.KIND_GRASP_SLIP and fault.block_id:
                unavailable = f"liftable({side}, {fault.block_id})"
            elif fault.kind in (FaultReport.KIND_PLACE_DEVIATION,FaultReport.KIND_SUPPORT_LOSS,
                                 FaultReport.KIND_HANDOVER_FAIL) and fault.slot_id:
                unavailable = f"reach({side}, {fault.slot_id})"
            if unavailable:
                overrides.append(dict(fact=unavailable,status="INVALID",source=f"persistent R{fault.kind}"))
        session["overrides"].update({row["fact"]:row for row in overrides})
        request = ReplanFromState.Request(task_toml_path=plan["task_toml_path"],
            skills_toml_path=plan["skills_toml_path"],current_state=world,fault=fault,
            cuts_json=[json.dumps(c) for c in session["cuts"]],
            capability_overrides_json=[json.dumps(c) for c in session["overrides"].values()],
            time_budget_s=max(.001,deadline-time.monotonic()))
        response = self.service(self.replanner,request,deadline,goal)
        if not response.solved:
            raise RecoveryError(f"Replan {response.status}: {response.message}")
        next_plan = json.loads(response.plan_json)
        next_plan.update(plan_id=session["run_id"],speed_scales=session["speed_scales"],
                         disabled_arms=session["disabled_arms"],splice_frontier=session["frontier"])
        record.update(facts=list(world.facts),dynamic_locations=list(world.dynamic_locations),
                      measured_q=q,measured_fingers=fingers,scene=[pose_record(o) for o in world.objects],
                      cut=cut,new_path_version=version,failed_step_state=action["state_before"],
                      frozen=list(session["frozen"]),capability_overrides=list(session["overrides"].values()),
                      replan_s=time.monotonic()-record["detected_monotonic"])
        return next_plan

    def execute(self, goal):
        started = time.monotonic()
        run_id = uuid.uuid4().hex
        mode = goal.request.arm_mode
        arms = ["left"] if mode == "single" else ["left","right"]
        root = Path(self.get_parameter("output_dir").value)
        report_path = root/"m5_recovery_reports"/(run_id+".json")
        session = dict(run_id=run_id,revision=0,first_bringup=goal.request.first_bringup,
                       speed_scales={arm:1. for arm in arms},frozen=[],frontier={},executions=[],
                       recoveries=[],cuts=[],overrides={},signatures={},disabled_arms=[])
        success = False
        try:
            assets = fixture_assets()
            task = Path(goal.request.task_toml_path)
            if not task.is_absolute():
                task = assets/"panda_workcell"/task.with_suffix(".toml")
            session["task_toml_path"] = str(task.resolve(strict=True))
            self.feedback(goal,"PLANNING","Solving Panda assembly schedule")
            budget = self.get_parameter("planning_budget_s").value
            response = self.service(self.planner,PlanTask.Request(task_toml_path=str(task),
                skills_toml_path=str(assets/"skills"/"blocks_v1.toml"),arm_mode=mode,time_budget_s=budget,
                enable_hmax=True,enable_pdb=True),time.monotonic()+budget+5.,goal)
            if not response.solved:
                raise RecoveryError(f"Planning {response.status}: {response.message}")
            plan = json.loads(response.plan_json)
            plan.update(plan_id=run_id,speed_scales=session["speed_scales"])
            after = self.ros_now()
            self.publish_plan(plan,session)
            expected = [s for s in plan["initial_facts"] if parse_fact(s).predicate in ("at","installed","held")]
            world,q,fingers = self.snapshot(goal,arms,plan["task_data"],after,time.monotonic()+10.,expected)
            if not world.structural_stable:
                raise RecoveryError("Initial assembly is structurally unstable")
            session["signatures"][path_signature(q,world,fingers,session["speed_scales"])] = plan["path_version"]
            recovery = None
            deadline = time.monotonic()+150.
            while True:
                self.feedback(goal,"COMPILING",f"Compiling measured revision {session['revision']}")
                request = self.compile_request(goal,plan,q,world,session)
                response = self.service(self.compiler,request,deadline,goal)
                if not response.success:
                    raise RecoveryError(f"Compile {response.failure_step_id}: {response.failure_reason}")
                graph = response.graph
                self.publish_plan(plan,session,graph)
                if recovery:
                    recovery["compile_ms"] = response.compile_time_ms
                    recovery["new_nodes"] = [n.node_id for n in graph.nodes]
                    recovery["splice_edges"] = [[e.from_node_id,e.to_node_id] for e in graph.edges
                                                 if e.from_node_id in session["frozen"]]
                    if graph.nodes:
                        output = root/"m5_recovery_trajectories"/f"{task.stem}_R{recovery['fault_kind']}_r{graph.revision}_{run_id}.json"
                        exported = export_graph(graph,mode,goal.request.first_bringup,q)
                        write_json(output,exported)
                        recovery["trajectory_path"] = str(output)
                    if time.monotonic() >= deadline:
                        raise RecoveryError("Recovery budget expired before resuming")
                self.feedback(goal,"EXECUTING",f"Executing measured revision {session['revision']}")
                fault = self.run_graph(goal,graph,session,recovery) if graph.nodes else None
                if fault is None:
                    barrier = self.ros_now()
                    conditions = plan["goal_conditions"]
                    def final_observation():
                        with self.lock:
                            observed = self.world
                        if (observed and observed.structural_stable and stamp(observed) > barrier
                                and 0 <= self.ros_now()-stamp(observed) < 1.):
                            facts = set(observed.facts)
                            return observed if all((c["fact"] in facts) != c["negated"] for c in conditions) else None
                    final = self.wait(final_observation,time.monotonic()+4.,goal,"observed goal facts")
                    session["final_facts"] = list(final.facts)
                    session["final_observed_stamp_s"] = stamp(final)
                    session["completion_barrier_s"] = barrier
                    session["verified_goal_conditions"] = conditions
                    break
                if not goal.request.enable_recovery or session["revision"] >= self.get_parameter("max_replans").value:
                    raise RecoveryError("Fault detected with recovery disabled or retry budget exhausted")
                self.feedback(goal,"RECOVERING",f"Confirmed safe stop after R{fault.kind}")
                budget = self.get_parameter("recovery_budget_s").value
                # Include event detection, controller cancel and the whole replan through resume.
                detected = time.monotonic()-max(0.,self.ros_now()-stamp(fault))
                deadline = detected+budget
                recovery = dict(fault_kind=fault.kind,arm_id=fault.arm_id,block_id=fault.block_id,
                                active_node_id=fault.active_node_id,detail=json.loads(fault.detail_json or "{}"),
                                detected_monotonic=detected,stopped_s=time.monotonic()-detected,budget_s=budget)
                session["recoveries"].append(recovery)
                world,q,fingers = self.snapshot(goal,arms,plan["task_data"],self.ros_now(),deadline)
                plan = self.replan(goal,plan,graph,fault,session,deadline,recovery,(world,q,fingers))
                session["revision"] += 1
                self.publish_plan(plan,session)
            goal.succeed()
            success = True
            session["final_state"] = "SUCCEEDED"
        except TaskCanceled as exc:
            session["failure_reason"] = str(exc)
            session["final_state"] = "PAUSED"
            goal.canceled()
        except Exception as exc:
            session["failure_reason"] = str(exc)
            session["final_state"] = "ABORTED"
            self.get_logger().error(str(exc))
            goal.abort()
        finally:
            session.update(success=success,replan_count=session["revision"],total_wall_s=time.monotonic()-started)
            write_json(report_path,session)
            with self.lock:
                self.rate_audit = None
                self.busy = False
        return RunAssemblyTask.Result(success=success,replan_count=session["revision"],
                                      total_wall_s=session["total_wall_s"],report_path=str(report_path))


def main():
    rclpy.init()
    node = Orchestrator()
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt,ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
