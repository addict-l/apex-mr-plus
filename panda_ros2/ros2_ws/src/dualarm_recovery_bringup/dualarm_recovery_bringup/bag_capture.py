"""Isolated Humble rosbag2 capture and DDS playback of a Panda mock assembly."""
from collections import defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState, GetState
from dualarm_interfaces.action import RunAssemblyTask
from dualarm_interfaces.msg import ObjectPoseState, TpgExecutionStatus, WorldFactState
from dualarm_motion_tpg.audit import fixture_assets
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosidl_runtime_py.utilities import get_message
import rclpy
import rosbag2_py
from std_msgs.msg import String
import yaml


RAW_STATE = "/left_panda/franka_robot_state_broadcaster/robot_state"
TOPICS = ("/joint_states", "/tf", "/tf_static", "/robot_description", "/assembly/context",
          "/tpg/compiled_context", "/tpg/compiled_graph", "/tpg/status", "/tpg/events",
          "/scene/object_poses", "/world_fact_state", "/fault_events", "/mock/scene_observations",
          RAW_STATE, "/left_arm_controller/controller_state",
          "/left_arm_controller/follow_joint_trajectory/_action/status",
          "/left_arm_controller/follow_joint_trajectory/_action/feedback",
          "/left_gripper/gripper_cmd/_action/status", "/left_gripper/gripper_cmd/_action/feedback",
          "/run_assembly_task/_action/feedback", "/run_assembly_task/_action/status",
          "/execute_tpg/_action/feedback", "/execute_tpg/_action/status")


@contextmanager
def isolated_node(domain, name):
    if not 0 <= domain <= 232:
        raise ValueError("Invalid DDS domain")
    with_domain = {"ROS_DOMAIN_ID":str(domain), "ROS_LOCALHOST_ONLY":"1"}
    prior = {k:os.environ.get(k) for k in with_domain}
    os.environ.update(with_domain)
    context = rclpy.context.Context()
    rclpy.init(context=context)
    node = rclpy.create_node(name,context=context)
    executor = rclpy.executors.SingleThreadedExecutor(context=context)
    executor.add_node(node)
    try:
        end = time.monotonic()+1.2
        while time.monotonic() < end:
            executor.spin_once(timeout_sec=.05)
        others = [n for n in node.get_node_names() if n != name]
        if others:
            raise RuntimeError(f"DDS domain {domain} is occupied by {others}")
        yield node,executor
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown(context=context)
        for k,value in prior.items():
            if value is None:
                os.environ.pop(k,None)
            else:
                os.environ[k] = value


@contextmanager
def process(argv, log):
    with log.open("wb") as stream:
        proc = subprocess.Popen(argv,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                start_new_session=True)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                # Signal the ros2 front end first, letting its recorder flush SQLite
                # or its launch service shut down and reap the controllers in order.
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM)
                    proc.wait(timeout=8)


def until(executor, predicate, seconds, label, running=()):
    deadline = time.monotonic()+seconds
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        for child in running:
            if child.poll() is not None:
                raise RuntimeError(f"Child exited {child.returncode} waiting for {label}")
        executor.spin_once(timeout_sec=.02)
    raise TimeoutError(label)


def wait_for_mock_activation(ex, statuses, current, change, children):
    """Require the executor's active IDLE publication; inspect lifecycle on a stalled launch."""
    idle = lambda: bool(statuses and statuses[-1].state=="IDLE")
    deadline = time.monotonic()+30.
    grace = time.monotonic()+3.
    # A lifecycle RPC reply and its IDLE publication use separate DDS streams.
    # Never block the publication on the delivery of an optional RPC response.
    def response(client, request):
        future = client.call_async(request)
        try:
            until(ex,lambda: idle() or future.done(),min(3.,deadline-time.monotonic()),
                  "mock lifecycle response",children)
        except TimeoutError:
            pass
        if not future.done():
            client.remove_pending_request(future)
            return None
        return future.result()

    while not idle():
        if time.monotonic() >= deadline:
            raise TimeoutError("active mock executor IDLE feedback")
        if time.monotonic() < grace:
            ex.spin_once(timeout_sec=.05)
            continue
        observed = response(current,GetState.Request())
        if idle() or observed is None:
            continue
        state = observed.current_state.label
        if state in ("unconfigured","inactive"):
            target = Transition.TRANSITION_CONFIGURE if state=="unconfigured" else Transition.TRANSITION_ACTIVATE
            response(change,ChangeState.Request(transition=Transition(id=target)))
        # If a change acknowledgement is lost, observe again before requesting a transition.
        grace = time.monotonic()+.5


def record(run_dir, domain):
    bag = run_dir/"assembly"
    sensor_qos = qos_profile_sensor_data
    latched = QoSProfile(depth=10,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    with isolated_node(domain,"panda_audit_record_client") as (node,ex):
        statuses, events = [], []
        node.create_subscription(TpgExecutionStatus,"/tpg/status",statuses.append,latched)
        node.create_subscription(String,"/tpg/events",lambda m: events.append(json.loads(m.data)),latched)
        action = ActionClient(node,RunAssemblyTask,"/run_assembly_task")
        current = node.create_client(GetState,"/tpg_executor/get_state")
        change = node.create_client(ChangeState,"/tpg_executor/change_state")
        source = node.create_publisher(DiagnosticArray,RAW_STATE,sensor_qos)
        scene = node.create_publisher(WorldFactState,"/mock/scene_observations",10)
        stack = ["ros2","launch","dualarm_recovery_bringup","assembly.launch.py",
                 "arm_mode:=single","hardware_mode:=mock","first_bringup:=true"]
        recorder = ["ros2","bag","record","--storage","sqlite3","--include-hidden-topics",
                    "--max-cache-size","104857600","-p","50","-o",str(bag),*TOPICS]
        with process(stack,run_dir/"mock_launch.log") as launch:
            with process(recorder,run_dir/"record.log") as writer:
                until(ex,lambda: current.service_is_ready() and change.service_is_ready() and action.server_is_ready(),
                      55,"mock executor lifecycle and assembly action",(launch,writer))
                # The mock launch activates only after its controller spawner
                # succeeds. If a DDS lifecycle response is lost, query actual
                # lifecycle state before completing a remaining mock transition.
                wait_for_mock_activation(ex,statuses,current,change,(launch,writer))
                required = ("/tf_static","/joint_states","/tpg/status","/assembly/context",
                            "/tpg/events","/tpg/compiled_context","/tpg/compiled_graph",
                            "/fault_events",RAW_STATE,"/scene/object_poses","/mock/scene_observations")
                def subscribed():
                    return all(any("recorder" in s.node_name for s in node.get_subscriptions_info_by_topic(t))
                               for t in required)
                until(ex,subscribed,15,"rosbag2 subscriptions",(launch,writer))
                path = fixture_assets()/"panda_workcell"/"single_pick_place.toml"
                accepted = action.send_goal_async(RunAssemblyTask.Goal(task_toml_path=str(path),
                    arm_mode="single",first_bringup=True,enable_recovery=True))
                until(ex,accepted.done,12,"RunAssemblyTask acceptance",(launch,writer))
                handle = accepted.result()
                if not handle.accepted:
                    raise RuntimeError("Mock assembly rejected")
                result = handle.get_result_async()
                def picking():
                    if result.done():
                        raise RuntimeError(f"Assembly ended before pick: {result.result().result}")
                    return next((e for e in events if e["revision"]==0 and e["event"]=="start"
                                 and e["action_type"]=="pick"),None)
                pick = until(ex,picking,65,"real pick start",(launch,writer))
                stamp = node.get_clock().now().to_msg()
                obj = ObjectPoseState(object_id=pick["block_id"],size_xyz=[.060,.045,.040])
                obj.pose.header.frame_id,obj.pose.header.stamp = "world",stamp
                obj.pose.pose.position.x,obj.pose.pose.position.y,obj.pose.pose.position.z = -.44,-.05,.42
                obj.pose.pose.orientation.w = 1.
                observed = WorldFactState(objects=[obj])
                observed.header.frame_id,observed.header.stamp = "world",stamp
                scene.publish(observed)
                raw = DiagnosticArray()
                raw.header.stamp = stamp
                raw.status = [DiagnosticStatus(name="panda_state",hardware_id="left_panda",values=[
                    KeyValue(key="grip_width_m",value=".005"),KeyValue(key="grasp_contact",value="false")])]
                source.publish(raw)
                until(ex,result.done,145,"R1 recovery and measured assembly goal",(launch,writer))
                reply = result.result().result
                if not reply.success or reply.replan_count != 1:
                    raise RuntimeError(f"Assembly recovery failed; inspect {reply.report_path}")
                until(ex,lambda: statuses and statuses[-1].state=="SUCCEEDED",3,"final TPG feedback")
                end = time.monotonic()+.5
                while time.monotonic()<end:
                    ex.spin_once(timeout_sec=.02)
    if not (bag/"metadata.yaml").exists():
        raise RuntimeError("rosbag2 did not finalize metadata")
    return bag


def read_bag(bag):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag),storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr","cdr"))
    types = {t.name:t.type for t in reader.get_all_topics_and_types()}
    records = defaultdict(list)
    while reader.has_next():
        topic,raw,ns = reader.read_next()
        records[topic].append((ns,bytes(raw)))
    return types,{topic:records[topic] for topic in types}


def replay(bag, types, records, run_dir, domain):
    if set(types)-set(TOPICS):
        raise RuntimeError("Bag contains unexpected topics for this offline assay")
    # Reliable playback is independent of the best-effort publisher's live QoS.
    # Exactly compare the recorded stream; the recorder already fixed that input.
    qos_file = run_dir/"playback_qos.yaml"
    qos_file.write_text(yaml.safe_dump({topic:{"history":"keep_last","depth":512,
        "reliability":"reliable","durability":"volatile"} for topic in types}))
    received = defaultdict(list)
    count = sum(map(len,records.values()))
    nonempty = [v for v in records.values() if v]
    if not nonempty:
        raise ValueError("Empty recording")
    duration = (max(v[-1][0] for v in nonempty)-min(v[0][0] for v in nonempty))/1e9
    with isolated_node(domain,"panda_audit_playback_observer") as (node,ex):
        qos = QoSProfile(depth=512)
        for topic,typename in types.items():
            node.create_subscription(get_message(typename),topic,
                lambda msg,t=topic:received[t].append(bytes(msg)),qos,raw=True)
        argv = ["ros2","bag","play",str(bag),"--storage","sqlite3","--disable-keyboard-controls",
                "--delay","2","--rate","1.5","--read-ahead-queue-size","3000",
                "--qos-profile-overrides-path",str(qos_file),"--wait-for-all-acked","5000"]
        with process(argv,run_dir/"playback.log") as player:
            until(ex,lambda: sum(map(len,received.values()))>=count or player.poll() is not None,
                  duration+40,"complete ROS playback")
            deadline = time.monotonic()+4.
            while sum(map(len,received.values()))<count and time.monotonic()<deadline:
                ex.spin_once(timeout_sec=.02)
            until(ex,lambda: player.poll() is not None,12,"player final acknowledgement")
            if player.returncode != 0:
                raise RuntimeError(f"rosbag2 player exited {player.returncode}")
        others = [n for n in node.get_node_names() if "controller" in n or "executor" in n or "gripper" in n]
        if others:
            raise RuntimeError(f"Unexpected hardware/control nodes in playback domain: {others}")
    return received
