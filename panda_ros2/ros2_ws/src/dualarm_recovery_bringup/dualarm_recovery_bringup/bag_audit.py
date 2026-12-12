"""Record a Humble mock recovery, replay on isolated DDS, and audit observed evidence."""
import argparse
from bisect import bisect_left
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import panda_geometry as pg
import tomli
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.convert import message_to_ordereddict
from rosidl_runtime_py.utilities import get_message

from dualarm_motion_tpg.audit import export_graph, fixture_assets, write_json
from dualarm_motion_tpg.context import graph_digest
from dualarm_motion_tpg.fci_validator import validate_trajectory
from dualarm_motion_tpg.safety_guard import SafetyGuard
from dualarm_motion_tpg.hand import translate_hand
from skillnet.core.library import load_library
from skillnet.domains.blocks import DERIVED_BASIS, problem_from_data
from .bag_capture import RAW_STATE, read_bag, record, replay


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_transport(types, records, received):
    counts = {}
    for topic, expected in records.items():
        samples = received.get(topic,[])
        require(len(samples)==len(expected),f"{topic} replayed {len(samples)} of {len(expected)}")
        msg_type = get_message(types[topic])
        digest = hashlib.sha256()
        raw_matches = 0
        for index, ((_,stored),observed) in enumerate(zip(expected,samples)):
            if stored == observed:
                raw_matches += 1
            else:
                # Some DDS implementations regenerate padding when republishing.
                # Compare every declared ROS field in its original message order.
                def canonical(raw):
                    values = message_to_ordereddict(deserialize_message(raw,msg_type))
                    return json.dumps(values,separators=(",",":"),ensure_ascii=False)
                require(canonical(stored)==canonical(observed),f"{topic} content mismatch #{index}")
            digest.update(len(stored).to_bytes(8,"big"))
            digest.update(stored)
        counts[topic] = dict(recorded=len(expected),replayed=len(samples),raw_identical=raw_matches,
                             recorded_stream_sha256=digest.hexdigest())
    return counts


def fci_validator():
    return validate_trajectory


def state_from(context):
    state = pg.State()
    for arm,q in context["joint_positions"].items():
        setattr(state,arm,q)
        setattr(state,arm+"_finger",context["finger_positions"][arm])
    return state


def audit_graph(graph, context, guard, validate, fixture_force):
    nodes = {n.node_id:n for n in graph.nodes}
    contexts = context["nodes"]
    require(set(contexts)==set(nodes),"Compiled context does not cover recorded graph")
    first = contexts[graph.nodes[0].node_id]
    exported = export_graph(graph,context["arm_mode"],context["first_bringup"],first["joint_positions"])
    recorded_grasps = []
    for node in graph.nodes:
        measured = contexts[node.node_id]
        guard.prepare([node],contexts,state_from(measured))
        if node.gripper_target_width >= 0.:
            command = translate_hand(guard.geometry,node,measured,measured["end_finger_position"],True,1.)
            if command["action_type_ros"] == "franka_msgs/action/Grasp":
                require(command["goal"]["force"]==fixture_force,"Recorded grasp differs from workcell force")
                recorded_grasps.append(dict(node_id=node.node_id,force_n=node.gripper_force,
                                            width_m=command["goal"]["width"]))
    require(recorded_grasps,"No force-checked grasp in recorded assembly graph")
    for pair in context.get("parallel_nodes",[]):
        batch = [nodes[k] for k in pair["node_ids"]]
        guard.prepare(batch,contexts,state_from(contexts[batch[0].node_id]))
    worst = dict(velocity=0.,acceleration=0.,jerk=0.)
    samples = 0
    for trajectory in exported["trajectories"]:
        result = validate(trajectory)
        require(result["passed"],f"Independent FCI failure {result['trajectory_id']}: {result['violations']}")
        samples += result["sample_count"]
        for label,key in (("velocity","vel"),("acceleration","acc"),("jerk","jerk")):
            worst[label] = max(worst[label],result["metrics"]["max_"+key+"_ratio_of_profile"])
    return dict(plan_id=graph.plan_id,revision=graph.revision,nodes=len(nodes),samples=samples,
                profile="first_bringup",max_ratio_of_profile=worst,guarded_nodes=len(nodes),
                frozen=list(graph.completed_node_ids),grasps=recorded_grasps,
                parallel_pairs=len(context.get("parallel_nodes",[])))


def audit_evidence(types, records, samples):
    def messages(topic):
        require(topic in samples and samples[topic],f"Missing required evidence topic {topic}")
        typename = get_message(types[topic])
        return [(t[0],deserialize_message(raw,typename)) for t,raw in zip(records[topic],samples[topic])]
    def text_topic(topic):
        return [(t,json.loads(m.data)) for t,m in messages(topic)]

    graphs = [g for _,g in messages("/tpg/compiled_graph")]
    require([g.revision for g in graphs]==[0,1],"Expected original and recovered compiled graphs")
    require(len({g.plan_id for g in graphs})==1,"Revision plan IDs do not match")
    plan_id = graphs[0].plan_id
    contexts = {c["sha256"]:c for _,c in text_topic("/tpg/compiled_context")}
    assembly = [m for _,m in text_topic("/assembly/context") if m["plan_id"]==plan_id]
    require(assembly and all(s["first_bringup"] is True for s in assembly),"Missing first_bringup context")
    guard = SafetyGuard("single",True)
    validate = fci_validator()
    with (fixture_assets()/"panda_workcell"/"panda_blocks_catalog.toml").open("rb") as catalog:
        fixture_force = tomli.load(catalog)["panda_hand"]["grasp_force_n"]
    graph_reports = []
    for graph in graphs:
        sha = graph_digest(graph)
        context = contexts.get(sha,{})
        require(context.get("arm_mode")=="single" and context.get("first_bringup") is True,
                "Graph hash, arm mode or speed profile mismatch")
        graph_reports.append(dict(sha256=sha,**audit_graph(graph,context,guard,validate,fixture_force)))
    raw = [value.value for _,message in messages(RAW_STATE) for status in message.status
           for value in status.values if value.key=="grasp_contact"]
    require("false" in raw,"Missing raw negative grip measurement")
    faults = [m for _,m in messages("/fault_events")]
    picks = {n.node_id:n for n in graphs[0].nodes if n.action_type=="pick"}
    slip = next((m for m in faults if m.kind==1 and json.loads(m.detail_json)["plan_id"]==plan_id
                 and m.active_node_id in picks and m.block_id==picks[m.active_node_id].block_id),None)
    require(slip is not None,"Raw R1 not associated with original pick")
    observations = messages("/mock/scene_observations")
    original = contexts[graph_digest(graphs[0])]["nodes"][slip.active_node_id]
    stock = np.asarray(next(o["world_pose"] for o in original["objects"] if o["id"]==slip.block_id))[:3,3]
    offsets = []
    for _,observation in observations:
        for obj in observation.objects:
            if obj.object_id==slip.block_id and not obj.attached and obj.pose.header.frame_id=="world":
                p = obj.pose.pose.position
                offsets.append(float(np.linalg.norm(np.array([p.x,p.y,p.z])-stock)))
    require(offsets and max(offsets)>.02,"Workpiece observation did not move off the nominal pickup site")
    require(len(messages("/scene/object_poses"))>1,"Missing workpiece pose stream")
    worlds = messages("/world_fact_state")
    require(any(m.dynamic_locations and any("dyn_" in f for f in m.facts) for _,m in worlds),
            "No dynamic drop site observed")
    states = [(t,m) for t,m in messages("/tpg/status") if m.plan_id==plan_id]
    paused = [(t,m) for t,m in states if m.revision==0 and m.state=="PAUSED"]
    final = [(t,m) for t,m in states if m.revision==1 and m.state=="SUCCEEDED"]
    require(paused and final and any(s.state=="SAFE_STOPPING" for _,s in states),"Missing safe-stop timeline")
    require(paused[-1][0]<final[-1][0] and set(paused[-1][1].completed_nodes)==set(graphs[1].completed_node_ids),
            "Frozen prefix differs from confirmed paused graph")
    require(set(final[-1][1].completed_nodes)=={n.node_id for n in graphs[1].nodes}|set(graphs[1].completed_node_ids),
            "Final status missing completed nodes")
    actual_worlds = [m for t,m in worlds if t>final[-1][0] and m.structural_stable]
    require(actual_worlds,"No settled workcell observation after success")
    data = assembly[-1]
    problem = problem_from_data(data["task_data"],load_library(data["skills_toml_path"],derived_basis=DERIVED_BASIS))
    facts = set(actual_worlds[-1].facts)
    require(all((str(c.fact) in facts)!=c.negated for c in problem.goal),"Observed goal conditions failed")
    require("arm_at(A, home_A)" in facts,"Final measured Panda has not returned home")

    feedback = messages("/joint_states")
    times = [ns for ns,_ in feedback]
    names = [f"left_panda_joint{i}" for i in range(1,8)]+["left_panda_finger_joint1","left_panda_finger_joint2"]
    positions = np.array([[dict(zip(m.name,m.position))[name] for name in names] for _,m in feedback])
    require(np.isfinite(positions).all() and np.max(np.ptp(positions[:,:7],axis=0))>.15,
            "Missing measured arm motion")
    require(positions[:,7:].min()<.023 and positions[:,7:].max()>.036,"Missing measured grasp and release")
    events = [(ns,e) for ns,e in text_topic("/tpg/events") if e["plan_id"]==plan_id]
    errors = []
    for graph in graphs:
        nodes = {n.node_id:n for n in graph.nodes}
        completed,active = set(graph.completed_node_ids),set()
        parents = {name:set() for name in nodes}
        for edge in graph.edges:
            parents[edge.to_node_id].add(edge.from_node_id)
        for ns,event in events:
            if event["revision"]!=graph.revision:
                continue
            name = event["node_id"]
            require(name in nodes,"Event for unknown node")
            if event["event"]=="start":
                require(parents[name]<=completed and name not in completed|active,"TPG start before dependencies")
                active.add(name)
            elif event["event"]=="finish":
                require(name in active,"Node finished without starting")
                active.remove(name)
                completed.add(name)
                near = bisect_left(times,ns)
                index = min({max(0,near-1),min(len(times)-1,near)},key=lambda i:abs(times[i]-ns))
                require(abs(times[index]-ns)<150_000_000,"Missing contemporaneous endpoint feedback")
                error = float(np.max(abs(positions[index,:7]-nodes[name].trajectory.points[-1].positions)))
                require(error<=.02,f"Measured endpoint disagrees with node {name} by {error} rad")
                errors.append(error)
        expected = final[-1][1] if graph.revision==1 else paused[-1][1]
        require(completed==set(expected.completed_nodes),"Execution events disagree with completed set")
    tf_static = {t.child_frame_id for _,m in messages("/tf_static") for t in m.transforms}
    tf_dynamic = {t.child_frame_id for _,m in messages("/tf") for t in m.transforms}
    require("left_panda_hand_tcp" in tf_static and "left_panda_link7" in tf_dynamic,"Missing Panda TF chain")
    require(any("left_panda_joint7" in m.data for _,m in messages("/robot_description")),"Missing Panda URDF")
    require(bool(messages("/left_arm_controller/controller_state")),"Missing joint controller measurements")
    return dict(plan_id=plan_id,graphs=graph_reports,fault_kinds=sorted({m.kind for m in faults}),
                frozen_nodes=list(paused[-1][1].completed_nodes),final_facts=sorted(facts),
                final_state=final[-1][1].state,completed_nodes=len(final[-1][1].completed_nodes),
                joint_feedback_count=len(feedback),measured_finger_range_m=[
                    float(positions[:,7:].min()),float(positions[:,7:].max())],
                verified_endpoints=len(errors),max_endpoint_error_rad=max(errors),
                observed_drop_displacement_m=max(offsets),failed_pick=slip.active_node_id,
                static_frames=sorted(tf_static),dynamic_frames=sorted(tf_dynamic))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("/workspace/out/m6_rosbag_audit.json"))
    parser.add_argument("--bag",type=Path,help="Replay an existing SQLite3 recording of this Panda recovery test")
    parser.add_argument("--record-domain",type=int,default=76)
    parser.add_argument("--replay-domain",type=int,default=77)
    args = parser.parse_args()
    if args.record_domain==args.replay_domain:
        parser.error("Recording and playback require separate domains")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="m6_bag_",dir=args.output.parent))
    started = time.monotonic()
    report = dict(passed=False,message_count=0,record_domain_id=None if args.bag else args.record_domain,
                  replay_domain_id=args.replay_domain,logs=str(run_dir.resolve()))
    try:
        bag = args.bag.resolve(strict=True) if args.bag else record(run_dir,args.record_domain)
        report.update(bag=str(bag),storage="sqlite3",source="existing_bag" if args.bag else "mock_assembly")
        types,records = read_bag(bag)
        report["message_count"] = sum(map(len,records.values()))
        received = replay(bag,types,records,run_dir,args.replay_domain)
        report["replayed_message_count"] = sum(map(len,received.values()))
        report["topics"] = verify_transport(types,records,received)
        report["evidence"] = audit_evidence(types,records,received)
        report["passed"] = True
    except Exception as exc:
        report["failure_reason"] = str(exc)
        raise
    finally:
        report["wall_s"] = time.monotonic()-started
        write_json(args.output,report)
    print(f"Replayed and audited {report['message_count']} messages: {args.output}")


if __name__=="__main__":
    main()
