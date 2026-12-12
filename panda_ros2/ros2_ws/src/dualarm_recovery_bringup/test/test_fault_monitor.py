"""Fault classification from sensor observations, including inactive and cleared conditions."""
from types import SimpleNamespace

from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import WrenchStamped
import pytest
from sensor_msgs.msg import JointState

from dualarm_interfaces.msg import TpgExecutionStatus
from dualarm_recovery_bringup.fault_monitor import (
    Detector, FaultMonitor, R1, R2, R3, R4, R5, R6, R7, diagnostic_values, franka_values)


def robot(**values):
    return diagnostic_values(DiagnosticArray(status=[DiagnosticStatus(values=[
        KeyValue(key=k,value=str(v)) for k,v in values.items()])]))


def status(detector, nodes, ns=20, frozen=(), revision=0, stage="RUNNING"):
    s = TpgExecutionStatus(plan_id="assembly",revision=revision,active_nodes=nodes,
                           completed_nodes=list(frozen),state=stage)
    s.header.stamp = Time(sec=2,nanosec=ns)
    detector.status(s)


def stage(detector, action, arm="left", revision=0, scales=None):
    name = f"r{revision}/{action}"
    data = {"node_id":name,"action_type":action,"arm_id":arm,"block_id":"red","slot_id":"board",
            "plan_id":"assembly","revision":revision,"skill_step_id":"step_4","gripper_target_width":.045}
    detector.context(dict(plan_id="assembly",revision=revision,nodes=[data],graph_sha256="abc",
                          speed_scales=scales or {arm:1.},
                          task_data={"location":[dict(id="board",pos=[.10,.1,0.])]}))
    detector.compiled = {"sha256":"abc","nodes":{name:{"objects":[{"id":"red","attached_arm":"",
                                                                    "size":[.06,.045,.04]}]}}}
    detector.event(data | {"event":"start"})
    status(detector,[name],revision=revision)
    return name


def observe(detector, arm="left", ns=100, **values):
    stamp = 2*10**9 + ns
    return detector.observe(arm,stamp,stamp+20,robot(**values))


@pytest.mark.parametrize("action,field,kind", [
    ("pick",dict(grip_width_m=.005,grasp_contact="false"),R1),
    ("move",dict(robot_mode="reflex"),R2),
    ("place",dict(object_released="true",object_id="red",object_xyz_m="[0.13,0.1,0.42]"),R3),
    ("handover",dict(grip_width_m=.001,grasp_contact="false"),R5),
    ("move",dict(O_F_ext_hat_K="[26,0,0,0,0,0]"),R6),
    ("move",dict(speed_scaling=.45),R7),
])
def test_fault_classes_on_active_node(action,field,kind):
    detector = Detector()
    name = stage(detector,action)
    faults,transitions = observe(detector,**field)
    assert len(faults)==1
    event=faults[0]
    assert (event["active_node_id"],event["kind"],event["arm_id"]) == (name,kind,"left")
    assert event["plan_id"] == "assembly" and event["revision"] == 0
    assert event["block_id"] == "red" and event["slot_id"] == "board"
    assert event["evidence"] == robot(**field)
    assert bool(transitions) == (kind in (R2,R6))
    assert observe(detector,ns=110,**field)[0] == []


def test_stationary_support_becomes_loaded_then_loses_load_on_other_arms_insertion():
    detector = Detector()
    support = stage(detector,"support_on")
    assert not observe(detector,support_load_n=0.)[0]
    data = detector.events[-1]
    detector.event(data | {"event":"finish"})
    place = stage(detector,"place","right")
    status(detector,[place],ns=45,frozen=[support])
    assert not observe(detector,ns=120,support_load_n=.7)[0]
    faults,_ = observe(detector,ns=140,support_load_n=.02)
    assert len(faults)==1 and faults[0]["kind"] == R4
    assert faults[0]["arm_id"] == "left" and faults[0]["active_node_id"] == place


def test_releases_during_commanded_support_off_cannot_raise_fault():
    detector = Detector()
    stage(detector,"support_on")
    detector.event(detector.events[-1] | {"event":"finish"})
    observe(detector,support_load_n=.7)
    stage(detector,"support_off")
    assert not observe(detector,ns=101,support_load_n=0.)[0]


def test_stale_out_of_order_inactive_or_frozen_is_ignored_but_force_clear_still_observed():
    detector = Detector()
    name = stage(detector,"move")
    force = {"O_F_ext_hat_K":[25.,0.,0.,0.,0.,0.]}
    assert detector.observe("left",1,2_000_000_130,force) == ([],[])
    assert detector.observe("left",2_000_000_010,2_000_000_120,force) == ([],[])
    assert not observe(detector,"right",ns=70,robot_mode="reflex")[0]
    f,edge = observe(detector,ns=150,**force)
    assert f[0]["kind"] == R6 and edge[0]["active"] is True
    status(detector,[],ns=200,frozen=[name],stage="PAUSED")
    assert not observe(detector,ns=140,O_F_ext_hat_K=[0.]*6)[1]
    assert not observe(detector,ns=240,O_F_ext_hat_K=[18.,0,0,0,0,0])[1]
    f,edge = observe(detector,ns=250,O_F_ext_hat_K=[0.]*6)
    assert not f and edge[0]["active"] is False and edge[0]["active_node_id"] == name
    status(detector,[name],ns=270)
    assert not observe(detector,ns=300,**force)[0]


def test_wrench_only_observation_cannot_clear_unmeasured_joint_torque():
    detector = Detector()
    stage(detector,"move")
    faults,_ = observe(detector,tau_ext_hat_filtered=[9.,0.,0.,0.,0.,0.,0.])
    assert faults[0]["kind"] == R6
    assert not observe(detector,ns=130,O_F_ext_hat_K=[0.]*6)[1]
    _,clear = observe(detector,ns=140,tau_ext_hat_filtered=[0.]*7)
    assert clear[0]["active"] is False


def test_compensated_speed_and_donor_opening_are_not_faults():
    detector = Detector()
    stage(detector,"move",revision=1,scales={"left":.45})
    assert not observe(detector,speed_scaling=.45)[0]
    assert observe(detector,ns=120,speed_scaling=.25)[0][0]["kind"] == R7
    assert observe(detector,ns=140,speed_scaling=.20)[0][0]["speed_scale"] == .20
    name = stage(detector,"handover",revision=2)
    detector.metadata[name]["gripper_target_width"] = .072
    assert not observe(detector,ns=160,grasp_contact="false",grip_width_m=.034)[0]


def test_release_observation_must_be_current_and_identify_placed_object():
    detector = Detector()
    stage(detector,"place")
    assert not observe(detector,object_released="false",object_id="red",object_xyz_m=[.4,.1,.42])[0]
    assert not observe(detector,ns=120,object_released="true",object_id="other",object_xyz_m=[.4,.1,.42])[0]
    assert not observe(detector,ns=140,object_released="true",object_id="red",object_xyz_m=[.1,.1,.42])[0]


def test_franka_ros2_humble_message_adapter():
    wrench = WrenchStamped()
    wrench.wrench.force.x = 22.
    state = SimpleNamespace(robot_mode=4,o_f_ext_hat_k=wrench,tau_ext_hat_filtered=JointState(effort=[0.]*7))
    assert franka_values(state)["robot_mode"] == "reflex"
    assert franka_values(state)["O_F_ext_hat_K"][0] == 22.


@pytest.mark.parametrize("effort", [[], [0.,0.], [5.,5.]])
def test_franka_hand_aperture_only_and_independent_contact_loss(effort):
    fingers = JointState(name=["fer_finger_joint2","fer_finger_joint1"],position=[.004,.004],
                         effort=effort)
    measured = FaultMonitor.gripper_values(fingers)
    assert measured == {"grip_width_m":.008}
    detector = Detector()
    stage(detector,"pick")
    stamp = 2_000_000_100
    assert detector.observe("left",stamp,stamp,measured,"gripper") == ([],[])
    faults,_ = detector.observe("left",stamp,stamp,
                                robot(grip_width_m=.008,grasp_contact="false"),"workcell")
    assert [f["kind"] for f in faults] == [R1]


@pytest.mark.parametrize("values", [dict(speed_scaling="nan"),dict(grasp_contact="not-sensed"),
                                    dict(O_F_ext_hat_K="[1,2]"),dict(tau_ext_hat_filtered="[0,0,0,0,0,0,NaN]")])
def test_invalid_raw_measurement_is_rejected(values):
    with pytest.raises(ValueError):
        robot(**values)
