from argparse import Namespace
import xml.etree.ElementTree as ET

from builtin_interfaces.msg import Time
from launch import LaunchContext
from launch.frontend.parse_substitution import parse_substitution
from launch.utilities import perform_substitutions
import pytest
from sensor_msgs.msg import JointState
import yaml

from dualarm_recovery_bringup.deployment import arm_addresses, generate
from dualarm_recovery_bringup.real_feedback import FeedbackFusion


def packet(names, positions, stamp):
    msg = JointState(name=list(reversed(names)), position=list(reversed(positions)))
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 10**9)
    return msg


def test_m6_real_feedback_uses_physical_width_and_the_oldest_measured_stamp():
    fusion = FeedbackFusion("single")
    arm, hand = ("left", "arm"), ("left", "gripper")
    angles = [0.,-.7,.02,-2.3,.1,1.5,.78]
    start = 10**9
    a = packet(fusion.parts[arm], angles, start)
    b = packet(fusion.parts[hand], [.0225,.0225], start+20_000_000)
    assert fusion.ingest(arm,a,start) is None
    msg = fusion.ingest(hand,b,start+20_000_000)
    assert msg.header.stamp == Time(sec=1)
    assert msg.name == fusion.names[arm] + fusion.names[hand]
    assert list(msg.position[:7]) == angles
    assert list(msg.position[7:]) == [fusion.geometry.finger_opening(.045)/2]*2
    assert not msg.effort and not msg.velocity
    assert fusion.ingest(hand,b,start+20_000_000) is None
    far = start+200_000_000
    assert fusion.ingest(arm,packet(fusion.parts[arm],angles,far),far) is None
    with pytest.raises(ValueError,match="Stale"):
        fusion.ingest(hand,a,far+400_000_000)
    with pytest.raises(ValueError,match="Incomplete"):
        fusion.ingest(hand,packet(["fer_finger_joint1"],[.04],far),far)
    with pytest.raises(ValueError,match="Inconsistent"):
        fusion.ingest(hand,packet(fusion.parts[hand],[.025,.018],far),far)


def test_m6_hand_positions_expire_on_no_read_and_do_not_report_vendor_placeholders():
    fusion = FeedbackFusion("single")
    arm, hand = ("left","arm"), ("left","gripper")
    t = 1_000_000_000
    angles = [0.]*7
    def sample(key,positions,stamp):
        msg = packet(fusion.parts[key],positions,stamp)
        msg.velocity = [0.]*len(positions)
        msg.effort = [0.]*len(positions)
        return fusion.ingest(key,msg,stamp)
    assert sample(arm,angles,t) is None
    first = sample(hand,[.03,.03],t)
    assert not first.velocity and not first.effort
    t += 50_000_000
    assert sample(arm,angles,t) is None
    second = sample(hand,[.025,.025],t)
    assert list(second.velocity[:7]) == [0.]*7
    rate = (second.position[-1]-first.position[-1])/.05
    assert list(second.velocity[-2:]) == pytest.approx([rate]*2)
    assert rate < 0 and not second.effort
    # The site adapter has stopped publishing on a read error. New arm traffic
    # cannot refresh the hand measurement or produce a fresh canonical sample.
    t += 300_000_000
    assert sample(arm,angles,t) is None
    recovered = sample(hand,[.025,.025],t)
    assert not recovered.velocity and not recovered.effort


def test_m6_deployment_namespaces_and_operator_selected_launch(tmp_path):
    args = Namespace(arm_mode="dual",robot_ip="",left_robot_ip="192.0.2.10",right_robot_ip="192.0.2.11",
                     output_dir=tmp_path,driver_package="",driver_launch="",gripper_package="",gripper_launch="")
    manifest = yaml.safe_load(generate(args).read_text())
    acquisition = manifest["guard"]["feedback_acquisition"]
    assert acquisition["gripper_joint_state_fields"] == ["name","position","header.stamp"]
    assert not ET.parse(tmp_path/"site_driver.launch.xml").getroot().findall("include")
    config = yaml.safe_load((tmp_path/manifest["controller_parameters"]).read_text())
    feedback = yaml.safe_load((tmp_path/manifest["feedback_parameters"]).read_text())["/franka_feedback"]["ros__parameters"]
    for side in ("left","right"):
        item = manifest["arms"][side]
        assert item["workcell_observations"] == f"/{side}_panda/workcell_observations"
        assert config[item["controller"]]["ros__parameters"]["joints"] == item["source_joint_names"]
        assert feedback[side+"_arm_joint_names"] == item["source_joint_names"]
    args.driver_package, args.driver_launch = "site_panda_driver", "arm.launch.py"
    args.gripper_package, args.gripper_launch = "site_panda_gripper", "hand.launch.py"
    generate(args)
    launch = ET.parse(tmp_path/"site_driver.launch.xml").getroot()
    includes = launch.findall("include")
    assert len(includes) == 4
    context = LaunchContext()
    context.extend_locals(dict(current_launch_file_directory=str(tmp_path)))
    for let in launch.findall("let"):
        context.launch_configurations[let.get("name")] = perform_substitutions(
            context, parse_substitution(let.get("value")))
    context.extend_locals(dict(current_launch_file_directory="/site_driver/launch"))
    for element in includes:
        values = {arg.get("name"): arg.get("value") for arg in element.findall("arg")}
        assert values["robot_type"] == "fer"
        assert manifest["arms"][values["namespace"].split("_")[0]]["robot_ip"] == values["robot_ip"]
        if "controllers_yaml" in values:
            path = perform_substitutions(context, parse_substitution(values["controllers_yaml"]))
            assert path == str(tmp_path/"controllers.yaml") and values["load_gripper"] == "false"
    with pytest.raises(ValueError,match="distinct"):
        arm_addresses("dual",left_robot_ip="192.0.2.10",right_robot_ip="192.0.2.10")
    with pytest.raises(ValueError,match="Conflicting"):
        arm_addresses("single",robot_ip="192.0.2.1",left_robot_ip="192.0.2.2")
