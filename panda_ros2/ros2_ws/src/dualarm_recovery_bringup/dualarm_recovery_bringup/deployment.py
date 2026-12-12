"""Generate local FER driver settings without loading a driver or opening a connection."""
import argparse
from ipaddress import IPv4Address
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import yaml


UPSTREAM = "3b50164eabbe2d461baca007bbbbe03c024387bd"


def arm_addresses(mode, robot_ip="", left_robot_ip="", right_robot_ip="", *, required=False):
    if mode not in ("single", "dual"):
        raise ValueError("arm_mode must be single or dual")
    if robot_ip and left_robot_ip and robot_ip != left_robot_ip:
        raise ValueError("Conflicting robot_ip and left_robot_ip")
    if mode == "single" and right_robot_ip:
        raise ValueError("right_robot_ip requires dual mode")
    addresses = {"left": left_robot_ip or robot_ip}
    if mode == "dual":
        addresses["right"] = right_robot_ip
    for side, value in addresses.items():
        if value:
            ip = IPv4Address(value)
            if ip.is_multicast or ip.is_unspecified or value == "255.255.255.255":
                raise ValueError(f"Expected a unicast {side} robot address")
        elif required:
            raise ValueError(f"Missing {side} robot IP")
    assigned = [v for v in addresses.values() if v]
    if len(set(assigned)) != len(assigned):
        raise ValueError("Assign a distinct controller IP to each arm")
    return addresses


def arm_contract(side, ip):
    namespace = side + "_panda"
    base = "/" + namespace
    controller = base + "/joint_trajectory_controller"
    source = [f"{side}_fer_joint{i}" for i in range(1, 8)]
    canonical = [f"{side}_panda_joint{i}" for i in range(1, 8)]
    return {
        "namespace": namespace, "robot_type": "fer", "arm_prefix": side, "robot_ip": ip,
        "controller_manager": base + "/controller_manager",
        "arm_state": base + "/franka/joint_states",
        "gripper_state": base + "/franka_gripper/joint_states",
        "workcell_observations": base + "/workcell_observations",
        "robot_state": base + "/franka_robot_state_broadcaster/robot_state",
        "controller": controller,
        "guarded_arm_action": f"/{side}_arm_controller/follow_joint_trajectory",
        "site_arm_action": controller + "/follow_joint_trajectory",
        "source_joint_names": source, "guard_joint_names": canonical,
        "source_finger_names": ["fer_finger_joint1", "fer_finger_joint2"],
        "guard_finger_names": [f"{side}_panda_finger_joint{i}" for i in (1, 2)],
        "guarded_gripper_action": f"/{side}_gripper/gripper_cmd",
        "move_action": base + "/franka_gripper/move",
        "grasp_action": base + "/franka_gripper/grasp",
    }


def external_include(root, package, filename, values):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", package):
        raise ValueError("Invalid ROS package name")
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.launch\.(py|xml|yaml)", filename):
        raise ValueError("Expected a launch filename in the package launch directory")
    include = ET.SubElement(root, "include", {"file": f"$(find-pkg-share {package})/launch/{filename}"})
    for name, value in values.items():
        ET.SubElement(include, "arg", {"name": name, "value": value})


def generate(args):
    addresses = arm_addresses(args.arm_mode, args.robot_ip, args.left_robot_ip, args.right_robot_ip,
                              required=True)
    for package, filename in [(args.driver_package, args.driver_launch),
                              (args.gripper_package, args.gripper_launch)]:
        if bool(package) != bool(filename):
            raise ValueError("Specify both package and launch filename for each site adapter")
    config = {}
    arms = {}
    launch = ET.Element("launch")
    if args.driver_package:
        # Resolve at the generated parent. Inside an included Python launch,
        # dirname would resolve to the external driver's launch directory.
        ET.SubElement(launch, "let", {"name": "fer_controllers_yaml",
                                      "value": "$(dirname)/controllers.yaml"})
    feedback = {"arm_mode": args.arm_mode, "arm_state_topic": "franka/joint_states"}
    for side, ip in addresses.items():
        arm = arms[side] = arm_contract(side, ip)
        feedback[side+"_arm_joint_names"] = arm["source_joint_names"]
        feedback[side+"_gripper_joint_names"] = arm["source_finger_names"]
        config[arm["controller_manager"]] = {"ros__parameters": {
            "update_rate": 1000,
            "joint_state_broadcaster": {"type": "joint_state_broadcaster/JointStateBroadcaster"},
            "franka_robot_state_broadcaster": {
                "type": "franka_robot_state_broadcaster/FrankaRobotStateBroadcaster"},
            "joint_trajectory_controller": {"type": "joint_trajectory_controller/JointTrajectoryController"},
        }}
        config[arm["controller"]] = {"ros__parameters": {
            "joints": arm["source_joint_names"], "command_interfaces": ["position"],
            "state_interfaces": ["position", "velocity"], "allow_partial_joints_goal": False,
            "allow_nonzero_velocity_at_trajectory_end": False,
        }}
        common = dict(robot_type="fer", namespace=arm["namespace"], robot_ip=ip,
                      use_fake_hardware="false")
        if args.driver_package:
            # The gripper has its own robot_type argument. An included vendor
            # gripper may otherwise silently receive its default FR3 joint names.
            external_include(launch, args.driver_package, args.driver_launch,
                             dict(common, arm_prefix=side, load_gripper="false",
                                  fake_sensor_commands="false", joint_state_rate="100",
                                  controllers_yaml="$(var fer_controllers_yaml)"))
        if args.gripper_package:
            external_include(launch, args.gripper_package, args.gripper_launch, common)
    deployment = {
        "hardware_mode": "franka_real", "arm_mode": args.arm_mode, "first_bringup": True,
        "workcell": "dualarm_skillnet_planner/assets/panda_workcell",
        "arms": arms, "controller_parameters": "controllers.yaml", "feedback_parameters": "feedback.yaml",
        "operator_driver_launch": "site_driver.launch.xml",
        "driver_package": args.driver_package, "gripper_package": args.gripper_package,
        "guard": {
            "lifecycle_initial_state": "unconfigured", "real_mode_dispatch": "dry_run_only",
            "arm_joint_mapping": "Ordered name translation; preserve positions, velocity, acceleration and time.",
            "gripper_feedback": "Physical half-width in metres, mapped to the calibrated Panda STL joint.",
            "feedback_acquisition": {
                "stamp": "Time of successful hardware acquisition on the reference clock.",
                "read_failure": "The site adapter must stop publishing this source until a successful new read.",
                "cached_samples": "Never restamp a cached width. A publisher that refreshes timestamps on read failure must be replaced or gated at the driver read boundary.",
                "gripper_joint_state_fields": ["name", "position", "header.stamp"],
                "grasp_contact": "Independent stamped workcell_observations must supply grip_width_m and grasp_contact together when reporting contact loss.",
            },
            "gripper_action": "Vendor Move and Grasp accept physical full opening in metres.",
        },
        "compatibility": {
            "panda_model": "Franka Emika Robot (FER), Panda 7-DOF",
            "interfaces_reference": f"https://github.com/frankarobotics/franka_ros2/tree/{UPSTREAM}",
            "reference_libfranka": "0.20.4",
            "site_requirement": "Select a FER driver matched to the actual robot and gripper server versions.",
            "compatibility_table": "https://frankarobotics.github.io/docs/compatibility.html",
        },
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    ET.indent(launch, space="  ")
    (out / "site_driver.launch.xml").write_text(ET.tostring(launch, encoding="unicode") + "\n",
                                                encoding="utf-8")
    (out / "controllers.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (out / "feedback.yaml").write_text(
        yaml.safe_dump({"/franka_feedback": {"ros__parameters": feedback}}, sort_keys=False),
        encoding="utf-8")
    (out / "deployment.yaml").write_text(yaml.safe_dump(deployment, sort_keys=False), encoding="utf-8")
    return out / "deployment.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-mode", choices=["single", "dual"], default="dual")
    parser.add_argument("--robot-ip", default="", help="Alias for --left-robot-ip")
    parser.add_argument("--left-robot-ip", default="")
    parser.add_argument("--right-robot-ip", default="")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--driver-package", default="", help="Site-verified FER driver package")
    parser.add_argument("--driver-launch", default="")
    parser.add_argument("--gripper-package", default="", help="Site-verified FER gripper package")
    parser.add_argument("--gripper-launch", default="")
    try:
        print(generate(parser.parse_args()))
    except ValueError as error:
        parser.error(str(error))
