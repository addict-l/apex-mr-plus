from pathlib import Path

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start_description(context):
    share = Path(get_package_share_directory("dualarm_description"))
    settings = {
        name: LaunchConfiguration(name).perform(context)
        for name in ("arm_mode", "hardware_mode", "first_bringup")
    }
    document = xacro.process_file(str(share / "urdf/panda.urdf.xacro"), mappings=settings)
    model = {"robot_description": ParameterValue(document.toxml(), value_type=str)}
    nodes = [
        Node(
            package="robot_state_publisher", executable="robot_state_publisher",
            parameters=[model], output="screen",
        ),
        Node(
            package="rviz2", executable="rviz2",
            arguments=["-d", str(share / "rviz/workcell.rviz")],
            condition=IfCondition(LaunchConfiguration("use_rviz")),
        ),
    ]
    if settings["hardware_mode"] == "mock":
        zeros = {}
        for system in document.getElementsByTagName("ros2_control"):
            for joint in system.getElementsByTagName("joint"):
                for interface in joint.getElementsByTagName("state_interface"):
                    if interface.getAttribute("name") == "position":
                        initial = next(p for p in interface.getElementsByTagName("param")
                                       if p.getAttribute("name") == "initial_value")
                        zeros["zeros." + joint.getAttribute("name")] = float(initial.firstChild.data)
        nodes.append(Node(
            package="joint_state_publisher", executable="joint_state_publisher",
            parameters=[model, zeros],
            condition=IfCondition(LaunchConfiguration("publish_joint_states")),
        ))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("arm_mode", default_value="dual", choices=["single", "dual"]),
        DeclareLaunchArgument("hardware_mode", default_value="mock",
                              choices=["mock", "sim", "franka_real"]),
        DeclareLaunchArgument("first_bringup", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("use_rviz", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("publish_joint_states", default_value="true", choices=["true", "false"]),
        OpaqueFunction(function=start_description),
    ])
