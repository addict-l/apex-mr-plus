"""Start the offline Panda deployment interface with unconfigured motion nodes."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node

from dualarm_recovery_bringup.deployment import arm_addresses


def launch_workcell(context):
    keys = ("arm_mode", "hardware_mode", "first_bringup", "robot_ip", "left_robot_ip", "right_robot_ip",
            "arm_state_topic", "feedback_params_file")
    args = {name: LaunchConfiguration(name).perform(context) for name in keys}
    mode = args["arm_mode"]
    sides = arm_addresses(mode, args["robot_ip"], args["left_robot_ip"], args["right_robot_ip"])
    common = dict(arm_mode=mode, hardware_mode="franka_real", first_bringup=True)
    settings = dict(arm_mode=mode, hardware_mode="franka_real", first_bringup="true")

    def include(package, name, values):
        path = Path(get_package_share_directory(package)) / "launch" / name
        return IncludeLaunchDescription(PythonLaunchDescriptionSource(str(path)),
                                        launch_arguments=values.items())

    feedback = []
    if args["feedback_params_file"]:
        feedback.append(str(Path(args["feedback_params_file"]).resolve(strict=True)))
    feedback.append(dict(arm_mode=mode, arm_state_topic=args["arm_state_topic"]))
    nodes = [
        include("dualarm_description", "description.launch.py",
                dict(settings, publish_joint_states="false", use_rviz="false")),
        include("dualarm_geometry_cpp", "geometry.launch.py", settings),
        Node(package="dualarm_recovery_bringup", executable="franka_feedback", parameters=feedback,
             output="screen"),
        Node(package="dualarm_skillnet_planner", executable="planner_node", output="screen"),
        Node(package="dualarm_motion_tpg", executable="tpg_compiler_node", output="screen"),
        Node(package="dualarm_recovery_bringup", executable="state_estimator_node", output="screen"),
        Node(package="dualarm_recovery_bringup", executable="fault_monitor_node",
             parameters=[common], output="screen"),
        LifecycleNode(package="dualarm_motion_tpg", executable="tpg_executor_node",
                      name="tpg_executor", namespace="", parameters=[common], output="screen"),
    ]
    for side in sides:
        nodes.append(LifecycleNode(
            package="dualarm_recovery_bringup", executable="gripper_bridge_node",
            name="gripper_bridge", namespace=side+"_panda", parameters=[dict(arm_id=side)],
            output="screen"))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("arm_mode", default_value="dual", choices=["single","dual"]),
        DeclareLaunchArgument("hardware_mode", default_value="franka_real", choices=["franka_real"]),
        DeclareLaunchArgument("first_bringup", default_value="true", choices=["true"]),
        DeclareLaunchArgument("robot_ip", default_value="", description="Left Panda IP alias for offline validation"),
        DeclareLaunchArgument("left_robot_ip", default_value="", description="Left controller address"),
        DeclareLaunchArgument("right_robot_ip", default_value="", description="Right controller address"),
        DeclareLaunchArgument("arm_state_topic", default_value="franka/joint_states",
                              choices=["franka/joint_states","joint_states"],
                              description="Hardware-stamped arm feedback relative to each robot namespace"),
        DeclareLaunchArgument("feedback_params_file", default_value="",
                              description="Optional ROS parameter file mapping site joint names"),
        OpaqueFunction(function=launch_workcell),
    ])
