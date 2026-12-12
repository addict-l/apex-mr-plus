from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node


def include(package, filename, arguments):
    path = Path(get_package_share_directory(package)) / "launch" / filename
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(str(path)),
                                    launch_arguments=arguments.items())


def start_mock(context):
    settings = {key: LaunchConfiguration(key).perform(context)
                for key in ("arm_mode", "hardware_mode", "first_bringup")}
    if settings["hardware_mode"] != "mock":
        raise RuntimeError("mock.launch.py requires hardware_mode:=mock")
    description = include("dualarm_description", "description.launch.py",
                          dict(settings, use_rviz="false", publish_joint_states="false"))
    geometry = include("dualarm_geometry_cpp", "geometry.launch.py", settings)
    package = Path(get_package_share_directory("dualarm_recovery_bringup"))
    manager = Node(
        package="controller_manager", executable="ros2_control_node",
        parameters=[str(package / "config/mock_controllers.yaml")],
        remappings=[("~/robot_description", "/robot_description")], output="screen")

    sides = ["left", "right"] if settings["arm_mode"] == "dual" else ["left"]
    controllers = ["joint_state_broadcaster"]
    for arm in sides:
        controllers += [arm + "_arm_controller", arm + "_gripper"]
    spawner = Node(
        package="controller_manager", executable="spawner",
        arguments=[*controllers, "--controller-manager", "/controller_manager",
                   "--controller-manager-timeout", "30", "--activate-as-group"], output="screen")
    executor = LifecycleNode(
        package="dualarm_motion_tpg", executable="tpg_executor_node", name="tpg_executor",
        namespace="", parameters=[dict(settings, first_bringup=settings["first_bringup"] == "true",
                                       activate_mock_on_start=True)],
        output="screen")

    def controllers_ready(event, _context):
        if event.returncode:
            return [EmitEvent(event=Shutdown(reason=f"Controller spawner failed ({event.returncode})"))]
        return [executor]

    return [
        RegisterEventHandler(OnProcessExit(target_action=spawner, on_exit=controllers_ready)),
        description, geometry, manager, spawner,
        Node(package="dualarm_skillnet_planner", executable="planner_node", output="screen"),
        Node(package="dualarm_motion_tpg", executable="tpg_compiler_node", output="screen"),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("arm_mode", default_value="dual", choices=["single", "dual"]),
        DeclareLaunchArgument("hardware_mode", default_value="mock", choices=["mock"]),
        DeclareLaunchArgument("first_bringup", default_value="true", choices=["true", "false"]),
        OpaqueFunction(function=start_mock),
    ])
