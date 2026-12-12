"""Start the mock Panda assembly stack and its observation and recovery nodes."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("dualarm_recovery_bringup"))
    settings = {k:LaunchConfiguration(k) for k in ("arm_mode","hardware_mode","first_bringup")}
    return LaunchDescription([
        DeclareLaunchArgument("arm_mode", default_value="dual", choices=["single","dual"]),
        DeclareLaunchArgument("hardware_mode", default_value="mock", choices=["mock"]),
        DeclareLaunchArgument("first_bringup", default_value="true", choices=["true","false"]),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(share/"launch/mock.launch.py")),
                                 launch_arguments=settings.items()),
        *[Node(package="dualarm_recovery_bringup", executable=node, parameters=[settings],
               output="screen") for node in ("mock_scene_observer", "state_estimator_node",
                                             "fault_monitor_node", "task_orchestrator_node")],
    ])
