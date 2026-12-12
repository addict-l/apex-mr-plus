from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.events import matches_action
from launch_ros.actions import LifecycleNode
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from launch.substitutions import LaunchConfiguration
from lifecycle_msgs.msg import Transition


def start_geometry(context):
    arm_mode = LaunchConfiguration("arm_mode").perform(context)
    models = Path(get_package_share_directory("dualarm_geometry_cpp")) / "models"
    node = LifecycleNode(
        package="dualarm_geometry_cpp", executable="geometry_node", name="geometry",
        namespace="", output="screen",
        parameters=[{"urdf_path": str(models / f"{arm_mode}.urdf"),
                     "srdf_path": str(models / f"{arm_mode}.srdf")}],
    )
    if LaunchConfiguration("hardware_mode").perform(context) == "franka_real":
        return [node]

    def transition(transition_id):
        return EmitEvent(event=ChangeState(
            lifecycle_node_matcher=matches_action(node), transition_id=transition_id))

    activate = RegisterEventHandler(OnStateTransition(
        target_lifecycle_node=node, start_state="configuring", goal_state="inactive",
        entities=[transition(Transition.TRANSITION_ACTIVATE)],
    ))
    return [activate, node, transition(Transition.TRANSITION_CONFIGURE)]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("arm_mode", default_value="dual", choices=["single", "dual"]),
        DeclareLaunchArgument("hardware_mode", default_value="mock",
                              choices=["mock", "sim", "franka_real"]),
        DeclareLaunchArgument("first_bringup", default_value="true", choices=["true", "false"]),
        OpaqueFunction(function=start_geometry),
    ])
