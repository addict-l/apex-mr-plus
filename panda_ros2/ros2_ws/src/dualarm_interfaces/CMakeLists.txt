cmake_minimum_required(VERSION 3.8)
project(dualarm_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(action_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ArmSpec.msg"
  "msg/ObjectPoseState.msg"
  "msg/WorldFactState.msg"
  "msg/TpgNode.msg"
  "msg/TpgEdge.msg"
  "msg/TpgGraph.msg"
  "msg/FaultReport.msg"
  "msg/TpgExecutionStatus.msg"
  "srv/CheckCollisionBatch.srv"
  "srv/SolveIk7Dof.srv"
  "srv/PlanTask.srv"
  "srv/ReplanFromState.srv"
  "srv/CompileTpg.srv"
  "action/ExecuteTpg.action"
  "action/RunAssemblyTask.action"
  DEPENDENCIES action_msgs geometry_msgs std_msgs trajectory_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
