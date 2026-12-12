#pragma once
#include "dualarm_geometry_cpp/geometry.hpp"

namespace dualarm_geometry_cpp {
struct RelaySearch {
  std::string giver, object_id;
  State start;
  std::vector<SceneObject> scene;
  std::vector<std::string> allowed;
  Pose receiver_grip{Pose::Identity()};   // TCP relative to object at pickup
  Pose destination{Pose::Identity()};     // final object centre in world
  Eigen::Vector2d x, y, yaw;             // ordered bounds
  double table_z{}, pregrasp{};
  bool first_bringup{};
};
struct RelayPose {
  double x{}, y{}, yaw{}, travel{}, clearance{}, manipulability{}, cost{};
  unsigned evaluated{}, feasible{};
};
RelayPose optimizeRelayPose(const Geometry& geometry, const RelaySearch& search);
}  // namespace dualarm_geometry_cpp
