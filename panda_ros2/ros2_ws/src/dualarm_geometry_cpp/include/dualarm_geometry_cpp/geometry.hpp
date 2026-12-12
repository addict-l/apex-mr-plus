#pragma once

#include <Eigen/Geometry>
#include <array>
#include <memory>
#include <limits>
#include <string>
#include <vector>

namespace dualarm_geometry_cpp {

using JointArray = std::array<double, 7>;
using Pose = Eigen::Isometry3d;
inline constexpr JointArray kHome{0, -0.7853981633974483, 0, -2.356194490192345,
                                  0, 1.5707963267948966, 0.7853981633974483};

struct State {
  JointArray left{kHome};
  JointArray right{kHome};
  // Displacement of each finger in metres (half the opening width).
  double left_finger{0.04};
  double right_finger{0.04};
};

struct SceneObject {
  std::string id;
  // Relative to world for free objects, to the owning hand TCP for attached objects.
  Pose pose{Pose::Identity()};
  Eigen::Vector3d size{Eigen::Vector3d::Zero()};
  std::string attached_arm;
};

struct CollisionResult {
  double distance{};
  std::string first;
  std::string second;
  bool permitted_contact{};
  bool collisionFree() const { return distance > 0.0 || permitted_contact; }
};

struct IkResult {
  bool success{};
  JointArray solution{};
  double distance{};
};

struct BatchResult {
  bool success{true};
  size_t first_invalid{};
  std::string error;
  double min_distance{std::numeric_limits<double>::infinity()};
  double min_interarm_distance{std::numeric_limits<double>::infinity()};
  std::vector<Eigen::Vector3d> tcp_positions;
};

// Calls on one instance are serialized. Independent instances can run concurrently.
class Geometry {
 public:
  Geometry(const std::string& urdf_path, const std::string& srdf_path,
           const std::vector<std::string>& package_dirs = {"/opt/ros/humble/share"});
  ~Geometry();
  static JointArray home() { return kHome; }
  bool hasArm(const std::string& arm) const;
  Pose fk(const std::string& arm, const State& state) const;
  double interarmDistance(const State& state) const;
  double bearingGap(const State& state, const std::string& fingertip, const SceneObject& object) const;
  double fingerOpening(double net_width) const;
  std::vector<Pose> linkPoses(const State& state, const std::vector<std::string>& links) const;
  CollisionResult inspect(const State& state, const std::vector<SceneObject>& objects = {},
                          const std::vector<std::string>& allowed = {}) const;
  // Start at the selected arm's provided state, then try redundant joint seeds.
  IkResult ik(const std::string& arm, const Pose& target, const State& state,
              const std::vector<double>& q7_candidates = {},
              const std::vector<SceneObject>& objects = {},
              const std::vector<std::string>& allowed = {}) const;

  IkResult solveIkMultiSeed(const std::string& arm, const Pose& target, const State& state,
                            bool first_bringup, const std::vector<SceneObject>& objects = {},
                            const std::vector<std::string>& allowed = {}) const;
  // Route excludes the start and includes the exact goal. An empty result means infeasible.
  std::vector<JointArray> planRoute(const std::string& arm, const State& state, const JointArray& goal,
                                    bool first_bringup, const std::vector<SceneObject>& objects = {},
                                    const std::vector<std::string>& allowed = {},
                                    double resolution = .045, bool force_rrt = false) const;
  BatchResult checkTrajectoryBatch(const std::string& arm, const State& state,
                                   const std::vector<JointArray>& samples, bool first_bringup,
                                   const std::vector<SceneObject>& objects = {},
                                   const std::vector<std::string>& allowed = {},
                                   bool measure_interarm = true) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace dualarm_geometry_cpp
