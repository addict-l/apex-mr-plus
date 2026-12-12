#pragma once

#include "dualarm_geometry_cpp/geometry.hpp"
#include <pinocchio/multibody.hpp>
#include <pinocchio/geometry.hpp>
#include <coal/collision_object.h>
#include <mutex>
#include <map>
#include <cstdint>

namespace dualarm_geometry_cpp {

struct Geometry::Impl {
  struct Arm {
    bool enabled{};
    std::array<pinocchio::JointIndex, 7> joints{};
    std::array<int, 2> fingers{};
    pinocchio::FrameIndex tcp{};
  };
  enum Group : unsigned { fixture = 1, left = 2, right = 4, free_box = 8, payload = 16 };
  struct Body {
    std::string name;
    unsigned group;
    unsigned mask;
    std::shared_ptr<coal::CollisionGeometry> shape;
    coal::Transform3s placement;
    coal::AABB bounds;
    uint64_t generation{};
  };
  pinocchio::Model model;
  pinocchio::GeometryModel meshes;
  std::unique_ptr<pinocchio::Data> data;
  std::unique_ptr<pinocchio::GeometryData> geometry_data;
  Eigen::VectorXd q;
  std::array<Arm, 2> arms;
  std::vector<Body> bodies;
  std::vector<std::pair<size_t, size_t>> static_pairs;
  enum class Face { side, top, underside };
  struct Rule { Face face; bool required; std::string base; };
  struct CheckPair {
    size_t a, b;
    const Rule* rule;
    uint64_t generation_a{}, generation_b{};
    double distance{};
    bool permitted{};
  };
  struct Scene {
    std::vector<SceneObject> objects;
    std::vector<std::string> allowed;
    std::vector<Body> boxes;
    std::map<std::pair<std::string,std::string>,Rule> rules;
    std::vector<CheckPair> moving, fixed;
    CollisionResult fixed_clearance;
    bool fixed_checked{};
  };
  std::unique_ptr<Scene> cached_scene;
  Scene& prepare(const std::vector<SceneObject>& objects, const std::vector<std::string>& allowed);
  void updateBodies();
  CollisionResult distances(Scene& scene);
  std::pair<size_t,size_t> closest_cross{};
  double interarmPlaced();
  IkResult ikSeed(const Arm&, const Pose&, State&, JointArray&, Scene&);
  bool insideMargins(const State&, bool first_bringup) const;
  bool insideFence() const;
  bool valid(const State&, bool first_bringup, Scene&, CollisionResult&, std::string& error);
  std::mutex mutex;

  Impl(const std::string& urdf, const std::string& srdf, const std::vector<std::string>& dirs);
  const Arm& arm(const std::string& name) const;
  void place(const State& state);
  Pose tcp(const Arm& selected) const;
  void initializePairs(const std::string& srdf);
  CollisionResult distances(const std::vector<SceneObject>& objects, const std::vector<std::string>& allowed);
};
}  // namespace dualarm_geometry_cpp
