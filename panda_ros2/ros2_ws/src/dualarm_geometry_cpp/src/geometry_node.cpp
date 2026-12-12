#include "dualarm_geometry_cpp/geometry.hpp"
#include "trajectory_samples.hpp"

#include <dualarm_interfaces/srv/check_collision_batch.hpp>
#include <dualarm_interfaces/srv/solve_ik7_dof.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <urdf/model.h>
#include <visualization_msgs/msg/marker_array.hpp>

#include <chrono>
#include <limits>
#include <optional>
#include <set>
#include <utility>

namespace dualarm_geometry_cpp {
namespace {
using Batch = dualarm_interfaces::srv::CheckCollisionBatch;
using Solve = dualarm_interfaces::srv::SolveIk7Dof;
using JointState = sensor_msgs::msg::JointState;
using Marker = visualization_msgs::msg::Marker;
using MarkerArray = visualization_msgs::msg::MarkerArray;
using PoseMsg = geometry_msgs::msg::Pose;
using LifecycleState = rclcpp_lifecycle::State;
using Callback = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;
using Clock = std::chrono::steady_clock;

const std::array<std::string, 2> arms{"left", "right"};
const std::array<std::string, 16> names = [] {
  std::array<std::string, 16> n;
  for (size_t s = 0; s < arms.size(); ++s) {
    for (size_t j = 0; j < 7; ++j) n[s*7+j] = arms[s]+"_panda_joint"+std::to_string(j+1);
    n[14+s] = arms[s]+"_panda_finger_joint1";
  }
  return n;
}();

double &coordinate(State &s, size_t i) {
  if (i < 7) return s.left.at(i);
  if (i < 14) return s.right.at(i-7);
  return i == 14 ? s.left_finger : s.right_finger;
}

Pose eigen_pose(const PoseMsg &msg) {
  Eigen::Quaterniond q(msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z);
  Pose p = Pose::Identity();
  p.translation() << msg.position.x, msg.position.y, msg.position.z;
  require(p.translation().allFinite() && std::abs(q.norm()-1.0) < 1e-4,
          "invalid pose translation or quaternion");
  p.linear() = q.normalized().toRotationMatrix();
  return p;
}

PoseMsg ros_pose(const Pose &p) {
  PoseMsg msg;
  msg.position.x = p.translation().x();
  msg.position.y = p.translation().y();
  msg.position.z = p.translation().z();
  Eigen::Quaterniond q(p.rotation());
  msg.orientation.x = q.x(); msg.orientation.y = q.y();
  msg.orientation.z = q.z(); msg.orientation.w = q.w();
  return msg;
}

std::vector<SceneObject> parse_objects(
    const std::vector<dualarm_interfaces::msg::ObjectPoseState> &input,
    const Geometry &geo, const State &initial) {
  std::vector<SceneObject> result;
  std::set<std::string> ids;
  for (const auto &item : input) {
    require(!item.object_id.empty() && ids.insert(item.object_id).second,
            "empty or duplicate scene object id");
    SceneObject obj;
    obj.id = item.object_id;
    obj.size = Eigen::Map<const Eigen::Vector3d>(item.size_xyz.data());
    require(obj.size.allFinite() && obj.size.minCoeff() > 0, "invalid scene box size");
    obj.pose = eigen_pose(item.pose.pose);
    const auto &frame = item.pose.header.frame_id;
    if (item.attached) {
      require(geo.hasArm(item.attached_arm), "invalid attached arm");
      obj.attached_arm = item.attached_arm;
      if (frame == "world") obj.pose = geo.fk(obj.attached_arm, initial).inverse() * obj.pose;
      else require(frame == obj.attached_arm+"_panda_hand_tcp", "invalid attached object frame");
    } else {
      require(frame == "world" && item.attached_arm.empty(), "free object requires world frame");
    }
    result.push_back(std::move(obj));
  }
  return result;
}

class GeometryNode : public rclcpp_lifecycle::LifecycleNode {
public:
  GeometryNode() : LifecycleNode("geometry") {
    declare_parameter<std::string>("urdf_path", "");
    declare_parameter<std::string>("srdf_path", "");
    declare_parameter<double>("state_max_age_s", 1.0);
  }

private:
  Callback on_configure(const LifecycleState &) override {
    try {
      max_age_ = get_parameter("state_max_age_s").as_double();
      require(max_age_ > 0 && std::isfinite(max_age_), "invalid state_max_age_s");
      geo_ = std::make_unique<Geometry>(get_parameter("urdf_path").as_string(),
                                       get_parameter("srdf_path").as_string());
      load_marker_model(get_parameter("urdf_path").as_string());
      markers_ = create_publisher<MarkerArray>("/planning_scene/markers", 1);
      states_ = create_subscription<JointState>("/joint_states", rclcpp::SensorDataQoS().keep_last(1),
          [this](JointState::ConstSharedPtr m) { update_state(*m); });
      batch_ = create_service<Batch>("/check_collision_batch",
          [this](const Batch::Request::SharedPtr req, Batch::Response::SharedPtr res) {
            check_batch(*req, *res);
          });
      solve_ = create_service<Solve>("/solve_ik_7dof",
          [this](const Solve::Request::SharedPtr req, Solve::Response::SharedPtr res) {
            solve(*req, *res);
          });
      return Callback::SUCCESS;
    } catch (const std::exception &e) {
      RCLCPP_ERROR(get_logger(), "%s", e.what());
      release();
      return Callback::FAILURE;
    }
  }
  Callback on_activate(const LifecycleState &) override {
    markers_->on_activate();
    active_ = true;
    return Callback::SUCCESS;
  }
  Callback on_deactivate(const LifecycleState &) override {
    clear_markers();
    active_ = false;
    markers_->on_deactivate();
    return Callback::SUCCESS;
  }
  void release() {
    if (active_) clear_markers();
    active_ = false;
    solve_.reset(); batch_.reset(); states_.reset(); markers_.reset(); geo_.reset();
    stamps_.fill(std::nullopt);
    collision_links_.clear();
    collision_origins_.clear();
    collision_markers_.clear();
  }
  Callback on_cleanup(const LifecycleState &) override {
    release();
    return Callback::SUCCESS;
  }
  Callback on_shutdown(const LifecycleState &) override {
    release();
    return Callback::SUCCESS;
  }

  void update_state(const JointState &m) {
    if (m.name.size() != m.position.size()) return;
    const rclcpp::Time receipt = now();
    const auto ns = int64_t{m.header.stamp.sec} * 1000000000 + m.header.stamp.nanosec;
    if (ns < 0 || m.header.stamp.nanosec >= 1000000000 || ns > receipt.nanoseconds()) return;
    const auto stamp = ns == 0 ? receipt : rclcpp::Time(ns, receipt.get_clock_type());
    std::set<std::string> unique(m.name.begin(), m.name.end());
    if (unique.size() != m.name.size()) return;
    for (size_t j = 0; j < m.name.size(); ++j) {
      auto it = std::find(names.begin(), names.end(), m.name[j]);
      if (it == names.end()) continue;
      const size_t i = it - names.begin();
      if (stamps_[i] && stamp < *stamps_[i]) continue;
      if (!std::isfinite(m.position[j])) { stamps_[i].reset(); continue; }
      coordinate(measured_, i) = m.position[j];
      stamps_[i] = stamp;
    }
  }

  State initial_state(const std::vector<size_t> &provided, const std::vector<double> &values) {
    State s = measured_;
    const auto at = now();
    for (size_t i = 0; i < names.size(); ++i) {
      const auto side = i < 14 ? i / 7 : i - 14;
      if (!geo_->hasArm(arms[side])) continue;
      auto pos = std::find(provided.begin(), provided.end(), i);
      if (pos != provided.end()) {
        coordinate(s, i) = values.at(pos - provided.begin());
      } else {
        require(stamps_[i].has_value() && *stamps_[i] <= at && (at - *stamps_[i]).seconds() <= max_age_,
                "missing or stale joint state: " + names[i]);
      }
    }
    return s;
  }

  std::vector<size_t> layout(const std::string &arm, const std::vector<std::string> &joints) {
    const bool dual = arm == "dual";
    require(dual ? geo_->hasArm("right") : geo_->hasArm(arm), "invalid trajectory arm");
    std::vector<size_t> indices;
    for (const auto &name : joints) {
      const auto it = std::find(names.begin(), names.end(), name);
      require(it != names.end(), "unknown joint: "+name);
      size_t i = it-names.begin(), side = i < 14 ? i / 7 : i-14;
      require((dual || arm == arms[side]) &&
              std::find(indices.begin(), indices.end(), i) == indices.end(),
              "duplicate or unexpected joint: "+name);
      indices.push_back(i);
    }
    for (size_t i = 0; i < 14; ++i) {
      if (dual || arm == arms[i/7])
        require(std::find(indices.begin(), indices.end(), i) != indices.end(),
                "missing joint: "+names[i]);
    }
    return indices;
  }

  Marker marker(const std::string &ns, int id, int type) {
    Marker m;
    m.header.frame_id = "world";
    m.header.stamp = now();
    m.ns = ns; m.id = id; m.type = type; m.action = Marker::ADD;
    m.pose.orientation.w = 1;
    m.color.r = 0.2f; m.color.g = 0.7f; m.color.b = 0.9f; m.color.a = 1;
    return m;
  }

  MarkerArray empty_scene() {
    MarkerArray msg;
    auto clear = marker("scene", 0, Marker::CUBE);
    clear.action = Marker::DELETEALL;
    msg.markers.push_back(std::move(clear));
    return msg;
  }

  void clear_markers() { markers_->publish(empty_scene()); }

  void load_marker_model(const std::string &urdf_path) {
    urdf::Model model;
    require(model.initFile(urdf_path), "could not read collision marker geometry");
    for (const auto &[name, link] : model.links_) {
      for (const auto &collision : link->collision_array) {
        const auto &shape = *collision->geometry;
        auto m = marker("collision/"+name, collision_links_.size(), Marker::CUBE);
        switch (shape.type) {
          case urdf::Geometry::MESH: {
            const auto &mesh = static_cast<const urdf::Mesh&>(shape);
            m.type = Marker::MESH_RESOURCE;
            m.mesh_resource = mesh.filename;
            m.scale.x = mesh.scale.x; m.scale.y = mesh.scale.y; m.scale.z = mesh.scale.z;
            break;
          }
          case urdf::Geometry::BOX: {
            const auto &box = static_cast<const urdf::Box&>(shape);
            m.scale.x = box.dim.x; m.scale.y = box.dim.y; m.scale.z = box.dim.z;
            break;
          }
          case urdf::Geometry::CYLINDER: {
            const auto &cylinder = static_cast<const urdf::Cylinder&>(shape);
            m.type = Marker::CYLINDER;
            m.scale.x = m.scale.y = 2*cylinder.radius; m.scale.z = cylinder.length;
            break;
          }
          case urdf::Geometry::SPHERE:
            m.type = Marker::SPHERE;
            m.scale.x = m.scale.y = m.scale.z = 2*static_cast<const urdf::Sphere&>(shape).radius;
            break;
          default:
            throw std::invalid_argument("unsupported collision geometry for "+name);
        }
        m.color.a = 0.35f;
        const auto &origin = collision->origin;
        const auto &q = origin.rotation;
        Pose offset = Pose::Identity();
        offset.linear() = Eigen::Quaterniond(q.w, q.x, q.y, q.z).toRotationMatrix();
        offset.translation() << origin.position.x, origin.position.y, origin.position.z;
        collision_links_.push_back(name);
        collision_markers_.push_back(std::move(m));
        collision_origins_.push_back(offset);
      }
    }
  }

  void append_model_and_fence(MarkerArray &msg, const State &s) {
    const auto poses = geo_->linkPoses(s, collision_links_);
    // The world-frame envelope is the frozen workspace_geofence_m. Raise its
    // floor to the top of the model's table plus the required 20 mm clearance.
    double floor = 0.02;
    for (size_t i = 0; i < poses.size(); ++i) {
      auto m = collision_markers_[i];
      const Pose placement = poses[i] * collision_origins_[i];
      m.header.stamp = now();
      m.pose = ros_pose(placement);
      if (collision_links_[i] == "worktable" && m.type == Marker::CUBE) {
        Eigen::Vector3d half_sizes(m.scale.x/2, m.scale.y/2, m.scale.z/2);
        const double top = placement.translation().z() +
            placement.linear().row(2).cwiseAbs().dot(half_sizes);
        floor = std::max(floor, top + 0.02);
      }
      msg.markers.push_back(std::move(m));
    }
    auto fence = marker("workspace_geofence", 0, Marker::LINE_LIST);
    fence.scale.x = 0.004;
    fence.color.r = 1; fence.color.g = 0.72f; fence.color.b = 0.05f;
    std::array<geometry_msgs::msg::Point, 8> corners;
    for (size_t i = 0; i < corners.size(); ++i) {
      corners[i].x = i & 1 ? 0.95 : -0.95;
      corners[i].y = i & 2 ? 0.95 : -0.95;
      corners[i].z = i & 4 ? 1.35 : floor;
    }
    for (size_t i = 0; i < corners.size(); ++i) {
      for (size_t axis : {1u, 2u, 4u}) {
        if (i & axis) continue;
        fence.points.push_back(corners[i]);
        fence.points.push_back(corners[i|axis]);
      }
    }
    msg.markers.push_back(std::move(fence));
  }
  void publish_scene(const State &s, const std::vector<SceneObject> &scene,
                     const std::array<std::vector<geometry_msgs::msg::Point>, 2> &paths,
                     bool collision_free) {
    auto msg = empty_scene();
    append_model_and_fence(msg, s);
    for (size_t i = 0; i < scene.size(); ++i) {
      const auto &o = scene[i];
      auto m = marker("objects", i, Marker::CUBE);
      m.pose = ros_pose(o.attached_arm.empty() ? o.pose : geo_->fk(o.attached_arm, s) * o.pose);
      m.scale.x = o.size.x(); m.scale.y = o.size.y(); m.scale.z = o.size.z();
      msg.markers.push_back(std::move(m));
    }
    for (size_t side = 0; side < arms.size(); ++side) {
      if (!geo_->hasArm(arms[side])) continue;
      auto m = marker(arms[side]+"_tcp", 0, Marker::SPHERE);
      m.pose = ros_pose(geo_->fk(arms[side], s));
      m.scale.x = m.scale.y = m.scale.z = 0.035;
      m.color.g = collision_free ? 0.9f : 0.05f;
      m.color.r = collision_free ? 0.2f : 1.0f;
      msg.markers.push_back(m);
      if (paths[side].size() > 1) {
        auto line = marker(arms[side]+"_trajectory", 0, Marker::LINE_STRIP);
        line.scale.x = 0.006;
        line.points = paths[side];
        msg.markers.push_back(std::move(line));
      }
    }
    markers_->publish(msg);
  }

  void solve(const Solve::Request &req, Solve::Response &res) {
    try {
      require(active_, "geometry inactive");
      require(geo_->hasArm(req.arm_id) && req.target_pose.header.frame_id == "world",
              "unknown arm or target frame");
      std::vector<size_t> indices;
      if (!req.seed_q.empty()) {
        require(req.seed_q.size() == 7 && std::all_of(req.seed_q.begin(), req.seed_q.end(),
                [](double v){ return std::isfinite(v); }), "invalid seed_q");
        const size_t start = req.arm_id == "left" ? 0 : 7;
        for (size_t j = 0; j < 7; ++j) indices.push_back(start+j);
      }
      auto s = initial_state(indices, req.seed_q);
      auto scene = parse_objects(req.scene_objects, *geo_, s);
      auto solution = geo_->ik(req.arm_id, eigen_pose(req.target_pose.pose), s,
                               req.nullspace_q7_candidates, scene);
      res.success = solution.success;
      res.min_distance_m = solution.distance;
      res.message = solution.success ? "solved" : "no collision-free IK solution";
      if (solution.success) {
        res.solution_q = solution.solution;
        (req.arm_id == "left" ? s.left : s.right) = solution.solution;
        publish_scene(s, scene, {}, true);
      }
    } catch (const std::exception &e) {
      res.success = false;
      res.min_distance_m = -1;
      res.message = e.what();
    }
  }

  void check_batch(const Batch::Request &req, Batch::Response &res) {
    const auto start = Clock::now();
    res.first_collision_sample = -1;
    try {
      require(active_, "geometry inactive");
      const auto &tr = req.trajectory;
      require(req.joint_names.empty() || tr.joint_names.empty() || req.joint_names == tr.joint_names,
              "joint name arrays disagree");
      auto indices = layout(req.arm_id, tr.joint_names.empty() ? req.joint_names : tr.joint_names);
      auto grid = make_grid(tr, indices.size(), req.check_dt);
      auto s = initial_state(indices, tr.points.front().positions);
      auto objects = parse_objects(req.scene_objects, *geo_, s);
      std::array<std::vector<geometry_msgs::msg::Point>, 2> paths;
      int32_t sample = 0;
      res.min_distance_m = std::numeric_limits<double>::infinity();
      auto inspect = [&](bool waypoint) {
        auto result = geo_->inspect(s, objects, req.allowed_contact_pairs);
        require(std::isfinite(result.distance), "non-finite collision distance");
        res.min_distance_m = std::min(res.min_distance_m, result.distance);
        res.collision_free = result.collisionFree();
        if (!res.collision_free) {
          res.first_collision_sample = sample;
          res.first_collision_pair = result.first+":"+result.second;
        }
        if (waypoint || !res.collision_free) {
          for (size_t side = 0; side < arms.size(); ++side) {
            if (geo_->hasArm(arms[side]))
              paths[side].push_back(ros_pose(geo_->fk(arms[side], s)).position);
          }
        }
        ++sample;
      };
      inspect(true);
      for (size_t k = 0; k < grid.steps.size() && res.collision_free; ++k) {
        const auto &a = tr.points[k], &b = tr.points[k+1];
        const double segment_s = (grid.times[k+1]-grid.times[k]) * 1e-9;
        for (size_t n = 1; n <= grid.steps[k] && res.collision_free; ++n) {
          const bool endpoint = n == grid.steps[k];
          const double u = static_cast<double>(n) / grid.steps[k];
          for (size_t j = 0; j < indices.size(); ++j) {
            coordinate(s, indices[j]) = endpoint ? b.positions[j] : interpolate(a, b, j, u, segment_s);
          }
          inspect(endpoint);
        }
      }
      publish_scene(s, objects, paths, res.collision_free);
    } catch (const std::exception &e) {
      res.collision_free = false;
      res.min_distance_m = -1;
      res.first_collision_pair = std::string("invalid: ") + e.what();
    }
    res.compute_time_ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
  }

  bool active_{false};
  double max_age_{1};
  State measured_;
  std::array<std::optional<rclcpp::Time>, 16> stamps_{};
  std::unique_ptr<Geometry> geo_;
  std::vector<std::string> collision_links_;
  std::vector<Pose> collision_origins_;
  std::vector<Marker> collision_markers_;
  rclcpp::Subscription<JointState>::SharedPtr states_;
  rclcpp::Service<Batch>::SharedPtr batch_;
  rclcpp::Service<Solve>::SharedPtr solve_;
  rclcpp_lifecycle::LifecyclePublisher<MarkerArray>::SharedPtr markers_;
};
}  // namespace
}  // namespace dualarm_geometry_cpp

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<dualarm_geometry_cpp::GeometryNode>();
  rclcpp::spin(node->get_node_base_interface());
  rclcpp::shutdown();
  return 0;
}
