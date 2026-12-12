#include "geometry_impl.hpp"

#include <pinocchio/algorithm/frames.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dualarm_geometry_cpp {

Geometry::Geometry(const std::string& urdf, const std::string& srdf,
                   const std::vector<std::string>& dirs)
    : impl_(std::make_unique<Impl>(urdf, srdf, dirs)) {}
Geometry::~Geometry() = default;

bool Geometry::hasArm(const std::string& arm) const {
  return (arm == "left" && impl_->arms[0].enabled) || (arm == "right" && impl_->arms[1].enabled);
}

const Geometry::Impl::Arm& Geometry::Impl::arm(const std::string& name) const {
  if (name == "left" && arms[0].enabled) return arms[0];
  if (name == "right" && arms[1].enabled) return arms[1];
  throw std::invalid_argument("Unknown or inactive arm: " + name);
}

void Geometry::Impl::place(const State& state) {
  auto assign = [&](int index, double value) {
    if (!std::isfinite(value) || value < model.lowerPositionLimit[index] ||
        value > model.upperPositionLimit[index])
      throw std::invalid_argument("Joint position outside model limits at q[" + std::to_string(index) + "]");
    q[index] = value;
  };
  for (size_t side = 0; side < arms.size(); ++side) {
    const auto& a = arms[side];
    if (!a.enabled) continue;
    const auto& values = side == 0 ? state.left : state.right;
    for (size_t i = 0; i < values.size(); ++i) assign(model.joints[a.joints[i]].idx_q(), values[i]);
    for (const int finger : a.fingers) assign(finger, side == 0 ? state.left_finger : state.right_finger);
  }
  pinocchio::framesForwardKinematics(model, *data, q);
}

Pose Geometry::Impl::tcp(const Arm& selected) const {
  return Pose(data->oMf[selected.tcp].toHomogeneousMatrix());
}

Pose Geometry::fk(const std::string& side, const State& state) const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const auto& arm = impl_->arm(side);
  impl_->place(state);
  return impl_->tcp(arm);
}

std::vector<Pose> Geometry::linkPoses(const State& state, const std::vector<std::string>& links) const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->place(state);
  std::vector<Pose> poses;
  poses.reserve(links.size());
  for (const auto& name : links) {
    if (!impl_->model.existFrame(name, pinocchio::BODY))
      throw std::invalid_argument("Unknown body frame: " + name);
    const auto frame = impl_->model.getFrameId(name, pinocchio::BODY);
    poses.emplace_back(impl_->data->oMf[frame].toHomogeneousMatrix());
  }
  return poses;
}

CollisionResult Geometry::inspect(const State& state, const std::vector<SceneObject>& objects,
                                  const std::vector<std::string>& allowed) const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->place(state);
  return impl_->distances(objects, allowed);
}

namespace {
void validateTarget(const Pose& target) {
  if (!target.matrix().allFinite() || !target.linear().isUnitary(1e-7) ||
      std::abs(target.linear().determinant() - 1.) > 1e-7 ||
      !target.matrix().row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1)))
    throw std::invalid_argument("Invalid target pose");
}
}  // namespace

IkResult Geometry::Impl::ikSeed(const Arm& selected, const Pose& target, State& attempt,
                                JointArray& values, Scene& scene) {
  std::array<int,7> indices{};
  for (size_t i=0; i<indices.size(); ++i) indices[i]=model.joints[selected.joints[i]].idx_q();
  for (int iteration = 0; iteration < 180; ++iteration) {
    place(attempt);
    const Pose current = tcp(selected);
    const Eigen::AngleAxisd angle(target.linear() * current.linear().transpose());
    Eigen::Matrix<double, 6, 1> error;
    error.head<3>() = target.translation() - current.translation();
    error.tail<3>() = angle.axis() * angle.angle();
    // Precision seating and rigid grasp endpoints must close their actual
    // support planes, including the rotational displacement of box corners.
    if (error.head<3>().norm() < 1e-14 && error.tail<3>().norm() < 3e-14) {
      const auto clearance = distances(scene);
      if (clearance.collisionFree()) return {true, values, clearance.distance};
      break;
    }
    // All seven URDF revolutes rotate about local Z. Express the geometric
    // Jacobian at the TCP in world axes to match the two residuals above.
    Eigen::Matrix<double, 6, 7> jac;
    for (size_t i = 0; i < 7; ++i) {
      const auto& joint = data->oMi[selected.joints[i]];
      const Eigen::Vector3d axis = joint.rotation().col(2);
      jac.col(i).head<3>() = axis.cross(current.translation() - joint.translation());
      jac.col(i).tail<3>() = axis;
    }
    Eigen::Matrix<double, 6, 6> normal = jac * jac.transpose();
    normal.diagonal().array() += 1e-4;
    Eigen::Matrix<double, 7, 1> delta = jac.transpose() * normal.ldlt().solve(error);
    if (!delta.allFinite()) break;
    delta /= std::max(1., delta.cwiseAbs().maxCoeff() / 0.18);
    for (size_t i = 0; i < 7; ++i)
      values[i] = std::clamp(values[i] + delta[i], model.lowerPositionLimit[indices[i]],
                             model.upperPositionLimit[indices[i]]);
  }
  return {};
}

IkResult Geometry::ik(const std::string& side, const Pose& target, const State& state,
                      const std::vector<double>& candidates, const std::vector<SceneObject>& objects,
                      const std::vector<std::string>& allowed) const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  validateTarget(target);
  const auto& arm = impl_->arm(side);
  impl_->place(state);
  State attempt = state;
  auto& values = side == "left" ? attempt.left : attempt.right;
  const auto initial = values;
  std::vector<double> seeds{initial[6]};
  seeds.insert(seeds.end(), candidates.begin(), candidates.end());
  if (candidates.empty()) seeds.insert(seeds.end(), {-1.5, 0., 1.5});
  int indices[7];
  for (size_t i = 0; i < 7; ++i) indices[i] = impl_->model.joints[arm.joints[i]].idx_q();
  auto& scene = impl_->prepare(objects,allowed);
  for (const double seed : seeds) {
    if (!std::isfinite(seed)) throw std::invalid_argument("Nonfinite IK seed");
    if (seed < impl_->model.lowerPositionLimit[indices[6]] ||
        seed > impl_->model.upperPositionLimit[indices[6]]) continue;
    values = initial;
    values[6] = seed;
    auto result = impl_->ikSeed(arm, target, attempt, values, scene);
    if (result.success) return result;
  }
  return {};
}

IkResult Geometry::solveIkMultiSeed(const std::string& side, const Pose& target, const State& state,
                                    bool first_bringup, const std::vector<SceneObject>& objects,
                                    const std::vector<std::string>& allowed) const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  validateTarget(target);
  const auto& arm = impl_->arm(side);
  impl_->place(state);
  auto& scene = impl_->prepare(objects,allowed);
  State attempt = state;
  auto& q = side == "left" ? attempt.left : attempt.right;
  const auto initial = q;
  const std::array<std::pair<double,double>,7> seeds{{
    {0.,initial[6]}, {0.,-1.6}, {0.,1.6}, {.85,0.}, {-.85,0.}, {1.55,1.5}, {-1.55,-1.5}}};
  const double margin = first_bringup ? .08 : .05;
  for (const auto& seed : seeds) {
    q=initial;
    q[0] -= .35*seed.first;
    q[2] += seed.first;
    q[6] = seed.second;
    for (size_t i=0; i<q.size(); ++i) {
      const int j = impl_->model.joints[arm.joints[i]].idx_q();
      q[i] = std::clamp(q[i],impl_->model.lowerPositionLimit[j]+margin,
                        impl_->model.upperPositionLimit[j]-margin);
    }
    const auto result = impl_->ikSeed(arm,target,attempt,q,scene);
    if (result.success && impl_->insideMargins(attempt,first_bringup) && impl_->insideFence())
      return result;
  }
  return {};
}
}  // namespace dualarm_geometry_cpp
