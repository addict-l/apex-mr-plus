#include "geometry_impl.hpp"

#include <pinocchio/parsers/urdf.hpp>
#include <stdexcept>

namespace dualarm_geometry_cpp {

Geometry::Impl::Impl(const std::string& urdf, const std::string& srdf,
                     const std::vector<std::string>& dirs) {
  pinocchio::urdf::buildModel(urdf, model);
  pinocchio::urdf::buildGeom(model, urdf, pinocchio::COLLISION, meshes, dirs);
  for (size_t index = 0; index < arms.size(); ++index) {
    const std::string prefix = index == 0 ? "left_panda_" : "right_panda_";
    auto& a = arms[index];
    if (!model.existFrame(prefix + "hand_tcp") && index == 1) continue;
    if (!model.existFrame(prefix + "hand_tcp")) throw std::invalid_argument("Missing " + prefix + "hand_tcp");
    a.enabled = true;
    a.tcp = model.getFrameId(prefix + "hand_tcp");
    auto joint = [&](const std::string& name) {
      if (!model.existJointName(prefix + name)) throw std::invalid_argument("Missing " + prefix + name);
      const auto id = model.getJointId(prefix + name);
      if (model.joints[id].nq() != 1) throw std::invalid_argument("Expected 1-DOF joint: " + prefix + name);
      return id;
    };
    for (size_t i = 0; i < a.joints.size(); ++i)
      a.joints[i] = joint("joint" + std::to_string(i + 1));
    for (size_t i = 0; i < a.fingers.size(); ++i)
      a.fingers[i] = model.joints[joint("finger_joint" + std::to_string(i + 1))].idx_q();
  }
  data = std::make_unique<pinocchio::Data>(model);
  geometry_data = std::make_unique<pinocchio::GeometryData>(meshes);
  q = Eigen::VectorXd::Zero(model.nq);
  initializePairs(srdf);
}
}  // namespace dualarm_geometry_cpp
