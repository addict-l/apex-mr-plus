#include "dualarm_geometry_cpp/relay.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace dualarm_geometry_cpp;

void bindRelay(py::module_& m) {
  m.def("optimize_relay_pose", [](const Geometry& geo, const State& state,
      const std::string& giver, const std::string& object, const std::vector<SceneObject>& scene,
      const std::vector<std::string>& rules, const Eigen::Matrix4d& receiver_grip,
      const Eigen::Matrix4d& destination, const Eigen::Vector2d& x, const Eigen::Vector2d& y,
      const Eigen::Vector2d& yaw, double table_z, double pregrasp, bool first_bringup) {
    RelaySearch search{giver,object,state,scene,rules,Pose(receiver_grip),Pose(destination),
                       x,y,yaw,table_z,pregrasp,first_bringup};
    RelayPose value;
    {
      py::gil_scoped_release release;
      value = optimizeRelayPose(geo,search);
    }
    py::dict ret;
    ret["world_xyz"] = std::vector<double>{value.x,value.y,table_z};
    ret["yaw_rad"] = value.yaw;
    ret["joint_travel_rad"] = value.travel;
    ret["clearance_m"] = value.clearance;
    ret["manipulability"] = value.manipulability;
    ret["cost"] = value.cost;
    ret["evaluated"] = value.evaluated;
    ret["feasible"] = value.feasible;
    return ret;
  },py::arg("geometry"),py::arg("state"),py::arg("giver"),py::arg("object_id"),py::arg("scene"),
     py::arg("allowed"),py::arg("receiver_grip"),py::arg("destination"),py::arg("x_range"),
     py::arg("y_range"),py::arg("yaw_range"),py::arg("table_z"),py::arg("pregrasp"),
     py::arg("first_bringup"));
}
