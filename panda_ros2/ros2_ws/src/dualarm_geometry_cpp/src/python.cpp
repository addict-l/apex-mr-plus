#include "dualarm_geometry_cpp/geometry.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>

namespace py = pybind11;
using namespace dualarm_geometry_cpp;

void bindRelay(py::module_& m);

namespace {
Pose poseFromMatrix(const Eigen::Matrix4d& m) {
  const Eigen::Matrix3d rotation = m.topLeftCorner<3, 3>();
  if (!m.allFinite() || !m.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1)) ||
      !rotation.transpose().isApprox(rotation.inverse(), 1e-8) ||
      std::abs(rotation.determinant() - 1.0) > 1e-8) {
    throw std::invalid_argument("Expected a finite rigid transform");
  }
  return Pose(m);
}
}  // namespace

PYBIND11_MODULE(panda_geometry, m) {
  py::class_<State>(m, "State")
      .def(py::init<>())
      .def_readwrite("left", &State::left).def_readwrite("right", &State::right)
      .def_readwrite("left_finger", &State::left_finger)
      .def_readwrite("right_finger", &State::right_finger);
  py::class_<SceneObject>(m, "SceneObject")
      .def(py::init<>()).def_readwrite("id", &SceneObject::id)
      .def_readwrite("size", &SceneObject::size)
      .def_readwrite("attached_arm", &SceneObject::attached_arm)
      .def_property("pose",
          [](const SceneObject& o) -> Eigen::Matrix4d { return o.pose.matrix(); },
          [](SceneObject& o, const Eigen::Matrix4d& v) { o.pose = poseFromMatrix(v); });
  py::class_<CollisionResult>(m, "CollisionResult")
      .def_readonly("distance", &CollisionResult::distance)
      .def_readonly("first", &CollisionResult::first)
      .def_readonly("second", &CollisionResult::second)
      .def_property_readonly("collision_free", &CollisionResult::collisionFree);
  py::class_<IkResult>(m, "IkResult")
      .def_readonly("success", &IkResult::success)
      .def_readonly("solution", &IkResult::solution)
      .def_readonly("distance", &IkResult::distance);
  py::class_<BatchResult>(m, "BatchResult")
      .def_readonly("success", &BatchResult::success)
      .def_readonly("first_invalid", &BatchResult::first_invalid)
      .def_readonly("error", &BatchResult::error)
      .def_readonly("min_distance", &BatchResult::min_distance)
      .def_readonly("min_interarm_distance", &BatchResult::min_interarm_distance)
      .def_readonly("tcp_positions", &BatchResult::tcp_positions);
  py::class_<Geometry>(m, "Geometry")
      .def(py::init<const std::string&, const std::string&>())
      .def("solve_ik_multi_seed", [](const Geometry& g, const std::string& side,
          const Eigen::Matrix4d& target, const State& s, bool first,
          const std::vector<SceneObject>& objects, const std::vector<std::string>& allowed) {
        const State snapshot = s;
        const Pose pose = poseFromMatrix(target);
        py::gil_scoped_release release;
        return g.solveIkMultiSeed(side,pose,snapshot,first,objects,allowed);
      }, py::arg("arm"),py::arg("target"),py::arg("state"),py::arg("first_bringup"),
         py::arg("objects")=std::vector<SceneObject>{},py::arg("allowed")=std::vector<std::string>{})
      .def("plan_route", [](const Geometry& g, const std::string& side,const State& s,const JointArray& goal,
          bool first,const std::vector<SceneObject>& objects,const std::vector<std::string>& allowed,
          double resolution,bool force_rrt) {
        const State snapshot = s;
        py::gil_scoped_release release;
        return g.planRoute(side,snapshot,goal,first,objects,allowed,resolution,force_rrt);
      }, py::arg("arm"),py::arg("state"),py::arg("goal"),
           py::arg("first_bringup"),py::arg("objects")=std::vector<SceneObject>{},
           py::arg("allowed")=std::vector<std::string>{},py::arg("resolution")=.045,
           py::arg("force_rrt")=false)
      .def("check_trajectory_batch", [](const Geometry& g, const std::string& side,const State& s,
          const std::vector<JointArray>& samples,bool first,const std::vector<SceneObject>& objects,
          const std::vector<std::string>& allowed,bool measure_interarm) {
        const State snapshot = s;
        py::gil_scoped_release release;
        return g.checkTrajectoryBatch(side,snapshot,samples,first,objects,allowed,measure_interarm);
      },
           py::arg("arm"),py::arg("state"),py::arg("samples"),py::arg("first_bringup"),
           py::arg("objects")=std::vector<SceneObject>{},py::arg("allowed")=std::vector<std::string>{},
           py::arg("measure_interarm")=true)
      .def("interarm_distance", &Geometry::interarmDistance)
      .def("bearing_gap", &Geometry::bearingGap)
      .def("finger_opening", &Geometry::fingerOpening)
      .def("fk", [](const Geometry& g, const std::string& arm, const State& s)
                    -> Eigen::Matrix4d { return g.fk(arm, s).matrix(); })
      .def("inspect", &Geometry::inspect, py::arg("state"),
           py::arg("objects") = std::vector<SceneObject>{},
           py::arg("allowed") = std::vector<std::string>{})
      .def("ik", [](const Geometry& g, const std::string& arm,
                    const Eigen::Matrix4d& target, const State& s,
                    const std::vector<double>& candidates,
                    const std::vector<SceneObject>& objects,
                    const std::vector<std::string>& allowed) {
          return g.ik(arm, poseFromMatrix(target), s, candidates, objects, allowed);
      }, py::arg("arm"), py::arg("target"), py::arg("state"),
         py::arg("q7_candidates") = std::vector<double>{},
         py::arg("objects") = std::vector<SceneObject>{},
         py::arg("allowed") = std::vector<std::string>{});
  bindRelay(m);
}
