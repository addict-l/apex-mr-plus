#include "dualarm_geometry_cpp/relay.hpp"

#include <coal/distance.h>
#include <coal/shape/geometric_shapes.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>

namespace dualarm_geometry_cpp {
namespace {
using Rules = std::vector<std::string>;
JointArray& joints(State& state, const std::string& arm) {
  return arm=="left" ? state.left : state.right;
}
double& finger(State& state, const std::string& arm) {
  return arm=="left" ? state.left_finger : state.right_finger;
}
Pose raised(Pose pose, double height) {
  pose.translation().z() += height;
  return pose;
}
// Yoshikawa's index for the 6x7 spatial Jacobian expressed at the Panda TCP.
double manipulability(const Geometry& geometry, const std::string& arm, const State& state) {
  std::vector<std::string> frames;
  for (int i=1; i<=7; ++i) frames.push_back(arm+"_panda_link"+std::to_string(i));
  const auto links = geometry.linkPoses(state,frames);
  const auto tcp = geometry.fk(arm,state).translation().eval();
  Eigen::Matrix<double,6,7> jacobian;
  for (int i=0; i<7; ++i) {
    const auto axis = links[i].linear().col(2);
    jacobian.col(i).head<3>() = axis.cross(tcp-links[i].translation());
    jacobian.col(i).tail<3>() = axis;
  }
  return std::sqrt(std::max(0.,(jacobian*jacobian.transpose()).determinant()));
}

class Trial {
 public:
  Trial(const Geometry& geometry, const RelaySearch& search, size_t index)
      : geo(geometry), spec(search), state(search.start), scene(search.scene), part(scene.at(index)),
        giver(spec.giver), taker(giver=="left" ? "right" : "left") {}

  std::string phase, detail;
  std::optional<RelayPose> evaluate(double x, double y, double yaw) {
    Pose centre = Pose::Identity();
    centre.translation() = Eigen::Vector3d(x,y,spec.table_z+part.size.z()/2);
    centre.linear() = Eigen::AngleAxisd(yaw,Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Pose drop = centre*part.pose.inverse();
    const Pose pickup = centre*spec.receiver_grip;
    const Pose end = spec.destination*spec.receiver_grip;
    const std::string support = "support:worktable:"+part.id;
    Rules rules = spec.allowed;
    rules.push_back(support);
    phase = "donor placement";
    for (double dz : {.095,.050,.025,.010,.004,0.})
      if (!move(giver,raised(drop,dz),rules)) return {};
    phase = "donor seating";
    Rules seat = spec.allowed;
    seat.push_back("seat:worktable:"+part.id);
    if (!geo.inspect(state,scene,seat).collisionFree()) return {};
    double dexterity = manipulability(geo,giver,state);
    if (!opening(giver,spec.pregrasp,seat)) return {};
    part.attached_arm.clear();
    part.pose = centre;
    Rules release = seat;
    addTips(release,giver);
    phase = "donor withdrawal";
    if (!move(giver,raised(drop,.095),release) || !segment(giver,Geometry::home(),seat)) return {};

    if (!opening(taker,spec.pregrasp,seat)) return {};
    phase = "receiver pickup";
    if (!move(taker,raised(pickup,.095),seat)) return {};
    Rules grasp = seat;
    addTips(grasp,taker);
    if (!move(taker,pickup,grasp)) return {};
    dexterity = std::min(dexterity,manipulability(geo,taker,state));
    if (!opening(taker,part.size.y(),grasp)) return {};
    grasp.push_back("grasp:"+taker+":"+part.id);
    if (!geo.inspect(state,scene,grasp).collisionFree()) return {};
    part.attached_arm = taker;
    part.pose = geo.fk(taker,state).inverse()*centre;
    phase = "receiver lift";
    for (double dz : {.004,.018,.095})
      if (!move(taker,raised(pickup,dz),rules)) return {};
    phase = "receiver delivery";
    // The final place also needs a feasible descent with the workpiece attached.
    for (double dz : {.095,.050,.025,.010,.004,0.})
      if (!move(taker,raised(end,dz),rules)) return {};
    if (!geo.inspect(state,scene,seat).collisionFree()) return {};
    const double cost = travel - 1.5*clearance - 2.*dexterity;
    return RelayPose{x,y,yaw,travel,clearance,dexterity,cost};
  }
 private:
  bool opening(const std::string& arm,double width,const Rules& rules) {
    double& q = finger(state,arm);
    const double start = q, end = geo.fingerOpening(width)/2;
    const int count = std::max(1,int(std::ceil(std::abs(end-start)/.002)));
    for (int i=0; i<=count; ++i) {
      q = i==count ? end : start+(end-start)*i/count;
      if (!geo.inspect(state,scene,rules).collisionFree()) return false;
      clearance = std::min(clearance,geo.interarmDistance(state));
    }
    return true;
  }
  void addTips(Rules& rules,const std::string& arm) const {
    rules.push_back(arm+"_panda_leftfinger:"+part.id);
    rules.push_back(arm+"_panda_rightfinger:"+part.id);
  }
  bool move(const std::string& side,const Pose& target,const Rules& rules) {
    const auto ik = geo.solveIkMultiSeed(side,target,state,spec.first_bringup,scene,rules);
    if (!ik.success) { detail = "IK"; return false; }
    return segment(side,ik.solution,rules);
  }
  bool segment(const std::string& side,const JointArray& goal,const Rules& rules) {
    const auto start = joints(state,side);
    double largest = 0., length = 0.;
    for (size_t j=0; j<goal.size(); ++j) {
      const double d = std::abs(goal[j]-start[j]);
      largest = std::max(largest,d);
      length += d;
    }
    const int count = std::max(1,int(std::ceil(largest/.055)));
    std::vector<JointArray> samples(count);
    for (int i=1; i<=count; ++i)
      for (size_t j=0; j<goal.size(); ++j)
        samples[i-1][j] = start[j]+(goal[j]-start[j])*double(i)/count;
    samples.back() = goal;
    const auto result = geo.checkTrajectoryBatch(side,state,samples,spec.first_bringup,scene,rules,true);
    if (!result.success) { detail = result.error; return false; }
    clearance = std::min(clearance,result.min_interarm_distance);
    if (scene.size()>1) {
      const coal::Box payload(part.size.x(),part.size.y(),part.size.z());
      for (const auto& other : scene) {
        if (other.id==part.id) continue;
        const coal::Box obstacle(other.size.x(),other.size.y(),other.size.z());
        State sample = state;
        for (const auto& q : samples) {
          joints(sample,side) = q;
          auto world = [&](const SceneObject& obj) -> Pose {
            return obj.attached_arm.empty() ? obj.pose : geo.fk(obj.attached_arm,sample)*obj.pose;
          };
          const Pose a = world(part), b = world(other);
          coal::DistanceResult measured;
          const double gap = coal::distance(&payload,coal::Transform3s(a.linear(),a.translation()),
              &obstacle,coal::Transform3s(b.linear(),b.translation()),coal::DistanceRequest(),measured);
          if (!std::isfinite(gap) || gap<=0.) return false;
          clearance = std::min(clearance,gap);
        }
      }
    }
    travel += length;
    joints(state,side) = goal;
    return true;
  }
  const Geometry& geo;
  const RelaySearch& spec;
  State state;
  std::vector<SceneObject> scene;
  SceneObject& part;
  const std::string giver,taker;
  double travel{}, clearance{std::numeric_limits<double>::infinity()};
};
}

RelayPose optimizeRelayPose(const Geometry& geometry, const RelaySearch& spec) {
  if (!geometry.hasArm("left") || !geometry.hasArm("right") ||
      (spec.giver!="left" && spec.giver!="right") || !std::isfinite(spec.table_z) ||
      !std::isfinite(spec.pregrasp) || spec.pregrasp<=0. || spec.pregrasp>.08)
    throw std::invalid_argument("Invalid tabletop relay configuration");
  for (const Pose& transform : {spec.receiver_grip,spec.destination})
    if (!transform.matrix().allFinite() || !transform.linear().isUnitary(1.e-8) ||
        std::abs(transform.linear().determinant()-1.)>1.e-8 ||
        !transform.matrix().row(3).isApprox(Eigen::RowVector4d(0.,0.,0.,1.)))
      throw std::invalid_argument("Invalid relay grasp or destination transform");
  for (const auto& bounds : {spec.x,spec.y,spec.yaw})
    if (!bounds.allFinite() || bounds[0]>bounds[1])
      throw std::invalid_argument("Invalid tabletop relay bounds");
  const auto object = std::find_if(spec.scene.begin(),spec.scene.end(),[&](const auto& o){
    return o.id==spec.object_id && o.attached_arm==spec.giver;
  });
  if (object==spec.scene.end()) throw std::invalid_argument("Relay requires the donor's measured payload");
  const size_t index = std::distance(spec.scene.begin(),object);
  std::optional<RelayPose> best;
  unsigned feasible = 0;
  std::string last_failure;
  std::set<std::tuple<double,double,double>> seen;
  auto attempt = [&](double x,double y,double yaw) {
    x = std::clamp(x,spec.x[0],spec.x[1]);
    y = std::clamp(y,spec.y[0],spec.y[1]);
    yaw = std::clamp(yaw,spec.yaw[0],spec.yaw[1]);
    if (!seen.emplace(x,y,yaw).second) return;
    Trial trial(geometry,spec,index);
    auto value = trial.evaluate(x,y,yaw);
    if (!value) last_failure = trial.phase+" "+trial.detail;
    if (value) {
      ++feasible;
      if (!best || value->cost<best->cost) best = value;
    }
  };
  for (double x : {spec.x.mean(),spec.x[0],spec.x[1]})
    for (double y : {spec.y.mean(),spec.y[0],spec.y[1]})
      for (double yaw : {spec.yaw.mean(),spec.yaw[0],spec.yaw[1]}) attempt(x,y,yaw);
  if (!best) throw std::runtime_error("No feasible tabletop relay pose in sampled zone ("+
                                      std::to_string(seen.size())+" candidates), last: "+last_failure);
  for (double scale : {.25,.125}) {
    const auto seed = *best;
    for (double sign : {-1.,1.}) {
      attempt(seed.x+sign*scale*(spec.x[1]-spec.x[0]),seed.y,seed.yaw);
      attempt(seed.x,seed.y+sign*scale*(spec.y[1]-spec.y[0]),seed.yaw);
      attempt(seed.x,seed.y,seed.yaw+sign*scale*(spec.yaw[1]-spec.yaw[0]));
    }
  }
  best->evaluated = seen.size();
  best->feasible = feasible;
  return *best;
}
}  // namespace dualarm_geometry_cpp
