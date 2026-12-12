#include "geometry_impl.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <iterator>
#include <stdexcept>

namespace dualarm_geometry_cpp {
namespace {
using Path = std::vector<JointArray>;
JointArray interpolate(const JointArray& a, const JointArray& b, double fraction) {
  if (fraction == 1.) return b;
  JointArray q;
  for (size_t j=0; j<q.size(); ++j) q[j] = a[j]+fraction*(b[j]-a[j]);
  return q;
}
double squaredDistance(const JointArray& a, const JointArray& b) {
  double d=0.;
  for (size_t j=0; j<a.size(); ++j) d += (a[j]-b[j])*(a[j]-b[j]);
  return d;
}
struct Vertex { JointArray q; size_t parent; };
using Tree = std::vector<Vertex>;
Path ancestry(const Tree& tree, size_t i) {
  Path path;
  while (true) {
    path.push_back(tree[i].q);
    if (!i) return path;
    i=tree[i].parent;
  }
}
}  // namespace

bool Geometry::Impl::insideMargins(const State& state, bool first_bringup) const {
  const double margin = first_bringup ? .08 : .05;
  for (size_t side=0; side<arms.size(); ++side) {
    if (!arms[side].enabled) continue;
    const auto& values = side == 0 ? state.left : state.right;
    for (size_t i=0; i<values.size(); ++i) {
      int j=model.joints[arms[side].joints[i]].idx_q();
      if (!std::isfinite(values[i]) || values[i] < model.lowerPositionLimit[j]+margin ||
          values[i] > model.upperPositionLimit[j]-margin) return false;
    }
  }
  return true;
}

bool Geometry::Impl::insideFence() const {
  for (const Arm& arm : arms) if (arm.enabled) {
    const auto& xyz = data->oMf[arm.tcp].translation();
    if (!(std::abs(xyz.x()) <= .95 && std::abs(xyz.y()) <= .95 && xyz.z() >= .42 && xyz.z() <= 1.35))
      return false;
  }
  return true;
}

bool Geometry::Impl::valid(const State& state, bool first_bringup, Scene& scene,
                           CollisionResult& clearance, std::string& error) {
  if (!insideMargins(state,first_bringup)) { error="Joint outside profile position margins"; return false; }
  place(state);
  if (!insideFence()) { error="TCP outside workcell fence"; return false; }
  clearance=distances(scene);
  if (!clearance.collisionFree()) {
    error="Collision "+clearance.first+":"+clearance.second+" at "+std::to_string(clearance.distance)+" m";
    return false;
  }
  return true;
}

BatchResult Geometry::checkTrajectoryBatch(const std::string& side, const State& state, const Path& samples,
                                         bool first_bringup, const std::vector<SceneObject>& objects,
                                         const std::vector<std::string>& allowed, bool measure_interarm) const {
  if (samples.empty()) throw std::invalid_argument("Empty trajectory sample batch");
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const auto& selected=impl_->arm(side);
  auto& scene=impl_->prepare(objects,allowed);
  State trial=state;
  auto& joints=side=="left" ? trial.left : trial.right;
  BatchResult result;
  const bool check_cross_arm = measure_interarm && hasArm("right");
  result.tcp_positions.reserve(samples.size());
  for (size_t i=0; i<samples.size(); ++i) {
    joints=samples[i];
    CollisionResult clearance;
    const bool valid = impl_->valid(trial,first_bringup,scene,clearance,result.error);
    if (!clearance.first.empty()) {
      // Include the first colliding frame in both clearance measurements.
      // A fence or joint failure returns before the narrow phase runs.
      result.min_distance = std::min(result.min_distance,clearance.distance);
      if (check_cross_arm)
        result.min_interarm_distance = std::min(result.min_interarm_distance,impl_->interarmPlaced());
    }
    if (!valid) {
      result.success=false;
      result.first_invalid=i;
      return result;
    }
    result.tcp_positions.push_back(impl_->data->oMf[selected.tcp].translation());
  }
  return result;
}

std::vector<JointArray> Geometry::planRoute(const std::string& side, const State& state,
     const JointArray& goal, bool first_bringup, const std::vector<SceneObject>& objects,
     const std::vector<std::string>& allowed, double resolution, bool force_rrt) const {
  if (!std::isfinite(resolution) || resolution<=0. || resolution>.045)
    throw std::invalid_argument("Edge resolution must be positive and at most 0.045 rad");
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const auto& arm=impl_->arm(side);
  State trial=state;
  auto& q=side=="left" ? trial.left : trial.right;
  const JointArray start=q;
  auto& scene=impl_->prepare(objects,allowed);
  CollisionResult clearance;
  std::string error;
  auto valid=[&](const JointArray& v) {
    q=v;
    return impl_->valid(trial,first_bringup,scene,clearance,error);
  };
  if (!valid(start) || !valid(goal)) return {};
  auto edge=[&](const JointArray& a,const JointArray& b) {
    double spread=0.;
    for (size_t j=0; j<a.size(); ++j) spread=std::max(spread,std::abs(a[j]-b[j]));
    const double count=std::max(1.,std::ceil(spread/resolution));
    if (count > std::numeric_limits<unsigned>::max()) throw std::invalid_argument("Edge resolution is too small");
    for (size_t tick=1;tick<=count;++tick)
      if (!valid(interpolate(a,b,tick/count))) return false;
    return true;
  };
  if (start == goal || (!force_rrt && edge(start,goal))) return {goal};
  std::mt19937 generator(419);
  std::uniform_real_distribution<double> uniform(0.,1.);
  std::normal_distribution<double> gaussian(0.,.65);
  Tree trees[2]{{{start,0}},{{goal,0}}};
  auto extend=[&](Tree& tree, const JointArray& target) -> std::pair<size_t,bool> {
    size_t closest=0;
    double minimum=squaredDistance(tree[0].q,target);
    for (size_t i=1;i<tree.size();++i) {
      const double d=squaredDistance(tree[i].q,target);
      if (d<minimum) { minimum=d; closest=i; }
    }
    const double length=std::sqrt(minimum);
    if (length==0.) return {closest,true};
    const double fraction=std::min(1.,.35/length);
    const auto next=interpolate(tree[closest].q,target,fraction);
    if (!edge(tree[closest].q,next)) return {tree.size(),false};
    tree.push_back({next,closest});
    return {tree.size()-1,fraction==1.};
  };
  const double margin=first_bringup ? .08 : .05;
  for (int iteration=0;iteration<650;++iteration) {
    Tree& a=trees[iteration%2];
    Tree& b=trees[1-iteration%2];
    JointArray query=b.back().q;
    if (iteration%5) for (size_t j=0;j<query.size();++j) {
      const int index=impl_->model.joints[arm.joints[j]].idx_q();
      const double lo=impl_->model.lowerPositionLimit[index]+margin;
      const double hi=impl_->model.upperPositionLimit[index]-margin;
      query[j]=iteration%3 ? std::clamp(start[j]+uniform(generator)*(goal[j]-start[j])+gaussian(generator),lo,hi) :
                             lo+uniform(generator)*(hi-lo);
    }
    const auto ia=extend(a,query).first;
    if (ia==a.size()) continue;
    while (true) {
      const auto [ib,connected]=extend(b,a[ia].q);
      if (ib==b.size()) break;
      if (connected) {
        Path path=ancestry(a,ia);
        std::reverse(path.begin(),path.end());
        Path tail=ancestry(b,ib);
        path.insert(path.end(),std::next(tail.begin()),tail.end());
        if (iteration%2) std::reverse(path.begin(),path.end());
        Path simplified;
        for (size_t i=0;i+1<path.size();) {
          size_t j=path.size()-1;
          while (j>i+1 && !edge(path[i],path[j])) --j;
          simplified.push_back(path[j]);
          i=j;
        }
        return simplified;
      }
    }
  }
  return {};
}
}  // namespace dualarm_geometry_cpp
