#include "geometry_impl.hpp"
#include "geometry_contact.hpp"
#include <map>
#include <sstream>

#include <pinocchio/algorithm/geometry.hpp>
#include <coal/distance.h>
#include <coal/shape/geometric_shapes.h>
#include <tinyxml2.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace dualarm_geometry_cpp {
namespace {
using Pair = std::pair<std::string, std::string>;
Pair ordered(const std::string& a, const std::string& b) { return std::minmax(a, b); }

template<class Body>
void position(Body& body, const Eigen::Matrix3d& rotation, const Eigen::Vector3d& translation) {
  if (body.generation && body.placement.getRotation() == rotation &&
      body.placement.getTranslation() == translation) return;
  ++body.generation;
  body.placement = coal::Transform3s(rotation, translation);
  const auto& local = body.shape->aabb_local;
  const Eigen::Vector3d center = rotation * local.center() + translation;
  const Eigen::Vector3d radius = rotation.cwiseAbs() * ((local.max_ - local.min_) * 0.5);
  body.bounds = coal::AABB(center - radius, center + radius);
}

bool fingertip(const std::string& name, const std::string& arm) {
  const auto prefix = arm + "_panda_";
  return name == prefix + "leftfinger" || name == prefix + "rightfinger";
}
}  // namespace

void Geometry::Impl::initializePairs(const std::string& srdf) {
  tinyxml2::XMLDocument doc;
  if (doc.LoadFile(srdf.c_str()) != tinyxml2::XML_SUCCESS)
    throw std::invalid_argument("Cannot read SRDF: " + srdf);
  auto* robot = doc.FirstChildElement("robot");
  if (!robot || !robot->Attribute("name", model.name.c_str()))
    throw std::invalid_argument("SRDF does not describe " + model.name);
  std::set<Pair> disabled;
  for (auto* pair = robot->FirstChildElement("disable_collisions"); pair;
       pair = pair->NextSiblingElement("disable_collisions")) {
    const char* first = pair->Attribute("link1");
    const char* second = pair->Attribute("link2");
    if (!first || !second || !model.existFrame(first) || !model.existFrame(second))
      throw std::invalid_argument("Unknown SRDF collision link");
    disabled.insert(ordered(first, second));
  }
  for (const auto& geom : meshes.geometryObjects) {
    const auto& link = model.frames.at(geom.parentFrame).name;
    const unsigned group = link.rfind("left_panda_", 0) == 0 ? left :
                           link.rfind("right_panda_", 0) == 0 ? right : fixture;
    if (!geom.geometry) throw std::runtime_error("Missing collision geometry on " + link);
    geom.geometry->computeLocalAABB();
    bodies.push_back({link, group,
                      group == fixture ? left | right | payload | free_box : fixture | left | right | free_box | payload,
                      geom.geometry, {}, {}});
  }
  for (size_t i = 0; i < bodies.size(); ++i) {
    for (size_t j = 0; j < i; ++j) {
      const auto& a = bodies[i];
      const auto& b = bodies[j];
      if ((a.group & b.mask) && (b.group & a.mask) && a.name != b.name &&
          !disabled.count(ordered(a.name, b.name)))
        static_pairs.emplace_back(j, i);
    }
  }
  if (static_pairs.empty()) throw std::invalid_argument("No active robot collision pairs");
}

void Geometry::Impl::updateBodies() {
  pinocchio::updateGeometryPlacements(model, *data, meshes, *geometry_data);
  for (size_t i = 0; i < bodies.size(); ++i) {
    const auto& t = geometry_data->oMg[i];
    position(bodies[i], t.rotation(), t.translation());
  }
}

Geometry::Impl::Scene& Geometry::Impl::prepare(const std::vector<SceneObject>& objects,
                                              const std::vector<std::string>& allowed) {
  auto same = [](const SceneObject& a, const SceneObject& b) {
    return a.id == b.id && a.attached_arm == b.attached_arm &&
           a.size == b.size && a.pose.matrix() == b.pose.matrix();
  };
  if (cached_scene && cached_scene->allowed == allowed && cached_scene->objects.size() == objects.size() &&
      std::equal(objects.begin(), objects.end(), cached_scene->objects.begin(), same)) return *cached_scene;
  auto scene = std::make_unique<Scene>();
  scene->objects = objects;
  scene->allowed = allowed;
  auto& boxes = scene->boxes;
  boxes.reserve(objects.size());
  std::set<std::string> ids;
  for (const auto& obj : objects) {
    if (obj.id.empty() || obj.id.find(':') != std::string::npos || model.existFrame(obj.id) ||
        !ids.insert(obj.id).second || !obj.size.allFinite() || (obj.size.array() <= 0).any() ||
        !obj.pose.matrix().allFinite() || !obj.pose.linear().isUnitary(1e-7) ||
        std::abs(obj.pose.linear().determinant()-1.) > 1e-7 ||
        !obj.pose.matrix().row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1)))
      throw std::invalid_argument("Invalid scene object: " + obj.id);
    const bool attached = !obj.attached_arm.empty();
    if (attached) arm(obj.attached_arm);
    auto shape = std::make_shared<coal::Box>(obj.size.x(), obj.size.y(), obj.size.z());
    shape->computeLocalAABB();
    boxes.push_back({obj.id, attached ? payload : free_box,
                     fixture | left | right | free_box | payload,
                     std::move(shape), {}, {}});
    if (!attached) position(boxes.back(), obj.pose.linear(), obj.pose.translation());
  }
  auto& rules = scene->rules;
  auto set_rule = [&](const std::string& base, const std::string& upper, Face face, bool required) {
    if (!ids.count(upper) || base == upper) throw std::invalid_argument("Invalid contact object: " + upper);
    auto [it, inserted] = rules.emplace(ordered(base, upper), Rule{face, required, base});
    if (!inserted) {
      if (it->second.face != face || it->second.base != base)
        throw std::invalid_argument("Contradictory contact rule for " + base + ":" + upper);
      it->second.required |= required;
    }
  };
  std::map<std::string, std::string> owners, transfers;
  auto set_hand = [&](const std::string& arm_name, const std::string& id, bool required) {
    arm(arm_name);
    for (const auto* end : {"leftfinger","rightfinger"})
      set_rule(arm_name + "_panda_" + end, id, Face::side, required);
  };
  for (const auto& obj : objects) if (!obj.attached_arm.empty()) {
    owners.emplace(obj.id, obj.attached_arm);
    set_hand(obj.attached_arm, obj.id, false);
  }
  std::vector<std::vector<std::string>> entries;
  for (const auto& line : allowed) {
    std::istringstream in(line);
    entries.emplace_back();
    auto& fields = entries.back();
    for (std::string field; std::getline(in, field, ':'); ) fields.push_back(field);
    if (line.empty() || line.back() == ':') throw std::invalid_argument("Invalid contact rule");
    if (fields.size() == 4 && fields[0] == "handover") {
      if (!owners.count(fields[3]) || owners.at(fields[3]) != fields[1] || fields[1] == fields[2])
        throw std::invalid_argument("Invalid handover ownership");
      set_hand(fields[2], fields[3], false);
      transfers.emplace(fields[3], fields[2]);
    }
  }
  for (const auto& f : entries) {
    if (f.size()==4 && f[0]=="handover") continue;
    if (f.size()==3 && (f[0]=="seat" || f[0]=="support")) {
      if (f[1]!="worktable" && !ids.count(f[1])) throw std::invalid_argument("Invalid support: "+f[1]);
      set_rule(f[1],f[2],Face::top,f[0]=="seat");
    } else if (f.size()==3 && f[0]=="grasp") {
      if (owners.count(f[2]) && owners.at(f[2]) != f[1] && transfers[f[2]] != f[1])
        throw std::invalid_argument("Invalid grasp ownership");
      set_hand(f[1],f[2],true);
    } else if (f.size()==2 || (f.size()==3 && (f[0]=="bearing" || f[0]=="seated_tip"))) {
      std::string tip=f[f.size()-2], id=f.back();
      if (f.size()==2 && ids.count(tip)) std::swap(tip,id);
      if (!model.existFrame(tip) || !(fingertip(tip,"left") || fingertip(tip,"right")))
        throw std::invalid_argument("Invalid contact link: "+tip);
      if (f.size()==2 && owners.count(id) && !fingertip(tip,owners.at(id)))
        throw std::invalid_argument("Invalid fingertip ownership");
      set_rule(tip,id,f.size()==2 ? Face::side : Face::underside,f[0]=="seated_tip");
    } else throw std::invalid_argument("Unknown contact rule");
  }
  auto body = [&](size_t i) -> const Body& { return i < bodies.size() ? bodies[i] : boxes[i-bodies.size()]; };
  auto stationary = [&](size_t i) {
    return i < bodies.size() ? meshes.geometryObjects[i].parentJoint == 0 : body(i).group == free_box;
  };
  auto append = [&](size_t i, size_t j) {
    const auto rule = rules.find(ordered(body(i).name,body(j).name));
    auto& pairs = stationary(i) && stationary(j) ? scene->fixed : scene->moving;
    pairs.push_back({i, j, rule == rules.end() ? nullptr : &rule->second});
  };
  for (const auto& p : static_pairs) append(p.first,p.second);
  for (size_t i = 0; i < boxes.size(); ++i) {
    for (size_t j = 0; j < bodies.size()+i; ++j) {
      if ((boxes[i].group & body(j).mask) && (body(j).group & boxes[i].mask)) append(j,bodies.size()+i);
    }
  }
  cached_scene = std::move(scene);
  return *cached_scene;
}

CollisionResult Geometry::Impl::distances(const std::vector<SceneObject>& objects,
                                          const std::vector<std::string>& allowed) {
  return distances(prepare(objects,allowed));
}

CollisionResult Geometry::Impl::distances(Scene& scene) {
  updateBodies();
  for (size_t i = 0; i < scene.objects.size(); ++i) {
    const auto& obj = scene.objects[i];
    if (!obj.attached_arm.empty()) {
      const Pose world = tcp(arm(obj.attached_arm))*obj.pose;
      position(scene.boxes[i],world.linear(),world.translation());
    }
  }
  CollisionResult best{std::numeric_limits<double>::infinity(), {}, {}};
  const coal::DistanceRequest request;
  auto record = [&](double distance,const Body& a,const Body& b,bool permitted=false) {
    if (distance < best.distance || (distance == best.distance && best.permitted_contact && !permitted))
      best = {distance,a.name,b.name,permitted};
  };
  auto body = [&](size_t i) -> const Body& { return i < bodies.size() ? bodies[i] : scene.boxes[i-bodies.size()]; };
  auto check = [&](CheckPair& pair) {
    const Body& a = body(pair.a);
    const Body& b = body(pair.b);
    if (pair.generation_a == a.generation && pair.generation_b == b.generation) {
      record(pair.distance,a,b,pair.permitted);
      return;
    }
    // Cache only an evaluated narrow-phase or exact contact result. A pair
    // pruned by the current best distance may still matter in a later sample.
    auto remember = [&](double distance, bool permitted = false) {
      pair.generation_a = a.generation;
      pair.generation_b = b.generation;
      pair.distance = distance;
      pair.permitted = permitted;
      record(distance,a,b,permitted);
    };
    const Rule* rule_ptr = pair.rule;
    const double bound = a.bounds.distance(b.bounds);
    if (rule_ptr && (rule_ptr->required || bound <= contact::eps)) {
      const Rule& rule = *rule_ptr;
      const bool a_base = a.name == rule.base;
      const Body& base = a_base ? a : b;
      const Body& upper = a_base ? b : a;
      const auto gap = rule.face == Face::top ? contact::seat(base,upper) :
                       contact::fingertip(base,upper,rule.face == Face::underside);
      const bool load_face = rule.face != Face::underside ||
          upper.placement.getRotation().col(2).head(2).norm() <= contact::eps;
      if (load_face && gap.footprint && std::abs(gap.normal) <= contact::eps) {
        remember(0.,true);
        return;
      }
      if (rule.required) {
        remember(gap.footprint ? std::min(0.,gap.normal) : 0.);
        return;
      }
    }
    if (bound > contact::eps && bound >= best.distance) return;
    coal::DistanceResult result;
    const double distance = coal::distance(a.shape.get(), a.placement, b.shape.get(), b.placement,
                                           request, result);
    if (!std::isfinite(distance)) throw std::runtime_error("Invalid Coal distance");
    // GJK can report zero inside its convergence tolerance even for disjoint
    // shapes. Every point of an enclosed shape lies inside its world AABB,
    // so a positive separating-axis gap is a certified lower distance bound.
    const double separation = std::max(
        (a.bounds.min_-b.bounds.max_).maxCoeff(), (b.bounds.min_-a.bounds.max_).maxCoeff());
    double measured = separation > contact::eps ? std::max(distance,separation) : distance;
    if (measured <= contact::eps && rule_ptr &&
        !rule_ptr->required && rule_ptr->face == Face::underside) {
      const bool a_finger = rule_ptr->base == a.name;
      const double proof = contact::bearingDistanceBound(a_finger ? a : b, a_finger ? b : a);
      if (proof > contact::eps) measured = proof;
    }
    remember(measured > 0 && measured <= contact::eps ? 0. : measured);
  };
  if (!scene.fixed_checked) {
    for (auto& p : scene.fixed) check(p);
    scene.fixed_clearance = best;
    scene.fixed_checked = true;
  } else best = scene.fixed_clearance;
  for (auto& p : scene.moving) check(p);
  return best;
}
double Geometry::interarmDistance(const State& state) const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!hasArm("right")) return std::numeric_limits<double>::infinity();
  impl_->place(state);
  impl_->updateBodies();
  return impl_->interarmPlaced();
}

double Geometry::Impl::interarmPlaced() {
  double best = std::numeric_limits<double>::infinity();
  const coal::DistanceRequest request;
  auto measure = [&](size_t i,size_t j) {
    const auto& a = bodies[i];
    const auto& b = bodies[j];
    const double bound = a.bounds.distance(b.bounds);
    if (bound > 0. && bound >= best) return;
    coal::DistanceResult result;
    const double d = coal::distance(a.shape.get(),a.placement,b.shape.get(),b.placement,request,result);
    if (!std::isfinite(d)) throw std::runtime_error("Non-finite inter-arm clearance");
    if (d < best) { best = d; closest_cross = {i,j}; }
  };
  // The preceding sample's closest pair often supplies the tightest initial
  // upper bound. Its actual distance is recomputed at the new placements.
  const auto previous = closest_cross;
  if (previous.first != previous.second) measure(previous.first,previous.second);
  for (size_t i=0; i<bodies.size(); ++i) {
    if (bodies[i].group != left) continue;
    for (size_t j=0; j<bodies.size(); ++j)
      if (bodies[j].group == right && std::make_pair(i,j) != previous) measure(i,j);
  }
  return best;
}

double Geometry::bearingGap(const State& state, const std::string& link, const SceneObject& obj) const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->place(state);
  if (!obj.size.allFinite() || (obj.size.array() <= 0).any() || !obj.pose.matrix().allFinite())
    throw std::invalid_argument("Invalid bearing target");
  auto it = std::find_if(impl_->bodies.begin(),impl_->bodies.end(),[&](const auto& b){return b.name==link;});
  if (it==impl_->bodies.end() || !(fingertip(link,"left") || fingertip(link,"right")))
    throw std::invalid_argument("Unknown fingertip: "+link);
  pinocchio::updateGeometryPlacements(impl_->model,*impl_->data,impl_->meshes,*impl_->geometry_data);
  const auto& t = impl_->geometry_data->oMg[std::distance(impl_->bodies.begin(),it)];
  position(*it,t.rotation(),t.translation());
  auto shape = std::make_shared<coal::Box>(obj.size.x(),obj.size.y(),obj.size.z());
  shape->computeLocalAABB();
  Impl::Body box{obj.id,Impl::free_box,0,shape,{},{}};
  const auto world = obj.attached_arm.empty() ? obj.pose : impl_->tcp(impl_->arm(obj.attached_arm))*obj.pose;
  position(box,world.linear(),world.translation());
  auto gap = contact::fingertip(*it,box,true);
  return gap.footprint ? gap.normal : std::numeric_limits<double>::infinity();
}

double Geometry::fingerOpening(double width) const {
  if (!std::isfinite(width) || width < 0 || width > 0.08)
    throw std::invalid_argument("Physical opening must be in [0, 0.08] m");
  const auto it = std::find_if(impl_->bodies.begin(),impl_->bodies.end(),
      [](const auto& b){return b.name == "left_panda_leftfinger";});
  if (it == impl_->bodies.end()) throw std::logic_error("Panda finger missing");
  return std::min(0.08, width - 2 * it->shape->aabb_local.min_.y());
}
}  // namespace dualarm_geometry_cpp
