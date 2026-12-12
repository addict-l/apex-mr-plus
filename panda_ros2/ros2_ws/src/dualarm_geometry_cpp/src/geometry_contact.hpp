#pragma once

#include <coal/BVH/BVH_model.h>
#include <coal/shape/geometric_shapes.h>
#include <limits>

namespace dualarm_geometry_cpp::contact {

// 1024 double-precision ulps at one metre cover rigid transform roundoff in
// this metre-scale workcell (2.28e-13 m). This is not a geometric clearance.
constexpr double eps = 1024 * std::numeric_limits<double>::epsilon();

struct Gap {
  double normal;
  bool footprint;
};

template<class Body>
Gap seat(const Body& base, const Body& upper) {
  const auto& r = base.placement.getRotation();
  const auto& s = upper.placement.getRotation();
  const Eigen::Vector3d d = upper.placement.getTranslation() - base.placement.getTranslation();
  const auto& a = static_cast<const coal::Box&>(*base.shape).halfSide;
  const auto& b = static_cast<const coal::Box&>(*upper.shape).halfSide;
  const double gap = upper.bounds.min_.z() - base.bounds.max_.z();
  // Only the horizontal top/bottom face pair can carry a vertical load.
  if (r.col(2).head(2).norm() > eps || s.col(2).head(2).norm() > eps)
    return {gap, false};
  // Separating-axis test on the oriented footprint rectangles. Strict overlap
  // along all four candidate axes excludes a single point or line of contact.
  for (const auto* orientation : {&r, &s}) {
    for (int k : {0,1}) {
      const Eigen::Vector3d axis = orientation->col(k);
      const double overlap = (r.transpose()*axis).cwiseAbs().dot(a) +
                             (s.transpose()*axis).cwiseAbs().dot(b) - std::abs(d.dot(axis));
      if (overlap <= eps) return {gap, false};
    }
  }
  return {gap, true};
}

template<class Body>
Gap fingertip(const Body& finger, const Body& box, bool from_below, double footprint_padding = 0.) {
  const auto* mesh = dynamic_cast<const coal::BVHModelBase*>(finger.shape.get());
  if (!mesh || !mesh->vertices) throw std::invalid_argument("Missing fingertip STL vertices");
  const auto& half = static_cast<const coal::Box&>(*box.shape).halfSide;
  // Express each actual mesh vertex in the workpiece frame; Y faces are the
  // opposed gripping surfaces, the lower Z face is the underside support.
  const auto relative = box.placement.inverseTimes(finger.placement);
  int axis = from_below ? 2 : 1;
  double sign = from_below ? -1. : (relative.getTranslation().y() >= 0 ? 1. : -1.);
  if (!from_below && sign*relative.getRotation()(1,1) < 1.-1e-10)
    return {-std::numeric_limits<double>::infinity(), false};
  if (from_below) {
    // Clip real finger triangles to the vertical prism over the bottom face.
    // A slanted fingertip outside the footprint may extend above its plane.
    double gap = std::numeric_limits<double>::infinity();
    for (const auto& triangle : *mesh->tri_indices) {
      std::vector<Eigen::Vector3d> polygon;
      for (int i = 0; i < 3; ++i) polygon.push_back(relative.transform(mesh->vertices->at(triangle[i])));
      for (int dim : {0,1}) for (double sign_xy : {-1.,1.}) {
        if (polygon.empty()) break;
        auto prev = polygon.back();
        std::vector<Eigen::Vector3d> clipped;
        for (const auto& point : polygon) {
          const double edge = half[dim] + footprint_padding;
          const double a = edge-sign_xy*prev[dim], b = edge-sign_xy*point[dim];
          if ((a < 0) != (b < 0)) clipped.push_back(prev + (a/(a-b))*(point-prev));
          if (b >= 0) clipped.push_back(point);
          prev = point;
        }
        polygon.swap(clipped);
      }
      for (const auto& point : polygon) gap = std::min(gap, -half.z()-point.z());
    }
    return {gap, std::isfinite(gap)};
  }
  double minimum = std::numeric_limits<double>::infinity();
  bool in_face = false;
  for (const auto& v : *mesh->vertices) {
    const Eigen::Vector3d p = relative.transform(v);
    const double gap = sign * p[axis] - half[axis];
    if (gap < minimum-eps) { minimum = gap; in_face = false; }
    if (gap <= minimum+eps && std::abs(p[(axis+1)%3]) < half[(axis+1)%3]-eps &&
                              std::abs(p[(axis+2)%3]) < half[(axis+2)%3]-eps)
      in_face = true;
  }
  return {minimum, in_face};
}

template<class Body>
double bearingDistanceBound(const Body& finger, const Body& box) {
  const auto gap = fingertip(finger, box, true);
  if (!gap.footprint) return 0.;
  // If the finger stays below a box expanded on every face by r, its
  // Euclidean distance to the original box is at least r. Clipping the
  // expanded XY footprint also checks inclined triangles near a beam edge.
  for (double r = gap.normal / 2.; r > eps; r *= 0.5) {
    const auto expanded = fingertip(finger, box, true, r);
    if (expanded.footprint && expanded.normal > r + eps) return r;
  }
  return 0.;
}
}  // namespace dualarm_geometry_cpp::contact
