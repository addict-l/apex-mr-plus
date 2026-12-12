#pragma once

#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace dualarm_geometry_cpp {

inline void require(bool valid, const std::string &why) {
  if (!valid) throw std::invalid_argument(why);
}

// Match joint_trajectory_controller's default spline interpolation: linear
// for positions, cubic for positions/velocities, quintic with accelerations.
inline double interpolate(const trajectory_msgs::msg::JointTrajectoryPoint &a,
                          const trajectory_msgs::msg::JointTrajectoryPoint &b,
                          size_t j, double u, double seconds) {
  const double p = a.positions[j], delta = b.positions[j] - p;
  if (a.velocities.empty()) return p + u * delta;
  const double v0 = seconds * a.velocities[j], v1 = seconds * b.velocities[j];
  if (a.accelerations.empty()) {
    return p + u * (v0 + u * ((3*delta - 2*v0 - v1) + u * (-2*delta + v0 + v1)));
  }
  const double a0 = seconds * seconds * a.accelerations[j];
  const double a1 = seconds * seconds * b.accelerations[j];
  const double c3 = 10*delta - 6*v0 - 4*v1 - 1.5*a0 + 0.5*a1;
  const double c4 = -15*delta + 8*v0 + 7*v1 + 1.5*a0 - a1;
  const double c5 = 6*delta - 3*v0 - 3*v1 - 0.5*a0 + 0.5*a1;
  return p + u * (v0 + u * (0.5*a0 + u * (c3 + u * (c4 + u*c5))));
}

inline int64_t time_ns(const trajectory_msgs::msg::JointTrajectoryPoint &point) {
  const auto &t = point.time_from_start;
  require(t.sec >= 0 && t.nanosec < 1000000000, "invalid time_from_start");
  return int64_t{t.sec} * 1000000000 + t.nanosec;
}

struct SampleGrid {
  std::vector<int64_t> times;
  std::vector<size_t> steps;
};

inline SampleGrid make_grid(const trajectory_msgs::msg::JointTrajectory &trajectory,
                            size_t dimensions, double dt) {
  require(!trajectory.points.empty(), "trajectory has no points");
  require(std::isfinite(dt) && dt >= 0, "invalid check_dt");
  const double interval = (dt == 0 ? 0.01 : std::min(0.01, dt)) * 1e9;
  require(interval >= 1, "check_dt below timestamp resolution");
  const auto &first = trajectory.points.front();
  require(time_ns(first) == 0, "trajectory requires initial state at time zero");
  require(first.accelerations.empty() || !first.velocities.empty(),
          "acceleration spline needs velocities");
  size_t total_samples = 1;
  SampleGrid grid;
  for (const auto &point : trajectory.points) {
    auto valid = [&](const std::vector<double> &values, bool expected) {
      return values.size() == (expected ? dimensions : 0) &&
          std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); });
    };
    require(valid(point.positions, true) && valid(point.velocities, !first.velocities.empty()) &&
            valid(point.accelerations, !first.accelerations.empty()) &&
            valid(point.effort, !first.effort.empty()), "invalid spline point dimensions or values");
    const auto t = time_ns(point);
    if (!grid.times.empty()) {
      require(t > grid.times.back(), "time_from_start must strictly increase");
      const double n = std::ceil((t - grid.times.back()) / interval);
      require(n <= 1000000 - total_samples, "trajectory exceeds one million collision samples");
      grid.steps.push_back(static_cast<size_t>(n));
      total_samples += static_cast<size_t>(n);
    }
    grid.times.push_back(t);
  }
  return grid;
}

}  // namespace dualarm_geometry_cpp
