// Copyright 2026 Bravo Robots
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__MATH_UTILS_HPP_
#define CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__MATH_UTILS_HPP_

#include <cmath>

#include "cartesian_impedance_twist_controller/types.hpp"

namespace cartesian_impedance_twist_controller
{

/// Scale `v` down so that its norm does not exceed `max_norm` (direction is kept).
inline Eigen::Vector3d clampNorm(const Eigen::Vector3d & v, double max_norm)
{
  if (!(max_norm > 0.0)) {
    return Eigen::Vector3d::Zero();
  }
  const double norm = v.norm();
  if (norm > max_norm) {
    return v * (max_norm / norm);
  }
  return v;
}

/**
 * Rotation vector r (axis * angle, expressed in the base frame) such that
 * Exp(r) * from == to. The shortest rotation is always returned.
 */
inline Eigen::Vector3d rotationVector(
  const Eigen::Quaterniond & from, const Eigen::Quaterniond & to)
{
  Eigen::Quaterniond delta = to * from.conjugate();
  if (delta.w() < 0.0) {
    delta.coeffs() = -delta.coeffs();
  }
  const double vec_norm = delta.vec().norm();
  if (vec_norm < 1e-9) {
    return 2.0 * delta.vec();
  }
  const double angle = 2.0 * std::atan2(vec_norm, delta.w());
  return delta.vec() * (angle / vec_norm);
}

/// Quaternion for the rotation vector r (axis * angle).
inline Eigen::Quaterniond expMap(const Eigen::Vector3d & r)
{
  const double angle = r.norm();
  if (angle < 1e-12) {
    return Eigen::Quaterniond(1.0, 0.5 * r.x(), 0.5 * r.y(), 0.5 * r.z()).normalized();
  }
  return Eigen::Quaterniond(Eigen::AngleAxisd(angle, r / angle));
}

/// Integrate an angular velocity given in the base frame: q_new = Exp(omega * dt) * q.
inline Eigen::Quaterniond integrateRotation(
  const Eigen::Quaterniond & q, const Eigen::Vector3d & omega, double dt)
{
  return (expMap(omega * dt) * q).normalized();
}

/// First order low-pass coefficient for a given cutoff [Hz] and sample time [s].
inline double lowPassAlpha(double cutoff_hz, double dt)
{
  if (!(cutoff_hz > 0.0) || !(dt > 0.0)) {
    return 1.0;
  }
  const double tau = 1.0 / (2.0 * M_PI * cutoff_hz);
  return dt / (dt + tau);
}

}  // namespace cartesian_impedance_twist_controller

#endif  // CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__MATH_UTILS_HPP_
