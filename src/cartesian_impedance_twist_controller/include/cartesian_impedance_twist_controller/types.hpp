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

#ifndef CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__TYPES_HPP_
#define CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__TYPES_HPP_

#include "Eigen/Core"
#include "Eigen/Geometry"

namespace cartesian_impedance_twist_controller
{

/// The controller is written for 7-DoF arms (Franka FR3 / FER / FP3).
constexpr int kNumJoints = 7;

using Vector3d = Eigen::Vector3d;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using Vector7d = Eigen::Matrix<double, kNumJoints, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Matrix7d = Eigen::Matrix<double, kNumJoints, kNumJoints>;
/// Geometric Jacobian, rows = [linear (3); angular (3)], expressed in the base frame.
using Jacobian = Eigen::Matrix<double, 6, kNumJoints>;

/// Cartesian pose of the end effector expressed in the base frame.
struct Pose
{
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
};

}  // namespace cartesian_impedance_twist_controller

#endif  // CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__TYPES_HPP_
