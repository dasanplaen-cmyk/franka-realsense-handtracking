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

#ifndef CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__KDL_ROBOT_MODEL_HPP_
#define CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__KDL_ROBOT_MODEL_HPP_

#include <memory>
#include <string>
#include <vector>

#include "cartesian_impedance_twist_controller/types.hpp"

namespace cartesian_impedance_twist_controller
{

/**
 * Kinematics and rigid-body dynamics of the arm, built from the URDF with KDL.
 *
 * Using the URDF (instead of the libfranka model) keeps the controller independent
 * of the hardware plugin: the very same code runs on the real robot, in Gazebo and
 * on mock hardware, and the controlled frame is exactly the TF frame `tip_link`.
 *
 * `update()` and the `compute*()` methods do not allocate and can be called from
 * the real-time loop once `init()` succeeded.
 */
class KdlRobotModel
{
public:
  KdlRobotModel();
  ~KdlRobotModel();

  /**
   * Build the chain base_link -> tip_link. It must contain exactly 7 moving joints.
   * @param gravity Gravity vector expressed in the base frame [m/s^2].
   * @return false on failure, `error` then holds a human readable reason.
   */
  bool init(
    const std::string & urdf_xml, const std::string & base_link, const std::string & tip_link,
    const Eigen::Vector3d & gravity, std::string & error);

  bool initialized() const {return initialized_;}

  /// Names of the 7 moving joints, ordered from base to tip.
  const std::vector<std::string> & jointNames() const {return joint_names_;}
  const Vector7d & lowerLimits() const {return lower_limits_;}
  const Vector7d & upperLimits() const {return upper_limits_;}
  const Vector7d & velocityLimits() const {return velocity_limits_;}
  const Vector7d & effortLimits() const {return effort_limits_;}

  /// Forward kinematics and Jacobian for the joint positions `q`.
  bool update(const Vector7d & q);
  const Pose & pose() const {return pose_;}
  const Jacobian & jacobian() const {return jacobian_;}

  /// Coriolis/centrifugal torques C(q, dq) dq.
  bool computeCoriolis(const Vector7d & q, const Vector7d & dq, Vector7d & coriolis);
  /// Gravity torques g(q).
  bool computeGravity(const Vector7d & q, Vector7d & gravity);
  /// Joint-space inertia matrix M(q).
  bool computeMassMatrix(const Vector7d & q, Matrix7d & mass);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  bool initialized_{false};
  std::vector<std::string> joint_names_;
  Vector7d lower_limits_{Vector7d::Constant(-1e9)};
  Vector7d upper_limits_{Vector7d::Constant(1e9)};
  Vector7d velocity_limits_{Vector7d::Constant(2.0)};
  Vector7d effort_limits_{Vector7d::Constant(10.0)};
  Pose pose_;
  Jacobian jacobian_{Jacobian::Zero()};
};

}  // namespace cartesian_impedance_twist_controller

#endif  // CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__KDL_ROBOT_MODEL_HPP_
