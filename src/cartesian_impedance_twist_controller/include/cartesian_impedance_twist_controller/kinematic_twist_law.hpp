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

#ifndef CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__KINEMATIC_TWIST_LAW_HPP_
#define CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__KINEMATIC_TWIST_LAW_HPP_

#include <algorithm>
#include <cmath>

#include "Eigen/Cholesky"

#include "cartesian_impedance_twist_controller/math_utils.hpp"
#include "cartesian_impedance_twist_controller/types.hpp"

namespace cartesian_impedance_twist_controller
{

struct KinematicConfig
{
  /// Gain of the closed-loop inverse kinematics on the pose error [1/s].
  double gain{20.0};
  /// Damping of the least-squares inverse (singularity robustness).
  double pinv_damping{0.05};
  /// Gain pulling the joints to the posture reference in the null space [1/s].
  double nullspace_gain{1.0};
  Vector7d max_joint_velocity{Vector7d::Constant(2.0)};  // [rad/s]
  Vector7d joint_lower{Vector7d::Constant(-1e9)};
  Vector7d joint_upper{Vector7d::Constant(1e9)};
};

/**
 * Resolved-rate (differential IK) law used when the controller commands joint
 * positions instead of torques, i.e. with mock hardware for RViz-only simulation:
 *
 *   dq = J^# (v_ref + k (x_ref - x)) + (I - J^# J) k_n (q_n - q)
 *
 * It follows the same Cartesian reference as the impedance law but there is no
 * compliance. Returns the next joint position command.
 */
inline Vector7d computeJointPositionCommand(
  const KinematicConfig & config, const Vector7d & q, const Pose & pose, const Jacobian & jacobian,
  const Pose & reference, const Vector6d & reference_twist, const Vector7d & q_nullspace, double dt)
{
  Vector6d task_velocity = reference_twist;
  task_velocity.head<3>() += config.gain * (reference.position - pose.position);
  task_velocity.tail<3>() += config.gain * rotationVector(pose.orientation, reference.orientation);

  const Matrix6d jjt = jacobian * jacobian.transpose();

  // Task: damped least squares, robust close to singularities.
  Matrix6d damped = jjt;
  damped.diagonal().array() += config.pinv_damping * config.pinv_damping;
  Vector7d dq = jacobian.transpose() * damped.ldlt().solve(task_velocity);

  // Posture: projected with an (almost) exact inverse so that it does not leak
  // into the task and offset the end effector from the reference.
  Matrix6d regularized = jjt;
  regularized.diagonal().array() += 1e-6;
  const Vector7d posture_velocity = config.nullspace_gain * (q_nullspace - q);
  dq += posture_velocity -
    jacobian.transpose() * regularized.ldlt().solve(jacobian * posture_velocity);

  // Uniform scaling keeps the direction of motion when a joint would be too fast.
  double scale = 1.0;
  for (int i = 0; i < kNumJoints; ++i) {
    const double speed = std::abs(dq[i]);
    if (speed > config.max_joint_velocity[i] && speed > 0.0) {
      scale = std::min(scale, config.max_joint_velocity[i] / speed);
    }
  }

  Vector7d q_next = q + scale * dq * dt;
  for (int i = 0; i < kNumJoints; ++i) {
    q_next[i] = std::clamp(q_next[i], config.joint_lower[i], config.joint_upper[i]);
  }
  return q_next;
}

}  // namespace cartesian_impedance_twist_controller

#endif  // CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__KINEMATIC_TWIST_LAW_HPP_
