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

#ifndef CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__CARTESIAN_IMPEDANCE_LAW_HPP_
#define CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__CARTESIAN_IMPEDANCE_LAW_HPP_

#include <algorithm>
#include <cmath>

#include "Eigen/Cholesky"

#include "cartesian_impedance_twist_controller/math_utils.hpp"
#include "cartesian_impedance_twist_controller/types.hpp"

namespace cartesian_impedance_twist_controller
{

struct ImpedanceConfig
{
  /// Cartesian stiffness, base frame axes: [N/m (x3), Nm/rad (x3)].
  Vector6d stiffness{(Vector6d() << 500.0, 500.0, 500.0, 25.0, 25.0, 25.0).finished()};
  /// Cartesian damping: [Ns/m (x3), Nms/rad (x3)].
  Vector6d damping{(Vector6d() << 44.7, 44.7, 44.7, 10.0, 10.0, 10.0).finished()};
  /// Gain on the reference twist used as velocity feed-forward of the damper (0..1).
  double velocity_feedforward{1.0};
  /// Joint-space posture spring acting only in the null space of the task.
  double nullspace_stiffness{5.0};       // [Nm/rad]
  double nullspace_damping{4.5};         // [Nms/rad]
  /// Saturation of the task wrench.
  double max_force{50.0};                // [N]
  double max_torque{12.0};               // [Nm]
  /// Regularisation of the pseudo inverse used for the null-space projector. Keep it
  /// small: a large value lets the posture spring leak into the task (pose offset).
  double pinv_damping{1e-3};
  /// Soft joint limits: a spring-damper pushes the joint back when it gets closer
  /// than `joint_limit_margin` to a limit.
  double joint_limit_margin{0.15};       // [rad]
  double joint_limit_stiffness{100.0};   // [Nm/rad]
  double joint_limit_damping{5.0};       // [Nms/rad]
  Vector7d joint_lower{Vector7d::Constant(-1e9)};
  Vector7d joint_upper{Vector7d::Constant(1e9)};
};

struct ImpedanceOutput
{
  /// Joint torques realising the impedance behaviour (model terms not included).
  Vector7d torque{Vector7d::Zero()};
  /// Task wrench [F; M] in the base frame (after saturation).
  Vector6d wrench{Vector6d::Zero()};
  /// Pose error [position; rotation vector] (reference - measured), base frame.
  Vector6d error{Vector6d::Zero()};
};

/// Damping that gives the requested damping ratio for a unit-mass system: D = 2*zeta*sqrt(K).
inline double dampingFromStiffness(double stiffness, double damping_ratio)
{
  return 2.0 * damping_ratio * std::sqrt(std::max(stiffness, 0.0));
}

/**
 * Cartesian impedance law
 *
 *   F   = K (x_ref - x) + D (ff * v_ref - J dq)
 *   tau = J^T F + N (k_n (q_n - q) - d_n dq) + tau_joint_limits
 *
 * with N = I - J^T (J^T)^+ the static null-space projector. Gravity and Coriolis
 * terms are added by the caller. Fixed-size Eigen only: real-time safe.
 */
inline ImpedanceOutput computeImpedanceTorque(
  const ImpedanceConfig & config, const Vector7d & q, const Vector7d & dq, const Pose & pose,
  const Jacobian & jacobian, const Pose & reference, const Vector6d & reference_twist,
  const Vector7d & q_nullspace)
{
  ImpedanceOutput out;

  // Task space spring-damper.
  out.error.head<3>() = reference.position - pose.position;
  out.error.tail<3>() = rotationVector(pose.orientation, reference.orientation);
  const Vector6d velocity_error = config.velocity_feedforward * reference_twist - jacobian * dq;
  out.wrench = config.stiffness.cwiseProduct(out.error) +
    config.damping.cwiseProduct(velocity_error);
  out.wrench.head<3>() = clampNorm(out.wrench.head<3>(), config.max_force);
  out.wrench.tail<3>() = clampNorm(out.wrench.tail<3>(), config.max_torque);
  out.torque = jacobian.transpose() * out.wrench;

  // Null-space posture control.
  if (config.nullspace_stiffness > 0.0 || config.nullspace_damping > 0.0) {
    Matrix6d jjt = jacobian * jacobian.transpose();
    jjt.diagonal().array() += config.pinv_damping * config.pinv_damping;
    const Vector7d posture_torque =
      config.nullspace_stiffness * (q_nullspace - q) - config.nullspace_damping * dq;
    // (J^T)^+ tau = (J J^T + lambda^2 I)^-1 J tau
    const Vector6d projected = jjt.ldlt().solve(jacobian * posture_torque);
    out.torque += posture_torque - jacobian.transpose() * projected;
  }

  // Soft joint limits.
  if (config.joint_limit_margin > 0.0 && config.joint_limit_stiffness > 0.0) {
    for (int i = 0; i < kNumJoints; ++i) {
      const double upper = config.joint_upper[i] - config.joint_limit_margin;
      const double lower = config.joint_lower[i] + config.joint_limit_margin;
      if (q[i] > upper) {
        out.torque[i] -= config.joint_limit_stiffness * (q[i] - upper);
        if (dq[i] > 0.0) {
          out.torque[i] -= config.joint_limit_damping * dq[i];
        }
      } else if (q[i] < lower) {
        out.torque[i] += config.joint_limit_stiffness * (lower - q[i]);
        if (dq[i] < 0.0) {
          out.torque[i] -= config.joint_limit_damping * dq[i];
        }
      }
    }
  }

  return out;
}

/**
 * Keeps the commanded torque continuous and inside the actuator limits.
 * (libfranka aborts the motion when the torque command jumps.)
 */
class TorqueSaturation
{
public:
  void configure(const Vector7d & max_torque, double max_torque_rate)
  {
    max_torque_ = max_torque;
    max_torque_rate_ = max_torque_rate;
  }

  void reset(const Vector7d & torque = Vector7d::Zero()) {previous_ = torque;}

  Vector7d apply(const Vector7d & desired, double dt)
  {
    const double max_step = max_torque_rate_ * dt;
    Vector7d out;
    for (int i = 0; i < kNumJoints; ++i) {
      double value = std::isfinite(desired[i]) ? desired[i] : 0.0;
      value = previous_[i] + std::clamp(value - previous_[i], -max_step, max_step);
      out[i] = std::clamp(value, -max_torque_[i], max_torque_[i]);
    }
    previous_ = out;
    return out;
  }

  const Vector7d & previous() const {return previous_;}

private:
  Vector7d max_torque_{Vector7d::Constant(10.0)};
  double max_torque_rate_{1000.0};  // [Nm/s]
  Vector7d previous_{Vector7d::Zero()};
};

}  // namespace cartesian_impedance_twist_controller

#endif  // CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__CARTESIAN_IMPEDANCE_LAW_HPP_
