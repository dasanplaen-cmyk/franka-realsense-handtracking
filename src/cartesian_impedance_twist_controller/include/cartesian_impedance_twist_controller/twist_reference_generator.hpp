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

#ifndef CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__TWIST_REFERENCE_GENERATOR_HPP_
#define CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__TWIST_REFERENCE_GENERATOR_HPP_

#include <algorithm>

#include "cartesian_impedance_twist_controller/math_utils.hpp"
#include "cartesian_impedance_twist_controller/types.hpp"

namespace cartesian_impedance_twist_controller
{

struct TwistReferenceConfig
{
  /// Limits applied to the commanded twist.
  double max_linear_velocity{0.25};      // [m/s]
  double max_angular_velocity{0.8};      // [rad/s]
  /// Slew-rate limits: the reference twist never changes faster than this.
  double max_linear_acceleration{1.5};   // [m/s^2]
  double max_angular_acceleration{4.0};  // [rad/s^2]
  /// Commands older than this are replaced by a zero twist (watchdog).
  double command_timeout{0.2};           // [s]
  /// Maximum distance the reference may run ahead of the measured pose ("leash").
  /// It bounds the energy stored in the virtual spring when the robot is blocked.
  double max_position_lead{0.06};        // [m]
  double max_orientation_lead{0.3};      // [rad]
  /// Axis aligned box (base frame) the reference position is kept in.
  Eigen::Vector3d workspace_min{-10.0, -10.0, -10.0};
  Eigen::Vector3d workspace_max{10.0, 10.0, 10.0};
};

/**
 * Turns a stream of twist commands into a smooth Cartesian reference pose.
 *
 * Every cycle the commanded twist is (1) dropped when it is stale, (2) limited in
 * magnitude, (3) slew-rate limited so the reference has bounded acceleration,
 * (4) integrated into the reference pose, which is finally (5) kept inside the
 * workspace box and (6) within a bounded distance of the measured pose.
 *
 * Plain Eigen, no allocation: safe to call from a real-time loop.
 */
class TwistReferenceGenerator
{
public:
  void setConfig(const TwistReferenceConfig & config) {config_ = config;}
  const TwistReferenceConfig & config() const {return config_;}

  /// Restart from the given pose with zero velocity.
  void reset(const Pose & pose)
  {
    reference_ = pose;
    reference_.orientation.normalize();
    twist_.setZero();
    command_timed_out_ = true;
    position_leash_active_ = false;
    orientation_leash_active_ = false;
    workspace_limit_active_ = false;
  }

  /**
   * Advance the reference by one control cycle.
   *
   * @param commanded_twist Desired twist [v; w] of the reference, base frame.
   * @param command_age Time elapsed since that command was received [s].
   * @param measured Measured end-effector pose (base frame).
   * @param dt Control period [s].
   */
  void update(
    const Vector6d & commanded_twist, double command_age, const Pose & measured, double dt)
  {
    if (!(dt > 0.0)) {
      return;
    }

    // 1. Watchdog: stale or invalid commands mean "stop".
    command_timed_out_ = !(command_age <= config_.command_timeout) ||
      !commanded_twist.allFinite();
    Eigen::Vector3d linear_target = Eigen::Vector3d::Zero();
    Eigen::Vector3d angular_target = Eigen::Vector3d::Zero();
    if (!command_timed_out_) {
      // 2. Velocity limits.
      linear_target = clampNorm(commanded_twist.head<3>(), config_.max_linear_velocity);
      angular_target = clampNorm(commanded_twist.tail<3>(), config_.max_angular_velocity);
    }

    // 3. Acceleration limits (also used to ramp down to zero on timeout).
    Eigen::Vector3d linear = twist_.head<3>();
    Eigen::Vector3d angular = twist_.tail<3>();
    linear += clampNorm(linear_target - linear, config_.max_linear_acceleration * dt);
    angular += clampNorm(angular_target - angular, config_.max_angular_acceleration * dt);

    // 4. Integrate.
    const Eigen::Vector3d previous_position = reference_.position;
    reference_.position += linear * dt;
    reference_.orientation = integrateRotation(reference_.orientation, angular, dt);

    // 5. Workspace box. The box never pulls the reference: if it starts outside
    //    (e.g. the controller was activated there) it may only move back inside.
    workspace_limit_active_ = false;
    for (int i = 0; i < 3; ++i) {
      const double lower = std::min(config_.workspace_min[i], previous_position[i]);
      const double upper = std::max(config_.workspace_max[i], previous_position[i]);
      if (reference_.position[i] < lower) {
        reference_.position[i] = lower;
        linear[i] = std::max(linear[i], 0.0);
        workspace_limit_active_ = true;
      } else if (reference_.position[i] > upper) {
        reference_.position[i] = upper;
        linear[i] = std::min(linear[i], 0.0);
        workspace_limit_active_ = true;
      }
    }

    // 6. Leash: never let the reference run away from the real robot.
    const Eigen::Vector3d lead = reference_.position - measured.position;
    const double lead_norm = lead.norm();
    position_leash_active_ = lead_norm > config_.max_position_lead;
    if (position_leash_active_) {
      reference_.position = measured.position + lead * (config_.max_position_lead / lead_norm);
    }
    const Eigen::Vector3d rotation_lead =
      rotationVector(measured.orientation, reference_.orientation);
    const double rotation_lead_norm = rotation_lead.norm();
    orientation_leash_active_ = rotation_lead_norm > config_.max_orientation_lead;
    if (orientation_leash_active_) {
      reference_.orientation = (expMap(
          rotation_lead * (config_.max_orientation_lead / rotation_lead_norm)) *
        measured.orientation).normalized();
    }

    twist_.head<3>() = linear;
    twist_.tail<3>() = angular;
  }

  /// Current reference pose (base frame).
  const Pose & reference() const {return reference_;}
  /// Current (limited, smoothed) reference twist [v; w] (base frame).
  const Vector6d & twist() const {return twist_;}

  bool commandTimedOut() const {return command_timed_out_;}
  bool positionLeashActive() const {return position_leash_active_;}
  bool orientationLeashActive() const {return orientation_leash_active_;}
  bool workspaceLimitActive() const {return workspace_limit_active_;}

private:
  TwistReferenceConfig config_;
  Pose reference_;
  Vector6d twist_{Vector6d::Zero()};
  bool command_timed_out_{true};
  bool position_leash_active_{false};
  bool orientation_leash_active_{false};
  bool workspace_limit_active_{false};
};

}  // namespace cartesian_impedance_twist_controller

#endif  // CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__TWIST_REFERENCE_GENERATOR_HPP_
