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

#ifndef CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__CONTROL_CORE_HPP_
#define CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__CONTROL_CORE_HPP_

#include "cartesian_impedance_twist_controller/cartesian_impedance_law.hpp"
#include "cartesian_impedance_twist_controller/kdl_robot_model.hpp"
#include "cartesian_impedance_twist_controller/kinematic_twist_law.hpp"
#include "cartesian_impedance_twist_controller/math_utils.hpp"
#include "cartesian_impedance_twist_controller/twist_reference_generator.hpp"
#include "cartesian_impedance_twist_controller/types.hpp"

namespace cartesian_impedance_twist_controller
{

/**
 * One control cycle of the controller, free of any ROS / ros2_control type:
 *
 *   twist command -> reference pose -> impedance law -> joint torques
 *
 * The ros2_control plugin only moves data between the hardware interfaces, the
 * topics and this class, so the complete behaviour can be unit tested in a
 * closed-loop simulation (see test/test_closed_loop.cpp).
 */
class ControlCore
{
public:
  struct Options
  {
    bool compensate_coriolis{true};
    bool compensate_gravity{false};
    /// Cutoff of the low-pass filter on the measured joint velocities, 0 disables it. [Hz]
    double velocity_filter_cutoff{100.0};
  };

  KdlRobotModel & model() {return model_;}
  const KdlRobotModel & model() const {return model_;}
  TwistReferenceGenerator & reference() {return reference_;}
  const TwistReferenceGenerator & reference() const {return reference_;}
  ImpedanceConfig & impedance() {return impedance_;}
  KinematicConfig & kinematic() {return kinematic_;}
  TorqueSaturation & torqueSaturation() {return torque_saturation_;}
  Options & options() {return options_;}

  /// (Re)start from the measured state: the reference is the current pose, at rest.
  bool start(const Vector7d & q, const Vector7d & dq)
  {
    if (!model_.update(q)) {
      return false;
    }
    reference_.reset(model_.pose());
    dq_filtered_ = dq;
    q_command_ = q;
    q_nullspace_ = q;
    torque_saturation_.reset();
    wrench_.setZero();
    return true;
  }

  /// Posture the redundant degree of freedom is pulled to (default: posture at start()).
  void setNullspaceReference(const Vector7d & q) {q_nullspace_ = q;}
  const Vector7d & nullspaceReference() const {return q_nullspace_;}

  /**
   * Torque mode: Cartesian impedance around the twist-driven reference.
   *
   * @param q, dq Measured joint positions / velocities.
   * @param twist Commanded twist [v; w].
   * @param twist_in_ee_frame Twist is expressed in the end-effector frame (else base frame).
   * @param command_age Time since the twist command was received [s].
   * @param dt Control period [s].
   * @param[out] torque Joint torque command (rate and magnitude limited).
   */
  bool updateEffort(
    const Vector7d & q, const Vector7d & dq, const Vector6d & twist, bool twist_in_ee_frame,
    double command_age, double dt, Vector7d & torque)
  {
    dq_filtered_ += lowPassAlpha(options_.velocity_filter_cutoff, dt) * (dq - dq_filtered_);
    if (!model_.update(q)) {
      torque = rampDown(dt);
      return false;
    }
    reference_.update(toBaseFrame(twist, twist_in_ee_frame), command_age, model_.pose(), dt);

    const ImpedanceOutput out = computeImpedanceTorque(
      impedance_, q, dq_filtered_, model_.pose(), model_.jacobian(), reference_.reference(),
      reference_.twist(), q_nullspace_);
    wrench_ = out.wrench;

    Vector7d desired = out.torque;
    Vector7d model_torque;
    if (options_.compensate_coriolis && model_.computeCoriolis(q, dq_filtered_, model_torque)) {
      desired += model_torque;
    }
    if (options_.compensate_gravity && model_.computeGravity(q, model_torque)) {
      desired += model_torque;
    }
    torque = torque_saturation_.apply(desired, dt);
    return true;
  }

  /**
   * Position mode (mock hardware): follow the same reference kinematically.
   * @param[out] q_command Next joint position command.
   */
  bool updatePosition(
    const Vector6d & twist, bool twist_in_ee_frame, double command_age, double dt,
    Vector7d & q_command)
  {
    if (!model_.update(q_command_)) {
      q_command = q_command_;
      return false;
    }
    reference_.update(toBaseFrame(twist, twist_in_ee_frame), command_age, model_.pose(), dt);
    q_command_ = computeJointPositionCommand(
      kinematic_, q_command_, model_.pose(), model_.jacobian(), reference_.reference(),
      reference_.twist(), q_nullspace_, dt);
    q_command = q_command_;
    wrench_.setZero();
    return true;
  }

  /// Bring the torque command smoothly to zero (used when the state is invalid).
  Vector7d rampDown(double dt) {return torque_saturation_.apply(Vector7d::Zero(), dt);}

  /// End-effector pose used in the last update.
  const Pose & pose() const {return model_.pose();}
  /// Task wrench commanded in the last update (zero in position mode).
  const Vector6d & wrench() const {return wrench_;}

private:
  Vector6d toBaseFrame(const Vector6d & twist, bool twist_in_ee_frame) const
  {
    if (!twist_in_ee_frame) {
      return twist;
    }
    Vector6d out;
    out.head<3>() = model_.pose().orientation * twist.head<3>();
    out.tail<3>() = model_.pose().orientation * twist.tail<3>();
    return out;
  }

  KdlRobotModel model_;
  TwistReferenceGenerator reference_;
  ImpedanceConfig impedance_;
  KinematicConfig kinematic_;
  TorqueSaturation torque_saturation_;
  Options options_;
  Vector7d dq_filtered_{Vector7d::Zero()};
  Vector7d q_command_{Vector7d::Zero()};
  Vector7d q_nullspace_{Vector7d::Zero()};
  Vector6d wrench_{Vector6d::Zero()};
};

}  // namespace cartesian_impedance_twist_controller

#endif  // CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__CONTROL_CORE_HPP_
