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

#ifndef CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_HPP_
#define CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_HPP_

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cartesian_impedance_twist_controller/control_core.hpp"
#include "cartesian_impedance_twist_controller/twist_reference_generator.hpp"
#include "cartesian_impedance_twist_controller/types.hpp"
#include "cartesian_impedance_twist_controller/visibility_control.h"
#include "controller_interface/controller_interface.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "geometry_msgs/msg/wrench_stamped.hpp"
#include "rcl_interfaces/msg/set_parameters_result.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/state.hpp"
// realtime_tools renamed its headers from .h to .hpp: support old and new releases.
#if __has_include("realtime_tools/realtime_buffer.hpp")
#include "realtime_tools/realtime_buffer.hpp"
#include "realtime_tools/realtime_publisher.hpp"
#else
#include "realtime_tools/realtime_buffer.h"
#include "realtime_tools/realtime_publisher.h"
#endif

namespace cartesian_impedance_twist_controller
{

/**
 * Cartesian impedance controller commanded with twists.
 *
 * Input:  ~/cmd_twist (geometry_msgs/TwistStamped), the desired velocity of the
 *         end effector. frame_id may be the base link (default, also when empty)
 *         or the end-effector link.
 * Output: joint torques (command_interface: effort) that make the end effector
 *         behave like a spring-damper attached to a reference pose which is
 *         obtained by integrating the (limited and smoothed) twist command.
 *
 * With `command_interface: position` the same reference is followed with
 * differential inverse kinematics instead, which allows running the complete
 * pipeline on mock hardware (RViz only, no physics).
 *
 * Feedback topics: ~/reference_pose, ~/current_pose, ~/commanded_wrench.
 */
class CartesianImpedanceTwistController : public controller_interface::ControllerInterface
{
public:
  CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_PUBLIC
  controller_interface::CallbackReturn on_init() override;

  CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_PUBLIC
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;

  CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_PUBLIC
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;

  CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_PUBLIC
  controller_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;

  CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_PUBLIC
  controller_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;

  CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_PUBLIC
  controller_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_PUBLIC
  controller_interface::return_type update(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  enum class CommandMode {kEffort, kPosition};

  /// Latest twist command, handed from the subscription to the control loop.
  struct TwistCommand
  {
    Vector6d twist{Vector6d::Zero()};
    bool in_ee_frame{false};
    std::uint64_t sequence{0};
  };

  /// Everything that may be changed with `ros2 param set` while running.
  struct RuntimeConfig
  {
    Vector6d stiffness{Vector6d::Zero()};
    double translation_damping_ratio{1.0};
    double rotation_damping_ratio{1.0};
    double nullspace_stiffness{0.0};
    double nullspace_damping_ratio{1.0};
    double velocity_feedforward{1.0};
    TwistReferenceConfig reference;
  };

  using ParameterGetter = std::function<rclcpp::Parameter(const std::string &)>;

  void declareParameters();
  bool readRuntimeConfig(
    const ParameterGetter & get, RuntimeConfig & config, std::string & error) const;
  bool loadRobotDescription(std::string & urdf);
  rcl_interfaces::msg::SetParametersResult onParametersSet(
    const std::vector<rclcpp::Parameter> & parameters);
  void twistCallback(const geometry_msgs::msg::TwistStamped::SharedPtr msg);
  bool readJointStates();
  void applyRuntimeConfig(const RuntimeConfig & target, double dt, bool immediately);
  void publishState(const rclcpp::Time & time);

  // Configuration
  std::string base_link_;
  std::string ee_link_;
  CommandMode command_mode_{CommandMode::kEffort};
  double gain_filter_time_constant_{0.2};
  double nominal_period_{0.001};
  double publish_period_{0.01};
  std::vector<double> nullspace_reference_param_;
  bool configured_{false};

  // Robot model + control laws (ROS independent, see control_core.hpp)
  ControlCore core_;
  RuntimeConfig runtime_target_;  // non real-time copy, used to validate updates

  // Real-time state
  Vector7d q_{Vector7d::Zero()};
  Vector7d dq_{Vector7d::Zero()};
  double time_since_command_{1e9};
  std::uint64_t last_sequence_{0};
  bool discard_pending_command_{true};
  double publish_elapsed_{0.0};

  // ROS interfaces
  std::atomic<std::uint64_t> sequence_counter_{0};
  realtime_tools::RealtimeBuffer<TwistCommand> twist_command_;
  realtime_tools::RealtimeBuffer<RuntimeConfig> runtime_config_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr twist_subscription_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr parameter_callback_handle_;

  using PosePublisher = realtime_tools::RealtimePublisher<geometry_msgs::msg::PoseStamped>;
  using WrenchPublisher = realtime_tools::RealtimePublisher<geometry_msgs::msg::WrenchStamped>;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr reference_pose_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr current_pose_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::WrenchStamped>::SharedPtr wrench_publisher_;
  std::unique_ptr<PosePublisher> reference_pose_rt_publisher_;
  std::unique_ptr<PosePublisher> current_pose_rt_publisher_;
  std::unique_ptr<WrenchPublisher> wrench_rt_publisher_;
};

}  // namespace cartesian_impedance_twist_controller

#endif  // CARTESIAN_IMPEDANCE_TWIST_CONTROLLER__CARTESIAN_IMPEDANCE_TWIST_CONTROLLER_HPP_
