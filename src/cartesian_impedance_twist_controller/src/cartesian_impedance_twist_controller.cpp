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

#include "cartesian_impedance_twist_controller/cartesian_impedance_twist_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace cartesian_impedance_twist_controller
{

namespace
{

// Parameters that are only read in on_configure(). Changing them while the
// controller is configured is rejected instead of being silently ignored.
const char * const kStaticParameters[] = {
  "base_link", "ee_link", "robot_description", "robot_description_node", "command_interface",
  "nullspace.reference", "dynamics.compensate_coriolis", "dynamics.compensate_gravity",
  "dynamics.gravity", "limits.max_force", "limits.max_torque", "limits.joint_torque_scale",
  "limits.joint_torque", "limits.torque_rate", "joint_limits.margin", "joint_limits.stiffness",
  "joint_limits.damping", "velocity_filter_cutoff", "gain_filter_time_constant",
  "kinematic.gain", "kinematic.nullspace_gain", "kinematic.pinv_damping", "state_publish_rate"};

// Parameters that are applied on the fly (see RuntimeConfig).
const char * const kRuntimeParameters[] = {
  "stiffness.translation", "stiffness.rotation", "damping_ratio.translation",
  "damping_ratio.rotation", "velocity_feedforward", "nullspace.stiffness",
  "nullspace.damping_ratio", "twist.max_linear_velocity", "twist.max_angular_velocity",
  "twist.max_linear_acceleration", "twist.max_angular_acceleration", "twist.command_timeout",
  "reference.max_position_lead", "reference.max_orientation_lead", "reference.workspace_min",
  "reference.workspace_max"};

// Hard upper bounds, a guard against typos in the configuration.
constexpr double kMaxTranslationalStiffness = 5000.0;  // [N/m]
constexpr double kMaxRotationalStiffness = 500.0;      // [Nm/rad]
constexpr double kMaxLinearVelocity = 2.0;             // [m/s]
constexpr double kMaxAngularVelocity = 2.6;            // [rad/s]

/// YAML files often contain `500` instead of `500.0`: accept both.
double asNumber(const rclcpp::Parameter & parameter)
{
  if (parameter.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) {
    return static_cast<double>(parameter.as_int());
  }
  return parameter.as_double();
}

std::vector<double> asNumberArray(const rclcpp::Parameter & parameter)
{
  if (parameter.get_type() == rclcpp::ParameterType::PARAMETER_NOT_SET) {
    return {};
  }
  if (parameter.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER_ARRAY) {
    const auto values = parameter.as_integer_array();
    return std::vector<double>(values.begin(), values.end());
  }
  return parameter.as_double_array();
}

/// get_optional() replaced get_value() in ros2_control: use whichever exists. NaN = no value.
template<typename Interface>
auto readValue(const Interface & interface, int) -> decltype(interface.get_optional(), double())
{
  return interface.get_optional().value_or(std::numeric_limits<double>::quiet_NaN());
}

template<typename Interface>
double readValue(const Interface & interface, long)  // NOLINT(runtime/int)
{
  return interface.get_value();
}

template<typename Container>
bool contains(const Container & names, const std::string & name)
{
  return std::any_of(
    std::begin(names), std::end(names), [&name](const char * candidate) {
      return name == candidate;
    });
}

}  // namespace

void CartesianImpedanceTwistController::declareParameters()
{
  const auto declare = [this](const std::string & name, const rclcpp::ParameterValue & value) {
      if (!get_node()->has_parameter(name)) {
        get_node()->declare_parameter(name, value);
      }
    };
  using Value = rclcpp::ParameterValue;
  using Doubles = std::vector<double>;

  declare("base_link", Value(std::string("fr3_link0")));
  declare("ee_link", Value(std::string("fr3_hand_tcp")));
  declare("robot_description", Value(std::string("")));
  declare("robot_description_node", Value(std::string("robot_state_publisher")));
  declare("command_interface", Value(std::string("effort")));

  declare("stiffness.translation", Value(Doubles{500.0, 500.0, 500.0}));
  declare("stiffness.rotation", Value(Doubles{25.0, 25.0, 25.0}));
  declare("damping_ratio.translation", Value(1.0));
  declare("damping_ratio.rotation", Value(0.7));
  declare("velocity_feedforward", Value(1.0));
  declare("nullspace.stiffness", Value(5.0));
  declare("nullspace.damping_ratio", Value(1.0));
  declare("nullspace.reference", Value(Doubles{}));

  declare("twist.max_linear_velocity", Value(0.25));
  declare("twist.max_angular_velocity", Value(0.8));
  declare("twist.max_linear_acceleration", Value(1.5));
  declare("twist.max_angular_acceleration", Value(4.0));
  declare("twist.command_timeout", Value(0.2));

  declare("reference.max_position_lead", Value(0.06));
  declare("reference.max_orientation_lead", Value(0.3));
  declare("reference.workspace_min", Value(Doubles{-10.0, -10.0, -10.0}));
  declare("reference.workspace_max", Value(Doubles{10.0, 10.0, 10.0}));

  declare("dynamics.compensate_coriolis", Value(true));
  declare("dynamics.compensate_gravity", Value(false));
  declare("dynamics.gravity", Value(Doubles{0.0, 0.0, -9.81}));

  declare("limits.max_force", Value(50.0));
  declare("limits.max_torque", Value(12.0));
  declare("limits.joint_torque_scale", Value(0.8));
  declare("limits.joint_torque", Value(Doubles{}));
  declare("limits.torque_rate", Value(1000.0));

  declare("joint_limits.margin", Value(0.15));
  declare("joint_limits.stiffness", Value(100.0));
  declare("joint_limits.damping", Value(5.0));

  declare("velocity_filter_cutoff", Value(100.0));
  declare("gain_filter_time_constant", Value(0.2));
  declare("kinematic.gain", Value(20.0));
  declare("kinematic.nullspace_gain", Value(1.0));
  declare("kinematic.pinv_damping", Value(0.05));
  declare("state_publish_rate", Value(100.0));
}

controller_interface::CallbackReturn CartesianImpedanceTwistController::on_init()
{
  try {
    declareParameters();
  } catch (const std::exception & e) {
    fprintf(stderr, "Exception thrown during init stage with message: %s \n", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration
CartesianImpedanceTwistController::command_interface_configuration() const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  const std::string interface = command_mode_ == CommandMode::kEffort ?
    hardware_interface::HW_IF_EFFORT : hardware_interface::HW_IF_POSITION;
  for (const auto & joint : core_.model().jointNames()) {
    config.names.push_back(joint + "/" + interface);
  }
  return config;
}

controller_interface::InterfaceConfiguration
CartesianImpedanceTwistController::state_interface_configuration() const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & joint : core_.model().jointNames()) {
    config.names.push_back(joint + "/" + hardware_interface::HW_IF_POSITION);
    config.names.push_back(joint + "/" + hardware_interface::HW_IF_VELOCITY);
  }
  return config;
}

bool CartesianImpedanceTwistController::readRuntimeConfig(
  const ParameterGetter & get, RuntimeConfig & config, std::string & error) const
{
  try {
    const auto translation = asNumberArray(get("stiffness.translation"));
    const auto rotation = asNumberArray(get("stiffness.rotation"));
    if (translation.size() != 3 || rotation.size() != 3) {
      error = "stiffness.translation and stiffness.rotation must have 3 elements";
      return false;
    }
    for (int i = 0; i < 3; ++i) {
      if (!(translation[i] >= 0.0) || translation[i] > kMaxTranslationalStiffness) {
        error = "stiffness.translation must be within [0, " +
          std::to_string(kMaxTranslationalStiffness) + "] N/m";
        return false;
      }
      if (!(rotation[i] >= 0.0) || rotation[i] > kMaxRotationalStiffness) {
        error = "stiffness.rotation must be within [0, " +
          std::to_string(kMaxRotationalStiffness) + "] Nm/rad";
        return false;
      }
      config.stiffness[i] = translation[i];
      config.stiffness[3 + i] = rotation[i];
    }

    config.translation_damping_ratio = asNumber(get("damping_ratio.translation"));
    config.rotation_damping_ratio = asNumber(get("damping_ratio.rotation"));
    config.nullspace_stiffness = asNumber(get("nullspace.stiffness"));
    config.nullspace_damping_ratio = asNumber(get("nullspace.damping_ratio"));
    config.velocity_feedforward = asNumber(get("velocity_feedforward"));
    if (!(config.translation_damping_ratio >= 0.0) || !(config.rotation_damping_ratio >= 0.0) ||
      !(config.nullspace_damping_ratio >= 0.0) || config.translation_damping_ratio > 5.0 ||
      config.rotation_damping_ratio > 5.0 || config.nullspace_damping_ratio > 5.0)
    {
      error = "damping ratios must be within [0, 5]";
      return false;
    }
    if (!(config.nullspace_stiffness >= 0.0) || config.nullspace_stiffness > 200.0) {
      error = "nullspace.stiffness must be within [0, 200] Nm/rad";
      return false;
    }
    if (!(config.velocity_feedforward >= 0.0) || config.velocity_feedforward > 1.0) {
      error = "velocity_feedforward must be within [0, 1]";
      return false;
    }

    TwistReferenceConfig & reference = config.reference;
    reference.max_linear_velocity = asNumber(get("twist.max_linear_velocity"));
    reference.max_angular_velocity = asNumber(get("twist.max_angular_velocity"));
    reference.max_linear_acceleration = asNumber(get("twist.max_linear_acceleration"));
    reference.max_angular_acceleration = asNumber(get("twist.max_angular_acceleration"));
    reference.command_timeout = asNumber(get("twist.command_timeout"));
    reference.max_position_lead = asNumber(get("reference.max_position_lead"));
    reference.max_orientation_lead = asNumber(get("reference.max_orientation_lead"));
    if (!(reference.max_linear_velocity >= 0.0) ||
      reference.max_linear_velocity > kMaxLinearVelocity)
    {
      error = "twist.max_linear_velocity must be within [0, " +
        std::to_string(kMaxLinearVelocity) + "] m/s";
      return false;
    }
    if (!(reference.max_angular_velocity >= 0.0) ||
      reference.max_angular_velocity > kMaxAngularVelocity)
    {
      error = "twist.max_angular_velocity must be within [0, " +
        std::to_string(kMaxAngularVelocity) + "] rad/s";
      return false;
    }
    if (!(reference.max_linear_acceleration > 0.0) ||
      !(reference.max_angular_acceleration > 0.0))
    {
      error = "twist acceleration limits must be positive";
      return false;
    }
    if (!(reference.command_timeout > 0.0)) {
      error = "twist.command_timeout must be positive";
      return false;
    }
    if (!(reference.max_position_lead > 0.0) || !(reference.max_orientation_lead > 0.0)) {
      error = "reference.max_position_lead and reference.max_orientation_lead must be positive";
      return false;
    }

    const auto workspace_min = asNumberArray(get("reference.workspace_min"));
    const auto workspace_max = asNumberArray(get("reference.workspace_max"));
    if (workspace_min.size() != 3 || workspace_max.size() != 3) {
      error = "reference.workspace_min and reference.workspace_max must have 3 elements";
      return false;
    }
    for (int i = 0; i < 3; ++i) {
      if (!(workspace_min[i] < workspace_max[i])) {
        error = "reference.workspace_min must be smaller than reference.workspace_max";
        return false;
      }
      reference.workspace_min[i] = workspace_min[i];
      reference.workspace_max[i] = workspace_max[i];
    }
  } catch (const std::exception & e) {
    error = e.what();
    return false;
  }
  return true;
}

bool CartesianImpedanceTwistController::loadRobotDescription(std::string & urdf)
{
  // 1. Parameter of this controller. When the controller manager is started with
  //    `robot_description` as a plain parameter (the usual launch file) it is
  //    forwarded to every node of the process, including this one.
  urdf = get_node()->get_parameter("robot_description").as_string();
  if (!urdf.empty()) {
    return true;
  }

  // 2. Ask the robot_state_publisher (e.g. when running inside Gazebo).
  const std::string source = get_node()->get_parameter("robot_description_node").as_string();
  if (source.empty()) {
    RCLCPP_ERROR(
      get_node()->get_logger(),
      "Parameter 'robot_description' is empty and 'robot_description_node' is not set");
    return false;
  }
  RCLCPP_INFO(
    get_node()->get_logger(), "Requesting the robot description from node '%s'", source.c_str());
  auto client = std::make_shared<rclcpp::AsyncParametersClient>(get_node(), source);
  if (!client->wait_for_service(std::chrono::seconds(10))) {
    RCLCPP_ERROR(
      get_node()->get_logger(), "Parameter service of node '%s' is not available", source.c_str());
    return false;
  }
  auto future = client->get_parameters({"robot_description"});
  if (future.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
    RCLCPP_ERROR(
      get_node()->get_logger(), "Timeout while reading 'robot_description' from node '%s'",
      source.c_str());
    return false;
  }
  const auto values = future.get();
  if (values.empty() ||
    values.front().get_type() != rclcpp::ParameterType::PARAMETER_STRING)
  {
    RCLCPP_ERROR(
      get_node()->get_logger(), "Node '%s' has no 'robot_description' parameter", source.c_str());
    return false;
  }
  urdf = values.front().as_string();
  return !urdf.empty();
}

controller_interface::CallbackReturn CartesianImpedanceTwistController::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  configured_ = false;
  auto node = get_node();
  const auto get = [node](const std::string & name) {return node->get_parameter(name);};

  try {
    base_link_ = get("base_link").as_string();
    ee_link_ = get("ee_link").as_string();

    const std::string interface = get("command_interface").as_string();
    if (interface == hardware_interface::HW_IF_EFFORT) {
      command_mode_ = CommandMode::kEffort;
    } else if (interface == hardware_interface::HW_IF_POSITION) {
      command_mode_ = CommandMode::kPosition;
    } else {
      RCLCPP_ERROR(
        node->get_logger(), "command_interface must be 'effort' or 'position', got '%s'",
        interface.c_str());
      return controller_interface::CallbackReturn::ERROR;
    }

    // Robot model
    const auto gravity = asNumberArray(get("dynamics.gravity"));
    if (gravity.size() != 3) {
      RCLCPP_ERROR(node->get_logger(), "dynamics.gravity must have 3 elements");
      return controller_interface::CallbackReturn::ERROR;
    }
    std::string urdf;
    if (!loadRobotDescription(urdf)) {
      RCLCPP_ERROR(node->get_logger(), "Could not obtain the robot description (URDF)");
      return controller_interface::CallbackReturn::ERROR;
    }
    std::string error;
    KdlRobotModel & model = core_.model();
    if (!model.init(
        urdf, base_link_, ee_link_, Eigen::Vector3d(gravity[0], gravity[1], gravity[2]), error))
    {
      RCLCPP_ERROR(node->get_logger(), "Could not build the robot model: %s", error.c_str());
      return controller_interface::CallbackReturn::ERROR;
    }

    // Gains and limits that can be changed at runtime
    RuntimeConfig runtime;
    if (!readRuntimeConfig(get, runtime, error)) {
      RCLCPP_ERROR(node->get_logger(), "Invalid parameters: %s", error.c_str());
      return controller_interface::CallbackReturn::ERROR;
    }
    runtime_target_ = runtime;
    runtime_config_.writeFromNonRT(runtime);

    // Static configuration
    core_.options().compensate_coriolis = get("dynamics.compensate_coriolis").as_bool();
    core_.options().compensate_gravity = get("dynamics.compensate_gravity").as_bool();
    core_.options().velocity_filter_cutoff = asNumber(get("velocity_filter_cutoff"));
    gain_filter_time_constant_ = asNumber(get("gain_filter_time_constant"));

    ImpedanceConfig & impedance = core_.impedance();
    impedance.max_force = asNumber(get("limits.max_force"));
    impedance.max_torque = asNumber(get("limits.max_torque"));
    impedance.joint_limit_margin = asNumber(get("joint_limits.margin"));
    impedance.joint_limit_stiffness = asNumber(get("joint_limits.stiffness"));
    impedance.joint_limit_damping = asNumber(get("joint_limits.damping"));
    impedance.joint_lower = model.lowerLimits();
    impedance.joint_upper = model.upperLimits();
    if (!(impedance.max_force > 0.0) || !(impedance.max_torque > 0.0) ||
      impedance.joint_limit_margin < 0.0 || impedance.joint_limit_stiffness < 0.0 ||
      impedance.joint_limit_damping < 0.0)
    {
      RCLCPP_ERROR(
        node->get_logger(),
        "limits.max_force and limits.max_torque must be positive, "
        "joint_limits.* must not be negative");
      return controller_interface::CallbackReturn::ERROR;
    }

    Vector7d max_joint_torque;
    const auto joint_torque = asNumberArray(get("limits.joint_torque"));
    if (joint_torque.size() == static_cast<std::size_t>(kNumJoints)) {
      for (int i = 0; i < kNumJoints; ++i) {
        max_joint_torque[i] = joint_torque[i];
        // Written so that NaN is rejected too.
        if (!(joint_torque[i] <= model.effortLimits()[i])) {
          RCLCPP_ERROR(
            node->get_logger(), "limits.joint_torque[%d] = %.1f Nm exceeds the limit of the "
            "robot (%.1f Nm)", i, joint_torque[i], model.effortLimits()[i]);
          return controller_interface::CallbackReturn::ERROR;
        }
      }
    } else if (joint_torque.empty()) {
      const double scale = asNumber(get("limits.joint_torque_scale"));
      if (!(scale > 0.0) || scale > 1.0) {
        RCLCPP_ERROR(node->get_logger(), "limits.joint_torque_scale must be within (0, 1]");
        return controller_interface::CallbackReturn::ERROR;
      }
      max_joint_torque = scale * model.effortLimits();
    } else {
      RCLCPP_ERROR(
        node->get_logger(), "limits.joint_torque must be empty or have %d elements", kNumJoints);
      return controller_interface::CallbackReturn::ERROR;
    }
    const double torque_rate = asNumber(get("limits.torque_rate"));
    if (!(max_joint_torque.array() > 0.0).all() || !(torque_rate > 0.0)) {
      RCLCPP_ERROR(node->get_logger(), "Joint torque limits and limits.torque_rate must be > 0");
      return controller_interface::CallbackReturn::ERROR;
    }
    core_.torqueSaturation().configure(max_joint_torque, torque_rate);

    KinematicConfig & kinematic = core_.kinematic();
    kinematic.gain = asNumber(get("kinematic.gain"));
    kinematic.nullspace_gain = asNumber(get("kinematic.nullspace_gain"));
    kinematic.pinv_damping = asNumber(get("kinematic.pinv_damping"));
    if (!(kinematic.gain > 0.0) || kinematic.nullspace_gain < 0.0 ||
      !(kinematic.pinv_damping > 0.0))
    {
      RCLCPP_ERROR(
        node->get_logger(),
        "kinematic.gain and kinematic.pinv_damping must be positive, "
        "kinematic.nullspace_gain must not be negative");
      return controller_interface::CallbackReturn::ERROR;
    }
    kinematic.max_joint_velocity = model.velocityLimits();
    kinematic.joint_lower = model.lowerLimits();
    kinematic.joint_upper = model.upperLimits();

    nullspace_reference_param_ = asNumberArray(get("nullspace.reference"));
    if (!nullspace_reference_param_.empty() &&
      nullspace_reference_param_.size() != static_cast<std::size_t>(kNumJoints))
    {
      RCLCPP_ERROR(
        node->get_logger(), "nullspace.reference must be empty or have %d elements", kNumJoints);
      return controller_interface::CallbackReturn::ERROR;
    }

    const unsigned int update_rate = get_update_rate();
    nominal_period_ = update_rate > 0 ? 1.0 / static_cast<double>(update_rate) : 0.001;
    const double publish_rate = asNumber(get("state_publish_rate"));
    publish_period_ = publish_rate > 0.0 ? 1.0 / publish_rate : 0.0;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(node->get_logger(), "Invalid parameters: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }

  applyRuntimeConfig(runtime_target_, nominal_period_, true);

  // ROS interfaces
  twist_command_.writeFromNonRT(TwistCommand());
  twist_subscription_ = node->create_subscription<geometry_msgs::msg::TwistStamped>(
    "~/cmd_twist", rclcpp::SensorDataQoS().keep_last(1),
    std::bind(&CartesianImpedanceTwistController::twistCallback, this, std::placeholders::_1));

  reference_pose_publisher_ = node->create_publisher<geometry_msgs::msg::PoseStamped>(
    "~/reference_pose", rclcpp::SystemDefaultsQoS());
  current_pose_publisher_ = node->create_publisher<geometry_msgs::msg::PoseStamped>(
    "~/current_pose", rclcpp::SystemDefaultsQoS());
  wrench_publisher_ = node->create_publisher<geometry_msgs::msg::WrenchStamped>(
    "~/commanded_wrench", rclcpp::SystemDefaultsQoS());
  reference_pose_rt_publisher_ = std::make_unique<PosePublisher>(reference_pose_publisher_);
  current_pose_rt_publisher_ = std::make_unique<PosePublisher>(current_pose_publisher_);
  wrench_rt_publisher_ = std::make_unique<WrenchPublisher>(wrench_publisher_);
  reference_pose_rt_publisher_->msg_.header.frame_id = base_link_;
  current_pose_rt_publisher_->msg_.header.frame_id = base_link_;
  wrench_rt_publisher_->msg_.header.frame_id = base_link_;

  parameter_callback_handle_ = node->add_on_set_parameters_callback(
    std::bind(&CartesianImpedanceTwistController::onParametersSet, this, std::placeholders::_1));

  configured_ = true;

  const auto & joints = core_.model().jointNames();
  RCLCPP_INFO(
    node->get_logger(),
    "Configured: chain '%s' -> '%s' (%s ... %s), command interface '%s', "
    "stiffness [%.0f %.0f %.0f] N/m, [%.0f %.0f %.0f] Nm/rad",
    base_link_.c_str(), ee_link_.c_str(), joints.front().c_str(), joints.back().c_str(),
    command_mode_ == CommandMode::kEffort ? "effort" : "position",
    runtime_target_.stiffness[0], runtime_target_.stiffness[1], runtime_target_.stiffness[2],
    runtime_target_.stiffness[3], runtime_target_.stiffness[4], runtime_target_.stiffness[5]);
  if (command_mode_ == CommandMode::kPosition) {
    RCLCPP_WARN(
      node->get_logger(),
      "command_interface is 'position': the reference is followed kinematically, WITHOUT "
      "compliance. This mode is meant for mock hardware / visualisation only.");
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

rcl_interfaces::msg::SetParametersResult CartesianImpedanceTwistController::onParametersSet(
  const std::vector<rclcpp::Parameter> & parameters)
{
  rcl_interfaces::msg::SetParametersResult result;
  result.successful = true;
  if (!configured_) {
    return result;
  }

  std::map<std::string, rclcpp::Parameter> changed;
  bool runtime_change = false;
  for (const auto & parameter : parameters) {
    const std::string & name = parameter.get_name();
    if (contains(kStaticParameters, name)) {
      result.successful = false;
      result.reason = "'" + name + "' is only read when the controller is configured";
      return result;
    }
    if (contains(kRuntimeParameters, name)) {
      runtime_change = true;
      changed[name] = parameter;
    }
  }
  if (!runtime_change) {
    return result;
  }

  auto node = get_node();
  const auto get = [&changed, node](const std::string & name) {
      const auto it = changed.find(name);
      return it != changed.end() ? it->second : node->get_parameter(name);
    };
  RuntimeConfig candidate = runtime_target_;
  std::string error;
  if (!readRuntimeConfig(get, candidate, error)) {
    result.successful = false;
    result.reason = error;
    return result;
  }
  runtime_target_ = candidate;
  runtime_config_.writeFromNonRT(candidate);
  return result;
}

void CartesianImpedanceTwistController::twistCallback(
  const geometry_msgs::msg::TwistStamped::SharedPtr msg)
{
  std::string frame = msg->header.frame_id;
  if (!frame.empty() && frame.front() == '/') {
    frame.erase(0, 1);
  }

  TwistCommand command;
  if (frame.empty() || frame == base_link_) {
    command.in_ee_frame = false;
  } else if (frame == ee_link_) {
    command.in_ee_frame = true;
  } else {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 2000,
      "Ignoring twist command in frame '%s': only '%s' and '%s' are supported", frame.c_str(),
      base_link_.c_str(), ee_link_.c_str());
    return;
  }
  command.twist << msg->twist.linear.x, msg->twist.linear.y, msg->twist.linear.z,
    msg->twist.angular.x, msg->twist.angular.y, msg->twist.angular.z;
  if (!command.twist.allFinite()) {
    RCLCPP_WARN_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 2000,
      "Ignoring twist command with non-finite values");
    return;
  }
  command.sequence = ++sequence_counter_;
  twist_command_.writeFromNonRT(command);
}

bool CartesianImpedanceTwistController::readJointStates()
{
  for (int i = 0; i < kNumJoints; ++i) {
    q_[i] = readValue(state_interfaces_[2 * i], 0);
    dq_[i] = readValue(state_interfaces_[2 * i + 1], 0);
  }
  return q_.allFinite() && dq_.allFinite();
}

void CartesianImpedanceTwistController::applyRuntimeConfig(
  const RuntimeConfig & target, double dt, bool immediately)
{
  // Gains move smoothly to their targets so that a parameter update never
  // produces a torque step.
  double alpha = 1.0;
  if (!immediately && gain_filter_time_constant_ > 0.0) {
    alpha = std::min(1.0, dt / gain_filter_time_constant_);
  }
  ImpedanceConfig & impedance = core_.impedance();
  impedance.stiffness += alpha * (target.stiffness - impedance.stiffness);
  impedance.nullspace_stiffness +=
    alpha * (target.nullspace_stiffness - impedance.nullspace_stiffness);
  for (int i = 0; i < 3; ++i) {
    impedance.damping[i] =
      dampingFromStiffness(impedance.stiffness[i], target.translation_damping_ratio);
    impedance.damping[3 + i] =
      dampingFromStiffness(impedance.stiffness[3 + i], target.rotation_damping_ratio);
  }
  impedance.nullspace_damping =
    dampingFromStiffness(impedance.nullspace_stiffness, target.nullspace_damping_ratio);
  impedance.velocity_feedforward = target.velocity_feedforward;
  core_.reference().setConfig(target.reference);
}

controller_interface::CallbackReturn CartesianImpedanceTwistController::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  if (state_interfaces_.size() != static_cast<std::size_t>(2 * kNumJoints) ||
    command_interfaces_.size() != static_cast<std::size_t>(kNumJoints))
  {
    RCLCPP_ERROR(
      get_node()->get_logger(), "Expected %d state and %d command interfaces, got %zu and %zu",
      2 * kNumJoints, kNumJoints, state_interfaces_.size(), command_interfaces_.size());
    return controller_interface::CallbackReturn::ERROR;
  }
  for (int i = 0; i < kNumJoints; ++i) {
    if (state_interfaces_[2 * i].get_interface_name() != hardware_interface::HW_IF_POSITION ||
      state_interfaces_[2 * i + 1].get_interface_name() != hardware_interface::HW_IF_VELOCITY)
    {
      RCLCPP_ERROR(get_node()->get_logger(), "State interfaces are not in the expected order");
      return controller_interface::CallbackReturn::ERROR;
    }
  }
  if (!readJointStates()) {
    RCLCPP_ERROR(get_node()->get_logger(), "Joint states are not available (NaN)");
    return controller_interface::CallbackReturn::ERROR;
  }
  // Start exactly where the robot is: no motion until a twist arrives.
  if (!core_.start(q_, dq_)) {
    RCLCPP_ERROR(get_node()->get_logger(), "Forward kinematics failed");
    return controller_interface::CallbackReturn::ERROR;
  }
  if (nullspace_reference_param_.size() == static_cast<std::size_t>(kNumJoints)) {
    core_.setNullspaceReference(
      Eigen::Map<const Vector7d>(nullspace_reference_param_.data()));
  }
  applyRuntimeConfig(*runtime_config_.readFromNonRT(), nominal_period_, true);
  time_since_command_ = 1e9;
  discard_pending_command_ = true;
  publish_elapsed_ = publish_period_;

  for (int i = 0; i < kNumJoints; ++i) {
    static_cast<void>(command_interfaces_[i].set_value(
      command_mode_ == CommandMode::kEffort ? 0.0 : q_[i]));
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn CartesianImpedanceTwistController::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  if (command_mode_ == CommandMode::kEffort) {
    for (auto & interface : command_interfaces_) {
      static_cast<void>(interface.set_value(0.0));
    }
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::return_type CartesianImpedanceTwistController::update(
  const rclcpp::Time & time, const rclcpp::Duration & period)
{
  double dt = period.seconds();
  if (!(dt > 0.0) || dt > 20.0 * nominal_period_) {
    dt = nominal_period_;
  }
  const auto write_commands = [this](const Vector7d & values) {
      for (int i = 0; i < kNumJoints; ++i) {
        static_cast<void>(command_interfaces_[i].set_value(values[i]));
      }
    };

  // 1. Joint state
  if (!readJointStates()) {
    // Never feed NaN into the control law: ramp the command down instead.
    if (command_mode_ == CommandMode::kEffort) {
      write_commands(core_.rampDown(dt));
    }
    RCLCPP_ERROR_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "Joint states contain NaN");
    return controller_interface::return_type::ERROR;
  }

  // 2. Latest twist command and its age
  const TwistCommand command = *twist_command_.readFromRT();
  if (discard_pending_command_) {
    // Whatever was received before the activation must not move the robot.
    last_sequence_ = command.sequence;
    discard_pending_command_ = false;
  } else if (command.sequence != last_sequence_) {
    last_sequence_ = command.sequence;
    time_since_command_ = 0.0;
  } else {
    time_since_command_ = std::min(time_since_command_ + dt, 1e9);
  }

  // 3. Gains and limits (possibly updated through parameters)
  applyRuntimeConfig(*runtime_config_.readFromRT(), dt, false);

  // 4. Reference pose and control law
  Vector7d output;
  bool ok = false;
  if (command_mode_ == CommandMode::kEffort) {
    ok = core_.updateEffort(
      q_, dq_, command.twist, command.in_ee_frame, time_since_command_, dt, output);
  } else {
    ok = core_.updatePosition(
      command.twist, command.in_ee_frame, time_since_command_, dt, output);
  }
  write_commands(output);
  if (!ok) {
    RCLCPP_ERROR_THROTTLE(
      get_node()->get_logger(), *get_node()->get_clock(), 1000, "Robot model update failed");
    return controller_interface::return_type::ERROR;
  }

  // 5. Feedback topics (decimated)
  if (publish_period_ > 0.0) {
    publish_elapsed_ += dt;
    if (publish_elapsed_ >= publish_period_) {
      publish_elapsed_ = 0.0;
      publishState(time);
    }
  }
  return controller_interface::return_type::OK;
}

void CartesianImpedanceTwistController::publishState(const rclcpp::Time & time)
{
  const Vector6d & wrench = core_.wrench();
  const auto fill = [&time](geometry_msgs::msg::PoseStamped & msg, const Pose & pose) {
      msg.header.stamp = time;
      msg.pose.position.x = pose.position.x();
      msg.pose.position.y = pose.position.y();
      msg.pose.position.z = pose.position.z();
      msg.pose.orientation.x = pose.orientation.x();
      msg.pose.orientation.y = pose.orientation.y();
      msg.pose.orientation.z = pose.orientation.z();
      msg.pose.orientation.w = pose.orientation.w();
    };
  if (reference_pose_rt_publisher_ && reference_pose_rt_publisher_->trylock()) {
    fill(reference_pose_rt_publisher_->msg_, core_.reference().reference());
    reference_pose_rt_publisher_->unlockAndPublish();
  }
  if (current_pose_rt_publisher_ && current_pose_rt_publisher_->trylock()) {
    fill(current_pose_rt_publisher_->msg_, core_.pose());
    current_pose_rt_publisher_->unlockAndPublish();
  }
  if (wrench_rt_publisher_ && wrench_rt_publisher_->trylock()) {
    auto & msg = wrench_rt_publisher_->msg_;
    msg.header.stamp = time;
    msg.wrench.force.x = wrench[0];
    msg.wrench.force.y = wrench[1];
    msg.wrench.force.z = wrench[2];
    msg.wrench.torque.x = wrench[3];
    msg.wrench.torque.y = wrench[4];
    msg.wrench.torque.z = wrench[5];
    wrench_rt_publisher_->unlockAndPublish();
  }
}

}  // namespace cartesian_impedance_twist_controller

PLUGINLIB_EXPORT_CLASS(
  cartesian_impedance_twist_controller::CartesianImpedanceTwistController,
  controller_interface::ControllerInterface)
