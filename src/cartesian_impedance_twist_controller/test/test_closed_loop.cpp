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

// Closed-loop tests: the control core drives a rigid-body simulation of the FR3
// (same URDF, dynamics from KDL). Gravity is compensated by the "robot" itself,
// exactly as libfranka (and the Franka Gazebo plugin) do.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>

#include "Eigen/Cholesky"

#include "cartesian_impedance_twist_controller/control_core.hpp"

namespace citc = cartesian_impedance_twist_controller;
using citc::Matrix7d;
using citc::Pose;
using citc::Vector6d;
using citc::Vector7d;

namespace
{
constexpr double kDt = 0.001;
const char kBaseLink[] = "fr3_link0";
const char kTipLink[] = "fr3_hand_tcp";

std::string readFile(const std::string & path)
{
  std::ifstream file(path);
  std::stringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

Vector6d twist(double vx, double vy, double vz, double wx = 0.0, double wy = 0.0, double wz = 0.0)
{
  Vector6d out;
  out << vx, vy, vz, wx, wy, wz;
  return out;
}

/// Rigid-body model of the arm with perfect gravity compensation.
class Plant
{
public:
  bool init(const std::string & urdf)
  {
    std::string error;
    return model_.init(urdf, kBaseLink, kTipLink, Eigen::Vector3d(0.0, 0.0, -9.81), error);
  }

  void step(const Vector7d & torque, const Vector7d & external_torque = Vector7d::Zero())
  {
    Matrix7d mass;
    Vector7d coriolis;
    model_.computeMassMatrix(q, mass);
    model_.computeCoriolis(q, dq, coriolis);
    // Reflected rotor inertia of the geared joints. It is not part of the URDF;
    // 0.1 kg m^2 is the value commonly used for the Franka arms in simulators.
    mass.diagonal().array() += armature;
    const Vector7d ddq =
      mass.ldlt().solve(torque + external_torque - coriolis - viscous_friction * dq);
    dq += ddq * kDt;
    q += dq * kDt;
  }

  Pose pose()
  {
    model_.update(q);
    return model_.pose();
  }

  Vector7d q{Vector7d::Zero()};
  Vector7d dq{Vector7d::Zero()};
  double armature{0.1};
  double viscous_friction{0.5};

private:
  citc::KdlRobotModel model_;
};

class ClosedLoopTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    const std::string urdf = readFile(TEST_URDF_PATH);
    ASSERT_FALSE(urdf.empty()) << "cannot read " << TEST_URDF_PATH;
    std::string error;
    ASSERT_TRUE(
      core_.model().init(urdf, kBaseLink, kTipLink, Eigen::Vector3d(0.0, 0.0, -9.81), error)) <<
      error;
    ASSERT_TRUE(plant_.init(urdf));

    const citc::KdlRobotModel & model = core_.model();
    citc::ImpedanceConfig & impedance = core_.impedance();
    impedance.joint_lower = model.lowerLimits();
    impedance.joint_upper = model.upperLimits();
    setStiffness(500.0, 25.0);
    max_joint_torque_ = 0.8 * model.effortLimits();
    core_.torqueSaturation().configure(max_joint_torque_, max_torque_rate_);
    core_.kinematic().joint_lower = model.lowerLimits();
    core_.kinematic().joint_upper = model.upperLimits();
    core_.kinematic().max_joint_velocity = model.velocityLimits();

    // Franka "ready" posture.
    plant_.q << 0.0, -M_PI_4, 0.0, -3.0 * M_PI_4, 0.0, M_PI_2, M_PI_4;
    plant_.dq.setZero();
    ASSERT_TRUE(core_.start(plant_.q, plant_.dq));
    start_pose_ = core_.pose();
  }

  void setStiffness(double translation, double rotation)
  {
    citc::ImpedanceConfig & impedance = core_.impedance();
    impedance.stiffness << translation, translation, translation, rotation, rotation, rotation;
    for (int i = 0; i < 3; ++i) {
      impedance.damping[i] = citc::dampingFromStiffness(translation, 1.0);
      impedance.damping[3 + i] = citc::dampingFromStiffness(rotation, 0.7);
    }
    impedance.nullspace_stiffness = 5.0;
    impedance.nullspace_damping = citc::dampingFromStiffness(5.0, 1.0);
  }

  /// One control cycle followed by one simulation step.
  void step(const Vector6d & command, double command_age = 0.0, bool blocked = false)
  {
    Vector7d torque;
    ASSERT_TRUE(
      core_.updateEffort(plant_.q, plant_.dq, command, false, command_age, kDt, torque));
    ASSERT_TRUE(torque.allFinite());
    max_torque_step_ = std::max(max_torque_step_, (torque - last_torque_).cwiseAbs().maxCoeff());
    for (int i = 0; i < citc::kNumJoints; ++i) {
      EXPECT_LE(std::abs(torque[i]), max_joint_torque_[i] + 1e-9);
    }
    last_torque_ = torque;
    if (!blocked) {
      plant_.step(torque);
    }
  }

  double positionError()
  {
    return (core_.reference().reference().position - plant_.pose().position).norm();
  }

  double orientationError()
  {
    const Pose & reference = core_.reference().reference();
    return citc::rotationVector(plant_.pose().orientation, reference.orientation).norm();
  }

  citc::ControlCore core_;
  Plant plant_;
  Pose start_pose_;
  Vector7d max_joint_torque_{Vector7d::Zero()};
  Vector7d last_torque_{Vector7d::Zero()};
  double max_torque_rate_{1000.0};
  double max_torque_step_{0.0};
};

TEST_F(ClosedLoopTest, ModelMatchesTheKnownFrankaReadyPose)
{
  // With the Franka Hand the TCP of the ready posture is at about (0.307, 0, 0.487),
  // pointing straight down.
  EXPECT_NEAR(start_pose_.position.x(), 0.307, 2e-3);
  EXPECT_NEAR(start_pose_.position.y(), 0.0, 1e-6);
  EXPECT_NEAR(start_pose_.position.z(), 0.487, 2e-3);
  const Eigen::Vector3d tool_z = start_pose_.orientation * Eigen::Vector3d::UnitZ();
  EXPECT_NEAR(tool_z.z(), -1.0, 1e-6);
  EXPECT_EQ(core_.model().jointNames().front(), "fr3_joint1");
  EXPECT_EQ(core_.model().jointNames().back(), "fr3_joint7");
}

TEST_F(ClosedLoopTest, JacobianMatchesFiniteDifferences)
{
  citc::KdlRobotModel & model = core_.model();
  Vector7d q = plant_.q;
  ASSERT_TRUE(model.update(q));
  const citc::Jacobian jacobian = model.jacobian();
  const Pose pose = model.pose();
  const double eps = 1e-6;
  for (int i = 0; i < citc::kNumJoints; ++i) {
    Vector7d q_eps = q;
    q_eps[i] += eps;
    ASSERT_TRUE(model.update(q_eps));
    const Eigen::Vector3d linear = (model.pose().position - pose.position) / eps;
    const Eigen::Vector3d angular =
      citc::rotationVector(pose.orientation, model.pose().orientation) / eps;
    EXPECT_LT((linear - jacobian.col(i).head<3>()).norm(), 1e-5) << "joint " << i;
    EXPECT_LT((angular - jacobian.col(i).tail<3>()).norm(), 1e-5) << "joint " << i;
  }
}

TEST_F(ClosedLoopTest, HoldsThePoseWithoutCommands)
{
  for (int i = 0; i < 2000; ++i) {
    step(Vector6d::Zero(), 1e9);
  }
  EXPECT_LT((plant_.pose().position - start_pose_.position).norm(), 1e-6);
  EXPECT_LT(plant_.dq.cwiseAbs().maxCoeff(), 1e-6);
  EXPECT_LT(last_torque_.cwiseAbs().maxCoeff(), 1e-3);
}

TEST_F(ClosedLoopTest, FollowsATwistCommandAndStops)
{
  // 1.5 s at 10 cm/s along +y, then stop.
  double worst_position_error = 0.0;
  double worst_orientation_error = 0.0;
  for (int i = 0; i < 1500; ++i) {
    step(twist(0.0, 0.1, 0.0));
    worst_position_error = std::max(worst_position_error, positionError());
    worst_orientation_error = std::max(worst_orientation_error, orientationError());
  }
  // The end effector stays close to the moving reference ...
  EXPECT_LT(worst_position_error, 0.01);
  EXPECT_LT(worst_orientation_error, 0.03);

  for (int i = 0; i < 1500; ++i) {
    step(Vector6d::Zero());
  }
  // ... the reference moved exactly 0.1 m/s * 1.5 s (what the acceleration ramp
  // loses at the start is travelled while decelerating) ...
  const Eigen::Vector3d reference_motion =
    core_.reference().reference().position - start_pose_.position;
  EXPECT_NEAR(reference_motion.y(), 0.15, 1e-6);
  EXPECT_NEAR(reference_motion.x(), 0.0, 1e-9);
  EXPECT_NEAR(reference_motion.z(), 0.0, 1e-9);
  // ... and the arm settles on it.
  EXPECT_LT(positionError(), 1e-3);
  EXPECT_LT(orientationError(), 5e-3);
  EXPECT_LT(plant_.dq.cwiseAbs().maxCoeff(), 5e-3);
  EXPECT_NEAR((plant_.pose().position - start_pose_.position).y(), 0.15, 1e-3);
  // The torque command never jumps (libfranka would abort the motion).
  EXPECT_LE(max_torque_step_, max_torque_rate_ * kDt + 1e-9);
}

TEST_F(ClosedLoopTest, FollowsAnAngularTwist)
{
  // 1 s at 0.3 rad/s about the vertical axis of the base, then stop.
  for (int i = 0; i < 1000; ++i) {
    step(twist(0.0, 0.0, 0.0, 0.0, 0.0, 0.3));
  }
  for (int i = 0; i < 2000; ++i) {
    step(Vector6d::Zero());
  }
  const Eigen::Vector3d rotation =
    citc::rotationVector(start_pose_.orientation, plant_.pose().orientation);
  EXPECT_NEAR(rotation.z(), 0.3, 5e-3);
  EXPECT_NEAR(rotation.x(), 0.0, 5e-3);
  EXPECT_NEAR(rotation.y(), 0.0, 5e-3);
  EXPECT_LT(orientationError(), 5e-3);
  // A pure rotation command does not translate the tool centre point.
  EXPECT_LT((plant_.pose().position - start_pose_.position).norm(), 1e-3);
}

TEST_F(ClosedLoopTest, StopsWhenTheCommandStreamDies)
{
  double age = 0.0;
  for (int i = 0; i < 500; ++i) {
    step(twist(0.1, 0.0, 0.0), 0.0);
  }
  // The publisher disappears: the last command just gets older.
  for (int i = 0; i < 1500; ++i) {
    age += kDt;
    step(twist(0.1, 0.0, 0.0), age);
  }
  const Eigen::Vector3d settled = plant_.pose().position;
  EXPECT_TRUE(core_.reference().commandTimedOut());
  EXPECT_LT(core_.reference().twist().norm(), 1e-9);
  for (int i = 0; i < 500; ++i) {
    age += kDt;
    step(twist(0.1, 0.0, 0.0), age);
  }
  EXPECT_LT((plant_.pose().position - settled).norm(), 1e-3);
  // It moved for about 0.5 s + the 0.2 s timeout, not for 2.5 s.
  EXPECT_LT((settled - start_pose_.position).x(), 0.09);
}

TEST_F(ClosedLoopTest, ForceStaysBoundedWhenTheRobotIsBlocked)
{
  // The arm cannot move (e.g. it rests against a table) while the operator
  // keeps commanding motion into the obstacle.
  const double max_lead = core_.reference().config().max_position_lead;
  double worst_force = 0.0;
  for (int i = 0; i < 5000; ++i) {
    step(twist(0.0, 0.0, -0.2), 0.0, true);
    worst_force = std::max(worst_force, core_.wrench().head<3>().norm());
    EXPECT_LE(positionError(), max_lead + 1e-9);
  }
  EXPECT_LE(worst_force, core_.impedance().max_force + 1e-9);
  // Spring force of the leash + damper feed-forward, far below the 50 N cap.
  EXPECT_LT(core_.wrench().head<3>().norm(), 500.0 * max_lead + 44.8 * 0.2 + 1e-6);

  // Once released the arm catches up without overshooting the reference wildly.
  double worst_speed = 0.0;
  for (int i = 0; i < 2000; ++i) {
    step(Vector6d::Zero());
    worst_speed = std::max(worst_speed, (core_.model().jacobian() * plant_.dq).head<3>().norm());
  }
  EXPECT_LT(positionError(), 1e-3);
  EXPECT_LT(worst_speed, 0.6);
}

TEST_F(ClosedLoopTest, IsCompliantToExternalForces)
{
  // Push the end effector with 10 N along +x: it must yield by F / K = 2 cm
  // and come back when released.
  core_.model().update(plant_.q);
  Vector6d push = Vector6d::Zero();
  push[0] = 10.0;
  for (int i = 0; i < 3000; ++i) {
    Vector7d torque;
    ASSERT_TRUE(
      core_.updateEffort(plant_.q, plant_.dq, Vector6d::Zero(), false, 0.0, kDt, torque));
    plant_.step(torque, core_.model().jacobian().transpose() * push);
  }
  EXPECT_NEAR((plant_.pose().position - start_pose_.position).x(), 10.0 / 500.0, 2e-3);
  for (int i = 0; i < 3000; ++i) {
    step(Vector6d::Zero());
  }
  EXPECT_LT((plant_.pose().position - start_pose_.position).norm(), 1e-3);
}

TEST_F(ClosedLoopTest, SoftJointLimitsKeepTheArmInsideItsRange)
{
  // Drive straight up until the arm is stretched: the elbow (joint 4) runs
  // towards its upper limit.
  const Vector7d lower = core_.model().lowerLimits();
  const Vector7d upper = core_.model().upperLimits();
  for (int i = 0; i < 12000; ++i) {
    step(twist(0.15, 0.0, 0.2));
    for (int j = 0; j < citc::kNumJoints; ++j) {
      ASSERT_GT(plant_.q[j], lower[j]) << "joint " << j << " at step " << i;
      ASSERT_LT(plant_.q[j], upper[j]) << "joint " << j << " at step " << i;
    }
  }
  EXPECT_TRUE(plant_.q.allFinite());
  EXPECT_LT(plant_.dq.cwiseAbs().maxCoeff(), 0.5);
}

TEST_F(ClosedLoopTest, PositionModeFollowsTheReferenceKinematically)
{
  Vector7d q_command = plant_.q;
  for (int i = 0; i < 1500; ++i) {
    ASSERT_TRUE(core_.updatePosition(twist(0.0, -0.1, 0.05), false, 0.0, kDt, q_command));
  }
  for (int i = 0; i < 500; ++i) {
    ASSERT_TRUE(core_.updatePosition(Vector6d::Zero(), false, 0.0, kDt, q_command));
  }
  ASSERT_TRUE(core_.model().update(q_command));
  const Pose reached = core_.model().pose();
  const Pose reference = core_.reference().reference();
  EXPECT_LT((reached.position - reference.position).norm(), 1e-4);
  EXPECT_LT(citc::rotationVector(reached.orientation, reference.orientation).norm(), 1e-3);
  EXPECT_NEAR((reached.position - start_pose_.position).y(), -0.15, 5e-3);
  EXPECT_NEAR((reached.position - start_pose_.position).z(), 0.075, 5e-3);
  // The tool keeps its orientation.
  EXPECT_LT(citc::rotationVector(start_pose_.orientation, reached.orientation).norm(), 1e-3);
}

TEST_F(ClosedLoopTest, TwistInTheEndEffectorFrameIsRotatedToTheBase)
{
  // The tool z axis points down in the ready posture: +z in the tool frame is -z in the base.
  Vector7d q_command = plant_.q;
  for (int i = 0; i < 1000; ++i) {
    ASSERT_TRUE(core_.updatePosition(twist(0.0, 0.0, 0.1), true, 0.0, kDt, q_command));
  }
  const Eigen::Vector3d motion = core_.reference().reference().position - start_pose_.position;
  EXPECT_LT(motion.z(), -0.08);
  EXPECT_NEAR(motion.x(), 0.0, 1e-3);
  EXPECT_NEAR(motion.y(), 0.0, 1e-3);
}

}  // namespace

int main(int argc, char ** argv)
{
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
