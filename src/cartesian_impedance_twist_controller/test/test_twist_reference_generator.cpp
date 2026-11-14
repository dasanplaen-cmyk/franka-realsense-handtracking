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

#include <gtest/gtest.h>

#include <cmath>

#include "cartesian_impedance_twist_controller/cartesian_impedance_law.hpp"
#include "cartesian_impedance_twist_controller/math_utils.hpp"
#include "cartesian_impedance_twist_controller/twist_reference_generator.hpp"

namespace citc = cartesian_impedance_twist_controller;
using citc::Pose;
using citc::Vector6d;

namespace
{
constexpr double kDt = 0.001;

Vector6d twist(double vx, double vy, double vz, double wx = 0.0, double wy = 0.0, double wz = 0.0)
{
  Vector6d out;
  out << vx, vy, vz, wx, wy, wz;
  return out;
}

Pose startPose()
{
  Pose pose;
  pose.position << 0.4, 0.0, 0.5;
  pose.orientation = Eigen::Quaterniond(Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitX()));
  return pose;
}
}  // namespace

TEST(MathUtils, RotationVectorIsInverseOfExpMap)
{
  const Eigen::Quaterniond from(Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, 3).normalized()));
  const Eigen::Vector3d r(0.2, -0.3, 0.1);
  const Eigen::Quaterniond to = citc::expMap(r) * from;
  EXPECT_TRUE(citc::rotationVector(from, to).isApprox(r, 1e-9));
  // The sign of a quaternion does not matter.
  Eigen::Quaterniond flipped = to;
  flipped.coeffs() = -flipped.coeffs();
  EXPECT_TRUE(citc::rotationVector(from, flipped).isApprox(r, 1e-9));
  EXPECT_TRUE(citc::rotationVector(from, from).isZero(1e-12));
}

TEST(TwistReferenceGenerator, HoldsThePoseWithoutCommands)
{
  citc::TwistReferenceGenerator generator;
  const Pose start = startPose();
  generator.reset(start);
  for (int i = 0; i < 1000; ++i) {
    generator.update(Vector6d::Zero(), 1e9, start, kDt);
  }
  EXPECT_TRUE(generator.reference().position.isApprox(start.position, 1e-12));
  EXPECT_TRUE(generator.twist().isZero(1e-12));
  EXPECT_TRUE(generator.commandTimedOut());
}

TEST(TwistReferenceGenerator, LimitsVelocityAndAcceleration)
{
  citc::TwistReferenceConfig config;
  config.max_linear_velocity = 0.2;
  config.max_linear_acceleration = 1.0;
  config.max_position_lead = 10.0;  // leash not under test here
  citc::TwistReferenceGenerator generator;
  generator.setConfig(config);
  Pose measured = startPose();
  generator.reset(measured);

  double previous_speed = 0.0;
  for (int i = 0; i < 1000; ++i) {
    generator.update(twist(5.0, 0.0, 0.0), 0.0, measured, kDt);
    const double speed = generator.twist().head<3>().norm();
    EXPECT_LE(speed, config.max_linear_velocity + 1e-9);
    EXPECT_LE(std::abs(speed - previous_speed), config.max_linear_acceleration * kDt + 1e-9);
    previous_speed = speed;
  }
  // 0.2 s ramp (0.02 m) + 0.8 s at 0.2 m/s (0.16 m)
  EXPECT_NEAR(generator.reference().position.x() - measured.position.x(), 0.18, 1e-3);
  EXPECT_NEAR(generator.reference().position.y(), measured.position.y(), 1e-12);
}

TEST(TwistReferenceGenerator, StopsSmoothlyWhenCommandsTimeOut)
{
  citc::TwistReferenceConfig config;
  config.command_timeout = 0.1;
  config.max_position_lead = 10.0;
  citc::TwistReferenceGenerator generator;
  generator.setConfig(config);
  const Pose measured = startPose();
  generator.reset(measured);

  double age = 0.0;
  for (int i = 0; i < 500; ++i) {
    generator.update(twist(0.1, 0.0, 0.0), 0.0, measured, kDt);
  }
  EXPECT_NEAR(generator.twist().x(), 0.1, 1e-9);
  // No new command any more: the age grows.
  double previous_speed = generator.twist().x();
  for (int i = 0; i < 1000; ++i) {
    age += kDt;
    generator.update(twist(0.1, 0.0, 0.0), age, measured, kDt);
    const double speed = generator.twist().x();
    EXPECT_LE(previous_speed - speed, config.max_linear_acceleration * kDt + 1e-9);
    previous_speed = speed;
  }
  EXPECT_TRUE(generator.commandTimedOut());
  EXPECT_NEAR(generator.twist().head<3>().norm(), 0.0, 1e-9);
}

TEST(TwistReferenceGenerator, IgnoresInvalidCommands)
{
  citc::TwistReferenceGenerator generator;
  const Pose measured = startPose();
  generator.reset(measured);
  Vector6d bad = twist(0.1, 0.0, 0.0);
  bad[1] = std::nan("");
  for (int i = 0; i < 100; ++i) {
    generator.update(bad, 0.0, measured, kDt);
  }
  EXPECT_TRUE(generator.reference().position.isApprox(measured.position, 1e-12));
  EXPECT_TRUE(generator.reference().position.allFinite());
}

TEST(TwistReferenceGenerator, LeashBoundsTheLeadOverABlockedRobot)
{
  citc::TwistReferenceConfig config;
  config.max_position_lead = 0.05;
  config.max_orientation_lead = 0.2;
  citc::TwistReferenceGenerator generator;
  generator.setConfig(config);
  const Pose measured = startPose();  // the robot never moves
  generator.reset(measured);
  for (int i = 0; i < 5000; ++i) {
    generator.update(twist(0.2, 0.0, 0.0, 0.0, 0.0, 0.5), 0.0, measured, kDt);
    const double lead = (generator.reference().position - measured.position).norm();
    const double rotation_lead =
      citc::rotationVector(measured.orientation, generator.reference().orientation).norm();
    EXPECT_LE(lead, config.max_position_lead + 1e-9);
    EXPECT_LE(rotation_lead, config.max_orientation_lead + 1e-9);
  }
  EXPECT_TRUE(generator.positionLeashActive());
  EXPECT_TRUE(generator.orientationLeashActive());
}

TEST(TwistReferenceGenerator, WorkspaceBoxBlocksOutwardMotionOnly)
{
  citc::TwistReferenceConfig config;
  config.max_position_lead = 10.0;
  config.workspace_min << 0.3, -0.2, 0.2;
  config.workspace_max << 0.6, 0.2, 0.8;
  citc::TwistReferenceGenerator generator;
  generator.setConfig(config);

  // Inside the box: the reference stops at the border.
  Pose measured = startPose();
  generator.reset(measured);
  for (int i = 0; i < 3000; ++i) {
    generator.update(twist(0.2, 0.0, 0.0), 0.0, measured, kDt);
  }
  EXPECT_NEAR(generator.reference().position.x(), 0.6, 1e-9);
  EXPECT_TRUE(generator.workspaceLimitActive());
  EXPECT_LE(generator.twist().x(), 1e-12);

  // Started outside the box: it is never pulled in, may not go further out,
  // but can be driven back inside.
  measured.position << 0.7, 0.0, 0.5;
  generator.reset(measured);
  generator.update(Vector6d::Zero(), 0.0, measured, kDt);
  EXPECT_NEAR(generator.reference().position.x(), 0.7, 1e-12);
  for (int i = 0; i < 500; ++i) {
    generator.update(twist(0.2, 0.0, 0.0), 0.0, measured, kDt);
  }
  EXPECT_NEAR(generator.reference().position.x(), 0.7, 1e-9);
  for (int i = 0; i < 2000; ++i) {
    generator.update(twist(-0.2, 0.0, 0.0), 0.0, measured, kDt);
  }
  EXPECT_LT(generator.reference().position.x(), 0.6);
}

TEST(TwistReferenceGenerator, IntegratesAngularVelocityInTheBaseFrame)
{
  citc::TwistReferenceConfig config;
  config.max_angular_velocity = 1.0;
  config.max_angular_acceleration = 1000.0;
  config.max_orientation_lead = 10.0;
  citc::TwistReferenceGenerator generator;
  generator.setConfig(config);
  const Pose measured = startPose();
  generator.reset(measured);
  for (int i = 0; i < 1000; ++i) {
    generator.update(twist(0.0, 0.0, 0.0, 0.0, 0.0, 0.5), 0.0, measured, kDt);
  }
  const Eigen::Vector3d rotation =
    citc::rotationVector(measured.orientation, generator.reference().orientation);
  EXPECT_NEAR(rotation.z(), 0.5, 1e-3);
  EXPECT_NEAR(rotation.x(), 0.0, 1e-9);
  EXPECT_NEAR(rotation.y(), 0.0, 1e-9);
  EXPECT_NEAR(generator.reference().orientation.norm(), 1.0, 1e-12);
}

TEST(TorqueSaturation, LimitsRateAndMagnitude)
{
  citc::TorqueSaturation saturation;
  saturation.configure(citc::Vector7d::Constant(5.0), 1000.0);
  saturation.reset();
  citc::Vector7d desired = citc::Vector7d::Constant(100.0);
  desired[3] = std::nan("");
  citc::Vector7d previous = citc::Vector7d::Zero();
  for (int i = 0; i < 20; ++i) {
    const citc::Vector7d out = saturation.apply(desired, kDt);
    EXPECT_TRUE(out.allFinite());
    EXPECT_LE((out - previous).cwiseAbs().maxCoeff(), 1.0 + 1e-12);
    EXPECT_LE(out.cwiseAbs().maxCoeff(), 5.0 + 1e-12);
    previous = out;
  }
  EXPECT_NEAR(previous[0], 5.0, 1e-12);
  EXPECT_NEAR(previous[3], 0.0, 1e-12);
}

int main(int argc, char ** argv)
{
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
