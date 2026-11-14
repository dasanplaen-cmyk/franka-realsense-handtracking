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

#include "cartesian_impedance_twist_controller/kdl_robot_model.hpp"

#include <memory>
#include <string>

#include "kdl/chain.hpp"
#include "kdl/chaindynparam.hpp"
#include "kdl/chainfksolverpos_recursive.hpp"
#include "kdl/chainjnttojacsolver.hpp"
#include "kdl/frames.hpp"
#include "kdl/jacobian.hpp"
#include "kdl/jntarray.hpp"
#include "kdl/jntspaceinertiamatrix.hpp"
#include "kdl/tree.hpp"
#include "kdl_parser/kdl_parser.hpp"
#include "urdf/model.h"

namespace cartesian_impedance_twist_controller
{

struct KdlRobotModel::Impl
{
  KDL::Chain chain;
  std::unique_ptr<KDL::ChainFkSolverPos_recursive> fk_solver;
  std::unique_ptr<KDL::ChainJntToJacSolver> jacobian_solver;
  std::unique_ptr<KDL::ChainDynParam> dynamics;
  // Pre-allocated work variables (nothing is allocated in the control loop).
  KDL::JntArray q{kNumJoints};
  KDL::JntArray dq{kNumJoints};
  KDL::JntArray torques{kNumJoints};
  KDL::Jacobian jacobian{kNumJoints};
  KDL::JntSpaceInertiaMatrix mass{kNumJoints};
  KDL::Frame frame;
};

KdlRobotModel::KdlRobotModel()
: impl_(std::make_unique<Impl>())
{
}

KdlRobotModel::~KdlRobotModel() = default;

bool KdlRobotModel::init(
  const std::string & urdf_xml, const std::string & base_link, const std::string & tip_link,
  const Eigen::Vector3d & gravity, std::string & error)
{
  initialized_ = false;
  joint_names_.clear();

  if (urdf_xml.empty()) {
    error = "the robot description is empty";
    return false;
  }
  urdf::Model urdf_model;
  if (!urdf_model.initString(urdf_xml)) {
    error = "the robot description is not a valid URDF";
    return false;
  }
  KDL::Tree tree;
  if (!kdl_parser::treeFromUrdfModel(urdf_model, tree)) {
    error = "could not build a KDL tree from the URDF";
    return false;
  }
  KDL::Chain chain;
  if (!tree.getChain(base_link, tip_link, chain)) {
    error = "no kinematic chain between '" + base_link + "' and '" + tip_link + "' in the URDF";
    return false;
  }
  if (chain.getNrOfJoints() != static_cast<unsigned int>(kNumJoints)) {
    error = "the chain '" + base_link + "' -> '" + tip_link + "' has " +
      std::to_string(chain.getNrOfJoints()) + " moving joints, " + std::to_string(kNumJoints) +
      " are required";
    return false;
  }

  int index = 0;
  for (unsigned int i = 0; i < chain.getNrOfSegments(); ++i) {
    const KDL::Joint & joint = chain.getSegment(i).getJoint();
    if (joint.getType() == KDL::Joint::Fixed) {
      continue;
    }
    const std::string name = joint.getName();
    joint_names_.push_back(name);
    const urdf::JointConstSharedPtr urdf_joint = urdf_model.getJoint(name);
    if (urdf_joint && urdf_joint->limits) {
      if (urdf_joint->type != urdf::Joint::CONTINUOUS) {
        lower_limits_[index] = urdf_joint->limits->lower;
        upper_limits_[index] = urdf_joint->limits->upper;
      }
      if (urdf_joint->limits->velocity > 0.0) {
        velocity_limits_[index] = urdf_joint->limits->velocity;
      }
      if (urdf_joint->limits->effort > 0.0) {
        effort_limits_[index] = urdf_joint->limits->effort;
      }
    }
    ++index;
  }

  impl_->chain = chain;
  impl_->fk_solver = std::make_unique<KDL::ChainFkSolverPos_recursive>(impl_->chain);
  impl_->jacobian_solver = std::make_unique<KDL::ChainJntToJacSolver>(impl_->chain);
  impl_->dynamics = std::make_unique<KDL::ChainDynParam>(
    impl_->chain, KDL::Vector(gravity.x(), gravity.y(), gravity.z()));

  initialized_ = true;
  return update(Vector7d::Zero());
}

bool KdlRobotModel::update(const Vector7d & q)
{
  if (!initialized_) {
    return false;
  }
  impl_->q.data = q;
  if (impl_->fk_solver->JntToCart(impl_->q, impl_->frame) < 0) {
    return false;
  }
  if (impl_->jacobian_solver->JntToJac(impl_->q, impl_->jacobian) < 0) {
    return false;
  }
  pose_.position << impl_->frame.p.x(), impl_->frame.p.y(), impl_->frame.p.z();
  double x = 0.0, y = 0.0, z = 0.0, w = 1.0;
  impl_->frame.M.GetQuaternion(x, y, z, w);
  pose_.orientation = Eigen::Quaterniond(w, x, y, z);
  jacobian_ = impl_->jacobian.data;
  return true;
}

bool KdlRobotModel::computeCoriolis(const Vector7d & q, const Vector7d & dq, Vector7d & coriolis)
{
  if (!initialized_) {
    return false;
  }
  impl_->q.data = q;
  impl_->dq.data = dq;
  if (impl_->dynamics->JntToCoriolis(impl_->q, impl_->dq, impl_->torques) < 0) {
    return false;
  }
  coriolis = impl_->torques.data;
  return true;
}

bool KdlRobotModel::computeGravity(const Vector7d & q, Vector7d & gravity)
{
  if (!initialized_) {
    return false;
  }
  impl_->q.data = q;
  if (impl_->dynamics->JntToGravity(impl_->q, impl_->torques) < 0) {
    return false;
  }
  gravity = impl_->torques.data;
  return true;
}

bool KdlRobotModel::computeMassMatrix(const Vector7d & q, Matrix7d & mass)
{
  if (!initialized_) {
    return false;
  }
  impl_->q.data = q;
  if (impl_->dynamics->JntToMass(impl_->q, impl_->mass) < 0) {
    return false;
  }
  mass = impl_->mass.data;
  return true;
}

}  // namespace cartesian_impedance_twist_controller
