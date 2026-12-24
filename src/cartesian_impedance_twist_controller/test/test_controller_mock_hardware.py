# Copyright 2026 Bravo Robots
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Smoke test of the controller plugin inside a real controller manager.

The controller is loaded on ros2_control mock hardware (position interface), a
twist is streamed to it and the reported end-effector pose must move accordingly
and stop when the stream ends.
"""
import os
import time
import unittest

from geometry_msgs.msg import PoseStamped, TwistStamped
import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import pytest
import rclpy

CONTROLLER = '/cartesian_impedance_twist_controller'
HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.launch_test
def generate_test_description():
    with open(os.path.join(HERE, 'urdf', 'fr3_mock_hardware.urdf')) as urdf_file:
        robot_description = urdf_file.read()

    # The controller manager takes the robot description from the topic of this node.
    state_publisher = launch_ros.actions.Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description}],
        output='screen',
    )
    control_node = launch_ros.actions.Node(
        package='controller_manager',
        executable='ros2_control_node',
        parameters=[
            os.path.join(HERE, 'config', 'test_controllers.yaml'),
            {'robot_description': robot_description},
        ],
        output='screen',
    )
    spawner = launch_ros.actions.Node(
        package='controller_manager',
        executable='spawner',
        arguments=['cartesian_impedance_twist_controller', '--controller-manager-timeout', '30'],
        output='screen',
    )
    return launch.LaunchDescription([
        state_publisher,
        control_node,
        spawner,
        launch_testing.actions.ReadyToTest(),
    ])


class TestControllerOnMockHardware(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node('test_cartesian_impedance_twist_controller')
        self.pose = None
        self.node.create_subscription(
            PoseStamped, CONTROLLER + '/current_pose', self._on_pose, 10)
        self.publisher = self.node.create_publisher(
            TwistStamped, CONTROLLER + '/cmd_twist', 1)

    def tearDown(self):
        self.node.destroy_node()

    def _on_pose(self, msg):
        self.pose = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)

    def _spin(self, duration, twist=None):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            if twist is not None:
                msg = TwistStamped()
                msg.header.stamp = self.node.get_clock().now().to_msg()
                msg.header.frame_id = 'fr3_link0'
                msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = twist
                self.publisher.publish(msg)
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def test_follows_a_twist_and_stops(self):
        # The controller needs a moment to be loaded, configured and activated.
        deadline = time.monotonic() + 60.0
        while self.pose is None and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.assertIsNotNone(self.pose, 'the controller does not publish its pose')
        self._spin(0.5)
        start = self.pose
        # Franka "ready" posture with the hand: TCP at about (0.307, 0, 0.487).
        self.assertAlmostEqual(start[0], 0.307, delta=0.003)
        self.assertAlmostEqual(start[1], 0.0, delta=0.003)
        self.assertAlmostEqual(start[2], 0.487, delta=0.003)

        # 1.5 s at 0.1 m/s along +y; then the stream stops and so must the robot
        # (after the 0.2 s command timeout).
        self._spin(1.5, twist=(0.0, 0.1, 0.0))
        self._spin(1.5)
        moved = [self.pose[i] - start[i] for i in range(3)]
        self.assertAlmostEqual(moved[1], 0.1 * 1.7, delta=0.03)
        self.assertAlmostEqual(moved[0], 0.0, delta=0.003)
        self.assertAlmostEqual(moved[2], 0.0, delta=0.003)

        stopped = self.pose
        self._spin(1.0)
        for i in range(3):
            self.assertAlmostEqual(self.pose[i], stopped[i], delta=1e-4)
