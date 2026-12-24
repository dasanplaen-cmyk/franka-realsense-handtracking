"""Tests of the helpers of the launch files."""
import os

from cv_franka_bridge.launch_utils import adapt_controllers_file

import yaml

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'teleop_controllers_gazebo.yaml')


def test_controllers_file_follows_the_launch_arguments(tmp_path):
    target = tmp_path / 'controllers.yaml'
    adapt_controllers_file(CONFIG, target, 'fer', 'fer_link0', 'fer_link8')
    with open(CONFIG) as source_file:
        expected = yaml.safe_load(source_file)
    result = yaml.safe_load(target.read_text())

    controller = expected['cartesian_impedance_twist_controller']['ros__parameters']
    controller.update({'base_link': 'fer_link0', 'ee_link': 'fer_link8'})
    expected['gripper_effort_controller']['ros__parameters']['joints'] = [
        'fer_finger_joint1', 'fer_finger_joint2']
    assert result == expected       # nothing else changes


def test_rotation_damping_is_limited_without_the_gripper(tmp_path):
    target = tmp_path / 'controllers.yaml'
    adapt_controllers_file(CONFIG, target, 'fr3', 'fr3_link0', 'fr3_link8', load_gripper=False)
    parameters = yaml.safe_load(
        target.read_text())['cartesian_impedance_twist_controller']['ros__parameters']
    assert parameters['damping_ratio'] == {'translation': 1.0, 'rotation': 0.1}


def test_controllers_file_without_a_gripper_controller(tmp_path):
    source, target = tmp_path / 'source.yaml', tmp_path / 'target.yaml'
    source.write_text('controller_manager: {ros__parameters: {update_rate: 1000}}\n')
    adapt_controllers_file(source, target, 'fr3', 'fr3_link0', 'fr3_link8', load_gripper=False)
    result = yaml.safe_load(target.read_text())
    assert result['cartesian_impedance_twist_controller']['ros__parameters'] == {
        'base_link': 'fr3_link0', 'ee_link': 'fr3_link8', 'damping_ratio': {'rotation': 0.1}}
    assert 'gripper_effort_controller' not in result
