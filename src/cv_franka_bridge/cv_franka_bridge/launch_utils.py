"""Pieces shared by teleop.launch.py and teleop_gazebo.launch.py."""
import os

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml

# Name of the node of franka_gripper: its actions and joint states live below it.
GRIPPER_NAME = 'franka_gripper'

# Highest damping_ratio.rotation that is stable in Gazebo without the hand. The last link
# alone has almost no inertia (6e-5 kg m^2) and Gazebo does not model the one of the motor:
# with the usual value (0.7) joint 7 vibrates at 1 kHz and shakes the whole arm.
BARE_FLANGE_ROTATION_DAMPING = 0.1


def is_true(context, name):
    """Return the value of a boolean launch argument."""
    return LaunchConfiguration(name).perform(context).strip().lower() in ('true', '1', 'yes')


def adapt_controllers_file(source, target, arm_id, base_link, ee_link, load_gripper=True):
    """
    Write to `target` the controller parameters of `source` for the selected robot.

    The Gazebo plugin reads its parameters from one file, so what depends on the launch
    arguments (controlled chain and names of the finger joints) has to be written there.
    Without the gripper the rotational damping is limited, see BARE_FLANGE_ROTATION_DAMPING.
    """
    with open(source) as source_file:
        config = yaml.safe_load(source_file)
    controller = config.setdefault('cartesian_impedance_twist_controller', {})
    parameters = controller.setdefault('ros__parameters', {})
    parameters.update({'base_link': base_link, 'ee_link': ee_link})
    if not load_gripper:
        damping = parameters.setdefault('damping_ratio', {})
        damping['rotation'] = min(
            damping.get('rotation', BARE_FLANGE_ROTATION_DAMPING), BARE_FLANGE_ROTATION_DAMPING)
    gripper = config.get('gripper_effort_controller')
    if gripper:
        gripper['ros__parameters']['joints'] = [
            f'{arm_id}_finger_joint1', f'{arm_id}_finger_joint2']
    with open(target, 'w') as target_file:
        yaml.safe_dump(config, target_file, sort_keys=False)


def rviz_node(fixed_frame):
    """
    Return an RViz node with the teleoperation configuration (config/teleop.rviz).

    It shows the robot, the reference pose of the controller and the annotated camera
    image (/cv_image). The fixed frame is passed explicitly: franka_description's own
    configuration uses 'base', which does not exist in every URDF (not in the Gazebo
    one, whose root is 'world'), and without it RViz cannot draw the robot.
    """
    return Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['--display-config', os.path.join(
            get_package_share_directory('cv_franka_bridge'), 'config', 'teleop.rviz'),
            '--fixed-frame', fixed_frame],
    )


def camera_arguments():
    """Launch arguments that select the camera."""
    return [
        DeclareLaunchArgument(
            'camera_type', default_value='stereo',
            description="'stereo': RealSense, hand tracked in x, y, z. "
                        "'mono': normal camera (e.g. laptop webcam), x, y only."),
        DeclareLaunchArgument(
            'video_device', default_value='/dev/video0',
            description='Video device of the normal camera (camera_type:=mono).'),
        DeclareLaunchArgument(
            'video_pixel_format', default_value='mjpeg2rgb',
            description="usb_cam pixel format (camera_type:=mono), e.g. 'yuyv2rgb'."),
    ]


def operator_nodes(context, arm_id, base_link, ee_link, gripper_mode,
                   extra_bridge_parameters=None):
    """
    Camera + hand tracking and the teleoperation bridge, as selected by the launch arguments.

    Uses the launch arguments use_camera, camera_type, video_device, video_pixel_format,
    use_teleop and teleop_file.
    """
    nodes = []
    if is_true(context, 'use_camera'):
        nodes.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('handcv'), 'launch', 'camera.launch.py')),
            launch_arguments={
                name: LaunchConfiguration(name).perform(context)
                for name in ('camera_type', 'video_device', 'video_pixel_format')
            }.items(),
        ))

    if is_true(context, 'use_teleop'):
        parameters = {
            'base_frame': base_link,
            'ee_frame': ee_link,
            'gripper_mode': gripper_mode,
            'gripper_namespace': GRIPPER_NAME,
            'gripper_joint_names': [arm_id + '_finger_joint1', arm_id + '_finger_joint2'],
        }
        parameters.update(extra_bridge_parameters or {})
        nodes.append(Node(
            package='cv_franka_bridge',
            executable='cv_franka_bridge',
            name='cv_franka_bridge',
            output='screen',
            parameters=[LaunchConfiguration('teleop_file').perform(context), parameters],
        ))
    return nodes
