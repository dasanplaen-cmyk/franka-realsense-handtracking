"""Pieces shared by teleop.launch.py and teleop_gazebo.launch.py."""
import os

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def is_true(context, name):
    """Return the value of a boolean launch argument."""
    return LaunchConfiguration(name).perform(context).strip().lower() in ('true', '1', 'yes')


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
            'gripper_namespace': arm_id + '_gripper',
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
