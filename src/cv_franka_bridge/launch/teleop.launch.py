"""
Hand teleoperation of the Franka FR3 with a Cartesian impedance (twist) controller.

Starts, for the robot:   robot_state_publisher, ros2_control (franka_hardware or mock
                         hardware), joint state broadcasters, the gripper and the
                         cartesian_impedance_twist_controller;
for the operator side:   the camera + hand tracking (handcv) and the bridge that turns
                         the hand motion into twist commands.

Real robot:
  ros2 launch cv_franka_bridge teleop.launch.py use_fake_hardware:=false robot_ip:=<ip>
RViz only (no robot, no physics):
  ros2 launch cv_franka_bridge teleop.launch.py use_fake_hardware:=true
Simulation with physics: see teleop_gazebo.launch.py.
"""
import os

from ament_index_python.packages import get_package_share_directory
from cv_franka_bridge.launch_utils import (
    camera_arguments, GRIPPER_NAME, is_true, operator_nodes, rviz_node)
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    Shutdown,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def launch_setup(context, *args, **kwargs):
    robot_ip = LaunchConfiguration('robot_ip').perform(context)
    arm_id = LaunchConfiguration('arm_id').perform(context)
    use_fake_hardware = is_true(context, 'use_fake_hardware')
    load_gripper = is_true(context, 'load_gripper')
    use_rviz = is_true(context, 'use_rviz')

    bridge_share = get_package_share_directory('cv_franka_bridge')

    # ------------------------------------------------------------------ robot model
    # Since franka_ros2 for Jazzy the ros2_control block (franka_hardware or mock
    # components) lives in franka_bringup, not in franka_description.
    xacro_file = os.path.join(
        get_package_share_directory('franka_bringup'), 'urdf', 'franka_arm.urdf.xacro')
    robot_description = xacro.process_file(
        xacro_file,
        mappings={
            'robot_type': arm_id,
            'robot_ip': robot_ip,
            'hand': 'true' if load_gripper else 'false',
            'use_fake_hardware': 'true' if use_fake_hardware else 'false',
            'fake_sensor_commands': 'false',
        }).toprettyxml(indent='  ')

    # Controlled frame: the tool centre point of the hand, or the flange without it.
    ee_link = LaunchConfiguration('ee_link').perform(context)
    if not ee_link:
        ee_link = arm_id + ('_hand_tcp' if load_gripper else '_link8')
    base_link = arm_id + '_link0'

    # ---------------------------------------------------------------- ros2_control
    controller_parameters = [
        LaunchConfiguration('controllers_file').perform(context),
    ]
    if use_fake_hardware:
        # Mock hardware cannot simulate torques: follow the reference kinematically.
        controller_parameters.append(
            os.path.join(bridge_share, 'config', 'teleop_controllers_fake_hardware.yaml'))
    controller_parameters += [
        {'robot_description': robot_description},
        {'robot_type': arm_id},    # franka_robot_state_broadcaster
        {'load_gripper': load_gripper},
        {'base_link': base_link},
        {'ee_link': ee_link},
    ]

    nodes = [
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description}],
        ),
        Node(
            package='controller_manager',
            executable='ros2_control_node',
            parameters=controller_parameters,
            remappings=[('joint_states', 'franka/joint_states')],
            output={'stdout': 'screen', 'stderr': 'screen'},
            on_exit=Shutdown(),
        ),
        Node(
            package='joint_state_publisher',
            executable='joint_state_publisher',
            name='joint_state_publisher',
            parameters=[{
                'source_list': ['franka/joint_states', GRIPPER_NAME + '/joint_states'],
                'rate': 30,
            }],
        ),
        Node(
            package='controller_manager',
            executable='spawner',
            arguments=['joint_state_broadcaster'],
            output='screen',
        ),
        Node(
            package='controller_manager',
            executable='spawner',
            arguments=['cartesian_impedance_twist_controller'],
            output='screen',
        ),
    ]

    if not use_fake_hardware:
        nodes.append(Node(
            package='controller_manager',
            executable='spawner',
            arguments=['franka_robot_state_broadcaster'],
            output='screen',
        ))
        if load_gripper:
            nodes.append(IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('franka_gripper'), 'launch',
                    'gripper.launch.py')),
                launch_arguments={
                    'robot_ip': robot_ip,
                    'use_fake_hardware': 'false',
                    'robot_type': arm_id,
                    'namespace': '',
                }.items(),
            ))

    if use_rviz:
        nodes.append(rviz_node(base_link))

    # -------------------------------------------------------------- operator side
    if not load_gripper:
        gripper_mode = 'none'
    elif use_fake_hardware:
        gripper_mode = 'fake'   # the bridge animates the fingers in RViz
    else:
        gripper_mode = 'franka'
    nodes += operator_nodes(context, arm_id, base_link, ee_link, gripper_mode)

    return nodes


def generate_launch_description():
    bridge_share = get_package_share_directory('cv_franka_bridge')
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_ip', default_value='dont-care',
            description='Hostname or IP address of the robot (real robot only).'),
        DeclareLaunchArgument(
            'arm_id', default_value='fr3',
            description='ID of the type of arm used. Supported values: fer, fr3, fp3'),
        DeclareLaunchArgument(
            'use_fake_hardware', default_value='true',
            description='true: mock hardware, the robot only moves in RViz (kinematic, no '
                        'compliance). false: real robot, Cartesian impedance in torque mode.'),
        DeclareLaunchArgument(
            'load_gripper', default_value='true',
            description='Use the Franka Hand as end effector.'),
        DeclareLaunchArgument(
            'ee_link', default_value='',
            description='Controlled frame. Default: <arm_id>_hand_tcp with the gripper, '
                        '<arm_id>_link8 without it.'),
        DeclareLaunchArgument(
            'use_rviz', default_value='true', description='Visualize the robot in RViz.'),
        DeclareLaunchArgument(
            'use_camera', default_value='true',
            description='Start the camera and the hand tracking node.'),
        DeclareLaunchArgument(
            'use_teleop', default_value='true',
            description='Start the bridge that converts the hand motion into twist commands. '
                        'Set to false to command the controller by hand (ros2 topic pub).'),
        DeclareLaunchArgument(
            'controllers_file',
            default_value=os.path.join(bridge_share, 'config', 'teleop_controllers.yaml'),
            description='ros2_control parameters (controller gains and limits).'),
        DeclareLaunchArgument(
            'teleop_file',
            default_value=os.path.join(bridge_share, 'config', 'teleop.yaml'),
            description='Parameters of the teleoperation bridge.'),
        *camera_arguments(),
        OpaqueFunction(function=launch_setup),
    ])
