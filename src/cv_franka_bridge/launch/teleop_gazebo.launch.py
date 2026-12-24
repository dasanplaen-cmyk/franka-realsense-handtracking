"""
Hand teleoperation of the Franka FR3 in Gazebo (with physics).

The cartesian_impedance_twist_controller runs in torque mode, exactly as on the real
robot: the Franka Gazebo hardware (franka_gazebo_hardware/FrankaGazeboHardwareInterface,
loaded by gz_ros2_control) compensates gravity like the Franka controller does, and the
controller adds the Cartesian impedance.
Scenes (argument `scene`):
  + table (default) - the robot on a table with a red, a green and a blue cube
                      (worlds/table_cubes.sdf). The table surface is z = 0 in the
                      robot base frame.
  + empty           - the robot on the floor of an empty world.

The gripper closes / opens by applying a force to both fingers.

  ros2 launch cv_franka_bridge teleop_gazebo.launch.py
  ros2 launch cv_franka_bridge teleop_gazebo.launch.py use_camera:=false use_teleop:=false
  ros2 launch cv_franka_bridge teleop_gazebo.launch.py gz_gui:=false        # headless

Requires franka_ros2 (jazzy branch: franka_gazebo_bringup, franka_gazebo_hardware,
gz_ros2_control) and Gazebo Harmonic (`gz sim`). ros_gz is not needed: Gazebo is started
directly and the robot is inserted with Gazebo's own `create` service.

Details:
- The robot is built from franka_gazebo_bringup/urdf/franka_arm.gazebo.xacro (since
  franka_ros2 for Jazzy, franka_description no longer contains the ros2_control / Gazebo
  blocks). That xacro hard-codes the controller parameter file of the Gazebo plugin
  (franka_gazebo_bringup/config/franka_gazebo_controllers.yaml); this launch file
  replaces it in the generated URDF with `controllers_file`.
- The joint_state_broadcaster runs inside Gazebo and stamps with the simulation
  time. It publishes on a local topic and joint_state_publisher re-publishes
  /joint_states with the wall clock, so RViz and TF work without a /clock bridge.
"""
import os
import re
import shutil
import tempfile

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from cv_franka_bridge.launch_utils import (
    adapt_controllers_file, camera_arguments, GRIPPER_NAME, is_true, operator_nodes, rviz_node)
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
    SetEnvironmentVariable,
    Shutdown,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def gazebo_commands():
    """Gazebo Fortress uses `ign`, newer releases `gz`."""
    if shutil.which('ign'):
        return ['ign', 'gazebo'], 'ign', 'ignition.msgs'
    if shutil.which('gz'):
        return ['gz', 'sim'], 'gz', 'gz.msgs'
    raise RuntimeError("Gazebo not found: neither 'ign' nor 'gz' is on the PATH")


def actuate_second_finger(urdf, arm_id):
    """
    Add the second finger to the ros2_control block of the URDF.

    The second finger of the Franka Hand mimics the first one, but the <mimic> tag is
    not enforced on effort-driven joints in Gazebo: left alone the finger would slide
    freely and nothing could be grasped. Declaring it in ros2_control lets the gripper
    controller push both fingers.
    """
    first = f'<joint name="{arm_id}_finger_joint1">'
    second = f'<joint name="{arm_id}_finger_joint2"'
    control = re.search(r'<ros2_control\b.*?</ros2_control>', urdf, flags=re.DOTALL)
    if control is None or first not in control.group(0) or second in control.group(0):
        return urdf
    # mimic="false": since ros2_control for Jazzy, a joint with <mimic> in the URDF
    # cannot have command interfaces unless its mimic behaviour is disabled here.
    block = (
        f'\n    {second} mimic="false">\n'
        '      <command_interface name="effort"/>\n'
        '      <state_interface name="position">\n'
        '        <param name="initial_value">0.0</param>\n'
        '      </state_interface>\n'
        '      <state_interface name="velocity"/>\n'
        '      <state_interface name="effort"/>\n'
        '    </joint>\n  ')
    end = control.end() - len('</ros2_control>')
    return urdf[:end] + block + urdf[end:]


def prepend_path(name, *paths):
    current = os.environ.get(name, '')
    return SetEnvironmentVariable(
        name, os.pathsep.join([p for p in list(paths) + [current] if p]))


def launch_setup(context, *args, **kwargs):
    arm_id = LaunchConfiguration('arm_id').perform(context)
    load_gripper = is_true(context, 'load_gripper')
    controllers_file = LaunchConfiguration('controllers_file').perform(context)
    scene = LaunchConfiguration('scene').perform(context).strip().lower()
    scenes = {
        # scene: (world file, world name, height of the robot base [m])
        'table': (os.path.join(get_package_share_directory('cv_franka_bridge'), 'worlds',
                               'table_cubes.sdf'), 'table_cubes', 0.75),
        'empty': ('empty.sdf', 'empty', 0.0),
    }
    if scene not in scenes:
        raise RuntimeError(f"scene must be one of {sorted(scenes)}, got '{scene}'")
    world, world_name, robot_z = scenes[scene]
    gazebo, gz_tool, gz_msgs = gazebo_commands()

    # Controlled frame: the tool centre point of the hand, or the flange without it.
    ee_link = LaunchConfiguration('ee_link').perform(context)
    if not ee_link:
        ee_link = arm_id + ('_hand_tcp' if load_gripper else '_link8')
    base_link = arm_id + '_link0'
    # Fixed names for the generated files keep /tmp clean.
    urdf_path = os.path.join(tempfile.gettempdir(), f'{arm_id}_teleop_gazebo.urdf')
    controllers_path = os.path.join(tempfile.gettempdir(), f'{arm_id}_teleop_gazebo.yaml')
    adapt_controllers_file(
        controllers_file, controllers_path, arm_id, base_link, ee_link, load_gripper)

    # ------------------------------------------------------------------ robot model
    description_share = get_package_share_directory('franka_description')
    robot_description = xacro.process_file(
        os.path.join(get_package_share_directory('franka_gazebo_bringup'),
                     'urdf', 'franka_arm.gazebo.xacro'),
        mappings={
            'robot_type': arm_id,
            'hand': 'true' if load_gripper else 'false',
            # Effort interfaces + gravity compensation in FrankaGazeboHardwareInterface.
            'gazebo_effort': 'true',
            # The robot is fixed to the world link: its height goes in the model itself.
            'xyz': f'0 0 {robot_z}',
        }).toprettyxml(indent='  ')
    robot_description, replaced = re.subn(
        r'<parameters>[^<]*</parameters>', f'<parameters>{controllers_path}</parameters>',
        robot_description, count=1)
    if replaced != 1:
        raise RuntimeError(
            'The URDF has no <parameters> tag for the Gazebo ros2_control plugin: is '
            'franka_description built with Gazebo support?')
    if load_gripper:
        robot_description = actuate_second_finger(robot_description, arm_id)
    # Gazebo inserts the robot from a file.
    with open(urdf_path, 'w') as urdf_file:
        urdf_file.write(robot_description)

    # ------------------------------------------------------------------ simulator
    # Meshes are referenced as package://franka_description/..., the Gazebo plugin
    # library is found through the library path.
    resources = os.path.dirname(description_share)
    plugin_lib = os.path.join(get_package_prefix('gz_ros2_control'), 'lib')
    actions = [
        prepend_path('IGN_GAZEBO_RESOURCE_PATH', resources),
        prepend_path('GZ_SIM_RESOURCE_PATH', resources),
        prepend_path('IGN_GAZEBO_SYSTEM_PLUGIN_PATH',
                     plugin_lib, os.environ.get('LD_LIBRARY_PATH', '')),
        prepend_path('GZ_SIM_SYSTEM_PLUGIN_PATH',
                     plugin_lib, os.environ.get('LD_LIBRARY_PATH', '')),
    ]

    gazebo_cmd = gazebo + ['-r', world]
    if not is_true(context, 'gz_gui'):
        gazebo_cmd.insert(len(gazebo), '-s')
    actions.append(ExecuteProcess(cmd=gazebo_cmd, output='screen', on_exit=Shutdown()))

    # Insert the robot as soon as Gazebo answers.
    request = f'sdf_filename: "{urdf_path}", name: "{arm_id}"'
    spawn_script = (
        f'for i in $(seq 1 120); do '
        f'{gz_tool} service -s /world/{world_name}/create '
        f'--reqtype {gz_msgs}.EntityFactory --reptype {gz_msgs}.Boolean --timeout 3000 '
        f"--req '{request}' 2>/dev/null | grep -q 'data: true' "
        f'&& echo "Robot inserted in Gazebo" && exit 0; sleep 1; done; '
        f'echo "Could not insert the robot in Gazebo (world /world/{world_name})"; exit 1')
    actions.append(ExecuteProcess(cmd=['bash', '-c', spawn_script], output='screen'))

    # ------------------------------------------------------------------ ROS side
    actions += [
        # The Gazebo plugin reads the robot description from this node.
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description}],
        ),
        Node(
            package='joint_state_publisher',
            executable='joint_state_publisher',
            name='joint_state_publisher',
            parameters=[{
                'source_list': ['joint_state_broadcaster/joint_states',
                                GRIPPER_NAME + '/joint_states'],
                'rate': 100,
            }],
        ),
    ]
    controllers = ['joint_state_broadcaster', 'cartesian_impedance_twist_controller']
    if load_gripper:
        controllers.append('gripper_effort_controller')
    for controller in controllers:
        actions.append(Node(
            package='controller_manager',
            executable='spawner',
            arguments=[controller, '--controller-manager-timeout', '120'],
            output='screen',
        ))

    if is_true(context, 'use_rviz'):
        actions.append(rviz_node(base_link))

    # -------------------------------------------------------------- operator side
    bridge_parameters = {
        # Force on each finger [N]: positive opens, negative closes (grasps).
        'gripper_command_topic': '/gripper_effort_controller/commands',
        'gripper_open_command': [5.0, 5.0],
        'gripper_close_command': [-10.0, -10.0],
    }
    if scene == 'table':
        # The table surface is z = 0 in the robot base frame: let the hand reach the cubes.
        bridge_parameters['workspace_min'] = [0.25, -0.45, 0.01]
    actions += operator_nodes(
        context, arm_id, base_link, ee_link,
        gripper_mode='topic' if load_gripper else 'none',
        extra_bridge_parameters=bridge_parameters)
    return actions


def generate_launch_description():
    bridge_share = get_package_share_directory('cv_franka_bridge')
    return LaunchDescription([
        DeclareLaunchArgument(
            'arm_id', default_value='fr3',
            description='ID of the type of arm used. Supported values: fr3, fp3'),
        DeclareLaunchArgument(
            'load_gripper', default_value='true',
            description='Use the Franka Hand as end effector.'),
        DeclareLaunchArgument(
            'ee_link', default_value='',
            description='Controlled frame. Default: <arm_id>_hand_tcp with the gripper, '
                        '<arm_id>_link8 without it.'),
        DeclareLaunchArgument(
            'gz_gui', default_value='true',
            description='Open the Gazebo window (false: run the simulation headless).'),
        DeclareLaunchArgument(
            'scene', default_value='table',
            description="'table': robot on a table with three coloured cubes; "
                        "'empty': robot on the floor of an empty world."),
        DeclareLaunchArgument(
            'use_rviz', default_value='true', description='Visualize the robot in RViz.'),
        DeclareLaunchArgument(
            'use_camera', default_value='true',
            description='Start the camera and the hand tracking node.'),
        DeclareLaunchArgument(
            'use_teleop', default_value='true',
            description='Start the bridge that converts the hand motion into twist commands.'),
        DeclareLaunchArgument(
            'controllers_file',
            default_value=os.path.join(bridge_share, 'config', 'teleop_controllers_gazebo.yaml'),
            description='ros2_control parameters loaded by the Gazebo plugin.'),
        DeclareLaunchArgument(
            'teleop_file',
            default_value=os.path.join(bridge_share, 'config', 'teleop.yaml'),
            description='Parameters of the teleoperation bridge.'),
        *camera_arguments(),
        OpaqueFunction(function=launch_setup),
    ])
