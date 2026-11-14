"""
Launch the camera and the hand tracking node.

camera_type:=stereo  RealSense (colour + aligned depth): the hand is tracked in x, y, z.
camera_type:=mono    Normal camera, e.g. the laptop webcam (usb_cam): there is no depth,
                     so the hand is tracked in x, y only (z is fixed).
"""
from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def launch_setup(context, *args, **kwargs):
    camera_type = LaunchConfiguration('camera_type').perform(context).strip().lower()
    color_profile = LaunchConfiguration('color_profile')
    depth_profile = LaunchConfiguration('depth_profile')
    handcv_params = LaunchConfiguration('handcv_params').perform(context)

    if camera_type == 'stereo':
        camera = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([
                    FindPackageShare('realsense2_camera'),
                    'launch',
                    'rs_launch.py'
                ])
            ),
            launch_arguments={
                'align_depth.enable': 'true',
                # Colour and depth frames of the same instant get the same stamp.
                'enable_sync': 'true',
                # Stream profiles (the argument was renamed in realsense-ros 4.55).
                'rgb_camera.color_profile': color_profile,
                'rgb_camera.profile': color_profile,
                'depth_module.depth_profile': depth_profile,
                'depth_module.profile': depth_profile,
                # The point cloud is not used: computing it only costs CPU.
                'pointcloud.enable': 'false',
                'colorizer.enable': 'false',
                'decimation_filter.enable': 'true',
                'spatial_filter.enable': 'true',
                'temporal_filter.enable': 'true',
                'disparity_filter.enable': 'true',
                'hole_filling_filter.enable': 'true',
                'hdr_merge.enable': 'true',
                'json_file_path': get_package_share_directory('handcv')
                + '/config/high_density_preset.json',
            }.items(),
        )
        tracking = {'tracking_mode': 'xyz'}
    elif camera_type == 'mono':
        camera = Node(
            package='usb_cam',
            executable='usb_cam_node_exe',
            name='usb_cam',
            output='screen',
            parameters=[{
                'video_device': LaunchConfiguration('video_device').perform(context),
                'pixel_format': LaunchConfiguration('video_pixel_format').perform(context),
                'image_width': 640,
                'image_height': 480,
                'framerate': 30.0,
                'frame_id': 'webcam_optical_frame',
            }],
        )
        tracking = {
            'tracking_mode': 'xy',
            'color_topic': '/image_raw',
            'camera_info_topic': '/camera_info',
        }
    else:
        raise RuntimeError(
            f"camera_type must be 'stereo' (RealSense, x y z) or 'mono' (webcam, x y), "
            f"got '{camera_type}'")

    return [
        camera,
        Node(
            package='handcv',
            executable='handcv',
            name='handcv',
            output='screen',
            parameters=[handcv_params, tracking],
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'camera_type', default_value='stereo',
            description="'stereo': RealSense, hand tracked in x, y, z. "
                        "'mono': normal camera (e.g. laptop webcam), x, y only."),
        DeclareLaunchArgument(
            'video_device', default_value='/dev/video0',
            description='Video device of the normal camera (camera_type:=mono).'),
        DeclareLaunchArgument(
            'video_pixel_format', default_value='mjpeg2rgb',
            description="usb_cam pixel format (camera_type:=mono), e.g. 'mjpeg2rgb' or "
                        "'yuyv2rgb' for webcams without MJPEG."),
        DeclareLaunchArgument(
            'color_profile', default_value='640,480,30',
            description='RealSense colour stream: width,height,fps.'),
        DeclareLaunchArgument(
            'depth_profile', default_value='640,480,30',
            description='RealSense depth stream: width,height,fps.'),
        DeclareLaunchArgument(
            'handcv_params',
            default_value=PathJoinSubstitution(
                [FindPackageShare('handcv'), 'config', 'handcv.yaml']),
            description='Parameter file of the hand tracking node.'),
        OpaqueFunction(function=launch_setup),
    ])
