"""
Find the 3D position of a human hand, and its gesture, using computer vision.

Every colour image is passed to MediaPipe, which returns the hand landmarks and the
gesture. The centre of the palm is deprojected with the camera intrinsics into a
metric 3D point and smoothed with a One Euro filter.

Two tracking modes (parameter `tracking_mode`):
  + xyz - stereo / depth camera (RealSense): the depth of the palm is read from the
          depth image aligned to the colour image.
  + xy  - normal camera (e.g. a laptop webcam): there is no depth. The palm is placed
          at the constant distance `fixed_depth`, so z never changes and x, y are the
          image motion scaled to that distance. Without a calibrated camera_info the
          intrinsics are derived from `fallback_hfov_deg`.

SUBSCRIBERS:
  + /camera/camera/color/image_raw (Image) - Colour image.
  + /camera/camera/aligned_depth_to_color/image_raw (Image) - Depth image aligned
    to the colour image (xyz mode only).
  + /camera/camera/color/camera_info (CameraInfo) - Intrinsics of the colour camera.
  + /teleop_status (hand_interfaces/TeleopStatus) - State of the teleoperation, drawn
    on /cv_image (state, moving / stopped, hold percentage of the held gesture).
PUBLISHERS:
  + /hand_pose (PoseStamped) - Filtered position of the palm, in metres, in the
    optical frame of the colour camera (x right, y down, z forward). It is stamped
    with the time of the image and only published while the hand is located.
  + /right_gesture (String) - Gesture of the tracked hand ('None' if there is none).
  + /cv_image (Image) - Annotated image (only computed while somebody subscribes).

All the topic names and the tuning values are parameters, see config/handcv.yaml.
The filter parameters can be changed while running, e.g.
`ros2 param set /handcv filter.beta 20.0`.
"""
import time

import cv2 as cv

from geometry_msgs.msg import PoseStamped

from hand_interfaces.msg import TeleopStatus

import numpy as np

from rcl_interfaces.msg import SetParametersResult

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time

from sensor_msgs.msg import CameraInfo, Image

from std_msgs.msg import String

from .hand_geometry import HandPositionEstimator, palm_center_px, sample_depth
from .image_conversion import image_to_numpy, image_to_rgb, rgb_to_image
from .overlay import draw_status
from .mediapipehelper import MediaPipeRos


class HandCV(Node):
    """Track one hand and publish its 3D position and gesture."""

    def __init__(self):
        super().__init__('handcv')

        # ---------------------------------------------------------------- parameters
        self.declare_parameter('color_topic', '/camera/camera/color/image_raw')
        self.declare_parameter(
            'depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')

        # MediaPipe labels the hands assuming a mirrored (selfie) image.
        # xyz: depth from the depth image (stereo camera); xy: no depth (normal camera).
        self.declare_parameter('tracking_mode', 'xyz')
        self.declare_parameter('fixed_depth', 0.5)          # [m] xy mode: assumed distance
        self.declare_parameter('fallback_hfov_deg', 60.0)   # [deg] used without camera_info
        self.declare_parameter('hand_label', 'Right')
        self.declare_parameter('num_hands', 2)
        self.declare_parameter('min_hand_detection_confidence', 0.6)
        self.declare_parameter('min_hand_presence_confidence', 0.6)
        self.declare_parameter('min_tracking_confidence', 0.6)
        self.declare_parameter('gesture_min_score', 0.5)

        self.declare_parameter('depth_unit', 0.001)        # metres per unit of 16 bit depth
        self.declare_parameter('depth_min', 0.15)          # [m]
        self.declare_parameter('depth_max', 1.5)           # [m]
        self.declare_parameter('depth_window_ratio', 0.2)  # window half size / palm size
        self.declare_parameter('depth_window_min', 3)      # [px]
        self.declare_parameter('depth_window_max', 20)     # [px]
        self.declare_parameter('max_depth_age', 0.15)      # [s] colour / depth mismatch
        self.declare_parameter('max_depth_jump', 0.10)     # [m]
        self.declare_parameter('max_jump_frames', 6)
        self.declare_parameter('depth_hold_time', 0.3)     # [s]
        self.declare_parameter('reset_time', 0.5)          # [s]

        self.declare_parameter('filter.min_cutoff', 1.0)        # [Hz]
        self.declare_parameter('filter.beta', 15.0)             # [Hz / (m/s)]
        self.declare_parameter('filter.d_cutoff', 1.0)          # [Hz]
        self.declare_parameter('filter.depth_min_cutoff', 0.7)  # [Hz]
        self.declare_parameter('filter.depth_beta', 10.0)       # [Hz / (m/s)]

        self.declare_parameter('publish_annotated_image', True)
        self.declare_parameter('teleop_status_topic', 'teleop_status')
        self.declare_parameter('log_statistics', True)

        value = self._value
        self.tracking_mode = str(value('tracking_mode')).strip().lower()
        if self.tracking_mode not in ('xyz', 'xy'):
            raise ValueError("tracking_mode must be 'xyz' (stereo camera) or 'xy' (normal camera)")
        self.fixed_depth = float(value('fixed_depth'))
        self.fallback_hfov = np.radians(float(value('fallback_hfov_deg')))
        if not self.fixed_depth > 0.0 or not 0.0 < self.fallback_hfov < np.pi:
            raise ValueError('fixed_depth must be > 0 and fallback_hfov_deg within (0, 180)')
        self.hand_label = str(value('hand_label'))
        self.gesture_min_score = float(value('gesture_min_score'))
        self.depth_unit = float(value('depth_unit'))
        self.depth_min = float(value('depth_min'))
        self.depth_max = float(value('depth_max'))
        self.depth_window_ratio = float(value('depth_window_ratio'))
        self.depth_window_min = int(value('depth_window_min'))
        self.depth_window_max = int(value('depth_window_max'))
        self.max_depth_age = float(value('max_depth_age'))
        self.publish_annotated_image = bool(value('publish_annotated_image'))

        # ------------------------------------------------------------ vision pipeline
        self.mps = MediaPipeRos(
            num_hands=int(value('num_hands')),
            min_hand_detection_confidence=float(value('min_hand_detection_confidence')),
            min_hand_presence_confidence=float(value('min_hand_presence_confidence')),
            min_tracking_confidence=float(value('min_tracking_confidence')))
        self.estimator = HandPositionEstimator(
            min_cutoff=float(value('filter.min_cutoff')),
            beta=float(value('filter.beta')),
            d_cutoff=float(value('filter.d_cutoff')),
            depth_min_cutoff=float(value('filter.depth_min_cutoff')),
            depth_beta=float(value('filter.depth_beta')),
            max_depth_jump=float(value('max_depth_jump')),
            max_jump_frames=int(value('max_jump_frames')),
            depth_hold_time=float(value('depth_hold_time')),
            reset_time=float(value('reset_time')))
        self.add_on_set_parameters_callback(self._on_parameters_set)

        # -------------------------------------------------------------------- state
        self.depth_image = None
        self.depth_scale = 1.0
        self.depth_stamp = None
        self.intrinsics = None       # (fx, fy, cx, cy, width, height)
        self.camera_frame = ''
        self._first_stamp = None
        self._stats_start = time.monotonic()
        self._stats_frames = 0
        self._stats_located = 0
        self._stats_processing = 0.0

        # --------------------------------------------------------------- interfaces
        # Keep only the newest image: an old frame is worthless for teleoperation and
        # a queue would just add latency whenever the processing is slower than the camera.
        sensor_qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.color_image_sub = self.create_subscription(
            Image, str(value('color_topic')), self.color_image_callback, sensor_qos)
        if self.tracking_mode == 'xyz':
            self.depth_image_sub = self.create_subscription(
                Image, str(value('depth_topic')), self.depth_image_callback, sensor_qos)
        self.camera_info_sub = self.create_subscription(
            CameraInfo, str(value('camera_info_topic')), self.camera_info_callback, sensor_qos)

        self.teleop_status = None
        self.teleop_status_time = None
        self.create_subscription(
            TeleopStatus, str(value('teleop_status_topic')), self.teleop_status_callback, 10)

        self.cv_image_pub = self.create_publisher(Image, 'cv_image', 1)
        self.hand_pose_pub = self.create_publisher(PoseStamped, 'hand_pose', 10)
        self.right_gesture_pub = self.create_publisher(String, 'right_gesture', 10)

        if self.tracking_mode == 'xyz':
            self.get_logger().info(
                f"Tracking the '{self.hand_label}' hand in x, y, z on '{value('color_topic')}' "
                f"with depth from '{value('depth_topic')}'")
        else:
            self.get_logger().info(
                f"Tracking the '{self.hand_label}' hand in x, y only on "
                f"'{value('color_topic')}' (no depth: z is fixed at {self.fixed_depth} m)")

    def _value(self, name):
        return self.get_parameter(name).value

    def _on_parameters_set(self, parameters):
        """Apply filter parameters changed at runtime (handy for tuning)."""
        for parameter in parameters:
            name = parameter.name
            if name.startswith('filter.') and parameter.value is not None:
                if float(parameter.value) < 0.0:
                    return SetParametersResult(
                        successful=False, reason=f'{name} must not be negative')
        filter_arguments = {
            'filter.min_cutoff': 'min_cutoff',
            'filter.beta': 'beta',
            'filter.d_cutoff': 'd_cutoff',
            'filter.depth_min_cutoff': 'depth_min_cutoff',
            'filter.depth_beta': 'depth_beta',
        }
        for parameter in parameters:
            name = parameter.name
            if name in filter_arguments:
                self.estimator.configure_filters(
                    **{filter_arguments[name]: float(parameter.value)})
            elif name == 'gesture_min_score':
                self.gesture_min_score = float(parameter.value)
            elif name == 'publish_annotated_image':
                self.publish_annotated_image = bool(parameter.value)
        return SetParametersResult(successful=True)

    # ------------------------------------------------------------------ callbacks
    def teleop_status_callback(self, msg):
        """Store the state of the teleoperation for the overlay of /cv_image."""
        self.teleop_status = {
            'state': msg.state, 'moving': msg.moving, 'speed': msg.speed,
            'gesture': msg.gesture, 'action': msg.action, 'progress': msg.progress,
            'gripper': msg.gripper,
        }
        self.teleop_status_time = time.monotonic()

    def camera_info_callback(self, msg):
        """Store the intrinsics of the colour camera."""
        if msg.k[0] <= 0.0 or msg.k[4] <= 0.0:
            return
        self.intrinsics = (msg.k[0], msg.k[4], msg.k[2], msg.k[5], msg.width, msg.height)
        self.camera_frame = msg.header.frame_id

    def depth_image_callback(self, msg):
        """Store the newest depth image."""
        try:
            self.depth_image = image_to_numpy(msg)
        except ValueError as error:
            self.get_logger().error(
                f'Cannot convert the depth image: {error}', throttle_duration_sec=2.0)
            return
        # 16 bit depth images are in sensor units (millimetres), float images in metres.
        self.depth_scale = self.depth_unit if msg.encoding in ('16UC1', 'mono16') else 1.0
        self.depth_stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9

    def color_image_callback(self, msg):
        """Process one colour image: landmarks, gesture and 3D position of the hand."""
        started = time.perf_counter()
        try:
            rgb = image_to_rgb(msg)
        except ValueError as error:
            self.get_logger().error(
                f'Cannot convert the colour image: {error}', throttle_duration_sec=2.0)
            return

        stamp = msg.header.stamp
        t = Time.from_msg(stamp).nanoseconds * 1e-9
        if t <= 0.0:
            now = self.get_clock().now()
            stamp = now.to_msg()
            t = now.nanoseconds * 1e-9
        if self._first_stamp is None:
            self._first_stamp = t

        detection_result = self.mps.recognize(rgb, int((t - self._first_stamp) * 1e3))
        index = self.mps.find_hand(detection_result, self.hand_label)
        gesture = self.mps.gesture_of(detection_result, index, self.gesture_min_score)

        position = None
        palm = None
        if index is not None:
            height, width = rgb.shape[:2]
            landmarks = np.array(
                [[landmark.x, landmark.y] for landmark in detection_result.hand_landmarks[index]])
            palm = palm_center_px(landmarks, width, height)
            position = self.locate(palm, width, height, t)

        if position is not None:
            pose = PoseStamped()
            pose.header.stamp = stamp
            pose.header.frame_id = self.camera_frame or msg.header.frame_id
            pose.pose.position.x = float(position[0])
            pose.pose.position.y = float(position[1])
            pose.pose.position.z = float(position[2])
            pose.pose.orientation.w = 1.0
            self.hand_pose_pub.publish(pose)
        self.right_gesture_pub.publish(String(data=gesture))

        if self.publish_annotated_image and self.cv_image_pub.get_subscription_count() > 0:
            self.publish_annotated(rgb, detection_result, palm, position, gesture, msg.header)

        self._update_statistics(position is not None, time.perf_counter() - started)

    # -------------------------------------------------------------------- helpers
    def locate(self, palm, width, height, t):
        """Return the filtered 3D position [m] of the palm centre (camera frame), or None."""
        intrinsics = self.intrinsics
        if intrinsics is None:
            if self.tracking_mode == 'xyz':
                self.get_logger().warn(
                    'Waiting for the camera info (intrinsics) ...', throttle_duration_sec=5.0)
                return None
            # Uncalibrated webcam (its camera_info has K = 0): pinhole model from the
            # field of view. Only the scale of the motion depends on it.
            focal = 0.5 * width / np.tan(0.5 * self.fallback_hfov)
            intrinsics = (focal, focal, 0.5 * width, 0.5 * height, width, height)
            self.get_logger().info(
                'No calibrated camera_info: using a horizontal field of view of '
                f'{np.degrees(self.fallback_hfov):.0f} deg', once=True)
        u, v, palm_size = palm
        fx, fy, cx, cy, info_width, info_height = intrinsics
        # The intrinsics refer to the resolution given in the camera info.
        scale_x = width / info_width if info_width > 0 else 1.0
        scale_y = height / info_height if info_height > 0 else 1.0
        x_norm = (u - cx * scale_x) / (fx * scale_x)
        y_norm = (v - cy * scale_y) / (fy * scale_y)

        if self.tracking_mode == 'xy':
            return self.estimator.update(x_norm, y_norm, self.fixed_depth, t)

        depth = None
        if self.depth_image is None or self.depth_stamp is None:
            self.get_logger().warn(
                'Waiting for the depth image ...', throttle_duration_sec=5.0)
        elif abs(t - self.depth_stamp) > self.max_depth_age:
            self.get_logger().warn(
                'Depth and colour images are not synchronised '
                f'({abs(t - self.depth_stamp):.2f} s apart)', throttle_duration_sec=5.0)
        else:
            depth_height, depth_width = self.depth_image.shape[:2]
            if (depth_width, depth_height) != (width, height):
                self.get_logger().warn(
                    f'Depth image is {depth_width}x{depth_height} but the colour image is '
                    f'{width}x{height}: is the depth aligned to the colour image?', once=True)
            to_depth = depth_width / width
            half_window = int(np.clip(
                self.depth_window_ratio * palm_size * to_depth,
                self.depth_window_min, self.depth_window_max))
            depth = sample_depth(
                self.depth_image, u * to_depth, v * depth_height / height, half_window,
                self.depth_scale, self.depth_min, self.depth_max)
        return self.estimator.update(x_norm, y_norm, depth, t)

    def publish_annotated(self, rgb, detection_result, palm, position, gesture, header):
        """Publish the colour image with the landmarks, the palm centre and some text."""
        annotated = self.mps.draw_landmarks_on_image(rgb, detection_result)
        fresh = (self.teleop_status_time is not None
                 and time.monotonic() - self.teleop_status_time < 1.0)
        draw_status(annotated, self.teleop_status if fresh else None, self.tracking_mode)
        if palm is not None:
            u, v = int(palm[0]), int(palm[1])
            cv.circle(annotated, (u, v), 8, (255, 255, 255), -1, cv.LINE_AA)
            if position is not None and self.tracking_mode == 'xy':
                line = f'x: {position[0]:+.3f}  y: {position[1]:+.3f} m  (2D)'
            elif position is not None:
                line = f'x: {position[0]:+.3f}  y: {position[1]:+.3f}  z: {position[2]:.3f} m'
            else:
                line = 'no depth'
            font = cv.FONT_HERSHEY_SIMPLEX
            cv.putText(annotated, line, (u - 110, v + 40), font, 0.5, (255, 255, 255), 1,
                       cv.LINE_AA)
            cv.putText(annotated, f'Gesture: {gesture}', (u - 110, v + 60), font, 0.5,
                       (255, 255, 255), 1, cv.LINE_AA)
        self.cv_image_pub.publish(rgb_to_image(annotated, header))

    def _update_statistics(self, located, processing_time):
        self._stats_frames += 1
        self._stats_located += int(located)
        self._stats_processing += processing_time
        elapsed = time.monotonic() - self._stats_start
        if elapsed < 10.0:
            return
        if self._value('log_statistics'):
            self.get_logger().info(
                f'{self._stats_frames / elapsed:.1f} frames/s, '
                f'{1e3 * self._stats_processing / self._stats_frames:.1f} ms per frame, '
                f'hand located in {100.0 * self._stats_located / self._stats_frames:.0f} % '
                'of the frames')
        self._stats_start = time.monotonic()
        self._stats_frames = 0
        self._stats_located = 0
        self._stats_processing = 0.0


def main(args=None):
    rclpy.init(args=args)
    handcv = HandCV()
    try:
        rclpy.spin(handcv)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # A callback interrupted by the shutdown (Ctrl-C) is not an error.
        if rclpy.ok():
            raise
    finally:
        handcv.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
