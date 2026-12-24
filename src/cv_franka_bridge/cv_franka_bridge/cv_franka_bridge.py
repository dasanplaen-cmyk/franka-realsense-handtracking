"""
Teleoperate the robot with the hand: gestures and hand position -> twist commands.

The node turns the position of the tracked hand into velocity (twist) commands for
the Cartesian impedance controller, and the gestures into teleoperation states and
gripper actions. No inverse kinematics is involved: the controller integrates the
twist into the pose its virtual spring is attached to.

Gestures (each one has to be held for `gesture_hold_time`, 1 s by default)
  + Thumb_Up     Arm the teleoperation and hold ("clutch"): while the thumb is up
                 the robot does not move, so the hand can be repositioned. When the
                 thumb is lowered the robot starts following the hand from where
                 both are (relative motion, the robot never jumps).
  + Thumb_Down   Stop following until the next Thumb_Up.
  + Closed_Fist  Close the gripper.
  + Open_Palm    Open the gripper.

SUBSCRIBERS:
  + /hand_pose (PoseStamped) - Filtered 3D position of the hand in the camera frame.
  + /right_gesture (String) - Gesture of the tracked hand.
  + <controller>/reference_pose (PoseStamped) - Pose the controller is pulling the
    end effector to. Used as feedback (TF is used if it is not available).
PUBLISHERS:
  + <controller>/cmd_twist (TwistStamped) - Velocity command, in the robot base frame.
  + /teleop_state (String) - DISARMED, CLUTCH, TRACKING or HOLD.
  + /teleop_status (hand_interfaces/TeleopStatus) - State, motion, gesture being
    held and its progress, gripper. handcv draws it on /cv_image.
  + <gripper>/joint_states (JointState) - Only with `gripper_mode: fake`.
  + <gripper_command_topic> (Float64MultiArray) - Only with `gripper_mode: topic`,
    e.g. a ros2_control effort controller of the fingers in Gazebo.
ACTION CLIENTS:
  + <gripper>/grasp (franka_msgs/Grasp), <gripper>/move (franka_msgs/Move) - Only
    with `gripper_mode: franka`.

See config/teleop.yaml for the parameters.
"""
import time

from geometry_msgs.msg import PoseStamped, TwistStamped

from hand_interfaces.msg import TeleopStatus

import numpy as np

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time

from sensor_msgs.msg import JointState

from std_msgs.msg import Float64MultiArray, String

from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

from .teleop_math import (
    compute_linear_twist,
    GestureHold,
    HandToRobotMapper,
    parse_axis_map,
    VelocityEstimator,
)

try:
    from franka_msgs.action import Grasp, Move
except ImportError:  # pure simulation without franka_ros2
    Grasp = None
    Move = None

DISARMED = 'DISARMED'   # not following; waiting for Thumb_Up
CLUTCH = 'CLUTCH'       # armed, thumb is up: the robot holds still
TRACKING = 'TRACKING'   # the robot follows the hand
HOLD = 'HOLD'           # armed but the hand is not visible: the robot holds still


class CvFrankaBridge(Node):
    """Hand tracking -> twist commands and gripper actions."""

    def __init__(self):
        super().__init__('cv_franka_bridge')

        # ---------------------------------------------------------------- parameters
        self.declare_parameter('hand_pose_topic', 'hand_pose')
        self.declare_parameter('gesture_topic', 'right_gesture')
        self.declare_parameter(
            'twist_topic', '/cartesian_impedance_twist_controller/cmd_twist')
        self.declare_parameter(
            'reference_pose_topic', '/cartesian_impedance_twist_controller/reference_pose')
        self.declare_parameter('base_frame', 'fr3_link0')
        self.declare_parameter('ee_frame', 'fr3_hand_tcp')
        self.declare_parameter('use_tf_feedback', True)
        self.declare_parameter('rate', 100.0)

        # Mapping of the hand motion (camera optical frame) to the robot base frame.
        self.declare_parameter('hand_to_base_axes', ['z', '-x', '-y'])
        self.declare_parameter('position_scale', [1.0, 1.0, 1.0])
        self.declare_parameter('workspace_min', [0.25, -0.45, 0.08])
        self.declare_parameter('workspace_max', [0.70, 0.45, 0.80])
        self.declare_parameter('max_target_offset', 0.6)

        # Twist generation.
        self.declare_parameter('kp', 4.0)
        self.declare_parameter('feedforward_gain', 0.8)
        self.declare_parameter('velocity_filter_cutoff', 4.0)
        self.declare_parameter('max_extrapolation', 0.05)
        self.declare_parameter('deadband', 0.003)
        self.declare_parameter('velocity_deadband', 0.01)
        self.declare_parameter('max_linear_speed', 0.25)

        # Robustness.
        self.declare_parameter('hand_timeout', 0.3)
        self.declare_parameter('reference_timeout', 0.5)
        self.declare_parameter('max_hand_jump', 0.15)
        self.declare_parameter('resume_after_loss', True)
        # A gesture triggers its action after being held this long (percentage on
        # /cv_image); misclassified frames shorter than gesture_grace_time are ignored.
        self.declare_parameter('gesture_hold_time', 1.0)       # [s]
        self.declare_parameter('gesture_grace_time', 0.2)      # [s]
        # Lowering the thumb (CLUTCH -> TRACKING) only needs this long.
        self.declare_parameter('release_hold_time', 0.3)       # [s]
        self.declare_parameter('moving_speed_threshold', 0.005)  # [m/s]
        self.declare_parameter('status_rate', 30.0)            # [Hz] /teleop_status

        # Gripper.
        self.declare_parameter('gripper_mode', 'franka')   # franka | fake | topic | none
        self.declare_parameter('gripper_command_topic', '/gripper_effort_controller/commands')
        self.declare_parameter('gripper_open_command', [5.0, 5.0])
        self.declare_parameter('gripper_close_command', [-10.0, -10.0])
        self.declare_parameter('gripper_namespace', 'franka_gripper')
        self.declare_parameter('gripper_joint_names', ['fr3_finger_joint1', 'fr3_finger_joint2'])
        self.declare_parameter('gripper_open_width', 0.08)
        self.declare_parameter('gripper_open_speed', 0.1)
        self.declare_parameter('grasp_width', 0.03)
        self.declare_parameter('grasp_speed', 0.1)
        self.declare_parameter('grasp_force', 20.0)
        self.declare_parameter('grasp_epsilon_inner', 0.03)
        self.declare_parameter('grasp_epsilon_outer', 0.05)

        value = self._value
        self.base_frame = str(value('base_frame'))
        self.ee_frame = str(value('ee_frame'))
        self.use_tf_feedback = bool(value('use_tf_feedback'))
        self.kp = float(value('kp'))
        self.feedforward_gain = float(value('feedforward_gain'))
        self.max_extrapolation = float(value('max_extrapolation'))
        self.deadband = float(value('deadband'))
        self.velocity_deadband = float(value('velocity_deadband'))
        self.max_linear_speed = float(value('max_linear_speed'))
        self.hand_timeout = float(value('hand_timeout'))
        self.reference_timeout = float(value('reference_timeout'))
        self.max_hand_jump = float(value('max_hand_jump'))
        self.resume_after_loss = bool(value('resume_after_loss'))
        rate = float(value('rate'))
        if rate <= 0.0:
            raise ValueError('rate must be positive')

        self.mapper = HandToRobotMapper(
            parse_axis_map(list(value('hand_to_base_axes'))),
            self._vector3('position_scale'),
            self._vector3('workspace_min'),
            self._vector3('workspace_max'),
            float(value('max_target_offset')))
        self.velocity_estimator = VelocityEstimator(float(value('velocity_filter_cutoff')))
        self.gesture_hold = GestureHold(
            float(value('gesture_hold_time')), float(value('gesture_grace_time')))
        self.release_hold_time = float(value('release_hold_time'))
        self.moving_speed_threshold = float(value('moving_speed_threshold'))

        # -------------------------------------------------------------------- state
        self.state = DISARMED
        self.hand_position = None          # newest hand position, camera frame [m]
        self.hand_received = None          # monotonic time it was received [s]
        self.reference_position = None     # controller reference, base frame [m]
        self.reference_received = None
        self.needs_anchor = True
        self.zero_twists_to_send = 0
        self.last_thumb_up = None          # monotonic time a thumb up was last seen
        self.commanded_speed = 0.0         # norm of the last twist command [m/s]
        self.last_status = 0.0

        # --------------------------------------------------------------- interfaces
        self.create_subscription(
            PoseStamped, str(value('hand_pose_topic')), self.hand_pose_callback, 10)
        self.create_subscription(
            String, str(value('gesture_topic')), self.gesture_callback, 10)
        self.create_subscription(
            PoseStamped, str(value('reference_pose_topic')), self.reference_pose_callback, 10)

        self.twist_pub = self.create_publisher(TwistStamped, str(value('twist_topic')), 1)
        latched = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, 'teleop_state', latched)
        self.state_pub.publish(String(data=self.state))
        self.status_pub = self.create_publisher(TeleopStatus, 'teleop_status', 10)
        status_rate = float(value('status_rate'))
        self.status_period = 1.0 / status_rate if status_rate > 0.0 else 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self._setup_gripper()
        self.timer = self.create_timer(1.0 / rate, self.control_step)

        self.get_logger().info(
            f"Teleoperation ready: twists on '{value('twist_topic')}'. "
            'Show a thumb up to arm, lower it to start following, thumb down to stop.')

    # ---------------------------------------------------------------------- utils
    def _value(self, name):
        return self.get_parameter(name).value

    def _vector3(self, name):
        values = [float(v) for v in self._value(name)]
        if len(values) != 3:
            raise ValueError(f"parameter '{name}' needs exactly 3 values")
        return np.array(values)

    def _set_state(self, state, reason=''):
        if state == self.state:
            return
        self.get_logger().info(
            f'{self.state} -> {state}' + (f' ({reason})' if reason else ''))
        self.state = state
        self.state_pub.publish(String(data=state))
        if state != TRACKING:
            # Leave the controller with an explicit stop command.
            self.zero_twists_to_send = 20
            self.mapper.release()
            self.needs_anchor = True

    # ------------------------------------------------------------------ callbacks
    def hand_pose_callback(self, msg):
        """Store the newest hand position and update the velocity estimate."""
        position = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=float)
        if not np.all(np.isfinite(position)):
            return
        now = time.monotonic()
        stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if stamp <= 0.0:
            stamp = now

        stale = self.hand_received is None or now - self.hand_received > self.hand_timeout
        jumped = (self.hand_position is not None
                  and np.linalg.norm(position - self.hand_position) > self.max_hand_jump)
        if stale or jumped:
            # Start over from here instead of chasing a discontinuity.
            self.velocity_estimator.reset()
            self.needs_anchor = True
        self.velocity_estimator.update(position, stamp)
        self.hand_position = position
        self.hand_received = now

    def reference_pose_callback(self, msg):
        """Store the reference pose published by the controller."""
        if msg.header.frame_id and msg.header.frame_id != self.base_frame:
            self.get_logger().warn(
                f"The reference pose is in frame '{msg.header.frame_id}' but base_frame is "
                f"'{self.base_frame}': ignoring it", throttle_duration_sec=5.0)
            return
        self.reference_position = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=float)
        self.reference_received = time.monotonic()

    def _thumb_released(self, now):
        """Return True when no thumb up was seen for release_hold_time."""
        return self.last_thumb_up is None or now - self.last_thumb_up >= self.release_hold_time

    def _pending_action(self, gesture):
        """Return the action the held gesture triggers in the current state ('' for none)."""
        following = self.state in (TRACKING, HOLD)
        gripper_open = self._requested_gripper_state()
        if gesture == 'Thumb_Up' and self.state != CLUTCH:
            return 'ARM / CLUTCH'
        if gesture == 'Thumb_Down' and self.state != DISARMED:
            return 'STOP'
        if gesture == 'Closed_Fist' and following and gripper_open is not False:
            return 'CLOSE GRIPPER'
        if gesture == 'Open_Palm' and following and gripper_open is not True:
            return 'OPEN GRIPPER'
        return ''

    def gesture_callback(self, msg):
        """Run the teleoperation state machine on gestures held long enough."""
        now = time.monotonic()
        if msg.data == 'Thumb_Up':
            self.last_thumb_up = now
        # Only gestures that would do something start a timer of their own.
        triggered = self.gesture_hold.update(msg.data, now)
        if triggered is not None and not self._pending_action(triggered):
            triggered = None

        if triggered == 'Thumb_Down':
            self._set_state(DISARMED, 'thumb down')
        elif triggered == 'Thumb_Up':
            self._set_state(CLUTCH, 'thumb up')
        elif triggered == 'Closed_Fist':
            self.command_gripper(False)
        elif triggered == 'Open_Palm':
            self.command_gripper(True)
        elif self.state == CLUTCH and self._thumb_released(now):
            # Lowering the thumb starts the motion.
            if self._hand_is_fresh():
                self.needs_anchor = True
                self._set_state(TRACKING, 'thumb lowered')
            else:
                self._set_state(HOLD, 'hand not visible')
        self.publish_status(force=True)

    def publish_status(self, force=False):
        """Publish /teleop_status (rate limited unless force)."""
        now = time.monotonic()
        if not force and now - self.last_status < self.status_period:
            return
        self.last_status = now
        msg = TeleopStatus()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.state = self.state
        msg.speed = float(self.commanded_speed)
        msg.moving = bool(self.state == TRACKING
                          and self.commanded_speed > self.moving_speed_threshold)
        gesture = self.gesture_hold.gesture or 'None'
        msg.gesture = gesture
        msg.action = self._pending_action(gesture)
        if msg.action:
            msg.progress = float(self.gesture_hold.progress(now))
        elif self.state == CLUTCH and self.last_thumb_up is not None:
            # Lowering the thumb: show how long until the robot starts following.
            msg.action = 'FOLLOW HAND'
            msg.progress = float(min((now - self.last_thumb_up) / max(
                self.release_hold_time, 1e-6), 1.0)) if gesture != 'Thumb_Up' else 0.0
        msg.gripper = {True: 'OPEN', False: 'CLOSED'}.get(
            self._requested_gripper_state(), 'UNKNOWN')
        self.status_pub.publish(msg)

    # --------------------------------------------------------------- control loop
    def _hand_is_fresh(self):
        return (self.hand_received is not None
                and time.monotonic() - self.hand_received <= self.hand_timeout)

    def _feedback_position(self):
        """Position the controller is currently steering to (base frame), or None."""
        if (self.reference_received is not None
                and time.monotonic() - self.reference_received <= self.reference_timeout):
            return self.reference_position
        if not self.use_tf_feedback:
            return None
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, self.ee_frame, rclpy.time.Time())
        except TransformException:
            return None
        translation = transform.transform.translation
        return np.array([translation.x, translation.y, translation.z], dtype=float)

    def _publish_twist(self, linear):
        self.commanded_speed = float(np.linalg.norm(linear))
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        msg.twist.linear.x = float(linear[0])
        msg.twist.linear.y = float(linear[1])
        msg.twist.linear.z = float(linear[2])
        self.twist_pub.publish(msg)

    def control_step(self):
        """Periodic step: publish the twist that takes the robot to the hand target."""
        self.publish_status()
        hand_fresh = self._hand_is_fresh()
        if self.state == TRACKING and not hand_fresh:
            self._set_state(HOLD, 'hand lost')
        elif self.state == HOLD and hand_fresh and self.resume_after_loss:
            if self._thumb_released(time.monotonic()):
                self.needs_anchor = True
                self._set_state(TRACKING, 'hand visible again')

        if self.state != TRACKING:
            if self.state != DISARMED or self.zero_twists_to_send > 0:
                self._publish_twist(np.zeros(3))
                self.zero_twists_to_send = max(self.zero_twists_to_send - 1, 0)
            return

        reference = self._feedback_position()
        if reference is None:
            self.get_logger().warn(
                'No feedback from the controller (reference pose / TF): is it active?',
                throttle_duration_sec=2.0)
            self.needs_anchor = True
            self._publish_twist(np.zeros(3))
            return

        # Predict the hand a few milliseconds ahead: the camera delivers 30 samples
        # per second but this loop runs faster.
        velocity = self.velocity_estimator.velocity
        age = min(max(time.monotonic() - self.hand_received, 0.0), self.max_extrapolation)
        hand_now = self.hand_position + velocity * age

        if self.needs_anchor or not self.mapper.anchored:
            # From this moment on the robot reproduces the motion of the hand.
            self.mapper.anchor(hand_now, reference)
            self.needs_anchor = False

        target = self.mapper.target(hand_now)
        linear = compute_linear_twist(
            target, self.mapper.map_vector(velocity), reference, self.kp, self.feedforward_gain,
            self.deadband, self.velocity_deadband, self.max_linear_speed)
        self._publish_twist(linear)

    # -------------------------------------------------------------------- gripper
    def _setup_gripper(self):
        value = self._value
        self.gripper_mode = str(value('gripper_mode')).lower()
        namespace = str(value('gripper_namespace')).strip('/')
        self.gripper_open = None      # last commanded state (None = unknown)
        self.gripper_busy = False
        self.gripper_pending = None
        self.grasp_client = None
        self.move_client = None
        self.fake_gripper_pub = None
        self.topic_gripper_pub = None

        if self.gripper_mode == 'franka':
            if Grasp is None:
                self.get_logger().warn(
                    'franka_msgs is not available: the gripper will not be commanded')
                self.gripper_mode = 'none'
                return
            self.grasp_client = ActionClient(self, Grasp, f'{namespace}/grasp')
            self.move_client = ActionClient(self, Move, f'{namespace}/move')
        elif self.gripper_mode == 'fake':
            # Animate the fingers in RViz when there is no real gripper.
            self.fake_width = float(value('gripper_open_width'))
            self.fake_target = self.fake_width
            self.fake_gripper_pub = self.create_publisher(
                JointState, f'{namespace}/joint_states', 10)
            self.create_timer(0.05, self._publish_fake_gripper)
        elif self.gripper_mode == 'topic':
            self.topic_gripper_pub = self.create_publisher(
                Float64MultiArray, str(value('gripper_command_topic')), 10)
        elif self.gripper_mode != 'none':
            raise ValueError("gripper_mode must be 'franka', 'fake', 'topic' or 'none'")

    def _requested_gripper_state(self):
        """Return the newest request: open (True), closed (False) or unknown (None)."""
        return self.gripper_open if self.gripper_pending is None else self.gripper_pending

    def command_gripper(self, open_gripper):
        """Open (True) or close (False) the gripper; repeated commands are ignored."""
        if self._requested_gripper_state() == open_gripper:
            return
        if self.gripper_mode == 'none':
            return
        if self.gripper_mode == 'topic':
            self.gripper_open = open_gripper
            name = 'gripper_open_command' if open_gripper else 'gripper_close_command'
            values = [float(v) for v in self._value(name)]
            self.topic_gripper_pub.publish(Float64MultiArray(data=values))
            self.get_logger().info('Gripper: ' + ('open' if open_gripper else 'close'))
            return
        if self.gripper_mode == 'fake':
            self.gripper_open = open_gripper
            self.fake_target = float(self._value('gripper_open_width')) if open_gripper else 0.0
            self.get_logger().info('Gripper: ' + ('open' if open_gripper else 'close'))
            return
        if self.gripper_busy:
            # The gripper executes one action at a time: remember the newest request. Going
            # back to what is being executed right now cancels the request in between.
            self.gripper_pending = None if open_gripper == self.gripper_open else open_gripper
            return
        self._send_gripper_goal(open_gripper)

    def _send_gripper_goal(self, open_gripper):
        value = self._value
        if open_gripper:
            client = self.move_client
            goal = Move.Goal()
            goal.width = float(value('gripper_open_width'))
            goal.speed = float(value('gripper_open_speed'))
        else:
            client = self.grasp_client
            goal = Grasp.Goal()
            goal.width = float(value('grasp_width'))
            goal.speed = float(value('grasp_speed'))
            goal.force = float(value('grasp_force'))
            goal.epsilon.inner = float(value('grasp_epsilon_inner'))
            goal.epsilon.outer = float(value('grasp_epsilon_outer'))
        if not client.server_is_ready():
            self.get_logger().warn(
                'The gripper action server is not available', throttle_duration_sec=2.0)
            return
        self.gripper_open = open_gripper
        self.gripper_busy = True
        self.get_logger().info('Gripper: ' + ('open' if open_gripper else 'close'))
        future = client.send_goal_async(goal)
        future.add_done_callback(self._gripper_goal_response)

    def _gripper_goal_response(self, future):
        try:
            goal_handle = future.result()
        except Exception as error:  # noqa: B902
            self.get_logger().error(f'Gripper goal failed: {error}')
            self.gripper_open = None      # unknown: the same gesture may try again
            self._gripper_finished()
            return
        if not goal_handle.accepted:
            self.get_logger().warn('Gripper goal rejected')
            self.gripper_open = None
            self._gripper_finished()
            return
        goal_handle.get_result_async().add_done_callback(self._gripper_result)

    def _gripper_result(self, future):
        try:
            result = future.result().result
            success, reason = bool(result.success), result.error
        except Exception as error:  # noqa: B902
            success, reason = False, str(error)
        if not success:
            self.get_logger().warn(
                'The gripper did not finish the motion' + (f': {reason}' if reason else ''))
            self.gripper_open = None      # unknown: the same gesture may try again
        self._gripper_finished()

    def _gripper_finished(self):
        self.gripper_busy = False
        pending = self.gripper_pending
        self.gripper_pending = None
        if pending is not None and pending != self.gripper_open:
            self._send_gripper_goal(pending)

    def _publish_fake_gripper(self):
        step = float(self._value('gripper_open_speed')) * 0.05
        self.fake_width += float(np.clip(self.fake_target - self.fake_width, -step, step))
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [str(name) for name in self._value('gripper_joint_names')]
        # Each finger travels half of the opening width.
        msg.position = [self.fake_width / 2.0] * len(msg.name)
        self.fake_gripper_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = CvFrankaBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # A callback interrupted by the shutdown (Ctrl-C) is not an error.
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
