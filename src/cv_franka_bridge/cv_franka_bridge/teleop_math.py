"""
Math of the hand -> robot teleoperation, free of ROS so that it can be unit tested.

The hand position (camera frame, metres) is mapped to a target position of the robot
end effector (base frame) relative to an anchor taken when tracking starts, and the
target is turned into a twist command for the Cartesian controller.
"""
import math

import numpy as np

_AXES = {'x': 0, 'y': 1, 'z': 2}


def parse_axis_map(axes):
    """
    Build the rotation that takes hand displacements (camera frame) to the robot base.

    Args:
    ----
    axes (list of 3 str): For each robot axis (x, y, z) the camera axis that drives
        it, optionally with a sign, e.g. ['z', '-x', '-y'] means
        robot x = +camera z, robot y = -camera x, robot z = -camera y.

    Returns
    -------
    3x3 numpy array M with robot_delta = M @ camera_delta.

    """
    if len(axes) != 3:
        raise ValueError('the axis map needs exactly 3 entries')
    matrix = np.zeros((3, 3))
    used = set()
    for row, entry in enumerate(axes):
        text = str(entry).strip().lower()
        sign = 1.0
        if text.startswith('-'):
            sign = -1.0
            text = text[1:]
        elif text.startswith('+'):
            text = text[1:]
        if text not in _AXES:
            raise ValueError(f"invalid axis '{entry}': use x, y or z with an optional sign")
        if text in used:
            raise ValueError(f"camera axis '{text}' is used twice in the axis map")
        used.add(text)
        matrix[row, _AXES[text]] = sign
    return matrix


def clamp_norm(vector, max_norm):
    """Scale the vector down so that its norm does not exceed max_norm."""
    vector = np.asarray(vector, dtype=float)
    if max_norm <= 0.0:
        return np.zeros_like(vector)
    norm = float(np.linalg.norm(vector))
    if norm > max_norm:
        return vector * (max_norm / norm)
    return vector


def soft_deadband(vector, width):
    """
    Remove `width` from the norm of the vector (continuous, unlike a hard threshold).

    Vectors shorter than `width` become zero; longer ones are shortened by `width`,
    so the output does not jump when the input crosses the threshold.
    """
    vector = np.asarray(vector, dtype=float)
    if width <= 0.0:
        return vector
    norm = float(np.linalg.norm(vector))
    if norm <= width:
        return np.zeros_like(vector)
    return vector * ((norm - width) / norm)


class VelocityEstimator:
    """Low-pass filtered finite-difference velocity of a sampled position."""

    def __init__(self, cutoff=4.0, max_dt=0.5):
        self.cutoff = float(cutoff)
        self.max_dt = float(max_dt)
        self.reset()

    def reset(self):
        self._position = None
        self._time = None
        self.velocity = np.zeros(3)

    def update(self, position, t):
        """Add a sample (position [m], time [s]) and return the velocity [m/s]."""
        position = np.asarray(position, dtype=float)
        if self._position is not None:
            dt = t - self._time
            if -self.max_dt <= dt <= 0.0:
                return self.velocity
            if abs(dt) > self.max_dt:
                # A gap, or a clock that was set back: start over from this sample.
                self.velocity = np.zeros(3)
            else:
                raw = (position - self._position) / dt
                if self.cutoff > 0.0:
                    tau = 1.0 / (2.0 * math.pi * self.cutoff)
                    alpha = dt / (dt + tau)
                else:
                    alpha = 1.0
                self.velocity = self.velocity + alpha * (raw - self.velocity)
        self._position = position.copy()
        self._time = t
        return self.velocity


class GestureHold:
    """
    Trigger a gesture only after it has been held for `hold_time` seconds.

    The progress of the current gesture (0..1) can be shown to the operator as a
    percentage. Single-frame misclassifications of the recogniser shorter than
    `grace_time` do not restart the timer; a different gesture that lasts longer
    than that does (and its own timer starts when it first appeared).
    """

    def __init__(self, hold_time=1.0, grace_time=0.2):
        self.hold_time = max(float(hold_time), 0.0)
        self.grace_time = max(float(grace_time), 0.0)
        self.reset()

    def reset(self):
        self.gesture = None        # gesture being held
        self._since = None         # when it started
        self._last_seen = None     # when it was last seen
        self._fired = False
        self._other = None         # a different gesture that may replace it
        self._other_since = None

    def update(self, gesture, t):
        """
        Add the gesture of one frame (time stamp t [s]).

        Returns the gesture once, at the moment it has been held for hold_time,
        otherwise None.
        """
        if gesture == self.gesture:
            self._last_seen = t
            self._other = None
        else:
            if gesture != self._other:
                self._other = gesture
                self._other_since = t
            if (self.gesture is None or t - self._other_since >= self.grace_time
                    or t - self._last_seen > self.grace_time):
                self.gesture = gesture
                self._since = self._other_since
                self._last_seen = t
                self._fired = False
                self._other = None
        if not self._fired and self.gesture is not None and \
                t - self._since >= self.hold_time:
            self._fired = True
            return self.gesture
        return None

    def progress(self, t):
        """Fraction (0..1) of the hold time the current gesture has been held."""
        if self.gesture is None:
            return 0.0
        if self.hold_time <= 0.0:
            return 1.0
        return min(max((t - self._since) / self.hold_time, 0.0), 1.0)


class HandToRobotMapper:
    """
    Relative (clutched) mapping from the hand position to the robot target position.

        target = robot_anchor + scale * (M @ (hand - hand_anchor))

    The anchors are taken when tracking starts, so the robot never jumps: only hand
    motion after that moment is reproduced. The target is kept inside a box and
    within `max_offset` of the anchor. When a limit is reached the anchor is shifted,
    so the robot reacts immediately when the hand reverses instead of waiting for
    the hand to travel all the way back.
    """

    def __init__(self, axis_matrix, scale, workspace_min, workspace_max, max_offset=0.6):
        self.axis_matrix = np.asarray(axis_matrix, dtype=float).reshape(3, 3)
        self.scale = np.asarray(scale, dtype=float).reshape(3)
        self.workspace_min = np.asarray(workspace_min, dtype=float).reshape(3)
        self.workspace_max = np.asarray(workspace_max, dtype=float).reshape(3)
        if np.any(self.workspace_min >= self.workspace_max):
            raise ValueError('workspace_min must be smaller than workspace_max')
        self.max_offset = float(max_offset)
        self.hand_anchor = None
        self.robot_anchor = None

    @property
    def anchored(self):
        return self.hand_anchor is not None

    def release(self):
        """Forget the anchors."""
        self.hand_anchor = None
        self.robot_anchor = None

    def anchor(self, hand_position, robot_position):
        """Start (or restart) the mapping: the current hand position maps to robot_position."""
        self.hand_anchor = np.asarray(hand_position, dtype=float).copy()
        self.robot_anchor = np.asarray(robot_position, dtype=float).copy()

    def map_vector(self, hand_vector):
        """Map a displacement or velocity of the hand to the robot base frame."""
        return self.scale * (self.axis_matrix @ np.asarray(hand_vector, dtype=float))

    def target(self, hand_position):
        """Target position of the robot for the given hand position."""
        if not self.anchored:
            raise RuntimeError('anchor() must be called before target()')
        offset = self.map_vector(np.asarray(hand_position, dtype=float) - self.hand_anchor)
        desired = self.robot_anchor + offset
        limited = self.robot_anchor + clamp_norm(offset, self.max_offset)
        # A robot that starts outside the box is not pulled in, it just cannot go further out.
        lower = np.minimum(self.workspace_min, self.robot_anchor)
        upper = np.maximum(self.workspace_max, self.robot_anchor)
        limited = np.clip(limited, lower, upper)
        # Slide the hand anchor by what was cut off, so that the same hand position
        # now maps exactly to the limited target.
        cut = desired - limited
        if np.any(cut != 0.0):
            hand_cut = np.divide(cut, self.scale, out=np.zeros(3), where=self.scale != 0.0)
            self.hand_anchor = self.hand_anchor + self.axis_matrix.T @ hand_cut
        return limited


def compute_linear_twist(target, target_velocity, reference, kp, feedforward_gain,
                         deadband, velocity_deadband, max_speed):
    """
    Velocity command that makes the reference position follow the target.

        v = feedforward_gain * target_velocity + kp * (target - reference)

    The feed-forward term removes the lag of a pure proportional law; small errors
    and small velocities are ignored so that sensor jitter does not move the robot.

    Args:
    ----
    target (array 3): Target position [m].
    target_velocity (array 3): Velocity of the target [m/s].
    reference (array 3): Current reference position of the controller [m].
    kp (float): Proportional gain [1/s].
    feedforward_gain (float): Gain on the target velocity (0..1).
    deadband (float): Position error that is ignored [m].
    velocity_deadband (float): Target speed that is ignored [m/s].
    max_speed (float): Limit of the commanded speed [m/s].

    Returns
    -------
    numpy array with the linear velocity command [m/s].

    """
    error = soft_deadband(np.asarray(target, dtype=float) - np.asarray(reference, dtype=float),
                          deadband)
    feedforward = soft_deadband(target_velocity, velocity_deadband)
    command = feedforward_gain * feedforward + kp * error
    if not np.all(np.isfinite(command)):
        return np.zeros(3)
    return clamp_norm(command, max_speed)
