"""
Geometry of the tracked hand: from 2D landmarks and a depth image to a smooth 3D point.

Everything in this module is plain numpy (no ROS, no MediaPipe) so that it can be
unit tested and tuned offline.
"""
import numpy as np

from .one_euro_filter import OneEuroFilter

# Landmarks of the palm: wrist and the four finger knuckles (MCP joints). Unlike the
# finger tips they barely move when the hand opens or closes, so the gripper gestures
# do not drag the robot.
PALM_LANDMARKS = (0, 5, 9, 13, 17)


def palm_center_px(landmarks, width, height):
    """
    Centre and size of the palm in pixels.

    Args:
    ----
    landmarks (array, 21x2 or 21x3): Normalised image coordinates of the hand landmarks.
    width, height (int): Size of the image the landmarks refer to.

    Returns
    -------
    (u, v, size): Pixel coordinates of the palm centre and the palm size [px].

    """
    points = np.asarray(landmarks, dtype=float)[:, :2] * np.array([width, height], dtype=float)
    center = points[list(PALM_LANDMARKS)].mean(axis=0)
    size = max(
        float(np.linalg.norm(points[5] - points[17])),
        float(np.linalg.norm(points[0] - points[9])))
    return float(center[0]), float(center[1]), size


def sample_depth(depth, u, v, half_window, depth_scale=1.0,
                 min_depth=0.1, max_depth=2.0, min_valid=5):
    """
    Robust depth of the surface around a pixel.

    The median of the valid pixels in a square window is used: it ignores the holes
    of the depth image and is not dragged by background pixels at the border of the
    hand the way a mean is.

    Args:
    ----
    depth (array, HxW): Depth image.
    u, v (float): Pixel (column, row) in the depth image.
    half_window (int): Half size of the window [px].
    depth_scale (float): Factor that converts the image values to metres.
    min_depth, max_depth (float): Range of plausible depths [m].
    min_valid (int): Minimum number of valid pixels required.

    Returns
    -------
    The depth in metres, or None when there is no reliable measurement.

    """
    rows, cols = depth.shape[:2]
    u = int(round(u))
    v = int(round(v))
    if u < 0 or v < 0 or u >= cols or v >= rows:
        return None
    half_window = max(int(half_window), 0)
    patch = depth[max(v - half_window, 0):min(v + half_window + 1, rows),
                  max(u - half_window, 0):min(u + half_window + 1, cols)]
    values = patch.astype(np.float32).ravel() * depth_scale
    valid = values[np.isfinite(values) & (values > min_depth) & (values < max_depth)]
    if valid.size < min_valid:
        return None
    return float(np.median(valid))


def deproject(u, v, z, fx, fy, cx, cy):
    """Pixel + depth -> 3D point in the camera optical frame (x right, y down, z forward)."""
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=float)


class HandPositionEstimator:
    """
    Smooth 3D position of the palm from noisy per-frame measurements.

    * Depth samples that jump away from the current estimate are rejected (they are
      almost always background pixels or holes); a jump that persists is accepted.
    * Short depth dropouts are bridged with the last good depth.
    * The depth and the lateral position are smoothed with One Euro filters. The
      lateral position is computed with the *filtered* depth, so depth noise does
      not shake the point sideways.
    """

    def __init__(self, min_cutoff=1.0, beta=15.0, d_cutoff=1.0,
                 depth_min_cutoff=0.7, depth_beta=10.0,
                 max_depth_jump=0.10, max_jump_frames=6,
                 depth_hold_time=0.3, reset_time=0.5):
        """
        Create the estimator.

        Args:
        ----
        min_cutoff (float): Cutoff at rest of the lateral (x, y) position filter [Hz].
        beta (float): Speed coefficient of the lateral position filter [Hz / (m/s)].
        d_cutoff (float): Cutoff of the speed estimate of both filters [Hz].
        depth_min_cutoff (float): Cutoff at rest of the depth (z) filter [Hz].
        depth_beta (float): Speed coefficient of the depth filter [Hz / (m/s)].
        max_depth_jump (float): Depth change per frame treated as an outlier [m].
        max_jump_frames (int): Outliers in a row after which the jump is believed.
        depth_hold_time (float): Longest depth dropout that is bridged [s].
        reset_time (float): Gap without measurements after which the filters restart [s].

        """
        self._xy_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._z_filter = OneEuroFilter(depth_min_cutoff, depth_beta, d_cutoff)
        self.max_depth_jump = float(max_depth_jump)
        self.max_jump_frames = int(max_jump_frames)
        self.depth_hold_time = float(depth_hold_time)
        self.reset_time = float(reset_time)
        self.reset()

    def configure_filters(self, min_cutoff=None, beta=None, d_cutoff=None,
                          depth_min_cutoff=None, depth_beta=None):
        """Change filter parameters on the fly (None keeps the current value)."""
        if min_cutoff is not None:
            self._xy_filter.min_cutoff = float(min_cutoff)
        if beta is not None:
            self._xy_filter.beta = float(beta)
        if d_cutoff is not None:
            self._xy_filter.d_cutoff = float(d_cutoff)
            self._z_filter.d_cutoff = float(d_cutoff)
        if depth_min_cutoff is not None:
            self._z_filter.min_cutoff = float(depth_min_cutoff)
        if depth_beta is not None:
            self._z_filter.beta = float(depth_beta)

    def reset(self):
        """Restart the filters (e.g. after the hand was lost)."""
        self._xy_filter.reset()
        self._z_filter.reset()
        self._last_update = None
        self._last_valid_depth = None
        self._jump_count = 0

    @property
    def velocity(self):
        """Return the filtered velocity [m/s] in the camera frame (zeros before any sample)."""
        if not self._xy_filter.initialized or not self._z_filter.initialized:
            return np.zeros(3)
        return np.array([self._xy_filter.velocity[0], self._xy_filter.velocity[1],
                         float(self._z_filter.velocity)])

    def _gated_depth(self, depth, t):
        """Return the depth to feed to the filter, or None if there is none."""
        if depth is not None and self._z_filter.initialized:
            if abs(depth - float(self._z_filter.value)) > self.max_depth_jump:
                self._jump_count += 1
                if self._jump_count > self.max_jump_frames:
                    # The new depth is consistent: the hand really is there.
                    self._xy_filter.reset()
                    self._z_filter.reset()
                    self._jump_count = 0
                else:
                    depth = None
            else:
                self._jump_count = 0

        if depth is not None:
            self._last_valid_depth = t
            return depth
        # Bridge short dropouts with the last estimate.
        if (self._z_filter.initialized and self._last_valid_depth is not None
                and t - self._last_valid_depth <= self.depth_hold_time):
            return float(self._z_filter.value)
        return None

    def update(self, x_norm, y_norm, depth, t):
        """
        Add one measurement.

        Args:
        ----
        x_norm, y_norm (float): Normalised image coordinates of the palm centre,
            (u - cx) / fx and (v - cy) / fy.
        depth (float or None): Measured depth [m], None when it is not available.
        t (float): Time stamp of the image [s].

        Returns
        -------
        The filtered point [x, y, z] in the camera optical frame [m], or None when
        the position is currently unknown.

        """
        # The absolute value also covers a camera clock that was set back: the filters
        # ignore old samples, so without a restart the position would stay frozen.
        if self._last_update is not None and abs(t - self._last_update) > self.reset_time:
            self.reset()
        depth = self._gated_depth(depth, t)
        if depth is None:
            return None
        z = float(self._z_filter(depth, t))
        xy = self._xy_filter([x_norm * z, y_norm * z], t)
        self._last_update = t
        return np.array([xy[0], xy[1], z], dtype=float)
