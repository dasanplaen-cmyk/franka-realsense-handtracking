"""Tests of the 2D landmarks + depth -> 3D position pipeline."""
from handcv.hand_geometry import (
    deproject,
    HandPositionEstimator,
    palm_center_px,
    sample_depth,
)

import numpy as np

RATE = 30.0
FX = FY = 600.0
CX, CY = 320.0, 240.0


def landmarks_at(u, v, width=640, height=480, size=80.0):
    """21 fake landmarks whose palm points are centred on (u, v)."""
    points = np.tile([u / width, v / height], (21, 1)).astype(float)
    half = size / 2.0
    offsets = {0: (0.0, half), 5: (-half, -half / 2), 9: (0.0, -half),
               13: (half / 2, -half / 2), 17: (half / 2, half / 2)}
    mean = np.mean(list(offsets.values()), axis=0)
    for index, (du, dv) in offsets.items():
        points[index] = [(u + du - mean[0]) / width, (v + dv - mean[1]) / height]
    return points


def test_palm_center_uses_only_the_palm_landmarks():
    landmarks = landmarks_at(400.0, 200.0)
    u, v, size = palm_center_px(landmarks, 640, 480)
    assert abs(u - 400.0) < 1e-6 and abs(v - 200.0) < 1e-6
    assert size > 0.0
    # Moving a finger tip (closing the hand) does not move the palm centre.
    landmarks[8] = [0.1, 0.9]
    landmarks[12] = [0.9, 0.1]
    u2, v2, _ = palm_center_px(landmarks, 640, 480)
    assert abs(u2 - u) < 1e-9 and abs(v2 - v) < 1e-9


def test_sample_depth_is_robust_to_holes_and_background():
    depth = np.full((480, 640), 600, dtype=np.uint16)   # hand at 0.6 m (millimetres)
    depth[235:240, 315:330] = 0                          # holes
    depth[230:251, 328:331] = 2500                       # some background pixels
    value = sample_depth(depth, 320, 240, 10, depth_scale=0.001)
    assert abs(value - 0.6) < 1e-6


def test_sample_depth_rejects_invalid_data():
    depth = np.zeros((480, 640), dtype=np.uint16)
    assert sample_depth(depth, 320, 240, 10, depth_scale=0.001) is None
    assert sample_depth(depth, -5, 240, 10, depth_scale=0.001) is None
    assert sample_depth(depth, 320, 1000, 10, depth_scale=0.001) is None
    far = np.full((480, 640), 5.0, dtype=np.float32)     # metres, out of range
    assert sample_depth(far, 320, 240, 10, max_depth=1.5) is None
    near = np.full((480, 640), 0.5, dtype=np.float32)
    assert abs(sample_depth(near, 320, 240, 10) - 0.5) < 1e-6
    # The window is clipped at the image border.
    assert abs(sample_depth(near, 0, 0, 10) - 0.5) < 1e-6


def test_deproject():
    point = deproject(CX + 60.0, CY - 120.0, 0.5, FX, FY, CX, CY)
    assert np.allclose(point, [0.05, -0.10, 0.5])


def test_estimator_converges_to_a_static_hand():
    rng = np.random.default_rng(1)
    estimator = HandPositionEstimator()
    truth = np.array([0.08, -0.05, 0.60])
    outputs = []
    noise = np.array([0.001, 0.001, 0.002])   # typical jitter of the palm centre [m]
    for i in range(300):
        noisy = truth + rng.normal(0.0, noise)
        outputs.append(estimator.update(noisy[0] / noisy[2], noisy[1] / noisy[2],
                                        noisy[2], i / RATE))
    outputs = np.array(outputs[60:])
    assert np.allclose(outputs.mean(axis=0), truth, atol=1e-3)
    # Clearly smoother than the raw measurements.
    assert np.all(outputs.std(axis=0) < noise / 2.0)
    assert np.linalg.norm(estimator.velocity) < 0.05


def test_estimator_rejects_depth_outliers_and_bridges_dropouts():
    estimator = HandPositionEstimator(max_depth_jump=0.1, max_jump_frames=6,
                                      depth_hold_time=0.3)
    for i in range(30):
        estimator.update(0.1, 0.0, 0.6, i / RATE)
    # Two frames hit the background (1.4 m), two frames have no depth at all.
    out = None
    for i, depth in zip(range(30, 34), [1.4, 1.4, None, None]):
        out = estimator.update(0.1, 0.0, depth, i / RATE)
        assert out is not None
        assert abs(out[2] - 0.6) < 1e-6
    # A long dropout: the position becomes unknown.
    for i in range(34, 60):
        out = estimator.update(0.1, 0.0, None, i / RATE)
    assert out is None


def test_estimator_accepts_a_persistent_jump():
    estimator = HandPositionEstimator(max_depth_jump=0.1, max_jump_frames=3)
    for i in range(30):
        estimator.update(0.0, 0.0, 0.6, i / RATE)
    out = None
    for i in range(30, 40):
        out = estimator.update(0.0, 0.0, 0.9, i / RATE)
    assert out is not None
    assert abs(out[2] - 0.9) < 1e-6


def test_estimator_restarts_after_the_hand_was_lost():
    estimator = HandPositionEstimator(reset_time=0.5)
    for i in range(30):
        estimator.update(0.0, 0.0, 0.6, i / RATE)
    # One second later the hand shows up somewhere else: no smoothing from the old spot.
    out = estimator.update(0.5, 0.0, 0.5, 2.0)
    assert np.allclose(out, [0.25, 0.0, 0.5])
    assert np.allclose(estimator.velocity, 0.0)


def test_estimator_restarts_when_the_clock_is_set_back():
    estimator = HandPositionEstimator()
    for i in range(10):
        estimator.update(0.0, 0.0, 0.5, 1000.0 + i / 30.0)
    position = estimator.update(0.2, 0.0, 0.55, 10.0)
    assert np.allclose(position, [0.2 * 0.55, 0.0, 0.55])


def test_filter_parameters_can_be_changed_on_the_fly():
    estimator = HandPositionEstimator()
    estimator.configure_filters(min_cutoff=2.0, beta=3.0, depth_min_cutoff=0.5)
    assert estimator._xy_filter.min_cutoff == 2.0
    assert estimator._xy_filter.beta == 3.0
    assert estimator._z_filter.min_cutoff == 0.5
