"""Tests of the One Euro filter."""
from handcv.one_euro_filter import OneEuroFilter, smoothing_factor

import numpy as np

RATE = 30.0


def run(filt, samples, rate=RATE):
    return np.array([filt(x, i / rate) for i, x in enumerate(samples)])


def test_smoothing_factor_limits():
    assert smoothing_factor(0.0, 0.01) == 1.0
    assert smoothing_factor(1.0, 0.0) == 1.0
    assert 0.0 < smoothing_factor(1.0, 1.0 / 30.0) < 1.0
    # A higher cutoff means less smoothing.
    assert smoothing_factor(10.0, 1.0 / 30.0) > smoothing_factor(1.0, 1.0 / 30.0)


def test_first_sample_is_returned_unchanged():
    filt = OneEuroFilter()
    assert not filt.initialized
    assert filt(3.5, 0.0) == 3.5
    assert filt.initialized


def test_removes_jitter_of_a_still_signal():
    rng = np.random.default_rng(0)
    noisy = 0.5 + rng.normal(0.0, 0.002, 600)
    out = run(OneEuroFilter(min_cutoff=1.0, beta=15.0), noisy)
    # After the transient the jitter is reduced at least 2.5 times.
    assert np.std(out[100:]) < np.std(noisy[100:]) / 2.5
    assert abs(np.mean(out[100:]) - 0.5) < 5e-4


def test_follows_fast_motion_with_little_lag():
    # 0.5 m/s ramp: a fixed 1 Hz low-pass lags 80 mm, the adaptive filter far less.
    t = np.arange(90) / RATE
    ramp = 0.5 * t
    adaptive = run(OneEuroFilter(min_cutoff=1.0, beta=15.0), ramp)
    fixed = run(OneEuroFilter(min_cutoff=1.0, beta=0.0), ramp)
    assert ramp[-1] - fixed[-1] > 0.06
    assert ramp[-1] - adaptive[-1] < 0.02


def test_velocity_estimate():
    t = np.arange(150) / RATE
    filt = OneEuroFilter(min_cutoff=1.0, beta=15.0)
    run(filt, 0.3 * t)
    assert abs(float(filt.velocity) - 0.3) < 0.01


def test_vector_input_is_filtered_isotropically():
    filt = OneEuroFilter(min_cutoff=1.0, beta=10.0)
    direction = np.array([0.6, 0.8])
    out = None
    for i in range(60):
        out = filt(direction * 0.2 * i / RATE, i / RATE)
    # The filtered point stays on the line of motion.
    assert abs(out[0] * direction[1] - out[1] * direction[0]) < 1e-9
    assert out.shape == (2,)


def test_old_samples_are_ignored_and_reset_restarts():
    filt = OneEuroFilter()
    filt(1.0, 1.0)
    assert filt(100.0, 0.5) == 1.0   # older than the previous sample
    assert filt(100.0, 1.0) == 1.0   # same stamp
    filt.reset()
    assert filt(7.0, 0.0) == 7.0
