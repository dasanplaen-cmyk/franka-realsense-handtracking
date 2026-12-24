"""Tests of the hand -> robot mapping and of the twist law."""
from cv_franka_bridge.teleop_math import (
    clamp_norm,
    compute_linear_twist,
    GestureHold,
    HandToRobotMapper,
    parse_axis_map,
    soft_deadband,
    VelocityEstimator,
)

import numpy as np

import pytest

AXES = ['z', '-x', '-y']
WS_MIN = [0.25, -0.45, 0.08]
WS_MAX = [0.70, 0.45, 0.80]


def make_mapper(scale=(1.0, 1.0, 1.0), max_offset=0.6):
    return HandToRobotMapper(parse_axis_map(AXES), scale, WS_MIN, WS_MAX, max_offset)


def test_parse_axis_map_default_mapping():
    matrix = parse_axis_map(AXES)
    # Hand away from the camera (+z) -> robot forward (+x).
    assert np.allclose(matrix @ [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    # Hand to the right of the image (+x) -> robot -y.
    assert np.allclose(matrix @ [1.0, 0.0, 0.0], [0.0, -1.0, 0.0])
    # Hand down in the image (+y) -> robot down (-z).
    assert np.allclose(matrix @ [0.0, 1.0, 0.0], [0.0, 0.0, -1.0])
    assert abs(abs(np.linalg.det(matrix)) - 1.0) < 1e-12


@pytest.mark.parametrize('axes', [['x', 'y'], ['x', 'x', 'z'], ['x', 'y', 'w'], ['x', '', 'z']])
def test_parse_axis_map_rejects_invalid_maps(axes):
    with pytest.raises(ValueError):
        parse_axis_map(axes)


def test_clamp_norm_and_soft_deadband():
    assert np.allclose(clamp_norm([3.0, 4.0, 0.0], 1.0), [0.6, 0.8, 0.0])
    assert np.allclose(clamp_norm([0.3, 0.4, 0.0], 1.0), [0.3, 0.4, 0.0])
    assert np.allclose(soft_deadband([0.001, 0.0, 0.0], 0.003), 0.0)
    assert np.allclose(soft_deadband([0.013, 0.0, 0.0], 0.003), [0.010, 0.0, 0.0])
    # Continuous at the threshold.
    assert np.linalg.norm(soft_deadband([0.0030001, 0.0, 0.0], 0.003)) < 1e-6


def test_velocity_estimator():
    estimator = VelocityEstimator(cutoff=4.0)
    velocity = np.array([0.1, -0.2, 0.05])
    for i in range(90):
        estimator.update(velocity * i / 30.0, i / 30.0)
    assert np.allclose(estimator.velocity, velocity, atol=2e-3)
    # A long gap resets the estimate instead of producing a spike.
    estimator.update([5.0, 5.0, 5.0], 100.0)
    assert np.allclose(estimator.velocity, 0.0)


def test_velocity_estimator_survives_a_clock_set_back():
    estimator = VelocityEstimator(cutoff=4.0)
    for i in range(30):
        estimator.update([0.1 * i / 30.0, 0.0, 0.0], 1000.0 + i / 30.0)
    # The old velocity must not be kept for ever ...
    estimator.update([0.0, 0.0, 0.0], 10.0)
    assert np.allclose(estimator.velocity, 0.0)
    # ... and the estimate goes on with the new clock.
    for i in range(1, 60):
        estimator.update([-0.2 * i / 30.0, 0.0, 0.0], 10.0 + i / 30.0)
    assert np.allclose(estimator.velocity, [-0.2, 0.0, 0.0], atol=5e-3)


def feed(hold, gesture, t0, duration, rate=30.0):
    """Feed one gesture at camera rate; return the triggered gestures and the end time."""
    fired = []
    t = t0
    while t < t0 + duration - 1e-9:
        event = hold.update(gesture, t)
        if event is not None:
            fired.append((event, round(t - t0, 3)))
        t += 1.0 / rate
    return fired, t


def test_gesture_triggers_after_the_hold_time_only_once():
    hold = GestureHold(hold_time=1.0, grace_time=0.2)
    fired, t = feed(hold, 'Closed_Fist', 0.0, 0.9)
    assert fired == [] and 0.85 < hold.progress(t) < 0.95
    fired, t = feed(hold, 'Closed_Fist', t, 2.0)
    assert len(fired) == 1 and fired[0][0] == 'Closed_Fist'
    assert hold.progress(t) == 1.0


def test_short_misclassifications_do_not_restart_the_timer():
    hold = GestureHold(hold_time=1.0, grace_time=0.2)
    _, t = feed(hold, 'Thumb_Up', 0.0, 0.6)
    _, t = feed(hold, 'Closed_Fist', t, 0.1)        # 3 wrong frames
    assert hold.gesture == 'Thumb_Up'
    fired, t = feed(hold, 'Thumb_Up', t, 0.4)
    assert [g for g, _ in fired] == ['Thumb_Up']     # 0.6 + 0.1 + 0.3 s


def test_a_new_gesture_restarts_the_timer_from_when_it_appeared():
    hold = GestureHold(hold_time=1.0, grace_time=0.2)
    _, t = feed(hold, 'Thumb_Up', 0.0, 0.8)
    start = t
    fired, t = feed(hold, 'Open_Palm', t, 0.5)
    assert fired == [] and hold.gesture == 'Open_Palm'
    assert abs(hold.progress(t) - (t - start)) < 0.05
    fired, t = feed(hold, 'Open_Palm', t, 0.6)
    assert [g for g, _ in fired] == ['Open_Palm']
    hold.reset()
    assert hold.gesture is None and hold.progress(t) == 0.0


def test_mapper_reproduces_relative_hand_motion():
    mapper = make_mapper()
    hand = np.array([0.05, -0.02, 0.60])
    robot = np.array([0.45, 0.0, 0.40])
    mapper.anchor(hand, robot)
    # No hand motion -> the robot stays where it is (no jump when tracking starts).
    assert np.allclose(mapper.target(hand), robot)
    # 10 cm away from the camera, 5 cm to the right, 3 cm up (image y is down).
    target = mapper.target(hand + [0.05, -0.03, 0.10])
    assert np.allclose(target, robot + [0.10, -0.05, 0.03])


def test_mapper_scale():
    mapper = make_mapper(scale=(2.0, 0.5, 1.0))
    mapper.anchor(np.zeros(3), np.array([0.45, 0.0, 0.40]))
    assert np.allclose(mapper.target([0.1, 0.0, 0.05]), [0.55, -0.05, 0.40])
    assert np.allclose(mapper.map_vector([0.1, 0.0, 0.05]), [0.10, -0.05, 0.0])


def test_mapper_limits_slide_the_anchor():
    mapper = make_mapper()
    robot = np.array([0.45, 0.0, 0.40])
    mapper.anchor(np.zeros(3), robot)
    # The hand goes 60 cm away from the camera: the robot stops at the box (x = 0.70).
    limited = mapper.target([0.0, 0.0, 0.60])
    assert np.allclose(limited, [0.70, 0.0, 0.40])
    # Staying there keeps the target fixed (no drift).
    for _ in range(5):
        assert np.allclose(mapper.target([0.0, 0.0, 0.60]), limited)
    # Coming back 5 cm moves the robot back 5 cm immediately.
    assert np.allclose(mapper.target([0.0, 0.0, 0.55]), [0.65, 0.0, 0.40])


def test_mapper_never_pulls_a_robot_that_starts_outside_the_box():
    mapper = make_mapper()
    robot = np.array([0.80, 0.0, 0.40])     # beyond x max = 0.70
    mapper.anchor(np.zeros(3), robot)
    assert np.allclose(mapper.target(np.zeros(3)), robot)
    assert np.allclose(mapper.target([0.0, 0.0, 0.10]), robot)        # not further out
    # Pulling the hand back 15 cm from there brings the robot 15 cm back, into the box.
    assert np.allclose(mapper.target([0.0, 0.0, -0.05]), [0.65, 0.0, 0.40])


def test_mapper_requires_an_anchor():
    mapper = make_mapper()
    with pytest.raises(RuntimeError):
        mapper.target(np.zeros(3))
    mapper.anchor(np.zeros(3), np.array([0.45, 0.0, 0.40]))
    mapper.release()
    assert not mapper.anchored


def test_twist_is_zero_inside_the_deadbands():
    twist = compute_linear_twist(
        target=[0.452, 0.0, 0.40], target_velocity=[0.005, 0.0, 0.0],
        reference=[0.45, 0.0, 0.40], kp=4.0, feedforward_gain=0.8,
        deadband=0.003, velocity_deadband=0.01, max_speed=0.25)
    assert np.allclose(twist, 0.0)


def test_twist_law_and_speed_limit():
    twist = compute_linear_twist(
        target=[0.50, 0.0, 0.40], target_velocity=[0.11, 0.0, 0.0],
        reference=[0.487, 0.0, 0.40], kp=4.0, feedforward_gain=0.5,
        deadband=0.003, velocity_deadband=0.01, max_speed=0.25)
    assert np.allclose(twist, [0.5 * 0.10 + 4.0 * 0.010, 0.0, 0.0])
    fast = compute_linear_twist(
        target=[1.5, 1.0, 0.4], target_velocity=[0.0, 0.0, 0.0], reference=[0.45, 0.0, 0.40],
        kp=4.0, feedforward_gain=0.8, deadband=0.0, velocity_deadband=0.0, max_speed=0.25)
    assert abs(np.linalg.norm(fast) - 0.25) < 1e-12
    bad = compute_linear_twist(
        target=[np.nan, 0.0, 0.0], target_velocity=[0.0, 0.0, 0.0], reference=[0.0, 0.0, 0.0],
        kp=4.0, feedforward_gain=0.8, deadband=0.0, velocity_deadband=0.0, max_speed=0.25)
    assert np.allclose(bad, 0.0)


def test_closed_loop_reference_follows_a_moving_hand():
    """The reference integrates the twist (as the controller does) and tracks the target."""
    mapper = make_mapper()
    estimator = VelocityEstimator(cutoff=4.0)
    reference = np.array([0.45, 0.0, 0.40])
    twist = np.zeros(3)
    dt = 0.01
    max_acceleration = 1.5
    hand = np.array([0.0, 0.0, 0.60])
    mapper.anchor(hand, reference)
    worst_error = 0.0
    for step in range(600):
        t = step * dt
        # The hand moves 12 cm to the left of the image and back in a smooth cycle.
        hand = np.array([-0.06 * (1.0 - np.cos(2.0 * np.pi * t / 4.0)), 0.0, 0.60])
        if step % 3 == 0:               # the camera delivers 33 Hz
            estimator.update(hand, t)
            sampled = hand
        target = mapper.target(sampled)
        command = compute_linear_twist(
            target, mapper.map_vector(estimator.velocity), reference, kp=4.0,
            feedforward_gain=0.8, deadband=0.003, velocity_deadband=0.01, max_speed=0.25)
        # Controller: acceleration limited integration of the twist.
        twist = twist + clamp_norm(command - twist, max_acceleration * dt)
        reference = reference + twist * dt
        ideal = np.array([0.45, 0.06 * (1.0 - np.cos(2.0 * np.pi * t / 4.0)), 0.40])
        worst_error = max(worst_error, float(np.linalg.norm(reference - ideal)))
    # Peak hand speed is ~0.09 m/s: the reference stays within 1.5 cm of the ideal path.
    assert worst_error < 0.015
