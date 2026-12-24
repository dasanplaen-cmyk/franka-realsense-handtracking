"""Tests of the teleoperation status drawn on /cv_image."""
from handcv.overlay import draw_status

import numpy as np


def status(**fields):
    base = {'state': 'TRACKING', 'moving': True, 'speed': 0.12, 'gesture': 'Closed_Fist',
            'action': 'CLOSE GRIPPER', 'progress': 0.6, 'gripper': 'OPEN'}
    base.update(fields)
    return base


def changed(image, rows):
    """Count the pixels that are no longer the background colour in a band of rows."""
    return int((image[rows[0]:rows[1]] != 200).any(axis=2).sum())


FIRST_LINE, SECOND_LINE = (10, 42), (50, 76)


def test_draws_in_place_and_keeps_the_size():
    image = np.full((480, 640, 3), 200, np.uint8)
    out = draw_status(image, status())
    assert out is image and image.shape == (480, 640, 3)
    assert image[100:, :].min() == 200                # only the top left corner is used
    assert changed(image, FIRST_LINE) > 500


def test_progress_line_only_while_a_gesture_is_held():
    held = np.full((480, 640, 3), 200, np.uint8)
    draw_status(held, status())
    idle = np.full((480, 640, 3), 200, np.uint8)
    draw_status(idle, status(action='', progress=0.9))
    assert changed(held, SECOND_LINE) > 300
    assert changed(idle, SECOND_LINE) == 0


def test_stopped_and_no_data():
    stopped = np.full((480, 640, 3), 200, np.uint8)
    draw_status(stopped, status(moving=False, action=''))
    red = (np.abs(stopped[FIRST_LINE[0]:FIRST_LINE[1]].astype(int) - [235, 70, 60])
           .sum(axis=2) < 40)
    assert red.sum() > 50                             # 'STOPPED' in red
    none = np.full((480, 640, 3), 200, np.uint8)
    draw_status(none, None, 'xy')
    assert changed(none, FIRST_LINE) > 0 and changed(none, SECOND_LINE) == 0


def test_text_scales_with_the_image():
    small = np.full((480, 640, 3), 200, np.uint8)
    large = np.full((960, 1280, 3), 200, np.uint8)
    draw_status(small, status())
    draw_status(large, status())
    # Ideally 4 times the pixels; the exact number depends on the font of the OpenCV version.
    assert changed(large, (0, 200)) > 2.5 * changed(small, (0, 100))


def test_tiny_image_does_not_crash():
    image = np.zeros((60, 120, 3), np.uint8)
    draw_status(image, status(state='HOLD', moving=False))
