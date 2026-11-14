"""
Minimal teleoperation status drawn on the annotated image (/cv_image).

Two lines in the top left corner:

    * TRACKING   MOVING 0.12 m/s
    CLOSE GRIPPER  60%

The first line is always shown (state + moving/stopped). The second one only appears
while a gesture is being held and shows the action it will trigger and how far the
hold has progressed (it fires at 100 %).

Plain OpenCV + numpy, no ROS, so it can be tested on its own.
"""
import cv2 as cv

import numpy as np

# Colours are RGB (the image published on /cv_image is rgb8).
WHITE = (255, 255, 255)
GREY = (170, 170, 170)
GREEN = (60, 200, 90)
RED = (235, 70, 60)
ORANGE = (255, 160, 40)
YELLOW = (240, 210, 50)

STATE_COLORS = {
    'DISARMED': GREY,
    'CLUTCH': ORANGE,
    'TRACKING': GREEN,
    'HOLD': YELLOW,
}
# What each held gesture will do, as shown to the operator.
ACTIONS = {
    'ARM / CLUTCH': 'ARM',
    'STOP': 'STOP',
    'CLOSE GRIPPER': 'CLOSE GRIPPER',
    'OPEN GRIPPER': 'OPEN GRIPPER',
    'FOLLOW HAND': 'FOLLOW HAND',
}

FONT = cv.FONT_HERSHEY_SIMPLEX
REFERENCE_WIDTH = 640.0          # the sizes below are for a 640 px wide image


def _text(image, text, origin, color, scale, thickness):
    # Shadow offset by a pixel or two. (Not a thicker copy: OpenCV 5 renders text with a
    # TrueType font whose glyphs get wider with the thickness, so it would not align.)
    offset = max(1, thickness // 2 + 1)
    shadow = (origin[0] + offset, origin[1] + offset)
    cv.putText(image, text, shadow, FONT, scale, (0, 0, 0), thickness, cv.LINE_AA)
    cv.putText(image, text, origin, FONT, scale, color, thickness, cv.LINE_AA)
    (width, _), _ = cv.getTextSize(text, FONT, scale, thickness)
    return origin[0] + width


def draw_status(image, status, tracking_mode='xyz'):
    """
    Draw the teleoperation status in the top left corner of an RGB image (in place).

    Args:
    ----
    image (np.array, HxWx3 uint8): The image to draw on.
    status (dict or None): Fields of hand_interfaces/TeleopStatus (state, moving,
        speed, gesture, action, progress, gripper). None: no data from the bridge.
    tracking_mode (str): 'xyz' or 'xy'; 'xy' adds a small "2D" tag to the first line.

    Returns
    -------
    The same image.

    """
    k = max(image.shape[1] / REFERENCE_WIDTH, 0.5)
    scale, thickness = 0.8 * k, max(1, int(round(2 * k)))
    line = int(round(34 * k))
    x, y = int(round(14 * k)), int(round(34 * k))

    if status is None:
        _text(image, 'NO TELEOP DATA', (x, y), GREY, scale, thickness)
        return image

    state = status.get('state', '') or '?'
    color = STATE_COLORS.get(state, WHITE)
    radius = int(round(8 * k))
    center = (x + radius, y - int(round(9 * k)))
    cv.circle(image, (center[0] + 1, center[1] + 1), radius, (0, 0, 0), -1, cv.LINE_AA)
    cv.circle(image, center, radius, color, -1, cv.LINE_AA)
    end = _text(image, state, (x + 2 * radius + int(round(10 * k)), y), color, scale,
                thickness)

    gap = int(round(24 * k))
    if status.get('moving'):
        end = _text(image, f"MOVING {status.get('speed', 0.0):.2f} m/s", (end + gap, y),
                    WHITE, scale, thickness)
    else:
        end = _text(image, 'STOPPED', (end + gap, y), RED, scale, thickness)
    if tracking_mode == 'xy':
        _text(image, '2D', (end + gap, y), GREY, 0.6 * scale, thickness)

    action = status.get('action', '')
    if action:
        progress = float(np.clip(status.get('progress', 0.0), 0.0, 1.0))
        done = progress >= 1.0
        _text(image, f'{ACTIONS.get(action, action)}  {int(progress * 100):d}%',
              (x, y + line), GREEN if done else WHITE, scale, thickness)
    return image
