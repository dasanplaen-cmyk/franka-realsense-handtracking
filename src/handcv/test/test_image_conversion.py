"""Tests of the sensor_msgs/Image <-> numpy conversion (no cv_bridge)."""
from handcv.image_conversion import image_to_numpy, image_to_rgb, rgb_to_image

import numpy as np

import pytest

from sensor_msgs.msg import Image


def make_image(array, encoding, padding=0):
    array = np.ascontiguousarray(array)
    msg = Image()
    msg.height, msg.width = array.shape[:2]
    msg.encoding = encoding
    row_bytes = array.strides[0]
    msg.step = row_bytes + padding
    rows = array.view(np.uint8).reshape(msg.height, row_bytes)
    msg.data = np.hstack([rows, np.zeros((msg.height, padding), np.uint8)]).tobytes()
    return msg


def test_rgb_round_trip():
    rgb = np.random.default_rng(0).integers(0, 255, (4, 6, 3), dtype=np.uint8)
    msg = rgb_to_image(rgb)
    assert msg.encoding == 'rgb8' and msg.step == 18
    assert np.array_equal(image_to_rgb(msg), rgb)


def test_bgr_is_converted_to_rgb():
    rgb = np.random.default_rng(1).integers(0, 255, (3, 5, 3), dtype=np.uint8)
    assert np.array_equal(image_to_rgb(make_image(rgb[:, :, ::-1], 'bgr8')), rgb)
    bgra = np.dstack([rgb[:, :, ::-1], np.full((3, 5), 255, np.uint8)])
    assert np.array_equal(image_to_rgb(make_image(bgra, 'bgra8')), rgb)


def test_depth_16uc1_with_row_padding():
    depth = np.arange(12, dtype=np.uint16).reshape(3, 4) * 100
    out = image_to_numpy(make_image(depth, '16UC1', padding=8))
    assert out.dtype == np.uint16 and np.array_equal(out, depth)


def test_depth_32fc1():
    depth = np.linspace(0.2, 1.5, 12, dtype=np.float32).reshape(3, 4)
    assert np.allclose(image_to_numpy(make_image(depth, '32FC1')), depth)


def test_yuyv():
    # A uniform mid-grey YUYV image (Y=128, U=V=128) is grey in RGB.
    msg = Image()
    msg.height, msg.width, msg.encoding, msg.step = 2, 4, 'yuv422_yuy2', 8
    msg.data = bytes([128] * 16)
    assert np.all(np.abs(image_to_rgb(msg).astype(int) - 128) <= 1)


@pytest.mark.parametrize('encoding, order', [
    ('yuyv', 'YUYV'), ('yuv422_yuy2', 'YUYV'), ('uyvy', 'UYVY'), ('yuv422', 'UYVY')])
def test_yuv422_byte_order(encoding, order):
    # A saturated red: Y=76, U=85, V=255.
    red = {'YUYV': [76, 85, 76, 255], 'UYVY': [85, 76, 255, 76]}[order]
    msg = Image()
    msg.height, msg.width, msg.encoding, msg.step = 2, 4, encoding, 8
    msg.data = bytes(red * 4)
    assert np.all(np.abs(image_to_rgb(msg).astype(int) - [254, 0, 0]) <= 2)


def test_unknown_encoding():
    msg = make_image(np.zeros((2, 2), np.uint8), 'bayer_rggb8')
    with pytest.raises(ValueError):
        image_to_numpy(msg)
