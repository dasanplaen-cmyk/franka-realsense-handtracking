"""
sensor_msgs/Image <-> numpy without cv_bridge.

cv_bridge on ROS 2 Humble is compiled against NumPy 1.x and fails to import (or to
convert images) with NumPy 2 or OpenCV 5, which pip installs together with
MediaPipe. The handful of encodings used by the cameras is easy to handle directly.
"""
import numpy as np

# encoding -> (dtype, channels)
_ENCODINGS = {
    'rgb8': (np.uint8, 3),
    'bgr8': (np.uint8, 3),
    'rgba8': (np.uint8, 4),
    'bgra8': (np.uint8, 4),
    'mono8': (np.uint8, 1),
    '8UC1': (np.uint8, 1),
    '8UC3': (np.uint8, 3),
    'mono16': (np.uint16, 1),
    '16UC1': (np.uint16, 1),
    '32FC1': (np.float32, 1),
}

# Packed YUV 4:2:2 encodings -> offsets of (Y0, Y1, U, V) in each group of 4 bytes.
# In ROS the deprecated name 'yuv422' means UYVY, not YUYV.
_YUV422_ORDER = {
    'yuyv': (0, 2, 1, 3),
    'yuv422_yuy2': (0, 2, 1, 3),
    'uyvy': (1, 3, 0, 2),
    'yuv422': (1, 3, 0, 2),
}


def image_to_numpy(msg):
    """
    Return the pixels of a sensor_msgs/Image as a numpy array (no copy if possible).

    The result has shape (height, width) for one channel images and
    (height, width, channels) otherwise. Raises ValueError for unknown encodings.
    """
    encoding = msg.encoding
    if encoding in _YUV422_ORDER:
        return _yuv422_to_rgb(msg)
    if encoding not in _ENCODINGS:
        raise ValueError(f"unsupported image encoding '{encoding}'")
    dtype, channels = _ENCODINGS[encoding]
    dtype = np.dtype(dtype).newbyteorder('>' if msg.is_bigendian else '<')
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    pixels = rows[:, :msg.width * channels * dtype.itemsize].copy().view(dtype)
    if channels == 1:
        return pixels.reshape(msg.height, msg.width)
    return pixels.reshape(msg.height, msg.width, channels)


def image_to_rgb(msg):
    """Return a colour sensor_msgs/Image as an RGB uint8 array (height, width, 3)."""
    array = image_to_numpy(msg)
    encoding = msg.encoding
    if encoding in ('bgr8', '8UC3'):
        return np.ascontiguousarray(array[:, :, ::-1])
    if encoding == 'bgra8':
        return np.ascontiguousarray(array[:, :, 2::-1])
    if encoding == 'rgba8':
        return np.ascontiguousarray(array[:, :, :3])
    if array.ndim == 2:
        if array.dtype != np.uint8:
            raise ValueError(f"cannot use a '{encoding}' image as a colour image")
        return np.ascontiguousarray(np.repeat(array[:, :, None], 3, axis=2))
    return np.ascontiguousarray(array)


def rgb_to_image(array, header=None):
    """Build an rgb8 sensor_msgs/Image from an RGB uint8 array."""
    from sensor_msgs.msg import Image

    array = np.ascontiguousarray(array, dtype=np.uint8)
    msg = Image()
    if header is not None:
        msg.header = header
    msg.height, msg.width = int(array.shape[0]), int(array.shape[1])
    msg.encoding = 'rgb8'
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = array.tobytes()
    return msg


def _yuv422_to_rgb(msg):
    """Convert a packed YUV 4:2:2 image, the default format of many USB cameras, to RGB."""
    y0, y1, u_offset, v_offset = _YUV422_ORDER[msg.encoding]
    data = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    data = data[:, :msg.width * 2].reshape(msg.height, msg.width // 2, 4).astype(np.float32)
    y = np.empty((msg.height, msg.width), dtype=np.float32)
    y[:, 0::2] = data[:, :, y0]
    y[:, 1::2] = data[:, :, y1]
    u = np.repeat(data[:, :, u_offset], 2, axis=1) - 128.0
    v = np.repeat(data[:, :, v_offset], 2, axis=1) - 128.0
    rgb = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], axis=2)
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)
