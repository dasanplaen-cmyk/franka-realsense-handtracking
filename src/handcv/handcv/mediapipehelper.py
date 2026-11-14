"""Thin wrapper around the MediaPipe gesture recognizer (hand landmarks + gestures)."""
import os

from ament_index_python import get_package_share_directory

import cv2

import mediapipe as mp

import numpy as np

# Pairs of hand landmarks that are joined by a line when drawing the hand.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


class MediaPipeRos:
    """
    Hand landmark and gesture recognition.

    The recognizer runs in VIDEO mode: the hand found in one frame is tracked in the
    next one instead of running the (slower, jumpier) palm detector on every frame.
    """

    def __init__(self, num_hands=2, min_hand_detection_confidence=0.6,
                 min_hand_presence_confidence=0.6, min_tracking_confidence=0.6,
                 model_path=None):
        """
        Load the model.

        Args:
        ----
        num_hands (int): Maximum number of hands to look for.
        min_hand_detection_confidence (float): Threshold of the palm detector.
        min_hand_presence_confidence (float): Below this the palm detector runs again.
        min_tracking_confidence (float): Threshold to keep tracking a hand between frames.
        model_path (str): Path of the .task model, default: the one installed with handcv.

        """
        self.MARGIN = 10  # pixels
        self.FONT_SIZE = 1
        self.FONT_THICKNESS = 1
        self.HANDEDNESS_TEXT_COLOR = (88, 205, 54)  # vibrant green
        self.LANDMARK_COLOR = (255, 64, 64)
        self.CONNECTION_COLOR = (230, 230, 230)

        self.model_path = model_path or os.path.join(
            get_package_share_directory('handcv'), 'config/gesture_recognizer.task')
        self._last_timestamp_ms = -1

        options = mp.tasks.vision.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=self.model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=int(num_hands),
            min_hand_detection_confidence=float(min_hand_detection_confidence),
            min_hand_presence_confidence=float(min_hand_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence))
        self.landmarker = mp.tasks.vision.GestureRecognizer.create_from_options(options)

    def recognize(self, rgb_image, timestamp_ms):
        """
        Run the recognizer on one RGB frame.

        Args:
        ----
        rgb_image (np.array, HxWx3 uint8): The image, RGB channel order.
        timestamp_ms (int): Time stamp of the frame in milliseconds.

        Returns
        -------
        The MediaPipe GestureRecognizerResult.

        """
        # VIDEO mode requires strictly increasing time stamps.
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_image))
        return self.landmarker.recognize_for_video(mp_image, timestamp_ms)

    @staticmethod
    def find_hand(detection_result, label):
        """
        Index of the hand with the given handedness label, or None.

        MediaPipe labels the hands assuming a mirrored (selfie) image. If more than
        one hand carries the label the most confident one is returned.
        """
        best_index = None
        best_score = -1.0
        for index, handedness in enumerate(detection_result.handedness or []):
            if not handedness:
                continue
            if handedness[0].category_name == label and handedness[0].score > best_score:
                best_index = index
                best_score = handedness[0].score
        if best_index is None or best_index >= len(detection_result.hand_landmarks or []):
            return None
        return best_index

    @staticmethod
    def gesture_of(detection_result, index, min_score=0.0):
        """Name of the gesture of hand `index` ('None' if unknown or not confident)."""
        gestures = detection_result.gestures or []
        if index is None or index >= len(gestures) or not gestures[index]:
            return 'None'
        top = gestures[index][0]
        if top.score < min_score or not top.category_name:
            return 'None'
        return top.category_name

    def draw_landmarks_on_image(self, rgb_image, detection_result):
        """Return a copy of the image with the detected hands drawn on it."""
        annotated_image = np.copy(rgb_image)
        height, width = annotated_image.shape[:2]
        hand_landmarks_list = detection_result.hand_landmarks or []
        handedness_list = detection_result.handedness or []

        for idx, hand_landmarks in enumerate(hand_landmarks_list):
            points = [(int(landmark.x * width), int(landmark.y * height))
                      for landmark in hand_landmarks]
            for start, end in HAND_CONNECTIONS:
                cv2.line(annotated_image, points[start], points[end],
                         self.CONNECTION_COLOR, 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(annotated_image, point, 4, self.LANDMARK_COLOR, -1, cv2.LINE_AA)

            # Handedness (left or right hand) above the bounding box of the hand.
            if idx < len(handedness_list) and handedness_list[idx]:
                text_x = min(point[0] for point in points)
                text_y = min(point[1] for point in points) - self.MARGIN
                cv2.putText(annotated_image, f'{handedness_list[idx][0].category_name}',
                            (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                            self.FONT_SIZE, self.HANDEDNESS_TEXT_COLOR,
                            self.FONT_THICKNESS, cv2.LINE_AA)

        return annotated_image
