import cv2
import numpy as np
from config import ENABLE_LANE_DETECTION


class LaneDetector:

    def __init__(self, enabled=ENABLE_LANE_DETECTION):
        self.enabled = enabled

    def detect_lane_departure(self, frame):
        if not self.enabled:
            return False

        height, width = frame.shape[:2]
        roi = frame[int(height * 0.6):height, :]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            50,
            minLineLength=100,
            maxLineGap=50
        )

        # If no lines are detected, there is no lane line to depart from.
        if lines is None:
            return False

        # In a dual-camera system with a front-facing road camera, lane line angles
        # would be analyzed here to detect departure.
        return False
