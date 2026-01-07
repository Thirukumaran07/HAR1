# src/pose_extractor.py
"""
Thin wrapper around MediaPipe Pose.
Provides get_keypoints(frame) -> np.array shape (N,3) where N=33 (x, y, v)
Coordinates are normalized [0..1] relative to image width/height.
"""
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

class PoseExtractor:
    def __init__(self, model_complexity=0, min_detection_conf=0.5, min_tracking_conf=0.5):
        # model_complexity: 0,1,2 tradeoff speed/accuracy
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf)
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_connections = mp_pose.POSE_CONNECTIONS

    def get_keypoints(self, frame):
        """
        frame: BGR image (as from OpenCV)
        returns: keypoints np.array (33,3) -> columns (x_norm, y_norm, visibility)
                 or None if no person detected.
        """
        img_rgb = frame[:, :, ::-1]
        res = self.pose.process(img_rgb)
        if not res.pose_landmarks:
            return None
        kp = []
        for lm in res.pose_landmarks.landmark:
            kp.append([lm.x, lm.y, lm.visibility])
        return np.array(kp, dtype=float)

    def draw_landmarks(self, frame):
        """Draw landmarks on the frame in-place (BGR image)."""
        img_rgb = frame[:, :, ::-1]
        res = self.pose.process(img_rgb)
        if res.pose_landmarks:
            self._mp_draw.draw_landmarks(frame, res.pose_landmarks, self._mp_connections)
        return frame

    def close(self):
        self.pose.close()
