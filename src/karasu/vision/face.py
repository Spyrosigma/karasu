"""Track the forehead on the same live frame that will be composited."""

from dataclasses import dataclass
from math import atan2, hypot
from pathlib import Path

import cv2

from karasu.types import Frame


@dataclass(frozen=True)
class Forehead:
    x: float
    y: float
    span: float  # Distance between the outer eye corners, in pixels.
    roll: float  # Radians, clockwise in camera coordinates.


def forehead_from_landmarks(points, width: int, height: int) -> Forehead | None:
    # MediaPipe's forehead midline (151) to brow (9), with roll from the eyes.
    left, right = points[33], points[263]
    dx, dy = (right.x - left.x) * width, (right.y - left.y) * height
    x = (0.7 * points[151].x + 0.3 * points[9].x) * width
    y = (0.7 * points[151].y + 0.3 * points[9].y) * height
    span = hypot(dx, dy)
    if not (0 <= x < width and 0 <= y < height and 0.035 * height < span < width):
        return None
    return Forehead(x, y, span, atan2(dy, dx))


class FaceTracker:
    def __init__(self, models: Path):
        model = models / "face_landmarker.task"
        if not model.is_file():
            raise FileNotFoundError("Run uv run python scripts/download_models.py, then press C.")
        import mediapipe as mp

        self.mp = mp
        vision = mp.tasks.vision
        self.detector = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
            )
        )
        self.last_frame = None
        self.timestamp = -1
        self.anchor = None
        self.last_seen = -1.0

    def track(self, frame: Frame) -> Forehead | None:
        if frame.id == self.last_frame:
            return self.anchor
        self.last_frame = frame.id
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB),
        )
        self.timestamp = max(self.timestamp + 1, round(frame.time * 1000))
        result = self.detector.detect_for_video(image, self.timestamp)
        faces = result.face_landmarks
        current = forehead_from_landmarks(faces[0], frame.width, frame.height) if faces else None
        if current is not None:
            self.last_seen = frame.time
            self.anchor = current
        elif frame.time - self.last_seen > 0.10:
            # Bridge a couple of dropped detections without leaving a floating eye.
            self.anchor = None
        return self.anchor

    def close(self):
        self.detector.close()
