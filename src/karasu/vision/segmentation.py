from pathlib import Path
from threading import Event

import cv2
import numpy as np

from karasu.capture.latest_frame import Latest
from karasu.config import Vision
from karasu.types import Frame, Hands, Segmentation


class MediaPipeVision:
    def __init__(self, models: Path):
        import mediapipe as mp

        self.mp = mp
        hands_file = models / "hand_landmarker.task"
        person_file = models / "selfie_segmenter.tflite"
        if not hands_file.is_file() or not person_file.is_file():
            raise RuntimeError(
                "Missing vision models. Run uv run python scripts/download_models.py."
            )
        vision = mp.tasks.vision
        self.detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(hands_file)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
            )
        )
        try:
            self.segmenter = vision.ImageSegmenter.create_from_options(
                vision.ImageSegmenterOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(person_file)),
                    running_mode=vision.RunningMode.VIDEO,
                    output_confidence_masks=True,
                    output_category_mask=False,
                )
            )
        except Exception:
            self.detector.close()
            raise
        self.timestamp = {"hands": -1, "segment": -1}
        self._frame = None
        self._image = None

    def image(self, frame: Frame, key: str):
        if self._frame is not frame:
            rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
            self._image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            self._frame = frame
        timestamp = max(round(frame.time * 1000), self.timestamp[key] + 1)
        self.timestamp[key] = timestamp
        return self._image, timestamp

    def hands(self, frame: Frame) -> Hands:
        result = self.detector.detect_for_video(*self.image(frame, "hands"))
        landmarks = tuple(
            np.array([(p.x, p.y, p.z) for p in hand], dtype=np.float32)
            for hand in result.hand_landmarks
        )
        return Hands(frame, landmarks)

    def segment(self, frame: Frame) -> Segmentation:
        result = self.segmenter.segment_for_video(*self.image(frame, "segment"))
        masks = result.confidence_masks
        if masks is None or len(masks) != 1 or self.segmenter.labels != ["selfie"]:
            raise RuntimeError("Selfie Segmenter must return one selfie confidence mask.")
        mask = cv2.resize(
            masks[0].numpy_view(), (frame.width, frame.height), interpolation=cv2.INTER_LINEAR
        )
        mask = cv2.GaussianBlur(np.clip(mask, 0, 1), (5, 5), 0.9)
        if not np.isfinite(mask).all():
            raise RuntimeError("Person segmentation returned invalid confidence values.")
        mask.flags.writeable = False
        return Segmentation(frame, mask)

    def close(self) -> None:
        try:
            self.detector.close()
        finally:
            self.segmenter.close()


def process(
    stop: Event,
    frames: Latest[Frame],
    hands: Latest[Hands],
    segmentation: Latest[Segmentation],
    faults: Latest[str],
    config: Vision,
    models: Path,
) -> None:
    vision = None
    try:
        vision = MediaPipeVision(models)
        slots = [
            (hands, vision.hands, 1 / config.hand_fps),
            (segmentation, vision.segment, 1 / config.segmentation_fps),
        ]
        last_run = [-float("inf")] * len(slots)
        frame_version = 0
        while not stop.is_set():
            version, frame = frames.after(frame_version)
            if version == frame_version or frame is None:
                frame_version = version
                continue
            frame_version = version
            for i, (target, run, period) in enumerate(slots):
                # Allow a small scheduling margin when camera and vision rates align.
                if frame.time - last_run[i] >= period * 0.9:
                    target.put(run(frame))
                    last_run[i] = frame.time
    except (RuntimeError, ImportError, OSError, ValueError, TypeError, cv2.error) as exc:
        faults.put(f"Vision unavailable: {exc}")
    finally:
        hands.put(None)
        segmentation.put(None)
        if vision is not None:
            vision.close()
