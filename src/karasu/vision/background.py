import cv2
import numpy as np

from karasu.config import Background
from karasu.types import Frame, Segmentation


def scene_signature(bgr):
    gray = cv2.cvtColor(cv2.resize(bgr, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


class CleanPlate:
    def __init__(self, config: Background):
        self.config = config
        self.image = None
        self.signature = None
        self.geometry = None
        self.start_at = None
        self.deadline = None
        self.samples = []
        self.reference = None
        self.last_warning = ""
        self.last_frame = -1
        self.movement = 0

    @property
    def active(self) -> bool:
        return self.start_at is not None

    def cancel(self) -> None:
        self.start_at = None
        self.deadline = None
        self.samples.clear()
        self.reference = None
        self.last_frame = -1

    def invalidate(self) -> None:
        self.cancel()
        self.image = self.signature = self.geometry = None
        self.movement = 0

    def begin(self, now: float) -> None:
        self.invalidate()
        self.start_at = now + self.config.countdown
        self.deadline = self.start_at + max(10, self.config.calibration_frames / 2)
        self.last_warning = ""

    def check_geometry(self, frame: Frame) -> bool:
        geometry = (frame.source_size, frame.bgr.shape)
        if self.geometry is not None and self.geometry != geometry:
            self.invalidate()
            return False
        return True

    def tick(self, now: float) -> str | None:
        if not self.active:
            return None
        if now >= self.deadline:
            reason = self.last_warning or "No usable segmentation frames"
            self.invalidate()
            return f"Calibration stopped. {reason}. Press B to retry."
        if now < self.start_at:
            return f"Step out of frame in {self.start_at - now:.1f}s"
        if self.last_warning:
            return self.last_warning
        return f"Capturing empty room  {len(self.samples)}/{self.config.calibration_frames}"

    def observe(self, sample: Segmentation) -> str | None:
        frame, mask = sample.frame, sample.mask
        if self.active:
            if frame.time < self.start_at or frame.id <= self.last_frame:
                return None
            self.last_frame = frame.id
            if not self.check_geometry(frame):
                return "Frame size changed. Press B to calibrate again."
            if np.count_nonzero(mask > 0.5) / mask.size > self.config.max_person_fraction:
                self.samples.clear()
                self.reference = None
                self.last_warning = "Step out of frame to capture the room"
                return None
            signature = scene_signature(frame.bgr)
            if (
                self.reference is not None
                and np.mean(np.abs(signature - self.reference)) > self.config.motion_threshold
            ):
                self.samples.clear()
                self.reference = signature
                self.last_warning = "Room moved. Hold the camera and room still"
                return None
            self.last_warning = ""
            if self.reference is None:
                self.reference = signature
            self.geometry = (frame.source_size, frame.bgr.shape)
            self.samples.append(frame.bgr)
            if len(self.samples) < self.config.calibration_frames:
                return None
            plate = np.empty_like(frame.bgr)
            for row in range(0, frame.height, 32):
                strip = np.stack([s[row : row + 32] for s in self.samples])
                plate[row : row + 32] = np.median(strip, axis=0).astype(np.uint8)
            self.image = plate
            self.signature = scene_signature(plate)
            self.cancel()
            return "Empty room captured. Use the sign or press Space."
        if self.image is not None:
            # Walking in front of the lens changes auto-exposure. That is not a new room.
            person = np.count_nonzero(mask > 0.5) / mask.size
            if person > self.config.max_person_fraction:
                self.movement = 0
                return None
            delta = scene_signature(frame.bgr) - self.signature
            delta -= np.median(delta)
            changed = np.mean(np.abs(delta) > self.config.motion_threshold)
            if changed < 0.5:
                self.movement = 0
                return None
            self.movement += 1
            if self.movement >= 8:
                self.invalidate()
                return "The camera or room changed. Press B to calibrate again."
        return None
