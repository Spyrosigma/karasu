import math
import sys
from pathlib import Path
from threading import Event
from time import monotonic

import cv2
import numpy as np

from karasu.capture.latest_frame import Latest
from karasu.config import Camera
from karasu.types import Frame, Pixels


def fit(image: Pixels, width: int, height: int) -> Pixels:
    h, w = image.shape[:2]
    if (w, h) == (width, height):
        return np.ascontiguousarray(image)
    scale = min(width / w, height / h)
    scaled_width, scaled_height = max(1, round(w * scale)), max(1, round(h * scale))
    scaled = cv2.resize(
        image,
        (scaled_width, scaled_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    left, top = (width - scaled_width) // 2, (height - scaled_height) // 2
    return cv2.copyMakeBorder(
        scaled,
        top,
        height - top - scaled_height,
        left,
        width - left - scaled_width,
        cv2.BORDER_CONSTANT,
    )


class OpenCVSource:
    def __init__(self, config: Camera, file: Path | None):
        self.file = file
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self.device = (
            cv2.VideoCapture(str(file))
            if file is not None
            else cv2.VideoCapture(config.index, backend)
        )
        if not self.device.isOpened():
            self.close()
            source = str(file) if file is not None else f"camera {config.index}"
            raise RuntimeError(f"Unable to open {source}. Check the source and camera permission.")
        if file is None:
            for prop, value in [
                (cv2.CAP_PROP_FRAME_WIDTH, config.width),
                (cv2.CAP_PROP_FRAME_HEIGHT, config.height),
                (cv2.CAP_PROP_FPS, config.fps),
            ]:
                self.device.set(prop, value)
        self.fps = self.device.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(self.fps) or self.fps <= 0:
            self.fps = config.fps

    def read(self) -> tuple[bool, Pixels | None]:
        return self.device.read()

    def close(self) -> None:
        self.device.release()


def capture(
    stop: Event, slot: Latest[Frame], faults: Latest[str], config: Camera, file: Path | None
) -> None:
    source = None
    try:
        source = OpenCVSource(config, file)
        frame_id, deadline = 0, monotonic()
        while not stop.is_set():
            ok, pixels = source.read()
            if not ok or pixels is None:
                raise RuntimeError(
                    "End of input video."
                    if file is not None
                    else "Camera stopped delivering frames. Press C to reopen it."
                )
            h, w = pixels.shape[:2]
            timestamp = monotonic()
            bgr = fit(pixels, config.width, config.height)
            bgr.flags.writeable = False
            slot.put(Frame(frame_id, timestamp, bgr, (w, h)))
            frame_id += 1
            if file is not None:
                deadline = max(deadline + 1 / source.fps, timestamp)
                stop.wait(max(0, deadline - monotonic()))
    except (RuntimeError, cv2.error) as exc:
        faults.put(str(exc))
    finally:
        slot.put(None)
        if source is not None:
            source.close()
